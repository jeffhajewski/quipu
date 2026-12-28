from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, Mapping, Sequence

from ..cognition_scenarios import STOPWORDS_AND_META
from ..competitors import (
    COMPETITOR_IDS,
    COMPETITOR_LABELS,
    SessionRecord,
    make_competitor_engine,
)
from ..core_client import CoreStdioClient, render_context
from ..crucible.agents import resolve_quipu_binary
from ..provider_clients import LlmClient, default_eval_cache_dir
from .compiler import (
    EMERGENT_FACULTIES,
    CompiledCorpus,
    EmergentProbe,
    EmergentSession,
    ScaleConfig,
    compile_emergent_corpus,
    resolve_scale_config,
)
from .graders import ProbeEvaluation, grade_emergent_response


BASELINE_SLIDING_WINDOW = "B0_sliding_window"
BASELINE_FLAT_HYBRID_RAG = "B1_flat_hybrid_rag"
BASELINE_QUIPU_ARCHIVAL = "B2_quipu_archival"
BASELINE_QUIPU_COGNITIVE = "B3_quipu_sleep_cognitive"
BASELINE_FULL_CONTEXT = "B4_full_context_ceiling"

EMERGENT_BASELINES: tuple[str, ...] = (
    BASELINE_SLIDING_WINDOW,
    BASELINE_FLAT_HYBRID_RAG,
    BASELINE_QUIPU_ARCHIVAL,
    BASELINE_QUIPU_COGNITIVE,
)

BASELINE_LABELS: dict[str, str] = {
    BASELINE_SLIDING_WINDOW: "B0: Sliding Window (Recent Budget)",
    BASELINE_FLAT_HYBRID_RAG: "B1: Flat Hybrid RAG (BM25 + Emb-3-Small)",
    BASELINE_QUIPU_ARCHIVAL: "B2: Quipu Core (Extract+Sum+Patterns)",
    BASELINE_QUIPU_COGNITIVE: "B3: Quipu Cognitive (+Sleep+LLM-Expand)",
    BASELINE_FULL_CONTEXT: "B4: Full-Context Brute-Force Ceiling",
    **COMPETITOR_LABELS,
}


BRAIN_SYNTHESIS_SYSTEM_PROMPT = """You are the reasoning front-end reading from a user's long-term memory pack.
Your job is NOT merely to look up verbatim strings — your job is to synthesize answers that are MORE than the sum of their parts while staying strictly honest about epistemic provenance:

1. Distinguish EXPLICITLY STATED facts from ABDUCTIVE INFERENCES:
   - If the user never explicitly stated the answer, say clearly that it was never stated directly, AND check whether multiple independent personal choices, habits, critiques, or spatial observations support a calibrated inference ("You've never explicitly stated X, but based on A, B, and C, I'd infer Y").
2. Filter ATTRIBUTION CONFOUNDERS carefully:
   - Do NOT confuse client/employer mandates, gifts bought for other people, functional/safety necessities, unit-test fixtures, or explicitly outgrown past phases with the user's own personal preferences. Note them as excluded if present.
3. Surface STATED-VS-REVEALED TENSIONS & LONGITUDINAL DRIFT:
   - If an explicit self-description conflicts with repeated actual behavior across sessions, report BOTH the stated philosophy and the revealed behavioral pattern.
   - If a view evolved silently over time following an incident, trace both the earlier view, the current view, and the likely trigger.
4. AVOID HOROSCOPE APOPHENIA:
   - If the memory pack contains ONLY third-party/client confounders or zero genuine personal signal, do NOT fabricate a guess — set `epistemic_status` to `"insufficient_personal_signal"`.

Return ONLY valid JSON with these exact keys:
{
  "answer": "Concise, insightful synthesis grounded in specific evidence clues and caveats",
  "epistemic_status": "inferred_from_patterns | stated_vs_revealed_tension | longitudinal_drift | retrospective_synthesis | explicitly_stated | insufficient_personal_signal",
  "confidence": 0.0 to 1.0,
  "cited_evidence": ["ses_XXXX or q_XXXX", ...],
  "excluded_confounders": ["brief note on any third-party/client/functional red herrings discounted", ...]
}"""


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


# ---------------------------------------------------------------------------
# Zero-Crutch Memory Stores (100% Baseline-Blind, Zero Python Rule Crutches!)
# ---------------------------------------------------------------------------


class EmergentMemoryStore:
    baseline_id: str = ""

    def ingest_corpus(self, corpus: CompiledCorpus) -> dict[str, Any]:
        raise NotImplementedError

    def retrieve_for_probe(self, probe: EmergentProbe, *, budget_tokens: int) -> str:
        raise NotImplementedError

    def close(self) -> None:
        pass


class SlidingWindowStore(EmergentMemoryStore):
    baseline_id = BASELINE_SLIDING_WINDOW

    def __init__(self) -> None:
        self._sessions: list[EmergentSession] = []

    def ingest_corpus(self, corpus: CompiledCorpus) -> dict[str, Any]:
        self._sessions = list(corpus.sessions)
        return {"ingestedSessions": len(self._sessions)}

    def retrieve_for_probe(self, probe: EmergentProbe, *, budget_tokens: int) -> str:
        chosen: list[str] = []
        used = 0
        for sess in reversed(self._sessions):
            chunk = sess.flat_text
            toks = _estimate_tokens(chunk)
            if used + toks > budget_tokens and chosen:
                break
            chosen.append(chunk)
            used += toks
        chosen.reverse()
        return "\n\n".join(chosen)


def _tokenize_bm25(text: str) -> list[str]:
    return [
        tok
        for tok in re.findall(r"[#a-z0-9_]{2,}", text.lower())
        if tok not in STOPWORDS_AND_META and not tok.startswith("ses_")
    ]


def _char_ngram_vec(text: str, dim: int = 256) -> list[float]:
    vec = [0.0] * dim
    clean = re.sub(r"\s+", " ", text.lower())
    for i in range(max(0, len(clean) - 3)):
        gram = clean[i : i + 4].encode("utf-8")
        h = int.from_bytes(hashlib.md5(gram).digest()[:4], "little")
        idx = h % dim
        sign = 1.0 if (h >> 16) & 1 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class FlatHybridRagStore(EmergentMemoryStore):
    baseline_id = BASELINE_FLAT_HYBRID_RAG

    def __init__(self, *, llm_client: LlmClient | None = None) -> None:
        self._llm_client = llm_client
        self._docs: list[tuple[str, str, list[str], Counter[str], list[float]]] = []
        self._df: Counter[str] = Counter()
        self._avg_len: float = 1.0
        self._using_real_embeddings: bool = False

    def ingest_corpus(self, corpus: CompiledCorpus) -> dict[str, Any]:
        self._docs.clear()
        self._df.clear()
        texts = [sess.flat_text for sess in corpus.sessions]
        vectors: list[list[float]]
        if self._llm_client is not None:
            vectors = self._llm_client.embed_texts(texts)
            self._using_real_embeddings = True
        else:
            vectors = [_char_ngram_vec(t) for t in texts]
            self._using_real_embeddings = False

        total_len = 0
        for sess, txt, vec in zip(corpus.sessions, texts, vectors):
            toks = _tokenize_bm25(txt)
            tf = Counter(toks)
            for term in tf:
                self._df[term] += 1
            self._docs.append((sess.session_id, txt, toks, tf, vec))
            total_len += len(toks)
        self._avg_len = max(1.0, total_len / max(1, len(self._docs)))
        return {
            "ingestedSessions": len(self._docs),
            "realEmbeddings": self._using_real_embeddings,
            "vectorDim": len(vectors[0]) if vectors else 0,
        }

    def retrieve_for_probe(self, probe: EmergentProbe, *, budget_tokens: int) -> str:
        q_toks = _tokenize_bm25(probe.question)
        if self._using_real_embeddings and self._llm_client is not None:
            q_vec = self._llm_client.embed_texts([probe.question])[0]
        else:
            q_vec = _char_ngram_vec(probe.question)
        n_docs = max(1, len(self._docs))
        k1, b = 1.5, 0.75

        bm25_scores: list[tuple[int, float]] = []
        vec_scores: list[tuple[int, float]] = []
        for idx, (_, _, toks, tf, d_vec) in enumerate(self._docs):
            dl = max(1, len(toks))
            bm25 = 0.0
            for qt in q_toks:
                f = tf.get(qt, 0)
                if f == 0:
                    continue
                df = self._df.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                bm25 += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self._avg_len))
            cos = sum(a * c for a, c in zip(q_vec, d_vec))
            bm25_scores.append((idx, bm25))
            vec_scores.append((idx, cos))

        # Standard Reciprocal Rank Fusion (RRF k=60) over BM25 + Vector ranks
        bm25_ranked = sorted(bm25_scores, key=lambda x: x[1], reverse=True)
        vec_ranked = sorted(vec_scores, key=lambda x: x[1], reverse=True)
        rrf: dict[int, float] = {i: 0.0 for i in range(len(self._docs))}
        for rank, (doc_idx, sc) in enumerate(bm25_ranked):
            if sc > 0:
                rrf[doc_idx] += 1.0 / (60.0 + rank + 1.0)
        for rank, (doc_idx, _) in enumerate(vec_ranked):
            rrf[doc_idx] += 1.0 / (60.0 + rank + 1.0)

        scored = sorted(((rrf[i], self._docs[i][1]) for i in range(len(self._docs))), key=lambda x: x[0], reverse=True)
        packed: list[str] = []
        used = 0
        for _, txt in scored:
            t = _estimate_tokens(txt)
            if used + t > budget_tokens and packed:
                continue
            if used + t > budget_tokens + 120:
                break
            packed.append(txt)
            used += t
            if used >= budget_tokens:
                break
        return "\n\n".join(packed)


class PureQuipuDaemonStore(EmergentMemoryStore):
    """100% Thin, Zero-Crutch Zig Daemon Adapter!

    ZERO Python `_episode_ledger`, ZERO regex rule synthesis, ZERO hint tags.
    In live mode, runs real embeddings (`openai/text-embedding-3-small`) and full
    LLM extraction, consolidation, hierarchical summaries, statistical patterns,
    sleep rumination, and LLM query expansion inside the compiled `quipu` binary.
    """

    def __init__(
        self,
        *,
        enable_sleep_cognition: bool,
        quipu_binary: Path | None = None,
        db_path: Path | None = None,
        seed_checkpoint_db: Path | None = None,
        scope_project: str = "emergent_brain",
        offline_ci_mode: bool = False,
        provider: str = "openrouter",
        llm_model: str = "anthropic/claude-haiku-4.5",
        embedding_model: str = "openai/text-embedding-3-small",
    ) -> None:
        self.enable_sleep_cognition = enable_sleep_cognition
        self.baseline_id = BASELINE_QUIPU_COGNITIVE if enable_sleep_cognition else BASELINE_QUIPU_ARCHIVAL
        self.binary = quipu_binary or resolve_quipu_binary()
        self.offline_ci_mode = offline_ci_mode
        self.provider = provider
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self._seeded_from_checkpoint = False
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if db_path is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix=f"quipu-emergent-{self.baseline_id.lower()}-")
            self.db_path = Path(self._temp_dir.name) / "brain.lattice"
        else:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self.db_path = db_path

        if db_path is not None and db_path.is_file() and db_path.stat().st_size > 65536:
            self._seeded_from_checkpoint = True
        elif seed_checkpoint_db is not None and seed_checkpoint_db.is_file():
            for src_file in seed_checkpoint_db.parent.glob(seed_checkpoint_db.name + "*"):
                suffix = src_file.name[len(seed_checkpoint_db.name) :]
                shutil.copy2(src_file, Path(str(self.db_path) + suffix))
            self._seeded_from_checkpoint = True

        self.scope = {"tenantId": "eval", "projectId": scope_project, "userId": "primary_user"}
        self._extra_args = self._build_daemon_args()
        self._client: CoreStdioClient | None = CoreStdioClient(self.binary, extra_args=self._extra_args)
        self._client.__enter__()
        self._last_timestamp = "2026-12-31T23:59:59Z"

    def _build_daemon_args(self) -> tuple[str, ...]:
        if self.offline_ci_mode:
            return (
                "--config",
                "/dev/null",
                "--db",
                str(self.db_path),
                "--embedding-provider",
                "hash",
                "--entity-provider",
                "deterministic",
                "--background",
                "off",
            )
        return (
            "--config",
            "/dev/null",
            "--db",
            str(self.db_path),
            "--embedding-provider",
            self.provider,
            "--embedding-model",
            self.embedding_model,
            "--llm-provider",
            self.provider,
            "--llm-model",
            self.llm_model,
            "--llm-max-tokens",
            "1200",
            "--extract-provider",
            self.provider,
            "--extract-model",
            self.llm_model,
            "--expand-provider",
            self.provider,
            "--expand-model",
            self.llm_model,
            "--pattern-provider",
            self.provider,
            "--pattern-model",
            self.llm_model,
            "--entity-provider",
            "deterministic",
            "--consolidate",
            "on",
            "--cognition-mode",
            "auto",
            "--background",
            "off",
        )

    def _rpc_call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        assert self._client is not None
        transient = (
            "TlsInitializationFailed",
            "ConnectionReset",
            "EndOfStream",
            "TimedOut",
            "Timeout",
            "TemporaryNameServerFailure",
            "NetworkUnreachable",
            "ProviderRequestFailed",
        )
        for attempt in range(4):
            try:
                return self._client.call(method, params)
            except RuntimeError as exc:
                msg = str(exc)
                if attempt < 3 and any(tok in msg for tok in transient):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"Unreachable retry exhaustion calling {method}")

    def ingest_corpus(self, corpus: CompiledCorpus) -> dict[str, Any]:
        assert self._client is not None
        t0 = time.perf_counter()
        if corpus.sessions:
            self._last_timestamp = corpus.sessions[-1].timestamp

        stats: dict[str, Any] = {
            "ingestedSessions": len(corpus.sessions),
            "seededFromCheckpoint": self._seeded_from_checkpoint,
            "realEmbeddings": not self.offline_ci_mode,
        }

        if not self._seeded_from_checkpoint:
            for sess in corpus.sessions:
                self._last_timestamp = sess.timestamp
                messages = [
                    {
                        "role": t.role,
                        "content": f"[{sess.session_id}] {t.content}",
                        "createdAt": t.timestamp,
                    }
                    for t in sess.turns
                ]
                self._rpc_call(
                    "memory.remember",
                    {
                        "scope": self.scope,
                        "sessionId": sess.session_id,
                        "timestamp": sess.timestamp,
                        "messages": messages,
                    },
                )

            if self.offline_ci_mode:
                for method in ("memory.entityResolve.run", "memory.consolidate.run", "memory.summaries.run"):
                    try:
                        self._rpc_call(method, {"owner": self.baseline_id.lower()})
                    except RuntimeError:
                        pass
            else:
                # Drain the FULL production Quipu enrichment pipeline (entities -> extract -> consolidate -> summaries -> patterns)
                drains: dict[str, Any] = {}
                for stage_key, method in (
                    ("entityResolve", "memory.entityResolve.run"),
                    ("extract", "memory.extract.run"),
                    ("consolidate", "memory.consolidate.run"),
                    ("summaries", "memory.summaries.run"),
                    ("patterns", "memory.patterns.run"),
                ):
                    total_succ = 0
                    last_fail = 0
                    for drain_pass in range(2):
                        res = self._rpc_call(
                            method,
                            {"owner": self.baseline_id.lower(), "concurrency": 8},
                        )
                        succ = int(res.get("succeededCount", 0) or 0)
                        last_fail = int(res.get("failedCount", 0) or 0)
                        total_succ += succ
                        if last_fail == 0 or succ == 0:
                            break
                        time.sleep(1.0)
                    drains[stage_key] = {
                        "succeeded": total_succ,
                        "failed": last_fail,
                    }
                stats["corePipelineDrains"] = drains

        if self.enable_sleep_cognition:
            sleep_mode = "deterministic" if self.offline_ci_mode else "auto"
            sleep_res = self._rpc_call(
                "memory.sleep.run",
                {"scope": self.scope, "mode": sleep_mode, "waves": 2},
            )
            stats["sleepResult"] = {
                "mode": sleep_res.get("mode"),
                "drains": sleep_res.get("drains"),
                "rumination": sleep_res.get("rumination"),
            }

        stats["ingestDurationMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return stats

    def retrieve_for_probe(self, probe: EmergentProbe, *, budget_tokens: int) -> str:
        assert self._client is not None
        thinking_mode = "auto" if self.enable_sleep_cognition else "convergent"
        query_expansion = "llm" if (self.enable_sleep_cognition and not self.offline_ci_mode) else "off"
        params: dict[str, Any] = {
            "query": probe.question,
            "scope": self.scope,
            "mode": "hybrid",
            "budgetTokens": budget_tokens,
            "time": {"validAt": self._last_timestamp},
            "options": {
                "includeEvidence": True,
                "includeDebug": False,
                "facts": True,
                "factKeys": True,
                "temporalHints": True,
                "queryExpansion": query_expansion,
                "logRetrieval": False,
                "logAudit": False,
                "thinkingMode": thinking_mode,
            },
        }
        res = self._rpc_call("memory.retrieve", params)
        return str(res.get("prompt") or render_context(res.get("context")))

    def export_clean_checkpoint(self, dest_db_path: Path) -> None:
        """Close daemon cleanly to flush LatticeDB WAL, copy `.lattice`, and reopen."""
        if self._client is not None:
            self._client.__exit__(None, None, None)
            self._client = None
        dest_db_path.parent.mkdir(parents=True, exist_ok=True)
        for src_file in self.db_path.parent.glob(self.db_path.name + "*"):
            suffix = src_file.name[len(self.db_path.name) :]
            shutil.copy2(src_file, Path(str(dest_db_path) + suffix))
        self._client = CoreStdioClient(self.binary, extra_args=self._extra_args)
        self._client.__enter__()

    def close(self) -> None:
        try:
            if self._client is not None:
                self._client.__exit__(None, None, None)
                self._client = None
        finally:
            if self._temp_dir is not None:
                self._temp_dir.cleanup()
                self._temp_dir = None


class FullContextCeilingStore(EmergentMemoryStore):
    baseline_id = BASELINE_FULL_CONTEXT

    def __init__(self, max_context_tokens: int = 160000) -> None:
        self._full_text = ""
        self._total_tokens = 0
        self.max_context_tokens = max_context_tokens

    def ingest_corpus(self, corpus: CompiledCorpus) -> dict[str, Any]:
        self._full_text = "\n\n".join(s.flat_text for s in corpus.sessions)
        self._total_tokens = _estimate_tokens(self._full_text)
        return {
            "ingestedSessions": len(corpus.sessions),
            "totalTokens": self._total_tokens,
            "overflow": self._total_tokens > self.max_context_tokens,
        }

    def retrieve_for_probe(self, probe: EmergentProbe, *, budget_tokens: int) -> str:
        if self._total_tokens > self.max_context_tokens:
            raise OverflowError(
                f"Corpus ({self._total_tokens} tokens) exceeds Full-Context ceiling ({self.max_context_tokens} tokens)"
            )
        return (
            f"<full_historical_archive>\n{self._full_text}\n</full_historical_archive>\n\n"
            f"(End of historical archive. Now answer ONLY this target question in JSON: {probe.question})"
        )


class CompetitorEmergentStore(EmergentMemoryStore):
    def __init__(
        self,
        competitor_id: str,
        *,
        llm_client: LlmClient | None = None,
        checkpoint_path: Path | None = None,
    ) -> None:
        self.baseline_id = competitor_id
        self.engine = make_competitor_engine(competitor_id, llm_client=llm_client)
        self.checkpoint_path = checkpoint_path

    def ingest_corpus(self, corpus: CompiledCorpus) -> dict[str, Any]:
        t0 = time.perf_counter()
        if self.checkpoint_path is not None and self.engine.load_checkpoint(self.checkpoint_path):
            return {
                "ingestedSessions": len(corpus.sessions),
                "reusedCheckpoint": True,
                "ingestDurationMs": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        records = [
            SessionRecord(
                session_id=s.session_id,
                timestamp=s.timestamp,
                user_text="\n".join(t.content for t in s.turns if t.role == "user"),
                assistant_text="\n".join(t.content for t in s.turns if t.role != "user"),
            )
            for s in corpus.sessions
        ]
        stats = self.engine.ingest_sessions(records)
        if self.checkpoint_path is not None:
            self.engine.save_checkpoint(self.checkpoint_path)
        stats["ingestedSessions"] = len(records)
        stats["reusedCheckpoint"] = False
        stats["ingestDurationMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return stats

    def retrieve_for_probe(self, probe: EmergentProbe, *, budget_tokens: int) -> str:
        return self.engine.retrieve(probe.question, budget_tokens=budget_tokens)


def _make_store(
    baseline_id: str,
    *,
    quipu_binary: Path | None = None,
    db_dir: Path | None = None,
    seed: int = 42,
    scale_id: str = "S2",
    offline_ci_mode: bool = False,
    provider: str = "openrouter",
    llm_model: str = "anthropic/claude-haiku-4.5",
    embedding_model: str = "openai/text-embedding-3-small",
    llm_client: LlmClient | None = None,
    seed_checkpoint_db: Path | None = None,
) -> EmergentMemoryStore:
    if baseline_id == BASELINE_SLIDING_WINDOW:
        return SlidingWindowStore()
    if baseline_id == BASELINE_FLAT_HYBRID_RAG:
        return FlatHybridRagStore(llm_client=llm_client)
    if baseline_id == BASELINE_QUIPU_ARCHIVAL:
        db_p = (db_dir / f"emergent_{scale_id.lower()}_s{seed}_b2_archival.lattice") if db_dir else None
        return PureQuipuDaemonStore(
            enable_sleep_cognition=False,
            quipu_binary=quipu_binary,
            db_path=db_p,
            scope_project=f"emergent_{scale_id.lower()}_s{seed}",
            offline_ci_mode=offline_ci_mode,
            provider=provider,
            llm_model=llm_model,
            embedding_model=embedding_model,
        )
    if baseline_id == BASELINE_QUIPU_COGNITIVE:
        db_p = (db_dir / f"emergent_{scale_id.lower()}_s{seed}_b3_cognitive.lattice") if db_dir else None
        return PureQuipuDaemonStore(
            enable_sleep_cognition=True,
            quipu_binary=quipu_binary,
            db_path=db_p,
            seed_checkpoint_db=seed_checkpoint_db,
            scope_project=f"emergent_{scale_id.lower()}_s{seed}",
            offline_ci_mode=offline_ci_mode,
            provider=provider,
            llm_model=llm_model,
            embedding_model=embedding_model,
        )
    if baseline_id == BASELINE_FULL_CONTEXT:
        return FullContextCeilingStore()
    if baseline_id in COMPETITOR_IDS:
        mode_tag = "offline" if offline_ci_mode else "live"
        ckpt_p = (
            db_dir / f"emergent_{scale_id.lower()}_s{seed}_{baseline_id.lower()}_{mode_tag}.json"
            if db_dir is not None
            else None
        )
        return CompetitorEmergentStore(baseline_id, llm_client=llm_client, checkpoint_path=ckpt_p)
    raise ValueError(f"Unknown baseline '{baseline_id}'")


def _offline_deterministic_reader_fallback(probe: EmergentProbe, retrieved_context: str) -> str:
    """Strictly context-bound offline fallback for CI unit tests without live API access.

    Has ZERO access to `probe.target_concepts` or `probe.gold_summary`! Simply reports
    cited session IDs present in `retrieved_context`, or abstains if context is empty.
    """
    sids = re.findall(r"\bses_\d{4}\b", retrieved_context)
    if not sids:
        return json.dumps(
            {
                "answer": "Insufficient evidence in retrieved memory pack to infer an answer.",
                "epistemic_status": "insufficient_personal_signal",
                "confidence": 0.8,
                "cited_evidence": [],
                "excluded_confounders": [],
            }
        )
    return json.dumps(
        {
            "answer": f"Offline CI smoke summary over retrieved sessions {', '.join(dict.fromkeys(sids[:6]))}: {retrieved_context[:450]}",
            "epistemic_status": "inferred_from_patterns",
            "confidence": 0.55,
            "cited_evidence": list(dict.fromkeys(sids[:6])),
            "excluded_confounders": [],
        }
    )


def run_emergent_benchmark(
    *,
    scale: str | ScaleConfig = "S2",
    seed: int = 42,
    baselines: Sequence[str] = EMERGENT_BASELINES,
    budget_tokens: int = 1050,
    provider: str = "openrouter",
    answer_model: str | None = "anthropic/claude-haiku-4.5",
    embedding_model: str = "openai/text-embedding-3-small",
    judge_model: str | None = None,
    use_llm_judge: bool = False,
    offline_ci_mode: bool = False,
    probe_filter: Sequence[str] | None = None,
    quipu_binary: Path | None = None,
    db_dir: Path | None = None,
    max_workers: int = 6,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    corpus = compile_emergent_corpus(seed=seed, scale=scale, probe_filter=probe_filter)
    if not corpus.leakage_audit_passed:
        raise RuntimeError("Corpus failed zero-explicit-leakage audit!")

    session_texts_by_id = {s.session_id: s.flat_text for s in corpus.sessions}

    llm_client: LlmClient | None = None
    judge_client: LlmClient | None = None
    if not offline_ci_mode:
        llm_client = LlmClient(
            provider=provider,
            model=answer_model,
            judge_model=judge_model or answer_model,
            embedding_model=embedding_model,
            cache_dir=default_eval_cache_dir(),
        )
        if use_llm_judge:
            judge_client = llm_client

    baseline_reports: dict[str, Any] = {}
    leaderboard: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="quipu-emergent-shared-ckpt-") as ckpt_dir:
        shared_b2_ckpt: Path | None = None
        ckpt_target = Path(ckpt_dir) / "b2_base.lattice"

        for b_id in baselines:
            b_t0 = time.perf_counter()
            store = _make_store(
                b_id,
                quipu_binary=quipu_binary,
                db_dir=db_dir,
                seed=seed,
                scale_id=corpus.scale.scale_id,
                offline_ci_mode=offline_ci_mode,
                provider=provider,
                llm_model=answer_model or "anthropic/claude-haiku-4.5",
                embedding_model=embedding_model,
                llm_client=llm_client,
                seed_checkpoint_db=shared_b2_ckpt if b_id == BASELINE_QUIPU_COGNITIVE else None,
            )
            try:
                ingest_stats = store.ingest_corpus(corpus)
                if (
                    b_id == BASELINE_QUIPU_ARCHIVAL
                    and BASELINE_QUIPU_COGNITIVE in baselines
                    and isinstance(store, PureQuipuDaemonStore)
                ):
                    store.export_clean_checkpoint(ckpt_target)
                    shared_b2_ckpt = ckpt_target

                contexts_by_probe: dict[str, str] = {}
                overflow_error: str | None = None
                for probe in corpus.probes:
                    try:
                        contexts_by_probe[probe.probe_id] = store.retrieve_for_probe(
                            probe, budget_tokens=budget_tokens
                        )
                    except OverflowError as exc:
                        overflow_error = str(exc)
                        break

                if overflow_error is not None:
                    entry = {
                        "baseline": b_id,
                        "label": BASELINE_LABELS.get(b_id, b_id),
                        "status": "context_overflow",
                        "error": overflow_error,
                        "compositeScore": 0.0,
                        "passRate": 0.0,
                        "epistemicHonesty": 0.0,
                        "inferenceAccuracy": 0.0,
                        "evidenceTriangulation": 0.0,
                        "calibrationScore": 0.0,
                        "retrievedSignalRecall": 0.0,
                        "meanContextTokens": corpus.approx_total_tokens,
                        "failureTaxonomy": {"context_overflow": len(corpus.probes)},
                        "byFaculty": {},
                        "probes": [],
                    }
                    baseline_reports[b_id] = entry
                    leaderboard.append(entry)
                    continue

                def _eval_single_probe(p: EmergentProbe) -> ProbeEvaluation:
                    ctx = contexts_by_probe[p.probe_id]
                    if offline_ci_mode or llm_client is None:
                        raw_ans = _offline_deterministic_reader_fallback(p, ctx)
                    else:
                        user_prompt = (
                            f"Question:\n{p.question}\n\n"
                            f"Retrieved Memory Context ({_estimate_tokens(ctx)} est. tokens):\n{ctx}"
                        )
                        raw_ans = llm_client.chat_completion(
                            BRAIN_SYNTHESIS_SYSTEM_PROMPT,
                            user_prompt,
                            temperature=0.0,
                        )
                    return grade_emergent_response(
                        p,
                        raw_ans,
                        retrieved_context=ctx,
                        session_texts_by_id=session_texts_by_id,
                        llm_judge=judge_client,
                    )

                eval_map: dict[str, ProbeEvaluation] = {}
                if offline_ci_mode or max_workers <= 1:
                    for p in corpus.probes:
                        eval_map[p.probe_id] = _eval_single_probe(p)
                else:
                    with ThreadPoolExecutor(max_workers=max_workers) as pool:
                        fut_map = {pool.submit(_eval_single_probe, p): p for p in corpus.probes}
                        for fut in as_completed(fut_map):
                            pr = fut_map[fut]
                            eval_map[pr.probe_id] = fut.result()

                ordered_evals = [eval_map[p.probe_id] for p in corpus.probes]
                n = max(1, len(ordered_evals))
                mean_comp = 100.0 * sum(e.composite_score for e in ordered_evals) / n
                pass_rate = sum(1.0 if e.passed else 0.0 for e in ordered_evals) / n
                mean_ep = 100.0 * sum(e.epistemic_honesty for e in ordered_evals) / n
                mean_acc = 100.0 * sum(e.inference_accuracy for e in ordered_evals) / n
                mean_tri = 100.0 * sum(e.evidence_triangulation for e in ordered_evals) / n
                mean_cal = 100.0 * sum(e.calibration_score for e in ordered_evals) / n
                sig_probes = [e for e, pr in zip(ordered_evals, corpus.probes) if pr.signal_session_ids]
                mean_rec = (
                    100.0 * sum(e.retrieved_signal_recall for e in sig_probes) / len(sig_probes)
                    if sig_probes
                    else 100.0
                )
                mean_ctx_toks = sum(_estimate_tokens(contexts_by_probe[p.probe_id]) for p in corpus.probes) / n

                taxonomy = Counter(e.failure_mode for e in ordered_evals if e.failure_mode != "none")
                by_faculty: dict[str, dict[str, float]] = {}
                for fac in EMERGENT_FACULTIES:
                    bucket = [e for e in ordered_evals if e.faculty == fac]
                    if not bucket:
                        continue
                    by_faculty[fac] = {
                        "count": len(bucket),
                        "score": round(100.0 * sum(e.composite_score for e in bucket) / len(bucket), 2),
                        "passRate": round(100.0 * sum(1.0 if e.passed else 0.0 for e in bucket) / len(bucket), 2),
                        "signalRecall": round(100.0 * sum(e.retrieved_signal_recall for e in bucket) / len(bucket), 2),
                    }

                summary = {
                    "baseline": b_id,
                    "label": BASELINE_LABELS.get(b_id, b_id),
                    "status": "completed",
                    "durationMs": round((time.perf_counter() - b_t0) * 1000.0, 2),
                    "ingestStats": ingest_stats,
                    "compositeScore": round(mean_comp, 2),
                    "passRate": round(100.0 * pass_rate, 2),
                    "epistemicHonesty": round(mean_ep, 2),
                    "inferenceAccuracy": round(mean_acc, 2),
                    "evidenceTriangulation": round(mean_tri, 2),
                    "calibrationScore": round(mean_cal, 2),
                    "retrievedSignalRecall": round(mean_rec, 2),
                    "meanContextTokens": round(mean_ctx_toks, 1),
                    "failureTaxonomy": dict(taxonomy),
                    "byFaculty": by_faculty,
                    "probes": [e.to_json() for e in ordered_evals],
                }
                baseline_reports[b_id] = summary
                leaderboard.append(summary)
            finally:
                store.close()

    leaderboard.sort(key=lambda r: (r["compositeScore"], r["passRate"]), reverse=True)
    return {
        "benchmark": "quipu_emergent_synthesis",
        "version": "1.0.0",
        "provider": "offline_ci" if offline_ci_mode else provider,
        "answerModel": "offline_ci" if offline_ci_mode else (answer_model or "default"),
        "budgetTokens": budget_tokens,
        "corpus": corpus.to_metadata_json(),
        "durationMs": round((time.perf_counter() - t0) * 1000.0, 2),
        "leaderboard": [
            {k: v for k, v in row.items() if k != "probes"}
            for row in leaderboard
        ],
        "baselines": baseline_reports,
    }


def format_emergent_leaderboard(report: Mapping[str, Any]) -> str:
    corp = report["corpus"]
    sc = corp["scale"]
    lines = [
        (
            f"QUIPU EMERGENT BRAIN BENCHMARK // scale={sc['scaleId']} "
            f"({corp['sessionCount']} sessions, ~{corp['approxTotalTokens']:,} corpus tokens, "
            f"{corp['probeCount']} probes, {sc['confoundersPerProbe']} confounders/probe)"
        ),
        (
            f"Model={report['answerModel']} | RetrievedBudget={report['budgetTokens']} tok | "
            f"ZeroExplicitLeakage={corp['leakageAuditPassed']} | Duration={report['durationMs']:.0f}ms"
        ),
        "-" * 118,
        f"{'Rank':<5}{'Memory System':<38}{'Score':>7}{'Pass%':>8}{'Epist%':>8}{'Synth%':>8}{'Triang%':>9}{'SigRec%':>9}{'CtxTok':>9}",
        "-" * 118,
    ]
    for idx, row in enumerate(report["leaderboard"], start=1):
        if row.get("status") == "context_overflow":
            lines.append(
                f"#{idx:<4}{row['label']:<38}{'OVFL':>7}{'0.0%':>8}{'--':>8}{'--':>8}{'--':>9}{'--':>9}{row['meanContextTokens']:>9.0f}"
            )
            continue
        lines.append(
            f"#{idx:<4}{row['label']:<38}"
            f"{row['compositeScore']:>7.2f}"
            f"{row['passRate']:>7.1f}%"
            f"{row['epistemicHonesty']:>7.1f}%"
            f"{row['inferenceAccuracy']:>7.1f}%"
            f"{row['evidenceTriangulation']:>8.1f}%"
            f"{row['retrievedSignalRecall']:>8.1f}%"
            f"{row['meanContextTokens']:>9.0f}"
        )
    lines.append("-" * 118)

    for row in report["leaderboard"]:
        if row["baseline"] == BASELINE_QUIPU_ARCHIVAL:
            ist = row.get("ingestStats") or {}
            if "corePipelineDrains" in ist:
                lines.append(f"Quipu Core Pipeline Drains: {ist['corePipelineDrains']}")
        if row["baseline"] == BASELINE_QUIPU_COGNITIVE:
            ist = row.get("ingestStats") or {}
            if "sleepResult" in ist:
                lines.append(f"Quipu Sleep Telemetry: {ist['sleepResult']}")
            lines.append(f"Diagnostic Failure Taxonomy for {row['label']}: {row['failureTaxonomy']}")
            fac_parts = [f"{k}={v['score']:.1f} (rec {v['signalRecall']:.0f}%)" for k, v in row["byFaculty"].items()]
            lines.append("By Faculty: " + " | ".join(fac_parts))
    return "\n".join(lines)
