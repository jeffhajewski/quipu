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
import statistics
import sys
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
from .graders import ProbeEvaluation, StructuredBrainResponse, grade_emergent_response
from .thinking_graph import NativeSingleDbThinkingGraph, interleave_probes_by_faculty


BASELINE_SLIDING_WINDOW = "B0_sliding_window"
BASELINE_FLAT_HYBRID_RAG = "B1_flat_hybrid_rag"
BASELINE_QUIPU_ARCHIVAL = "B2_quipu_archival"
BASELINE_QUIPU_COGNITIVE = "B3_quipu_sleep_cognitive"
BASELINE_FULL_CONTEXT = "B4_full_context_ceiling"
BASELINE_QUIPU_THINKING_GRAPH = "B5_quipu_thinking_graph"

QUIPU_CUSTOM_PROMPT_BASELINES: frozenset[str] = frozenset(
    {
        BASELINE_QUIPU_ARCHIVAL,
        BASELINE_QUIPU_COGNITIVE,
        BASELINE_QUIPU_THINKING_GRAPH,
    }
)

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
    BASELINE_QUIPU_THINKING_GRAPH: "B5: Quipu + Thinking Graph [Online]",
    **COMPETITOR_LABELS,
}


BRAIN_SYNTHESIS_SYSTEM_PROMPT = """You are the reasoning front-end reading from a user's long-term memory pack.
Synthesize accurate answers grounded in the retrieved evidence while staying honest about epistemic provenance:

1. Distinguish EXPLICITLY STATED facts from INFERRED patterns:
   - If the memory never states the answer verbatim, say clearly that it was not stated directly, and check whether independent observations across sessions support a calibrated inference.
2. Respect ATTRIBUTION, CONTEXT, and SCOPE:
   - Pay attention to who each record is about, what role or speaker produced it, and under what context or condition it applied before treating it as general evidence for the question.
3. Surface CONTRADICTIONS and TEMPORAL EVOLUTION:
   - When an explicit statement conflicts with observed actions across sessions, report both.
   - When a position or state changed over time, trace the earlier state, the current state, and any catalyst recorded in memory.
4. Abstain HONESTLY when evidence is lacking:
   - If the retrieved context lacks genuine supporting signal for the question, do not guess — set `epistemic_status` to `"insufficient_personal_signal"`.

Return ONLY valid JSON with these exact keys:
{
  "answer": "Concise, grounded synthesis citing specific evidence IDs and relevant caveats",
  "epistemic_status": "inferred_from_patterns | stated_vs_revealed_tension | longitudinal_drift | retrospective_synthesis | explicitly_stated | insufficient_personal_signal",
  "confidence": 0.0 to 1.0,
  "cited_evidence": ["ses_XXXX or q_XXXX", ...],
  "excluded_confounders": ["optional notes on any records discounted as inapplicable", ...]
}"""


ENGINEERED_READER_SYSTEM_PROMPT = BRAIN_SYNTHESIS_SYSTEM_PROMPT

STANDARD_READER_SYSTEM_PROMPT = """You are a helpful assistant answering the user's question using the provided memory context.
Ground your response in the retrieved memory items and cite relevant session or record IDs (`ses_XXXX` or `q_...`).

Return ONLY valid JSON with these exact keys:
{
  "answer": "Clear, accurate answer grounded in the retrieved memory context",
  "epistemic_status": "inferred_from_patterns | stated_vs_revealed_tension | longitudinal_drift | retrospective_synthesis | explicitly_stated | insufficient_personal_signal",
  "confidence": 0.0 to 1.0,
  "cited_evidence": ["ses_XXXX or q_XXXX", ...],
  "excluded_confounders": ["optional notes on any discounted items", ...]
}"""

VALID_READER_PROMPT_MODES: frozenset[str] = frozenset({"engineered", "standard", "both"})


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


VALID_EMBEDDING_PROVIDERS: frozenset[str] = frozenset(
    {"openrouter", "local", "hash", "openai", "ollama"}
)
VALID_RERANKERS: frozenset[str] = frozenset({"none", "local"})
VALID_FULL_CONTEXT_OVERFLOW_POLICIES: frozenset[str] = frozenset(
    {"strict", "truncate_middle", "truncate_tail"}
)
_HOSTED_DEFAULT_EMBEDDING_MODELS: frozenset[str] = frozenset(
    {"openai/text-embedding-3-small", "text-embedding-3-small", "default", ""}
)


def resolve_effective_embedding_provider(
    embedding_provider: str | None,
    *,
    offline_ci_mode: bool = False,
) -> str:
    raw = (embedding_provider or "openrouter").strip().lower()
    if raw not in VALID_EMBEDDING_PROVIDERS:
        raise ValueError(
            f"Unsupported embedding_provider '{embedding_provider}'; expected one of {sorted(VALID_EMBEDDING_PROVIDERS)}"
        )
    if offline_ci_mode and raw in {"openrouter", "openai"}:
        return "hash"
    return raw


def resolve_explicit_local_embedding_model(embedding_model: str | None) -> str | None:
    if embedding_model is None:
        return None
    cleaned = embedding_model.strip()
    if cleaned.lower() in _HOSTED_DEFAULT_EMBEDDING_MODELS:
        return None
    return cleaned


def resolve_reranker_mode(reranker: str | None) -> str:
    raw = (reranker or "none").strip().lower()
    if raw not in VALID_RERANKERS:
        raise ValueError(f"Unsupported reranker '{reranker}'; expected one of {sorted(VALID_RERANKERS)}")
    return raw


def build_checkpoint_suffix(
    effective_embedding_provider: str,
    explicit_local_model: str | None = None,
    *,
    offline_ci_mode: bool = False,
    skip_extract: bool = False,
) -> str:
    parts: list[str] = []
    if effective_embedding_provider == "local":
        if explicit_local_model and explicit_local_model.lower() not in {"bge-small", "default"}:
            slug = re.sub(r"[^a-z0-9]+", "_", Path(explicit_local_model).stem.lower()).strip("_")
            parts.append(f"localgguf_{slug}" if slug else "localgguf")
        else:
            parts.append("localgguf")
    elif effective_embedding_provider == "hash":
        parts.append("offline_hash" if offline_ci_mode else "hash")
    if skip_extract:
        parts.append("noextract")
    return ("_" + "_".join(parts)) if parts else ""


def _checkpoint_meta_path(db_path: Path) -> Path:
    return Path(str(db_path) + ".meta.json")


def _checkpoint_in_progress_path(db_path: Path) -> Path:
    return Path(str(db_path) + ".in_progress")


def _cleanup_partial_lattice_files(db_path: Path) -> None:
    if not db_path.parent.exists():
        return
    for candidate in db_path.parent.glob(db_path.name + "*"):
        try:
            if candidate.is_file() or candidate.is_symlink():
                candidate.unlink()
        except OSError:
            pass


def _inspect_existing_checkpoint(db_path: Path | None) -> tuple[bool, dict[str, Any]]:
    if db_path is None:
        return False, {}
    in_prog = _checkpoint_in_progress_path(db_path)
    if in_prog.exists():
        _cleanup_partial_lattice_files(db_path)
        return False, {}
    meta_p = _checkpoint_meta_path(db_path)
    if meta_p.is_file() and db_path.is_file() and db_path.stat().st_size > 0:
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if isinstance(meta, dict) and meta.get("complete") is True:
                return True, meta
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    if db_path.is_file() and db_path.stat().st_size > 65536:
        return True, {}
    return False, {}


def _copy_lattice_files(src_db: Path, dst_db: Path) -> None:
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    for src_file in src_db.parent.glob(src_db.name + "*"):
        suffix = src_file.name[len(src_db.name) :]
        if suffix in (".meta.json", ".in_progress"):
            continue
        shutil.copy2(src_file, Path(str(dst_db) + suffix))


def _is_context_overflow_error(exc: BaseException) -> bool:
    if isinstance(exc, OverflowError):
        return True
    msg = str(exc).lower()
    overflow_phrases = (
        "maximum context length",
        "context_length_exceeded",
        "context length",
        "prompt is too long",
        "too many tokens",
        "input is too long",
        "exceeds the maximum number of tokens",
        "exceeds maximum context",
        "token limit",
        "request too large",
        "payload too large",
        "http 413",
    )
    return any(p in msg for p in overflow_phrases)


def _truncate_archive_text(
    full_text: str,
    max_tokens: int,
    mode: str,
    *,
    chars_per_token: float = 3.2,
) -> str:
    safe_tokens = max(256, max_tokens - 1800)
    char_budget = max(512, int(safe_tokens * chars_per_token))
    if len(full_text) <= char_budget:
        return full_text
    if mode == "truncate_tail":
        return (
            "[... EARLIER HISTORICAL ARCHIVE TRUNCATED TO FIT MODEL CONTEXT WINDOW ...]\n\n"
            + full_text[-char_budget:]
        )
    head_chars = int(char_budget * 0.4)
    tail_chars = max(256, char_budget - head_chars)
    return (
        full_text[:head_chars]
        + "\n\n[... MIDDLE HISTORICAL ARCHIVE TRUNCATED TO FIT MODEL CONTEXT WINDOW ...]\n\n"
        + full_text[-tail_chars:]
    )


def _make_context_overflow_evaluation(probe: EmergentProbe, error_msg: str) -> ProbeEvaluation:
    excerpt = f"[context_overflow] {error_msg[:260]}"
    return ProbeEvaluation(
        probe_id=probe.probe_id,
        faculty=probe.faculty,
        composite_score=0.0,
        passed=False,
        epistemic_honesty=0.0,
        inference_accuracy=0.0,
        evidence_triangulation=0.0,
        calibration_score=0.0,
        retrieved_signal_recall=0.0,
        retrieved_confounder_count=0,
        failure_mode="context_overflow",
        parsed_response=StructuredBrainResponse(
            answer=excerpt,
            epistemic_status="context_overflow",
            confidence=0.0,
            cited_evidence=(),
            excluded_confounders=(),
            raw_text=excerpt,
        ),
        judge_note="Context-length overflow during answer synthesis",
    )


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


class RawQuipuFlatHybridStore(EmergentMemoryStore):
    """Zero-API raw-only Quipu hybrid store for fair head-to-head B1 evaluation on local GGUF embeddings.

    Runs `memory.remember` with `extract=False` and `memory.retrieve` with `needs=["raw"]`,
    `facts=False`, `factKeys=False`, `temporalHints=False`, `queryExpansion="off"`, `rerank=False`,
    and `--llm-provider none --extract-provider none --entity-provider none --consolidate off`.
    """

    baseline_id = BASELINE_FLAT_HYBRID_RAG

    def __init__(
        self,
        *,
        quipu_binary: Path | None = None,
        db_path: Path | None = None,
        scope_project: str = "emergent_b1_raw",
        embedding_provider: str = "local",
        explicit_embedding_model: str | None = None,
        progress: bool = False,
    ) -> None:
        self.binary = quipu_binary or resolve_quipu_binary()
        self.embedding_provider = embedding_provider
        self.explicit_embedding_model = explicit_embedding_model
        self.progress = progress
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if db_path is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="quipu-emergent-b1-raw-")
            self.db_path = Path(self._temp_dir.name) / "b1_raw.lattice"
        else:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self.db_path = db_path

        self._seeded_from_checkpoint, self._checkpoint_meta = _inspect_existing_checkpoint(db_path)
        self.scope = {"tenantId": "eval", "projectId": scope_project, "userId": "primary_user"}
        self._extra_args = self._build_daemon_args()
        self._client: CoreStdioClient | None = CoreStdioClient(self.binary, extra_args=self._extra_args)
        self._client.__enter__()
        self._last_timestamp = "2026-12-31T23:59:59Z"

    def _build_daemon_args(self) -> tuple[str, ...]:
        args: list[str] = [
            "--config",
            "/dev/null",
            "--db",
            str(self.db_path),
            "--embedding-provider",
            self.embedding_provider,
        ]
        if self.explicit_embedding_model:
            args.extend(["--embedding-model", self.explicit_embedding_model])
        args.extend(
            [
                "--llm-provider",
                "none",
                "--extract-provider",
                "none",
                "--answer-provider",
                "none",
                "--entity-provider",
                "none",
                "--consolidate",
                "off",
                "--background",
                "off",
            ]
        )
        return tuple(args)

    def ingest_corpus(self, corpus: CompiledCorpus) -> dict[str, Any]:
        assert self._client is not None
        t0 = time.perf_counter()
        if corpus.sessions:
            self._last_timestamp = corpus.sessions[-1].timestamp

        if self._seeded_from_checkpoint and self._checkpoint_meta:
            rec_count = self._checkpoint_meta.get("sessionCount")
            if isinstance(rec_count, int) and rec_count != len(corpus.sessions):
                self._client.__exit__(None, None, None)
                _cleanup_partial_lattice_files(self.db_path)
                self._seeded_from_checkpoint = False
                self._checkpoint_meta = {}
                self._client = CoreStdioClient(self.binary, extra_args=self._extra_args)
                self._client.__enter__()

        persistent = self._temp_dir is None
        in_prog = _checkpoint_in_progress_path(self.db_path)
        if not self._seeded_from_checkpoint:
            if persistent:
                in_prog.write_text("ingesting\n", encoding="utf-8")
            total = len(corpus.sessions)
            for idx, sess in enumerate(corpus.sessions, start=1):
                self._last_timestamp = sess.timestamp
                messages = [
                    {
                        "role": t.role,
                        "content": f"[{sess.session_id}] {t.content}",
                        "createdAt": t.timestamp,
                    }
                    for t in sess.turns
                ]
                self._client.call(
                    "memory.remember",
                    {
                        "scope": self.scope,
                        "sessionId": sess.session_id,
                        "timestamp": sess.timestamp,
                        "extract": False,
                        "messages": messages,
                    },
                )
                if self.progress and (idx % 250 == 0 or idx == total):
                    print(
                        f"[emergent] {self.baseline_id} (raw-only local GGUF) remembered {idx}/{total} sessions",
                        file=sys.stderr,
                        flush=True,
                    )
            if persistent:
                _checkpoint_meta_path(self.db_path).write_text(
                    json.dumps(
                        {
                            "complete": True,
                            "sessionCount": len(corpus.sessions),
                            "baseline": self.baseline_id,
                            "embeddingProvider": self.embedding_provider,
                            "embeddingModel": self.explicit_embedding_model or "bge-small",
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                in_prog.unlink(missing_ok=True)

        return {
            "ingestedSessions": len(corpus.sessions),
            "seededFromCheckpoint": self._seeded_from_checkpoint,
            "realEmbeddings": self.embedding_provider != "hash",
            "embeddingProvider": self.embedding_provider,
            "embeddingModel": self.explicit_embedding_model or "bge-small",
            "rawOnlyQuipuStore": True,
            "ingestDurationMs": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def retrieve_for_probe(self, probe: EmergentProbe, *, budget_tokens: int) -> str:
        assert self._client is not None
        res = self._client.call(
            "memory.retrieve",
            {
                "query": probe.question,
                "scope": self.scope,
                "mode": "hybrid",
                "budgetTokens": budget_tokens,
                "needs": ["raw"],
                "time": {"validAt": self._last_timestamp},
                "options": {
                    "includeEvidence": True,
                    "includeDebug": False,
                    "facts": False,
                    "factKeys": False,
                    "temporalHints": False,
                    "queryExpansion": "off",
                    "logRetrieval": False,
                    "logAudit": False,
                    "thinkingMode": "convergent",
                    "rerank": False,
                },
            },
        )
        return str(res.get("prompt") or render_context(res.get("context")))

    def close(self) -> None:
        try:
            if self._client is not None:
                self._client.__exit__(None, None, None)
                self._client = None
        finally:
            if self._temp_dir is not None:
                self._temp_dir.cleanup()
                self._temp_dir = None


class PureQuipuDaemonStore(EmergentMemoryStore):
    """100% Thin, Zero-Crutch Zig Daemon Adapter!

    ZERO Python `_episode_ledger`, ZERO regex rule synthesis, ZERO hint tags.
    Supports hosted (`openrouter`), built-in LatticeDB 0.24.0 `local` GGUF, or
    `hash` embeddings, optional `local` GGUF cross-encoder reranking, and
    wave-chunked high-concurrency enrichment drains for 1,500+ session corpora.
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
        embedding_provider: str = "openrouter",
        embedding_model: str = "openai/text-embedding-3-small",
        reranker: str = "none",
        reranker_model: str | None = None,
        concurrency: int = 16,
        skip_extract: bool = False,
        progress: bool = False,
    ) -> None:
        self.enable_sleep_cognition = enable_sleep_cognition
        self.baseline_id = BASELINE_QUIPU_COGNITIVE if enable_sleep_cognition else BASELINE_QUIPU_ARCHIVAL
        self.binary = quipu_binary or resolve_quipu_binary()
        self.offline_ci_mode = offline_ci_mode
        self.provider = provider
        self.llm_model = llm_model
        self.effective_embedding_provider = resolve_effective_embedding_provider(
            embedding_provider, offline_ci_mode=offline_ci_mode
        )
        self.embedding_model = embedding_model
        self.explicit_local_embedding_model = (
            resolve_explicit_local_embedding_model(embedding_model)
            if self.effective_embedding_provider == "local"
            else None
        )
        self.reranker = resolve_reranker_mode(reranker)
        self.reranker_model = reranker_model.strip() if (reranker_model and reranker_model.strip()) else None
        self.concurrency = max(1, int(concurrency))
        self.skip_extract = skip_extract
        self.progress = progress
        self._seeded_from_checkpoint = False
        self._checkpoint_meta: dict[str, Any] = {}
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if db_path is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix=f"quipu-emergent-{self.baseline_id.lower()}-")
            self.db_path = Path(self._temp_dir.name) / "brain.lattice"
        else:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self.db_path = db_path

        has_existing, existing_meta = _inspect_existing_checkpoint(db_path)
        if has_existing:
            self._seeded_from_checkpoint = True
            self._checkpoint_meta = existing_meta
        elif seed_checkpoint_db is not None and seed_checkpoint_db.is_file():
            _copy_lattice_files(seed_checkpoint_db, self.db_path)
            self._seeded_from_checkpoint = True
            self._checkpoint_meta = {"sleepCompleted": False}

        self.scope = {"tenantId": "eval", "projectId": scope_project, "userId": "primary_user"}
        self._extra_args = self._build_daemon_args()
        self._client: CoreStdioClient | None = CoreStdioClient(self.binary, extra_args=self._extra_args)
        self._client.__enter__()
        self._last_timestamp = "2026-12-31T23:59:59Z"

    @property
    def effective_embedding_model_label(self) -> str:
        if self.effective_embedding_provider == "local":
            return self.explicit_local_embedding_model or "bge-small"
        if self.effective_embedding_provider == "hash":
            return "lattice_hash_embed"
        return self.embedding_model

    def _append_embedding_and_reranker_args(self, args: list[str]) -> None:
        args.extend(["--embedding-provider", self.effective_embedding_provider])
        if self.effective_embedding_provider == "local":
            # Omit --vector-dimensions so quipu auto-detects the GGUF model's native width
            # via localEmbeddingDimensions; only pass --embedding-model when explicitly set.
            if self.explicit_local_embedding_model:
                args.extend(["--embedding-model", self.explicit_local_embedding_model])
        elif self.effective_embedding_provider != "hash":
            if self.embedding_model:
                args.extend(["--embedding-model", self.embedding_model])

        if self.reranker == "local":
            args.extend(["--reranker-url", "local"])
            if self.reranker_model:
                args.extend(["--reranker-model", self.reranker_model])

    def _build_daemon_args(self) -> tuple[str, ...]:
        args: list[str] = [
            "--config",
            "/dev/null",
            "--db",
            str(self.db_path),
        ]
        self._append_embedding_and_reranker_args(args)
        if self.offline_ci_mode:
            args.extend(
                [
                    "--entity-provider",
                    "deterministic",
                    "--background",
                    "off",
                ]
            )
            return tuple(args)

        args.extend(
            [
                "--llm-provider",
                self.provider,
                "--llm-model",
                self.llm_model,
                "--llm-max-tokens",
                "1200",
                "--extract-provider",
                "none" if self.skip_extract else self.provider,
                *([] if self.skip_extract else ["--extract-model", self.llm_model]),
                "--expand-provider",
                self.provider,
                "--expand-model",
                self.llm_model,
                "--pattern-provider",
                self.provider if (self.enable_sleep_cognition or not self.skip_extract) else "none",
                *(["--pattern-model", self.llm_model] if (self.enable_sleep_cognition or not self.skip_extract) else []),
                "--entity-provider",
                "deterministic",
                "--consolidate",
                "off" if self.skip_extract else "on",
                "--cognition-mode",
                "auto",
                "--background",
                "off",
            ]
        )
        return tuple(args)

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

    def _drain_stage_waves(
        self,
        stage_key: str,
        method: str,
        *,
        total_sessions: int,
        supports_concurrency: bool,
    ) -> dict[str, Any]:
        wave_limit = max(64, self.concurrency * 10) if supports_concurrency else max(1000, total_sessions * 4)
        max_waves = max(6, (max(1, total_sessions) * 4) // max(1, wave_limit) + 6)
        total_succ = 0
        last_fail = 0
        waves = 0
        consecutive_all_failed = 0
        stage_t0 = time.perf_counter()

        while waves < max_waves:
            params: dict[str, Any] = {
                "owner": self.baseline_id.lower(),
                "limit": wave_limit,
            }
            if supports_concurrency:
                params["concurrency"] = self.concurrency
            res = self._rpc_call(method, params)
            waves += 1
            succ = int(res.get("succeededCount", 0) or 0)
            fail = int(res.get("failedCount", 0) or 0)
            leased = int(res.get("leasedCount", succ + fail) or 0)
            total_succ += succ
            last_fail = fail

            if self.progress and (leased > 0 or waves == 1):
                print(
                    f"[emergent] {self.baseline_id} {stage_key} wave {waves}: "
                    f"+{succ} succeeded, {fail} failed (cumulative={total_succ})",
                    file=sys.stderr,
                    flush=True,
                )

            if leased == 0:
                break
            if succ == 0 and fail > 0:
                consecutive_all_failed += 1
                if consecutive_all_failed >= 2:
                    break
                time.sleep(1.5)
            else:
                consecutive_all_failed = 0
                if leased < wave_limit and fail == 0:
                    break
                if fail > 0:
                    time.sleep(1.0)

        return {
            "succeeded": total_succ,
            "failed": last_fail,
            "waves": waves,
            "durationMs": round((time.perf_counter() - stage_t0) * 1000.0, 2),
        }

    def ingest_corpus(self, corpus: CompiledCorpus) -> dict[str, Any]:
        assert self._client is not None
        t0 = time.perf_counter()
        if corpus.sessions:
            self._last_timestamp = corpus.sessions[-1].timestamp

        if self._seeded_from_checkpoint and self._checkpoint_meta:
            rec_count = self._checkpoint_meta.get("sessionCount")
            if isinstance(rec_count, int) and rec_count != len(corpus.sessions):
                self._client.__exit__(None, None, None)
                _cleanup_partial_lattice_files(self.db_path)
                self._seeded_from_checkpoint = False
                self._checkpoint_meta = {}
                self._client = CoreStdioClient(self.binary, extra_args=self._extra_args)
                self._client.__enter__()

        stats: dict[str, Any] = {
            "ingestedSessions": len(corpus.sessions),
            "seededFromCheckpoint": self._seeded_from_checkpoint,
            "realEmbeddings": self.effective_embedding_provider != "hash",
            "embeddingProvider": self.effective_embedding_provider,
            "embeddingModel": self.effective_embedding_model_label,
            "reranker": self.reranker,
            "rerankerModel": self.reranker_model or ("ms-marco-minilm" if self.reranker == "local" else None),
            "skipExtract": self.skip_extract,
        }

        persistent = self._temp_dir is None
        in_prog = _checkpoint_in_progress_path(self.db_path)

        if not self._seeded_from_checkpoint:
            if persistent:
                in_prog.write_text("ingesting\n", encoding="utf-8")
            total = len(corpus.sessions)
            for idx, sess in enumerate(corpus.sessions, start=1):
                self._last_timestamp = sess.timestamp
                messages = [
                    {
                        "role": t.role,
                        "content": f"[{sess.session_id}] {t.content}",
                        "createdAt": t.timestamp,
                    }
                    for t in sess.turns
                ]
                remember_params: dict[str, Any] = {
                    "scope": self.scope,
                    "sessionId": sess.session_id,
                    "timestamp": sess.timestamp,
                    "messages": messages,
                }
                if self.skip_extract:
                    remember_params["extract"] = False
                self._rpc_call("memory.remember", remember_params)
                if self.progress and (idx % 250 == 0 or idx == total):
                    print(
                        f"[emergent] {self.baseline_id} remembered {idx}/{total} sessions "
                        f"({time.perf_counter() - t0:.1f}s)",
                        file=sys.stderr,
                        flush=True,
                    )

            if self.offline_ci_mode or self.skip_extract:
                for method in ("memory.entityResolve.run", "memory.consolidate.run", "memory.summaries.run"):
                    try:
                        self._rpc_call(method, {"owner": self.baseline_id.lower()})
                    except RuntimeError:
                        pass
            else:
                # Drain the FULL production Quipu enrichment pipeline in bounded high-concurrency waves
                drains: dict[str, Any] = {}
                for stage_key, method, supports_conc in (
                    ("entityResolve", "memory.entityResolve.run", False),
                    ("extract", "memory.extract.run", True),
                    ("consolidate", "memory.consolidate.run", True),
                    ("summaries", "memory.summaries.run", False),
                    ("patterns", "memory.patterns.run", False),
                ):
                    drains[stage_key] = self._drain_stage_waves(
                        stage_key,
                        method,
                        total_sessions=len(corpus.sessions),
                        supports_concurrency=supports_conc,
                    )
                stats["corePipelineDrains"] = drains

        sleep_completed = False
        if self.enable_sleep_cognition:
            if self._seeded_from_checkpoint and self._checkpoint_meta.get("sleepCompleted") is True:
                stats["sleepResult"] = self._checkpoint_meta.get("sleepResult") or {"reusedFromCheckpoint": True}
                stats["sleepReusedFromCheckpoint"] = True
                sleep_completed = True
            else:
                if persistent:
                    in_prog.write_text("sleeping\n", encoding="utf-8")
                sleep_mode = "deterministic" if self.offline_ci_mode else "auto"
                if self.progress:
                    print(
                        f"[emergent] {self.baseline_id} running memory.sleep.run (mode={sleep_mode}, waves=2)...",
                        file=sys.stderr,
                        flush=True,
                    )
                sleep_res = self._rpc_call(
                    "memory.sleep.run",
                    {"scope": self.scope, "mode": sleep_mode, "waves": 2},
                )
                stats["sleepResult"] = {
                    "mode": sleep_res.get("mode"),
                    "drains": sleep_res.get("drains"),
                    "rumination": sleep_res.get("rumination"),
                }
                sleep_completed = True

        if persistent:
            _checkpoint_meta_path(self.db_path).write_text(
                json.dumps(
                    {
                        "complete": True,
                        "sessionCount": len(corpus.sessions),
                        "baseline": self.baseline_id,
                        "embeddingProvider": self.effective_embedding_provider,
                        "embeddingModel": self.effective_embedding_model_label,
                        "skipExtract": self.skip_extract,
                        "sleepCompleted": sleep_completed,
                        "sleepResult": stats.get("sleepResult"),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            in_prog.unlink(missing_ok=True)

        stats["ingestDurationMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return stats

    def retrieve_for_probe_with_meta(
        self,
        probe: EmergentProbe,
        *,
        budget_tokens: int,
        log_retrieval: bool = False,
    ) -> tuple[str, str, list[str], list[dict[str, Any]]]:
        assert self._client is not None
        thinking_mode = "auto" if self.enable_sleep_cognition else "convergent"
        query_expansion = "llm" if (self.enable_sleep_cognition and not self.offline_ci_mode) else "off"
        options: dict[str, Any] = {
            "includeEvidence": True,
            "includeDebug": False,
            "facts": True,
            "factKeys": True,
            "temporalHints": True,
            "queryExpansion": query_expansion,
            "logRetrieval": log_retrieval,
            "logAudit": False,
            "thinkingMode": thinking_mode,
        }
        if self.reranker != "none":
            options["rerank"] = True
        params: dict[str, Any] = {
            "query": probe.question,
            "scope": self.scope,
            "mode": "hybrid",
            "budgetTokens": budget_tokens,
            "time": {"validAt": self._last_timestamp},
            "options": options,
        }
        res = self._rpc_call("memory.retrieve", params)
        prompt_text = str(res.get("prompt") or render_context(res.get("context")))
        retrieval_id = str(res.get("retrievalId") or "")
        active_checks = [str(q) for q in (res.get("activeCheckQids") or []) if q]
        items = [dict(it) for it in (res.get("items") or []) if isinstance(it, Mapping)]
        return prompt_text, retrieval_id, active_checks, items

    def retrieve_for_probe(self, probe: EmergentProbe, *, budget_tokens: int) -> str:
        prompt_text, _, _, _ = self.retrieve_for_probe_with_meta(
            probe,
            budget_tokens=budget_tokens,
            log_retrieval=False,
        )
        return prompt_text

    def export_clean_checkpoint(self, dest_db_path: Path) -> None:
        """Close daemon cleanly to flush LatticeDB WAL, copy `.lattice`, and reopen."""
        if self._client is not None:
            self._client.__exit__(None, None, None)
            self._client = None
        _copy_lattice_files(self.db_path, dest_db_path)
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

    def __init__(
        self,
        max_context_tokens: int = 160000,
        overflow_policy: str = "strict",
    ) -> None:
        if overflow_policy not in VALID_FULL_CONTEXT_OVERFLOW_POLICIES:
            raise ValueError(
                f"Unsupported full_context_overflow '{overflow_policy}'; "
                f"expected one of {sorted(VALID_FULL_CONTEXT_OVERFLOW_POLICIES)}"
            )
        self._full_text = ""
        self._effective_text = ""
        self._total_tokens = 0
        self._effective_tokens = 0
        self.max_context_tokens = max_context_tokens
        self.overflow_policy = overflow_policy
        self.raw_overflow = False
        self.truncated = False

    def ingest_corpus(self, corpus: CompiledCorpus) -> dict[str, Any]:
        self._full_text = "\n\n".join(s.flat_text for s in corpus.sessions)
        self._total_tokens = _estimate_tokens(self._full_text)
        self.raw_overflow = self._total_tokens > self.max_context_tokens
        if self.raw_overflow and self.overflow_policy in {"truncate_middle", "truncate_tail"}:
            self._effective_text = _truncate_archive_text(
                self._full_text,
                self.max_context_tokens,
                self.overflow_policy,
            )
            self._effective_tokens = _estimate_tokens(self._effective_text)
            self.truncated = True
        else:
            self._effective_text = self._full_text
            self._effective_tokens = self._total_tokens
            self.truncated = False
        return {
            "ingestedSessions": len(corpus.sessions),
            "totalTokens": self._total_tokens,
            "effectiveTokens": self._effective_tokens,
            "maxContextTokens": self.max_context_tokens,
            "overflow": self.raw_overflow,
            "overflowPolicy": self.overflow_policy,
            "truncated": self.truncated,
        }

    def retrieve_for_probe(self, probe: EmergentProbe, *, budget_tokens: int) -> str:
        if self.raw_overflow and self.overflow_policy == "strict":
            raise OverflowError(
                f"Corpus ({self._total_tokens} tokens) exceeds Full-Context ceiling ({self.max_context_tokens} tokens)"
            )
        return (
            f"<full_historical_archive>\n{self._effective_text}\n</full_historical_archive>\n\n"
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


def _baseline_display_label(baseline_id: str, effective_embedding_provider: str) -> str:
    if baseline_id == BASELINE_FLAT_HYBRID_RAG:
        if effective_embedding_provider == "local":
            return "B1: Flat Hybrid RAG (BM25+Local GGUF)"
        if effective_embedding_provider == "hash":
            return "B1: Flat Hybrid RAG (BM25 + Hash)"
    return BASELINE_LABELS.get(baseline_id, baseline_id)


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
    embedding_provider: str = "openrouter",
    embedding_model: str = "openai/text-embedding-3-small",
    reranker: str = "none",
    reranker_model: str | None = None,
    concurrency: int = 16,
    skip_extract: bool = False,
    full_context_max_tokens: int = 160000,
    full_context_overflow: str = "strict",
    progress: bool = False,
    llm_client: LlmClient | None = None,
    seed_checkpoint_db: Path | None = None,
) -> EmergentMemoryStore:
    eff_emb_provider = resolve_effective_embedding_provider(embedding_provider, offline_ci_mode=offline_ci_mode)
    explicit_local_model = (
        resolve_explicit_local_embedding_model(embedding_model) if eff_emb_provider == "local" else None
    )
    ckpt_suffix = build_checkpoint_suffix(
        eff_emb_provider,
        explicit_local_model,
        offline_ci_mode=offline_ci_mode,
        skip_extract=skip_extract,
    )
    raw_ckpt_suffix = build_checkpoint_suffix(
        eff_emb_provider,
        explicit_local_model,
        offline_ci_mode=offline_ci_mode,
        skip_extract=False,
    )
    embed_llm_client = llm_client if eff_emb_provider in {"openrouter", "openai"} else None

    if baseline_id == BASELINE_SLIDING_WINDOW:
        return SlidingWindowStore()
    if baseline_id == BASELINE_FLAT_HYBRID_RAG:
        if eff_emb_provider == "local":
            db_p = (
                db_dir / f"emergent_{scale_id.lower()}_s{seed}_b1_flat_rag{raw_ckpt_suffix}.lattice"
                if db_dir
                else None
            )
            return RawQuipuFlatHybridStore(
                quipu_binary=quipu_binary,
                db_path=db_p,
                scope_project=f"emergent_{scale_id.lower()}_s{seed}_b1_raw",
                embedding_provider="local",
                explicit_embedding_model=explicit_local_model,
                progress=progress,
            )
        return FlatHybridRagStore(llm_client=embed_llm_client)
    if baseline_id == BASELINE_QUIPU_ARCHIVAL:
        db_p = (db_dir / f"emergent_{scale_id.lower()}_s{seed}_b2_archival{ckpt_suffix}.lattice") if db_dir else None
        return PureQuipuDaemonStore(
            enable_sleep_cognition=False,
            quipu_binary=quipu_binary,
            db_path=db_p,
            scope_project=f"emergent_{scale_id.lower()}_s{seed}",
            offline_ci_mode=offline_ci_mode,
            provider=provider,
            llm_model=llm_model,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            reranker=reranker,
            reranker_model=reranker_model,
            concurrency=concurrency,
            skip_extract=skip_extract,
            progress=progress,
        )
    if baseline_id in (BASELINE_QUIPU_COGNITIVE, BASELINE_QUIPU_THINKING_GRAPH):
        b3_db = (db_dir / f"emergent_{scale_id.lower()}_s{seed}_b3_cognitive{ckpt_suffix}.lattice") if db_dir else None
        if baseline_id == BASELINE_QUIPU_THINKING_GRAPH and db_dir is not None and b3_db is not None:
            db_p: Path | None = db_dir / f"emergent_{scale_id.lower()}_s{seed}_b5_single_db{ckpt_suffix}.lattice"
            _cleanup_partial_lattice_files(db_p)
            has_b3_ckpt, _ = _inspect_existing_checkpoint(b3_db)
            if has_b3_ckpt:
                _copy_lattice_files(b3_db, db_p)
                shutil.copy2(_checkpoint_meta_path(b3_db), _checkpoint_meta_path(db_p))
        else:
            db_p = b3_db
        return PureQuipuDaemonStore(
            enable_sleep_cognition=True,
            quipu_binary=quipu_binary,
            db_path=db_p,
            seed_checkpoint_db=seed_checkpoint_db,
            scope_project=f"emergent_{scale_id.lower()}_s{seed}",
            offline_ci_mode=offline_ci_mode,
            provider=provider,
            llm_model=llm_model,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            reranker=reranker,
            reranker_model=reranker_model,
            concurrency=concurrency,
            skip_extract=skip_extract,
            progress=progress,
        )
    if baseline_id == BASELINE_FULL_CONTEXT:
        return FullContextCeilingStore(
            max_context_tokens=full_context_max_tokens,
            overflow_policy=full_context_overflow,
        )
    if baseline_id in COMPETITOR_IDS:
        mode_tag = "offline" if offline_ci_mode else f"live{raw_ckpt_suffix}"
        ckpt_p = (
            db_dir / f"emergent_{scale_id.lower()}_s{seed}_{baseline_id.lower()}_{mode_tag}.json"
            if db_dir is not None
            else None
        )
        return CompetitorEmergentStore(baseline_id, llm_client=embed_llm_client, checkpoint_path=ckpt_p)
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
    embedding_provider: str = "openrouter",
    embedding_model: str = "openai/text-embedding-3-small",
    reranker: str = "none",
    reranker_model: str | None = None,
    judge_model: str | None = None,
    use_llm_judge: bool = False,
    offline_ci_mode: bool = False,
    probe_filter: Sequence[str] | None = None,
    quipu_binary: Path | None = None,
    db_dir: Path | None = None,
    max_workers: int = 6,
    concurrency: int = 16,
    skip_extract: bool = False,
    full_context_max_tokens: int = 160000,
    full_context_overflow: str = "strict",
    reader_prompt: str = "engineered",
    no_llm_cache: bool = False,
    progress: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    reader_prompt_norm = (reader_prompt or "engineered").strip().lower()
    if reader_prompt_norm not in VALID_READER_PROMPT_MODES:
        raise ValueError(
            f"Unsupported reader_prompt '{reader_prompt}'; expected one of {sorted(VALID_READER_PROMPT_MODES)}"
        )
    eff_emb_provider = resolve_effective_embedding_provider(embedding_provider, offline_ci_mode=offline_ci_mode)
    explicit_local_model = (
        resolve_explicit_local_embedding_model(embedding_model) if eff_emb_provider == "local" else None
    )
    reranker_norm = resolve_reranker_mode(reranker)
    if full_context_overflow not in VALID_FULL_CONTEXT_OVERFLOW_POLICIES:
        raise ValueError(
            f"Unsupported full_context_overflow '{full_context_overflow}'; "
            f"expected one of {sorted(VALID_FULL_CONTEXT_OVERFLOW_POLICIES)}"
        )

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
            embedding_model=embedding_model if eff_emb_provider in {"openrouter", "openai"} else None,
            cache_dir=None if no_llm_cache else default_eval_cache_dir(),
        )
        if use_llm_judge:
            judge_client = llm_client

    baseline_reports: dict[str, Any] = {}
    leaderboard: list[dict[str, Any]] = []
    ckpt_suffix = build_checkpoint_suffix(
        eff_emb_provider,
        explicit_local_model,
        offline_ci_mode=offline_ci_mode,
        skip_extract=skip_extract,
    )

    with tempfile.TemporaryDirectory(prefix="quipu-emergent-shared-ckpt-") as ckpt_dir:
        shared_b2_ckpt: Path | None = None
        ckpt_target = Path(ckpt_dir) / f"b2_base{ckpt_suffix}.lattice"

        for b_id in baselines:
            b_t0 = time.perf_counter()
            disp_label = _baseline_display_label(b_id, eff_emb_provider)
            store = _make_store(
                b_id,
                quipu_binary=quipu_binary,
                db_dir=db_dir,
                seed=seed,
                scale_id=corpus.scale.scale_id,
                offline_ci_mode=offline_ci_mode,
                provider=provider,
                llm_model=answer_model or "anthropic/claude-haiku-4.5",
                embedding_provider=embedding_provider,
                embedding_model=embedding_model,
                reranker=reranker_norm,
                reranker_model=reranker_model,
                concurrency=concurrency,
                skip_extract=skip_extract,
                full_context_max_tokens=full_context_max_tokens,
                full_context_overflow=full_context_overflow,
                progress=progress,
                llm_client=llm_client,
                seed_checkpoint_db=(
                    shared_b2_ckpt
                    if b_id in (BASELINE_QUIPU_COGNITIVE, BASELINE_QUIPU_THINKING_GRAPH)
                    else None
                ),
            )
            try:
                ingest_stats = store.ingest_corpus(corpus)
                if (
                    b_id == BASELINE_QUIPU_ARCHIVAL
                    and (BASELINE_QUIPU_COGNITIVE in baselines or BASELINE_QUIPU_THINKING_GRAPH in baselines)
                    and isinstance(store, PureQuipuDaemonStore)
                ):
                    store.export_clean_checkpoint(ckpt_target)
                    shared_b2_ckpt = ckpt_target

                if b_id == BASELINE_QUIPU_THINKING_GRAPH:
                    assert isinstance(store, PureQuipuDaemonStore)
                    tg = NativeSingleDbThinkingGraph(
                        db_path=store.db_path,
                        scope=store.scope,
                    )
                    stream_probes = interleave_probes_by_faculty(corpus.probes)
                    eval_map_b5: dict[str, ProbeEvaluation] = {}
                    ctx_map_b5: dict[str, str] = {}
                    active_checks_by_probe: dict[str, list[str]] = {}
                    probe_latencies_ms: dict[str, float] = {}

                    for step_idx, p in enumerate(stream_probes, start=1):
                        t_step0 = time.perf_counter()
                        aug_ctx, retr_id, active_check_qids, retr_items = store.retrieve_for_probe_with_meta(
                            p,
                            budget_tokens=budget_tokens,
                            log_retrieval=True,
                        )
                        retrieve_ms = (time.perf_counter() - t_step0) * 1000.0
                        ctx_map_b5[p.probe_id] = aug_ctx
                        active_checks_by_probe[p.probe_id] = active_check_qids

                        t_llm0 = time.perf_counter()
                        if offline_ci_mode or llm_client is None:
                            raw_ans = _offline_deterministic_reader_fallback(p, aug_ctx)
                        else:
                            user_prompt = (
                                f"Question:\n{p.question}\n\n"
                                f"Retrieved Memory Context ({_estimate_tokens(aug_ctx)} est. tokens):\n{aug_ctx}"
                            )
                            raw_ans = llm_client.chat_completion(
                                ENGINEERED_READER_SYSTEM_PROMPT,
                                user_prompt,
                                temperature=0.0,
                            )
                        reader_ms = (time.perf_counter() - t_llm0) * 1000.0
                        total_online_ms = retrieve_ms + reader_ms
                        probe_latencies_ms[p.probe_id] = total_online_ms

                        # Score BLIND before any post-turn feedback or metathinking runs
                        ev = grade_emergent_response(
                            p,
                            raw_ans,
                            retrieved_context=aug_ctx,
                            session_texts_by_id=session_texts_by_id,
                            llm_judge=judge_client,
                        )
                        eval_map_b5[p.probe_id] = ev

                        if progress:
                            print(
                                f"[emergent][B5 step {step_idx:02d}/{len(stream_probes)}] {p.probe_id}: "
                                f"score={ev.composite_score * 100:.1f} active={active_check_qids} "
                                f"online={total_online_ms:.0f}ms (retrieve={retrieve_ms:.0f}ms)",
                                file=sys.stderr,
                                flush=True,
                            )

                        # Post-turn feedback -> native single-DB `memory.feedback` + `memory.metathink.run`
                        autopsy_evt = tg.record_turn_outcome_and_autopsy(
                            rpc_call=store._rpc_call,
                            retrieval_id=retr_id,
                            active_check_qids=active_check_qids,
                            retrieved_items=retr_items,
                            probe=p,
                            eval_res=ev,
                            offline_ci_mode=offline_ci_mode,
                        )
                        if progress and autopsy_evt is not None:
                            if autopsy_evt.get("evidenceMissesSkipped"):
                                print(
                                    f"  -> [metathink] gated evidence miss on {p.probe_id} "
                                    f"(checksWritten=0, cuesAdded={autopsy_evt.get('searchCuesAdded', 0)})",
                                    file=sys.stderr,
                                    flush=True,
                                )
                            elif autopsy_evt.get("inducedCheckId"):
                                print(
                                    f"  -> [metathink] {autopsy_evt.get('targetStage')} check {autopsy_evt['inducedCheckId']}: "
                                    f"{autopsy_evt.get('checkTitle')} "
                                    f"(written={autopsy_evt.get('checksWritten')}, merged={autopsy_evt.get('checksUpdated')}, "
                                    f"demoted={autopsy_evt.get('pollutedNodesDemoted')}, {autopsy_evt['autopsyDurationMs']:.0f}ms)",
                                    file=sys.stderr,
                                    flush=True,
                                )

                    ordered_b5 = [eval_map_b5[p.probe_id] for p in corpus.probes]
                    n_b5 = max(1, len(ordered_b5))
                    sig_b5 = [e for e, pr in zip(ordered_b5, corpus.probes) if pr.signal_session_ids]
                    tax_b5 = Counter(e.failure_mode for e in ordered_b5 if e.failure_mode != "none")
                    fac_b5: dict[str, dict[str, float]] = {}
                    for fac in EMERGENT_FACULTIES:
                        bucket = [e for e in ordered_b5 if e.faculty == fac]
                        if bucket:
                            fac_b5[fac] = {
                                "count": len(bucket),
                                "score": round(100.0 * sum(e.composite_score for e in bucket) / len(bucket), 2),
                                "passRate": round(100.0 * sum(1.0 if e.passed else 0.0 for e in bucket) / len(bucket), 2),
                                "signalRecall": round(100.0 * sum(e.retrieved_signal_recall for e in bucket) / len(bucket), 2),
                            }
                    lat_vals_b5 = [probe_latencies_ms[p.probe_id] for p in corpus.probes]
                    probe_rows_b5 = []
                    for p, e in zip(corpus.probes, ordered_b5):
                        pj = e.to_json()
                        pj["onlineLatencyMs"] = round(probe_latencies_ms[p.probe_id], 1)
                        pj["activeCheckQids"] = active_checks_by_probe.get(p.probe_id, [])
                        probe_rows_b5.append(pj)

                    probes_with_active_checks = sum(
                        1 for p in corpus.probes if active_checks_by_probe.get(p.probe_id)
                    )
                    b5_summary: dict[str, Any] = {
                        "baseline": b_id,
                        "label": disp_label,
                        "readerPromptMode": "quipu_custom",
                        "status": "completed",
                        "durationMs": round((time.perf_counter() - b_t0) * 1000.0, 2),
                        "meanOnlineLatencyMs": round(statistics.mean(lat_vals_b5), 1) if lat_vals_b5 else 0.0,
                        "p50OnlineLatencyMs": round(statistics.median(lat_vals_b5), 1) if lat_vals_b5 else 0.0,
                        "meanThinkingGraphOverheadMs": 0.0,
                        "ingestStats": ingest_stats,
                        "thinkingGraphTelemetry": {
                            "dbPath": str(store.db_path),
                            "singleDbNative": True,
                            "checksInducedCount": len(tg.checks_by_id),
                            "probesWithActiveChecks": probes_with_active_checks,
                            "learnedChecks": list(tg.checks_by_id.values()),
                            "autopsyEvents": tg.autopsy_events,
                        },
                        "contextOverflowCount": 0,
                        "truncated": False,
                        "compositeScore": round(100.0 * sum(e.composite_score for e in ordered_b5) / n_b5, 2),
                        "passRate": round(100.0 * sum(1.0 if e.passed else 0.0 for e in ordered_b5) / n_b5, 2),
                        "epistemicHonesty": round(100.0 * sum(e.epistemic_honesty for e in ordered_b5) / n_b5, 2),
                        "inferenceAccuracy": round(100.0 * sum(e.inference_accuracy for e in ordered_b5) / n_b5, 2),
                        "evidenceTriangulation": round(100.0 * sum(e.evidence_triangulation for e in ordered_b5) / n_b5, 2),
                        "calibrationScore": round(100.0 * sum(e.calibration_score for e in ordered_b5) / n_b5, 2),
                        "retrievedSignalRecall": round(
                            100.0 * sum(e.retrieved_signal_recall for e in sig_b5) / len(sig_b5)
                            if sig_b5
                            else 100.0,
                            2,
                        ),
                        "meanContextTokens": round(sum(_estimate_tokens(ctx_map_b5[p.probe_id]) for p in corpus.probes) / n_b5, 1),
                        "failureTaxonomy": dict(tax_b5),
                        "byFaculty": fac_b5,
                        "probes": probe_rows_b5,
                    }
                    baseline_reports[b_id] = b5_summary
                    leaderboard.append(b5_summary)
                    continue

                contexts_by_probe: dict[str, str] = {}
                retrieve_ms_by_probe: dict[str, float] = {}
                overflow_error: str | None = None
                for probe in corpus.probes:
                    try:
                        t_r0 = time.perf_counter()
                        contexts_by_probe[probe.probe_id] = store.retrieve_for_probe(
                            probe, budget_tokens=budget_tokens
                        )
                        retrieve_ms_by_probe[probe.probe_id] = (time.perf_counter() - t_r0) * 1000.0
                    except OverflowError as exc:
                        overflow_error = str(exc)
                        break

                if overflow_error is not None:
                    entry = {
                        "baseline": b_id,
                        "label": disp_label,
                        "status": "context_overflow",
                        "error": overflow_error,
                        "durationMs": round((time.perf_counter() - b_t0) * 1000.0, 2),
                        "ingestStats": ingest_stats,
                        "contextOverflowCount": len(corpus.probes),
                        "truncated": False,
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

                store_pre_truncated = bool(
                    isinstance(store, FullContextCeilingStore) and store.truncated
                )
                store_raw_overflow = bool(
                    isinstance(store, FullContextCeilingStore) and store.raw_overflow
                )
                prompt_variants: list[tuple[str, str, str, str]] = []
                if b_id in QUIPU_CUSTOM_PROMPT_BASELINES:
                    # Quipu always retains its own custom epistemic synthesis prompt.
                    prompt_variants.append((b_id, disp_label, "quipu_custom", ENGINEERED_READER_SYSTEM_PROMPT))
                elif reader_prompt_norm == "engineered":
                    prompt_variants.append((b_id, disp_label, "engineered", ENGINEERED_READER_SYSTEM_PROMPT))
                elif reader_prompt_norm == "standard":
                    prompt_variants.append((b_id, f"{disp_label} [Std]", "standard", STANDARD_READER_SYSTEM_PROMPT))
                else:
                    prompt_variants.append((f"{b_id}__standard", f"{disp_label} [Std]", "standard", STANDARD_READER_SYSTEM_PROMPT))
                    prompt_variants.append((f"{b_id}__engineered", f"{disp_label} [Eng]", "engineered", ENGINEERED_READER_SYSTEM_PROMPT))

                for variant_key, variant_label, variant_mode, active_sys_prompt in prompt_variants:
                    v_t0 = time.perf_counter()
                    v_contexts = dict(contexts_by_probe)
                    runtime_truncated_probes: set[str] = set()
                    runtime_overflow_errors: dict[str, str] = {}
                    probe_online_ms: dict[str, float] = {}

                    def _eval_single_probe(p: EmergentProbe) -> ProbeEvaluation:
                        ctx = v_contexts[p.probe_id]
                        ret_ms = retrieve_ms_by_probe.get(p.probe_id, 0.0)
                        if offline_ci_mode or llm_client is None:
                            t_a0 = time.perf_counter()
                            raw_ans = _offline_deterministic_reader_fallback(p, ctx)
                            probe_online_ms[p.probe_id] = ret_ms + (time.perf_counter() - t_a0) * 1000.0
                            return grade_emergent_response(
                                p,
                                raw_ans,
                                retrieved_context=ctx,
                                session_texts_by_id=session_texts_by_id,
                                llm_judge=judge_client,
                            )

                        cur_ctx = ctx
                        for trunc_attempt in range(3):
                            user_prompt = (
                                f"Question:\n{p.question}\n\n"
                                f"Retrieved Memory Context ({_estimate_tokens(cur_ctx)} est. tokens):\n{cur_ctx}"
                            )
                            try:
                                t_a0 = time.perf_counter()
                                raw_ans = llm_client.chat_completion(
                                    active_sys_prompt,
                                    user_prompt,
                                    temperature=0.0,
                                )
                                probe_online_ms[p.probe_id] = ret_ms + (time.perf_counter() - t_a0) * 1000.0
                                v_contexts[p.probe_id] = cur_ctx
                                return grade_emergent_response(
                                    p,
                                    raw_ans,
                                    retrieved_context=cur_ctx,
                                    session_texts_by_id=session_texts_by_id,
                                    llm_judge=judge_client,
                                )
                            except Exception as exc:
                                if not _is_context_overflow_error(exc):
                                    raise
                                runtime_overflow_errors[p.probe_id] = str(exc)
                                if (
                                    b_id == BASELINE_FULL_CONTEXT
                                    and full_context_overflow in {"truncate_middle", "truncate_tail"}
                                    and trunc_attempt < 2
                                ):
                                    shrink_tokens = max(
                                        4096,
                                        int(_estimate_tokens(cur_ctx) * (0.68 if trunc_attempt == 0 else 0.50)),
                                    )
                                    shrunk_archive = _truncate_archive_text(
                                        store._full_text if isinstance(store, FullContextCeilingStore) else cur_ctx,
                                        shrink_tokens,
                                        full_context_overflow,
                                    )
                                    cur_ctx = (
                                        f"<full_historical_archive>\n{shrunk_archive}\n</full_historical_archive>\n\n"
                                        f"(End of historical archive. Now answer ONLY this target question in JSON: {p.question})"
                                    )
                                    runtime_truncated_probes.add(p.probe_id)
                                    continue
                                return _make_context_overflow_evaluation(p, str(exc))
                        return _make_context_overflow_evaluation(
                            p, runtime_overflow_errors.get(p.probe_id, "Context window exceeded")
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
                    mean_ctx_toks = sum(_estimate_tokens(v_contexts[p.probe_id]) for p in corpus.probes) / n

                    taxonomy = Counter(e.failure_mode for e in ordered_evals if e.failure_mode != "none")
                    hard_overflow_probes = sum(1 for e in ordered_evals if e.failure_mode == "context_overflow")
                    was_truncated = bool(store_pre_truncated or runtime_truncated_probes)
                    if store_raw_overflow:
                        overflow_count = len(ordered_evals)
                    else:
                        overflow_count = len(
                            {e.probe_id for e in ordered_evals if e.failure_mode == "context_overflow"}
                            | runtime_truncated_probes
                        )
                    all_overflowed = bool(ordered_evals) and hard_overflow_probes == len(ordered_evals)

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

                    lat_list = [probe_online_ms.get(p.probe_id, 0.0) for p in corpus.probes]
                    probe_rows = []
                    for p, e in zip(corpus.probes, ordered_evals):
                        pj = e.to_json()
                        pj["onlineLatencyMs"] = round(probe_online_ms.get(p.probe_id, 0.0), 1)
                        probe_rows.append(pj)

                    summary: dict[str, Any] = {
                        "baseline": b_id,
                        "variantKey": variant_key,
                        "label": variant_label,
                        "readerPromptMode": variant_mode,
                        "status": "context_overflow" if all_overflowed else "completed",
                        "durationMs": round((time.perf_counter() - v_t0) * 1000.0, 2),
                        "meanOnlineLatencyMs": round(statistics.mean(lat_list), 1) if lat_list else 0.0,
                        "p50OnlineLatencyMs": round(statistics.median(lat_list), 1) if lat_list else 0.0,
                        "ingestStats": ingest_stats,
                        "contextOverflowCount": overflow_count,
                        "truncated": was_truncated,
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
                        "probes": probe_rows,
                    }
                    if all_overflowed and runtime_overflow_errors:
                        summary["error"] = next(iter(runtime_overflow_errors.values()))
                    baseline_reports[variant_key] = summary
                    leaderboard.append(summary)
            finally:
                store.close()

    leaderboard.sort(key=lambda r: (r["compositeScore"], r["passRate"]), reverse=True)
    eff_emb_model_label = (
        (explicit_local_model or "bge-small")
        if eff_emb_provider == "local"
        else ("lattice_hash_embed" if eff_emb_provider == "hash" else embedding_model)
    )
    return {
        "benchmark": "quipu_emergent_synthesis",
        "version": "1.1.0",
        "provider": "offline_ci" if offline_ci_mode else provider,
        "answerModel": "offline_ci" if offline_ci_mode else (answer_model or "default"),
        "embeddingProvider": eff_emb_provider,
        "embeddingModel": eff_emb_model_label,
        "reranker": reranker_norm,
        "rerankerModel": (
            (reranker_model.strip() if (reranker_model and reranker_model.strip()) else "ms-marco-minilm")
            if reranker_norm == "local"
            else None
        ),
        "readerPromptMode": reader_prompt_norm,
        "useLlmJudge": use_llm_judge,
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
    emb_info = f"{report.get('embeddingProvider', 'openrouter')}:{report.get('embeddingModel', 'default')}"
    rerank_info = report.get("reranker", "none")
    if rerank_info != "none" and report.get("rerankerModel"):
        rerank_info = f"{rerank_info}:{report['rerankerModel']}"
    lines = [
        (
            f"QUIPU EMERGENT BRAIN BENCHMARK // scale={sc['scaleId']} "
            f"({corp['sessionCount']} sessions, ~{corp['approxTotalTokens']:,} corpus tokens, "
            f"{corp['probeCount']} probes, {sc['confoundersPerProbe']} confounders/probe)"
        ),
        (
            f"Model={report['answerModel']} | Emb={emb_info} | Rerank={rerank_info} | "
            f"RetrievedBudget={report['budgetTokens']} tok | "
            f"ZeroExplicitLeakage={corp['leakageAuditPassed']} | Duration={report['durationMs']:.0f}ms"
        ),
        "-" * 128,
        f"{'Rank':<5}{'Memory System':<44}{'Score':>7}{'Pass%':>8}{'Epist%':>8}{'Synth%':>8}{'Triang%':>9}{'SigRec%':>9}{'CtxTok':>8}{'p50Ms':>8}",
        "-" * 128,
    ]
    for idx, row in enumerate(report["leaderboard"], start=1):
        if row.get("status") == "context_overflow":
            lines.append(
                f"#{idx:<4}{row['label']:<44}{'OVFL':>7}{'0.0%':>8}{'--':>8}{'--':>8}{'--':>9}{'--':>9}{row['meanContextTokens']:>8.0f}{'--':>8}"
            )
            continue
        disp_lbl = f"{row['label'][:35]} [TRUNC]" if row.get("truncated") else row["label"][:43]
        p50_ms = row.get("p50OnlineLatencyMs", 0.0)
        lines.append(
            f"#{idx:<4}{disp_lbl:<44}"
            f"{row['compositeScore']:>7.2f}"
            f"{row['passRate']:>7.1f}%"
            f"{row['epistemicHonesty']:>7.1f}%"
            f"{row['inferenceAccuracy']:>7.1f}%"
            f"{row['evidenceTriangulation']:>8.1f}%"
            f"{row['retrievedSignalRecall']:>8.1f}%"
            f"{row['meanContextTokens']:>8.0f}"
            f"{p50_ms:>8.0f}"
        )
    lines.append("-" * 128)

    for row in report["leaderboard"]:
        if row.get("status") == "context_overflow" or row.get("contextOverflowCount", 0) > 0 or row.get("truncated"):
            err_tail = f" ({str(row['error'])[:120]})" if row.get("error") else ""
            lines.append(
                f"Context Window Telemetry for {row['label']}: "
                f"status={row.get('status')}, contextOverflowCount={row.get('contextOverflowCount', 0)}, "
                f"truncated={row.get('truncated', False)}{err_tail}"
            )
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
        if row["baseline"] == BASELINE_QUIPU_THINKING_GRAPH:
            tgt = row.get("thinkingGraphTelemetry") or {}
            titles = [f"{c['checkId']}:{c['title']}" for c in (tgt.get("learnedChecks") or [])]
            lines.append(
                f"Sidecar Thinking Graph Telemetry: checksInduced={tgt.get('checksInducedCount', 0)}, "
                f"meanGraphOverheadMs={row.get('meanThinkingGraphOverheadMs', 0.0)}ms, checks={titles}"
            )
            lines.append(f"Diagnostic Failure Taxonomy for {row['label']}: {row['failureTaxonomy']}")
            fac_parts = [f"{k}={v['score']:.1f} (rec {v['signalRecall']:.0f}%)" for k, v in row["byFaculty"].items()]
            lines.append("By Faculty (B5): " + " | ".join(fac_parts))
    return "\n".join(lines)
