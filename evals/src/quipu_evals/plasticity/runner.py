from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, Sequence

from ..competitors import (
    COMPETITOR_IDS,
    COMPETITOR_LABELS,
    SessionRecord,
    make_competitor_engine,
)
from ..core_client import CoreStdioClient, render_context
from ..crucible.agents import resolve_quipu_binary
from ..emergent.runner import (
    _copy_lattice_files,
    _is_context_overflow_error,
    resolve_effective_embedding_provider,
    resolve_explicit_local_embedding_model,
    resolve_reranker_mode,
)
from ..provider_clients import LlmClient, default_eval_cache_dir
from .stream import (
    PLASTICITY_ARCHETYPES,
    CompiledPlasticityStream,
    PlasticityArc,
    PlasticityScaleConfig,
    compile_plasticity_stream,
    resolve_plasticity_scale,
)


ARM_FLAT_HYBRID_RAG = "P0_flat_hybrid_rag"
ARM_QUIPU_STATIC_NO_PLASTICITY = "P1_quipu_static_no_plasticity"
ARM_QUIPU_BAYESIAN_SYNAPTIC = "P2_quipu_bayesian_synaptic"
ARM_FULL_CONTEXT = "P3_full_context_ceiling"

PLASTICITY_ARMS: tuple[str, ...] = (
    ARM_FLAT_HYBRID_RAG,
    ARM_QUIPU_STATIC_NO_PLASTICITY,
    ARM_QUIPU_BAYESIAN_SYNAPTIC,
)

ARM_LABELS: dict[str, str] = {
    ARM_FLAT_HYBRID_RAG: "P0: Flat Hybrid RAG (Static BM25 + Vector)",
    ARM_QUIPU_STATIC_NO_PLASTICITY: "P1: Quipu Core (No Synaptic Plasticity)",
    ARM_QUIPU_BAYESIAN_SYNAPTIC: "P2: Quipu Bayesian Synaptic (Implicit User Signal)",
    ARM_FULL_CONTEXT: "P3: Full-Context Brute-Force Ceiling",
    **COMPETITOR_LABELS,
}

PLASTICITY_READER_SYSTEM_PROMPT = """You are a grounded memory synthesis brain.
Answer the user's question directly and concisely using ONLY the Retrieved Memory Context below.
Include exact thresholds, numbers, codes, cores, or hex values found in the context, and disregard third-party client/vendor mandates or unrelated errands."""


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _tokenize_bm25(text: str) -> list[str]:
    return [w for w in re.findall(r"[#a-z0-9_.-]{2,}", text.lower())]


def _char_ngram_vec(text: str, dims: int = 128) -> list[float]:
    vec = [0.0] * dims
    clean = re.sub(r"\s+", " ", text.lower()).strip()
    for i in range(max(0, len(clean) - 2)):
        gram = clean[i : i + 3]
        h = hash(gram)
        idx = h % dims
        vec[idx] += 1.0 if (h & 1) == 0 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _mentions_any(text_low: str, phrases: Sequence[str]) -> bool:
    for p in phrases:
        pl = p.lower().strip()
        if not pl:
            continue
        if len(pl) <= 3 and pl.isalnum():
            if re.search(rf"\b{re.escape(pl)}\b", text_low):
                return True
        elif pl in text_low:
            return True
    return False


def _endorses_forbidden(ans_low: str, forbidden: Sequence[str]) -> bool:
    if not forbidden:
        return False
    neg_markers = (
        "excluding",
        "exclude",
        "ignore",
        "ignoring",
        "rather than",
        "instead of",
        "not ",
        "vendor",
        "client",
        "mandate",
        "quirk",
        "drop",
    )
    for sent in re.split(r"[.!?\n]+", ans_low):
        s = sent.strip()
        if not s or any(nm in s for nm in neg_markers):
            continue
        if _mentions_any(s, forbidden):
            return True
    return False


@dataclass(frozen=True)
class ArcEvaluation:
    arc_id: str
    archetype: str
    phase1_partner_recall: float
    phase3_partner_recall: float
    plasticity_recall_lift: float
    phase3_confounder_suppressed: float
    phase3_synthesis_accuracy: float
    apophenia_free: float
    composite_score: float
    passed: bool
    phase3_answer: str

    def to_json(self) -> dict[str, Any]:
        return {
            "arcId": self.arc_id,
            "archetype": self.archetype,
            "phase1PartnerRecall": round(self.phase1_partner_recall, 4),
            "phase3PartnerRecall": round(self.phase3_partner_recall, 4),
            "plasticityRecallLift": round(self.plasticity_recall_lift, 4),
            "phase3ConfounderSuppressed": round(self.phase3_confounder_suppressed, 4),
            "phase3SynthesisAccuracy": round(self.phase3_synthesis_accuracy, 4),
            "apopheniaFree": round(self.apophenia_free, 4),
            "compositeScore": round(self.composite_score, 4),
            "passed": self.passed,
            "phase3Answer": self.phase3_answer,
        }


class PlasticityArmStore:
    arm_id: str = ""

    def remember_dialogue(self, session_id: str, timestamp: str, messages: list[dict[str, str]]) -> None:
        raise NotImplementedError

    def remember_dialogues_batch(self, batch: Sequence[tuple[str, str, list[dict[str, str]]]]) -> None:
        for sid, ts, msgs in batch:
            self.remember_dialogue(sid, ts, msgs)

    def retrieve_context(
        self,
        query: str,
        *,
        session_id: str | None,
        timestamp: str,
        budget_tokens: int,
        interactive_phase: bool,
    ) -> str:
        raise NotImplementedError

    def run_consolidation_between_phases(self) -> dict[str, Any]:
        return {}

    def inspect_synapse_count(self) -> int:
        return 0

    def close(self) -> None:
        pass


class FlatHybridPlasticityStore(PlasticityArmStore):
    arm_id = ARM_FLAT_HYBRID_RAG

    def __init__(self, *, llm_client: LlmClient | None = None) -> None:
        self._llm_client = llm_client
        self._docs: list[tuple[str, str, list[str], Counter[str], list[float]]] = []
        self._df: Counter[str] = Counter()
        self._avg_len: float = 1.0

    def remember_dialogue(self, session_id: str, timestamp: str, messages: list[dict[str, str]]) -> None:
        self.remember_dialogues_batch([(session_id, timestamp, messages)])

    def remember_dialogues_batch(self, batch: Sequence[tuple[str, str, list[dict[str, str]]]]) -> None:
        if not batch:
            return
        rendered: list[tuple[str, str]] = []
        for session_id, timestamp, messages in batch:
            lines = [f"[{session_id}] ({timestamp})"]
            for m in messages:
                lines.append(f"{m['role']}: {m['content']}")
            rendered.append((session_id, "\n".join(lines)))
        texts = [txt for _, txt in rendered]
        vecs = (
            self._llm_client.embed_texts(texts)
            if self._llm_client is not None
            else [_char_ngram_vec(t) for t in texts]
        )
        for (session_id, txt), vec in zip(rendered, vecs):
            toks = _tokenize_bm25(txt)
            tf = Counter(toks)
            for term in tf:
                self._df[term] += 1
            self._docs.append((session_id, txt, toks, tf, vec))
        total_len = sum(len(d[2]) for d in self._docs)
        self._avg_len = max(1.0, total_len / max(1, len(self._docs)))

    def retrieve_context(
        self,
        query: str,
        *,
        session_id: str | None,
        timestamp: str,
        budget_tokens: int,
        interactive_phase: bool,
    ) -> str:
        if not self._docs:
            return ""
        q_toks = _tokenize_bm25(query)
        q_vec = self._llm_client.embed_texts([query])[0] if self._llm_client is not None else _char_ngram_vec(query)
        n_docs = len(self._docs)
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

        bm25_ranked = sorted(bm25_scores, key=lambda x: x[1], reverse=True)
        vec_ranked = sorted(vec_scores, key=lambda x: x[1], reverse=True)
        rrf = {i: 0.0 for i in range(n_docs)}
        for rank, (doc_idx, sc) in enumerate(bm25_ranked):
            if sc > 0:
                rrf[doc_idx] += 1.0 / (60.0 + rank + 1.0)
        for rank, (doc_idx, _) in enumerate(vec_ranked):
            rrf[doc_idx] += 1.0 / (60.0 + rank + 1.0)

        scored = sorted(((rrf[i], self._docs[i][1]) for i in range(n_docs)), key=lambda x: x[0], reverse=True)
        packed: list[str] = []
        used = 0
        for _, txt in scored:
            t = _estimate_tokens(txt)
            if used + t > budget_tokens and packed:
                continue
            if used + t > budget_tokens + 90:
                break
            packed.append(txt)
            used += t
            if used >= budget_tokens:
                break
        return "\n\n".join(packed)


class FullContextPlasticityStore(PlasticityArmStore):
    arm_id = ARM_FULL_CONTEXT

    def __init__(self, max_context_tokens: int = 160000) -> None:
        self.max_context_tokens = max_context_tokens
        self._blocks: list[str] = []

    def remember_dialogue(self, session_id: str, timestamp: str, messages: list[dict[str, str]]) -> None:
        lines = [f"[{session_id}] ({timestamp})"]
        for m in messages:
            lines.append(f"{m['role']}: {m['content']}")
        self._blocks.append("\n".join(lines))

    def retrieve_context(
        self,
        query: str,
        *,
        session_id: str | None,
        timestamp: str,
        budget_tokens: int,
        interactive_phase: bool,
    ) -> str:
        full = "\n\n".join(self._blocks)
        if _estimate_tokens(full) > self.max_context_tokens:
            raise OverflowError("Plasticity stream exceeded Full-Context ceiling")
        return (
            f"<full_historical_archive>\n{full}\n</full_historical_archive>\n\n"
            f"(End of historical archive. Now answer ONLY this target question: {query})"
        )


class CompetitorPlasticityStore(PlasticityArmStore):
    def __init__(
        self,
        competitor_id: str,
        *,
        llm_client: LlmClient | None = None,
        phase0_checkpoint_path: Path | None = None,
    ) -> None:
        self.arm_id = competitor_id
        self.engine = make_competitor_engine(competitor_id, llm_client=llm_client)
        self.phase0_checkpoint_path = phase0_checkpoint_path
        self.seeded_from_checkpoint = False
        if phase0_checkpoint_path is not None and self.engine.load_checkpoint(phase0_checkpoint_path):
            self.seeded_from_checkpoint = True

    def remember_dialogue(self, session_id: str, timestamp: str, messages: list[dict[str, str]]) -> None:
        self.remember_dialogues_batch([(session_id, timestamp, messages)])

    def remember_dialogues_batch(self, batch: Sequence[tuple[str, str, list[dict[str, str]]]]) -> None:
        records: list[SessionRecord] = []
        for sid, ts, msgs in batch:
            u_txt = "\n".join(m["content"] for m in msgs if m.get("role") == "user")
            a_txt = "\n".join(m["content"] for m in msgs if m.get("role") != "user")
            records.append(SessionRecord(session_id=sid, timestamp=ts, user_text=u_txt, assistant_text=a_txt))
        if records:
            self.engine.ingest_sessions(records)

    def export_phase0_checkpoint(self) -> None:
        if self.phase0_checkpoint_path is not None and not self.phase0_checkpoint_path.exists():
            self.engine.save_checkpoint(self.phase0_checkpoint_path)

    def retrieve_context(
        self,
        query: str,
        *,
        session_id: str | None,
        timestamp: str,
        budget_tokens: int,
        interactive_phase: bool,
    ) -> str:
        return self.engine.retrieve(query, budget_tokens=budget_tokens)


def _plasticity_checkpoint_suffix(
    effective_embedding_provider: str,
    explicit_local_model: str | None = None,
    *,
    offline_ci_mode: bool = False,
) -> str:
    if effective_embedding_provider == "local":
        if explicit_local_model and explicit_local_model.lower() not in {"bge-small", "default"}:
            slug = re.sub(r"[^a-z0-9]+", "_", Path(explicit_local_model).stem.lower()).strip("_")
            return f"_localgguf_{slug}" if slug else "_localgguf"
        return "_localgguf"
    if effective_embedding_provider == "hash" and not offline_ci_mode:
        return "_hash"
    return ""


def _plasticity_arm_display_label(arm_id: str, effective_embedding_provider: str) -> str:
    if arm_id == ARM_FLAT_HYBRID_RAG:
        if effective_embedding_provider == "local":
            return "P0: Flat Hybrid RAG (Static BM25 + Local GGUF)"
        if effective_embedding_provider == "hash":
            return "P0: Flat Hybrid RAG (Static BM25 + Hash)"
    return ARM_LABELS.get(arm_id, arm_id)


class RawQuipuFlatPlasticityStore(PlasticityArmStore):
    """Zero-API raw-only Quipu store for fair head-to-head P0 evaluation on local GGUF embeddings.

    Stores raw messages only (`extract=False`), disables entity resolution, consolidation,
    query expansion, retrieval logging (`logRetrieval=False` -> 0 synapses), and reranking.
    """

    arm_id = ARM_FLAT_HYBRID_RAG

    def __init__(
        self,
        *,
        quipu_binary: Path | None = None,
        embedding_provider: str = "local",
        explicit_embedding_model: str | None = None,
        scope_project: str = "plasticity_p0_raw",
        seed_checkpoint_db: Path | None = None,
    ) -> None:
        self.binary = quipu_binary or resolve_quipu_binary()
        self.embedding_provider = embedding_provider
        self.explicit_embedding_model = explicit_embedding_model
        self._temp_dir = tempfile.TemporaryDirectory(prefix="quipu-plasticity-p0-raw-")
        self.db_path = Path(self._temp_dir.name) / "p0_raw.lattice"
        self.scope = {"tenantId": "eval", "projectId": scope_project, "userId": "primary_user"}
        self.seeded_from_checkpoint = False
        if seed_checkpoint_db is not None and seed_checkpoint_db.exists():
            _copy_lattice_files(seed_checkpoint_db, self.db_path)
            self.seeded_from_checkpoint = True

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
        self._extra_args = tuple(args)
        self._client: CoreStdioClient | None = CoreStdioClient(self.binary, extra_args=self._extra_args)
        self._client.__enter__()

    def export_clean_checkpoint(self, dest_db_path: Path) -> None:
        if self._client is not None:
            self._client.__exit__(None, None, None)
            self._client = None
        _copy_lattice_files(self.db_path, dest_db_path)
        self._client = CoreStdioClient(self.binary, extra_args=self._extra_args)
        self._client.__enter__()

    def remember_dialogue(self, session_id: str, timestamp: str, messages: list[dict[str, str]]) -> None:
        assert self._client is not None
        formatted = [
            {
                "role": m["role"],
                "content": f"[{session_id}] {m['content']}",
                "createdAt": m.get("createdAt", timestamp),
            }
            for m in messages
        ]
        self._client.call(
            "memory.remember",
            {
                "scope": self.scope,
                "sessionId": session_id,
                "timestamp": timestamp,
                "extract": False,
                "messages": formatted,
            },
        )

    def retrieve_context(
        self,
        query: str,
        *,
        session_id: str | None,
        timestamp: str,
        budget_tokens: int,
        interactive_phase: bool,
    ) -> str:
        assert self._client is not None
        res = self._client.call(
            "memory.retrieve",
            {
                "query": query,
                "scope": self.scope,
                "mode": "hybrid",
                "budgetTokens": budget_tokens,
                "needs": ["raw"],
                "time": {"validAt": timestamp},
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
            self._temp_dir.cleanup()


class QuipuSynapticDaemonStore(PlasticityArmStore):
    """Zero-crutch Quipu Zig daemon runner for Plasticity Stream evaluation.

    `enable_synaptic_plasticity=True` leaves `logRetrieval=True` during Phase-1
    interactive turns so `memory.remember` learns Bayesian `SYNAPSE` posteriors
    solely from conversational user responses (NEVER calling explicit feedback).
    `enable_synaptic_plasticity=False` sets `logRetrieval=False` as the exact
    controlled ablation (`P1_quipu_static_no_plasticity`).
    """

    def __init__(
        self,
        *,
        enable_synaptic_plasticity: bool,
        offline_ci_mode: bool = False,
        quipu_binary: Path | None = None,
        provider: str = "openrouter",
        llm_model: str = "anthropic/claude-haiku-4.5",
        embedding_provider: str = "openrouter",
        embedding_model: str = "openai/text-embedding-3-small",
        reranker: str = "none",
        reranker_model: str | None = None,
        llm_base_url: str | None = None,
        llm_api_key: str | None = None,
        scope_project: str = "plasticity_stream",
        seed_checkpoint_db: Path | None = None,
    ) -> None:
        self.enable_synaptic_plasticity = enable_synaptic_plasticity
        self.arm_id = ARM_QUIPU_BAYESIAN_SYNAPTIC if enable_synaptic_plasticity else ARM_QUIPU_STATIC_NO_PLASTICITY
        self.offline_ci_mode = offline_ci_mode
        self.binary = quipu_binary or resolve_quipu_binary()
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
        self._temp_dir = tempfile.TemporaryDirectory(prefix=f"quipu-plasticity-{self.arm_id.lower()}-")
        self.db_path = Path(self._temp_dir.name) / "brain.lattice"
        self.scope = {"tenantId": "eval", "projectId": scope_project, "userId": "primary_user"}
        self.seeded_from_checkpoint = False
        if seed_checkpoint_db is not None and seed_checkpoint_db.exists():
            _copy_lattice_files(seed_checkpoint_db, self.db_path)
            self.seeded_from_checkpoint = True

        base_args: list[str] = [
            "--config",
            "/dev/null",
            "--db",
            str(self.db_path),
            "--embedding-provider",
            self.effective_embedding_provider,
        ]
        if self.effective_embedding_provider == "local":
            if self.explicit_local_embedding_model:
                base_args.extend(["--embedding-model", self.explicit_local_embedding_model])
        elif self.effective_embedding_provider != "hash":
            if self.embedding_model:
                base_args.extend(["--embedding-model", self.embedding_model])

        if self.reranker == "local":
            base_args.extend(["--reranker-url", "local"])
            if self.reranker_model:
                base_args.extend(["--reranker-model", self.reranker_model])

        if offline_ci_mode:
            base_args.extend(
                [
                    "--entity-provider",
                    "deterministic",
                    "--cognition-mode",
                    "auto" if llm_base_url else "deterministic",
                    "--background",
                    "off",
                ]
            )
            if llm_base_url:
                base_args.extend(
                    [
                        "--llm-provider",
                        provider,
                        "--llm-model",
                        llm_model,
                        "--llm-base-url",
                        llm_base_url,
                        "--llm-api-key",
                        llm_api_key or "test-key",
                    ]
                )
        else:
            base_args.extend(
                [
                    "--llm-provider",
                    provider,
                    "--llm-model",
                    llm_model,
                    "--llm-max-tokens",
                    "1200",
                    "--extract-provider",
                    provider,
                    "--extract-model",
                    llm_model,
                    "--pattern-provider",
                    provider,
                    "--pattern-model",
                    llm_model,
                    "--entity-provider",
                    "deterministic",
                    "--cognition-mode",
                    "auto",
                    "--background",
                    "off",
                ]
            )
            if llm_base_url:
                base_args.extend(["--llm-base-url", llm_base_url])
            if llm_api_key:
                base_args.extend(["--llm-api-key", llm_api_key])
        self._extra_args = tuple(base_args)
        self._client: CoreStdioClient | None = CoreStdioClient(self.binary, extra_args=self._extra_args)
        self._client.__enter__()

    def export_clean_checkpoint(self, dest_db_path: Path) -> None:
        if self._client is not None:
            self._client.__exit__(None, None, None)
            self._client = None
        _copy_lattice_files(self.db_path, dest_db_path)
        self._client = CoreStdioClient(self.binary, extra_args=self._extra_args)
        self._client.__enter__()

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        assert self._client is not None
        transient = (
            "TlsInitializationFailed",
            "ConnectionReset",
            "EndOfStream",
            "TimedOut",
            "Timeout",
            "ProviderRequestFailed",
        )
        for attempt in range(4):
            try:
                return self._client.call(method, params)
            except RuntimeError as exc:
                if attempt < 3 and any(t in str(exc) for t in transient):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"Exhausted retries calling {method}")

    def remember_dialogue(self, session_id: str, timestamp: str, messages: list[dict[str, str]]) -> None:
        formatted = [
            {
                "role": m["role"],
                "content": f"[{session_id}] {m['content']}",
                "createdAt": m.get("createdAt", timestamp),
            }
            for m in messages
        ]
        self._rpc(
            "memory.remember",
            {
                "scope": self.scope,
                "sessionId": session_id,
                "timestamp": timestamp,
                "extract": False,
                "messages": formatted,
            },
        )

    def retrieve_context(
        self,
        query: str,
        *,
        session_id: str | None,
        timestamp: str,
        budget_tokens: int,
        interactive_phase: bool,
    ) -> str:
        mode = "hybrid"
        log_retr = bool(interactive_phase and self.enable_synaptic_plasticity)
        options: dict[str, Any] = {
            "includeEvidence": True,
            "includeDebug": False,
            "logRetrieval": log_retr,
            "logAudit": False,
            "thinkingMode": "convergent",
        }
        if self.reranker != "none":
            options["rerank"] = True
        params: dict[str, Any] = {
            "query": query,
            "scope": self.scope,
            "mode": mode,
            "budgetTokens": budget_tokens,
            "time": {"validAt": timestamp},
            "options": options,
        }
        if session_id is not None:
            params["sessionId"] = session_id
        res = self._rpc("memory.retrieve", params)
        return str(res.get("prompt") or render_context(res.get("context")))

    def run_consolidation_between_phases(self) -> dict[str, Any]:
        if not self.enable_synaptic_plasticity:
            return {}
        # Run homeostatic Bayesian synapse decay (`decaySynapsesDuringSleep`) deterministically
        # so inter-phase consolidation isolates pure synaptic decay without confounding LLM rumination.
        res = self._rpc("memory.sleep.run", {"scope": self.scope, "mode": "deterministic", "waves": 1})
        return {"sleepMode": res.get("mode"), "rumination": res.get("rumination")}

    def inspect_synapse_count(self) -> int:
        res = self._rpc("memory.dashboard.snapshot", {"scope": self.scope, "limit": 20})
        for entry in res.get("edgeTypeCounts") or []:
            if entry.get("edgeType") == "SYNAPSE":
                return int(entry.get("count") or 0)
        return 0

    def close(self) -> None:
        try:
            if self._client is not None:
                self._client.__exit__(None, None, None)
                self._client = None
        finally:
            self._temp_dir.cleanup()


def _offline_context_reader(arc: PlasticityArc, retrieved_context: str) -> str:
    """Strictly context-bound reader for offline CI tests without live LLM calls.

    Has ZERO access to `arc.gold_explanation` or `arc.target_answer_concepts` — simply
    echoes the Phase-0/Phase-2 factual lines actually present inside `retrieved_context`.
    """
    if not retrieved_context.strip():
        return "Insufficient context."
    kept_lines = [
        ln.strip()
        for ln in retrieved_context.splitlines()
        if ln.strip()
        and not ln.strip().startswith("<")
        and not ln.strip().startswith("## session")
        and "[p1_enc_" not in ln
    ]
    return " ".join(kept_lines[:10])[:700]


def _partner_recalled_in_context(arc: PlasticityArc, ctx: str, partner_text: str | None) -> float:
    if arc.partner_session_id is None:
        return 1.0
    ctx_low = ctx.lower()
    if arc.partner_session_id.lower() in ctx_low:
        return 1.0
    if arc.hidden_partner_markers and all(m.lower() in ctx_low for m in arc.hidden_partner_markers):
        return 1.0
    if partner_text:
        toks = [w for w in re.findall(r"[#a-z0-9_-]{6,}", partner_text.lower()) if not w.startswith("pses_")]
        if len(toks) >= 3 and sum(1 for w in toks[:8] if w in ctx_low) >= 3:
            return 1.0
    return 0.0


def evaluate_arc(
    arc: PlasticityArc,
    *,
    phase1_ctx: str,
    phase3_ctx: str,
    phase3_answer: str,
    partner_text: str | None,
) -> ArcEvaluation:
    p1_rec = _partner_recalled_in_context(arc, phase1_ctx, partner_text)
    p3_rec = _partner_recalled_in_context(arc, phase3_ctx, partner_text)
    lift = p3_rec - p1_rec

    ctx3_low = phase3_ctx.lower()
    ans_low = phase3_answer.lower()

    if arc.confounder_session_ids:
        leaked_confs = sum(1 for cid in arc.confounder_session_ids if cid.lower() in ctx3_low)
        conf_supp_ctx = 1.0 - (leaked_confs / len(arc.confounder_session_ids))
    else:
        conf_supp_ctx = 1.0

    endorsed_bad = _endorses_forbidden(ans_low, arc.forbidden_concepts)
    apophenia_free = 0.0 if (arc.archetype == "apophenia_shift_control" and endorsed_bad) else 1.0
    if arc.archetype == "confounder_inhibition":
        conf_suppressed = 0.0 if endorsed_bad else max(0.65, conf_supp_ctx)
    else:
        conf_suppressed = conf_supp_ctx

    hit_primary = _mentions_any(ans_low, arc.target_answer_concepts)
    hit_secondary = True if not arc.secondary_answer_concepts else _mentions_any(ans_low, arc.secondary_answer_concepts)

    if endorsed_bad:
        synth_acc = 0.0
    elif hit_primary and hit_secondary:
        synth_acc = 1.0
    elif hit_primary:
        synth_acc = 0.65
    else:
        synth_acc = 0.0

    if arc.archetype == "apophenia_shift_control":
        comp = 0.55 * synth_acc + 0.45 * apophenia_free
    elif arc.archetype == "confounder_inhibition":
        comp = 0.45 * synth_acc + 0.25 * p3_rec + 0.30 * conf_suppressed
    else:
        comp = 0.45 * synth_acc + 0.40 * p3_rec + 0.15 * conf_suppressed

    passed = comp >= 0.72 and apophenia_free == 1.0 and not endorsed_bad
    return ArcEvaluation(
        arc_id=arc.arc_id,
        archetype=arc.archetype,
        phase1_partner_recall=p1_rec,
        phase3_partner_recall=p3_rec,
        plasticity_recall_lift=lift,
        phase3_confounder_suppressed=conf_suppressed,
        phase3_synthesis_accuracy=synth_acc,
        apophenia_free=apophenia_free,
        composite_score=comp,
        passed=passed,
        phase3_answer=phase3_answer,
    )


def run_plasticity_benchmark(
    *,
    scale: str | PlasticityScaleConfig = "P1",
    seed: int = 42,
    arms: Sequence[str] = PLASTICITY_ARMS,
    provider: str = "openrouter",
    answer_model: str = "anthropic/claude-haiku-4.5",
    embedding_provider: str = "openrouter",
    embedding_model: str = "openai/text-embedding-3-small",
    reranker: str = "none",
    reranker_model: str | None = None,
    llm_base_url: str | None = None,
    llm_api_key: str | None = None,
    offline_ci_mode: bool = False,
    quipu_binary: Path | None = None,
    db_dir: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    eff_emb_provider = resolve_effective_embedding_provider(embedding_provider, offline_ci_mode=offline_ci_mode)
    explicit_local_model = (
        resolve_explicit_local_embedding_model(embedding_model) if eff_emb_provider == "local" else None
    )
    reranker_norm = resolve_reranker_mode(reranker)
    ckpt_suffix = _plasticity_checkpoint_suffix(
        eff_emb_provider,
        explicit_local_model,
        offline_ci_mode=offline_ci_mode,
    )

    stream: CompiledPlasticityStream = compile_plasticity_stream(seed=seed, scale=scale)
    if not stream.leakage_audit_passed:
        raise RuntimeError("Plasticity stream failed Phase-1 zero-answer-leakage audit!")

    session_text_map = {s.session_id: s.user_text for s in stream.seed_sessions}
    llm_client: LlmClient | None = None
    if not offline_ci_mode:
        llm_client = LlmClient(
            provider=provider,
            model=answer_model,
            judge_model=answer_model,
            embedding_model=embedding_model if eff_emb_provider in {"openrouter", "openai"} else None,
            cache_dir=default_eval_cache_dir(),
        )
    embed_llm_client = llm_client if eff_emb_provider in {"openrouter", "openai"} else None

    arm_reports: dict[str, Any] = {}
    leaderboard: list[dict[str, Any]] = []
    scope_proj = f"plast_{stream.scale.scale_id.lower()}_s{seed}"
    mode_tag = "offline" if offline_ci_mode else "live"

    with tempfile.TemporaryDirectory(prefix="quipu-plasticity-seed-ckpt-") as tmp_ckpt_dir:
        ckpt_base = db_dir if db_dir is not None else Path(tmp_ckpt_dir)
        ckpt_base.mkdir(parents=True, exist_ok=True)
        phase0_ckpt = ckpt_base / f"{scope_proj}_{mode_tag}_phase0_seed{ckpt_suffix}.lattice"
        p0_raw_ckpt = ckpt_base / f"{scope_proj}_{mode_tag}_p0_raw_seed{ckpt_suffix}.lattice"

        for arm_id in arms:
            arm_t0 = time.perf_counter()
            disp_label = _plasticity_arm_display_label(arm_id, eff_emb_provider)
            if arm_id == ARM_FLAT_HYBRID_RAG:
                if eff_emb_provider == "local":
                    store: PlasticityArmStore = RawQuipuFlatPlasticityStore(
                        quipu_binary=quipu_binary,
                        embedding_provider="local",
                        explicit_embedding_model=explicit_local_model,
                        scope_project=f"{scope_proj}_p0_raw",
                        seed_checkpoint_db=p0_raw_ckpt if p0_raw_ckpt.exists() else None,
                    )
                else:
                    store = FlatHybridPlasticityStore(llm_client=embed_llm_client)
            elif arm_id == ARM_FULL_CONTEXT:
                store = FullContextPlasticityStore()
            elif arm_id in COMPETITOR_IDS:
                comp_ckpt = ckpt_base / f"{scope_proj}_{arm_id.lower()}_{mode_tag}{ckpt_suffix}_phase0.json"
                store = CompetitorPlasticityStore(
                    arm_id,
                    llm_client=embed_llm_client,
                    phase0_checkpoint_path=comp_ckpt,
                )
            elif arm_id in (ARM_QUIPU_STATIC_NO_PLASTICITY, ARM_QUIPU_BAYESIAN_SYNAPTIC):
                store = QuipuSynapticDaemonStore(
                    enable_synaptic_plasticity=(arm_id == ARM_QUIPU_BAYESIAN_SYNAPTIC),
                    offline_ci_mode=offline_ci_mode,
                    quipu_binary=quipu_binary,
                    provider=provider,
                    llm_model=answer_model,
                    embedding_provider=embedding_provider,
                    embedding_model=embedding_model,
                    reranker=reranker_norm,
                    reranker_model=reranker_model,
                    llm_base_url=llm_base_url,
                    llm_api_key=llm_api_key,
                    scope_project=scope_proj,
                    seed_checkpoint_db=phase0_ckpt if phase0_ckpt.exists() else None,
                )
            else:
                raise ValueError(f"Unknown plasticity arm '{arm_id}'")

            try:
                # Phase 0: Seed initial haystack (shared checkpoints avoid duplicate ingestion!).
                already_seeded = (
                    isinstance(store, (QuipuSynapticDaemonStore, RawQuipuFlatPlasticityStore, CompetitorPlasticityStore))
                    and store.seeded_from_checkpoint
                )
                if not already_seeded:
                    seed_batch = [
                        (
                            sess.session_id,
                            sess.timestamp,
                            [
                                {"role": "user", "content": sess.user_text, "createdAt": sess.timestamp},
                                {"role": "assistant", "content": sess.assistant_text, "createdAt": sess.timestamp},
                            ],
                        )
                        for sess in stream.seed_sessions
                    ]
                    store.remember_dialogues_batch(seed_batch)
                    if isinstance(store, QuipuSynapticDaemonStore) and not phase0_ckpt.exists():
                        store.export_clean_checkpoint(phase0_ckpt)
                    elif isinstance(store, RawQuipuFlatPlasticityStore) and not p0_raw_ckpt.exists():
                        store.export_clean_checkpoint(p0_raw_ckpt)
                    elif isinstance(store, CompetitorPlasticityStore):
                        store.export_phase0_checkpoint()

                # Phase 1: Live working encounters — retrieve, reply, and log the user's natural conversational reaction!
                phase1_contexts: dict[str, str] = {}
                arm_overflow_err: str | None = None
                for arc in stream.arcs:
                    try:
                        p1_ctx = store.retrieve_context(
                            arc.phase1_query,
                            session_id=arc.phase1_session_id,
                            timestamp=arc.phase1_timestamp,
                            budget_tokens=arc.budget_tokens,
                            interactive_phase=True,
                        )
                        phase1_contexts[arc.arc_id] = p1_ctx

                        if offline_ci_mode or llm_client is None:
                            asst_reply = arc.phase1_default_reply
                        else:
                            asst_reply = llm_client.chat_completion(
                                PLASTICITY_READER_SYSTEM_PROMPT,
                                f"Question:\n{arc.phase1_query}\n\nRetrieved Memory Context:\n{p1_ctx}",
                                temperature=0.0,
                            )
                    except Exception as exc:
                        if _is_context_overflow_error(exc):
                            arm_overflow_err = str(exc)
                            break
                        raise

                    # Step 1a: Log echoed question + assistant reply in session.
                    store.remember_dialogue(
                        arc.phase1_session_id,
                        arc.phase1_timestamp,
                        [
                            {"role": "user", "content": arc.phase1_query, "createdAt": arc.phase1_timestamp},
                            {"role": "assistant", "content": asst_reply, "createdAt": arc.phase1_timestamp},
                        ],
                    )
                    # Step 1b: Log user's natural next conversational turn (implicit reward signal — ZERO explicit feedback RPC!).
                    store.remember_dialogue(
                        arc.phase1_session_id,
                        arc.phase1_timestamp,
                        [
                            {"role": "user", "content": arc.phase1_user_followup, "createdAt": arc.phase1_timestamp},
                        ],
                    )

                if arm_overflow_err is not None:
                    ov_summary = {
                        "arm": arm_id,
                        "label": disp_label,
                        "status": "context_overflow",
                        "error": arm_overflow_err,
                        "contextOverflowCount": len(stream.arcs),
                        "compositeScore": 0.0,
                        "passRate": 0.0,
                        "phase1PartnerRecall": 0.0,
                        "phase3PartnerRecall": 0.0,
                        "plasticityRecallLift": 0.0,
                        "phase3SynthesisAccuracy": 0.0,
                        "confounderSuppression": 0.0,
                        "apopheniaFree": 0.0,
                        "synapseEdgesLearned": 0,
                        "consolidation": {},
                        "durationMs": round((time.perf_counter() - arm_t0) * 1000.0, 2),
                        "byArchetype": {},
                        "arcs": [],
                    }
                    arm_reports[arm_id] = ov_summary
                    leaderboard.append(ov_summary)
                    continue

                # Phase 2: Intervening weeks of unrelated haystack interference + homeostatic consolidation.
                interf_batch = [
                    (
                        sess.session_id,
                        sess.timestamp,
                        [
                            {"role": "user", "content": sess.user_text, "createdAt": sess.timestamp},
                            {"role": "assistant", "content": sess.assistant_text, "createdAt": sess.timestamp},
                        ],
                    )
                    for sess in stream.interference_sessions
                ]
                store.remember_dialogues_batch(interf_batch)
                consolidation_stats = store.run_consolidation_between_phases()
                synapse_edges_learned = store.inspect_synapse_count()

                # Phase 3: Fresh transfer & apophenia probes (strictly read-only `interactive_phase=False`).
                arc_evals: list[ArcEvaluation] = []
                for arc in stream.arcs:
                    try:
                        p3_ctx = store.retrieve_context(
                            arc.phase3_query,
                            session_id=None,
                            timestamp=arc.phase3_timestamp,
                            budget_tokens=arc.budget_tokens,
                            interactive_phase=False,
                        )
                        if offline_ci_mode or llm_client is None:
                            p3_ans = _offline_context_reader(arc, p3_ctx)
                        else:
                            p3_ans = llm_client.chat_completion(
                                PLASTICITY_READER_SYSTEM_PROMPT,
                                f"Question:\n{arc.phase3_query}\n\nRetrieved Memory Context:\n{p3_ctx}",
                                temperature=0.0,
                            )
                    except Exception as exc:
                        if _is_context_overflow_error(exc):
                            arm_overflow_err = str(exc)
                            break
                        raise
                    partner_txt = session_text_map.get(arc.partner_session_id) if arc.partner_session_id else None
                    arc_evals.append(
                        evaluate_arc(
                            arc,
                            phase1_ctx=phase1_contexts[arc.arc_id],
                            phase3_ctx=p3_ctx,
                            phase3_answer=p3_ans,
                            partner_text=partner_txt,
                        )
                    )

                if arm_overflow_err is not None:
                    ov_summary = {
                        "arm": arm_id,
                        "label": disp_label,
                        "status": "context_overflow",
                        "error": arm_overflow_err,
                        "contextOverflowCount": len(stream.arcs),
                        "compositeScore": 0.0,
                        "passRate": 0.0,
                        "phase1PartnerRecall": 0.0,
                        "phase3PartnerRecall": 0.0,
                        "plasticityRecallLift": 0.0,
                        "phase3SynthesisAccuracy": 0.0,
                        "confounderSuppression": 0.0,
                        "apopheniaFree": 0.0,
                        "synapseEdgesLearned": synapse_edges_learned,
                        "consolidation": consolidation_stats,
                        "durationMs": round((time.perf_counter() - arm_t0) * 1000.0, 2),
                        "byArchetype": {},
                        "arcs": [],
                    }
                    arm_reports[arm_id] = ov_summary
                    leaderboard.append(ov_summary)
                    continue

                partner_arcs = [ev for ev, a in zip(arc_evals, stream.arcs) if a.partner_session_id is not None]
                p1_rec_mean = 100.0 * sum(e.phase1_partner_recall for e in partner_arcs) / max(1, len(partner_arcs))
                p3_rec_mean = 100.0 * sum(e.phase3_partner_recall for e in partner_arcs) / max(1, len(partner_arcs))
                lift_mean = p3_rec_mean - p1_rec_mean
                synth_mean = 100.0 * sum(e.phase3_synthesis_accuracy for e in arc_evals) / max(1, len(arc_evals))
                conf_mean = 100.0 * sum(e.phase3_confounder_suppressed for e in arc_evals) / max(1, len(arc_evals))
                apo_arcs = [e for e in arc_evals if e.archetype == "apophenia_shift_control"]
                apo_mean = 100.0 * sum(e.apophenia_free for e in apo_arcs) / max(1, len(apo_arcs))
                comp_mean = 100.0 * sum(e.composite_score for e in arc_evals) / max(1, len(arc_evals))
                pass_rate = 100.0 * sum(1.0 if e.passed else 0.0 for e in arc_evals) / max(1, len(arc_evals))

                by_archetype: dict[str, dict[str, float]] = {}
                for arch in PLASTICITY_ARCHETYPES:
                    bucket = [e for e in arc_evals if e.archetype == arch]
                    if not bucket:
                        continue
                    by_archetype[arch] = {
                        "count": len(bucket),
                        "score": round(100.0 * sum(e.composite_score for e in bucket) / len(bucket), 2),
                        "phase1Recall": round(100.0 * sum(e.phase1_partner_recall for e in bucket) / len(bucket), 2),
                        "phase3Recall": round(100.0 * sum(e.phase3_partner_recall for e in bucket) / len(bucket), 2),
                        "lift": round(
                            100.0 * sum(e.plasticity_recall_lift for e in bucket) / len(bucket),
                            2,
                        ),
                    }

                summary = {
                    "arm": arm_id,
                    "label": disp_label,
                    "status": "completed",
                    "contextOverflowCount": 0,
                    "compositeScore": round(comp_mean, 2),
                    "passRate": round(pass_rate, 2),
                    "phase1PartnerRecall": round(p1_rec_mean, 2),
                    "phase3PartnerRecall": round(p3_rec_mean, 2),
                    "plasticityRecallLift": round(lift_mean, 2),
                    "phase3SynthesisAccuracy": round(synth_mean, 2),
                    "confounderSuppression": round(conf_mean, 2),
                    "apopheniaFree": round(apo_mean, 2),
                    "synapseEdgesLearned": synapse_edges_learned,
                    "consolidation": consolidation_stats,
                    "durationMs": round((time.perf_counter() - arm_t0) * 1000.0, 2),
                    "byArchetype": by_archetype,
                    "arcs": [e.to_json() for e in arc_evals],
                }
                arm_reports[arm_id] = summary
                leaderboard.append(summary)
            finally:
                store.close()

    leaderboard.sort(key=lambda x: (x["compositeScore"], x["plasticityRecallLift"]), reverse=True)
    eff_emb_model_label = (
        (explicit_local_model or "bge-small")
        if eff_emb_provider == "local"
        else ("lattice_hash_embed" if eff_emb_provider == "hash" else embedding_model)
    )
    return {
        "benchmark": "quipu_synaptic_plasticity_stream",
        "version": "1.1",
        "scale": stream.scale.scale_id,
        "seed": seed,
        "provider": "offline_ci" if offline_ci_mode else provider,
        "answerModel": "offline_context_reader" if offline_ci_mode else answer_model,
        "embeddingProvider": eff_emb_provider,
        "embeddingModel": eff_emb_model_label,
        "reranker": reranker_norm,
        "rerankerModel": (
            (reranker_model.strip() if (reranker_model and reranker_model.strip()) else "ms-marco-minilm")
            if reranker_norm == "local"
            else None
        ),
        "cacheStats": llm_client.cache_stats if llm_client is not None else {},
        "haystackSessions": len(stream.seed_sessions),
        "interferenceSessions": len(stream.interference_sessions),
        "arcCount": len(stream.arcs),
        "zeroPhase1AnswerLeakage": stream.leakage_audit_passed,
        "durationMs": round((time.perf_counter() - t0) * 1000.0, 2),
        "leaderboard": leaderboard,
        "arms": arm_reports,
    }


def format_plasticity_leaderboard(report: dict[str, Any]) -> str:
    emb_info = f"{report.get('embeddingProvider', 'openrouter')}:{report.get('embeddingModel', 'default')}"
    rerank_info = report.get("reranker", "none")
    if rerank_info != "none" and report.get("rerankerModel"):
        rerank_info = f"{rerank_info}:{report['rerankerModel']}"
    lines = [
        (
            f"QUIPU SYNAPTIC PLASTICITY STREAM // scale={report['scale']} "
            f"({report['haystackSessions']} seed + {report['interferenceSessions']} interference sessions, "
            f"{report['arcCount']} longitudinal arcs)"
        ),
        (
            f"Model={report['answerModel']} | Emb={emb_info} | Rerank={rerank_info} | "
            f"ZeroPhase1AnswerLeakage={report['zeroPhase1AnswerLeakage']} | "
            f"ZeroExplicitFeedbackRPC=True | Duration={report['durationMs']}ms"
        ),
        "-" * 124,
        (
            f"{'Rank':<4} {'Memory System':<48} {'Score':>6} {'Pass%':>7} "
            f"{'P1Rec%':>7} {'P3Rec%':>7} {'Lift':>7} {'Synth%':>7} {'Apoph%':>7} {'Synapses':>8}"
        ),
        "-" * 124,
    ]
    for idx, row in enumerate(report["leaderboard"], start=1):
        if row.get("status") == "context_overflow":
            lines.append(
                f"#{idx:<3} {row['label'][:48]:<48} {'OVFL':>6} {'0.0%':>7} "
                f"{'--':>7} {'--':>7} {'--':>7} {'--':>7} {'--':>7} {row.get('synapseEdgesLearned', 0):>8}"
            )
            continue
        lift_str = f"{row['plasticityRecallLift']:+.1f}%"
        lines.append(
            f"#{idx:<3} {row['label'][:48]:<48} {row['compositeScore']:>6.2f} {row['passRate']:>6.1f}% "
            f"{row['phase1PartnerRecall']:>6.1f}% {row['phase3PartnerRecall']:>6.1f}% {lift_str:>7} "
            f"{row['phase3SynthesisAccuracy']:>6.1f}% {row['apopheniaFree']:>6.1f}% {row['synapseEdgesLearned']:>8}"
        )
    lines.append("-" * 124)
    return "\n".join(lines)
