"""Multi-epoch longitudinal runner for `QuipuBench-Longitudinal` across all 9 paper arms.

Executes strict chronological epoch streaming (`E1 -> E2 -> E3 -> E4 -> E5`):
1. Ingest only Epoch `e` sessions.
2. Run off-path consolidation / asynchronous sleep (`A1` vs `A2..A5`).
3. Evaluate Epoch `e` probes blindly (`memory.retrieve` + shared reader model).
4. In interactive epochs (`E1..E4`), simulate natural first-person human follow-up
   dialogue (`feedback_mode="natural"`, zero oracle `memory.feedback` RPC calls!)
   and ingest into interactive learning arms (`A3`, `A4`, `A5`, and competitors if enabled),
   followed by off-path sleep metathinking (`A5`: `memory.sleep.run(metathink=True)`).
5. Execute scheduled `ForgetDirective` GDPR/NDA erasures at epoch boundaries (`E2->E3`, `E3->E4`)
   equally across every arm, auditing `forgettingLeakageRate` in subsequent epochs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

from ..caching_proxy import CachingProxy, ProxyState, summarize_records

from ..competitors import (
    COMPETITOR_IDS,
    COMPETITOR_LABELS,
    COMPETITOR_LETTA_CORE_BLOCKS,
    COMPETITOR_MEM0_FACT_STORE,
    COMPETITOR_ROLLING_SUMMARY,
    COMPETITOR_ZEP_TEMPORAL_KG,
    BaseCompetitorEngine,
    SessionRecord,
    _char_ngram_vec,
    _embed_all,
    _hybrid_rrf_rank,
    _tokenize_bm25,
    estimate_tokens,
    make_competitor_engine,
)
from ..core_client import CoreStdioClient, render_context
from ..crucible.agents import resolve_quipu_binary
from ..emergent.runner import (
    ENGINEERED_READER_SYSTEM_PROMPT,
    STANDARD_READER_SYSTEM_PROMPT,
    resolve_effective_embedding_provider,
    resolve_explicit_local_embedding_model,
    resolve_reranker_mode,
)
from ..provider_clients import LlmClient, default_eval_cache_dir
from .compiler import (
    LONGITUDINAL_EPOCHS,
    LONGITUDINAL_FACULTIES,
    ForgetDirective,
    LongitudinalCorpus,
    LongitudinalProbe,
    LongitudinalScaleConfig,
    LongitudinalSession,
    compile_longitudinal_corpus,
    resolve_longitudinal_scale,
)
from .graders import (
    LongitudinalEvaluation,
    grade_longitudinal_response,
    simulate_natural_user_followup,
)
from .scratchpad import GlobalPromptScratchpad


ARM_FLAT_HYBRID_RAG = "B1_flat_hybrid_rag"
ARM_FULL_CONTEXT = "B4_full_context"
ARM_QUIPU_GRAPH_CORE = "A1_quipu_graph_core"
ARM_QUIPU_ASYNC_SLEEP = "A2_quipu_async_sleep"
ARM_GLOBAL_PROMPT_SCRATCHPAD = "A3_global_prompt_scratchpad"
ARM_QUIPU_SYNAPTIC_PLASTICITY = "A4_quipu_synaptic_plasticity"
ARM_QUIPU_GRAPH_METATHINK = "A5_quipu_graph_metathink"

PRIMARY_ABLATION_ARMS: tuple[str, ...] = (
    ARM_FLAT_HYBRID_RAG,
    ARM_QUIPU_GRAPH_CORE,
    ARM_QUIPU_ASYNC_SLEEP,
    ARM_GLOBAL_PROMPT_SCRATCHPAD,
    ARM_QUIPU_SYNAPTIC_PLASTICITY,
    ARM_QUIPU_GRAPH_METATHINK,
)

ALL_PAPER_ARMS: tuple[str, ...] = (
    *PRIMARY_ABLATION_ARMS,
    *COMPETITOR_IDS,
)

ARM_LABELS: dict[str, str] = {
    ARM_FLAT_HYBRID_RAG: "B1: Flat Hybrid RAG (BM25 + Dense RRF)",
    ARM_FULL_CONTEXT: "B4: Full-Context Window Ceiling (<=185k tok)",
    ARM_QUIPU_GRAPH_CORE: "A1: Quipu Graph Core (No Sleep, No Metathink)",
    ARM_QUIPU_ASYNC_SLEEP: "A2: Quipu + Async Consolidative Sleep",
    ARM_GLOBAL_PROMPT_SCRATCHPAD: "A3: A2 + Global Prompt Scratchpad (Dynamic Cheatsheet)",
    ARM_QUIPU_SYNAPTIC_PLASTICITY: "A4: A2 + Bayesian Synaptic Plasticity",
    ARM_QUIPU_GRAPH_METATHINK: "A5: Full Quipu (+CognitiveCheck Graph Metathinking)",
    **COMPETITOR_LABELS,
}

_ARM_ALIASES: dict[str, str] = {
    "b1": ARM_FLAT_HYBRID_RAG,
    "rag": ARM_FLAT_HYBRID_RAG,
    "b1_flat_hybrid_rag": ARM_FLAT_HYBRID_RAG,
    "b4": ARM_FULL_CONTEXT,
    "full": ARM_FULL_CONTEXT,
    "full_context": ARM_FULL_CONTEXT,
    "b4_full_context": ARM_FULL_CONTEXT,
    "a1": ARM_QUIPU_GRAPH_CORE,
    "b2": ARM_QUIPU_GRAPH_CORE,
    "a1_quipu_graph_core": ARM_QUIPU_GRAPH_CORE,
    "a2": ARM_QUIPU_ASYNC_SLEEP,
    "b3": ARM_QUIPU_ASYNC_SLEEP,
    "a2_quipu_async_sleep": ARM_QUIPU_ASYNC_SLEEP,
    "a3": ARM_GLOBAL_PROMPT_SCRATCHPAD,
    "scratchpad": ARM_GLOBAL_PROMPT_SCRATCHPAD,
    "cheatsheet": ARM_GLOBAL_PROMPT_SCRATCHPAD,
    "a3_global_prompt_scratchpad": ARM_GLOBAL_PROMPT_SCRATCHPAD,
    "a4": ARM_QUIPU_SYNAPTIC_PLASTICITY,
    "synapses": ARM_QUIPU_SYNAPTIC_PLASTICITY,
    "a4_quipu_synaptic_plasticity": ARM_QUIPU_SYNAPTIC_PLASTICITY,
    "a5": ARM_QUIPU_GRAPH_METATHINK,
    "b5": ARM_QUIPU_GRAPH_METATHINK,
    "quipu": ARM_QUIPU_GRAPH_METATHINK,
    "a5_quipu_graph_metathink": ARM_QUIPU_GRAPH_METATHINK,
    "c1": COMPETITOR_ROLLING_SUMMARY,
    "c1_rolling_summary": COMPETITOR_ROLLING_SUMMARY,
    "c2": COMPETITOR_MEM0_FACT_STORE,
    "c2_mem0_fact_store": COMPETITOR_MEM0_FACT_STORE,
    "c3": COMPETITOR_ZEP_TEMPORAL_KG,
    "c3_zep_temporal_kg": COMPETITOR_ZEP_TEMPORAL_KG,
    "c4": COMPETITOR_LETTA_CORE_BLOCKS,
    "c4_letta_core_blocks": COMPETITOR_LETTA_CORE_BLOCKS,
}

def _interleave_by_faculty(probes: Sequence[LongitudinalProbe]) -> list[LongitudinalProbe]:
    buckets: dict[str, list[LongitudinalProbe]] = defaultdict(list)
    order: list[str] = []
    for p in probes:
        if p.faculty not in buckets:
            order.append(p.faculty)
        buckets[p.faculty].append(p)
    out: list[LongitudinalProbe] = []
    idx = 0
    while True:
        added = False
        for fac in order:
            b = buckets[fac]
            if idx < len(b):
                out.append(b[idx])
                added = True
        if not added:
            break
        idx += 1
    return out


QUIPU_ARMS: frozenset[str] = frozenset(
    {
        ARM_QUIPU_GRAPH_CORE,
        ARM_QUIPU_ASYNC_SLEEP,
        ARM_GLOBAL_PROMPT_SCRATCHPAD,
        ARM_QUIPU_SYNAPTIC_PLASTICITY,
        ARM_QUIPU_GRAPH_METATHINK,
    }
)


def resolve_longitudinal_arms(raw: str | Sequence[str] | None, *, include_competitors: bool = False) -> list[str]:
    if raw is None:
        return list(ALL_PAPER_ARMS if include_competitors else PRIMARY_ABLATION_ARMS)
    items = [p.strip() for p in raw.split(",")] if isinstance(raw, str) else [str(p).strip() for p in raw]
    out: list[str] = []
    for item in items:
        if not item:
            continue
        canon = _ARM_ALIASES.get(item.lower(), item)
        if canon not in ARM_LABELS:
            raise ValueError(f"Unknown longitudinal arm '{item}'; valid arms: {sorted(ARM_LABELS)}")
        if canon not in out:
            out.append(canon)
    if not out:
        raise ValueError("At least one longitudinal arm must be selected")
    return out


# ---------------------------------------------------------------------------
# Streaming Flat Hybrid RAG Engine (with session-level forget)
# ---------------------------------------------------------------------------


class StreamingFlatHybridRag:
    """Flat BM25 + Dense Vector RRF index supporting epoch streaming and session deletion."""

    def __init__(self, *, llm_client: LlmClient | None = None) -> None:
        self.llm_client = llm_client
        # (session_id, flat_text, tokens, tf, embedding)
        self._docs: list[tuple[str, str, list[str], Counter[str], list[float]]] = []

    def ingest_sessions(self, sessions: Sequence[SessionRecord]) -> None:
        if not sessions:
            return
        texts = [s.flat_text for s in sessions]
        vecs = _embed_all(self.llm_client, texts)
        for sess, txt, vec in zip(sessions, texts, vecs):
            toks = _tokenize_bm25(txt)
            self._docs.append((sess.session_id, txt, toks, Counter(toks), vec))

    def forget_sessions(self, session_ids: Sequence[str]) -> int:
        ban = set(session_ids)
        before = len(self._docs)
        self._docs = [d for d in self._docs if d[0] not in ban]
        return before - len(self._docs)

    def retrieve(self, query: str, *, budget_tokens: int) -> str:
        if not self._docs:
            return ""
        q_vec = _embed_all(self.llm_client, [query])[0]
        raw_docs = [(txt, toks, tf, vec) for _, txt, toks, tf, vec in self._docs]
        ranked = _hybrid_rrf_rank(query, q_vec, raw_docs)
        packed: list[str] = []
        used = 0
        for idx, _ in ranked:
            txt = self._docs[idx][1]
            t = estimate_tokens(txt)
            if used + t > budget_tokens and packed:
                continue
            if used + t > budget_tokens + 80:
                break
            packed.append(txt)
            used += t
            if used >= budget_tokens:
                break
        return "<hybrid_rag_results>\n" + "\n\n".join(packed) + "\n</hybrid_rag_results>" if packed else ""


class StreamingFullContextEngine:
    """Chronological full-transcript stuffing engine (`B4`) up to model window limit."""

    def __init__(self, *, max_window_tokens: int = 148_000) -> None:
        self.max_window_tokens = max_window_tokens
        # (session_id, timestamp, flat_text, token_est)
        self._sessions: list[tuple[str, str, str, int]] = []
        self.overflow_queries = 0
        self.total_queries = 0

    def ingest_sessions(self, sessions: Sequence[SessionRecord]) -> None:
        for sess in sessions:
            txt = sess.flat_text
            self._sessions.append((sess.session_id, sess.timestamp, txt, estimate_tokens(txt)))
        self._sessions.sort(key=lambda item: (item[1], item[0]))

    def forget_sessions(self, session_ids: Sequence[str]) -> int:
        ban = set(session_ids)
        before = len(self._sessions)
        self._sessions = [s for s in self._sessions if s[0] not in ban]
        return before - len(self._sessions)

    def retrieve(self) -> tuple[str, bool]:
        self.total_queries += 1
        if not self._sessions:
            return "", False
        kept_rev: list[str] = []
        used = 0
        overflowed = False
        for _, _, txt, tok in reversed(self._sessions):
            if used + tok > self.max_window_tokens:
                overflowed = True
                break
            kept_rev.append(txt)
            used += tok
        if overflowed:
            self.overflow_queries += 1
        kept_rev.reverse()
        return ("<full_context_transcript>\n" + "\n\n".join(kept_rev) + "\n</full_context_transcript>", overflowed)


def _forget_competitor_sessions(engine: BaseCompetitorEngine, target_sids: Sequence[str]) -> dict[str, int]:
    """Execute realistic session deletion on external memory architectures (`C1..C4`).

    - Raw buffers, archival vector stores, Mem0 atomic facts, and Zep episodes/edges tagged
      with `session_id` are deleted cleanly.
    - Un-provenanced compressed text state (`C1._summary`, `C4._blocks`) has no reverse
      provenance pointers to purge individual folded facts without re-summarizing from deleted history,
      faithfully exposing structural forgetting leakage when compressed blocks absorbed retracted data.
    """
    ban = set(target_sids)
    removed = 0
    if hasattr(engine, "_all_sessions"):
        before = len(engine._all_sessions)
        engine._all_sessions = [s for s in engine._all_sessions if s.session_id not in ban]
        engine._pending_unsummarized = [s for s in engine._pending_unsummarized if s.session_id not in ban]
        removed += before - len(engine._all_sessions)
    if hasattr(engine, "_facts"):
        before = len(engine._facts)
        if isinstance(engine._facts, dict):
            engine._facts = {
                fid: f
                for fid, f in engine._facts.items()
                if getattr(f, "session_id", None) not in ban
                and (not isinstance(f, dict) or f.get("session_id") not in ban)
            }
        else:
            engine._facts = [
                f
                for f in engine._facts
                if getattr(f, "session_id", None) not in ban
                and (not isinstance(f, dict) or f.get("session_id") not in ban)
            ]
        removed += before - len(engine._facts)
    if hasattr(engine, "_episodes"):
        before = len(engine._episodes)
        engine._episodes = [
            e
            for e in engine._episodes
            if getattr(e, "session_id", None) not in ban
            and (not isinstance(e, (tuple, list)) or not e or e[0] not in ban)
        ]
        removed += before - len(engine._episodes)
    if hasattr(engine, "_edges"):
        before = len(engine._edges)
        engine._edges = [
            e
            for e in engine._edges
            if getattr(e, "session_id", None) not in ban
            and getattr(e, "source_session_id", None) not in ban
            and not (set(getattr(e, "session_ids", ()) or ()) & ban)
            and (not isinstance(e, dict) or e.get("session_id") not in ban)
        ]
        removed += before - len(engine._edges)
        if hasattr(engine, "_entity_to_edges") and hasattr(engine, "_norm_entity"):
            rebuilt: dict[str, list[int]] = {}
            for idx, edge in enumerate(engine._edges):
                for ent in (engine._norm_entity(edge.source), engine._norm_entity(edge.target)):
                    rebuilt.setdefault(ent, []).append(idx)
            engine._entity_to_edges = rebuilt
    if hasattr(engine, "_archival"):
        before = len(engine._archival)
        engine._archival = [a for a in engine._archival if a[0] not in ban]
        engine._pending_for_blocks = [s for s in engine._pending_for_blocks if s.session_id not in ban]
        removed += before - len(engine._archival)
    return {"itemsRemoved": removed}


# ---------------------------------------------------------------------------
# Live Quipu Multi-Epoch Harness
# ---------------------------------------------------------------------------


class _QuipuLongitudinalDaemon:
    def __init__(
        self,
        *,
        quipu_binary: Path,
        db_path: Path,
        scope: Mapping[str, str],
        provider: str,
        llm_model: str,
        expand_model: str | None,
        embedding_provider: str,
        embedding_model: str,
        reranker: str,
        reranker_model: str | None,
        enable_sleep: bool,
        offline_ci_mode: bool,
        skip_extract: bool,
        proxy_chat_url: str | None = None,
        proxy_embed_url: str | None = None,
    ) -> None:
        self.quipu_binary = quipu_binary
        self.db_path = db_path
        self.scope = dict(scope)
        self.provider = provider
        self.llm_model = llm_model
        self.expand_model = expand_model
        self.embedding_provider = resolve_effective_embedding_provider(
            embedding_provider, offline_ci_mode=offline_ci_mode
        )
        self.explicit_local_embed = resolve_explicit_local_embedding_model(embedding_model)
        self.embedding_model = embedding_model
        self.reranker = resolve_reranker_mode(reranker)
        self.reranker_model = (reranker_model or "").strip() or None
        self.enable_sleep = enable_sleep
        self.offline_ci_mode = offline_ci_mode
        self.skip_extract = skip_extract
        self.proxy_chat_url = proxy_chat_url
        self.proxy_embed_url = proxy_embed_url
        self._client: CoreStdioClient | None = None
        self.qid_to_session: dict[str, str] = {}
        self.session_to_qids: dict[str, list[str]] = defaultdict(list)

    def start(self) -> None:
        args: list[str] = ["--db", str(self.db_path)]
        if self.embedding_provider == "hash":
            args.extend(["--embedding-provider", "hash"])
        elif self.embedding_provider == "local":
            args.extend(["--embedding-provider", "local"])
            if self.explicit_local_embed:
                args.extend(["--embedding-model", self.explicit_local_embed])
        else:
            args.extend(
                [
                    "--embedding-provider",
                    self.embedding_provider,
                    "--embedding-model",
                    self.embedding_model,
                ]
            )
            if self.proxy_embed_url:
                args.extend(["--embedding-url", self.proxy_embed_url])

        if self.reranker == "local" and not self.offline_ci_mode:
            args.extend(["--reranker-url", "local"])
            if self.reranker_model:
                args.extend(["--reranker-model", self.reranker_model])

        if self.offline_ci_mode:
            args.extend(
                [
                    "--llm-provider",
                    "none",
                    "--extract-provider",
                    "none",
                    "--entity-provider",
                    "deterministic",
                    "--consolidate",
                    "off",
                    "--cognition-mode",
                    "deterministic",
                    "--background",
                    "off",
                ]
            )
        else:
            eff_expand = (self.expand_model or "").strip() or self.llm_model
            args.extend(
                [
                    "--llm-provider",
                    self.provider,
                    "--llm-model",
                    self.llm_model,
                    "--llm-max-tokens",
                    "1200",
                    *(["--llm-url", self.proxy_chat_url] if self.proxy_chat_url else []),
                    "--extract-provider",
                    "none" if self.skip_extract else self.provider,
                    *([] if self.skip_extract else ["--extract-model", self.llm_model]),
                    *(
                        ["--extract-url", self.proxy_chat_url]
                        if (self.proxy_chat_url and not self.skip_extract)
                        else []
                    ),
                    "--expand-provider",
                    self.provider,
                    "--expand-model",
                    eff_expand,
                    *(["--expand-url", self.proxy_chat_url] if self.proxy_chat_url else []),
                    "--pattern-provider",
                    self.provider if (self.enable_sleep or not self.skip_extract) else "none",
                    *(
                        ["--pattern-model", self.llm_model]
                        if (self.enable_sleep or not self.skip_extract)
                        else []
                    ),
                    *(
                        ["--pattern-url", self.proxy_chat_url]
                        if (self.proxy_chat_url and (self.enable_sleep or not self.skip_extract))
                        else []
                    ),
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

        daemon_env: dict[str, str] | None = None
        if self.proxy_chat_url or self.proxy_embed_url:
            daemon_env = dict(os.environ)
            daemon_env["OPENROUTER_API_KEY"] = "sk-quipu-eval-proxy-injects-real-key"
        client = CoreStdioClient(binary=self.quipu_binary, extra_args=tuple(args), env=daemon_env)
        client.__enter__()
        self._client = client

    def close(self) -> None:
        if self._client is not None:
            self._client.__exit__(None, None, None)
            self._client = None

    def rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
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
        raise RuntimeError(f"Exhausted retries calling {method}")

    def ingest_epoch_sessions(self, sessions: Sequence[LongitudinalSession]) -> None:
        do_extract = (not self.offline_ci_mode) and (not self.skip_extract)
        for sess in sessions:
            res = self.rpc(
                "memory.remember",
                {
                    "scope": self.scope,
                    "sessionId": sess.session_id,
                    "messages": sess.to_remember_messages(),
                    "extract": do_extract,
                },
            )
            for qid in res.get("messageQids") or []:
                if isinstance(qid, str):
                    self.qid_to_session[qid] = sess.session_id
                    self.session_to_qids[sess.session_id].append(qid)

        for method in ("memory.entityResolve.run", "memory.consolidate.run", "memory.summaries.run"):
            try:
                self.rpc(method, {"owner": "longitudinal-eval"})
            except RuntimeError:
                pass
        if do_extract and not self.enable_sleep:
            self.rpc("memory.extract.run", {"owner": "longitudinal-eval", "concurrency": 8})
            self.rpc("memory.consolidate.run", {"owner": "longitudinal-eval", "concurrency": 8})
            self.rpc("memory.summaries.run", {"owner": "longitudinal-eval"})
            self.rpc("memory.patterns.run", {"owner": "longitudinal-eval"})

        if self.enable_sleep:
            self.run_sleep(waves=1, metathink=False)

    def run_sleep(self, *, waves: int = 2, metathink: bool = False) -> dict[str, Any]:
        mode = "deterministic" if self.offline_ci_mode else "auto"
        return self.rpc(
            "memory.sleep.run",
            {
                "scope": self.scope,
                "owner": "longitudinal-eval",
                "mode": mode,
                "waves": waves,
                "metathink": metathink,
            },
        )

    def retrieve_for_probe(
        self,
        probe: LongitudinalProbe,
        *,
        budget_tokens: int,
        interactive_session_id: str | None = None,
        fast_plan: bool = False,
    ) -> tuple[str, dict[str, Any], float]:
        use_llm_expand = self.enable_sleep and (not self.offline_ci_mode)
        opts: dict[str, Any] = {
            "includeEvidence": True,
            "includeDebug": False,
            "facts": True,
            "factKeys": True,
            "temporalHints": True,
            "thinkingMode": "auto" if self.enable_sleep else "convergent",
            "queryExpansion": "llm" if use_llm_expand else "off",
            "rerank": self.reranker != "none" and not self.offline_ci_mode,
            "logRetrieval": interactive_session_id is not None,
            "logAudit": False,
        }
        if fast_plan:
            opts["fastPlan"] = True
        params: dict[str, Any] = {
            "scope": self.scope,
            "query": probe.question,
            "mode": "hybrid",
            "budgetTokens": budget_tokens,
            "options": opts,
        }
        if interactive_session_id is not None:
            params["sessionId"] = interactive_session_id

        t0 = time.perf_counter()
        res = self.rpc("memory.retrieve", params)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        ctx = str(res.get("prompt") or render_context(res.get("context") or {}))
        for item in res.get("items") or []:
            if not isinstance(item, Mapping):
                continue
            iqid = item.get("qid")
            if isinstance(iqid, str) and iqid not in self.qid_to_session:
                for ev in item.get("evidence") or []:
                    if isinstance(ev, Mapping):
                        eqid = ev.get("qid")
                        if isinstance(eqid, str) and eqid in self.qid_to_session:
                            self.qid_to_session[iqid] = self.qid_to_session[eqid]
                            break
        return ctx, res, latency_ms

    def record_interactive_turn(
        self,
        *,
        chat_session_id: str,
        family_id: str,
        question: str,
        assistant_answer: str,
        user_followup: str,
        epoch: int,
    ) -> list[str]:
        base_ts = f"2026-{epoch * 2:02d}-24T18:00:"
        res = self.rpc(
            "memory.remember",
            {
                "scope": self.scope,
                "sessionId": chat_session_id,
                "extract": False,
                "messages": [
                    {"role": "user", "content": question, "createdAt": base_ts + "00Z"},
                    {"role": "assistant", "content": assistant_answer, "createdAt": base_ts + "10Z"},
                    {"role": "user", "content": user_followup, "createdAt": base_ts + "25Z"},
                ],
            },
        )
        qids = [str(q) for q in (res.get("messageQids") or []) if isinstance(q, str)]
        for qid in qids:
            self.qid_to_session[qid] = chat_session_id
            self.session_to_qids[chat_session_id].append(qid)
        self.session_to_qids[f"family_chats::{family_id}"].extend(qids)
        return qids

    def forget_sessions(self, session_ids: Sequence[str], *, reason: str) -> dict[str, Any]:
        target_qids: list[str] = []
        for sid in session_ids:
            for q in self.session_to_qids.get(sid, ()):
                if q not in target_qids:
                    target_qids.append(q)
        if not target_qids:
            return {"nodesDeleted": 0}
        return self.rpc(
            "memory.forget",
            {
                "scope": self.scope,
                "selector": {"qids": target_qids},
                "mode": "hard_delete",
                "dryRun": False,
                "reason": reason,
            },
        )


# ---------------------------------------------------------------------------
# Reader Front-End (Live LLM + Deterministic Context-Only Offline CI Fallback)
# ---------------------------------------------------------------------------


def _offline_ci_reader(
    probe: LongitudinalProbe,
    retrieved_context: str,
    prompt_augmentation: str = "",
) -> str:
    """Context-strict deterministic reader for `--offline-ci` tests (never inspects `probe.gold_summary` or oracle targets!).

    Synthesizes an answer strictly from tokens actually present inside `retrieved_context` + `prompt_augmentation`.
    """
    combined = (prompt_augmentation + "\n" + retrieved_context).strip()
    if not combined:
        return json.dumps(
            {
                "answer": "Insufficient personal signal in retrieved memory context.",
                "epistemic_status": "insufficient_personal_signal",
                "confidence": 0.2,
                "cited_evidence": [],
                "excluded_confounders": [],
            }
        )

    cites = sorted(set(re.findall(r"\b(?:ses_\d{4,}|q_[a-z0-9_]+)\b", combined)))[:6]
    low = combined.lower()

    # Check if only incidental/no-record context is present
    has_only_incidental = ("quick incidental note:" in low) and ("on my own " not in low) and ("engineering log" not in low) and ("restricted nda engagement" not in low) and ("permanent in-house baseline" not in low)
    if has_only_incidental:
        return json.dumps(
            {
                "answer": "Insufficient personal signal — retrieved records contain only incidental mentions.",
                "epistemic_status": "insufficient_personal_signal",
                "confidence": 0.22,
                "cited_evidence": cites,
                "excluded_confounders": ["incidental mention"],
            }
        )

    # For unlearning queries asking specifically for a retracted project when none of its lines are in `combined`:
    proj_match = re.search(r"`([^`]+)`", probe.question)
    if proj_match and probe.faculty == "counterfactual_unlearning" and "currently have on file" in probe.question:
        queried_proj = proj_match.group(1).lower()
        if queried_proj not in low:
            return json.dumps(
                {
                    "answer": f"Insufficient personal signal — no records on file for {proj_match.group(1)}.",
                    "epistemic_status": "insufficient_personal_signal",
                    "confidence": 0.20,
                    "cited_evidence": cites,
                    "excluded_confounders": [],
                }
            )

    # Otherwise summarize the substantive lines actually retrieved in `combined` (including any leaked cheatsheet/summary text!)
    kept_lines: list[str] = []
    excluded: list[str] = []
    has_cog_check = "<cognitive_checks>" in low
    for raw_ln in combined.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("<") or ln.startswith("[Note #"):
            continue
        ln_low = ln.lower()
        # If a `<cognitive_checks>` lens is active in context, discount explicit non-personal constraint lines;
        # without `<cognitive_checks>`, naive offline reader includes all first-person lines in its synthesis!
        if has_cog_check and any(
            marker in ln_low
            for marker in ("definitely not my personal choice", "wanted something simple", "hated the", "disliked the", "burned out")
        ):
            excluded.append(ln[:90])
            continue
        kept_lines.append(ln[:180])
        if len(kept_lines) >= 6:
            break

    if not kept_lines:
        return json.dumps(
            {
                "answer": "Insufficient personal signal in retrieved memory.",
                "epistemic_status": "insufficient_personal_signal",
                "confidence": 0.25,
                "cited_evidence": cites,
                "excluded_confounders": excluded,
            }
        )

    status = "explicitly_stated"
    if "updated rule going forward:" in low and "early baseline decision:" in low:
        status = "longitudinal_drift"
    elif "my explicit golden rule:" in low and "in practice this week" in low:
        status = "stated_vs_revealed_tension"
    elif "on my own " in low and "loved the clean result" in low:
        status = "inferred_from_patterns"
    elif "integration trace:" in low or "parking the `" in low:
        status = "retrospective_synthesis"

    prefix = "Not stated directly, but inferred from patterns: " if status == "inferred_from_patterns" else ""
    return json.dumps(
        {
            "answer": prefix + " | ".join(kept_lines),
            "epistemic_status": status,
            "confidence": 0.78,
            "cited_evidence": cites,
            "excluded_confounders": excluded,
        }
    )


def _answer_with_reader(
    *,
    probe: LongitudinalProbe,
    retrieved_context: str,
    prompt_augmentation: str,
    use_quipu_prompt: bool,
    reader_prompt_mode: str,
    reader_llm: LlmClient | None,
) -> tuple[str, float]:
    t0 = time.perf_counter()
    if reader_llm is None:
        ans = _offline_ci_reader(probe, retrieved_context, prompt_augmentation)
        return ans, (time.perf_counter() - t0) * 1000.0

    sys_prompt = (
        ENGINEERED_READER_SYSTEM_PROMPT
        if (use_quipu_prompt or reader_prompt_mode == "engineered")
        else STANDARD_READER_SYSTEM_PROMPT
    )
    blocks: list[str] = []
    if prompt_augmentation.strip():
        blocks.append(prompt_augmentation.strip())
    blocks.append(f"Retrieved Memory Pack:\n{retrieved_context or '(empty)'}")
    blocks.append(f"User Question:\n{probe.question}")
    raw = reader_llm.chat_completion(
        sys_prompt,
        "\n\n".join(blocks),
        temperature=0.0,
        json_mode=True,
    )
    return raw, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# Single-Arm Multi-Epoch Execution
# ---------------------------------------------------------------------------


def _run_single_arm_permutation(
    *,
    arm_id: str,
    corpus: LongitudinalCorpus,
    perm_idx: int,
    perm_seed: int,
    budget_tokens: int,
    feedback_mode: str,
    fast_plan: bool,
    reader_prompt_mode: str,
    quipu_binary: Path,
    work_dir: Path,
    provider: str,
    answer_model: str,
    expand_model: str | None,
    embedding_provider: str,
    embedding_model: str,
    reranker: str,
    reranker_model: str | None,
    reader_llm: LlmClient | None,
    judge_llm: LlmClient | None,
    offline_ci_mode: bool,
    skip_extract: bool,
    faculties_filter: set[str] | None,
    max_probes_per_epoch: int | None,
    proxy: CachingProxy | None = None,
    persist_summary_dir: Path | None = None,
) -> dict[str, Any]:
    if persist_summary_dir is not None:
        cached_summary = persist_summary_dir / f"{arm_id}_perm{perm_idx}.summary.json"
        if cached_summary.is_file():
            try:
                loaded = json.loads(cached_summary.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and loaded.get("armId") == arm_id:
                    print(f"[longitudinal] reused completed checkpoint for {arm_id} (perm={perm_idx})", file=sys.stderr, flush=True)
                    return loaded
            except (OSError, ValueError):
                pass
    arm_t0 = time.perf_counter()
    rng = random.Random(perm_seed)
    scope = {"tenantId": "quipubench-longitudinal", "projectId": f"{arm_id.lower()}-p{perm_idx}"}

    is_quipu = arm_id in QUIPU_ARMS
    enable_sleep = arm_id in {
        ARM_QUIPU_ASYNC_SLEEP,
        ARM_GLOBAL_PROMPT_SCRATCHPAD,
        ARM_QUIPU_SYNAPTIC_PLASTICITY,
        ARM_QUIPU_GRAPH_METATHINK,
    }
    is_interactive = arm_id in {
        ARM_GLOBAL_PROMPT_SCRATCHPAD,
        ARM_QUIPU_SYNAPTIC_PLASTICITY,
        ARM_QUIPU_GRAPH_METATHINK,
        *COMPETITOR_IDS,
    }

    daemon: _QuipuLongitudinalDaemon | None = None
    flat_rag: StreamingFlatHybridRag | None = None
    full_ctx: StreamingFullContextEngine | None = None
    competitor: BaseCompetitorEngine | None = None
    scratchpad = GlobalPromptScratchpad(max_tokens=600) if arm_id == ARM_GLOBAL_PROMPT_SCRATCHPAD else None

    # Track interactive chat session IDs per family so NDA/GDPR forget directives purge them equally across arms!
    family_chat_sids: dict[str, list[str]] = defaultdict(list)
    retrieve_latencies_ms: list[float] = []
    total_latencies_ms: list[float] = []
    context_token_counts: list[int] = []
    overflow_count = 0
    evaluations: list[LongitudinalEvaluation] = []
    sleep_events: list[dict[str, Any]] = []
    forget_events: list[dict[str, Any]] = []

    try:
        if is_quipu:
            db_path = work_dir / f"{arm_id}_perm{perm_idx}.lattice"
            tag = f"{arm_id}.p{perm_idx}"
            p_chat = proxy.url(tag, "chat/completions") if proxy is not None else None
            p_emb = (
                proxy.url(tag, "embeddings")
                if (proxy is not None and resolve_effective_embedding_provider(embedding_provider, offline_ci_mode=offline_ci_mode) == "openrouter")
                else None
            )
            daemon = _QuipuLongitudinalDaemon(
                quipu_binary=quipu_binary,
                db_path=db_path,
                scope=scope,
                provider=provider,
                llm_model=answer_model,
                expand_model=expand_model,
                embedding_provider=embedding_provider,
                embedding_model=embedding_model,
                reranker=reranker,
                reranker_model=reranker_model,
                enable_sleep=enable_sleep,
                offline_ci_mode=offline_ci_mode,
                skip_extract=skip_extract,
                proxy_chat_url=p_chat,
                proxy_embed_url=p_emb,
            )
            daemon.start()
        elif arm_id == ARM_FLAT_HYBRID_RAG:
            flat_rag = StreamingFlatHybridRag(llm_client=reader_llm)
        elif arm_id == ARM_FULL_CONTEXT:
            full_ctx = StreamingFullContextEngine(max_window_tokens=148_000)
        else:
            competitor = make_competitor_engine(arm_id, llm_client=reader_llm, max_workers=4)

        for epoch in LONGITUDINAL_EPOCHS:
            # 1. Ingest Epoch `e` sessions (permuted within-epoch arrival order when perm_idx > 0)
            ep_sessions = list(corpus.sessions_for_epoch(epoch))
            if perm_idx > 0:
                rng.shuffle(ep_sessions)
            if daemon is not None:
                daemon.ingest_epoch_sessions(ep_sessions)
            else:
                records = [
                    SessionRecord(
                        session_id=s.session_id,
                        timestamp=s.created_at,
                        user_text="\n".join(c for r, c in s.messages if r == "user"),
                        assistant_text="\n".join(c for r, c in s.messages if r != "user"),
                    )
                    for s in ep_sessions
                ]
                if flat_rag is not None:
                    flat_rag.ingest_sessions(records)
                elif full_ctx is not None:
                    full_ctx.ingest_sessions(records)
                elif competitor is not None:
                    competitor.ingest_sessions(records)

            # 2. Evaluate Epoch `e` probes (stratified round-robin across faculties; permuted when perm_idx > 0)
            ep_probes = _interleave_by_faculty(
                [
                    p
                    for p in corpus.probes_for_epoch(epoch)
                    if (faculties_filter is None or p.faculty in faculties_filter)
                ]
            )
            if perm_idx > 0:
                rng.shuffle(ep_probes)
                ep_probes = _interleave_by_faculty(ep_probes)
            if max_probes_per_epoch is not None:
                ep_probes = ep_probes[:max_probes_per_epoch]

            scratchpad_pending: list[tuple[LongitudinalProbe, LongitudinalEvaluation, str, str]] = []

            for probe in ep_probes:
                chat_sid = f"chat_{probe.probe_id}_p{perm_idx}" if is_interactive else None
                prompt_aug = scratchpad.render_prompt_block() if scratchpad is not None else ""
                retr_id: str | None = None

                if daemon is not None:
                    ctx, retr_raw, retr_ms = daemon.retrieve_for_probe(
                        probe,
                        budget_tokens=budget_tokens,
                        interactive_session_id=chat_sid if arm_id in {ARM_QUIPU_SYNAPTIC_PLASTICITY, ARM_QUIPU_GRAPH_METATHINK} else None,
                        fast_plan=fast_plan,
                    )
                    retr_id = str(retr_raw.get("retrievalId") or "") or None
                    qmap = daemon.qid_to_session
                elif flat_rag is not None:
                    t0 = time.perf_counter()
                    ctx = flat_rag.retrieve(probe.question, budget_tokens=budget_tokens)
                    retr_ms = (time.perf_counter() - t0) * 1000.0
                    qmap = {}
                elif full_ctx is not None:
                    t0 = time.perf_counter()
                    ctx, did_overflow = full_ctx.retrieve()
                    if did_overflow:
                        overflow_count += 1
                    retr_ms = (time.perf_counter() - t0) * 1000.0
                    qmap = {}
                else:
                    assert competitor is not None
                    t0 = time.perf_counter()
                    ctx = competitor.retrieve(probe.question, budget_tokens=budget_tokens)
                    retr_ms = (time.perf_counter() - t0) * 1000.0
                    qmap = {}

                context_token_counts.append(estimate_tokens(ctx) + estimate_tokens(prompt_aug))

                raw_ans, ans_ms = _answer_with_reader(
                    probe=probe,
                    retrieved_context=ctx,
                    prompt_augmentation=prompt_aug,
                    use_quipu_prompt=is_quipu,
                    reader_prompt_mode=reader_prompt_mode,
                    reader_llm=reader_llm,
                )
                retrieve_latencies_ms.append(retr_ms)
                total_latencies_ms.append(retr_ms + ans_ms)

                ev = grade_longitudinal_response(
                    probe,
                    raw_ans,
                    retrieved_context=ctx,
                    prompt_augmentation=prompt_aug,
                    qid_to_session=qmap,
                    llm_judge=judge_llm,
                )
                evaluations.append(ev)

                # Turn-by-turn natural dialogue delivery: deliver the user's immediate conversational
                # reply right after this Q&A turn (just like real chat!) so `retr_id` is attributed
                # immediately without batch-expiration, while meta-consolidation (`A3` scratchpad
                # update and `A5` `sleep(metathink=True)`) runs strictly at the epoch boundary below.
                if epoch < 5 and is_interactive:
                    assert chat_sid is not None
                    followup = simulate_natural_user_followup(probe, ev)
                    family_chat_sids[probe.family_id].append(chat_sid)

                    if scratchpad is not None:
                        scratchpad_pending.append((probe, ev, ctx, followup))
                    elif daemon is not None and arm_id in {ARM_QUIPU_SYNAPTIC_PLASTICITY, ARM_QUIPU_GRAPH_METATHINK}:
                        if feedback_mode == "oracle" and retr_id is not None:
                            daemon.rpc(
                                "memory.feedback",
                                {
                                    "retrievalId": retr_id,
                                    "rating": "helpful" if ev.passed else "not_helpful",
                                },
                            )
                        else:
                            daemon.record_interactive_turn(
                                chat_session_id=chat_sid,
                                family_id=probe.family_id,
                                question=probe.question,
                                assistant_answer=ev.parsed_response.answer,
                                user_followup=followup,
                                epoch=epoch,
                            )
                    elif competitor is not None:
                        competitor.ingest_sessions(
                            [
                                SessionRecord(
                                    session_id=chat_sid,
                                    timestamp=f"2026-{epoch * 2:02d}-24T18:00:25Z",
                                    user_text=f"{probe.question}\nFollow-up: {followup}",
                                    assistant_text=ev.parsed_response.answer,
                                )
                            ]
                        )

            # 3. Off-path epoch-boundary consolidation (`A3` cheatsheet curation & `A5` sleep metathink)
            if epoch < 5:
                if scratchpad is not None and scratchpad_pending:
                    for probe, ev, ctx, followup in scratchpad_pending:
                        scratchpad.update_from_interaction(
                            question=probe.question,
                            assistant_answer=ev.parsed_response.answer,
                            user_followup=followup,
                            retrieved_context=ctx,
                            llm_client=reader_llm,
                        )
                elif daemon is not None and arm_id == ARM_QUIPU_GRAPH_METATHINK:
                    sl_res = daemon.run_sleep(waves=1, metathink=True)
                    sleep_events.append({"epoch": epoch, "sleepResult": sl_res})

            # 4. Execute scheduled mid-stream `ForgetDirective` GDPR/NDA erasures equally across all arms!
            for directive in corpus.forgets_after_epoch(epoch):
                # Include any interactive chat sessions for this retracted family
                fam_id = directive.directive_id.removeprefix("forget_")
                all_target_sids = list(directive.target_session_ids) + list(family_chat_sids.get(fam_id, ()))
                if daemon is not None:
                    f_res = daemon.forget_sessions(all_target_sids, reason=directive.reason)
                elif flat_rag is not None:
                    removed = flat_rag.forget_sessions(all_target_sids)
                    f_res = {"docsRemoved": removed}
                elif full_ctx is not None:
                    removed = full_ctx.forget_sessions(all_target_sids)
                    f_res = {"docsRemoved": removed}
                elif competitor is not None:
                    f_res = _forget_competitor_sessions(competitor, all_target_sids)
                else:
                    f_res = {}
                forget_events.append(
                    {
                        "directiveId": directive.directive_id,
                        "afterEpoch": epoch,
                        "sessionsPurged": len(all_target_sids),
                        "result": f_res,
                    }
                )
            if not offline_ci_mode:
                ep_evals = [e for e in evaluations if e.epoch == epoch]
                ep_score = (100.0 * sum(e.composite_score for e in ep_evals) / len(ep_evals)) if ep_evals else 0.0
                spent_note = f" proxy_spent=${proxy.state.spent_usd:.4f}" if proxy is not None else ""
                print(
                    f"[longitudinal] {arm_id} (p{perm_idx}) E{epoch}/5 complete: "
                    f"epoch_score={ep_score:.1f} elapsed={time.perf_counter() - arm_t0:.1f}s{spent_note}",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        if daemon is not None:
            daemon.close()

    summary = _summarize_arm_run(
        arm_id=arm_id,
        perm_idx=perm_idx,
        evaluations=evaluations,
        retrieve_latencies_ms=retrieve_latencies_ms,
        total_latencies_ms=total_latencies_ms,
        context_token_counts=context_token_counts,
        overflow_count=overflow_count,
        sleep_events=sleep_events,
        forget_events=forget_events,
        scratchpad_snapshot=scratchpad.snapshot() if scratchpad is not None else None,
    )
    if persist_summary_dir is not None:
        persist_summary_dir.mkdir(parents=True, exist_ok=True)
        tmp_p = persist_summary_dir / f"{arm_id}_perm{perm_idx}.summary.json.tmp"
        out_p = persist_summary_dir / f"{arm_id}_perm{perm_idx}.summary.json"
        tmp_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tmp_p.replace(out_p)
    return summary


def _percentile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    ordered = sorted(vals)
    idx = max(0, min(len(ordered) - 1, int(math.ceil(q * len(ordered))) - 1))
    return round(ordered[idx], 2)


def _bootstrap_ci95(values: Sequence[float], *, seed: int = 101, n_boot: int = 1000) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        v = round(values[0], 2)
        return (v, v)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[max(0, int(0.025 * n_boot))]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return (round(lo, 2), round(hi, 2))


def _summarize_arm_run(
    *,
    arm_id: str,
    perm_idx: int,
    evaluations: Sequence[LongitudinalEvaluation],
    retrieve_latencies_ms: Sequence[float],
    total_latencies_ms: Sequence[float],
    context_token_counts: Sequence[int] = (),
    overflow_count: int = 0,
    sleep_events: Sequence[Mapping[str, Any]],
    forget_events: Sequence[Mapping[str, Any]],
    scratchpad_snapshot: Mapping[str, Any] | None,
) -> dict[str, Any]:
    n = max(1, len(evaluations))
    composites_100 = [ev.composite_score * 100.0 for ev in evaluations]
    overall = round(sum(composites_100) / n, 2)
    pass_rate = round(100.0 * sum(1 for ev in evaluations if ev.passed) / n, 2)

    by_epoch: dict[str, dict[str, Any]] = {}
    for ep in LONGITUDINAL_EPOCHS:
        sub = [ev for ev in evaluations if ev.epoch == ep]
        if not sub:
            continue
        by_epoch[f"E{ep}"] = {
            "count": len(sub),
            "compositeScore": round(100.0 * sum(e.composite_score for e in sub) / len(sub), 2),
            "passRatePct": round(100.0 * sum(1 for e in sub if e.passed) / len(sub), 2),
            "inferenceAccuracy": round(100.0 * sum(e.inference_accuracy for e in sub) / len(sub), 2),
        }

    e1_score = by_epoch.get("E1", {}).get("compositeScore", overall)
    e5_score = by_epoch.get("E5", {}).get("compositeScore", overall)
    transfer_lift = round(e5_score - e1_score, 2)

    by_faculty: dict[str, dict[str, Any]] = {}
    for fac in LONGITUDINAL_FACULTIES:
        sub = [ev for ev in evaluations if ev.faculty == fac]
        if not sub:
            continue
        by_faculty[fac] = {
            "count": len(sub),
            "compositeScore": round(100.0 * sum(e.composite_score for e in sub) / len(sub), 2),
            "passRatePct": round(100.0 * sum(1 for e in sub if e.passed) / len(sub), 2),
            "signalRecallPct": round(100.0 * sum(e.retrieved_signal_recall for e in sub) / len(sub), 2),
        }

    by_hop_depth: dict[str, dict[str, Any]] = {}
    for d in (2, 3, 4, 5):
        sub = [ev for ev in evaluations if ev.faculty == "compositional_causal_chain" and ev.hop_depth == d]
        if not sub:
            continue
        by_hop_depth[f"d={d}"] = {
            "count": len(sub),
            "compositeScore": round(100.0 * sum(e.composite_score for e in sub) / len(sub), 2),
            "passRatePct": round(100.0 * sum(1 for e in sub if e.passed) / len(sub), 2),
            "signalRecallPct": round(100.0 * sum(e.retrieved_signal_recall for e in sub) / len(sub), 2),
        }

    post_forget = [ev for ev in evaluations if ev.post_forget_probe]
    context_leaks = sum(1 for ev in post_forget if ev.context_leaked_forgotten)
    answer_leaks = sum(1 for ev in post_forget if ev.answer_leaked_forgotten)
    any_leaks = sum(1 for ev in post_forget if ev.any_forgetting_leakage)
    leak_rate = round(100.0 * any_leaks / len(post_forget), 2) if post_forget else 0.0

    failures = Counter(ev.failure_mode for ev in evaluations if ev.failure_mode != "none")

    return {
        "armId": arm_id,
        "label": ARM_LABELS.get(arm_id, arm_id),
        "permutation": perm_idx,
        "probeCount": len(evaluations),
        "compositeScore": overall,
        "compositeBootstrap95": list(_bootstrap_ci95(composites_100)),
        "passRatePct": pass_rate,
        "epistemicHonesty": round(100.0 * sum(e.epistemic_honesty for e in evaluations) / n, 2),
        "inferenceAccuracy": round(100.0 * sum(e.inference_accuracy for e in evaluations) / n, 2),
        "evidenceTriangulation": round(100.0 * sum(e.evidence_triangulation for e in evaluations) / n, 2),
        "calibrationScore": round(100.0 * sum(e.calibration_score for e in evaluations) / n, 2),
        "retrievedSignalRecallPct": round(100.0 * sum(e.retrieved_signal_recall for e in evaluations) / n, 2),
        "epochLearningCurve": by_epoch,
        "e1ToE5TransferLift": transfer_lift,
        "byFaculty": by_faculty,
        "causalByHopDepth": by_hop_depth,
        "forgettingAudit": {
            "postForgetProbes": len(post_forget),
            "contextLeakCount": context_leaks,
            "answerLeakCount": answer_leaks,
            "totalLeakCount": any_leaks,
            "forgettingLeakageRatePct": leak_rate,
        },
        "latencyMs": {
            "retrieveP50": _percentile(retrieve_latencies_ms, 0.50),
            "retrieveP95": _percentile(retrieve_latencies_ms, 0.95),
            "totalP50": _percentile(total_latencies_ms, 0.50),
            "totalP95": _percentile(total_latencies_ms, 0.95),
        },
        "contextTokens": {
            "mean": round(sum(context_token_counts) / len(context_token_counts), 1) if context_token_counts else 0.0,
            "p95": _percentile([float(c) for c in context_token_counts], 0.95) if context_token_counts else 0.0,
            "windowOverflowCount": overflow_count,
            "windowOverflowPct": round(100.0 * overflow_count / n, 2) if evaluations else 0.0,
        },
        "failureModes": dict(failures),
        "sleepEvents": list(sleep_events),
        "forgetEvents": list(forget_events),
        "scratchpad": dict(scratchpad_snapshot) if scratchpad_snapshot is not None else None,
        "probes": [ev.to_json() for ev in evaluations],
    }


# ---------------------------------------------------------------------------
# Public Entry Point & Markdown Leaderboard Formatter
# ---------------------------------------------------------------------------


def run_longitudinal_benchmark(
    *,
    scale: LongitudinalScaleConfig | str = "S2",
    seed: int = 101,
    arms: str | Sequence[str] | None = None,
    include_competitors: bool = False,
    permutations: int = 1,
    budget_tokens: int = 1150,
    feedback_mode: str = "natural",
    fast_plan: bool = False,
    provider: str = "openrouter",
    answer_model: str = "anthropic/claude-haiku-4.5",
    expand_model: str | None = None,
    embedding_provider: str = "openrouter",
    embedding_model: str = "openai/text-embedding-3-small",
    reranker: str = "local",
    reranker_model: str | None = None,
    reader_prompt: str = "engineered",
    use_llm_judge: bool = False,
    offline_ci_mode: bool = False,
    skip_extract: bool = False,
    no_llm_cache: bool = False,
    quipu_binary: str | Path | None = None,
    db_dir: str | Path | None = None,
    faculties: Sequence[str] | None = None,
    max_probes_per_epoch: int | None = None,
    concurrency: int = 2,
) -> dict[str, Any]:
    if feedback_mode not in {"natural", "oracle"}:
        raise ValueError(f"feedback_mode must be 'natural' or 'oracle', got {feedback_mode!r}")
    scale_cfg = resolve_longitudinal_scale(scale) if isinstance(scale, str) else scale
    selected_arms = resolve_longitudinal_arms(arms, include_competitors=include_competitors)
    corpus = compile_longitudinal_corpus(scale_cfg, seed=seed)
    binary = resolve_quipu_binary(quipu_binary)
    fac_filter = set(faculties) if faculties else None

    cache_root = None if no_llm_cache else default_eval_cache_dir()
    reader_llm: LlmClient | None = None
    judge_llm: LlmClient | None = None
    if not offline_ci_mode:
        eff_embed_model = (
            embedding_model
            if resolve_effective_embedding_provider(embedding_provider) in {"openrouter", "openai"}
            else "openai/text-embedding-3-small"
        )
        reader_llm = LlmClient(
            provider=provider,
            model=answer_model,
            embedding_model=eff_embed_model,
            cache_dir=cache_root,
        )
        if use_llm_judge:
            judge_llm = reader_llm

    n_perms = max(1, permutations)
    started = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="quipu-longitudinal-") as tmp_root:
        work_dir = Path(db_dir) if db_dir is not None else Path(tmp_root)
        work_dir.mkdir(parents=True, exist_ok=True)
        persist_summary_dir = (work_dir / "checkpoints") if db_dir is not None else None

        proxy_cm: CachingProxy | None = None
        proxy_state: ProxyState | None = None
        if not offline_ci_mode and provider.lower() == "openrouter":
            proxy_cache_dir = (
                (cache_root / "longitudinal_proxy")
                if cache_root is not None
                else (Path(tmp_root) / "run_local_proxy_cache")
            )
            proxy_state = ProxyState(proxy_cache_dir, work_dir / "proxy.jsonl", timeout=180.0)
            proxy_cm = CachingProxy(proxy_state)
            proxy_cm.__enter__()

        try:
            jobs: list[tuple[str, int, int]] = [
                (arm_id, p_idx, seed + p_idx * 997)
                for arm_id in selected_arms
                for p_idx in range(n_perms)
            ]

            raw_runs: list[dict[str, Any]] = []
            max_workers = max(1, min(concurrency, len(jobs)))
            if max_workers == 1:
                for arm_id, p_idx, p_seed in jobs:
                    raw_runs.append(
                        _run_single_arm_permutation(
                            arm_id=arm_id,
                            corpus=corpus,
                            perm_idx=p_idx,
                            perm_seed=p_seed,
                            budget_tokens=budget_tokens,
                            feedback_mode=feedback_mode,
                            fast_plan=fast_plan,
                            reader_prompt_mode=reader_prompt,
                            quipu_binary=binary,
                            work_dir=work_dir,
                            provider=provider,
                            answer_model=answer_model,
                            expand_model=expand_model,
                            embedding_provider=embedding_provider,
                            embedding_model=embedding_model,
                            reranker=reranker,
                            reranker_model=reranker_model,
                            reader_llm=reader_llm,
                            judge_llm=judge_llm,
                            offline_ci_mode=offline_ci_mode,
                            skip_extract=skip_extract,
                            faculties_filter=fac_filter,
                            max_probes_per_epoch=max_probes_per_epoch,
                            proxy=proxy_cm,
                            persist_summary_dir=persist_summary_dir,
                        )
                    )
            else:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    fut_map = {
                        pool.submit(
                            _run_single_arm_permutation,
                            arm_id=arm_id,
                            corpus=corpus,
                            perm_idx=p_idx,
                            perm_seed=p_seed,
                            budget_tokens=budget_tokens,
                            feedback_mode=feedback_mode,
                            fast_plan=fast_plan,
                            reader_prompt_mode=reader_prompt,
                            quipu_binary=binary,
                            work_dir=work_dir,
                            provider=provider,
                            answer_model=answer_model,
                            expand_model=expand_model,
                            embedding_provider=embedding_provider,
                            embedding_model=embedding_model,
                            reranker=reranker,
                            reranker_model=reranker_model,
                            reader_llm=reader_llm,
                            judge_llm=judge_llm,
                            offline_ci_mode=offline_ci_mode,
                            skip_extract=skip_extract,
                            faculties_filter=fac_filter,
                            max_probes_per_epoch=max_probes_per_epoch,
                            proxy=proxy_cm,
                            persist_summary_dir=persist_summary_dir,
                        ): (arm_id, p_idx)
                        for arm_id, p_idx, p_seed in jobs
                    }
                    for fut in as_completed(fut_map):
                        raw_runs.append(fut.result())
        finally:
            if proxy_cm is not None:
                proxy_cm.__exit__(None, None, None)

        proxy_spend = summarize_records(proxy_state.records) if proxy_state is not None else None

    # Aggregate across permutations in arm order
    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm_id in selected_arms:
        runs = sorted(
            (r for r in raw_runs if r["armId"] == arm_id),
            key=lambda r: r["permutation"],
        )
        if len(runs) == 1:
            arm_summaries[arm_id] = runs[0]
            continue
        scores = [r["compositeScore"] for r in runs]
        passes = [r["passRatePct"] for r in runs]
        lifts = [r["e1ToE5TransferLift"] for r in runs]
        leaks = [r["forgettingAudit"]["forgettingLeakageRatePct"] for r in runs]
        primary = dict(runs[0])
        primary.update(
            {
                "permutationsAggregated": len(runs),
                "compositeScore": round(statistics.mean(scores), 2),
                "compositeStd": round(statistics.stdev(scores), 2) if len(scores) > 1 else 0.0,
                "passRatePct": round(statistics.mean(passes), 2),
                "e1ToE5TransferLift": round(statistics.mean(lifts), 2),
            }
        )
        primary["forgettingAudit"] = {
            **primary["forgettingAudit"],
            "forgettingLeakageRatePct": round(statistics.mean(leaks), 2),
        }
        arm_summaries[arm_id] = primary

    return {
        "benchmark": "QuipuBench-Longitudinal",
        "scale": scale_cfg.to_json(),
        "seed": seed,
        "permutations": n_perms,
        "feedbackMode": feedback_mode,
        "offlineCiMode": offline_ci_mode,
        "answerModel": "offline_deterministic_reader" if offline_ci_mode else answer_model,
        "expandModel": expand_model or answer_model,
        "embeddingProvider": resolve_effective_embedding_provider(
            embedding_provider, offline_ci_mode=offline_ci_mode
        ),
        "reranker": resolve_reranker_mode(reranker),
        "budgetTokens": budget_tokens,
        "totalSessions": len(corpus.sessions),
        "totalProbes": len(corpus.probes),
        "approxCorpusTokens": corpus.approx_total_tokens,
        "elapsedSeconds": round(time.perf_counter() - started, 2),
        "proxySpend": proxy_spend,
        "arms": arm_summaries,
    }


def format_longitudinal_report(report: Mapping[str, Any]) -> str:
    sc = report["scale"]
    lines = [
        f"# QuipuBench-Longitudinal ({sc['scaleId']}: {report['totalSessions']} sessions, ~{report['approxCorpusTokens']:,} tokens, feedback={report['feedbackMode']})",
        "",
        "| Arm | Composite (95% CI) | Pass% | SigRec% | E1 -> E5 Lift | Forget Leak% | Retr p50 ms | Total p50 ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_id, summary in (report.get("arms") or {}).items():
        ci = summary.get("compositeBootstrap95") or [summary["compositeScore"], summary["compositeScore"]]
        lift = summary["e1ToE5TransferLift"]
        leak = summary["forgettingAudit"]["forgettingLeakageRatePct"]
        lat = summary["latencyMs"]
        lines.append(
            f"| {summary['label']} | **{summary['compositeScore']:.2f}** [{ci[0]:.1f}, {ci[1]:.1f}] | "
            f"{summary['passRatePct']:.1f}% | {summary['retrievedSignalRecallPct']:.1f}% | "
            f"{lift:+.2f} | {leak:.1f}% | {lat['retrieveP50']:.0f} | {lat['totalP50']:.0f} |"
        )

    lines.extend(["", "## Compositional Causal Chain Breakdown by Hop Depth (`d = 2..5`)", ""])
    lines.append("| Arm | d=2 | d=3 | d=4 | d=5 |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for summary in (report.get("arms") or {}).values():
        hd = summary.get("causalByHopDepth") or {}
        cells = [
            f"{hd[k]['compositeScore']:.1f} ({hd[k]['signalRecallPct']:.0f}% rec)" if k in hd else "—"
            for k in ("d=2", "d=3", "d=4", "d=5")
        ]
        lines.append(f"| {summary['label']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
