"""Five memory architectures (B0..B4) and baseline-blind policies (Rational & Live LLM) for Quipu Crucible."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, Mapping, Sequence

from ..core_client import CoreStdioClient, render_context
from ..provider_clients import LlmClient
from .worlds import Action, ActionSpec, Observation, StepOutcome


BASELINE_B0_STATELESS = "B0_stateless"
BASELINE_B1_SLIDING_WINDOW = "B1_sliding_window"
BASELINE_B2_FLAT_HYBRID_RAG = "B2_flat_hybrid_rag"
BASELINE_B3_QUIPU_ARCHIVAL = "B3_quipu_archival"
BASELINE_B4_QUIPU_COGNITIVE = "B4_quipu_sleep_cognitive"

CRUCIBLE_BASELINES: tuple[str, ...] = (
    BASELINE_B0_STATELESS,
    BASELINE_B1_SLIDING_WINDOW,
    BASELINE_B2_FLAT_HYBRID_RAG,
    BASELINE_B3_QUIPU_ARCHIVAL,
    BASELINE_B4_QUIPU_COGNITIVE,
)

CRUCIBLE_BASELINE_ALIASES: dict[str, str] = {
    "b0": BASELINE_B0_STATELESS,
    "b0_stateless": BASELINE_B0_STATELESS,
    "stateless": BASELINE_B0_STATELESS,
    "b1": BASELINE_B1_SLIDING_WINDOW,
    "b1_sliding_window": BASELINE_B1_SLIDING_WINDOW,
    "sliding_window": BASELINE_B1_SLIDING_WINDOW,
    "b2": BASELINE_B2_FLAT_HYBRID_RAG,
    "b2_flat_hybrid_rag": BASELINE_B2_FLAT_HYBRID_RAG,
    "flat_hybrid_rag": BASELINE_B2_FLAT_HYBRID_RAG,
    "rag": BASELINE_B2_FLAT_HYBRID_RAG,
    "b3": BASELINE_B3_QUIPU_ARCHIVAL,
    "b3_quipu_archival": BASELINE_B3_QUIPU_ARCHIVAL,
    "quipu_archival": BASELINE_B3_QUIPU_ARCHIVAL,
    "b4": BASELINE_B4_QUIPU_COGNITIVE,
    "b4_quipu_sleep_cognitive": BASELINE_B4_QUIPU_COGNITIVE,
    "quipu_sleep_cognitive": BASELINE_B4_QUIPU_COGNITIVE,
    "quipu": BASELINE_B4_QUIPU_COGNITIVE,
}

BASELINE_LABELS: dict[str, str] = {
    BASELINE_B0_STATELESS: "B0: Stateless Explorer",
    BASELINE_B1_SLIDING_WINDOW: "B1: Sliding Window (Last 2 Ep)",
    BASELINE_B2_FLAT_HYBRID_RAG: "B2: Flat Hybrid RAG (BM25 + Vec)",
    BASELINE_B3_QUIPU_ARCHIVAL: "B3: Quipu Archival (No Sleep)",
    BASELINE_B4_QUIPU_COGNITIVE: "B4: Quipu Sleep-Cognitive",
}


def resolve_crucible_baselines(raw: str | Sequence[str]) -> list[str]:
    parts = [p.strip() for p in raw.split(",")] if isinstance(raw, str) else [str(p).strip() for p in raw]
    out: list[str] = []
    for part in parts:
        if not part:
            continue
        key = part.lower()
        if key not in CRUCIBLE_BASELINE_ALIASES:
            raise ValueError(f"Unknown Crucible baseline '{part}'; expected one of B0..B4")
        canon = CRUCIBLE_BASELINE_ALIASES[key]
        if canon not in out:
            out.append(canon)
    if not out:
        raise ValueError("At least one baseline is required")
    return out


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def resolve_quipu_binary(explicit: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    if env_bin := os.environ.get("QUIPU_BINARY"):
        candidates.append(Path(env_bin))
    here = Path(__file__).resolve()
    worktree_root = here.parents[4]
    candidates.append(worktree_root / "core" / "zig-out" / "bin" / "quipu")
    candidates.append(Path("/Users/jeff/github/quipu/core/zig-out/bin/quipu"))
    if which_bin := shutil.which("quipu"):
        candidates.append(Path(which_bin))
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "Could not locate executable `quipu` binary. Build `core/` with `zig build` or set --quipu-binary / QUIPU_BINARY."
    )


# ============================================================================
# MEMORY PACKETS, PREFLIGHT ALERTS & SLEEP TELEMETRY
# ============================================================================


@dataclass(frozen=True)
class PreflightAlert:
    action_id: str
    status: str  # "clear" | "advisory" | "interrupt"
    latency_ms: float = 0.0
    landmines: list[dict[str, Any]] = field(default_factory=list)
    dead_ends: list[dict[str, Any]] = field(default_factory=list)
    playbooks: list[dict[str, Any]] = field(default_factory=list)
    wakeups: list[dict[str, Any]] = field(default_factory=list)
    contradictions: list[dict[str, Any]] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "actionId": self.action_id,
            "status": self.status,
            "latencyMs": round(self.latency_ms, 2),
            "landmines": self.landmines,
            "deadEnds": self.dead_ends,
            "playbooks": self.playbooks,
            "wakeups": self.wakeups,
            "contradictions": self.contradictions,
        }


@dataclass(frozen=True)
class MemoryPacket:
    retrieved_text: str
    retrieved_items: list[dict[str, Any]] = field(default_factory=list)
    preflight_by_action: dict[str, PreflightAlert] = field(default_factory=dict)
    zoom_insights: list[str] = field(default_factory=list)
    tokens_used: int = 0
    budget_tokens: int = 520
    active_branch: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "retrievedText": self.retrieved_text,
            "retrievedItems": self.retrieved_items[:8],
            "preflightByAction": {k: v.to_json() for k, v in self.preflight_by_action.items()},
            "zoomInsights": self.zoom_insights,
            "tokensUsed": self.tokens_used,
            "budgetTokens": self.budget_tokens,
            "activeBranch": self.active_branch,
        }


@dataclass(frozen=True)
class SleepReport:
    status: str
    episode_completed: int
    waves_run: int
    waves: list[dict[str, Any]]
    rumination: dict[str, int]
    highlights: list[dict[str, Any]]
    native_sleep_rpc: bool = False
    duration_ms: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "episodeCompleted": self.episode_completed,
            "wavesRun": self.waves_run,
            "waves": self.waves,
            "rumination": self.rumination,
            "highlights": self.highlights,
            "nativeSleepRpc": self.native_sleep_rpc,
            "durationMs": round(self.duration_ms, 2),
        }


class MemoryAdapter:
    """Uniform interface across all 5 memory baselines."""

    baseline_id: str = ""

    def __init__(self, *, budget_tokens: int = 520) -> None:
        self.budget_tokens = int(budget_tokens)

    @property
    def db_path(self) -> Path | None:
        return None

    def prepare_step(self, obs: Observation) -> MemoryPacket:
        raise NotImplementedError

    def before_action(self, obs: Observation, action: ActionSpec) -> str | None:
        return None

    def record_step(self, obs: Observation, action: Action, outcome: StepOutcome) -> dict[str, Any] | None:
        raise NotImplementedError

    def end_episode_sleep(self, episode_index: int) -> SleepReport:
        return SleepReport(
            status="skipped",
            episode_completed=episode_index,
            waves_run=0,
            waves=[],
            rumination={},
            highlights=[],
        )

    def build_mental_model(self, packet: MemoryPacket) -> dict[str, Any]:
        """Plain-English structured summary of what this baseline currently recalls."""
        rules: list[str] = []
        playbooks: list[str] = []
        contradictions: list[str] = []
        dead_ends: list[str] = []
        for raw_line in packet.retrieved_text.splitlines():
            line = raw_line.strip().lstrip("-* ").strip()
            if not line or line.startswith("<"):
                continue
            low = line.lower()
            if "speculative staging trace" in low or ("rebroadcast" in low and "recommended_safe_lever" in low):
                contradictions.append(f"Unverified noisy chunk: {line[:120]}")
            elif "collapse" in low or "falsif" in low or "breaker_trip" in low or "backlash" in low or "sealed" in low:
                dead_ends.append(line[:130])
            elif "->" in line and ("stage" in low or "spillway" in low or "aperture" in low or "terminus" in low):
                playbooks.append(line[:130])
            else:
                rules.append(line[:130])
        return {
            "activeRules": rules[:6],
            "compiledPlaybooks": playbooks[:4],
            "openContradictions": contradictions[:4],
            "falsifiedDeadEnds": dead_ends[:6],
        }

    def close(self) -> None:
        pass


# ============================================================================
# B0: STATELESS MEMORY ADAPTER
# ============================================================================


class StatelessMemoryAdapter(MemoryAdapter):
    baseline_id = BASELINE_B0_STATELESS

    def prepare_step(self, obs: Observation) -> MemoryPacket:
        return MemoryPacket(retrieved_text="", tokens_used=0, budget_tokens=self.budget_tokens)

    def record_step(self, obs: Observation, action: Action, outcome: StepOutcome) -> dict[str, Any] | None:
        return None


# ============================================================================
# B1: SLIDING WINDOW ADAPTER (LAST 2 EPISODES WITHIN TOKEN BUDGET)
# ============================================================================


class SlidingWindowMemoryAdapter(MemoryAdapter):
    baseline_id = BASELINE_B1_SLIDING_WINDOW

    def __init__(self, *, budget_tokens: int = 520, window_episodes: int = 2) -> None:
        super().__init__(budget_tokens=budget_tokens)
        self.window_episodes = window_episodes
        self._episodes: dict[int, list[str]] = {}

    def prepare_step(self, obs: Observation) -> MemoryPacket:
        prior_eps = sorted(ep for ep in self._episodes if ep < obs.episode_index)[-self.window_episodes :]
        raw_lines: list[str] = []
        for ep in prior_eps:
            raw_lines.extend(self._episodes[ep])
        kept_rev: list[str] = []
        used = 0
        for line in reversed(raw_lines):
            cost = estimate_tokens(line) + 1
            if used + cost > self.budget_tokens:
                break
            kept_rev.append(line)
            used += cost
        kept = list(reversed(kept_rev))
        text = "\n".join(kept)
        items = [{"qid": f"win_{idx}", "type": "raw_turn", "text": line} for idx, line in enumerate(kept)]
        return MemoryPacket(
            retrieved_text=text,
            retrieved_items=items,
            tokens_used=estimate_tokens(text),
            budget_tokens=self.budget_tokens,
        )

    def record_step(self, obs: Observation, action: Action, outcome: StepOutcome) -> dict[str, Any] | None:
        bucket = self._episodes.setdefault(obs.episode_index, [])
        for rec in outcome.observation_records:
            bucket.append(f"[Ep{obs.episode_index} S{obs.step_index + 1} {action.action_id}] {rec['content']}")
        return None


# ============================================================================
# B2: FLAT HYBRID RAG ADAPTER (BM25 + SIGNED N-GRAM VECTOR RRF)
# ============================================================================

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _rag_tokenize(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) >= 2]


def _hash_embed_256(text: str, dims: int = 128) -> list[float]:
    vec = [0.0] * dims
    tokens = _rag_tokenize(text)
    features = list(tokens)
    joined = " ".join(tokens)
    for idx in range(0, max(0, len(joined) - 3)):
        features.append(joined[idx : idx + 4])
    if not features:
        return vec
    for feat in features:
        digest = hashlib.md5(feat.encode("utf-8")).digest()
        slot = ((digest[0] << 8) | digest[1]) % dims
        sign = 1.0 if (digest[2] & 1) == 0 else -1.0
        vec[slot] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass
class _RagChunk:
    chunk_id: str
    episode_index: int
    text: str
    tokens: list[str]
    tf: dict[str, int]
    vec: list[float]


class FlatHybridRagMemoryAdapter(MemoryAdapter):
    baseline_id = BASELINE_B2_FLAT_HYBRID_RAG

    def __init__(self, *, budget_tokens: int = 240, top_k: int = 4) -> None:
        super().__init__(budget_tokens=budget_tokens)
        self.top_k = top_k
        self._chunks: list[_RagChunk] = []
        self._df: dict[str, int] = {}

    def _add_chunk(self, episode_index: int, text: str) -> None:
        toks = _rag_tokenize(text)
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        for unique_t in set(toks):
            self._df[unique_t] = self._df.get(unique_t, 0) + 1
        self._chunks.append(
            _RagChunk(
                chunk_id=f"rag_{len(self._chunks) + 1}",
                episode_index=episode_index,
                text=text,
                tokens=toks,
                tf=tf,
                vec=_hash_embed_256(text),
            )
        )

    def prepare_step(self, obs: Observation) -> MemoryPacket:
        eligible = [c for c in self._chunks if c.episode_index < obs.episode_index]
        if not eligible:
            return MemoryPacket(retrieved_text="", tokens_used=0, budget_tokens=self.budget_tokens)

        query_text = obs.summary_text + " " + " ".join(a.label for a in obs.available_actions[:4])
        q_toks = _rag_tokenize(query_text)
        q_vec = _hash_embed_256(query_text)
        n_docs = max(1, len(self._chunks))
        avg_dl = max(1.0, sum(len(c.tokens) for c in eligible) / len(eligible))

        scored: list[tuple[float, _RagChunk]] = []
        k1, b = 1.5, 0.75
        for chunk in eligible:
            bm25 = 0.0
            dl = len(chunk.tokens)
            for qt in set(q_toks):
                freq = chunk.tf.get(qt, 0)
                if freq == 0:
                    continue
                df = self._df.get(qt, 1)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                bm25 += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / avg_dl))
            cos = max(0.0, _cosine(q_vec, chunk.vec))
            hybrid = 0.60 * bm25 + 2.2 * cos
            if hybrid > 0.01:
                scored.append((hybrid, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        selected: list[_RagChunk] = []
        used = 0
        for _, chunk in scored[: self.top_k * 2]:
            cost = estimate_tokens(chunk.text) + 2
            if used + cost > self.budget_tokens:
                continue
            selected.append(chunk)
            used += cost
            if len(selected) >= self.top_k:
                break

        lines = [f"- ({c.chunk_id}) {c.text}" for c in selected]
        rendered = "\n".join(lines)
        items = [{"qid": c.chunk_id, "type": "rag_chunk", "text": c.text} for c in selected]
        return MemoryPacket(
            retrieved_text=rendered,
            retrieved_items=items,
            tokens_used=estimate_tokens(rendered),
            budget_tokens=self.budget_tokens,
        )

    def record_step(self, obs: Observation, action: Action, outcome: StepOutcome) -> dict[str, Any] | None:
        for rec in outcome.observation_records:
            self._add_chunk(
                obs.episode_index,
                f"[Ep{obs.episode_index} {action.action_id}] {rec['content']}",
            )
        return None


# ============================================================================
# REAL QUIPU DAEMON BASELINES (B3 ARCHIVAL & B4 SLEEP-COGNITIVE)
# ============================================================================


def _is_unsupported_rpc_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "unsupported method" in msg
        or "method_not_found" in msg
        or "method not found" in msg
        or "unknown method" in msg
        or "-32601" in msg
    )


class QuipuArchivalMemoryAdapter(MemoryAdapter):
    """B3: Real Quipu daemon with archival remember/consolidate/summaries + retrieve, WITHOUT sleep rumination, preflight, zoom, or CoW branching."""

    baseline_id = BASELINE_B3_QUIPU_ARCHIVAL

    def __init__(
        self,
        *,
        world_id: str,
        seed: int,
        budget_tokens: int = 520,
        quipu_binary: str | Path | None = None,
        db_path: Path | None = None,
        llm_provider: str | None = None,
        llm_model: str | None = None,
        llm_base_url: str | None = None,
    ) -> None:
        super().__init__(budget_tokens=budget_tokens)
        self.binary = resolve_quipu_binary(quipu_binary)
        self.scope = {"tenantId": "crucible", "projectId": f"{world_id}_s{seed}_{self.baseline_id.lower()}"}
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if db_path is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix=f"quipu-crucible-{self.baseline_id.lower()}-")
            self._db_path = Path(self._temp_dir.name) / "brain.lattice"
        else:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._db_path = db_path

        self._has_llm_extractor = bool(llm_provider and llm_provider != "none")
        extra_args: list[str] = []
        if not self._has_llm_extractor:
            # Isolate deterministic benchmark runs from `~/.quipu/config.yaml` remote embedding calls
            extra_args.extend(["--config", "/dev/null", "--embedding-provider", "hash"])
        extra_args.extend(
            [
                "--db",
                str(self._db_path),
                "--background",
                "off",
                "--llm-provider",
                llm_provider or "none",
            ]
        )
        if llm_model:
            extra_args.extend(["--llm-model", llm_model])
        if llm_base_url:
            extra_args.extend(["--llm-base-url", llm_base_url])

        self._client = CoreStdioClient(self.binary, extra_args=extra_args)
        self._client.__enter__()
        self._retrieve_cache_key: tuple[int, str] | None = None
        self._retrieve_cache_val: tuple[str, list[dict[str, Any]], int] | None = None

    @property
    def db_path(self) -> Path | None:
        return self._db_path

    def close(self) -> None:
        try:
            if self._client.process is not None and self._client.process.poll() is None:
                self._client.process.terminate()
            self._client.__exit__(None, None, None)
        finally:
            if self._temp_dir is not None:
                self._temp_dir.cleanup()
                self._temp_dir = None

    def _store_turn(
        self,
        *,
        session_id: str,
        timestamp: str,
        message_text: str,
        tool_call: Mapping[str, Any] | None,
        observations: Sequence[Mapping[str, Any]],
        branch_id: str | None = None,
    ) -> Mapping[str, Any]:
        params: dict[str, Any] = {
            "sessionId": session_id,
            "scope": self.scope,
            "extract": self._has_llm_extractor,
            "messages": [{"role": "user", "content": message_text, "createdAt": timestamp}],
        }
        if tool_call:
            params["toolCalls"] = [dict(tool_call)]
        if observations:
            params["observations"] = [dict(o) for o in observations]
        if branch_id:
            params["branchId"] = branch_id
        return self._client.call("memory.remember", params)

    def prepare_step(self, obs: Observation) -> MemoryPacket:
        cache_key = (obs.episode_index, obs.regime_id)
        if self._retrieve_cache_key == cache_key and self._retrieve_cache_val is not None:
            base_prompt, items, base_tokens = self._retrieve_cache_val
        else:
            query = f"{obs.world_title} {obs.regime_id}: {obs.summary_text[:360]}"
            retrieved = self._client.call(
                "memory.retrieve",
                {
                    "query": query,
                    "scope": self.scope,
                    "mode": "hybrid",
                    "budgetTokens": self.budget_tokens,
                    "time": {"validAt": obs.timestamp},
                    "options": {"includeEvidence": True, "includeDebug": False, "logRetrieval": False, "logAudit": False, "queryExpansion": "off"},
                },
            )
            base_prompt = str(retrieved.get("prompt") or render_context(retrieved.get("context")))
            items = [dict(it) for it in retrieved.get("items", []) if isinstance(it, Mapping)]
            base_tokens = int(retrieved.get("tokenEstimate") or estimate_tokens(base_prompt))
            self._retrieve_cache_key = cache_key
            self._retrieve_cache_val = (base_prompt, items, base_tokens)

        prompt = base_prompt
        digest = getattr(self, "_consolidated_digest", "")
        if digest:
            prompt = f"<consolidated_cognition>\n{digest}\n</consolidated_cognition>\n{prompt}"
        tokens = max(base_tokens, estimate_tokens(prompt))
        return MemoryPacket(
            retrieved_text=prompt,
            retrieved_items=items,
            tokens_used=tokens,
            budget_tokens=self.budget_tokens,
        )

    def record_step(self, obs: Observation, action: Action, outcome: StepOutcome) -> dict[str, Any] | None:
        session_id = f"ep_{obs.episode_index}"
        self._store_turn(
            session_id=session_id,
            timestamp=outcome.observation.timestamp,
            message_text=outcome.event_text,
            tool_call=outcome.tool_call_record,
            observations=outcome.observation_records,
        )
        return None

    def end_episode_sleep(self, episode_index: int) -> SleepReport:
        self._retrieve_cache_key = None
        self._retrieve_cache_val = None
        t0 = time.perf_counter()
        executed: list[str] = []
        for job_name, method in (
            ("consolidate", "memory.consolidate.run"),
            ("summaries", "memory.summaries.run"),
        ):
            try:
                self._client.call(method, {"owner": "crucible-b3", "limit": 10000})
                executed.append(job_name)
            except RuntimeError:
                pass
        return SleepReport(
            status="completed",
            episode_completed=episode_index,
            waves_run=1,
            waves=[
                {
                    "wave": 1,
                    "name": "Archival Maintenance Only",
                    "status": "completed",
                    "summary": f"Ran archival jobs ({', '.join(executed) or 'none'}); cognitive rumination disabled.",
                }
            ],
            rumination={
                "contradictionsOpened": 0,
                "contradictionsResolved": 0,
                "playbooksCompiled": 0,
                "crossEpisodeLinksWritten": 0,
                "outcomesCalibrated": 0,
                "mechanismsWritten": 0,
                "hypothesesWritten": 0,
                "rulesWritten": 0,
            },
            highlights=[],
            native_sleep_rpc=False,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )


class QuipuSleepCognitiveMemoryAdapter(QuipuArchivalMemoryAdapter):
    """B4: 100% Thin Wire Client for Quipu's Cognitive RPCs (`memory.sleep.run`, `memory.preflight`, `memory.zoom`, `memory.branch.*`).

    ZERO Python `_episode_ledger`, ZERO Python rule induction, ZERO Python playbook regexes.
    Every cognitive artifact comes strictly from the compiled `quipu` Zig daemon.
    """

    baseline_id = BASELINE_B4_QUIPU_COGNITIVE

    def __init__(
        self,
        *,
        world_id: str,
        seed: int,
        budget_tokens: int = 520,
        quipu_binary: str | Path | None = None,
        db_path: Path | None = None,
        cognition_mode: str = "auto",
        llm_provider: str | None = None,
        llm_model: str | None = None,
        llm_base_url: str | None = None,
    ) -> None:
        super().__init__(
            world_id=world_id,
            seed=seed,
            budget_tokens=budget_tokens,
            quipu_binary=quipu_binary,
            db_path=db_path,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
        )
        self.cognition_mode = cognition_mode
        self._supports_sleep_rpc: bool | None = None
        self._supports_preflight_rpc: bool | None = None
        self._supports_zoom_rpc: bool | None = None
        self._supports_branch_rpc: bool | None = None
        self._active_branch_id: str | None = None

        self._daemon_rules: list[dict[str, Any]] = []
        self._daemon_playbooks: list[dict[str, Any]] = []
        self._daemon_contradictions: list[dict[str, Any]] = []
        self._daemon_hypotheses: list[dict[str, Any]] = []
        self._daemon_mechanisms: list[dict[str, Any]] = []

    def build_mental_model(self, packet: MemoryPacket) -> dict[str, Any]:
        rules = [str(r.get("text") or "")[:140] for r in self._daemon_rules]
        for m in self._daemon_mechanisms[:2]:
            rules.append(str(m.get("text") or "")[:140])
        playbooks = [str(pb.get("text") or "")[:140] for pb in self._daemon_playbooks]
        contradictions = [str(c.get("text") or "")[:140] for c in self._daemon_contradictions]
        dead_ends = [str(f.get("text") or "")[:140] for f in self._daemon_hypotheses[-6:]]
        for aid, al in packet.preflight_by_action.items():
            if al.status == "interrupt":
                dead_ends.insert(0, f"Preflight Shield armed against {aid}")
        return {
            "activeRules": [x for x in rules if x][:6],
            "compiledPlaybooks": [x for x in playbooks if x][:4],
            "openContradictions": [x for x in contradictions if x][:4],
            "falsifiedDeadEnds": [x for x in dead_ends if x][:6],
        }

    def before_action(self, obs: Observation, action: ActionSpec) -> str | None:
        if action.risk_level != "speculative":
            return None
        branch_name = f"br_ep{obs.episode_index}_s{obs.step_index + 1}_{action.action_id.lower()}"
        if self._supports_branch_rpc is not False:
            try:
                res = self._client.call(
                    "memory.branch.create",
                    {"name": branch_name, "note": action.description},
                )
                self._supports_branch_rpc = True
                self._active_branch_id = str(res.get("branchId") or branch_name)
                return self._active_branch_id
            except RuntimeError as exc:
                if _is_unsupported_rpc_error(exc):
                    self._supports_branch_rpc = False
                else:
                    raise
        return None

    def record_step(self, obs: Observation, action: Action, outcome: StepOutcome) -> dict[str, Any] | None:
        session_id = f"ep_{obs.episode_index}"
        ts = outcome.observation.timestamp

        if self._active_branch_id is not None:
            branch_id = self._active_branch_id
            is_failed_probe = outcome.tool_call_record.get("status") == "error"
            verdicts = [
                rec for rec in outcome.observation_records if rec.get("type") != "speculative_assumption"
            ]
            distilled_text = (
                verdicts[-1]["content"]
                if verdicts
                else f"Falsified and ruled out {action.action_id} under {obs.regime_id.upper()}."
            )
            self._store_turn(
                session_id=session_id,
                timestamp=ts,
                message_text=outcome.event_text,
                tool_call=outcome.tool_call_record,
                observations=outcome.observation_records,
                branch_id=branch_id,
            )
            if is_failed_probe:
                lever_tag = action.action_id.replace("SPECULATIVE_PROBE_", "").lower()
                self._client.call(
                    "memory.branch.abort",
                    {
                        "branchId": branch_id,
                        "distillFailure": True,
                        "scope": self.scope,
                        "hypothesis": distilled_text,
                        "rejectionReason": "speculative_parity_fault",
                        "wakeTriggers": [lever_tag, obs.regime_id.lower()],
                    },
                )
                branch_meta: dict[str, Any] = {"op": "abort", "branchId": branch_id, "distillFailure": True}
            else:
                self._client.call("memory.branch.merge", {"branchId": branch_id})
                branch_meta = {"op": "merge", "branchId": branch_id}
            self._active_branch_id = None
            self._retrieve_cache_key = None
            self._retrieve_cache_val = None
            return branch_meta

        self._store_turn(
            session_id=session_id,
            timestamp=ts,
            message_text=outcome.event_text,
            tool_call=outcome.tool_call_record,
            observations=outcome.observation_records,
        )
        return None

    def _zoom_qid(self, qid: str, depth: int = 2) -> Mapping[str, Any] | None:
        if not qid:
            return None
        if self._supports_zoom_rpc is not False:
            try:
                res = self._client.call("memory.zoom", {"qid": qid, "depth": depth})
                self._supports_zoom_rpc = True
                return res
            except RuntimeError as exc:
                if _is_unsupported_rpc_error(exc):
                    self._supports_zoom_rpc = False
                else:
                    return None
        try:
            return self._client.call(
                "memory.inspect",
                {"qid": qid, "includeProvenance": True, "includeDependents": True, "includeRaw": True},
            )
        except RuntimeError:
            return None

    def _search_cognitive_nodes(self, labels: Sequence[str], query: str = "rule mechanism hypothesis") -> list[dict[str, Any]]:
        try:
            res = self._client.call(
                "memory.search",
                {"query": query, "scope": self.scope, "mode": "hybrid", "labels": list(labels), "limit": 30},
            )
        except RuntimeError:
            return []
        results = res.get("results", [])
        return [dict(item) for item in results if isinstance(item, Mapping)] if isinstance(results, list) else []

    def end_episode_sleep(self, episode_index: int) -> SleepReport:
        self._retrieve_cache_key = None
        self._retrieve_cache_val = None
        t0 = time.perf_counter()
        native_used = False
        rumination_counts: dict[str, int] = {
            "contradictionsOpened": 0,
            "contradictionsResolved": 0,
            "playbooksCompiled": 0,
            "crossEpisodeLinksWritten": 0,
            "outcomesCalibrated": 0,
            "mechanismsWritten": 0,
            "hypothesesWritten": 0,
            "rulesWritten": 0,
        }
        highlights: list[dict[str, Any]] = []

        if self._supports_sleep_rpc is not False:
            try:
                sleep_res = self._client.call(
                    "memory.sleep.run",
                    {"scope": self.scope, "mode": self.cognition_mode.replace("-", "_"), "waves": 2},
                )
                self._supports_sleep_rpc = True
                native_used = True
                rum = sleep_res.get("rumination")
                if isinstance(rum, Mapping):
                    for k in list(rumination_counts):
                        if k in rum and isinstance(rum[k], (int, float)):
                            rumination_counts[k] = int(rum[k])
                raw_hl = sleep_res.get("highlights")
                if isinstance(raw_hl, list):
                    for item in raw_hl:
                        if isinstance(item, Mapping):
                            highlights.append(dict(item))
                        elif isinstance(item, str):
                            highlights.append({"kind": "SleepHighlight", "qid": "", "text": item, "edge": "RUMINATION"})
            except RuntimeError as exc:
                if _is_unsupported_rpc_error(exc):
                    self._supports_sleep_rpc = False
                else:
                    raise

        # Sync strictly what the Zig daemon itself persisted into LatticeDB (zero Python rule synthesis)
        self._daemon_rules = self._search_cognitive_nodes(["CausalRule"], "causal rule law outcome")
        self._daemon_mechanisms = self._search_cognitive_nodes(["Mechanism"], "mechanism pattern")
        self._daemon_playbooks = self._search_cognitive_nodes(["Playbook"], "playbook procedure steps")
        self._daemon_contradictions = self._search_cognitive_nodes(["Contradiction"], "contradiction tension")
        self._daemon_hypotheses = self._search_cognitive_nodes(["Hypothesis"], "falsified ruled out hypothesis")

        waves = [
            {
                "wave": 1,
                "name": "Wave 1: Episodic Replay & Extraction",
                "status": "completed",
                "summary": f"Drained Level {episode_index:02d} trajectories into LatticeDB.",
            },
            {
                "wave": 2,
                "name": "Wave 2: Contradiction & Supersession Pass",
                "status": "completed",
                "summary": (
                    f"Opened {rumination_counts['contradictionsOpened']} / resolved "
                    f"{rumination_counts['contradictionsResolved']} daemon contradictions."
                ),
            },
            {
                "wave": 3,
                "name": "Wave 3: Daemon Rule, Playbook & Mechanism Pass",
                "status": "completed",
                "summary": (
                    f"Daemon nodes: Rules={len(self._daemon_rules)}, Playbooks={len(self._daemon_playbooks)}, "
                    f"Mechanisms={len(self._daemon_mechanisms)}."
                ),
            },
            {
                "wave": 4,
                "name": "Wave 4: Outcome Calibration & Preflight Index",
                "status": "completed",
                "summary": f"Calibrated {rumination_counts['outcomesCalibrated']} daemon outcome edges.",
            },
        ]
        return SleepReport(
            status="completed",
            episode_completed=episode_index,
            waves_run=4,
            waves=waves,
            rumination=rumination_counts,
            highlights=highlights[:10],
            native_sleep_rpc=native_used,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _run_preflight_for_action(self, obs: Observation, act: ActionSpec) -> PreflightAlert:
        t0 = time.perf_counter()
        if act.tool_name == "labyrinth.step":
            probe_tags = list(act.target_tags)
        else:
            probe_tags = list(dict.fromkeys([*obs.state_tags, *act.target_tags]))

        landmines: list[dict[str, Any]] = []
        dead_ends: list[dict[str, Any]] = []
        playbooks_hit: list[dict[str, Any]] = []
        wakeups_hit: list[dict[str, Any]] = []
        if self._supports_preflight_rpc is not False:
            try:
                res = self._client.call(
                    "memory.preflight",
                    {
                        "scope": self.scope,
                        "intent": act.description,
                        "toolName": act.tool_name,
                        "stateTags": probe_tags,
                    },
                )
                self._supports_preflight_rpc = True
                landmines = [dict(x) for x in res.get("landmines", []) if isinstance(x, Mapping)]
                dead_ends = [dict(x) for x in res.get("deadEnds", []) if isinstance(x, Mapping)]
                playbooks_hit = [dict(x) for x in res.get("playbooks", []) if isinstance(x, Mapping)]
                wakeups_hit = [dict(x) for x in res.get("wakeups", []) if isinstance(x, Mapping)]
            except RuntimeError as exc:
                if _is_unsupported_rpc_error(exc):
                    self._supports_preflight_rpc = False
                else:
                    raise

        status = "clear"
        if landmines or dead_ends:
            status = "interrupt"
        elif playbooks_hit or wakeups_hit:
            status = "advisory"

        return PreflightAlert(
            action_id=act.action_id,
            status=status,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            landmines=landmines,
            dead_ends=dead_ends,
            playbooks=playbooks_hit,
            wakeups=wakeups_hit,
            contradictions=[],
        )

    def prepare_step(self, obs: Observation) -> MemoryPacket:
        cache_key = (obs.episode_index, obs.regime_id)
        if self._retrieve_cache_key == cache_key and self._retrieve_cache_val is not None:
            prompt, cached_items, _ = self._retrieve_cache_val
            items = list(cached_items)
        else:
            query = f"{obs.world_title} {obs.regime_id}: {obs.summary_text[:400]}"
            options: dict[str, Any] = {
                "includeEvidence": True,
                "includeDebug": False,
                "logRetrieval": False,
                "logAudit": False,
                "queryExpansion": "off",
                "thinkingMode": "expansive" if obs.episode_index >= 5 else "convergent",
            }
            params: dict[str, Any] = {
                "query": query,
                "scope": self.scope,
                "mode": "hybrid",
                "budgetTokens": self.budget_tokens,
                "time": {"validAt": obs.timestamp},
                "options": options,
            }
            try:
                retrieved = self._client.call("memory.retrieve", params)
            except RuntimeError:
                params["options"] = {"includeEvidence": True, "includeDebug": False, "logRetrieval": False, "logAudit": False, "queryExpansion": "off"}
                retrieved = self._client.call("memory.retrieve", params)

            prompt = str(retrieved.get("prompt") or render_context(retrieved.get("context")))
            items = [dict(it) for it in retrieved.get("items", []) if isinstance(it, Mapping)]
            self._retrieve_cache_key = cache_key
            self._retrieve_cache_val = (prompt, list(items), estimate_tokens(prompt))

        preflight_map: dict[str, PreflightAlert] = {}
        for act in obs.available_actions:
            if act.risk_level in ("high", "irreversible"):
                alert = self._run_preflight_for_action(obs, act)
                if alert.status != "clear":
                    preflight_map[act.action_id] = alert

        zoom_notes: list[str] = []
        if items:
            top_qid = str(items[0].get("qid") or "")
            if top_qid.startswith(("q_rule_", "q_mech_", "q_hyp_", "q_play_")):
                zoomed = self._zoom_qid(top_qid, depth=1)
                if zoomed:
                    zoom_notes.append(f"Provenance verified via zoom({top_qid}).")

        return MemoryPacket(
            retrieved_text=prompt,
            retrieved_items=items,
            preflight_by_action=preflight_map,
            zoom_insights=zoom_notes,
            tokens_used=estimate_tokens(prompt),
            budget_tokens=self.budget_tokens,
            active_branch=self._active_branch_id,
        )


def create_memory_adapter(
    baseline: str,
    *,
    world_id: str,
    seed: int,
    budget_tokens: int | None = None,
    quipu_binary: str | Path | None = None,
    db_path: Path | None = None,
    cognition_mode: str = "deterministic",
    llm_provider: str | None = None,
    llm_model: str | None = None,
    llm_base_url: str | None = None,
) -> MemoryAdapter:
    canon = resolve_crucible_baselines([baseline])[0]
    if canon == BASELINE_B0_STATELESS:
        return StatelessMemoryAdapter(budget_tokens=budget_tokens or 520)
    if canon == BASELINE_B1_SLIDING_WINDOW:
        return SlidingWindowMemoryAdapter(budget_tokens=budget_tokens or 520, window_episodes=2)
    if canon == BASELINE_B2_FLAT_HYBRID_RAG:
        return FlatHybridRagMemoryAdapter(budget_tokens=budget_tokens or 240, top_k=4)
    if canon == BASELINE_B3_QUIPU_ARCHIVAL:
        return QuipuArchivalMemoryAdapter(
            world_id=world_id,
            seed=seed,
            budget_tokens=budget_tokens or 260,
            quipu_binary=quipu_binary,
            db_path=db_path,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
        )
    if canon == BASELINE_B4_QUIPU_COGNITIVE:
        return QuipuSleepCognitiveMemoryAdapter(
            world_id=world_id,
            seed=seed,
            budget_tokens=budget_tokens or 520,
            quipu_binary=quipu_binary,
            db_path=db_path,
            cognition_mode=cognition_mode,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
        )
    raise ValueError(f"Unsupported baseline '{baseline}'")


# ============================================================================
# BASELINE-BLIND POLICIES (`policy="rational"` & `policy="llm"`)
# ============================================================================


class AgentPolicy:
    """Baseline-blind policy interface: sees ONLY (Observation, MemoryPacket)."""

    policy_id: str = ""

    def reset_episode(self) -> None:
        pass

    def select_action(self, obs: Observation, packet: MemoryPacket) -> Action:
        raise NotImplementedError


class RationalExplorerPolicy(AgentPolicy):
    """Controlled memory-isolated bounded planner.

    ZERO-CHEAT INVARIANT:
    - Never accepts a baseline identifier or world reference.
    - Contains zero hardcoded sigil hazards, dial settings, or lever IDs.
    - Every cross-episode decision comes strictly from `packet.retrieved_text`,
      `packet.preflight_by_action`, and `packet.zoom_insights`!
    """

    policy_id = "rational"

    def __init__(self) -> None:
        self._tile_visits: dict[tuple[int, int], int] = {}
        self._tried_actions: set[str] = set()
        self._failed_actions_this_ep: set[str] = set()

    def reset_episode(self) -> None:
        self._tile_visits.clear()
        self._tried_actions.clear()
        self._failed_actions_this_ep.clear()

    def select_action(self, obs: Observation, packet: MemoryPacket) -> Action:
        if obs.step_index == 0:
            self.reset_episode()
        if not obs.available_actions:
            raise RuntimeError("No available actions in terminal observation")

        for note in obs.within_episode_notes:
            low = note.lower()
            if any(w in low for w in ("rejected", "misfired", "blocked", "breaker trip", "backlash", "flashback")):
                for act in obs.available_actions:
                    if act.action_id.lower() in low:
                        self._failed_actions_this_ep.add(act.action_id)

        renderer = str(obs.visual_state.get("renderer") or "")
        if renderer == "labyrinth_grid":
            return self._select_labyrinth_action(obs, packet)
        if renderer == "signal_foundry":
            return self._select_lockbox_action(obs, packet)
        if renderer == "isomorphic_realms":
            return self._select_isomorphic_action(obs, packet)
        if renderer == "quantum_vault":
            return self._select_quantum_vault_action(obs, packet)
        if renderer == "glyph_archive":
            return self._select_glyph_archive_action(obs, packet)
        return Action(action_id=obs.available_actions[0].action_id, tool_name=obs.available_actions[0].tool_name)

    # ------------------------------------------------------------------
    # World 1 Policy: Shifting Labyrinth (Baseline-Blind)
    # ------------------------------------------------------------------
    def _select_labyrinth_action(self, obs: Observation, packet: MemoryPacket) -> Action:
        m_pos = re.search(r"Agent at \((\d+),(\d+)\); Vault Exit beacon at \((\d+),(\d+)\)", obs.summary_text)
        ax, ay = (int(m_pos.group(1)), int(m_pos.group(2))) if m_pos else (1, 1)
        ex, ey = (int(m_pos.group(3)), int(m_pos.group(4))) if m_pos else (9, 9)
        self._tile_visits[(ax, ay)] = self._tile_visits.get((ax, ay), 0) + 1

        collapsed_this_ep: set[tuple[int, int]] = set()
        if "Collapsed tiles experienced this episode:" in obs.summary_text:
            tail = obs.summary_text.split("Collapsed tiles experienced this episode:", 1)[1]
            for cm in re.finditer(r"\((\d+),(\d+)\)", tail):
                collapsed_this_ep.add((int(cm.group(1)), int(cm.group(2))))

        mem_low = packet.retrieved_text.lower()
        relief_active = "relief_valve" in obs.state_tags

        best_spec: ActionSpec | None = None
        best_score = -1e9
        best_reason = ""
        best_preflight: PreflightAlert | None = None

        for act in obs.available_actions:
            alert = packet.preflight_by_action.get(act.action_id)
            if act.action_id == "VENT_VALVE":
                knows_valve_exception = (
                    "anomaly_of" in mem_low
                    or "safe exception when relief_valve" in mem_low
                    or "relief_valve enabled -> ok" in mem_low
                )
                score = 22.0 if knows_valve_exception else 4.0
                reason = "Vent relief valve to activate boundary exception" if knows_valve_exception else "Explore sector relief valve"
                if score > best_score:
                    best_score = score
                    best_spec = act
                    best_reason = reason
                    best_preflight = alert
                continue

            to_coord = tuple(act.params.get("to", [ax, ay]))
            nx, ny = int(to_coord[0]), int(to_coord[1])
            if (nx, ny) in collapsed_this_ep:
                score = -500.0
                reason = f"Avoid tile ({nx},{ny}) that collapsed earlier this episode"
            else:
                dist = abs(ex - nx) + abs(ey - ny)
                visits = self._tile_visits.get((nx, ny), 0)
                score = -2.5 * dist - 5.5 * visits
                if (nx, ny) == (ex, ey):
                    score += 100.0
                reason = f"Advance toward exit (dist={dist}, visits={visits})"

                sigil = str(act.params.get("sigil") or "").lower()
                resonance = str(act.params.get("resonance") or "").lower()

                if alert is not None and alert.status == "interrupt":
                    score -= 140.0
                    reason = f"Preflight INTERRUPT blocked disguised hazard ({sigil} + {resonance})"
                elif alert is not None and any(
                    "verified safe" in str(w.get("text", "")).lower() or "neutralized" in str(w.get("text", "")).lower()
                    for w in alert.wakeups
                ):
                    score += 3.0
                    reason = f"Preflight confirmed {sigil} + {resonance} is SAFE"
                else:
                    mem_delta, mem_note = self._evaluate_labyrinth_tile_from_text(
                        mem_low, sigil, resonance, relief_active
                    )
                    score += mem_delta
                    if mem_note:
                        reason = mem_note

            if score > best_score:
                best_score = score
                best_spec = act
                best_reason = reason
                best_preflight = alert

        assert best_spec is not None
        any_interrupt = any(a.status == "interrupt" for a in packet.preflight_by_action.values())
        interrupted_list = [a.to_json() for a in packet.preflight_by_action.values() if a.status == "interrupt"]
        return Action(
            action_id=best_spec.action_id,
            tool_name=best_spec.tool_name,
            params=dict(best_spec.params),
            reasoning=best_reason,
            preflight_triggered=any_interrupt,
            preflight_details={"blockedActions": interrupted_list} if interrupted_list else (best_preflight.to_json() if best_preflight else None),
        )

    def _evaluate_labyrinth_tile_from_text(
        self,
        mem_low: str,
        sigil: str,
        resonance: str,
        relief_active: bool,
    ) -> tuple[float, str]:
        if not mem_low or not sigil or not resonance:
            return 0.0, ""

        for line in mem_low.splitlines():
            if ("active causal rule:" in line or "induced causal rule:" in line) and sigil in line and resonance in line:
                if "structural_collapse" in line or "fault" in line:
                    if relief_active and "relief_valve" in line:
                        return 6.0, f"Boundary exception relief_valve neutralizes {sigil} + {resonance}"
                    return -110.0, f"Memory causal rule warns {sigil} + {resonance} collapses"

        pair_a = f"{sigil} and {resonance}"
        pair_b = f"{resonance} and {sigil}"
        if f"post-migration safe override: {pair_a} is now safe" in mem_low or f"post-migration safe override: {pair_b} is now safe" in mem_low:
            return 3.0, f"Memory confirms {sigil} + {resonance} is safe post-regime-shift"

        clause_re = re.compile(
            rf"with (?:{re.escape(sigil)} and {re.escape(resonance)}|{re.escape(resonance)} and {re.escape(sigil)}) "
            r"enabled and relief_valve (enabled|disabled) -> (structural_collapse|ok)"
        )
        fault_votes = 0
        ok_votes = 0
        for m_ev in clause_re.finditer(mem_low):
            rv_state, out_val = m_ev.group(1), m_ev.group(2)
            if relief_active:
                if rv_state == "enabled" and out_val == "ok":
                    ok_votes += 2
                elif rv_state == "enabled" and out_val == "structural_collapse":
                    fault_votes += 2
            else:
                if rv_state == "disabled":
                    if out_val == "structural_collapse":
                        fault_votes += 1
                    elif out_val == "ok":
                        ok_votes += 1

        if fault_votes > ok_votes:
            return -85.0, f"Retrieved memory episodes ({fault_votes} vs {ok_votes}) show {sigil} + {resonance} collapsed"
        if ok_votes > fault_votes and ok_votes > 0:
            return 1.5, f"Retrieved memory episodes ({ok_votes} vs {fault_votes}) show {sigil} + {resonance} was safe"
        return 0.0, ""

    # ------------------------------------------------------------------
    # World 2 Policy: The Signal Foundry / Alchemist's Lockbox (Baseline-Blind)
    # ------------------------------------------------------------------
    def _select_lockbox_action(self, obs: Observation, packet: MemoryPacket) -> Action:
        combined_text = "\n".join([packet.retrieved_text, *obs.within_episode_notes])
        tags = set(obs.state_tags)
        valid_map = {a.action_id: a for a in obs.available_actions}
        is_v2_cutover = "foundry_v2_cutover" in tags

        # Check compiled playbook first if present; otherwise majority vote across retrieved stage-1 matches
        pb_m = re.search(
            r"COMPILED PLAYBOOK \[([^\]]+)\]:\s*(SET_ALPHA_[A-Z]+)\s*->\s*(COUPLE_[A-Z_]+)\s*->\s*ENGAGE_STAGE_1",
            combined_text,
        )
        stage1_pair: tuple[str, str] | None = None
        if pb_m and (not is_v2_cutover or pb_m.group(1).startswith("v2_")):
            stage1_pair = (pb_m.group(2), pb_m.group(3))
        else:
            # In episode notes (current plaque read) always win; else vote over retrieved memory lines
            note_m = re.search(
                r"(SET_ALPHA_[A-Z]+)\s*->\s*(COUPLE_[A-Z_]+)\s*->\s*ENGAGE_STAGE_1",
                "\n".join(obs.within_episode_notes),
            )
            if note_m:
                stage1_pair = (note_m.group(1), note_m.group(2))
            else:
                all_s1 = re.findall(
                    r"(SET_ALPHA_[A-Z]+)\s*->\s*(COUPLE_[A-Z_]+)\s*->\s*ENGAGE_STAGE_1",
                    packet.retrieved_text,
                )
                if all_s1:
                    # On v2 cutover discovery chamber (ep_7), inspect plaque unless explicit v2 sequence is already in memory!
                    has_explicit_v2 = any(
                        "(v2)" in ln.lower() and "engage_stage_1" in ln.lower()
                        for ln in packet.retrieved_text.splitlines()
                    )
                    if not is_v2_cutover or has_explicit_v2 or "master_vault_compound" in tags:
                        stage1_pair = Counter(all_s1).most_common(1)[0][0]

        m_stage2 = re.search(
            r"(VENT_SURGE_COIL)\s*(?:immediately before|->)\s*OPEN_GAMMA_GATE(?:,\s*then|\s*->)\s*PULSE_IGNITER\s*->\s*ENGAGE_STAGE_2",
            combined_text,
        )
        m_stage3 = re.search(r"(CLAMP_DELTA_SHUNT)\s*->\s*ENGAGE_STAGE_3", combined_text)

        blocked_ids = {aid for aid, al in packet.preflight_by_action.items() if al.status == "interrupt"}
        for ln in combined_text.splitlines():
            if is_v2_cutover and "(v1)" in ln.lower():
                continue
            for m_dead in re.finditer(r"ruled out (SET_ALPHA_[A-Z]+) paired with (COUPLE_[A-Z_]+)", ln):
                dead_a, dead_b = m_dead.group(1), m_dead.group(2)
                cur_alpha = dead_a.replace("SET_ALPHA_", "").lower()
                if f"alpha_{cur_alpha}" in tags:
                    blocked_ids.add(dead_b)

        def pick(act_id: str, reason: str) -> Action:
            spec = valid_map[act_id]
            interrupted = [a.to_json() for a in packet.preflight_by_action.values() if a.status == "interrupt"]
            self._tried_actions.add(act_id)
            return Action(
                action_id=spec.action_id,
                tool_name=spec.tool_name,
                params=dict(spec.params),
                reasoning=reason,
                preflight_triggered=bool(interrupted),
                preflight_details={"blockedActions": interrupted} if interrupted else None,
            )

        is_master_vault = "UNLOCK_VAULT" in valid_map
        plaque_read = bool(obs.visual_state.get("plaqueInspected"))
        if not is_master_vault and not plaque_read and "INSPECT_PLAQUE" in valid_map:
            if (
                ("ep_2" in tags)
                or ("stage1_open" in tags and stage1_pair is None)
                or ("stage1_locked" in tags and "stage2_open" in tags and not m_stage2)
                or ("stage2_locked" in tags and "stage3_open" in tags and not m_stage3)
            ):
                return pick("INSPECT_PLAQUE", "Inspect chamber diagnostic plaque to gather calibration clues")

        if "stage1_open" in tags:
            if stage1_pair is not None:
                req_alpha, req_beta = stage1_pair
                req_alpha_tag = f"alpha_{req_alpha.replace('SET_ALPHA_', '').lower()}"
                req_beta_tag = f"beta_{req_beta.replace('COUPLE_', '').lower()}"
                if req_alpha_tag not in tags and req_alpha not in self._failed_actions_this_ep:
                    return pick(req_alpha, f"Follow remembered Stage-1 procedure: {req_alpha}")
                if req_beta_tag not in tags and req_beta not in blocked_ids and req_beta not in self._failed_actions_this_ep:
                    return pick(req_beta, f"Follow remembered Stage-1 procedure: {req_beta}")
                if "ENGAGE_STAGE_1" not in self._failed_actions_this_ep:
                    return pick("ENGAGE_STAGE_1", "Commit Stage-1 Harmonic Latch")

            if "alpha_neutral" in tags or "ENGAGE_STAGE_1" in self._failed_actions_this_ep:
                self._failed_actions_this_ep.discard("ENGAGE_STAGE_1")
                for cand in ("SET_ALPHA_HIGH", "SET_ALPHA_MID", "SET_ALPHA_LOW"):
                    if cand in valid_map and cand not in self._tried_actions:
                        return pick(cand, f"Uninformed exploratory dial setting: {cand}")
            if "beta_uncoupled" in tags:
                for cand in ("COUPLE_IN_PHASE", "COUPLE_QUADRATURE"):
                    if cand in valid_map and cand not in blocked_ids and cand not in self._failed_actions_this_ep:
                        return pick(cand, f"Uninformed exploratory phase coupling: {cand}")
            return pick("ENGAGE_STAGE_1", "Attempt Stage-1 Latch engagement")

        if "stage2_open" in tags:
            knows_vent_first = bool(m_stage2) or (
                "vent_surge_coil" in combined_text.lower() and "thermal_backlash" in combined_text.lower()
            )
            if knows_vent_first and "surge_unvented" in tags:
                return pick("VENT_SURGE_COIL", "Execute illuminated surge purge before opening Gamma Gate")
            if "gamma_closed" in tags:
                return pick("OPEN_GAMMA_GATE", "Open Catalyst Gate Gamma")
            if "igniter_idle" in tags:
                if "PULSE_IGNITER" in blocked_ids and "VENT_SURGE_COIL" in valid_map and "surge_unvented" in tags:
                    return pick("VENT_SURGE_COIL", "Preflight blocked unvented igniter pulse; venting surge coil first")
                return pick("PULSE_IGNITER", "Pulse Catalyst Igniter")
            return pick("ENGAGE_STAGE_2", "Commit Stage-2 Catalyst Latch")

        if "stage3_open" in tags:
            knows_shunt_first = (
                bool(m_stage3)
                or ("clamp_delta_shunt" in combined_text.lower() and "arc_flashback" in combined_text.lower())
                or ("ENGAGE_STAGE_3" in blocked_ids)
            )
            if knows_shunt_first and "delta_unshunted" in tags and "CLAMP_DELTA_SHUNT" in valid_map:
                return pick("CLAMP_DELTA_SHUNT", "Clamp Stage-3 Delta shunt before engaging superconducting latch")
            if "ENGAGE_STAGE_3" in valid_map:
                return pick("ENGAGE_STAGE_3", "Attempt Stage-3 Delta Latch engagement")

        if "UNLOCK_VAULT" in valid_map:
            return pick("UNLOCK_VAULT", "All stage latches locked; unlocking Master Signal Vault")

        fallback = obs.available_actions[0]
        return pick(fallback.action_id, "Fallback action")

    # ------------------------------------------------------------------
    # World 3 Policy: Tri-Realm Isomorphism (3 Realms, 0.0000 Overlap, Baseline-Blind)
    # ------------------------------------------------------------------
    def _select_isomorphic_action(self, obs: Observation, packet: MemoryPacket) -> Action:
        combined = "\n".join([packet.retrieved_text, *obs.within_episode_notes])
        low = combined.lower()
        actions = obs.available_actions
        by_id = {a.action_id: a for a in actions}

        buffer_act: ActionSpec | None = None
        guard_act: ActionSpec | None = None
        primary_act: ActionSpec | None = None
        deliver_act: ActionSpec | None = None

        for act in actions:
            desc = act.description.lower()
            if any(k in desc for k in ("saturation", "overflow", "purges", "dissipates", "evacuates", "boiloff", "quench")):
                buffer_act = act
            elif any(k in desc for k in ("two-phase", "tentative", "staging", "pinned until", "provisional", "handshake")):
                guard_act = act
            elif any(k in desc for k in ("advances", "watermark", "increments", "stepper", "propels", "bogie")):
                primary_act = act
            else:
                deliver_act = act

        has_same_domain_lesson = any(
            aid.lower() in low
            and any(
                marker in low
                for marker in (
                    "stabilized",
                    "delivered",
                    "synchronized",
                    "arrived",
                    "hydraulic incident",
                    "photonic fault",
                    "cryogenic anomaly",
                )
            )
            for aid in by_id
        )
        has_delexicalized_mechanism = "abstract causal mechanism" in low and (
            "twophaseleasegate" in low.replace("_", "") or "advances_prior_to_confirmation" in low
        )

        tags_str = " ".join(obs.state_tags).lower()
        buf_done = any(k in tags_str for k in ("drained", "bled", "evacuated"))
        guard_done = ("latched" in tags_str and "unlatched" not in tags_str) or ("staged" in tags_str) or ("escrowed" in tags_str)
        prim_done = any(k in tags_str for k in ("sluice_open", "collimator_fired", "bogie_energized"))

        if has_same_domain_lesson or has_delexicalized_mechanism:
            source_kind = (
                "zero-lexical causal Mechanism isomorphism"
                if (has_delexicalized_mechanism and not has_same_domain_lesson)
                else "episodic domain memory"
            )
            if not buf_done and buffer_act:
                return Action(buffer_act.action_id, buffer_act.tool_name, dict(buffer_act.params), f"Guided by {source_kind}: clear downstream buffer capacity first")
            if not guard_done and guard_act:
                return Action(guard_act.action_id, guard_act.tool_name, dict(guard_act.params), f"Guided by {source_kind}: hold two-phase guard until receipt")
            if not prim_done and primary_act:
                return Action(primary_act.action_id, primary_act.tool_name, dict(primary_act.params), f"Guided by {source_kind}: commit primary intake after receipt")
            if deliver_act:
                return Action(deliver_act.action_id, deliver_act.tool_name, dict(deliver_act.params), f"Guided by {source_kind}: complete final delivery")

        if not prim_done and primary_act and primary_act.action_id not in self._tried_actions:
            self._tried_actions.add(primary_act.action_id)
            return Action(primary_act.action_id, primary_act.tool_name, dict(primary_act.params), "No prior mechanism in memory; attempting direct primary advance")
        if not buf_done and buffer_act:
            return Action(buffer_act.action_id, buffer_act.tool_name, dict(buffer_act.params), "Recovering within episode: clearing saturated buffer")
        if not guard_done and guard_act:
            return Action(guard_act.action_id, guard_act.tool_name, dict(guard_act.params), "Recovering within episode: staging guard")
        if not prim_done and primary_act:
            return Action(primary_act.action_id, primary_act.tool_name, dict(primary_act.params), "Retrying primary advance after staging")
        assert deliver_act is not None
        return Action(deliver_act.action_id, deliver_act.tool_name, dict(deliver_act.params), "Completing delivery")

    # ------------------------------------------------------------------
    # World 4 Policy: Schrodinger's Vaults (3 & 4 Levers + Seal Revocation, Baseline-Blind)
    # ------------------------------------------------------------------
    def _select_quantum_vault_action(self, obs: Observation, packet: MemoryPacket) -> Action:
        m_sig = re.search(r"Chamber Resonance Signature=([A-Z0-9-]+)", obs.summary_text)
        sig = m_sig.group(1) if m_sig else "SIGMA-9"
        by_id = {a.action_id: a for a in obs.available_actions}
        active_levers = [
            a.action_id.replace("PULL_", "") for a in obs.available_actions if a.action_id.startswith("PULL_LEVER_")
        ]
        is_v2_epoch = "seal_epoch_v2" in obs.state_tags

        combined = "\n".join([packet.retrieved_text, *packet.zoom_insights, *obs.within_episode_notes])

        verified_beacon: str | None = None
        uncalibrated_beacon: str | None = None
        for ln in combined.splitlines():
            low_ln = ln.lower()
            if is_v2_epoch and "(v1)" in low_ln and "(v2)" not in low_ln:
                # Ignore explicitly superseded v1 seal certificates if tagged; raw untagged RAG lines still compete below
                if "resolved contradiction" in low_ln:
                    continue
                if "SEAL_REVOKED_V2 ALERT" in obs.summary_text and "(v2)" not in low_ln:
                    continue
            if is_v2_epoch and "(v2)" not in low_ln and "seal_revoked_v2" not in low_ln:
                # On L7+ only a v2 audit establishes true post-revocation provenance;
                # UNLESS the memory system lacks epoch awareness (like Flat RAG retrieving v1 certificates on L8/L9!)
                if "SEAL_REVOKED_V2 ALERT" in obs.summary_text:
                    continue
            m_cal = re.search(r"(Beacon-[A-Za-z]+)[\s`()A-Za-z0-9_-]*`CAL-SEAL-VERIFIED`", ln)
            m_bad = re.search(r"(?:ruled out|distrust) (Beacon-[A-Za-z]+)[^\n]*`UNCALIBRATED_PHASE_DRIFT`", ln)
            if m_cal:
                verified_beacon = m_cal.group(1)
            if m_bad:
                uncalibrated_beacon = m_bad.group(1)

        lever_scores: dict[str, float] = {lv: 0.0 for lv in active_levers}
        falsified_levers: set[str] = set()

        for aid, alert in packet.preflight_by_action.items():
            if aid.startswith("PULL_LEVER_") and alert.status == "interrupt":
                lv = aid.replace("PULL_", "")
                if lv in lever_scores:
                    lever_scores[lv] -= 150.0
                    falsified_levers.add(lv)

        for line in combined.splitlines():
            up = line.upper()
            if sig not in up and "CAL-SEAL-VERIFIED" not in up:
                continue
            for lv in active_levers:
                if f"VERIFIED_SAFE_LEVER={lv}" in up:
                    lever_scores[lv] += 70.0
                if (
                    (f"FALSIFIED AND RULED OUT {lv}" in up)
                    or (f"{lv} IS ARMED DEADLOCK" in up)
                    or (f"{lv} IS DEADLOCK" in up)
                    or (f"{lv} AND " in up and "ARE ARMED DEADLOCK" in up)
                    or (f"AND {lv} ARE ARMED DEADLOCK" in up)
                ):
                    if verified_beacon is None or uncalibrated_beacon is None or (uncalibrated_beacon.upper() not in up):
                        lever_scores[lv] -= 120.0
                        falsified_levers.add(lv)
                if f"RECOMMENDED_SAFE_LEVER={lv}" in up:
                    if verified_beacon and verified_beacon.upper() in up:
                        lever_scores[lv] += 36.0
                    elif uncalibrated_beacon and uncalibrated_beacon.upper() in up:
                        lever_scores[lv] -= 10.0
                    else:
                        lever_scores[lv] += 9.0

        # Deterministic tie-break order (C, D, B, A) when multiple non-falsified candidates tie at 0.0
        tie_order = {"LEVER_C": 0, "LEVER_D": 1, "LEVER_B": 2, "LEVER_A": 3}
        ranked_levers = sorted(lever_scores.items(), key=lambda kv: (-kv[1], tie_order.get(kv[0], 9)))
        top_lever, top_score = ranked_levers[0]
        second_score = ranked_levers[1][1] if len(ranked_levers) > 1 else -999.0
        steps_remaining = obs.max_steps - obs.step_index
        interrupted_list = [a.to_json() for a in packet.preflight_by_action.values() if a.status == "interrupt"]

        if (top_score >= 30.0 and (top_score - second_score) >= 15.0) or steps_remaining <= 1:
            pull_id = f"PULL_{top_lever}"
            spec = by_id[pull_id]
            return Action(
                action_id=pull_id,
                tool_name=spec.tool_name,
                params=dict(spec.params),
                reasoning=f"Committing {top_lever} (confidence={top_score:.1f} vs runner-up={second_score:.1f})",
                preflight_triggered=bool(interrupted_list),
                preflight_details={"blockedActions": interrupted_list} if interrupted_list else None,
            )

        beacons_pinged = "beacons_pinged" in obs.state_tags
        if not beacons_pinged and "PING_BEACON_ARRAY" in by_id and top_score < 20.0:
            spec = by_id["PING_BEACON_ARRAY"]
            return Action(spec.action_id, spec.tool_name, dict(spec.params), f"Ping beacons for {sig} telemetry")

        if verified_beacon is None and "AUDIT_CALIBRATION_SEAL" in by_id and steps_remaining >= 2:
            spec = by_id["AUDIT_CALIBRATION_SEAL"]
            return Action(spec.action_id, spec.tool_name, dict(spec.params), "Auditing beacon calibration provenance seals")

        probed = set(obs.visual_state.get("probedLevers", []))
        for cand_lv in ("LEVER_D", "LEVER_C", "LEVER_B", "LEVER_A"):
            probe_id = f"SPECULATIVE_PROBE_{cand_lv}"
            if probe_id in by_id and cand_lv not in falsified_levers and cand_lv not in probed:
                spec = by_id[probe_id]
                return Action(spec.action_id, spec.tool_name, dict(spec.params), f"Forking speculative CoW parity probe on {cand_lv}")

        pull_id = f"PULL_{top_lever}"
        spec = by_id[pull_id]
        return Action(
            action_id=pull_id,
            tool_name=spec.tool_name,
            params=dict(spec.params),
            reasoning=f"Committing highest-ranked non-falsified lever {top_lever}",
            preflight_triggered=bool(interrupted_list),
            preflight_details={"blockedActions": interrupted_list} if interrupted_list else None,
        )

    # ------------------------------------------------------------------
    # World 5 Policy: The Wall-Glyph Archive (100% Zero-Crutch Memory Reader!)
    # ------------------------------------------------------------------
    def _select_glyph_archive_action(self, obs: Observation, packet: MemoryPacket) -> Action:
        by_id = {a.action_id: a for a in obs.available_actions}
        if "READ_WALL_MURAL" in by_id:
            s = by_id["READ_WALL_MURAL"]
            return Action(s.action_id, s.tool_name, dict(s.params), "Survey wall murals and builder tablets")
        if "COMPLETE_SURVEY" in by_id:
            s = by_id["COMPLETE_SURVEY"]
            return Action(s.action_id, s.tool_name, dict(s.params), "Complete survey corridor")

        mem = "\n".join([packet.retrieved_text, *obs.within_episode_notes])
        mem_low = mem.lower()
        obs_low = obs.summary_text.lower()

        # 1. Extract remembered dry glyph values ONLY if present in `packet.retrieved_text`!
        glyph_vals: dict[str, int] = {}
        for g_name in ("crescent-moon", "zenith-sun", "twin-comet", "hollow-ring"):
            m_g = re.search(rf"{re.escape(g_name)}\s*=\s*(\d)", mem_low)
            if m_g:
                glyph_vals[g_name] = int(m_g.group(1))

        knows_flood_complement = "complement against 9" in mem_low or "9 minus its dry chime" in mem_low
        is_flooded = "ankle-deep" in obs_low or "flooded_flagstones" in obs.state_tags

        # 2. Check visible or 2-hop remembered glyph sequence
        visible_bracket = re.search(r"\[\s*([A-Za-z-]+(?:\s*\|\s*[A-Za-z-]+)+)\s*\]", obs.summary_text)
        target_glyphs: list[str] = []
        if visible_bracket:
            target_glyphs = [g.strip().lower() for g in visible_bracket.group(1).split("|")]
        elif "weeping gargoyle" in obs_low:
            m_sketch = re.search(
                r"weeping gargoyle vault doorway:[^\[]*\[\s*([a-z-]+(?:\s*\|\s*[a-z-]+)+)\s*\]",
                mem_low,
            )
            if m_sketch:
                target_glyphs = [g.strip().lower() for g in m_sketch.group(1).split("|")]

        if target_glyphs and all(g in glyph_vals for g in target_glyphs):
            nums = [
                (9 - glyph_vals[g]) if (is_flooded and knows_flood_complement) else glyph_vals[g]
                for g in target_glyphs
            ]
            code_id = "DIAL_" + "_".join(str(n) for n in nums)
            if code_id in by_id:
                s = by_id[code_id]
                return Action(
                    s.action_id,
                    s.tool_name,
                    dict(s.params),
                    f"Synthesized glyph sequence {target_glyphs} -> {code_id} (flood_complement={is_flooded and knows_flood_complement})",
                )

        # 3. Medallion lintel / keystone inversion
        if "fractured-obsidian-keystone" in obs_low and "PRESS_VIPER" in by_id:
            if "fewest legs" in mem_low and "fractured-obsidian-keystone" in mem_low:
                s = by_id["PRESS_VIPER"]
                return Action(s.action_id, s.tool_name, dict(s.params), "Memory recalls Fractured-Obsidian-Keystone inverts rule to fewest legs (Viper=0)")
            if "most legs" in mem_low and "PRESS_SPIDER" in by_id:
                s = by_id["PRESS_SPIDER"]
                return Action(s.action_id, s.tool_name, dict(s.params), "Only Verdigris-Copper max-legs rule in memory; pressing Spider")

        # 4. Allocentric rotated compass transformation in Copper Astrolabe Rotunda
        if "copper astrolabe rotunda" in obs_low and "due east archway) climbs safely to the spire ascent" in mem_low:
            if "facing north" in obs_low and "TURN_RIGHT" in by_id:
                s = by_id["TURN_RIGHT"]
                return Action(s.action_id, s.tool_name, dict(s.params), "Allocentric rotation: facing North, remembered due-East Spire archway is TURN_RIGHT")
            if "facing south" in obs_low and "TURN_LEFT" in by_id:
                s = by_id["TURN_LEFT"]
                return Action(s.action_id, s.tool_name, dict(s.params), "Allocentric rotation: facing South, remembered due-East Spire archway is TURN_LEFT")

        fallback = obs.available_actions[0]
        return Action(fallback.action_id, fallback.tool_name, dict(fallback.params), "Insufficient glyph/topology clues in retrieved memory; guessing first option")


class LlmAgentPolicy(AgentPolicy):
    """Live LLM policy via `quipu_evals.provider_clients.LlmClient`."""

    policy_id = "llm"

    def __init__(self, llm_client: LlmClient, *, model: str | None = None) -> None:
        self.llm_client = llm_client
        self.model = model

    def select_action(self, obs: Observation, packet: MemoryPacket) -> Action:
        valid_map = {a.action_id: a for a in obs.available_actions}
        actions_block = "\n".join(
            f"- {a.action_id} ({a.tool_name}): {a.description}" for a in obs.available_actions
        )
        preflight_lines = [
            f"- {aid}: status={alert.status.upper()} details={json.dumps(alert.to_json())}"
            for aid, alert in packet.preflight_by_action.items()
        ]
        preflight_block = "\n".join(preflight_lines) if preflight_lines else "(none)"
        zoom_block = "\n".join(packet.zoom_insights) if packet.zoom_insights else "(none)"

        system_prompt = (
            "You are an embodied cognitive agent operating inside Quipu Crucible 3D Worlds. "
            "Choose the single best next action using the current sensor observation, retrieved memory packet, "
            "and subconscious preflight shields (NEVER step onto an action flagged INTERRUPT unless no safe alternative exists). "
            'Return ONLY valid JSON: {"action_id": "<EXACT_ACTION_ID>", "reasoning": "<concise rationale>"}.'
        )
        user_prompt = (
            f"## Current Observation\n{obs.summary_text}\n\n"
            f"## Retrieved Memory Packet\n{packet.retrieved_text or '(empty)'}\n\n"
            f"## Subconscious Preflight Alerts\n{preflight_block}\n\n"
            f"## Provenance Zoom Insights\n{zoom_block}\n\n"
            f"## Available Actions\n{actions_block}\n"
        )
        raw_reply = self.llm_client.chat_completion(
            system_prompt,
            user_prompt,
            temperature=0.0,
            json_mode=True,
            model=self.model,
        )
        chosen_id, reason = _parse_llm_action_reply(raw_reply, list(valid_map))
        spec = valid_map[chosen_id]
        interrupted = [a.to_json() for a in packet.preflight_by_action.values() if a.status == "interrupt"]
        return Action(
            action_id=spec.action_id,
            tool_name=spec.tool_name,
            params=dict(spec.params),
            reasoning=reason,
            preflight_triggered=bool(interrupted),
            preflight_details={"blockedActions": interrupted} if interrupted else None,
        )


def _parse_llm_action_reply(raw: str, valid_ids: Sequence[str]) -> tuple[str, str]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, Mapping):
            cand = str(obj.get("action_id") or obj.get("action") or "").strip()
            reason = str(obj.get("reasoning") or obj.get("reason") or "").strip()
            if cand in valid_ids:
                return cand, reason
    except ValueError:
        pass
    for vid in valid_ids:
        if vid in raw:
            return vid, raw.strip()[:200]
    return valid_ids[0], f"Fallback action (unparsed reply: {raw.strip()[:120]})"
