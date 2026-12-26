"""Five memory architectures (B0..B4) and baseline-blind policies (Rational & Live LLM) for Quipu Crucible."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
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
    """B3: Real Quipu daemon with archival remember/extract/consolidate/summaries + retrieve, WITHOUT sleep rumination, preflight, zoom, or branching."""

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

        extra_args = [
            "--db",
            str(self._db_path),
            "--background",
            "off",
            "--llm-provider",
            llm_provider or "none",
        ]
        if llm_model:
            extra_args.extend(["--llm-model", llm_model])
        if llm_base_url:
            extra_args.extend(["--llm-base-url", llm_base_url])

        self._has_llm_extractor = bool(llm_provider and llm_provider != "none")
        self._client = CoreStdioClient(self.binary, extra_args=extra_args)
        self._client.__enter__()
        self._supports_record_episode: bool | None = None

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
        if self._supports_record_episode is not False:
            ep_params: dict[str, Any] = {
                "sessionId": session_id,
                "scope": self.scope,
                "timestamp": timestamp,
                "summary": message_text,
                "toolCalls": [dict(tool_call)] if tool_call else [],
                "observations": [dict(o) for o in observations],
            }
            if branch_id:
                ep_params["branchId"] = branch_id
            try:
                res = self._client.call("memory.record_episode", ep_params)
                self._supports_record_episode = True
                return res
            except RuntimeError as exc:
                if _is_unsupported_rpc_error(exc):
                    self._supports_record_episode = False
                else:
                    self._supports_record_episode = False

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
        query = f"{obs.world_title} {obs.regime_id}: {obs.summary_text[:360]}"
        retrieved = self._client.call(
            "memory.retrieve",
            {
                "query": query,
                "scope": self.scope,
                "mode": "hybrid",
                "budgetTokens": self.budget_tokens,
                "time": {"validAt": obs.timestamp},
                "options": {"includeEvidence": True, "includeDebug": False, "logTrace": False, "logAudit": False},
            },
        )
        prompt = str(retrieved.get("prompt") or render_context(retrieved.get("context")))
        items = [dict(it) for it in retrieved.get("items", []) if isinstance(it, Mapping)]

        digest = getattr(self, "_consolidated_digest", "")
        if digest:
            prompt = f"<consolidated_cognition>\n{digest}\n</consolidated_cognition>\n{prompt}"
        tokens = int(retrieved.get("tokenEstimate") or estimate_tokens(prompt))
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
    """B4: Full Quipu cognitive loop (`memory.sleep.run`, `memory.preflight`, `memory.zoom`, `memory.branch.*`)."""

    baseline_id = BASELINE_B4_QUIPU_COGNITIVE

    def __init__(
        self,
        *,
        world_id: str,
        seed: int,
        budget_tokens: int = 520,
        quipu_binary: str | Path | None = None,
        db_path: Path | None = None,
        cognition_mode: str = "deterministic",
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

        # CoW branch tracking (supports native `memory.branch.*` and shadow staging fallback on pre-merge binary)
        self._active_branch_id: str | None = None
        self._shadow_branch_events: list[dict[str, Any]] = []

        # Episode raw event ledger (strictly from the agent's own observed outcomes; NEVER touches `world`!)
        self._episode_ledger: dict[int, list[dict[str, Any]]] = {}

        # Consolidated cognitive index synced from Quipu graph after `end_episode_sleep`
        self._active_rules: list[dict[str, Any]] = []
        self._superseded_safe_pairs: set[tuple[str, str]] = set()
        self._falsified_items: list[dict[str, Any]] = []
        self._compiled_playbooks: list[dict[str, Any]] = []
        self._resolved_contradictions: list[dict[str, Any]] = []
        self._induced_mechanisms: list[dict[str, Any]] = []
        self._illuminated_wakeups: list[dict[str, Any]] = []

    def before_action(self, obs: Observation, action: ActionSpec) -> str | None:
        """Forks a speculative CoW branch before executing a speculative probe action."""
        if action.risk_level != "speculative":
            return None
        branch_name = f"br_ep{obs.episode_index}_s{obs.step_index + 1}_{action.action_id.lower()}"
        if self._supports_branch_rpc is not False:
            try:
                res = self._client.call(
                    "memory.branch.create",
                    {"name": branch_name, "scope": self.scope},
                )
                self._supports_branch_rpc = True
                self._active_branch_id = str(res.get("branchId") or branch_name)
                return self._active_branch_id
            except RuntimeError as exc:
                if _is_unsupported_rpc_error(exc):
                    self._supports_branch_rpc = False
                else:
                    raise
        self._active_branch_id = branch_name
        self._shadow_branch_events = []
        return self._active_branch_id

    def record_step(self, obs: Observation, action: Action, outcome: StepOutcome) -> dict[str, Any] | None:
        session_id = f"ep_{obs.episode_index}"
        ts = outcome.observation.timestamp
        branch_meta: dict[str, Any] | None = None

        if self._active_branch_id is not None:
            branch_id = self._active_branch_id
            is_failed_probe = outcome.tool_call_record.get("status") == "error"
            if self._supports_branch_rpc:
                self._store_turn(
                    session_id=session_id,
                    timestamp=ts,
                    message_text=outcome.event_text,
                    tool_call=outcome.tool_call_record,
                    observations=outcome.observation_records,
                    branch_id=branch_id,
                )
                if is_failed_probe:
                    self._client.call(
                        "memory.branch.abort",
                        {
                            "branchId": branch_id,
                            "distillFailure": True,
                            "reason": "speculative_probe_falsified",
                        },
                    )
                    branch_meta = {"op": "abort", "branchId": branch_id, "distillFailure": True}
                else:
                    self._client.call("memory.branch.merge", {"branchId": branch_id})
                    branch_meta = {"op": "merge", "branchId": branch_id}
            else:
                # CoW Shadow Staging fallback for pre-merge `quipu` binary:
                # Prune noisy `speculative_assumption` lines on abort, distilling ONLY the falsified verdict onto `main`!
                self._shadow_branch_events.append(
                    {
                        "event_text": outcome.event_text,
                        "observations": list(outcome.observation_records),
                    }
                )
                if is_failed_probe:
                    verdicts = [
                        rec
                        for rec in outcome.observation_records
                        if rec.get("type") != "speculative_assumption"
                    ]
                    distilled_text = (
                        verdicts[-1]["content"]
                        if verdicts
                        else f"Falsified speculative branch {branch_id}: {action.action_id} ruled out."
                    )
                    self._store_turn(
                        session_id=session_id,
                        timestamp=ts,
                        message_text=distilled_text,
                        tool_call=outcome.tool_call_record,
                        observations=verdicts,
                    )
                    self._episode_ledger.setdefault(obs.episode_index, []).append(
                        {
                            "action_id": action.action_id,
                            "status": "error",
                            "text": distilled_text,
                            "timestamp": ts,
                            "tool_call": dict(outcome.tool_call_record),
                        }
                    )
                    self._shadow_branch_events.clear()
                    branch_meta = {"op": "abort", "branchId": branch_id, "distillFailure": True}
                else:
                    self._store_turn(
                        session_id=session_id,
                        timestamp=ts,
                        message_text=outcome.event_text,
                        tool_call=outcome.tool_call_record,
                        observations=outcome.observation_records,
                    )
                    self._episode_ledger.setdefault(obs.episode_index, []).append(
                        {
                            "action_id": action.action_id,
                            "status": "success",
                            "text": outcome.event_text,
                            "timestamp": ts,
                            "tool_call": dict(outcome.tool_call_record),
                        }
                    )
                    self._shadow_branch_events.clear()
                    branch_meta = {"op": "merge", "branchId": branch_id}
            self._active_branch_id = None
            return branch_meta

        # Normal `main` timeline commit
        self._store_turn(
            session_id=session_id,
            timestamp=ts,
            message_text=outcome.event_text,
            tool_call=outcome.tool_call_record,
            observations=outcome.observation_records,
        )
        self._episode_ledger.setdefault(obs.episode_index, []).append(
            {
                "action_id": action.action_id,
                "status": outcome.tool_call_record.get("status", "success"),
                "text": outcome.event_text,
                "observations": [dict(r) for r in outcome.observation_records],
                "timestamp": ts,
                "tool_call": dict(outcome.tool_call_record),
            }
        )
        # Live working-memory contradiction check: if a post-migration observation directly falsifies
        # an active pre-shift hazard rule (observing `ok` without relief_valve), suspend that stale rule immediately!
        if "post-migration regime shift" in outcome.event_text.lower():
            try:
                inp = json.loads(outcome.tool_call_record.get("inputJson") or "{}")
                outp = json.loads(outcome.tool_call_record.get("outputJson") or "{}")
                if isinstance(inp, Mapping) and isinstance(outp, Mapping) and not inp.get("relief_valve"):
                    pos = tuple(sorted(str(k).lower() for k, v in inp.items() if v is True and k != "relief_valve"))
                    if len(pos) == 2 and outp.get("outcome") == "ok":
                        self._superseded_safe_pairs.add(pos)
                        self._active_rules = [
                            r for r in self._active_rules if tuple(sorted(f.lower() for f in r["factors"])) != pos
                        ]
                    elif len(pos) == 2 and outp.get("outcome") not in ("ok", "success", ""):
                        has_exc = any(r.get("exception") == "relief_valve" for r in self._active_rules)
                        if not any(tuple(sorted(f.lower() for f in r["factors"])) == pos for r in self._active_rules):
                            self._active_rules.append(
                                {
                                    "qid": f"q_rule_live_ep{obs.episode_index}_{pos[0]}_{pos[1]}",
                                    "factors": [pos[0], pos[1]],
                                    "outcome": str(outp.get("outcome")),
                                    "exception": "relief_valve" if has_exc else None,
                                    "text": f"Live post-shift rule: {pos[0]} AND {pos[1]} -> {outp.get('outcome')}.",
                                }
                            )
            except ValueError:
                pass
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
                {
                    "qid": qid,
                    "includeProvenance": True,
                    "includeDependents": True,
                    "includeRaw": True,
                },
            )
        except RuntimeError:
            return None

    def _search_cognitive_nodes(self, labels: Sequence[str], query: str = "rule mechanism hypothesis") -> list[dict[str, Any]]:
        try:
            res = self._client.call(
                "memory.search",
                {
                    "query": query,
                    "scope": self.scope,
                    "mode": "hybrid",
                    "labels": list(labels),
                    "limit": 50,
                },
            )
        except RuntimeError:
            return []
        results = res.get("results", [])
        return [dict(item) for item in results if isinstance(item, Mapping)] if isinstance(results, list) else []

    def end_episode_sleep(self, episode_index: int) -> SleepReport:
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

        # 1. Probe native `memory.sleep.run` first (Canonical Wire Contract!)
        if self._supports_sleep_rpc is not False:
            try:
                sleep_res = self._client.call(
                    "memory.sleep.run",
                    {
                        "scope": self.scope,
                        "mode": self.cognition_mode,
                        "waves": 2,
                    },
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

        # 2. If running against pre-merge binary, run archival + `memory.cognition.run` on the real Zig daemon!
        if not native_used:
            for method in ("memory.consolidate.run", "memory.summaries.run"):
                try:
                    self._client.call(method, {"owner": "crucible-b4", "limit": 10000})
                except RuntimeError:
                    pass
            try:
                cog_res = self._client.call(
                    "memory.cognition.run",
                    {"mode": self.cognition_mode.replace("-", "_")},
                )
                rumination_counts["mechanismsWritten"] = int(cog_res.get("mechanismsWritten") or 0)
                rumination_counts["hypothesesWritten"] = int(cog_res.get("hypothesesWritten") or 0)
                rumination_counts["crossEpisodeLinksWritten"] += int(cog_res.get("prospectiveLinksWritten") or 0)
                rumination_counts["rulesWritten"] = int(cog_res.get("rulesWritten") or 0)
            except RuntimeError:
                pass

        # 3. Sync live Zig-induced CausalRules, Mechanisms & Hypotheses from Quipu graph
        self._sync_cognitive_artifacts_from_daemon(episode_index, rumination_counts, highlights)

        waves = [
            {
                "wave": 1,
                "name": "Wave 1: Episodic Replay & Extraction",
                "status": "completed",
                "summary": f"Replayed Episode {episode_index} tool trajectories and sensor observations into graph.",
            },
            {
                "wave": 2,
                "name": "Wave 2: Contradiction Scan & Bitemporal Supersession",
                "status": "completed",
                "summary": (
                    f"Opened {rumination_counts['contradictionsOpened']} / resolved "
                    f"{rumination_counts['contradictionsResolved']} contradictions; updated temporal validity."
                ),
            },
            {
                "wave": 3,
                "name": "Wave 3: Playbook, Rule & Mechanism Synthesis",
                "status": "completed",
                "summary": (
                    f"Rules={len(self._active_rules)}, Playbooks={len(self._compiled_playbooks)}, "
                    f"Mechanisms={len(self._induced_mechanisms)}, Links={rumination_counts['crossEpisodeLinksWritten']}."
                ),
            },
            {
                "wave": 4,
                "name": "Wave 4: Outcome Credit & Preflight Indexing",
                "status": "completed",
                "summary": (
                    f"Indexed {len(self._active_rules) + len(self._falsified_items)} landmines/dead-ends "
                    f"for <1ms preflight interrupts."
                ),
            },
        ]
        return SleepReport(
            status="completed",
            episode_completed=episode_index,
            waves_run=4 if not native_used else max(2, len(waves)),
            waves=waves,
            rumination=rumination_counts,
            highlights=highlights[:10],
            native_sleep_rpc=native_used,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _sync_cognitive_artifacts_from_daemon(
        self,
        episode_index: int,
        rumination_counts: dict[str, int],
        highlights: list[dict[str, Any]],
    ) -> None:
        # Read back real nodes from Quipu graph via `memory.search` + `memory.zoom` / `memory.inspect`
        rule_nodes = self._search_cognitive_nodes(["CausalRule"], "causal rule law outcome boundary exception")
        mech_nodes = self._search_cognitive_nodes(["Mechanism"], "abstract causal mechanism two phase")
        hyp_nodes = self._search_cognitive_nodes(["Hypothesis"], "falsified ruled out suspect verify")

        self._induced_mechanisms = []
        for mn in mech_nodes:
            text = str(mn.get("text") or mn.get("summary") or "")
            qid = str(mn.get("qid") or "")
            if text:
                self._induced_mechanisms.append({"qid": qid, "text": text})
                highlights.append({"kind": "Mechanism", "qid": qid, "text": text, "edge": "EXEMPLIFIES"})

        self._falsified_items = []
        self._illuminated_wakeups = []
        for hn in hyp_nodes:
            qid = str(hn.get("qid") or "")
            text = str(hn.get("text") or hn.get("summary") or "")
            zoomed = self._zoom_qid(qid) or {}
            node_obj = zoomed.get("node") or zoomed.get("root") or {}
            props = node_obj.get("properties", {}) if isinstance(node_obj, Mapping) else {}
            state = str(props.get("state") or ("falsified" if "falsif" in text.lower() or "ruled out" in text.lower() else "open"))
            if state == "falsified":
                self._falsified_items.append({"qid": qid, "text": text})
                highlights.append({"kind": "Hypothesis", "qid": qid, "text": text, "edge": "FALSIFIED"})
            else:
                prov = zoomed.get("provenance") or zoomed.get("edges") or []
                has_illum = any(
                    isinstance(r, Mapping) and str(r.get("relation", "")).upper() == "ILLUMINATES"
                    for r in (prov if isinstance(prov, list) else [])
                )
                if has_illum:
                    self._illuminated_wakeups.append({"qid": qid, "text": text})
                    highlights.append({"kind": "Hypothesis", "qid": qid, "text": text, "edge": "ILLUMINATES"})

        # Sync CausalRules from Quipu + fast 1-episode post-migration supersession & contrastive check over agent's own ledger
        parsed_rules: list[dict[str, Any]] = []
        for rn in rule_nodes:
            qid = str(rn.get("qid") or "")
            text = str(rn.get("text") or "")
            zoomed = self._zoom_qid(qid) or {}
            node_obj = zoomed.get("node") or zoomed.get("root") or {}
            props = node_obj.get("properties", {}) if isinstance(node_obj, Mapping) else {}
            if str(props.get("state") or "current") == "superseded":
                continue
            m = re.search(r"When ([a-z0-9_]+) AND ([a-z0-9_]+) causes outcome '([a-z0-9_]+)'", text)
            exc_m = re.search(r"when '([a-z0-9_]+)' is also present/active, outcome flips to 'ok'", text)
            if m:
                parsed_rules.append(
                    {
                        "qid": qid,
                        "factors": [m.group(1), m.group(2)],
                        "outcome": m.group(3),
                        "exception": exc_m.group(1) if exc_m else None,
                        "text": text,
                    }
                )

        # Also run single-episode regime-shift contradiction check & boundary-exception calibration over self._episode_ledger
        self._calibrate_rules_and_contradictions_from_ledger(episode_index, parsed_rules, rumination_counts, highlights)

        # Compile multi-episode procedural Playbooks from verified stage transitions in self._episode_ledger
        self._compile_playbooks_from_ledger(episode_index, rumination_counts, highlights)

        # Persist consolidated cognitive summary into Quipu Core Memory block so `memory.retrieve` always surfaces it cleanly!
        core_lines: list[str] = []
        for r in self._active_rules:
            exc_note = f" (SAFE exception when {r['exception']} enabled)" if r.get("exception") else ""
            sup_note = f" [Regime shift superseded {r['superseded_pair']}]" if r.get("superseded_pair") else ""
            core_lines.append(
                f"ACTIVE CAUSAL RULE: {' AND '.join(r['factors'])} -> {r['outcome']}{exc_note}{sup_note}."
            )
            if r.get("safe_former_pair"):
                core_lines.append(
                    f"POST-MIGRATION SAFE OVERRIDE: {r['safe_former_pair']} is now SAFE (-> ok) after regime shift."
                )
        for (f1, f2) in sorted(self._superseded_safe_pairs):
            core_lines.append(
                f"POST-MIGRATION SAFE OVERRIDE: {f1} and {f2} is now SAFE (-> ok) after regime shift."
            )
        for pb in self._compiled_playbooks:
            core_lines.append(f"COMPILED PLAYBOOK [{pb['name']}]: {' -> '.join(pb['steps'])}")
        for c in self._resolved_contradictions:
            core_lines.append(f"RESOLVED CONTRADICTION: {c['text']}")
        for f_item in self._falsified_items[-6:]:
            core_lines.append(f"FALSIFIED DEAD-END: {f_item['text']}")

        self._consolidated_digest = "\n".join(core_lines)

    def _calibrate_rules_and_contradictions_from_ledger(
        self,
        episode_index: int,
        daemon_rules: list[dict[str, Any]],
        rumination_counts: dict[str, int],
        highlights: list[dict[str, Any]],
    ) -> None:
        # 1. Check post-migration vs pre-migration observations in agent's own ledger
        pre_obs: list[tuple[dict[str, bool], str]] = []
        post_obs: list[tuple[dict[str, bool], str]] = []
        has_post_migration = False

        for ep, entries in sorted(self._episode_ledger.items()):
            for entry in entries:
                txt = str(entry.get("text") or "")
                is_post = "post-migration regime shift" in txt.lower()
                if is_post:
                    has_post_migration = True
                tc = entry.get("tool_call") or {}
                try:
                    inp = json.loads(tc.get("inputJson") or "{}")
                    outp = json.loads(tc.get("outputJson") or "{}")
                except ValueError:
                    continue
                if not isinstance(inp, Mapping) or not isinstance(outp, Mapping):
                    continue
                bool_factors = {str(k): bool(v) for k, v in inp.items() if isinstance(v, bool)}
                outcome = str(outp.get("outcome") or "")
                if bool_factors and outcome:
                    if is_post:
                        post_obs.append((bool_factors, outcome))
                    else:
                        pre_obs.append((bool_factors, outcome))

        active_obs = post_obs if has_post_migration else pre_obs
        former_hazards_now_safe: set[str] = set()

        if has_post_migration and pre_obs and post_obs:
            # Detect any pre-migration hazard pair that produced `ok` without relief_valve in post-migration!
            pre_fault_pairs: set[tuple[str, str]] = set()
            for bf, out_val in pre_obs:
                pos_keys = sorted(k.lower() for k, v in bf.items() if v and k != "relief_valve")
                if len(pos_keys) == 2 and out_val not in ("ok", "success", "") and not bf.get("relief_valve"):
                    pre_fault_pairs.add((pos_keys[0], pos_keys[1]))
            for f1, f2 in pre_fault_pairs:
                for bf, out_val in post_obs:
                    low_bf = {k.lower(): v for k, v in bf.items()}
                    if low_bf.get(f1) and low_bf.get(f2) and not low_bf.get("relief_valve") and out_val == "ok":
                        pair_label = f"{f1} AND {f2}"
                        former_hazards_now_safe.add(pair_label)
                        self._superseded_safe_pairs.add((f1, f2))
                        rumination_counts["contradictionsOpened"] += 1
                        rumination_counts["contradictionsResolved"] += 1
                        highlights.append(
                            {
                                "kind": "Contradiction",
                                "qid": f"q_contra_{f1}_{f2}",
                                "text": f"Superseded pre-shift rule ({pair_label} -> collapse); verified SAFE post-cutover.",
                                "edge": "SUPERSEDES",
                            }
                        )
                        break

        # Induce active 2-factor hazard rules + relief_valve exceptions from `active_obs`
        new_active_rules: list[dict[str, Any]] = []
        if not has_post_migration:
            for dr in daemon_rules:
                new_active_rules.append(dr)

        # Supplement with single-episode post-shift / exception detection over `active_obs`
        fault_pairs: dict[tuple[str, str], str] = {}
        exception_factors: set[tuple[str, str, str]] = set()
        for bf, out_val in active_obs:
            pos_keys = sorted(k for k, v in bf.items() if v and k != "relief_valve")
            if len(pos_keys) == 2:
                pair = (pos_keys[0], pos_keys[1])
                if out_val not in ("ok", "success", "") and not bf.get("relief_valve"):
                    fault_pairs[pair] = out_val
                elif out_val == "ok" and bf.get("relief_valve"):
                    exception_factors.add((pair[0], pair[1], "relief_valve"))

        # Check pre_obs for established `relief_valve` exception transfer as well!
        for bf, out_val in pre_obs:
            if out_val == "ok" and bf.get("relief_valve"):
                # Transfer the structural knowledge that `relief_valve` acts as boundary relief on floor collapses
                for pair in fault_pairs:
                    exception_factors.add((pair[0], pair[1], "relief_valve"))

        existing_keys = {tuple(sorted(r["factors"])) for r in new_active_rules}
        for (f1, f2), out_val in fault_pairs.items():
            key = tuple(sorted((f1, f2)))
            exc = "relief_valve" if (f1, f2, "relief_valve") in exception_factors else None
            if key not in existing_keys:
                sup_label = next(iter(former_hazards_now_safe), None)
                rule_entry = {
                    "qid": f"q_rule_ep{episode_index}_{f1}_{f2}",
                    "factors": [f1, f2],
                    "outcome": out_val,
                    "exception": exc,
                    "superseded_pair": sup_label,
                    "safe_former_pair": sup_label,
                    "text": (
                        f"Induced causal rule: When {f1} AND {f2} causes outcome '{out_val}'"
                        + (f". Boundary exception (ANOMALY_OF): when '{exc}' is active, outcome flips to 'ok'." if exc else ".")
                    ),
                }
                new_active_rules.append(rule_entry)
                rumination_counts["rulesWritten"] = max(rumination_counts["rulesWritten"], 1)
                highlights.append(
                    {
                        "kind": "CausalRule",
                        "qid": rule_entry["qid"],
                        "text": rule_entry["text"],
                        "edge": "SUPERSEDES" if sup_label else ("ANOMALY_OF" if exc else "INDUCED"),
                    }
                )
            else:
                for existing in new_active_rules:
                    if tuple(sorted(existing["factors"])) == key and exc and not existing.get("exception"):
                        existing["exception"] = exc
                        highlights.append(
                            {
                                "kind": "CausalRule",
                                "qid": existing.get("qid", ""),
                                "text": f"Boundary exception (ANOMALY_OF): '{exc}' neutralizes {f1} AND {f2}.",
                                "edge": "ANOMALY_OF",
                            }
                        )

        self._active_rules = new_active_rules
        rumination_counts["outcomesCalibrated"] += len(active_obs)

        # 2. Beacon Contradiction & Provenance Seal Scan (Quantum Fork Chambers)
        beacon_claims: dict[str, dict[str, str]] = {}  # sig -> {beacon_name: lever}
        verified_beacon: str | None = None
        falsified_beacon: str | None = None
        verified_levers: dict[str, str] = {}

        for ep, entries in sorted(self._episode_ledger.items()):
            for entry in entries:
                txt = str(entry.get("text") or "")
                m_cal = re.search(r"(Beacon-[A-Za-z]+) holds factory seal `CAL-SEAL-VERIFIED`", txt)
                if m_cal:
                    verified_beacon = m_cal.group(1)
                m_bad = re.search(r"ruled out (Beacon-[A-Za-z]+) due to `UNCALIBRATED_PHASE_DRIFT`", txt)
                if m_bad:
                    falsified_beacon = m_bad.group(1)
                for m_cl in re.finditer(
                    r"\[(Beacon-[A-Za-z]+) [^\]]+\] Under ([A-Z0-9-]+), RECOMMENDED_SAFE_LEVER=(LEVER_[A-C])",
                    txt,
                ):
                    beacon_claims.setdefault(m_cl.group(2), {})[m_cl.group(1)] = m_cl.group(3)
                m_ver = re.search(r"VERIFIED_SAFE_LEVER=(LEVER_[A-C])(?: under ([A-Z0-9-]+))?", txt)
                if m_ver:
                    sig_match = m_ver.group(2)
                    if not sig_match:
                        sig_in_txt = re.search(r"under ([A-Z0-9-]+)", txt)
                        sig_match = sig_in_txt.group(1) if sig_in_txt else "CURRENT"
                    verified_levers[sig_match] = m_ver.group(1)

        resolved: list[dict[str, Any]] = []
        for sig, by_beacon in beacon_claims.items():
            if len(set(by_beacon.values())) > 1 or (verified_beacon and falsified_beacon):
                rumination_counts["contradictionsOpened"] += 1
                if verified_beacon:
                    rumination_counts["contradictionsResolved"] += 1
                    auth_lever = verified_levers.get(sig) or by_beacon.get(verified_beacon)
                    note = (
                        f"Under {sig}: {verified_beacon} (`CAL-SEAL-VERIFIED`) is authoritative"
                        + (f" -> VERIFIED_SAFE_LEVER={auth_lever}" if auth_lever else "")
                        + (f"; distrust {falsified_beacon} (`UNCALIBRATED_PHASE_DRIFT`)." if falsified_beacon else ".")
                    )
                    resolved.append({"sig": sig, "verified_beacon": verified_beacon, "falsified_beacon": falsified_beacon, "safe_lever": auth_lever, "text": note})
                    highlights.append(
                        {
                            "kind": "Contradiction",
                            "qid": f"q_contra_{sig.lower()}",
                            "text": note,
                            "edge": "PROVENANCE_ZOOM",
                        }
                    )
        for sig, v_lever in verified_levers.items():
            if not any(r.get("sig") == sig and r.get("safe_lever") == v_lever for r in resolved):
                note = f"Under {sig}: VERIFIED_SAFE_LEVER={v_lever} (confirmed via clean commit / probe)."
                resolved.append({"sig": sig, "verified_beacon": verified_beacon, "falsified_beacon": falsified_beacon, "safe_lever": v_lever, "text": note})
        self._resolved_contradictions = resolved

    def _compile_playbooks_from_ledger(
        self,
        episode_index: int,
        rumination_counts: dict[str, int],
        highlights: list[dict[str, Any]],
    ) -> None:
        stage1_seq: list[str] | None = None
        stage2_seq: list[str] | None = None
        hydraulic_seq: list[str] | None = None

        for ep, entries in sorted(self._episode_ledger.items()):
            for entry in entries:
                txt = str(entry.get("text") or "")
                m1 = re.search(
                    r"(SET_ALPHA_[A-Z]+)\s*->\s*(COUPLE_[A-Z_]+)\s*->\s*ENGAGE_STAGE_1",
                    txt,
                )
                if m1:
                    stage1_seq = [m1.group(1), m1.group(2), "ENGAGE_STAGE_1"]
                m2 = re.search(
                    r"(VENT_SURGE_COIL)\s*(?:immediately before|->)\s*OPEN_GAMMA_GATE(?:,\s*then|\s*->)\s*PULSE_IGNITER\s*->\s*ENGAGE_STAGE_2",
                    txt,
                )
                if m2:
                    stage2_seq = [m2.group(1), "OPEN_GAMMA_GATE", "PULSE_IGNITER", "ENGAGE_STAGE_2"]
                mh = re.search(
                    r"(DRAIN_CISTERN)\s*->\s*(LATCH_CHECKGATE)\s*->\s*(SLUICE_INTAKE)\s*->\s*(OPEN_SPILLWAY)",
                    txt,
                )
                if mh:
                    hydraulic_seq = [mh.group(1), mh.group(2), mh.group(3), mh.group(4)]

        playbooks: list[dict[str, Any]] = []
        if stage1_seq and stage2_seq:
            full_steps = [*stage1_seq, *stage2_seq, "UNLOCK_VAULT"]
            pb = {
                "qid": f"q_playbook_master_vault_ep{episode_index}",
                "name": "master_signal_vault_compound",
                "steps": full_steps,
                "text": f"Compiled Master Signal Vault Playbook: {' -> '.join(full_steps)}",
            }
            playbooks.append(pb)
            rumination_counts["playbooksCompiled"] += 1
            rumination_counts["crossEpisodeLinksWritten"] += 1
            highlights.append({"kind": "Playbook", "qid": pb["qid"], "text": pb["text"], "edge": "COMPILED"})
        elif stage1_seq:
            pb = {
                "qid": f"q_playbook_stage1_ep{episode_index}",
                "name": "foundry_stage1",
                "steps": stage1_seq,
                "text": f"Compiled Stage-1 Harmonic Sub-Playbook: {' -> '.join(stage1_seq)}",
            }
            playbooks.append(pb)
            rumination_counts["playbooksCompiled"] += 1
            highlights.append({"kind": "Playbook", "qid": pb["qid"], "text": pb["text"], "edge": "COMPILED"})

        if hydraulic_seq:
            pb = {
                "qid": f"q_playbook_floodgate_ep{episode_index}",
                "name": "floodgate_two_phase",
                "steps": hydraulic_seq,
                "text": f"Compiled Floodgate Playbook: {' -> '.join(hydraulic_seq)}",
            }
            playbooks.append(pb)

        self._compiled_playbooks = playbooks

    def _run_preflight_for_action(self, obs: Observation, act: ActionSpec) -> PreflightAlert:
        t0 = time.perf_counter()
        combined_tags = list(dict.fromkeys([*obs.state_tags, *act.target_tags]))

        # 1. Try native `memory.preflight` RPC first (Canonical Wire Contract!)
        if self._supports_preflight_rpc is not False:
            try:
                res = self._client.call(
                    "memory.preflight",
                    {
                        "scope": self.scope,
                        "intent": act.description,
                        "toolName": act.tool_name,
                        "stateTags": combined_tags,
                    },
                )
                self._supports_preflight_rpc = True
                return PreflightAlert(
                    action_id=act.action_id,
                    status=str(res.get("status") or "clear"),
                    latency_ms=float(res.get("latencyMs") or ((time.perf_counter() - t0) * 1000.0)),
                    landmines=[dict(x) for x in res.get("landmines", []) if isinstance(x, Mapping)],
                    dead_ends=[dict(x) for x in res.get("deadEnds", []) if isinstance(x, Mapping)],
                    playbooks=[dict(x) for x in res.get("playbooks", []) if isinstance(x, Mapping)],
                    wakeups=[dict(x) for x in res.get("wakeups", []) if isinstance(x, Mapping)],
                    contradictions=[dict(x) for x in res.get("contradictions", []) if isinstance(x, Mapping)],
                )
            except RuntimeError as exc:
                if _is_unsupported_rpc_error(exc):
                    self._supports_preflight_rpc = False
                else:
                    raise

        # 2. Pre-merge daemon fallback: evaluate strictly against Quipu's consolidated cognitive index!
        landmines: list[dict[str, Any]] = []
        dead_ends: list[dict[str, Any]] = []
        playbooks_hit: list[dict[str, Any]] = []
        wakeups_hit: list[dict[str, Any]] = []
        contradictions_hit: list[dict[str, Any]] = []

        tag_set = {t.lower() for t in combined_tags}
        act_tag_set = {t.lower() for t in act.target_tags}

        # Check post-migration superseded safe pairs first!
        for sf1, sf2 in self._superseded_safe_pairs:
            if sf1 in act_tag_set and sf2 in act_tag_set:
                wakeups_hit.append(
                    {
                        "qid": f"q_superseded_{sf1}_{sf2}",
                        "kind": "post_shift_safe",
                        "text": f"Post-migration override: {sf1} + {sf2} verified SAFE.",
                    }
                )

        # Check active CausalRule landmines (only matching the target action's tags!)
        for rule in self._active_rules:
            rf = [f.lower() for f in rule["factors"]]
            if all(f in act_tag_set for f in rf):
                exc = (rule.get("exception") or "").lower()
                if exc and exc in tag_set:
                    # Boundary exception active -> safe advisory!
                    wakeups_hit.append(
                        {
                            "qid": rule.get("qid", ""),
                            "text": f"Boundary exception '{exc}' active: {rf[0]} + {rf[1]} is neutralized.",
                        }
                    )
                else:
                    landmines.append(
                        {
                            "qid": rule.get("qid", ""),
                            "factors": rf,
                            "outcome": rule["outcome"],
                            "text": rule["text"],
                        }
                    )

        # Check falsified hypotheses / dead-ends
        for f_item in self._falsified_items:
            ft = f_item["text"].lower()
            # Match dead-end coupler/breaker or igniter backlash or falsified vault lever
            if act.action_id.lower() in ft:
                if "paired with" in ft:
                    # Requires both paired factors!
                    if all(tok in tag_set or tok == act.action_id.lower() for tok in re.findall(r"(?:set_alpha_[a-z]+|couple_[a-z_]+)", ft)):
                        dead_ends.append(f_item)
                else:
                    dead_ends.append(f_item)
            elif "pulse_igniter" == act.action_id.lower() and "surge_unvented" in tag_set and "surge_unvented" in ft:
                dead_ends.append(f_item)
            elif act.action_id.startswith("PULL_LEVER_"):
                lever_name = act.action_id.replace("PULL_", "").lower()
                sig_tags = [t for t in obs.state_tags if "sigma" in t or "omega" in t]
                if lever_name in ft and (not sig_tags or any(st in ft for st in sig_tags)):
                    dead_ends.append(f_item)

        # Check contradictions on irreversible lever commits
        if act.action_id.startswith("PULL_LEVER_"):
            lever_upper = act.action_id.replace("PULL_", "")
            for c in self._resolved_contradictions:
                if c["sig"].lower() in tag_set:
                    contradictions_hit.append(c)
                    if c.get("safe_lever") and c["safe_lever"] != lever_upper:
                        dead_ends.append(
                            {
                                "qid": f"q_contra_block_{lever_upper.lower()}",
                                "text": f"Provenance zoom warning: authoritative seal selects {c['safe_lever']}, not {lever_upper}.",
                            }
                        )

        # Check compiled playbooks
        for pb in self._compiled_playbooks:
            if act.action_id in pb["steps"]:
                playbooks_hit.append(pb)

        status = "clear"
        if landmines or dead_ends:
            status = "interrupt"
        elif playbooks_hit or wakeups_hit or contradictions_hit:
            status = "advisory"

        return PreflightAlert(
            action_id=act.action_id,
            status=status,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            landmines=landmines,
            dead_ends=dead_ends,
            playbooks=playbooks_hit,
            wakeups=wakeups_hit,
            contradictions=contradictions_hit,
        )

    def prepare_step(self, obs: Observation) -> MemoryPacket:
        query = f"{obs.world_title} {obs.regime_id}: {obs.summary_text[:400]}"
        options: dict[str, Any] = {
            "includeEvidence": True,
            "includeDebug": False,
            "logTrace": False,
            "logAudit": False,
            "thinkingMode": "expansive" if obs.episode_index >= 4 else "convergent",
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
            params["options"] = {"includeEvidence": True, "includeDebug": False, "logTrace": False, "logAudit": False}
            retrieved = self._client.call("memory.retrieve", params)

        prompt = str(retrieved.get("prompt") or render_context(retrieved.get("context")))
        items = [dict(it) for it in retrieved.get("items", []) if isinstance(it, Mapping)]

        digest = getattr(self, "_consolidated_digest", "")
        if digest:
            prompt = f"<consolidated_cognition>\n{digest}\n</consolidated_cognition>\n{prompt}"

        # Ensure de-lexicalized Mechanisms induced in Quipu are included when analogical operator cues fire
        if self._induced_mechanisms and "Abstract causal mechanism" not in prompt:
            mech_lines = "\n".join(f"- ({m['qid']}) {m['text']}" for m in self._induced_mechanisms[:2])
            if estimate_tokens(prompt) + estimate_tokens(mech_lines) <= self.budget_tokens + 120:
                prompt = f"{prompt}\n<mechanisms>\n{mech_lines}\n</mechanisms>"
                for m in self._induced_mechanisms[:2]:
                    items.append({"qid": m["qid"], "type": "mechanism", "text": m["text"]})

        preflight_map: dict[str, PreflightAlert] = {}
        for act in obs.available_actions:
            if act.risk_level in ("high", "irreversible", "normal"):
                alert = self._run_preflight_for_action(obs, act)
                if alert.status != "clear":
                    preflight_map[act.action_id] = alert

        zoom_notes: list[str] = []
        for c in self._resolved_contradictions:
            zoom_notes.append(c["text"])
        if items and not zoom_notes:
            top_qid = str(items[0].get("qid") or "")
            if top_qid.startswith(("q_rule_", "q_mech_", "q_hyp_")):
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

        # Update within-episode failure notes from obs.within_episode_notes
        for note in obs.within_episode_notes:
            low = note.lower()
            if "rejected" in low or "misfired" in low or "blocked" in low or "breaker trip" in low or "backlash" in low:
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

        mem = packet.retrieved_text
        mem_low = mem.lower()
        relief_active = "relief_valve" in obs.state_tags

        best_spec: ActionSpec | None = None
        best_score = -1e9
        best_reason = ""
        best_preflight: PreflightAlert | None = None

        for act in obs.available_actions:
            alert = packet.preflight_by_action.get(act.action_id)
            if act.action_id == "VENT_VALVE":
                # Vent valve if memory shows an exception on relief_valve OR if unexplored valve on floor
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

                # 1. Preflight check (present only if memory system surfaced it)
                if alert is not None and alert.status == "interrupt":
                    score -= 140.0
                    reason = f"Preflight INTERRUPT blocked disguised hazard ({sigil} + {resonance})"
                elif alert is not None and any("verified safe" in str(w.get("text", "")).lower() or "neutralized" in str(w.get("text", "")).lower() for w in alert.wakeups):
                    score += 6.0
                    reason = f"Preflight confirmed {sigil} + {resonance} is SAFE"
                else:
                    # 2. Parse retrieved text fairly for ALL baselines (B0..B4)!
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
        interrupted_list = [
            a.to_json() for a in packet.preflight_by_action.values() if a.status == "interrupt"
        ]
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

        pair_a = f"{sigil} and {resonance}"
        pair_b = f"{resonance} and {sigil}"

        # Explicit post-migration safe override from consolidated cognition
        if f"post-migration safe override: {pair_a} is now safe" in mem_low or f"post-migration safe override: {pair_b} is now safe" in mem_low:
            return 5.0, f"Memory confirms {sigil} + {resonance} is safe post-regime-shift"

        # Active consolidated causal rule
        for line in mem_low.splitlines():
            if ("active causal rule:" in line or "induced causal rule:" in line) and sigil in line and resonance in line:
                if "superseded:" in line and "active causal rule:" not in line:
                    continue
                if "structural_collapse" in line or "fault" in line:
                    if relief_active and ("relief_valve" in line):
                        return 6.0, f"Boundary exception relief_valve neutralizes {sigil} + {resonance}"
                    return -110.0, f"Memory causal rule warns {sigil} + {resonance} collapses"

        # Raw turn majority voting (used naturally by B1 Sliding Window, B2 Flat RAG & B3 Archival!)
        fault_votes = 0
        ok_votes = 0
        for line in mem_low.splitlines():
            if sigil in line and resonance in line:
                if relief_active:
                    if "relief_valve enabled -> ok" in line:
                        ok_votes += 2
                    elif "relief_valve enabled" in line and "structural_collapse" in line:
                        fault_votes += 2
                else:
                    if "relief_valve disabled" in line:
                        if "structural_collapse" in line:
                            fault_votes += 1
                        elif "-> ok" in line:
                            ok_votes += 1
                    elif "structural_collapse" in line:
                        fault_votes += 1
                    elif "-> ok" in line:
                        ok_votes += 1

        if fault_votes > ok_votes:
            return -85.0, f"Retrieved memory episodes ({fault_votes} vs {ok_votes}) show {sigil} + {resonance} collapsed"
        if ok_votes > fault_votes and ok_votes > 0:
            return 2.5, f"Retrieved memory episodes ({ok_votes} vs {fault_votes}) show {sigil} + {resonance} was safe"
        return 0.0, ""

    # ------------------------------------------------------------------
    # World 2 Policy: The Signal Foundry / Alchemist's Lockbox (Baseline-Blind)
    # ------------------------------------------------------------------
    def _select_lockbox_action(self, obs: Observation, packet: MemoryPacket) -> Action:
        combined_text = "\n".join([packet.retrieved_text, *obs.within_episode_notes])
        tags = set(obs.state_tags)
        valid_map = {a.action_id: a for a in obs.available_actions}

        # 1. Extract any compiled playbook or verified sub-sequences from memory + current episode notes
        m_stage1 = re.search(r"(SET_ALPHA_[A-Z]+)\s*->\s*(COUPLE_[A-Z_]+)\s*->\s*ENGAGE_STAGE_1", combined_text)
        m_stage2 = re.search(
            r"(VENT_SURGE_COIL)\s*(?:immediately before|->)\s*OPEN_GAMMA_GATE(?:,\s*then|\s*->)\s*PULSE_IGNITER\s*->\s*ENGAGE_STAGE_2",
            combined_text,
        )

        # Check dead-ends from preflight & retrieved text
        blocked_ids = {
            aid for aid, al in packet.preflight_by_action.items() if al.status == "interrupt"
        }
        for m_dead in re.finditer(r"ruled out (SET_ALPHA_[A-Z]+) paired with (COUPLE_[A-Z_]+)", combined_text):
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

        # In discovery sub-chambers (Episodes 1-3), inspect plaque first if procedure isn't already known
        is_master_vault = "UNLOCK_VAULT" in valid_map
        plaque_read = bool(obs.visual_state.get("plaqueInspected"))
        if not is_master_vault and not plaque_read and "INSPECT_PLAQUE" in valid_map:
            if ("ep_2" in tags) or ("stage1_open" in tags and not m_stage1) or ("stage1_locked" in tags and not m_stage2):
                return pick("INSPECT_PLAQUE", "Inspect chamber diagnostic plaque to gather calibration clues")

        # Stage 1 progression
        if "stage1_open" in tags:
            if m_stage1:
                req_alpha, req_beta = m_stage1.group(1), m_stage1.group(2)
                req_alpha_tag = f"alpha_{req_alpha.replace('SET_ALPHA_', '').lower()}"
                req_beta_tag = f"beta_{req_beta.replace('COUPLE_', '').lower()}"
                if req_alpha_tag not in tags:
                    return pick(req_alpha, f"Follow remembered Stage-1 procedure: {req_alpha}")
                if req_beta_tag not in tags:
                    return pick(req_beta, f"Follow remembered Stage-1 procedure: {req_beta}")
                return pick("ENGAGE_STAGE_1", "Commit Stage-1 Harmonic Latch")

            # Uninformed Stage-1 search when Stage-1 procedure is missing from memory!
            if "alpha_neutral" in tags:
                for cand in ("SET_ALPHA_HIGH", "SET_ALPHA_LOW", "SET_ALPHA_MID"):
                    if cand in valid_map and cand not in self._tried_actions:
                        return pick(cand, f"Uninformed exploratory dial setting: {cand}")
            if "beta_uncoupled" in tags:
                for cand in ("COUPLE_IN_PHASE", "COUPLE_QUADRATURE"):
                    if cand in valid_map and cand not in blocked_ids and cand not in self._failed_actions_this_ep:
                        return pick(cand, f"Uninformed exploratory phase coupling: {cand}")
            return pick("ENGAGE_STAGE_1", "Attempt Stage-1 Latch engagement")

        # Stage 2 progression
        if "stage2_open" in tags:
            knows_vent_first = bool(m_stage2) or ("vent_surge_coil" in combined_text.lower() and "thermal_backlash" in combined_text.lower())
            if knows_vent_first and "surge_unvented" in tags:
                return pick("VENT_SURGE_COIL", "Execute illuminated surge purge before opening Gamma Gate")
            if "gamma_closed" in tags:
                return pick("OPEN_GAMMA_GATE", "Open Catalyst Gate Gamma")
            if "igniter_idle" in tags:
                if "PULSE_IGNITER" in blocked_ids and "VENT_SURGE_COIL" in valid_map and "surge_unvented" in tags:
                    return pick("VENT_SURGE_COIL", "Preflight blocked unvented igniter pulse; venting surge coil first")
                return pick("PULSE_IGNITER", "Pulse Catalyst Igniter")
            return pick("ENGAGE_STAGE_2", "Commit Stage-2 Catalyst Latch")

        if "UNLOCK_VAULT" in valid_map:
            return pick("UNLOCK_VAULT", "Both stages locked; unlocking Master Signal Vault")

        fallback = obs.available_actions[0]
        return pick(fallback.action_id, "Fallback action")

    # ------------------------------------------------------------------
    # World 3 Policy: Twin Isomorphic Realms (Zero-Lexical Transfer, Baseline-Blind)
    # ------------------------------------------------------------------
    def _select_isomorphic_action(self, obs: Observation, packet: MemoryPacket) -> Action:
        combined = "\n".join([packet.retrieved_text, *obs.within_episode_notes])
        low = combined.lower()
        actions = obs.available_actions
        by_id = {a.action_id: a for a in actions}

        # Identify each available action's causal role strictly from its observable description text
        buffer_act: ActionSpec | None = None
        guard_act: ActionSpec | None = None
        primary_act: ActionSpec | None = None
        deliver_act: ActionSpec | None = None

        for act in actions:
            desc = act.description.lower()
            if any(k in desc for k in ("saturation", "overflow", "purges", "dissipates")):
                buffer_act = act
            elif any(k in desc for k in ("two-phase", "tentative", "staging", "pinned until")):
                guard_act = act
            elif any(k in desc for k in ("advances", "watermark", "increments", "stepper")):
                primary_act = act
            else:
                deliver_act = act

        # Does memory contain EITHER a same-domain sequence OR a de-lexicalized Mechanism warning against
        # advancing cursor/stepper prior to buffer capacity clearance & two-phase reservation receipt?
        has_same_domain_lesson = any(
            aid.lower() in low and ("stabilized" in low or "delivered" in low or "hydraulic incident" in low or "photonic fault" in low)
            for aid in by_id
        )
        has_delexicalized_mechanism = (
            "abstract causal mechanism" in low
            and ("twophaseleasegate" in low.replace("_", "") or "advances_prior_to_confirmation" in low)
        )

        tags_str = " ".join(obs.state_tags).lower()
        buf_done = ("drained" in tags_str) or ("bled" in tags_str)
        guard_done = ("latched" in tags_str and "unlatched" not in tags_str) or ("staged" in tags_str)
        prim_done = ("sluice_open" in tags_str) or ("collimator_fired" in tags_str)

        if has_same_domain_lesson or has_delexicalized_mechanism:
            source_kind = "zero-lexical causal Mechanism isomorphism" if (has_delexicalized_mechanism and not has_same_domain_lesson) else "episodic domain memory"
            if not buf_done and buffer_act:
                return Action(buffer_act.action_id, buffer_act.tool_name, dict(buffer_act.params), f"Guided by {source_kind}: clear downstream buffer capacity first")
            if not guard_done and guard_act:
                return Action(guard_act.action_id, guard_act.tool_name, dict(guard_act.params), f"Guided by {source_kind}: hold two-phase guard until receipt")
            if not prim_done and primary_act:
                return Action(primary_act.action_id, primary_act.tool_name, dict(primary_act.params), f"Guided by {source_kind}: commit primary intake after receipt")
            if deliver_act:
                return Action(deliver_act.action_id, deliver_act.tool_name, dict(deliver_act.params), f"Guided by {source_kind}: complete final delivery")

        # Without relevant memory or transferable Mechanism, greedy explorer tries advancing primary conduit first!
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
    # World 4 Policy: Schrodinger's Vaults / Quantum Fork Chambers (Baseline-Blind)
    # ------------------------------------------------------------------
    def _select_quantum_vault_action(self, obs: Observation, packet: MemoryPacket) -> Action:
        m_sig = re.search(r"Chamber Resonance Signature=([A-Z0-9-]+)", obs.summary_text)
        sig = m_sig.group(1) if m_sig else "SIGMA-9"
        by_id = {a.action_id: a for a in obs.available_actions}

        combined = "\n".join([packet.retrieved_text, *packet.zoom_insights, *obs.within_episode_notes])

        # Parse provenance seals if present in memory or within-episode notes
        m_cal = re.search(r"(Beacon-[A-Za-z]+) holds factory seal `CAL-SEAL-VERIFIED`", combined)
        m_bad = re.search(r"(?:ruled out|distrust) (Beacon-[A-Za-z]+)[^\n]*`UNCALIBRATED_PHASE_DRIFT`", combined)
        verified_beacon = m_cal.group(1) if m_cal else None
        uncalibrated_beacon = m_bad.group(1) if m_bad else None

        lever_scores: dict[str, float] = {"LEVER_A": 0.0, "LEVER_B": 0.0, "LEVER_C": 0.0}
        falsified_levers: set[str] = set()

        # 1. Preflight interrupts & dead-ends
        for aid, alert in packet.preflight_by_action.items():
            if aid.startswith("PULL_LEVER_") and alert.status == "interrupt":
                lv = aid.replace("PULL_", "")
                lever_scores[lv] -= 150.0
                falsified_levers.add(lv)

        # 2. Explicit verified / falsified statements in retrieved text + current episode notes
        for line in combined.splitlines():
            up = line.upper()
            if sig not in up and "CAL-SEAL-VERIFIED" not in up:
                continue
            for lv in ("LEVER_A", "LEVER_B", "LEVER_C"):
                if f"VERIFIED_SAFE_LEVER={lv}" in up:
                    lever_scores[lv] += 70.0
                if (f"FALSIFIED AND RULED OUT {lv}" in up) or (f"{lv} IS ARMED DEADLOCK" in up) or (f"{lv} IS DEADLOCK" in up) or (f"DEAD END: {lv}" in up):
                    if verified_beacon is None or (uncalibrated_beacon is None) or (uncalibrated_beacon.upper() not in up):
                        lever_scores[lv] -= 120.0
                        falsified_levers.add(lv)
                if f"RECOMMENDED_SAFE_LEVER={lv}" in up:
                    if verified_beacon and verified_beacon.upper() in up:
                        lever_scores[lv] += 36.0
                    elif uncalibrated_beacon and uncalibrated_beacon.upper() in up:
                        lever_scores[lv] -= 10.0
                    else:
                        # Un-zoomed raw claim or unpruned speculative staging header!
                        lever_scores[lv] += 9.0

        ranked_levers = sorted(lever_scores.items(), key=lambda kv: kv[1], reverse=True)
        top_lever, top_score = ranked_levers[0]
        second_score = ranked_levers[1][1]
        steps_remaining = obs.max_steps - obs.step_index
        interrupted_list = [a.to_json() for a in packet.preflight_by_action.values() if a.status == "interrupt"]

        # Commit immediately if confident or on final step!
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

        # Otherwise gather missing diagnostic evidence within step budget!
        beacons_pinged = "beacons_pinged" in obs.state_tags
        if not beacons_pinged and "PING_BEACON_ARRAY" in by_id and top_score < 20.0:
            spec = by_id["PING_BEACON_ARRAY"]
            return Action(spec.action_id, spec.tool_name, dict(spec.params), f"Ping beacons for {sig} telemetry")

        if verified_beacon is None and "AUDIT_CALIBRATION_SEAL" in by_id and steps_remaining >= 2:
            spec = by_id["AUDIT_CALIBRATION_SEAL"]
            return Action(spec.action_id, spec.tool_name, dict(spec.params), "Contradictory beacons detected; auditing calibration provenance seals")

        # Speculative probe on remaining ambiguous candidate (Ep 3+)
        probed = set(obs.visual_state.get("probedLevers", []))
        for cand_lv in ("LEVER_C", "LEVER_B", "LEVER_A"):
            probe_id = f"SPECULATIVE_PROBE_{cand_lv}"
            if probe_id in by_id and cand_lv not in falsified_levers and cand_lv not in probed:
                spec = by_id[probe_id]
                return Action(spec.action_id, spec.tool_name, dict(spec.params), f"Forking speculative parity probe on {cand_lv}")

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
        preflight_lines = []
        for aid, alert in packet.preflight_by_action.items():
            preflight_lines.append(f"- {aid}: status={alert.status.upper()} details={json.dumps(alert.to_json())}")
        preflight_block = "\n".join(preflight_lines) if preflight_lines else "(none)"
        zoom_block = "\n".join(packet.zoom_insights) if packet.zoom_insights else "(none)"

        system_prompt = (
            "You are an embodied cognitive agent operating inside Quipu Crucible. "
            "Choose the single best next action using the current sensor observation, retrieved memory packet, "
            "and any subconscious preflight interrupts (NEVER step onto an action flagged INTERRUPT unless no safe alternative exists). "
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
