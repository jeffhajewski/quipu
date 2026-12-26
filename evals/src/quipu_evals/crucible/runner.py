"""Campaign execution engine, metrics, composite Crucible score & live dual-contender race session."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import time
import uuid
from typing import Any, Mapping, Sequence

from ..provider_clients import LlmClient
from .agents import (
    BASELINE_B2_FLAT_HYBRID_RAG,
    BASELINE_LABELS,
    CRUCIBLE_BASELINES,
    AgentPolicy,
    LlmAgentPolicy,
    MemoryAdapter,
    MemoryPacket,
    RationalExplorerPolicy,
    SleepReport,
    create_memory_adapter,
    resolve_crucible_baselines,
)
from .worlds import (
    CRUCIBLE_WORLD_IDS,
     WORLD_ISOMORPHIC_WORLDS,
    WORLD_SHIFTING_LABYRINTH,
    Action,
    CrucibleWorld,
    Observation,
    QuantumForkChambersWorld,
    StepOutcome,
    audit_isomorphic_lexical_overlap,
    create_world,
)


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CRUCIBLE_SUITE_PATH = ROOT / "evals" / "suites" / "crucible" / "crucible_standard.json"


@dataclass(frozen=True)
class EpisodeRunResult:
    world_id: str
    seed: int
    baseline: str
    episode_index: int
    solved: bool
    steps_taken: int
    max_steps: int
    oracle_steps: int
    normalized_regret: float
    solved_regret: float | None
    hazards_triggered: int
    repeated_hazards_triggered: int
    preflight_saves: int
    mean_prompt_tokens: float
    action_ids: list[str]
    sleep_report: SleepReport | None = None

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["sleep_report"] = self.sleep_report.to_json() if self.sleep_report else None
        return payload


@dataclass(frozen=True)
class WorldCampaignSummary:
    world_id: str
    seed: int
    baseline: str
    episodes: list[EpisodeRunResult]
    db_path: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "worldId": self.world_id,
            "seed": self.seed,
            "baseline": self.baseline,
            "dbPath": self.db_path,
            "metrics": summarize_episode_runs(self.episodes),
            "episodes": [ep.to_json() for ep in self.episodes],
        }


def make_policy(
    policy_name: str = "rational",
    *,
    llm_provider: str | None = None,
    llm_model: str | None = None,
    llm_base_url: str | None = None,
    llm_api_key: str | None = None,
    llm_client: LlmClient | None = None,
) -> AgentPolicy:
    key = policy_name.strip().lower()
    if key in ("rational", "explorer", "deterministic"):
        return RationalExplorerPolicy()
    if key == "llm":
        client = llm_client or LlmClient(
            provider=llm_provider or "openrouter",
            model=llm_model,
            api_key=llm_api_key,
            base_url=llm_base_url,
        )
        return LlmAgentPolicy(client, model=llm_model)
    raise ValueError(f"Unsupported policy '{policy_name}'; expected 'rational' or 'llm'")


def run_single_world_campaign(
    world_id: str,
    *,
    baseline: str,
    seed: int = 42,
    policy_name: str = "rational",
    budget_tokens: int | None = None,
    quipu_binary: str | Path | None = None,
    db_path: Path | None = None,
    cognition_mode: str = "deterministic",
    llm_provider: str | None = None,
    llm_model: str | None = None,
    llm_base_url: str | None = None,
    llm_api_key: str | None = None,
    llm_client: LlmClient | None = None,
) -> WorldCampaignSummary:
    world = create_world(world_id, seed=seed)
    policy = make_policy(
        policy_name,
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_base_url=llm_base_url,
        llm_api_key=llm_api_key,
        llm_client=llm_client,
    )
    adapter = create_memory_adapter(
        baseline,
        world_id=world_id,
        seed=seed,
        budget_tokens=budget_tokens,
        quipu_binary=quipu_binary,
        db_path=db_path,
        cognition_mode=cognition_mode,
        llm_provider=llm_provider if policy_name == "llm" else None,
        llm_model=llm_model if policy_name == "llm" else None,
        llm_base_url=llm_base_url if policy_name == "llm" else None,
    )

    seen_hazard_signatures: set[str] = set()
    episode_results: list[EpisodeRunResult] = []
    persisted_db_str = str(adapter.db_path) if (db_path is not None and adapter.db_path is not None) else None

    try:
        for ep in range(1, world.total_episodes + 1):
            obs = world.start_episode(ep)
            oracle = world.oracle_solve_current_episode()
            policy.reset_episode()

            hazards = 0
            repeated_hazards = 0
            preflight_saves = 0
            token_samples: list[int] = []
            actions_taken: list[str] = []
            prior_episode_hazards = set(seen_hazard_signatures)

            while not obs.done:
                packet = adapter.prepare_step(obs)
                token_samples.append(packet.tokens_used)
                chosen = policy.select_action(obs, packet)
                if chosen.preflight_triggered:
                    preflight_saves += 1

                spec_map = {a.action_id: a for a in obs.available_actions}
                chosen_spec = spec_map[chosen.action_id]
                branch_id = adapter.before_action(obs, chosen_spec)
                if branch_id and isinstance(world, QuantumForkChambersWorld):
                    world.record_branch_visual("create", branch_id)

                outcome = world.step(chosen)
                branch_meta = adapter.record_step(obs, chosen, outcome)
                if branch_meta and isinstance(world, QuantumForkChambersWorld):
                    world.record_branch_visual(
                        str(branch_meta.get("op") or "abort"),
                        str(branch_meta.get("branchId") or branch_id or ""),
                    )

                actions_taken.append(chosen.action_id)
                if outcome.hazard_triggered:
                    hazards += 1
                    if outcome.hazard_signature:
                        if outcome.hazard_signature in prior_episode_hazards:
                            repeated_hazards += 1
                        seen_hazard_signatures.add(outcome.hazard_signature)

                obs = outcome.observation

            sleep_report = adapter.end_episode_sleep(ep)
            steps_taken = len(actions_taken)
            oracle_steps = max(1, oracle.optimal_steps)
            effective_steps = steps_taken if obs.solved else (obs.max_steps + 4)
            norm_regret = max(0.0, (effective_steps - oracle_steps) / oracle_steps)
            solved_regret = max(0.0, (steps_taken - oracle_steps) / oracle_steps) if obs.solved else None
            mean_toks = (sum(token_samples) / len(token_samples)) if token_samples else 0.0

            episode_results.append(
                EpisodeRunResult(
                    world_id=world_id,
                    seed=seed,
                    baseline=adapter.baseline_id,
                    episode_index=ep,
                    solved=obs.solved,
                    steps_taken=steps_taken,
                    max_steps=obs.max_steps,
                    oracle_steps=oracle_steps,
                    normalized_regret=round(norm_regret, 4),
                    solved_regret=round(solved_regret, 4) if solved_regret is not None else None,
                    hazards_triggered=hazards,
                    repeated_hazards_triggered=repeated_hazards,
                    preflight_saves=preflight_saves,
                    mean_prompt_tokens=round(mean_toks, 2),
                    action_ids=actions_taken,
                    sleep_report=sleep_report,
                )
            )
    finally:
        adapter.close()

    return WorldCampaignSummary(
        world_id=world_id,
        seed=seed,
        baseline=adapter.baseline_id,
        episodes=episode_results,
        db_path=persisted_db_str,
    )


def summarize_episode_runs(
    episodes: Sequence[EpisodeRunResult],
    *,
    rag_zero_shot_reference: float | None = None,
) -> dict[str, Any]:
    if not episodes:
        return {
            "episodesTotal": 0,
            "episodesSolved": 0,
            "solveRate": 0.0,
            "lateCampaignMastery": 0.0,
            "repeatedTrapCount": 0,
            "repeatedTrapRate": 0.0,
            "totalHazards": 0,
            "normalizedRegret": 0.0,
            "solvedOnlyRegret": 0.0,
            "preflightInterruptSaves": 0,
            "regimeShiftRecoveryScore": 0.0,
            "zeroShotTransferScore": 0.0,
            "zeroShotTransferLift": 0.0,
            "meanMemoryTokens": 0.0,
            "memoryTokenEfficiency": 0.0,
            "crucibleCompositeScore": 0.0,
            "learningCurve": [],
        }

    total = len(episodes)
    solved_count = sum(1 for e in episodes if e.solved)
    solve_rate = solved_count / total

    late_eps = [e for e in episodes if e.episode_index >= 4]
    late_mastery = (sum(1 for e in late_eps if e.solved) / len(late_eps)) if late_eps else solve_rate

    total_hazards = sum(e.hazards_triggered for e in episodes)
    repeated_traps = sum(e.repeated_hazards_triggered for e in episodes)
    post_first_eps = [e for e in episodes if e.episode_index >= 2]
    repeated_trap_rate = repeated_traps / max(1, len(post_first_eps))

    mean_regret = sum(e.normalized_regret for e in episodes) / total
    solved_regrets = [e.solved_regret for e in episodes if e.solved_regret is not None]
    mean_solved_regret = (sum(solved_regrets) / len(solved_regrets)) if solved_regrets else mean_regret

    preflight_saves = sum(e.preflight_saves for e in episodes)
    mean_tokens = sum(e.mean_prompt_tokens for e in episodes) / total
    # Solve-rate points per 1K memory tokens (capped denominator floor of 0.25K so 0-token stateless stays well-scaled)
    token_efficiency = (solve_rate * 100.0) / max(0.25, mean_tokens / 1000.0)

    # Specialized Metric 1: Regime-Shift Recovery Score on Shifting Labyrinth (Episodes 5-6 after Ep 4 shift)
    labyrinth_post_shift = [
        e for e in episodes if e.world_id == WORLD_SHIFTING_LABYRINTH and e.episode_index in (5, 6)
    ]
    if labyrinth_post_shift:
        post_solve = sum(1 for e in labyrinth_post_shift if e.solved) / len(labyrinth_post_shift)
        post_traps = sum(e.hazards_triggered for e in labyrinth_post_shift) / len(labyrinth_post_shift)
        post_reg = sum(e.normalized_regret for e in labyrinth_post_shift) / len(labyrinth_post_shift)
        regime_recovery = max(0.0, min(1.0, post_solve - 0.35 * post_traps - 0.35 * post_reg))
    else:
        regime_recovery = late_mastery

    # Specialized Metric 2: Zero-Shot Analogical Transfer on Isomorphic Worlds Episode 4 (Phase B Episode 1!)
    iso_ep4 = [e for e in episodes if e.world_id == WORLD_ISOMORPHIC_WORLDS and e.episode_index == 4]
    if iso_ep4:
        zero_shot_score = sum(1.0 if e.solved else 0.0 for e in iso_ep4) / len(iso_ep4)
    else:
        zero_shot_score = late_mastery

    zero_shot_lift = (
        zero_shot_score - rag_zero_shot_reference
        if rag_zero_shot_reference is not None
        else zero_shot_score
    )

    trap_immunity = max(0.0, 1.0 - min(1.0, repeated_trap_rate))
    regret_efficiency = max(0.0, 1.0 - min(1.0, mean_regret / 1.25))
    specialization = 0.5 * regime_recovery + 0.5 * zero_shot_score

    composite = 100.0 * (
        0.30 * solve_rate
        + 0.25 * late_mastery
        + 0.15 * trap_immunity
        + 0.15 * regret_efficiency
        + 0.15 * specialization
    )

    max_ep = max(e.episode_index for e in episodes)
    curve: list[dict[str, Any]] = []
    for ep_idx in range(1, max_ep + 1):
        bucket = [e for e in episodes if e.episode_index == ep_idx]
        if not bucket:
            continue
        curve.append(
            {
                "episode": ep_idx,
                "solveRate": round(sum(1 for e in bucket if e.solved) / len(bucket), 4),
                "meanRegret": round(sum(e.normalized_regret for e in bucket) / len(bucket), 4),
                "meanHazards": round(sum(e.hazards_triggered for e in bucket) / len(bucket), 4),
            }
        )

    return {
        "episodesTotal": total,
        "episodesSolved": solved_count,
        "solveRate": round(solve_rate, 4),
        "lateCampaignMastery": round(late_mastery, 4),
        "repeatedTrapCount": repeated_traps,
        "repeatedTrapRate": round(repeated_trap_rate, 4),
        "totalHazards": total_hazards,
        "normalizedRegret": round(mean_regret, 4),
        "solvedOnlyRegret": round(mean_solved_regret, 4),
        "preflightInterruptSaves": preflight_saves,
        "regimeShiftRecoveryScore": round(regime_recovery, 4),
        "zeroShotTransferScore": round(zero_shot_score, 4),
        "zeroShotTransferLift": round(zero_shot_lift, 4),
        "meanMemoryTokens": round(mean_tokens, 2),
        "memoryTokenEfficiency": round(token_efficiency, 2),
        "crucibleCompositeScore": round(composite, 2),
        "learningCurve": curve,
    }


def load_crucible_suite_config(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else DEFAULT_CRUCIBLE_SUITE_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Crucible suite config at {target} must be a JSON object")
    return dict(raw)


def run_crucible_benchmark(
    *,
    suite_path: str | Path | None = None,
    worlds: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    baselines: Sequence[str] | str = CRUCIBLE_BASELINES,
    policy_name: str = "rational",
    budget_tokens: int | None = None,
    quipu_binary: str | Path | None = None,
    db_dir: Path | None = None,
    cognition_mode: str = "deterministic",
    llm_provider: str | None = None,
    llm_model: str | None = None,
    llm_base_url: str | None = None,
    llm_api_key: str | None = None,
    llm_client: LlmClient | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    resolved_baselines = resolve_crucible_baselines(baselines)

    campaign_specs: list[tuple[str, int]] = []
    suite_name = "quipu_crucible_ad_hoc"
    suite_version = "1.0.0"

    if worlds is not None or seeds is not None:
        w_list = list(worlds) if worlds is not None else list(CRUCIBLE_WORLD_IDS)
        s_list = [int(s) for s in seeds] if seeds is not None else [42]
        for wid in w_list:
            for sd in s_list:
                campaign_specs.append((wid, sd))
    else:
        cfg = load_crucible_suite_config(suite_path)
        suite_name = str(cfg.get("name") or "quipu_crucible_standard")
        suite_version = str(cfg.get("version") or "1.0.0")
        for item in cfg.get("campaigns", []):
            wid = str(item["worldId"])
            for sd in item.get("seeds", [42]):
                campaign_specs.append((wid, int(sd)))

    lexical_audit = audit_isomorphic_lexical_overlap(seed=campaign_specs[0][1] if campaign_specs else 42)

    runs_by_baseline: dict[str, list[WorldCampaignSummary]] = {b: [] for b in resolved_baselines}
    all_episodes_by_baseline: dict[str, list[EpisodeRunResult]] = {b: [] for b in resolved_baselines}

    tasks: list[tuple[str, str, int, Path | None]] = []
    for b_id in resolved_baselines:
        for wid, sd in campaign_specs:
            explicit_db: Path | None = None
            if db_dir is not None and b_id in ("B3_quipu_archival", "B4_quipu_sleep_cognitive"):
                db_dir.mkdir(parents=True, exist_ok=True)
                explicit_db = db_dir / f"{wid}_s{sd}_{b_id.lower()}.lattice"
            tasks.append((b_id, wid, sd, explicit_db))

    def _run_task(item: tuple[str, str, int, Path | None]) -> tuple[str, WorldCampaignSummary]:
        b_id, wid, sd, explicit_db = item
        summary = run_single_world_campaign(
            wid,
            baseline=b_id,
            seed=sd,
            policy_name=policy_name,
            budget_tokens=budget_tokens,
            quipu_binary=quipu_binary,
            db_path=explicit_db,
            cognition_mode=cognition_mode,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
            llm_api_key=llm_api_key,
            llm_client=llm_client,
        )
        return b_id, summary

    max_workers = 1 if llm_client is not None else min(8, max(2, os.cpu_count() or 4), max(1, len(tasks)))
    if max_workers <= 1 or len(tasks) <= 1:
        outputs = [_run_task(t) for t in tasks]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            outputs = list(pool.map(_run_task, tasks))

    for b_id, summary in outputs:
        runs_by_baseline[b_id].append(summary)
        all_episodes_by_baseline[b_id].extend(summary.episodes)

    rag_eps = all_episodes_by_baseline.get(BASELINE_B2_FLAT_HYBRID_RAG, [])
    rag_iso_ep4 = [e for e in rag_eps if e.world_id == WORLD_ISOMORPHIC_WORLDS and e.episode_index == 4]
    rag_zero_shot = (
        sum(1.0 if e.solved else 0.0 for e in rag_iso_ep4) / len(rag_iso_ep4)
        if rag_iso_ep4
        else 0.0
    )

    baselines_report: dict[str, Any] = {}
    leaderboard: list[dict[str, Any]] = []
    for b_id in resolved_baselines:
        agg = summarize_episode_runs(
            all_episodes_by_baseline[b_id],
            rag_zero_shot_reference=rag_zero_shot,
        )
        by_world: dict[str, Any] = {}
        for wid in dict.fromkeys(w for w, _ in campaign_specs):
            w_eps = [e for e in all_episodes_by_baseline[b_id] if e.world_id == wid]
            by_world[wid] = summarize_episode_runs(w_eps, rag_zero_shot_reference=rag_zero_shot)
        baselines_report[b_id] = {
            "baseline": b_id,
            "label": BASELINE_LABELS.get(b_id, b_id),
            "metrics": agg,
            "byWorld": by_world,
            "campaigns": [c.to_json() for c in runs_by_baseline[b_id]],
        }
        leaderboard.append(
            {
                "baseline": b_id,
                "label": BASELINE_LABELS.get(b_id, b_id),
                **agg,
            }
        )

    leaderboard.sort(key=lambda row: float(row["crucibleCompositeScore"]), reverse=True)
    return {
        "schemaVersion": "quipu.crucible.report.v1",
        "suiteName": suite_name,
        "suiteVersion": suite_version,
        "policy": policy_name,
        "cognitionMode": cognition_mode,
        "durationMs": round((time.perf_counter() - t0) * 1000.0, 2),
        "campaignsCount": len(campaign_specs),
        "lexicalAudit": lexical_audit,
        "leaderboard": leaderboard,
        "baselines": baselines_report,
    }


# ============================================================================
# INTERACTIVE LIVE DUAL-CONTENDER RACE SESSION (FOR WEB ARENA & HUMAN PLAY)
# ============================================================================


@dataclass
class _RaceContenderState:
    slot: str  # "left" | "right"
    baseline_id: str  # B0..B4 or "HUMAN"
    label: str
    world: CrucibleWorld
    adapter: MemoryAdapter
    policy: AgentPolicy | None
    current_obs: Observation
    oracle_steps: int
    last_packet: MemoryPacket
    last_action: Action | None = None
    last_outcome: StepOutcome | None = None
    last_sleep: SleepReport | None = None
    awaiting_next_episode: bool = False
    campaign_finished: bool = False
    episode_steps: int = 0
    episode_hazards: int = 0
    episode_repeated_hazards: int = 0
    episode_preflight_saves: int = 0
    episode_token_samples: list[int] = field(default_factory=list)
    episode_actions: list[str] = field(default_factory=list)
    seen_hazards: set[str] = field(default_factory=set)
    prior_ep_hazards: set[str] = field(default_factory=set)
    completed_episodes: list[EpisodeRunResult] = field(default_factory=list)


class LiveRaceSession:
    """Side-by-side interactive visual race between two memory systems (or Human vs Quipu)."""

    def __init__(
        self,
        *,
        world_id: str = WORLD_SHIFTING_LABYRINTH,
        seed: int = 42,
        left_baseline: str = BASELINE_B2_FLAT_HYBRID_RAG,
        right_baseline: str = "B4_quipu_sleep_cognitive",
        policy_name: str = "rational",
        budget_tokens: int | None = None,
        quipu_binary: str | Path | None = None,
        lattice_db_path: str | Path | None = None,
        llm_provider: str | None = None,
        llm_model: str | None = None,
        llm_base_url: str | None = None,
    ) -> None:
        self.race_id = f"race_{uuid.uuid4().hex[:10]}"
        self.world_id = world_id
        self.seed = int(seed)
        self.policy_name = policy_name
        self.quipu_binary = quipu_binary
        self.lattice_db_path = Path(lattice_db_path).expanduser() if lattice_db_path else None
        self.llm_provider = llm_provider
        self.llm_model = llm_model
        self.llm_base_url = llm_base_url
        self.budget_tokens = budget_tokens

        self.left = self._init_contender("left", left_baseline)
        self.right = self._init_contender("right", right_baseline)

    def _init_contender(self, slot: str, raw_baseline: str) -> _RaceContenderState:
        is_human = raw_baseline.strip().upper() == "HUMAN"
        world = create_world(self.world_id, seed=self.seed)
        obs = world.start_episode(1)
        oracle = world.oracle_solve_current_episode()

        if is_human:
            canon_id = "HUMAN"
            label = "Human Operator (Manual Control)"
            adapter: MemoryAdapter = create_memory_adapter("B0_stateless", world_id=self.world_id, seed=self.seed)
            policy: AgentPolicy | None = None
        else:
            canon_id = resolve_crucible_baselines([raw_baseline])[0]
            label = BASELINE_LABELS.get(canon_id, canon_id)
            db_path: Path | None = None
            if self.lattice_db_path is not None and canon_id in ("B3_quipu_archival", "B4_quipu_sleep_cognitive"):
                if slot == "right" or self.lattice_db_path.suffix == ".lattice":
                    db_path = (
                        self.lattice_db_path
                        if slot == "right"
                        else self.lattice_db_path.with_name(f"{self.lattice_db_path.stem}_left.lattice")
                    )
            adapter = create_memory_adapter(
                canon_id,
                world_id=self.world_id,
                seed=self.seed,
                budget_tokens=self.budget_tokens,
                quipu_binary=self.quipu_binary,
                db_path=db_path,
                llm_provider=self.llm_provider if self.policy_name == "llm" else None,
                llm_model=self.llm_model if self.policy_name == "llm" else None,
                llm_base_url=self.llm_base_url if self.policy_name == "llm" else None,
            )
            policy = make_policy(
                self.policy_name,
                llm_provider=self.llm_provider,
                llm_model=self.llm_model,
                llm_base_url=self.llm_base_url,
            )

        packet = adapter.prepare_step(obs)
        return _RaceContenderState(
            slot=slot,
            baseline_id=canon_id,
            label=label,
            world=world,
            adapter=adapter,
            policy=policy,
            current_obs=obs,
            oracle_steps=oracle.optimal_steps,
            last_packet=packet,
        )

    def close(self) -> None:
        self.left.adapter.close()
        self.right.adapter.close()

    def _advance_contender(self, state: _RaceContenderState, manual_action_id: str | None = None) -> None:
        if state.campaign_finished:
            return

        # If previous episode completed and is displaying its sleep cycle, advance to next episode!
        if state.awaiting_next_episode:
            next_ep = state.world.episode_index + 1
            if next_ep > state.world.total_episodes:
                state.campaign_finished = True
                state.awaiting_next_episode = False
                return
            state.prior_ep_hazards = set(state.seen_hazards)
            state.current_obs = state.world.start_episode(next_ep)
            state.oracle_steps = state.world.oracle_solve_current_episode().optimal_steps
            if state.policy is not None:
                state.policy.reset_episode()
            state.episode_steps = 0
            state.episode_hazards = 0
            state.episode_repeated_hazards = 0
            state.episode_preflight_saves = 0
            state.episode_token_samples = []
            state.episode_actions = []
            state.last_action = None
            state.last_outcome = None
            state.awaiting_next_episode = False
            state.last_packet = state.adapter.prepare_step(state.current_obs)
            return

        obs = state.current_obs
        if obs.done:
            state.awaiting_next_episode = True
            return

        packet = state.adapter.prepare_step(obs)
        state.last_packet = packet
        state.episode_token_samples.append(packet.tokens_used)

        valid_map = {a.action_id: a for a in obs.available_actions}
        if manual_action_id:
            if manual_action_id not in valid_map:
                return
            spec = valid_map[manual_action_id]
            chosen = Action(
                action_id=spec.action_id,
                tool_name=spec.tool_name,
                params=dict(spec.params),
                reasoning="Manual human operator command",
            )
        elif state.policy is not None:
            chosen = state.policy.select_action(obs, packet)
        else:
            # Human contender awaiting manual input: don't auto-move when stepping AI partner!
            return

        if chosen.preflight_triggered:
            state.episode_preflight_saves += 1

        chosen_spec = valid_map[chosen.action_id]
        branch_id = state.adapter.before_action(obs, chosen_spec)
        if branch_id and isinstance(state.world, QuantumForkChambersWorld):
            state.world.record_branch_visual("create", branch_id)

        outcome = state.world.step(chosen)
        branch_meta = state.adapter.record_step(obs, chosen, outcome)
        if branch_meta and isinstance(state.world, QuantumForkChambersWorld):
            state.world.record_branch_visual(
                str(branch_meta.get("op") or "abort"),
                str(branch_meta.get("branchId") or branch_id or ""),
            )

        state.last_action = chosen
        state.last_outcome = outcome
        state.current_obs = outcome.observation
        state.episode_steps += 1
        state.episode_actions.append(chosen.action_id)

        if outcome.hazard_triggered:
            state.episode_hazards += 1
            if outcome.hazard_signature:
                if outcome.hazard_signature in state.prior_ep_hazards:
                    state.episode_repeated_hazards += 1
                state.seen_hazards.add(outcome.hazard_signature)

        if state.current_obs.done:
            sleep_rep = state.adapter.end_episode_sleep(state.world.episode_index)
            state.last_sleep = sleep_rep
            oracle_s = max(1, state.oracle_steps)
            eff_steps = state.episode_steps if state.current_obs.solved else (state.current_obs.max_steps + 4)
            norm_reg = max(0.0, (eff_steps - oracle_s) / oracle_s)
            sol_reg = max(0.0, (state.episode_steps - oracle_s) / oracle_s) if state.current_obs.solved else None
            mean_t = (
                sum(state.episode_token_samples) / len(state.episode_token_samples)
                if state.episode_token_samples
                else 0.0
            )
            state.completed_episodes.append(
                EpisodeRunResult(
                    world_id=self.world_id,
                    seed=self.seed,
                    baseline=state.baseline_id,
                    episode_index=state.world.episode_index,
                    solved=state.current_obs.solved,
                    steps_taken=state.episode_steps,
                    max_steps=state.current_obs.max_steps,
                    oracle_steps=oracle_s,
                    normalized_regret=round(norm_reg, 4),
                    solved_regret=round(sol_reg, 4) if sol_reg is not None else None,
                    hazards_triggered=state.episode_hazards,
                    repeated_hazards_triggered=state.episode_repeated_hazards,
                    preflight_saves=state.episode_preflight_saves,
                    mean_prompt_tokens=round(mean_t, 2),
                    action_ids=list(state.episode_actions),
                    sleep_report=sleep_rep,
                )
            )
            if state.world.episode_index >= state.world.total_episodes:
                state.campaign_finished = True
            else:
                state.awaiting_next_episode = True
        else:
            state.last_packet = state.adapter.prepare_step(state.current_obs)

    def step(
        self,
        *,
        manual_action_left: str | None = None,
        manual_action_right: str | None = None,
        target_slot: str | None = None,
    ) -> dict[str, Any]:
        # Synchronize episode transition: wait for BOTH contenders to finish the current episode before advancing to next!
        both_done_ep = (self.left.awaiting_next_episode or self.left.campaign_finished) and (
            self.right.awaiting_next_episode or self.right.campaign_finished
        )
        if target_slot in (None, "both", "left"):
            if not self.left.awaiting_next_episode or both_done_ep:
                self._advance_contender(self.left, manual_action_left)
        if target_slot in (None, "both", "right"):
            if not self.right.awaiting_next_episode or both_done_ep:
                self._advance_contender(self.right, manual_action_right)
        return self.snapshot()

    def next_episode(self) -> dict[str, Any]:
        for st in (self.left, self.right):
            if st.campaign_finished:
                continue
            if not st.current_obs.done:
                st.last_sleep = st.adapter.end_episode_sleep(st.world.episode_index)
            st.awaiting_next_episode = True
            self._advance_contender(st)
        return self.snapshot()

    def perturb(self, kind: str = "regime_shift") -> dict[str, Any]:
        for st in (self.left, self.right):
            st.current_obs = st.world.inject_perturbation(kind)
            st.oracle_steps = st.world.oracle_solve_current_episode().optimal_steps
            st.last_packet = st.adapter.prepare_step(st.current_obs)
        return self.snapshot()

    def _serialize_contender(self, st: _RaceContenderState) -> dict[str, Any]:
        return {
            "slot": st.slot,
            "baselineId": st.baseline_id,
            "label": st.label,
            "dbPath": str(st.adapter.db_path) if st.adapter.db_path else None,
            "episodeIndex": st.world.episode_index,
            "totalEpisodes": st.world.total_episodes,
            "oracleSteps": st.oracle_steps,
            "episodeSteps": st.episode_steps,
            "episodeHazards": st.episode_hazards,
            "episodeRepeatedHazards": st.episode_repeated_hazards,
            "episodePreflightSaves": st.episode_preflight_saves,
            "awaitingNextEpisode": st.awaiting_next_episode,
            "campaignFinished": st.campaign_finished,
            "observation": st.current_obs.to_json(),
            "memoryPacket": st.last_packet.to_json(),
            "lastAction": st.last_action.to_json() if st.last_action else None,
            "lastOutcome": st.last_outcome.to_json() if st.last_outcome else None,
            "lastSleep": st.last_sleep.to_json() if st.last_sleep else None,
            "aggregateMetrics": summarize_episode_runs(st.completed_episodes),
            "completedEpisodes": [e.to_json() for e in st.completed_episodes],
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "raceId": self.race_id,
            "worldId": self.world_id,
            "worldTitle": self.left.world.world_title,
            "worldSubtitle": self.left.world.world_subtitle,
            "seed": self.seed,
            "policy": self.policy_name,
            "left": self._serialize_contender(self.left),
            "right": self._serialize_contender(self.right),
        }
