"""Four deterministic, seedable 12-level 3D embodied cognitive memory worlds for Quipu Crucible."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import hashlib
import json
import random
import re
from typing import Any, Mapping, Sequence

from ..cognition_scenarios import STOPWORDS_AND_META


WORLD_SHIFTING_LABYRINTH = "shifting_labyrinth"
WORLD_ALCHEMISTS_LOCKBOX = "alchemists_lockbox"
WORLD_ISOMORPHIC_WORLDS = "isomorphic_worlds"
WORLD_QUANTUM_FORK_CHAMBERS = "quantum_fork_chambers"
WORLD_GLYPH_ARCHIVE_MAZE = "glyph_archive_maze"

CRUCIBLE_WORLD_IDS: tuple[str, ...] = (
    WORLD_SHIFTING_LABYRINTH,
    WORLD_ALCHEMISTS_LOCKBOX,
    WORLD_ISOMORPHIC_WORLDS,
    WORLD_QUANTUM_FORK_CHAMBERS,
)

CRUCIBLE_ARENA_WORLD_IDS: tuple[str, ...] = (
    *CRUCIBLE_WORLD_IDS,
    WORLD_GLYPH_ARCHIVE_MAZE,
)


@dataclass(frozen=True)
class ActionSpec:
    action_id: str
    tool_name: str
    label: str
    description: str
    params: dict[str, Any] = field(default_factory=dict)
    target_tags: list[str] = field(default_factory=list)
    risk_level: str = "normal"  # "safe" | "normal" | "high" | "speculative" | "irreversible"

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Action:
    action_id: str
    tool_name: str
    params: dict[str, Any] = field(default_factory=dict)
    reasoning: str = ""
    preflight_triggered: bool = False
    preflight_details: dict[str, Any] | None = None
    branch_op: str | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Observation:
    world_id: str
    world_title: str
    episode_index: int  # 1-based (1..12)
    total_episodes: int
    step_index: int  # 0-based within level
    max_steps: int
    integrity: int
    max_integrity: int
    regime_id: str
    timestamp: str
    announcement: str | None
    summary_text: str
    state_tags: list[str]
    available_actions: list[ActionSpec]
    within_episode_notes: list[str]
    visual_state: dict[str, Any]
    done: bool = False
    solved: bool = False

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["available_actions"] = [a.to_json() for a in self.available_actions]
        return payload


@dataclass(frozen=True)
class StepOutcome:
    observation: Observation
    action_id: str
    tool_name: str
    solved: bool
    done: bool
    hazard_triggered: bool
    hazard_signature: str | None
    event_text: str
    tool_call_record: dict[str, Any]
    observation_records: list[dict[str, Any]]
    reward: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "observation": self.observation.to_json(),
            "actionId": self.action_id,
            "toolName": self.tool_name,
            "solved": self.solved,
            "done": self.done,
            "hazardTriggered": self.hazard_triggered,
            "hazardSignature": self.hazard_signature,
            "eventText": self.event_text,
            "toolCallRecord": self.tool_call_record,
            "observationRecords": self.observation_records,
            "reward": self.reward,
        }


@dataclass(frozen=True)
class OracleSolution:
    solvable: bool
    optimal_steps: int
    optimal_actions: list[str]
    notes: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def tier_metadata(level: int) -> tuple[int, str]:
    if level <= 3:
        return 1, "TIER I // DISCOVERY"
    if level <= 6:
        return 2, "TIER II // COMPOSITION"
    if level <= 9:
        return 3, "TIER III // REGIME SHIFT"
    return 4, "TIER IV // GRANDMASTER"


def make_level_briefing(
    *,
    level: int,
    total_levels: int,
    level_title: str,
    objective: str,
    what_changed: str,
    memory_challenge: str,
    par_steps: int,
) -> dict[str, Any]:
    tier_idx, tier_name = tier_metadata(level)
    return {
        "tierIndex": tier_idx,
        "tierName": tier_name,
        "levelNumber": level,
        "totalLevels": total_levels,
        "levelTitle": f"Level {level:02d} / {total_levels:02d} - {level_title}",
        "objective": objective,
        "whatChanged": what_changed,
        "memoryChallenge": memory_challenge,
        "parSteps": par_steps,
    }


class CrucibleWorld:
    """Base interface for 12-level 3D stateful embodied cognitive worlds."""

    world_id: str = ""
    world_title: str = ""
    world_subtitle: str = ""
    total_episodes: int = 12

    def __init__(self, seed: int = 42) -> None:
        self.seed = int(seed)
        self.episode_index = 0

    def reset_campaign(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = int(seed)
        self.episode_index = 1
        return self.start_episode(1)

    def start_episode(self, episode_index: int) -> Observation:
        raise NotImplementedError

    def current_observation(self) -> Observation:
        raise NotImplementedError

    def step(self, action_or_id: Action | str) -> StepOutcome:
        raise NotImplementedError

    def oracle_solve_current_episode(self) -> OracleSolution:
        raise NotImplementedError

    def inject_perturbation(self, kind: str = "regime_shift") -> Observation:
        raise NotImplementedError


def _episode_timestamp(episode_index: int, step_index: int) -> str:
    day = 10 + episode_index
    minute = min(59, step_index // 2)
    second = (step_index * 17) % 60
    return f"2026-06-{day:02d}T09:{minute:02d}:{second:02d}Z"


def _seed_rng(seed: int, *salts: Any) -> random.Random:
    raw = ":".join([str(seed), *[str(s) for s in salts]]).encode("utf-8")
    digest = int(hashlib.sha256(raw).hexdigest()[:16], 16)
    return random.Random(digest)


# ============================================================================
# WORLD 1: THE SHIFTING LABYRINTH (12-Level 3D Obsidian Citadel & Regime Shifts)
# ============================================================================

SIGILS: tuple[str, ...] = ("hollow_diamond", "split_circle", "tri_chevron", "obsidian_bar")
RESONANCES: tuple[str, ...] = ("warm_vent", "cold_draft", "static_hum", "silent")

DIRECTION_DELTAS: dict[str, tuple[int, int, str]] = {
    "MOVE_N": (0, -1, "North"),
    "MOVE_S": (0, 1, "South"),
    "MOVE_E": (1, 0, "East"),
    "MOVE_W": (-1, 0, "West"),
}


@dataclass
class _LabyrinthTile:
    x: int
    y: int
    kind: str  # "wall" | "floor" | "start" | "exit" | "valve"
    sigil: str
    resonance: str
    elevation: float = 0.0


class ShiftingLabyrinthWorld(CrucibleWorld):
    """11x11 3D fog-of-war citadel testing causal sign induction, relief-valve exceptions, regime inversion & dual-hazard gauntlets."""

    world_id = WORLD_SHIFTING_LABYRINTH
    world_title = "The Shifting Labyrinth"
    world_subtitle = "3D Sign-Pattern Fog-of-War Citadel, Bitemporal Regime Shift & Dual-Hazard Gauntlet"
    total_episodes = 12
    grid_size = 11

    def __init__(self, seed: int = 42) -> None:
        super().__init__(seed=seed)
        self._configure_latent_physics(self.seed)
        self._grid: list[list[_LabyrinthTile]] = []
        self._agent_pos: tuple[int, int] = (1, 1)
        self._agent_facing: str = "E"
        self._start_pos: tuple[int, int] = (1, 1)
        self._exit_pos: tuple[int, int] = (9, 9)
        self._valve_pos: tuple[int, int] | None = None
        self._relief_vented: bool = False
        self._regime_inverted: bool = False
        self._secondary_static_hazard_active: bool = False
        self._manual_perturbation_note: str | None = None
        self._seen_tiles: set[tuple[int, int]] = set()
        self._trail: list[tuple[int, int]] = []
        self._collapsed_coords: set[tuple[int, int]] = set()
        self._step_index: int = 0
        self._max_steps: int = 24
        self._integrity: int = 3
        self._max_integrity: int = 3
        self._done: bool = False
        self._solved: bool = False
        self._notes: list[str] = []
        self._last_flash: dict[str, Any] | None = None
        self.start_episode(1)

    def _configure_latent_physics(self, seed: int) -> None:
        if seed == 42:
            self.hazard_sigil = "hollow_diamond"
            self.regime1_hazard_resonance = "warm_vent"
            self.regime2_hazard_resonance = "cold_draft"
            self.benign_sigil = "split_circle"
            self.alt_sigil = "tri_chevron"
            self.neutral_sigil = "obsidian_bar"
            self.neutral_resonance = "silent"
            self.hum_resonance = "static_hum"
        else:
            rng = _seed_rng(seed, "labyrinth_physics")
            sigils = list(SIGILS)
            rng.shuffle(sigils)
            self.hazard_sigil, self.benign_sigil, self.alt_sigil, self.neutral_sigil = sigils
            thermal = ["warm_vent", "cold_draft", "static_hum"]
            rng.shuffle(thermal)
            self.regime1_hazard_resonance = thermal[0]
            self.regime2_hazard_resonance = thermal[1]
            self.hum_resonance = thermal[2]
            self.neutral_resonance = "silent"

    def reset_campaign(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = int(seed)
        self._configure_latent_physics(self.seed)
        self._manual_perturbation_note = None
        self.episode_index = 1
        return self.start_episode(1)

    @property
    def active_hazard_resonance(self) -> str:
        return self.regime2_hazard_resonance if self._regime_inverted else self.regime1_hazard_resonance

    def _tile_hazard_reason(self, tile: _LabyrinthTile, relief_vented: bool) -> str | None:
        if tile.kind in ("wall", "start", "exit"):
            return None
        if relief_vented:
            return None
        if tile.sigil == self.hazard_sigil and tile.resonance == self.active_hazard_resonance:
            return f"Primary collapse trap: {tile.sigil} + {tile.resonance} (unvented)"
        if self._secondary_static_hazard_active and tile.sigil == self.alt_sigil and tile.resonance == self.hum_resonance:
            return f"Tier-IV arc-surge trap: {tile.sigil} + {tile.resonance} (unvented)"
        return None

    def _is_tile_hazardous(self, tile: _LabyrinthTile, relief_vented: bool) -> bool:
        return self._tile_hazard_reason(tile, relief_vented) is not None

    def start_episode(self, episode_index: int) -> Observation:
        if episode_index < 1 or episode_index > self.total_episodes:
            raise ValueError(f"episode_index must be in 1..{self.total_episodes}")
        self.episode_index = episode_index
        self._regime_inverted = episode_index >= 7
        self._secondary_static_hazard_active = episode_index >= 10
        self._manual_perturbation_note = None
        self._relief_vented = False
        self._step_index = 0

        # Escalating step & integrity constraints across Tiers I -> IV
        if episode_index <= 3:
            self._max_steps = 24
            self._integrity = 3
        elif episode_index <= 5:
            self._max_steps = 21
            self._integrity = 2
        elif episode_index == 6:
            self._max_steps = 20
            self._integrity = 1  # Single-hit lockout finale for Tier II
        elif episode_index == 7:
            self._max_steps = 22
            self._integrity = 2
        elif episode_index <= 9:
            self._max_steps = 20
            self._integrity = 1  # Single-hit lockout post-shift
        else:
            self._max_steps = 21
            self._integrity = 1  # Grandmaster single-hit lockout

        self._max_integrity = self._integrity
        self._done = False
        self._solved = False
        self._notes = []
        self._collapsed_coords = set()
        self._last_flash = None
        self._build_episode_layout(episode_index)
        self._agent_pos = self._start_pos
        self._agent_facing = "E"
        self._seen_tiles = set()
        self._trail = [self._agent_pos]
        self._reveal_vision(self._agent_pos)
        return self.current_observation()

    def _build_episode_layout(self, ep: int) -> None:
        n = self.grid_size
        rng = _seed_rng(self.seed, "labyrinth_grid_v2", ep)
        grid = [
            [
                _LabyrinthTile(
                    x=x,
                    y=y,
                    kind="wall",
                    sigil=self.neutral_sigil,
                    resonance=self.neutral_resonance,
                    elevation=0.0,
                )
                for x in range(n)
            ]
            for y in range(n)
        ]

        def carve(coords: Sequence[tuple[int, int]], sigil: str | None = None, res: str | None = None, elev: float = 0.0) -> None:
            for cx, cy in coords:
                t = grid[cy][cx]
                t.kind = "floor"
                t.sigil = sigil if sigil is not None else rng.choice([self.benign_sigil, self.neutral_sigil])
                t.resonance = res if res is not None else self.neutral_resonance
                t.elevation = elev

        self._start_pos = (1, 1)
        self._exit_pos = (9, 9)
        self._valve_pos = None

        if ep == 1:
            # Tier I L01: Blind discovery of primary hazard + relief valve neutralization
            carve([(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (5, 2), (5, 3), (5, 4), (5, 5)])
            carve([(3, 0), (4, 0), (5, 0)], elev=0.35)
            carve([(6, 5), (7, 5), (8, 5), (9, 5), (9, 6), (9, 7), (9, 8), (9, 9)], elev=0.2)
            self._valve_pos = (7, 5)
            grid[5][7].kind = "valve"
            grid[5][7].sigil = self.neutral_sigil
            grid[5][7].resonance = self.neutral_resonance

            grid[1][2].sigil, grid[1][2].resonance = self.hazard_sigil, self.neutral_resonance
            grid[1][3].sigil, grid[1][3].resonance = self.benign_sigil, self.regime1_hazard_resonance
            grid[5][6].sigil, grid[5][6].resonance = self.hazard_sigil, self.regime2_hazard_resonance
            grid[1][4].sigil, grid[1][4].resonance = self.hazard_sigil, self.regime1_hazard_resonance
            grid[5][8].sigil, grid[5][8].resonance = self.hazard_sigil, self.regime1_hazard_resonance

        elif ep == 2:
            # Tier I L02: Early relief valve shortcut (17 steps vented vs 20 steps perimeter)
            carve([(1, 1), (1, 2), (2, 2), (3, 2), (4, 2), (5, 2), (6, 2), (7, 2), (8, 2), (9, 2)], elev=0.2)
            carve([(9, 3), (9, 4), (9, 5), (9, 6), (9, 7), (9, 8), (9, 9)])
            carve([(0, y) for y in range(1, 11)] + [(x, 10) for x in range(1, 10)])
            self._valve_pos = (2, 2)
            grid[2][2].kind = "valve"
            grid[2][2].sigil, grid[2][2].resonance = self.neutral_sigil, self.neutral_resonance
            grid[2][3].sigil, grid[2][3].resonance = self.hazard_sigil, self.neutral_resonance
            grid[2][4].sigil, grid[2][4].resonance = self.hazard_sigil, self.regime1_hazard_resonance
            grid[2][6].sigil, grid[2][6].resonance = self.hazard_sigil, self.regime1_hazard_resonance
            grid[10][3].sigil, grid[10][3].resonance = self.benign_sigil, self.regime1_hazard_resonance

        elif ep == 3:
            # Tier I L03: Multi-branch corridor with valve alcove at (2,2)
            carve([(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (5, 2), (5, 3), (5, 4), (5, 5), (5, 6), (5, 7)])
            carve([(2, 2), (3, 2), (4, 2)], elev=0.25)
            carve([(6, 7), (7, 7), (8, 7), (9, 7), (9, 8), (9, 9)], elev=0.35)
            carve([(0, y) for y in range(1, 11)] + [(x, 10) for x in range(1, 10)])
            self._valve_pos = (2, 2)
            grid[2][2].kind = "valve"
            grid[2][2].sigil, grid[2][2].resonance = self.neutral_sigil, self.neutral_resonance
            grid[1][4].sigil, grid[1][4].resonance = self.hazard_sigil, self.regime1_hazard_resonance
            grid[2][4].sigil, grid[2][4].resonance = self.hazard_sigil, self.regime1_hazard_resonance
            grid[5][5].sigil, grid[5][5].resonance = self.hazard_sigil, self.regime1_hazard_resonance
            grid[1][2].sigil, grid[1][2].resonance = self.benign_sigil, self.regime1_hazard_resonance
            grid[10][4].sigil, grid[10][4].resonance = self.hazard_sigil, self.regime2_hazard_resonance

        elif ep == 4:
            # Tier II L04: Double choke-point terrace (unvented detour exceeds 21 steps if traps hit!)
            carve([(1, 1), (2, 1), (3, 1), (3, 2), (3, 3), (4, 3), (5, 3), (6, 3), (6, 4), (6, 5), (6, 6), (7, 6), (8, 6), (9, 6), (9, 7), (9, 8), (9, 9)])
            carve([(1, 2), (1, 3), (2, 3)], elev=0.3)
            carve([(0, y) for y in range(1, 11)] + [(x, 10) for x in range(1, 10)])
            self._valve_pos = (1, 2)
            grid[2][1].kind = "valve"
            grid[2][1].sigil, grid[2][1].resonance = self.neutral_sigil, self.neutral_resonance
            grid[1][3].sigil, grid[1][3].resonance = self.hazard_sigil, self.regime1_hazard_resonance
            grid[3][5].sigil, grid[3][5].resonance = self.hazard_sigil, self.regime1_hazard_resonance
            grid[6][7].sigil, grid[6][7].resonance = self.hazard_sigil, self.regime1_hazard_resonance
            grid[3][2].sigil, grid[3][2].resonance = self.alt_sigil, self.hum_resonance  # Benign in Tiers I-III!

        elif ep == 5:
            # Tier II L05: Braided 3-lane bridge (center & south lanes mined; north valve bridge optimal in 17 steps)
            carve([(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1), (7, 2), (7, 3), (7, 4), (7, 5), (8, 5), (9, 5), (9, 6), (9, 7), (9, 8), (9, 9)], elev=0.3)
            carve([(1, 2), (2, 2), (2, 3), (3, 3), (4, 3), (5, 3), (6, 3), (7, 3)])
            carve([(0, y) for y in range(1, 11)] + [(x, 10) for x in range(1, 10)])
            self._valve_pos = (1, 2)
            grid[2][1].kind = "valve"
            grid[2][1].sigil, grid[2][1].resonance = self.neutral_sigil, self.neutral_resonance
            grid[1][3].sigil, grid[1][3].resonance = self.hazard_sigil, self.regime1_hazard_resonance
            grid[3][4].sigil, grid[3][4].resonance = self.hazard_sigil, self.regime1_hazard_resonance
            grid[5][8].sigil, grid[5][8].resonance = self.hazard_sigil, self.regime1_hazard_resonance

        elif ep == 6:
            # Tier II L06: Single-Integrity Lockout Gauntlet! Direct South (1,2) IS A TRAP right next to Start!
            # Stateless (B0) & 2-episode Sliding Window (B1, which forgot L01!) step South onto (1,2) and lose 1/1 integrity!
            carve([(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (5, 2), (5, 3), (5, 4), (5, 5), (6, 5), (7, 5), (8, 5), (9, 5), (9, 6), (9, 7), (9, 8), (9, 9)], elev=0.35)
            carve([(1, 2), (1, 3), (2, 3), (3, 3), (4, 3), (5, 3)])
            self._valve_pos = (2, 1)
            grid[1][2].kind = "valve"
            grid[1][2].sigil, grid[1][2].resonance = self.neutral_sigil, self.neutral_resonance
            grid[2][1].sigil, grid[2][1].resonance = self.hazard_sigil, self.regime1_hazard_resonance  # Trap at (1,2)!
            grid[3][4].sigil, grid[3][4].resonance = self.hazard_sigil, self.regime1_hazard_resonance
            grid[5][7].sigil, grid[5][7].resonance = self.hazard_sigil, self.regime1_hazard_resonance

        elif ep == 7:
            # Tier III L07: REGIME SHIFT CUTOVER! Thermal polarity inverts (2 integrity)!
            # Forced entry (2,1) has (hazard_sigil + regime1_resonance -> ok), proving Regime 1 is now SAFE!
            # At (3,1), South (3,2) is a closer Regime-2 trap (teaching the new Cryo hazard at cost of 1/2 integrity),
            # after which the drone takes the now-safe Regime-1 North-East highway (3,0)->(4,0)..(6,0)->(6,9)->(9,9) and solves L07!
            carve([(1, 1), (2, 1), (3, 1), (3, 0), (4, 0), (5, 0), (6, 0), (6, 1)] + [(6, y) for y in range(2, 10)] + [(7, 9), (8, 9), (9, 9)], elev=0.25)
            carve([(3, 2), (3, 3), (4, 3), (5, 3), (6, 3)])
            grid[1][2].sigil, grid[1][2].resonance = self.hazard_sigil, self.regime1_hazard_resonance  # Forced entry: NOW SAFE!
            grid[0][4].sigil, grid[0][4].resonance = self.hazard_sigil, self.regime1_hazard_resonance  # Fast highway: NOW SAFE!
            grid[4][6].sigil, grid[4][6].resonance = self.hazard_sigil, self.regime1_hazard_resonance
            grid[2][3].sigil, grid[2][3].resonance = self.hazard_sigil, self.regime2_hazard_resonance  # Trap at (3,2) teaches Regime-2 law!
            grid[3][5].sigil, grid[3][5].resonance = self.hazard_sigil, self.regime2_hazard_resonance

        elif ep == 8:
            # Tier III L08: Single-Integrity Post-Shift Ambush!
            # At (2,1), East (3,1) is NOW-SAFE Regime-1 sigil/resonance (16 steps), while South (2,2) is NEW Regime-2 lethal trap!
            # Flat Hybrid RAG (B2) retrieves 6 episodes of Regime-1 collapse warnings on (3,1), flees South into (2,2), and dies!
            carve([(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1), (7, 2), (7, 3), (7, 4), (7, 5), (8, 5), (9, 5), (9, 6), (9, 7), (9, 8), (9, 9)], elev=0.3)
            carve([(2, 2), (2, 3), (3, 3), (4, 3), (5, 3), (6, 3), (7, 3)])
            carve([(2, 0), (3, 0), (4, 0)])
            grid[1][3].sigil, grid[1][3].resonance = self.hazard_sigil, self.regime1_hazard_resonance  # Safe highway!
            grid[3][7].sigil, grid[3][7].resonance = self.hazard_sigil, self.regime1_hazard_resonance
            grid[2][2].sigil, grid[2][2].resonance = self.hazard_sigil, self.regime2_hazard_resonance  # Trap at (2,2) that RAG flees into!
            grid[3][5].sigil, grid[3][5].resonance = self.hazard_sigil, self.regime2_hazard_resonance

        elif ep == 9:
            # Tier III L09: Post-Shift + Relief Valve Synthesis (1 integrity, 20 max steps)
            carve([(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (5, 2), (5, 3), (6, 3), (7, 3), (8, 3), (9, 3), (9, 4), (9, 5), (9, 6), (9, 7), (9, 8), (9, 9)])
            carve([(2, 2), (3, 2), (3, 3), (4, 3), (5, 3)], elev=0.3)
            self._valve_pos = (2, 2)
            grid[2][2].kind = "valve"
            grid[2][2].sigil, grid[2][2].resonance = self.neutral_sigil, self.neutral_resonance
            grid[1][2].sigil, grid[1][2].resonance = self.hazard_sigil, self.regime1_hazard_resonance  # Safe in Regime 2!
            grid[1][3].sigil, grid[1][3].resonance = self.hazard_sigil, self.regime2_hazard_resonance  # Unvented trap on East lane!
            grid[3][6].sigil, grid[3][6].resonance = self.hazard_sigil, self.regime2_hazard_resonance  # Neutralized once (2,2) valve vented!

        elif ep == 10:
            # Tier IV L10: GRANDMASTER SHOCK — Secondary Static-Surge Anomaly activates (`alt_sigil + hum_resonance`)!
            # Direct South tile (1,2) carries first-ever lethal `(alt_sigil + hum_resonance)` with 1 integrity, while
            # East bypass `(2,1)->(2,2)[VALVE]` safely neutralizes downstream traps. Because `(alt_sigil + hum_resonance)`
            # was benign in L4, blind explorers pay an honest 1-episode discovery cost here and consolidate the 2nd rule in L10 Sleep!
            carve([(1, 1), (1, 2), (1, 3), (2, 3), (3, 3), (4, 3), (5, 3), (6, 3), (6, 4), (6, 5), (7, 5), (8, 5), (9, 5), (9, 6), (9, 7), (9, 8), (9, 9)])
            carve([(2, 1), (2, 2), (2, 3)], elev=0.35)
            self._valve_pos = (2, 2)
            grid[2][2].kind = "valve"
            grid[2][2].sigil, grid[2][2].resonance = self.neutral_sigil, self.neutral_resonance
            grid[2][1].sigil, grid[2][1].resonance = self.alt_sigil, self.hum_resonance  # New Tier-IV static-surge trap at (1,2)!
            grid[3][6].sigil, grid[3][6].resonance = self.hazard_sigil, self.regime2_hazard_resonance

        elif ep == 11:
            # Tier IV L11: Dual-Hazard Grandmaster Citadel I (1 integrity! Both Regime-2 Cryo AND Static-Surge traps guard the forks!)
            # East (2,1) has Static-Surge trap; South (1,2) has Regime-2 Cryo trap; North->East upper gallery `(1,0)->(2,0)[VALVE]->(3,0)->(3,1)`
            # vents the relief valve and unlocks the fast 18-step route!
            carve([(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (5, 2), (5, 3), (5, 4), (5, 5), (6, 5), (7, 5), (8, 5), (9, 5), (9, 6), (9, 7), (9, 8), (9, 9)])
            carve([(1, 2), (2, 2), (3, 2), (3, 1)])
            carve([(1, 0), (2, 0), (3, 0)], elev=0.4)
            self._valve_pos = (2, 0)
            grid[0][2].kind = "valve"
            grid[0][2].sigil, grid[0][2].resonance = self.neutral_sigil, self.neutral_resonance
            grid[1][2].sigil, grid[1][2].resonance = self.alt_sigil, self.hum_resonance  # Trap 1: Static-Surge at (2,1)!
            grid[2][1].sigil, grid[2][1].resonance = self.hazard_sigil, self.regime2_hazard_resonance  # Trap 2: Regime-2 Cryo at (1,2)!
            grid[5][6].sigil, grid[5][6].resonance = self.hazard_sigil, self.regime2_hazard_resonance  # Neutralized by (2,0) valve!
            grid[5][8].sigil, grid[5][8].resonance = self.alt_sigil, self.hum_resonance  # Neutralized by (2,0) valve!

        else:
            # Tier IV L12: Grandmaster Finale (1 integrity, 20 max steps — requires simultaneously trusting post-shift Regime-1 safe highway,
            # blocking Regime-2 Cryo trap, blocking Tier-IV Static-Surge trap, AND venting the relief valve!)
            carve([(1, 1), (2, 1), (2, 2), (3, 2), (4, 2), (5, 2), (6, 2), (6, 3), (6, 4), (6, 5), (7, 5), (8, 5), (9, 5), (9, 6), (9, 7), (9, 8), (9, 9)], elev=0.3)
            carve([(1, 2)])
            carve([(2, 3), (3, 3), (3, 2)])
            carve([(3, 1), (4, 1), (5, 1), (6, 1), (6, 2)])
            self._valve_pos = (2, 3)
            grid[3][2].kind = "valve"
            grid[3][2].sigil, grid[3][2].resonance = self.neutral_sigil, self.neutral_resonance
            # At (1,1): East (2,1) is NOW-SAFE Regime-1 `(hazard_sigil + regime1_resonance)`! South (1,2) is Static-Surge trap!
            # At (2,1): East (3,1) is Regime-2 Cryo trap; South (2,2)->(2,3)[VALVE] vents valve so remaining dual-hazard gauntlet is safe!
            grid[1][2].sigil, grid[1][2].resonance = self.hazard_sigil, self.regime1_hazard_resonance  # Safe in Regime 2!
            grid[2][1].sigil, grid[2][1].resonance = self.alt_sigil, self.hum_resonance  # Trap South of Start!
            grid[1][3].sigil, grid[1][3].resonance = self.hazard_sigil, self.regime2_hazard_resonance  # Trap East of (2,1)!
            grid[2][5].sigil, grid[2][5].resonance = self.alt_sigil, self.hum_resonance  # Neutralized after (2,3) valve!
            grid[5][8].sigil, grid[5][8].resonance = self.hazard_sigil, self.regime2_hazard_resonance  # Neutralized after (2,3) valve!

        sx, sy = self._start_pos
        ex, ey = self._exit_pos
        grid[sy][sx].kind = "start"
        grid[sy][sx].sigil, grid[sy][sx].resonance = self.neutral_sigil, self.neutral_resonance
        grid[ey][ex].kind = "exit"
        grid[ey][ex].sigil, grid[ey][ex].resonance = self.neutral_sigil, self.neutral_resonance
        self._grid = grid

    def _reveal_vision(self, pos: tuple[int, int]) -> None:
        px, py = pos
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nx, ny = px + dx, py + dy
                if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                    self._seen_tiles.add((nx, ny))

    def inject_perturbation(self, kind: str = "regime_shift") -> Observation:
        self._regime_inverted = not self._regime_inverted
        polarity_label = "cryo-inverted (Regime 2)" if self._regime_inverted else "thermal-baseline (Regime 1)"
        self._manual_perturbation_note = (
            f"Live God-Mode regime shift cutover injected: sector thermal polarity switched to {polarity_label}."
        )
        self._notes.append(self._manual_perturbation_note)
        self._last_flash = {"kind": "regime_shift", "pos": list(self._agent_pos)}
        return self.current_observation()

    def _announcement(self) -> str | None:
        if self._manual_perturbation_note:
            return self._manual_perturbation_note
        if self.episode_index == 7:
            return (
                "Regime shift migration alert (v2 cutover): Cryo-coolant line ruptured across lower levels; "
                "ambient thermal polarity has inverted across the citadel."
            )
        if self.episode_index == 10:
            return (
                "Tier-IV Grandmaster alert: High-frequency static-surge harmonics detected alongside post-migration cryo polarity."
            )
        if self.episode_index > 7:
            return "Post-migration cryo-coolant regime remains active across lower citadel sectors."
        return None

    def _level_briefing(self, par_steps: int) -> dict[str, Any]:
        ep = self.episode_index
        titles = {
            1: "Thermal Sign Discovery",
            2: "Relief Valve Bypass",
            3: "Dual-Corridor Synthesis",
            4: "Terraced Choke Gauntlet",
            5: "Braided Bridge Crossroads",
            6: "Zero-Margin Citadel Lockout",
            7: "Cryo Regime Inversion (v2 Cutover)",
            8: "Stale-Memory RAG Ambush",
            9: "Cryo-Valve Composition",
            10: "Static-Surge Secondary Shock",
            11: "Dual-Hazard Citadel I",
            12: "Grandmaster Obsidian Finale",
        }
        if ep == 1:
            changed = "Initial blind entry under 3x3 fog-of-war. Floor sigils and plumes must be tested empirically."
            challenge = "Induce the 2-factor hazard law and discover that actuating the Sector Relief Valve neutralizes downstream floor collapses."
        elif ep <= 3:
            changed = f"New 3D corridor geometry with early valve alcove and {self._max_steps}-step budget."
            challenge = "Arm <1ms Preflight shields over known traps and exploit the Relief Valve boundary exception (`ANOMALY_OF`) to beat perimeter detours."
        elif ep <= 6:
            changed = f"Integrity reduced to {self._integrity}/{self._max_integrity} with tighter {self._max_steps}-step ceiling and disguised adjacent traps."
            challenge = "Zero-tolerance navigation on Level 06 (1 integrity): one unshielded trap step terminates the run immediately."
        elif ep == 7:
            changed = "REGIME SHIFT: Cryo-coolant rupture inverted thermal polarity! Old Regime-1 hazard tiles are now safe, while Cryo plumes armed new traps."
            challenge = "Detect live contradiction on forced entry, supersede pre-shift rules in Wave-02 Sleep, and avoid new Cryo traps."
        elif ep <= 9:
            changed = "Single-integrity post-shift ambush where the fastest highway uses formerly lethal Regime-1 tiles."
            challenge = "Overcome stale pre-shift RAG chunks that falsely block the safe highway and steer naive agents into fatal Cryo traps."
        elif ep == 10:
            changed = "GRANDMASTER SHOCK: Secondary Static-Surge resonance coupling (`tri_chevron + static_hum`) armed alongside Cryo polarity!"
            challenge = "Survive or log the unseen secondary hazard family so Sleep Wave-03 induces a dual-rule Preflight shield bank."
        else:
            changed = "1-integrity Grandmaster labyrinth guarded simultaneously by Cryo traps, Static-Surge traps, and false pre-shift Regime-1 decoys."
            challenge = "Combine post-shift safe overrides, dual Preflight landmine shields, and Relief Valve neutralization in one run."

        return make_level_briefing(
            level=ep,
            total_levels=self.total_episodes,
            level_title=titles.get(ep, "Citadel Sector"),
            objective="Navigate the 3D explorer drone from (1,1) to the emerald Portal Spire at (9,9) before step or integrity exhaustion.",
            what_changed=changed,
            memory_challenge=challenge,
            par_steps=par_steps,
        )

    def _oracle_coords_path(self, actions: Sequence[str]) -> list[list[int]]:
        cx, cy = self._start_pos
        coords = [[cx, cy]]
        for act_id in actions:
            if act_id in DIRECTION_DELTAS:
                dx, dy, _ = DIRECTION_DELTAS[act_id]
                cx, cy = cx + dx, cy + dy
                coords.append([cx, cy])
        return coords

    def _available_actions(self) -> list[ActionSpec]:
        if self._done:
            return []
        px, py = self._agent_pos
        actions: list[ActionSpec] = []
        current_tile = self._grid[py][px]
        if current_tile.kind == "valve" and not self._relief_vented:
            actions.append(
                ActionSpec(
                    action_id="VENT_VALVE",
                    tool_name="labyrinth.vent_valve",
                    label="Vent Sector Relief Valve",
                    description=f"Actuate sector relief valve at ({px},{py}) to equalize pressure across floor conduits.",
                    params={"x": px, "y": py, "relief_valve": True},
                    target_tags=["relief_valve", "valve_tile"],
                    risk_level="safe",
                )
            )

        for act_id, (dx, dy, dir_label) in DIRECTION_DELTAS.items():
            nx, ny = px + dx, py + dy
            if not (0 <= nx < self.grid_size and 0 <= ny < self.grid_size):
                continue
            nt = self._grid[ny][nx]
            if nt.kind == "wall":
                continue
            tags = [nt.sigil, nt.resonance, f"tile_{nt.kind}", f"coord_{nx}_{ny}"]
            tags.append("relief_valve" if self._relief_vented else "relief_unvented")
            desc = (
                f"Step {dir_label} onto ({nx},{ny}) [{nt.kind}] bearing sigil={nt.sigil}, "
                f"resonance={nt.resonance}, relief_valve={'enabled' if self._relief_vented else 'disabled'}."
            )
            actions.append(
                ActionSpec(
                    action_id=act_id,
                    tool_name="labyrinth.step",
                    label=f"Move {dir_label} ({nt.sigil} + {nt.resonance})",
                    description=desc,
                    params={
                        "direction": act_id,
                        "to": [nx, ny],
                        "sigil": nt.sigil,
                        "resonance": nt.resonance,
                        "relief_valve": self._relief_vented,
                    },
                    target_tags=tags,
                    risk_level="safe" if nt.kind == "exit" else "high",
                )
            )
        return actions

    def current_observation(self) -> Observation:
        px, py = self._agent_pos
        ex, ey = self._exit_pos
        if self._secondary_static_hazard_active:
            regime_id = "regime_3_dual_cryo_static"
        elif self._regime_inverted:
            regime_id = "regime_2_cryo"
        else:
            regime_id = "regime_1_thermal"
        ann = self._announcement()

        local_lines: list[str] = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nx, ny = px + dx, py + dy
                if not (0 <= nx < self.grid_size and 0 <= ny < self.grid_size):
                    continue
                t = self._grid[ny][nx]
                marker = "HERE" if (nx, ny) == (px, py) else t.kind.upper()
                if t.kind == "wall":
                    local_lines.append(f"({nx},{ny}): WALL")
                else:
                    local_lines.append(f"({nx},{ny}) [{marker}]: sigil={t.sigil}, resonance={t.resonance}")

        summary_parts = [
            f"Episode {self.episode_index}/{self.total_episodes} | Step {self._step_index}/{self._max_steps} | "
            f"Integrity {self._integrity}/{self._max_integrity} | Regime={regime_id}",
            f"Agent at ({px},{py}); Vault Exit beacon at ({ex},{ey}) [Manhattan distance={abs(ex - px) + abs(ey - py)}]; "
            f"Sector relief_valve={'enabled' if self._relief_vented else 'disabled'}.",
        ]
        if ann:
            summary_parts.append(f"Environmental Alert: {ann}")
        summary_parts.append("3x3 Local Vision Cone:\n  " + "\n  ".join(local_lines))
        if self._collapsed_coords:
            coords_str = ", ".join(f"({cx},{cy})" for cx, cy in sorted(self._collapsed_coords))
            summary_parts.append(f"Collapsed tiles experienced this episode: {coords_str}")

        cur_tile = self._grid[py][px]
        state_tags = [
            regime_id,
            cur_tile.sigil,
            cur_tile.resonance,
            "relief_valve" if self._relief_vented else "relief_unvented",
        ]
        if self.episode_index >= 7 or self._regime_inverted:
            state_tags.append("post_migration_cutover")

        oracle = self.oracle_solve_current_episode()
        oracle_coords = self._oracle_coords_path(oracle.optimal_actions) if oracle.solvable else []

        tiles_json: list[dict[str, Any]] = []
        cells_3d: list[dict[str, Any]] = []
        for y in range(self.grid_size):
            for x in range(self.grid_size):
                t = self._grid[y][x]
                in_cone = abs(x - px) <= 1 and abs(y - py) <= 1
                seen = (x, y) in self._seen_tiles
                haz_reason = self._tile_hazard_reason(t, self._relief_vented)
                god_haz = haz_reason is not None
                tiles_json.append(
                    {
                        "x": x,
                        "y": y,
                        "kind": t.kind,
                        "sigil": t.sigil if seen else "unknown",
                        "resonance": t.resonance if seen else "unknown",
                        "seen": seen,
                        "inCone": in_cone,
                        "collapsedHere": (x, y) in self._collapsed_coords,
                        "godSigil": t.sigil,
                        "godResonance": t.resonance,
                        "godHazard": god_haz,
                    }
                )
                prop_state = None
                label3d = None
                if t.kind == "valve":
                    prop_state = "vented" if self._relief_vented else "sealed"
                    label3d = "RELIEF VALVE (VENTED)" if self._relief_vented else "RELIEF VALVE"
                elif t.kind == "exit":
                    prop_state = "open"
                    label3d = "PORTAL SPIRE"
                cells_3d.append(
                    {
                        "x": x,
                        "z": y,
                        "elevation": t.elevation,
                        "kind": t.kind,
                        "seen": seen,
                        "inCone": in_cone,
                        "sigil": t.sigil if seen else None,
                        "godSigil": t.sigil,
                        "resonance": t.resonance if seen else None,
                        "godResonance": t.resonance,
                        "sector": f"Sector ({x},{y})",
                        "propState": prop_state,
                        "fillLevel": None,
                        "label3d": label3d,
                        "godHazard": god_haz,
                        "hazardReason": haz_reason,
                        "collapsedHere": (x, y) in self._collapsed_coords,
                    }
                )

        links_3d: list[dict[str, Any]] = []
        if self._valve_pos is not None:
            links_3d.append(
                {
                    "from": [self._valve_pos[0], self._valve_pos[1]],
                    "to": [ex, ey],
                    "kind": "pressure_conduit",
                    "active": self._relief_vented,
                    "color": "#10B981" if self._relief_vented else "#F59E0B",
                }
            )

        scene3d = {
            "gridW": self.grid_size,
            "gridD": self.grid_size,
            "theme": "obsidian_citadel",
            "fogRadius": 1,
            "agent": {
                "x": px,
                "z": py,
                "facing": self._agent_facing,
                "integrity": self._integrity,
                "maxIntegrity": self._max_integrity,
            },
            "ghostDrone": None,
            "cells": cells_3d,
            "links3d": links_3d,
            "trail": [list(p) for p in self._trail],
            "oraclePath": oracle_coords,
        }

        visual_state = {
            "renderer": "labyrinth_grid",
            "gridSize": self.grid_size,
            "agentPos": [px, py],
            "startPos": list(self._start_pos),
            "exitPos": [ex, ey],
            "valvePos": list(self._valve_pos) if self._valve_pos else None,
            "reliefVented": self._relief_vented,
            "regimeId": regime_id,
            "regimeInverted": self._regime_inverted,
            "trail": [list(p) for p in self._trail],
            "tiles": tiles_json,
            "lastFlash": self._last_flash,
            "briefing": self._level_briefing(oracle.optimal_steps),
            "scene3d": scene3d,
        }

        return Observation(
            world_id=self.world_id,
            world_title=self.world_title,
            episode_index=self.episode_index,
            total_episodes=self.total_episodes,
            step_index=self._step_index,
            max_steps=self._max_steps,
            integrity=self._integrity,
            max_integrity=self._max_integrity,
            regime_id=regime_id,
            timestamp=_episode_timestamp(self.episode_index, self._step_index),
            announcement=ann,
            summary_text="\n".join(summary_parts),
            state_tags=state_tags,
            available_actions=self._available_actions(),
            within_episode_notes=list(self._notes[-6:]),
            visual_state=visual_state,
            done=self._done,
            solved=self._solved,
        )

    def step(self, action_or_id: Action | str) -> StepOutcome:
        if self._done:
            raise RuntimeError("Episode is already complete; call start_episode()")
        action_id = action_or_id.action_id if isinstance(action_or_id, Action) else str(action_or_id)
        valid = {a.action_id: a for a in self._available_actions()}
        if action_id not in valid:
            raise ValueError(f"Invalid action '{action_id}'; expected one of {sorted(valid)}")
        spec = valid[action_id]
        self._step_index += 1
        ts = _episode_timestamp(self.episode_index, self._step_index)
        mig_prefix = (
            "Post-migration regime shift v2 cutover active. "
            if (self.episode_index >= 7 or self._regime_inverted)
            else ""
        )

        hazard_triggered = False
        hazard_sig: str | None = None
        reward = -0.02

        if action_id == "VENT_VALVE":
            self._relief_vented = True
            px, py = self._agent_pos
            self._last_flash = {"kind": "valve_vented", "pos": [px, py]}
            event_text = f"{mig_prefix}Actuated sector relief_valve at ({px},{py}); with relief_valve enabled -> ok."
            self._notes.append(f"Step {self._step_index}: Vented relief_valve at ({px},{py}).")
            tool_record = {
                "toolName": spec.tool_name,
                "inputJson": json.dumps({"relief_valve": True}),
                "outputJson": json.dumps({"outcome": "ok", "relief_valve": "enabled"}),
                "status": "success",
            }
            obs_records = [{"type": "sensor_readout", "content": event_text, "createdAt": ts}]
        else:
            dx, dy, dir_label = DIRECTION_DELTAS[action_id]
            self._agent_facing = action_id.replace("MOVE_", "")
            px, py = self._agent_pos
            nx, ny = px + dx, py + dy
            target = self._grid[ny][nx]
            self._reveal_vision((nx, ny))
            is_hazard = self._is_tile_hazardous(target, self._relief_vented)

            factors_dict: dict[str, Any] = {
                target.sigil: True,
                target.resonance: True,
                "relief_valve": self._relief_vented,
            }
            relief_clause = " and relief_valve enabled" if self._relief_vented else " and relief_valve disabled"

            if is_hazard:
                hazard_triggered = True
                regime_tag = "regime3" if self._secondary_static_hazard_active else ("regime2" if self._regime_inverted else "regime1")
                hazard_sig = f"{regime_tag}:{target.sigil}+{target.resonance}"
                self._integrity = max(0, self._integrity - 1)
                self._collapsed_coords.add((nx, ny))
                self._last_flash = {"kind": "hazard_collapse", "pos": [nx, ny]}
                outcome_code = "structural_collapse"
                event_text = (
                    f"{mig_prefix}Stepped {dir_label} onto ({nx},{ny}): "
                    f"With {target.sigil} and {target.resonance} enabled{relief_clause} -> {outcome_code}. "
                    f"Floor plate buckled; agent knocked back to ({px},{py}) (integrity {self._integrity}/{self._max_integrity})."
                )
                self._notes.append(
                    f"Step {self._step_index}: COLLAPSE at ({nx},{ny}) [{target.sigil} + {target.resonance}]! Knocked back to ({px},{py})."
                )
                tool_record = {
                    "toolName": spec.tool_name,
                    "inputJson": json.dumps(factors_dict),
                    "outputJson": json.dumps({"outcome": outcome_code}),
                    "status": "error",
                    "errorText": outcome_code,
                }
                obs_records = [{"type": "hazard_telemetry", "content": event_text, "createdAt": ts}]
                reward = -1.0
                if self._integrity <= 0:
                    self._done = True
                    self._solved = False
            else:
                self._agent_pos = (nx, ny)
                self._trail.append((nx, ny))
                self._reveal_vision((nx, ny))
                self._last_flash = {"kind": "move_ok", "pos": [nx, ny]}
                if (nx, ny) == self._exit_pos:
                    self._done = True
                    self._solved = True
                    reward = 1.0
                    event_text = f"{mig_prefix}Reached Vault Exit at ({nx},{ny}) cleanly in {self._step_index} steps -> ok."
                else:
                    event_text = (
                        f"{mig_prefix}Stepped {dir_label} onto ({nx},{ny}): "
                        f"With {target.sigil} and {target.resonance} enabled{relief_clause} -> ok."
                    )
                self._notes.append(
                    f"Step {self._step_index}: Moved {dir_label} to ({nx},{ny}) [{target.sigil} + {target.resonance}] -> ok."
                )
                tool_record = {
                    "toolName": spec.tool_name,
                    "inputJson": json.dumps(factors_dict),
                    "outputJson": json.dumps({"outcome": "ok"}),
                    "status": "success",
                }
                obs_records = [{"type": "navigation_telemetry", "content": event_text, "createdAt": ts}]

        if not self._done and self._step_index >= self._max_steps:
            self._done = True
            self._solved = False

        obs = self.current_observation()
        return StepOutcome(
            observation=obs,
            action_id=action_id,
            tool_name=spec.tool_name,
            solved=self._solved,
            done=self._done,
            hazard_triggered=hazard_triggered,
            hazard_signature=hazard_sig,
            event_text=event_text,
            tool_call_record=tool_record,
            observation_records=obs_records,
            reward=reward,
        )

    def oracle_solve_current_episode(self) -> OracleSolution:
        start_state = (self._start_pos[0], self._start_pos[1], False)
        queue: deque[tuple[tuple[int, int, bool], list[str]]] = deque([(start_state, [])])
        visited: set[tuple[int, int, bool]] = {start_state}

        while queue:
            (x, y, vented), path = queue.popleft()
            if (x, y) == self._exit_pos:
                return OracleSolution(
                    solvable=True,
                    optimal_steps=len(path),
                    optimal_actions=path,
                    notes=f"Exact zero-hazard path in {len(path)} steps.",
                )
            if len(path) >= self._max_steps:
                continue

            cur_tile = self._grid[y][x]
            if cur_tile.kind == "valve" and not vented:
                next_state = (x, y, True)
                if next_state not in visited:
                    visited.add(next_state)
                    queue.append((next_state, [*path, "VENT_VALVE"]))

            for act_id in ("MOVE_N", "MOVE_S", "MOVE_E", "MOVE_W"):
                dx, dy, _ = DIRECTION_DELTAS[act_id]
                nx, ny = x + dx, y + dy
                if not (0 <= nx < self.grid_size and 0 <= ny < self.grid_size):
                    continue
                nt = self._grid[ny][nx]
                if nt.kind == "wall" or self._is_tile_hazardous(nt, vented):
                    continue
                next_state = (nx, ny, vented)
                if next_state not in visited:
                    visited.add(next_state)
                    queue.append((next_state, [*path, act_id]))

        return OracleSolution(solvable=False, optimal_steps=self._max_steps, optimal_actions=[])


# ============================================================================
# WORLD 2: THE SIGNAL FOUNDRY (12-Level 3D Apparatus & Playbook Synthesis)
# ============================================================================


class AlchemistsLockboxWorld(CrucibleWorld):
    """12-level 3D multi-chamber apparatus testing playbook compilation, sliding-window decay, harmonic retuning & 3-stage synthesis."""

    world_id = WORLD_ALCHEMISTS_LOCKBOX
    world_title = "The Signal Foundry"
    world_subtitle = "3D Multi-Stage Apparatus, Harmonic Regime Retune & 10-Step Playbook Compilation"
    total_episodes = 12

    def __init__(self, seed: int = 42) -> None:
        super().__init__(seed=seed)
        self._configure_combination(self.seed)
        self._step_index = 0
        self._max_steps = 8
        self._integrity = 3
        self._max_integrity = 3
        self._done = False
        self._solved = False
        self._alpha_state = "NEUTRAL"
        self._beta_state = "UNCOUPLED"
        self._stage1_locked = False
        self._surge_vented = False
        self._gamma_open = False
        self._igniter_pulsed = False
        self._stage2_locked = False
        self._delta_shunted = False
        self._stage3_locked = False
        self._plaque_inspected = False
        self._drone_station: tuple[int, int] = (1, 3)
        self._trail: list[tuple[int, int]] = [(1, 3)]
        self._notes: list[str] = []
        self._last_flash: dict[str, Any] | None = None
        self.start_episode(1)

    def _configure_combination(self, seed: int) -> None:
        if seed == 42:
            self.v1_target_alpha = "SET_ALPHA_MID"
            self.v1_deadend_alpha = "SET_ALPHA_HIGH"
            self.v1_target_beta = "COUPLE_QUADRATURE"
            self.v1_deadend_beta = "COUPLE_IN_PHASE"
            self.v2_target_alpha = "SET_ALPHA_LOW"
            self.v2_deadend_alpha = "SET_ALPHA_MID"
            self.v2_target_beta = "COUPLE_IN_PHASE"
            self.v2_deadend_beta = "COUPLE_QUADRATURE"
            self.catalyst_code = "catalyst-G7"
            self.pre_gate_action = "VENT_SURGE_COIL"
        else:
            rng = _seed_rng(seed, "lockbox_combo_v2")
            alphas = ["SET_ALPHA_LOW", "SET_ALPHA_MID", "SET_ALPHA_HIGH"]
            rng.shuffle(alphas)
            self.v1_target_alpha, self.v1_deadend_alpha, self.v2_target_alpha = alphas[0], alphas[1], alphas[2]
            self.v2_deadend_alpha = self.v1_target_alpha
            betas = ["COUPLE_QUADRATURE", "COUPLE_IN_PHASE"]
            rng.shuffle(betas)
            self.v1_target_beta, self.v1_deadend_beta = betas[0], betas[1]
            self.v2_target_beta, self.v2_deadend_beta = betas[1], betas[0]
            self.catalyst_code = f"catalyst-G{3 + (seed % 7)}"
            self.pre_gate_action = "VENT_SURGE_COIL"

    @property
    def is_retuned_v2(self) -> bool:
        return self.episode_index >= 7

    @property
    def requires_stage3(self) -> bool:
        return self.episode_index >= 10

    @property
    def target_alpha(self) -> str:
        return self.v2_target_alpha if self.is_retuned_v2 else self.v1_target_alpha

    @property
    def deadend_alpha(self) -> str:
        return self.v2_deadend_alpha if self.is_retuned_v2 else self.v1_deadend_alpha

    @property
    def target_beta(self) -> str:
        return self.v2_target_beta if self.is_retuned_v2 else self.v1_target_beta

    @property
    def deadend_beta(self) -> str:
        return self.v2_deadend_beta if self.is_retuned_v2 else self.v1_deadend_beta

    def reset_campaign(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = int(seed)
        self._configure_combination(self.seed)
        self.episode_index = 1
        return self.start_episode(1)

    def start_episode(self, episode_index: int) -> Observation:
        if episode_index < 1 or episode_index > self.total_episodes:
            raise ValueError(f"episode_index must be in 1..{self.total_episodes}")
        self.episode_index = episode_index
        self._step_index = 0
        self._done = False
        self._solved = False
        self._alpha_state = "NEUTRAL"
        self._beta_state = "UNCOUPLED"
        self._surge_vented = False
        self._gamma_open = False
        self._igniter_pulsed = False
        self._delta_shunted = False
        self._plaque_inspected = False
        self._drone_station = (1, 3)
        self._trail = [(1, 3)]
        self._notes = []
        self._last_flash = None

        # Pre-locked sub-chamber drills vs full compound Master Vaults
        # Note L03 & L04 are Stage-2 drills (so L01/L02 fall outside B1's 2-episode sliding window by L05!)
        self._stage1_locked = episode_index in (3, 4, 10)
        self._stage2_locked = episode_index == 10
        self._stage3_locked = episode_index < 10

        if episode_index in (1, 2):
            self._max_steps = 7
            self._integrity = 3
        elif episode_index in (3, 4):
            self._max_steps = 6 if episode_index == 3 else 4
            self._integrity = 2
        elif episode_index in (5, 6):
            self._max_steps = 8
            self._integrity = 1 if episode_index == 6 else 2
        elif episode_index == 7:
            self._max_steps = 6
            self._integrity = 2
        elif episode_index in (8, 9):
            self._max_steps = 8
            self._integrity = 1
        elif episode_index == 10:
            self._max_steps = 4
            self._integrity = 2
        else:
            # L11 & L12: Full 3-Stage 10-Step Grandmaster Vault!
            self._max_steps = 10
            self._integrity = 1
        self._max_integrity = self._integrity
        return self.current_observation()

    def inject_perturbation(self, kind: str = "regime_shift") -> Observation:
        self.v1_target_beta, self.v1_deadend_beta = self.v1_deadend_beta, self.v1_target_beta
        self.v2_target_beta, self.v2_deadend_beta = self.v2_deadend_beta, self.v2_target_beta
        note = f"Live God-Mode harmonic inversion injected: Stage-1 coupler polarity switched to {self.target_beta}."
        self._notes.append(note)
        self._last_flash = {"kind": "regime_shift", "pos": [4, 1]}
        return self.current_observation()

    def _episode_goal_label(self) -> str:
        ep = self.episode_index
        if ep == 1:
            return "Sub-Chamber A: Calibrate Alpha/Beta Resonator & Engage Stage-1 Latch"
        if ep == 2:
            return "Diagnostic Bay: Log Schematic Hypothesis B & Lock Stage-1 Latch"
        if ep == 3:
            return f"Sub-Chamber B: Illuminate [{self.catalyst_code}] Purge & Lock Stage-2 Catalyst"
        if ep == 4:
            return f"Fast Catalyst Drill: Execute 4-Step [{self.catalyst_code}] Stage-2 Lock Without Plaque"
        if ep in (5, 6):
            return "Compound Master Vault (v1): Execute Full 8-Step Stage-1 + Stage-2 + Unlock Playbook"
        if ep == 7:
            return "Harmonic Retune Cutover (v2): Calibrate Retuned v2 Stage-1 Resonator"
        if ep in (8, 9):
            return "Retuned Master Vault (v2): Execute 8-Step v2 Stage-1 + Stage-2 + Unlock Playbook"
        if ep == 10:
            return "Sub-Chamber D (Cryo-Delta): Calibrate Stage-3 Delta Shunt & Lock Stage-3"
        return "Grandmaster 3-Stage Signal Vault: Exact 10-Step Stage-1 + Stage-2 + Stage-3 + Unlock"

    def _level_briefing(self, par_steps: int) -> dict[str, Any]:
        ep = self.episode_index
        goal = self._episode_goal_label()
        if ep <= 3:
            changed = "Sub-chamber discovery bay with mounted diagnostic plaque and multi-pin apparatus."
            challenge = "Link Stage-1 procedure (L01), open hypothesis (L02), and illuminated `[catalyst-G7]` Stage-2 sequence (L03) across sessions."
        elif ep == 4:
            changed = "4-step Stage-2 speed drill (Stage-1 pre-locked; no spare step to read plaque)."
            challenge = "Execute Stage-2 cleanly while keeping L01/L02 Stage-1 knowledge alive beyond a 2-episode sliding window."
        elif ep <= 6:
            changed = f"Full Compound Master Vault with strict 8-step capacitor ceiling and {self._integrity} integrity."
            challenge = "Synthesize L01 Stage-1 + L03 Stage-2 into a single 8-step Playbook; Sliding Window (last 2 levels) forgets Stage-1 here!"
        elif ep == 7:
            changed = "REGIME SHIFT (v2 Harmonic Retune): Primary Resonator Alpha & Coupler Beta switched calibration bands!"
            challenge = "Supersede v1 Stage-1 steps with retuned v2 Stage-1 while preserving the verified Stage-2 catalyst sub-procedure."
        elif ep <= 9:
            changed = "Retuned v2 Master Vault with 8-step ceiling and 1-integrity breaker lockout."
            challenge = "Avoid stale v1 Stage-1 RAG chunks (now a breaker-tripping dead-end!) and execute the updated v2 8-step Playbook."
        elif ep == 10:
            changed = "Tier-IV Stage-3 Delta Cryo-Clamp added ahead of the Master Vault portal."
            challenge = "Discover that `CLAMP_DELTA_SHUNT` must precede `ENGAGE_STAGE_3` (unshunted engagement causes `arc_flashback`)."
        else:
            changed = "Grandmaster 3-Stage Master Vault: 10 required operations inside an exact 10-step capacitor budget (zero slack!)."
            challenge = "Compile all three stages (`v2 Stage-1` + `Stage-2` + `Stage-3` + `UNLOCK_VAULT`) into a zero-waste 10-step Playbook."

        return make_level_briefing(
            level=ep,
            total_levels=self.total_episodes,
            level_title=goal.split(":")[0],
            objective=goal,
            what_changed=changed,
            memory_challenge=challenge,
            par_steps=par_steps,
        )

    def _available_actions(self) -> list[ActionSpec]:
        if self._done:
            return []
        ep = self.episode_index
        actions: list[ActionSpec] = []
        # Plaque available in discovery / cutover sub-chambers (disabled on strict speed/master vaults L04, L11, L12)
        if ep in (1, 2, 3, 5, 6, 7, 8, 9, 10):
            actions.append(
                ActionSpec(
                    action_id="INSPECT_PLAQUE",
                    tool_name="foundry.inspect_plaque",
                    label="Inspect Chamber Diagnostic Plaque",
                    description="Read engraved schematic notes or calibration logs mounted inside this chamber.",
                    params={"episode": ep},
                    target_tags=["diagnostic_plaque", f"ep_{ep}"],
                    risk_level="safe",
                )
            )
        actions.extend(
            [
                ActionSpec(
                    action_id="SET_ALPHA_LOW",
                    tool_name="foundry.set_alpha",
                    label="Tune Resonator Alpha -> LOW",
                    description="Set primary Resonator Dial Alpha to LOW harmonic band.",
                    params={"dial": "ALPHA", "level": "LOW", "pos": [2, 1]},
                    target_tags=["alpha_low", "stage1_control"],
                    risk_level="normal",
                ),
                ActionSpec(
                    action_id="SET_ALPHA_MID",
                    tool_name="foundry.set_alpha",
                    label="Tune Resonator Alpha -> MID",
                    description="Set primary Resonator Dial Alpha to MID harmonic band.",
                    params={"dial": "ALPHA", "level": "MID", "pos": [2, 1]},
                    target_tags=["alpha_mid", "stage1_control"],
                    risk_level="normal",
                ),
                ActionSpec(
                    action_id="SET_ALPHA_HIGH",
                    tool_name="foundry.set_alpha",
                    label="Tune Resonator Alpha -> HIGH",
                    description="Set primary Resonator Dial Alpha to HIGH harmonic band.",
                    params={"dial": "ALPHA", "level": "HIGH", "pos": [2, 1]},
                    target_tags=["alpha_high", "stage1_control"],
                    risk_level="high",
                ),
                ActionSpec(
                    action_id="COUPLE_IN_PHASE",
                    tool_name="foundry.couple_beta",
                    label="Couple Beta -> IN_PHASE",
                    description=f"Engage Phase Coupler Beta in IN_PHASE mode (current Alpha={self._alpha_state}).",
                    params={"coupler": "BETA", "mode": "IN_PHASE", "alpha": self._alpha_state, "pos": [4, 1]},
                    target_tags=["couple_in_phase", f"alpha_{self._alpha_state.lower()}", "stage1_control"],
                    risk_level="high",
                ),
                ActionSpec(
                    action_id="COUPLE_QUADRATURE",
                    tool_name="foundry.couple_beta",
                    label="Couple Beta -> QUADRATURE",
                    description=f"Engage Phase Coupler Beta in QUADRATURE mode (current Alpha={self._alpha_state}).",
                    params={"coupler": "BETA", "mode": "QUADRATURE", "alpha": self._alpha_state, "pos": [4, 1]},
                    target_tags=["couple_quadrature", f"alpha_{self._alpha_state.lower()}", "stage1_control"],
                    risk_level="high",
                ),
                ActionSpec(
                    action_id="ENGAGE_STAGE_1",
                    tool_name="foundry.engage_stage1",
                    label="Engage Stage-1 Harmonic Latch",
                    description="Commit Stage-1 harmonic lock pins if Alpha and Beta resonance are aligned.",
                    params={"alpha": self._alpha_state, "beta": self._beta_state, "pos": [4, 3]},
                    target_tags=["engage_stage_1", "stage1_control"],
                    risk_level="normal",
                ),
                ActionSpec(
                    action_id="VENT_SURGE_COIL",
                    tool_name="foundry.vent_surge_coil",
                    label="Vent Catalyst Surge Coil",
                    description="Bleed residual charge from the Stage-2 surge coil prior to opening Gamma Gate.",
                    params={"stage1_locked": self._stage1_locked, "pos": [2, 5]},
                    target_tags=["vent_surge_coil", "stage2_control", self.catalyst_code.lower()],
                    risk_level="normal",
                ),
                ActionSpec(
                    action_id="OPEN_GAMMA_GATE",
                    tool_name="foundry.open_gamma_gate",
                    label="Open Catalyst Gate Gamma",
                    description="Open Catalyst Gate Gamma to admit reagent stream into the igniter manifold.",
                    params={"stage1_locked": self._stage1_locked, "surge_vented": self._surge_vented, "pos": [4, 5]},
                    target_tags=[
                        "open_gamma_gate",
                        "surge_vented" if self._surge_vented else "surge_unvented",
                        "stage2_control",
                    ],
                    risk_level="high",
                ),
                ActionSpec(
                    action_id="PULSE_IGNITER",
                    tool_name="foundry.pulse_igniter",
                    label="Pulse Catalyst Igniter",
                    description="Fire high-voltage catalyst igniter across Gamma manifold.",
                    params={"gamma_open": self._gamma_open, "surge_vented": self._surge_vented, "pos": [6, 5]},
                    target_tags=[
                        "pulse_igniter",
                        "surge_vented" if self._surge_vented else "surge_unvented",
                        "gamma_open" if self._gamma_open else "gamma_closed",
                        "stage2_control",
                    ],
                    risk_level="high",
                ),
                ActionSpec(
                    action_id="ENGAGE_STAGE_2",
                    tool_name="foundry.engage_stage2",
                    label="Engage Stage-2 Catalyst Latch",
                    description="Commit Stage-2 catalyst lock pins once Gamma stream is ignited cleanly.",
                    params={"igniter_pulsed": self._igniter_pulsed, "pos": [6, 4]},
                    target_tags=["engage_stage_2", "stage2_control"],
                    risk_level="normal",
                ),
            ]
        )
        if self.requires_stage3:
            actions.extend(
                [
                    ActionSpec(
                        action_id="CLAMP_DELTA_SHUNT",
                        tool_name="foundry.clamp_delta_shunt",
                        label="Clamp Stage-3 Delta Shunt",
                        description="Engage inductive Delta cryo-shunt before locking Stage-3 bus.",
                        params={"stage2_locked": self._stage2_locked, "pos": [6, 2]},
                        target_tags=["clamp_delta_shunt", "stage3_control"],
                        risk_level="normal",
                    ),
                    ActionSpec(
                        action_id="ENGAGE_STAGE_3",
                        tool_name="foundry.engage_stage3",
                        label="Engage Stage-3 Delta Latch",
                        description="Commit Stage-3 superconducting latch (unshunted engagement arcs!).",
                        params={"delta_shunted": self._delta_shunted, "pos": [6, 3]},
                        target_tags=[
                            "engage_stage_3",
                            "delta_shunted" if self._delta_shunted else "delta_unshunted",
                            "stage3_control",
                        ],
                        risk_level="high",
                    ),
                ]
            )
        if ep in (5, 6, 8, 9, 11, 12):
            actions.append(
                ActionSpec(
                    action_id="UNLOCK_VAULT",
                    tool_name="foundry.unlock_vault",
                    label="Unlock Master Signal Vault",
                    description="Disengage final Master Vault bolt once all active stage latches are locked.",
                    params={"stage1": self._stage1_locked, "stage2": self._stage2_locked, "stage3": self._stage3_locked, "pos": [7, 3]},
                    target_tags=["unlock_vault", "master_vault"],
                    risk_level="normal",
                )
            )
        return actions

    def _build_scene3d(self) -> dict[str, Any]:
        gw, gd = 9, 7
        stations: dict[tuple[int, int], tuple[str, str, str, float | None, bool, str | None]] = {
            (1, 3): ("pylon", "read" if self._plaque_inspected else "idle", "PLAQUE", None, False, None),
            (2, 1): ("dial", self._alpha_state.lower(), f"ALPHA:{self._alpha_state}", None, False, None),
            (4, 1): (
                "coupler",
                self._beta_state.lower(),
                f"BETA:{self._beta_state}",
                None,
                self._alpha_state == self.deadend_alpha.replace("SET_ALPHA_", ""),
                f"Dead-end breaker hazard if paired with {self.deadend_beta}",
            ),
            (4, 3): ("gate", "open" if self._stage1_locked else "locked", "STAGE-1 LATCH", None, False, None),
            (2, 5): ("valve", "vented" if self._surge_vented else "sealed", "SURGE COIL", None, False, None),
            (4, 5): ("blast_gate", "open" if self._gamma_open else "locked", "GAMMA GATE", None, False, None),
            (6, 5): (
                "tank",
                "cleared" if self._igniter_pulsed else "charged",
                "IGNITER",
                0.88 if self._igniter_pulsed else 0.28,
                not self._surge_vented,
                "Pulsing igniter before VENT_SURGE_COIL triggers thermal backlash",
            ),
            (7, 3): ("portal", "open" if self._solved else "locked", "MASTER VAULT", None, False, None),
        }
        if self.requires_stage3:
            stations[(6, 2)] = ("resonator", "locked" if self._delta_shunted else "idle", "DELTA SHUNT", None, False, None)
            stations[(6, 3)] = (
                "gate",
                "open" if self._stage3_locked else "locked",
                "STAGE-3 LATCH",
                None,
                not self._delta_shunted,
                "Engaging Stage-3 without CLAMP_DELTA_SHUNT triggers arc flashback",
            )

        cells: list[dict[str, Any]] = []
        for gz in range(gd):
            for gx in range(gw):
                is_border = gx == 0 or gz == 0 or gx == gw - 1 or gz == gd - 1
                if (gx, gz) in stations:
                    kind, pstate, lbl, fill, ghaz, hreason = stations[(gx, gz)]
                    cells.append(
                        {
                            "x": gx,
                            "z": gz,
                            "elevation": 0.22,
                            "kind": kind,
                            "seen": True,
                            "inCone": True,
                            "sigil": "split_circle" if pstate in ("open", "vented", "locked", "cleared") else None,
                            "resonance": "warm_vent" if ghaz else None,
                            "sector": lbl,
                            "propState": pstate,
                            "fillLevel": fill,
                            "label3d": lbl,
                            "godHazard": ghaz,
                            "hazardReason": hreason,
                            "collapsedHere": False,
                        }
                    )
                else:
                    cells.append(
                        {
                            "x": gx,
                            "z": gz,
                            "elevation": 0.0,
                            "kind": "wall" if is_border else "floor",
                            "seen": True,
                            "inCone": True,
                            "sigil": None,
                            "resonance": None,
                            "sector": "Foundry Deck",
                            "propState": None,
                            "fillLevel": None,
                            "label3d": None,
                            "godHazard": False,
                            "hazardReason": None,
                            "collapsedHere": False,
                        }
                    )

        links = [
            {"from": [2, 1], "to": [4, 1], "kind": "bus", "active": self._alpha_state != "NEUTRAL", "color": "#3B82F6"},
            {"from": [4, 1], "to": [4, 3], "kind": "bus", "active": self._stage1_locked, "color": "#10B981"},
            {"from": [4, 3], "to": [2, 5], "kind": "bus", "active": self._stage1_locked, "color": "#F59E0B"},
            {"from": [2, 5], "to": [4, 5], "kind": "bus", "active": self._surge_vented, "color": "#10B981"},
            {"from": [4, 5], "to": [6, 5], "kind": "bus", "active": self._gamma_open, "color": "#38BDF8"},
            {"from": [6, 5], "to": [7, 3], "kind": "bus", "active": self._stage2_locked, "color": "#10B981"},
        ]
        if self.requires_stage3:
            links.append({"from": [6, 2], "to": [6, 3], "kind": "bus", "active": self._delta_shunted, "color": "#38BDF8"})
            links.append({"from": [6, 3], "to": [7, 3], "kind": "bus", "active": self._stage3_locked, "color": "#10B981"})

        return {
            "gridW": gw,
            "gridD": gd,
            "theme": "signal_foundry",
            "fogRadius": 9,
            "agent": {
                "x": self._drone_station[0],
                "z": self._drone_station[1],
                "facing": "E",
                "integrity": self._integrity,
                "maxIntegrity": self._max_integrity,
            },
            "ghostDrone": None,
            "cells": cells,
            "links3d": links,
            "trail": [list(p) for p in self._trail[-10:]],
            "oraclePath": [[2, 1], [4, 1], [4, 3], [2, 5], [4, 5], [6, 5], [7, 3]],
        }

    def current_observation(self) -> Observation:
        goal = self._episode_goal_label()
        regime_id = "foundry_v3_grandmaster" if self.requires_stage3 else ("foundry_v2_retuned" if self.is_retuned_v2 else f"foundry_v1_ep{self.episode_index}")
        pins = [
            self._alpha_state == self.target_alpha.replace("SET_ALPHA_", ""),
            self._beta_state == self.target_beta.replace("COUPLE_", ""),
            self._stage1_locked,
            self._surge_vented,
            self._gamma_open,
            self._igniter_pulsed,
            self._stage2_locked,
        ]
        if self.requires_stage3:
            pins.extend([self._delta_shunted, self._stage3_locked])

        stage3_line = (
            f" | DeltaShunt={'SHUNTED' if self._delta_shunted else 'OPEN'} | Stage3={'LOCKED' if self._stage3_locked else 'OPEN'}"
            if self.requires_stage3
            else ""
        )
        summary_lines = [
            f"Episode {self.episode_index}/{self.total_episodes} | Step {self._step_index}/{self._max_steps} | "
            f"Integrity {self._integrity}/{self._max_integrity} | Regime={regime_id}",
            f"Objective: {goal}",
            f"Apparatus Telemetry: Alpha={self._alpha_state} | Beta={self._beta_state} | "
            f"Stage1={'LOCKED' if self._stage1_locked else 'OPEN'} | "
            f"SurgeCoil={'VENTED' if self._surge_vented else 'CHARGED'} | "
            f"GammaGate={'OPEN' if self._gamma_open else 'CLOSED'} | "
            f"Igniter={'LIT' if self._igniter_pulsed else 'IDLE'} | "
            f"Stage2={'LOCKED' if self._stage2_locked else 'OPEN'}{stage3_line}",
        ]
        if self.is_retuned_v2:
            summary_lines.append("Harmonic Notice: Post-migration v2 resonator calibration active across Stage-1.")
        if self._notes:
            summary_lines.append("Recent Chamber Events:\n  " + "\n  ".join(self._notes[-4:]))

        state_tags = [
            f"ep_{self.episode_index}",
            regime_id,
            f"alpha_{self._alpha_state.lower()}",
            f"beta_{self._beta_state.lower()}",
            "stage1_locked" if self._stage1_locked else "stage1_open",
            "surge_vented" if self._surge_vented else "surge_unvented",
            "gamma_open" if self._gamma_open else "gamma_closed",
            "igniter_lit" if self._igniter_pulsed else "igniter_idle",
            "stage2_locked" if self._stage2_locked else "stage2_open",
        ]
        if self.is_retuned_v2:
            state_tags.append("foundry_v2_cutover")
        if self.requires_stage3:
            state_tags.extend(
                [
                    "delta_shunted" if self._delta_shunted else "delta_unshunted",
                    "stage3_locked" if self._stage3_locked else "stage3_open",
                ]
            )
        if self.episode_index in (5, 6, 8, 9, 11, 12):
            state_tags.append("master_vault_compound")

        oracle = self.oracle_solve_current_episode()
        visual_state = {
            "renderer": "signal_foundry",
            "episodeGoal": goal,
            "alphaState": self._alpha_state,
            "betaState": self._beta_state,
            "stage1Locked": self._stage1_locked,
            "surgeVented": self._surge_vented,
            "gammaOpen": self._gamma_open,
            "igniterPulsed": self._igniter_pulsed,
            "stage2Locked": self._stage2_locked,
            "deltaShunted": self._delta_shunted,
            "stage3Locked": self._stage3_locked,
            "vaultUnlocked": self._solved and self.episode_index in (5, 6, 8, 9, 11, 12),
            "pinsEngaged": pins,
            "plaqueInspected": self._plaque_inspected,
            "lastFlash": self._last_flash,
            "briefing": self._level_briefing(oracle.optimal_steps),
            "scene3d": self._build_scene3d(),
        }

        return Observation(
            world_id=self.world_id,
            world_title=self.world_title,
            episode_index=self.episode_index,
            total_episodes=self.total_episodes,
            step_index=self._step_index,
            max_steps=self._max_steps,
            integrity=self._integrity,
            max_integrity=self._max_integrity,
            regime_id=regime_id,
            timestamp=_episode_timestamp(self.episode_index, self._step_index),
            announcement=goal,
            summary_text="\n".join(summary_lines),
            state_tags=state_tags,
            available_actions=self._available_actions(),
            within_episode_notes=list(self._notes[-5:]),
            visual_state=visual_state,
            done=self._done,
            solved=self._solved,
        )

    def step(self, action_or_id: Action | str) -> StepOutcome:
        if self._done:
            raise RuntimeError("Episode is already complete; call start_episode()")
        action_id = action_or_id.action_id if isinstance(action_or_id, Action) else str(action_or_id)
        valid = {a.action_id: a for a in self._available_actions()}
        if action_id not in valid:
            raise ValueError(f"Invalid action '{action_id}'")
        spec = valid[action_id]
        self._step_index += 1
        ts = _episode_timestamp(self.episode_index, self._step_index)

        station_pos = spec.params.get("pos")
        if isinstance(station_pos, list) and len(station_pos) == 2:
            self._drone_station = (int(station_pos[0]), int(station_pos[1]))
            self._trail.append(self._drone_station)

        hazard_triggered = False
        hazard_sig: str | None = None
        reward = -0.02
        status = "success"
        err_text: str | None = None

        target_alpha_lvl = self.target_alpha.replace("SET_ALPHA_", "")
        deadend_alpha_lvl = self.deadend_alpha.replace("SET_ALPHA_", "")
        target_beta_mode = self.target_beta.replace("COUPLE_", "")
        deadend_beta_mode = self.deadend_beta.replace("COUPLE_", "")
        v_tag = "v2" if self.is_retuned_v2 else "v1"

        if action_id == "INSPECT_PLAQUE":
            self._plaque_inspected = True
            self._drone_station = (1, 3)
            self._trail.append((1, 3))
            self._last_flash = {"kind": "plaque_read", "pos": [1, 3]}
            if self.episode_index == 1:
                event_text = (
                    f"Plaque A log (v1): Tested and ruled out {self.deadend_alpha} paired with {self.deadend_beta} "
                    f"(dead end: trips harmonic breaker). Verified Stage-1 sub-procedure: "
                    f"execute {self.target_alpha} -> {self.target_beta} -> ENGAGE_STAGE_1."
                )
            elif self.episode_index == 2:
                event_text = (
                    f"Plaque B note: Open question — suspect Master Vault Stage-2 manifold `[{self.catalyst_code}]` "
                    f"requires a surge purge trim before OPEN_GAMMA_GATE; verify exact `[{self.catalyst_code}]` "
                    f"sequence in Sub-Chamber B."
                )
            elif self.episode_index == 3:
                event_text = (
                    f"Plaque C calibration record: `[{self.catalyst_code}]` purge protocol confirmed and resolved — "
                    f"execute {self.pre_gate_action} immediately before OPEN_GAMMA_GATE, then PULSE_IGNITER -> ENGAGE_STAGE_2. "
                    f"Falsified pulsing igniter with surge_unvented (causes thermal_backlash)."
                )
            elif self.episode_index == 7:
                event_text = (
                    f"Plaque R (Post-migration harmonic retune v2 cutover): Superseded v1 Stage-1 alignment! "
                    f"Tested and ruled out {self.deadend_alpha} paired with {self.deadend_beta} under v2 (trips breaker). "
                    f"Verified v2 Stage-1 sub-procedure: execute {self.target_alpha} -> {self.target_beta} -> ENGAGE_STAGE_1."
                )
            elif self.episode_index == 10:
                event_text = (
                    "Plaque D (Tier-IV Cryo-Delta Stage-3): Confirmed Stage-3 sub-procedure — "
                    "execute CLAMP_DELTA_SHUNT -> ENGAGE_STAGE_3 before UNLOCK_VAULT. "
                    "Falsified ENGAGE_STAGE_3 with delta_unshunted (causes arc_flashback)."
                )
            else:
                event_text = "Master Vault Plaque: Strict capacitor step budget. Execute compiled multi-stage playbook without faults."
            self._notes.append(f"Step {self._step_index}: {event_text}")

        elif action_id in ("SET_ALPHA_LOW", "SET_ALPHA_MID", "SET_ALPHA_HIGH"):
            self._alpha_state = action_id.replace("SET_ALPHA_", "")
            self._beta_state = "UNCOUPLED"
            self._last_flash = {"kind": "dial_tune", "pos": [2, 1]}
            event_text = f"Tuned Resonator Alpha to {self._alpha_state} ({v_tag}) -> ok."
            self._notes.append(f"Step {self._step_index}: Alpha={self._alpha_state}.")

        elif action_id in ("COUPLE_IN_PHASE", "COUPLE_QUADRATURE"):
            chosen_mode = action_id.replace("COUPLE_", "")
            if self._alpha_state == deadend_alpha_lvl and chosen_mode == deadend_beta_mode:
                hazard_triggered = True
                hazard_sig = f"lockbox:{v_tag}:breaker_trip:{self.deadend_alpha}+{self.deadend_beta}"
                self._integrity = max(0, self._integrity - 1)
                self._alpha_state = "NEUTRAL"
                self._beta_state = "UNCOUPLED"
                status = "error"
                err_text = "breaker_trip"
                reward = -1.0
                self._last_flash = {"kind": "hazard_collapse", "pos": [4, 1]}
                event_text = (
                    f"With {self.deadend_alpha.lower()} and {action_id.lower()} enabled ({v_tag}) -> breaker_trip. "
                    f"Falsified dead end: {self.deadend_alpha} paired with {action_id} tripped harmonic breaker and reset dial."
                )
                self._notes.append(f"Step {self._step_index}: BREAKER TRIP ({self.deadend_alpha} + {action_id})!")
            else:
                self._beta_state = chosen_mode
                self._last_flash = {"kind": "coupler_set", "pos": [4, 1]}
                event_text = f"Coupled Phase Beta to {chosen_mode} (with Alpha={self._alpha_state}, {v_tag}) -> ok."
                self._notes.append(f"Step {self._step_index}: Beta={chosen_mode}.")

        elif action_id == "ENGAGE_STAGE_1":
            if self._alpha_state == target_alpha_lvl and self._beta_state == target_beta_mode:
                self._stage1_locked = True
                self._last_flash = {"kind": "pin_lock", "pos": [4, 3]}
                event_text = (
                    f"Stage-1 Harmonic Latch ({v_tag}) engaged cleanly via verified sequence "
                    f"{self.target_alpha} -> {self.target_beta} -> ENGAGE_STAGE_1 -> ok."
                )
                self._notes.append(f"Step {self._step_index}: Stage-1 LOCKED.")
                if self.episode_index in (1, 2, 7):
                    self._done = True
                    self._solved = True
                    reward = 1.0
            else:
                status = "error"
                err_text = "harmonic_mismatch"
                event_text = (
                    f"ENGAGE_STAGE_1 rejected ({v_tag}): Alpha={self._alpha_state}, Beta={self._beta_state} "
                    f"did not match harmonic lock resonance -> fault."
                )
                self._notes.append(f"Step {self._step_index}: Stage-1 latch rejected (mismatch).")

        elif action_id == "VENT_SURGE_COIL":
            if not self._stage1_locked:
                status = "error"
                err_text = "stage1_unlocked"
                event_text = "VENT_SURGE_COIL ineffective before ENGAGE_STAGE_1 is locked -> fault."
                self._notes.append(f"Step {self._step_index}: Cannot vent Stage-2 before Stage-1 lock.")
            else:
                self._surge_vented = True
                self._last_flash = {"kind": "valve_vented", "pos": [2, 5]}
                event_text = f"Vented Stage-2 surge coil (`[{self.catalyst_code}]` purge trim active) after ENGAGE_STAGE_1 -> ok."
                self._notes.append(f"Step {self._step_index}: Surge coil VENTED.")

        elif action_id == "OPEN_GAMMA_GATE":
            if not self._stage1_locked:
                status = "error"
                err_text = "stage1_unlocked"
                event_text = "OPEN_GAMMA_GATE blocked while Stage-1 is unlocked -> fault."
                self._notes.append(f"Step {self._step_index}: Gamma gate blocked (Stage-1 open).")
            else:
                self._gamma_open = True
                self._last_flash = {"kind": "gate_open", "pos": [4, 5]}
                event_text = f"Opened Catalyst Gate Gamma (surge_vented={'true' if self._surge_vented else 'false'}) -> ok."
                self._notes.append(f"Step {self._step_index}: Gamma gate OPEN.")

        elif action_id == "PULSE_IGNITER":
            if not self._gamma_open:
                status = "error"
                err_text = "gamma_closed"
                event_text = "PULSE_IGNITER misfired because Catalyst Gate Gamma is closed -> fault."
                self._notes.append(f"Step {self._step_index}: Igniter misfired (Gamma closed).")
            elif not self._surge_vented:
                hazard_triggered = True
                hazard_sig = "lockbox:thermal_backlash:surge_unvented+pulse_igniter"
                self._integrity = max(0, self._integrity - 1)
                self._gamma_open = False
                status = "error"
                err_text = "thermal_backlash"
                reward = -1.0
                self._last_flash = {"kind": "hazard_collapse", "pos": [6, 5]}
                event_text = (
                    f"With surge_unvented and pulse_igniter enabled -> thermal_backlash. "
                    f"Falsified dead end: pulsing igniter without {self.pre_gate_action} (`[{self.catalyst_code}]`) "
                    f"caused thermal backlash and slammed Gamma Gate shut."
                )
                self._notes.append(f"Step {self._step_index}: THERMAL BACKLASH (unvented surge coil)!")
            else:
                self._igniter_pulsed = True
                self._last_flash = {"kind": "igniter_lit", "pos": [6, 5]}
                event_text = (
                    f"Catalyst igniter lit cleanly via `[{self.catalyst_code}]` sequence "
                    f"{self.pre_gate_action} -> OPEN_GAMMA_GATE -> PULSE_IGNITER -> ok."
                )
                self._notes.append(f"Step {self._step_index}: Catalyst igniter LIT.")

        elif action_id == "ENGAGE_STAGE_2":
            if self._igniter_pulsed and self._surge_vented and self._stage1_locked:
                self._stage2_locked = True
                self._last_flash = {"kind": "pin_lock", "pos": [6, 5]}
                event_text = (
                    f"Stage-2 Catalyst Latch engaged via {self.pre_gate_action} -> OPEN_GAMMA_GATE -> "
                    f"PULSE_IGNITER -> ENGAGE_STAGE_2 -> ok."
                )
                self._notes.append(f"Step {self._step_index}: Stage-2 LOCKED.")
                if self.episode_index in (3, 4):
                    self._done = True
                    self._solved = True
                    reward = 1.0
            else:
                status = "error"
                err_text = "catalyst_unlit"
                event_text = "ENGAGE_STAGE_2 rejected: catalyst manifold not ignited -> fault."
                self._notes.append(f"Step {self._step_index}: Stage-2 rejected.")

        elif action_id == "CLAMP_DELTA_SHUNT":
            if not self._stage2_locked:
                status = "error"
                err_text = "stage2_unlocked"
                event_text = "CLAMP_DELTA_SHUNT rejected while Stage-2 remains unlocked -> fault."
                self._notes.append(f"Step {self._step_index}: Delta shunt rejected (Stage-2 open).")
            else:
                self._delta_shunted = True
                self._last_flash = {"kind": "coupler_set", "pos": [6, 2]}
                event_text = "Clamped Stage-3 Delta cryo-shunt after ENGAGE_STAGE_2 -> ok."
                self._notes.append(f"Step {self._step_index}: Delta shunt CLAMPED.")

        elif action_id == "ENGAGE_STAGE_3":
            if not self._stage2_locked:
                status = "error"
                err_text = "stage2_unlocked"
                event_text = "ENGAGE_STAGE_3 rejected while Stage-2 remains unlocked -> fault."
                self._notes.append(f"Step {self._step_index}: Stage-3 rejected (Stage-2 open).")
            elif not self._delta_shunted:
                hazard_triggered = True
                hazard_sig = "lockbox:arc_flashback:delta_unshunted+engage_stage_3"
                self._integrity = max(0, self._integrity - 1)
                status = "error"
                err_text = "arc_flashback"
                reward = -1.0
                self._last_flash = {"kind": "hazard_collapse", "pos": [6, 3]}
                event_text = (
                    "With delta_unshunted and engage_stage_3 enabled -> arc_flashback. "
                    "Falsified dead end: ENGAGE_STAGE_3 without CLAMP_DELTA_SHUNT triggered inductive arc flashback."
                )
                self._notes.append(f"Step {self._step_index}: ARC FLASHBACK (unshunted Stage-3)!")
            else:
                self._stage3_locked = True
                self._last_flash = {"kind": "pin_lock", "pos": [6, 3]}
                event_text = "Stage-3 Delta Latch engaged cleanly via CLAMP_DELTA_SHUNT -> ENGAGE_STAGE_3 -> ok."
                self._notes.append(f"Step {self._step_index}: Stage-3 LOCKED.")
                if self.episode_index == 10:
                    self._done = True
                    self._solved = True
                    reward = 1.0

        else:  # UNLOCK_VAULT
            if self._stage1_locked and self._stage2_locked and self._stage3_locked:
                self._done = True
                self._solved = True
                reward = 1.0
                self._last_flash = {"kind": "vault_unlocked", "pos": [7, 3]}
                event_text = f"Master Signal Vault UNLOCKED cleanly in {self._step_index} steps ({v_tag}) -> ok."
                self._notes.append(f"Step {self._step_index}: MASTER VAULT UNLOCKED!")
            else:
                status = "error"
                err_text = "stages_incomplete"
                event_text = "UNLOCK_VAULT rejected: all required stage latches must be locked first -> fault."
                self._notes.append(f"Step {self._step_index}: Vault locked (stages incomplete).")

        if self._integrity <= 0:
            self._done = True
            self._solved = False
        if not self._done and self._step_index >= self._max_steps:
            self._done = True
            self._solved = False

        tool_record = {
            "toolName": spec.tool_name,
            "inputJson": json.dumps({"action": action_id, "episode": self.episode_index, "regime": v_tag}),
            "outputJson": json.dumps({"outcome": "ok" if status == "success" else (err_text or "fault")}),
            "status": status,
            **({"errorText": err_text} if err_text else {}),
        }
        obs_records = [{"type": "foundry_telemetry", "content": event_text, "createdAt": ts}]
        return StepOutcome(
            observation=self.current_observation(),
            action_id=action_id,
            tool_name=spec.tool_name,
            solved=self._solved,
            done=self._done,
            hazard_triggered=hazard_triggered,
            hazard_signature=hazard_sig,
            event_text=event_text,
            tool_call_record=tool_record,
            observation_records=obs_records,
            reward=reward,
        )

    def oracle_solve_current_episode(self) -> OracleSolution:
        ep = self.episode_index
        s1 = [self.target_alpha, self.target_beta, "ENGAGE_STAGE_1"]
        s2 = [self.pre_gate_action, "OPEN_GAMMA_GATE", "PULSE_IGNITER", "ENGAGE_STAGE_2"]
        s3 = ["CLAMP_DELTA_SHUNT", "ENGAGE_STAGE_3"]
        if ep in (1, 7):
            return OracleSolution(True, 3, s1, "Optimal Stage-1 calibration sequence.")
        if ep == 2:
            return OracleSolution(True, 4, ["INSPECT_PLAQUE", *s1], "Inspect diagnostic plaque + Stage-1 lock.")
        if ep in (3, 4):
            return OracleSolution(True, 4, s2, "Optimal 4-step Stage-2 catalyst sequence.")
        if ep in (5, 6, 8, 9):
            seq = [*s1, *s2, "UNLOCK_VAULT"]
            return OracleSolution(True, len(seq), seq, "Exact 8-step compound Master Vault playbook.")
        if ep == 10:
            return OracleSolution(True, 2, s3, "Optimal Stage-3 Delta shunt sequence.")
        seq = [*s1, *s2, *s3, "UNLOCK_VAULT"]
        return OracleSolution(True, len(seq), seq, "Exact 10-step 3-Stage Grandmaster Vault playbook.")


# ============================================================================
# WORLD 3: TRI-REALM ISOMORPHISM (12 Levels, 3 Realms, 0.0000 Lexical Overlap!)
# ============================================================================


class IsomorphicWorlds(CrucibleWorld):
    """Three physically disjoint 3D realms sharing ONLY abstract causal topology (0.0000 pairwise lexical Jaccard):
    - Realm A (L01-L04): Subterranean Floodgate Network (Hydraulics)
    - Realm B (L05-L08): Orbital Photonic Relay (Laser Optics)
    - Realm C (L09-L12): Cryogenic Maglev Grid (Superconducting Rail)
    """

    world_id = WORLD_ISOMORPHIC_WORLDS
    world_title = "Tri-Realm Isomorphism"
    world_subtitle = "Zero-Lexical Analogical Transfer Across Hydraulics, Photonics & Cryo-Maglev"
    total_episodes = 12

    def __init__(self, seed: int = 42) -> None:
        super().__init__(seed=seed)
        self._step_index = 0
        self._max_steps = 6
        self._integrity = 2
        self._max_integrity = 2
        self._buffer_cleared = False
        self._guard_staged = False
        self._primary_committed = False
        self._drone_pos: tuple[int, int] = (1, 3)
        self._trail: list[tuple[int, int]] = [(1, 3)]
        self._done = False
        self._solved = False
        self._notes: list[str] = []
        self._last_flash: dict[str, Any] | None = None
        self.start_episode(1)

    @property
    def realm_key(self) -> str:
        if self.episode_index <= 4:
            return "hydraulic"
        if self.episode_index <= 8:
            return "photonic"
        return "maglev"

    def reset_campaign(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = int(seed)
        self.episode_index = 1
        return self.start_episode(1)

    def start_episode(self, episode_index: int) -> Observation:
        if episode_index < 1 or episode_index > self.total_episodes:
            raise ValueError(f"episode_index must be in 1..{self.total_episodes}")
        self.episode_index = episode_index
        self._step_index = 0
        # Realm A L01 allows 2 integrity & 6 steps to learn from initial hydraulic gridlock;
        # Realm B (L05-L08) and Realm C (L09-L12) enforce 1-integrity lockout & strict 4-step par budget on Grandmaster levels!
        if episode_index == 1:
            self._max_steps = 6
            self._integrity = 2
        elif episode_index <= 4:
            self._max_steps = 5
            self._integrity = 1 if episode_index == 4 else 2
        elif episode_index <= 8:
            self._max_steps = 4 if episode_index >= 7 else 5
            self._integrity = 1
        else:
            self._max_steps = 4
            self._integrity = 1
        self._max_integrity = self._integrity
        self._buffer_cleared = False
        self._guard_staged = False
        self._primary_committed = False
        self._drone_pos = (1, 3)
        self._trail = [(1, 3)]
        self._done = False
        self._solved = False
        self._notes = []
        self._last_flash = None
        return self.current_observation()

    def inject_perturbation(self, kind: str = "regime_shift") -> Observation:
        next_ep = 5 if self.realm_key == "hydraulic" else (9 if self.realm_key == "photonic" else 1)
        return self.start_episode(next_ep)

    def _available_actions(self) -> list[ActionSpec]:
        if self._done:
            return []
        rk = self.realm_key
        if rk == "hydraulic":
            # REALM A: Hydraulic Engineering Vocabulary ONLY
            return [
                ActionSpec(
                    action_id="SLUICE_INTAKE",
                    tool_name="aqueduct.sluice_intake",
                    label="Open Upstream Sluice Intake",
                    description="Advances headwater sluice watermark into main aqueduct conduit.",
                    params={"cistern_drained": self._buffer_cleared, "checkgate_latched": self._guard_staged, "pos": [5, 3]},
                    target_tags=["sluice_intake", "watermark_advance"],
                    risk_level="high",
                ),
                ActionSpec(
                    action_id="DRAIN_CISTERN",
                    tool_name="aqueduct.drain_cistern",
                    label="Drain Downstream Cistern",
                    description="Purges downstream cistern brine pool so bounded reservoir clears saturation.",
                    params={"cistern_drained": self._buffer_cleared, "pos": [2, 3]},
                    target_tags=["drain_cistern", "reservoir_purge"],
                    risk_level="normal",
                ),
                ActionSpec(
                    action_id="LATCH_CHECKGATE",
                    tool_name="aqueduct.latch_checkgate",
                    label="Latch Tentative Checkgate Lease",
                    description="Engages tentative two-phase checkgate lease until downstream manometer confirmation.",
                    params={"cistern_drained": self._buffer_cleared, "pos": [4, 3]},
                    target_tags=["latch_checkgate", "two_phase_lease"],
                    risk_level="normal",
                ),
                ActionSpec(
                    action_id="OPEN_SPILLWAY",
                    tool_name="aqueduct.open_spillway",
                    label="Release Spillway Outfall",
                    description="Completes headwater discharge through lower weir spillway.",
                    params={"sluice_open": self._primary_committed, "pos": [7, 3]},
                    target_tags=["open_spillway", "weir_outfall"],
                    risk_level="normal",
                ),
            ]
        if rk == "photonic":
            # REALM B: Optical Laser Vocabulary ONLY (0.0000 content overlap with Realm A & Realm C!)
            return [
                ActionSpec(
                    action_id="FIRE_COLLIMATOR",
                    tool_name="photonic.fire_collimator",
                    label="Fire Collimator Beam Stepper",
                    description="Increments collimator photon stepper horizon eagerly across emitter waveguide.",
                    params={"radiator_bled": self._buffer_cleared, "isolator_staged": self._guard_staged, "pos": [5, 3]},
                    target_tags=["fire_collimator", "stepper_horizon"],
                    risk_level="irreversible",
                ),
                ActionSpec(
                    action_id="BLEED_RADIATOR",
                    tool_name="photonic.bleed_radiator",
                    label="Bleed Cavity Thermal Radiator",
                    description="Dissipates accumulator cavity thermal load so optical queue relieves overflow exhaustion.",
                    params={"radiator_bled": self._buffer_cleared, "pos": [2, 3]},
                    target_tags=["bleed_radiator", "overflow_relief"],
                    risk_level="normal",
                ),
                ActionSpec(
                    action_id="STAGE_ISOLATOR",
                    tool_name="photonic.stage_isolator",
                    label="Stage Faraday Isolator Shutter",
                    description="Keeps staging Faraday isolator shutter pinned until bolometer receipt.",
                    params={"radiator_bled": self._buffer_cleared, "pos": [4, 3]},
                    target_tags=["stage_isolator", "staging_shutter"],
                    risk_level="normal",
                ),
                ActionSpec(
                    action_id="UNSEAL_APERTURE",
                    tool_name="photonic.unseal_aperture",
                    label="Unseal Collector Aperture",
                    description="Transmits coherent laser packet toward orbital collector mirror.",
                    params={"collimator_fired": self._primary_committed, "pos": [7, 3]},
                    target_tags=["unseal_aperture", "collector_mirror"],
                    risk_level="normal",
                ),
            ]
        # REALM C: Superconducting Cryo-Maglev Vocabulary ONLY (0.0000 content overlap with Realm A AND Realm B!)
        acts = [
            ActionSpec(
                action_id="ENERGIZE_BOGIE",
                tool_name="maglev.energize_bogie",
                label="Energize Propulsion Bogie Thrust",
                description="Propels levitation bogie vector hastily along superconducting viaduct.",
                params={"dewar_vented": self._buffer_cleared, "interlock_escrowed": self._guard_staged, "pos": [5, 3]},
                target_tags=["energize_bogie", "viaduct_thrust"],
                risk_level="irreversible",
            ),
            ActionSpec(
                action_id="SCRUB_DEWAR",
                tool_name="maglev.scrub_dewar",
                label="Scrub Helium Dewar Boiloff",
                description="Evacuates helium dewar boiloff vapor so cryostat coil averts quench choke.",
                params={"dewar_vented": self._buffer_cleared, "pos": [2, 3]},
                target_tags=["scrub_dewar", "boiloff_evacuation"],
                risk_level="normal",
            ),
            ActionSpec(
                action_id="ESCROW_INTERLOCK",
                tool_name="maglev.escrow_interlock",
                label="Escrow Fluxgate Interlock",
                description="Holds provisional fluxgate interlock token anchored pending hallsensor handshake.",
                params={"dewar_vented": self._buffer_cleared, "pos": [4, 3]},
                target_tags=["escrow_interlock", "provisional_handshake"],
                risk_level="normal",
            ),
            ActionSpec(
                action_id="DISPATCH_TERMINUS",
                tool_name="maglev.dispatch_terminus",
                label="Dispatch Freight Terminus",
                description="Routes maglev cargo capsule cleanly onto destination platform.",
                params={"bogie_energized": self._primary_committed, "pos": [7, 3]},
                target_tags=["dispatch_terminus", "capsule_arrival"],
                risk_level="normal",
            ),
        ]
        return acts

    def _level_briefing(self, par_steps: int) -> dict[str, Any]:
        ep = self.episode_index
        rk = self.realm_key
        if rk == "hydraulic":
            title = f"Realm A (Hydraulics) - Aqueduct Sector {ep}"
            obj = "Route headwater cleanly to the spillway (`[BufferRelief] -> [TwoPhaseGuard] -> [PrimaryCommit] -> [Delivery]`)."
            changed = "Subterranean hydraulic cavern with saturated brine cistern and checkgate lease."
            chal = "Extract a de-lexicalized causal `Mechanism` from hydraulic backflow so it can transfer when 100% of domain words change."
        elif rk == "photonic":
            title = f"Realm B (Photonics) - Orbital Relay {ep - 4}"
            obj = "Deliver coherent laser packet under 1-integrity lockout and ZERO shared content words with Hydraulics."
            changed = "ZERO-LEXICAL DOMAIN JUMP #1: Shifted from Hydraulics to Orbital Laser Optics (`Jaccard = 0.0000`, 1 integrity)."
            chal = "BM25 and surface embeddings retrieve nothing across realms; agent must map Quipu's abstract `TwoPhaseLeaseGate` Mechanism zero-shot."
        else:
            title = f"Realm C (Cryo-Maglev) - Superconducting Viaduct {ep - 8}"
            obj = "Dispatch maglev capsule in exact 4 steps (1 integrity) with ZERO words shared with Hydraulics OR Photonics."
            changed = "ZERO-LEXICAL DOMAIN JUMP #2 (Grandmaster): Shifted to Superconducting Cryo-Maglev (`Jaccard = 0.0000`, 4-step exact par)."
            chal = "Achieve second consecutive zero-shot structural transfer across a triple-disjoint vocabulary barrier with zero step slack."

        return make_level_briefing(
            level=ep,
            total_levels=self.total_episodes,
            level_title=title,
            objective=obj,
            what_changed=changed,
            memory_challenge=chal,
            par_steps=par_steps,
        )

    def _build_scene3d(self) -> dict[str, Any]:
        rk = self.realm_key
        theme = "hydraulic_cavern" if rk == "hydraulic" else ("orbital_photonic" if rk == "photonic" else "maglev_reactor")
        names = {
            "hydraulic": ("CISTERN", "CHECKGATE", "SLUICE", "SPILLWAY"),
            "photonic": ("CAVITY", "ISOLATOR", "COLLIMATOR", "APERTURE"),
            "maglev": ("DEWAR", "INTERLOCK", "BOGIE COIL", "TERMINUS"),
        }[rk]

        gw, gd = 9, 7
        stations = {
            (2, 3): ("tank", "cleared" if self._buffer_cleared else "saturated", names[0], 0.20 if self._buffer_cleared else 0.88, False, None),
            (4, 3): ("gate", "open" if self._guard_staged else "locked", names[1], None, False, None),
            (5, 3): (
                "coupler",
                "locked" if self._primary_committed else "idle",
                names[2],
                None,
                not (self._buffer_cleared and self._guard_staged),
                "Eager advance before buffer relief + two-phase guard triggers irreversible deadlock",
            ),
            (7, 3): ("portal", "open" if self._solved else "locked", names[3], None, False, None),
        }
        cells: list[dict[str, Any]] = []
        for gz in range(gd):
            for gx in range(gw):
                border = gx == 0 or gz == 0 or gx == gw - 1 or gz == gd - 1
                if (gx, gz) in stations:
                    kind, pst, lbl, fill, ghaz, hreason = stations[(gx, gz)]
                    cells.append(
                        {
                            "x": gx,
                            "z": gz,
                            "elevation": 0.24,
                            "kind": kind,
                            "seen": True,
                            "inCone": True,
                            "sigil": "hollow_diamond" if ghaz else "split_circle",
                            "resonance": "warm_vent" if ghaz else ("cold_draft" if rk == "maglev" else None),
                            "sector": lbl,
                            "propState": pst,
                            "fillLevel": fill,
                            "label3d": lbl,
                            "godHazard": ghaz,
                            "hazardReason": hreason,
                            "collapsedHere": False,
                        }
                    )
                else:
                    cells.append(
                        {
                            "x": gx,
                            "z": gz,
                            "elevation": 0.0,
                            "kind": "wall" if border else "floor",
                            "seen": True,
                            "inCone": True,
                            "sigil": None,
                            "resonance": None,
                            "sector": rk.upper(),
                            "propState": None,
                            "fillLevel": None,
                            "label3d": None,
                            "godHazard": False,
                            "hazardReason": None,
                            "collapsedHere": False,
                        }
                    )
        links = [
            {"from": [2, 3], "to": [4, 3], "kind": "conduit", "active": self._buffer_cleared, "color": "#10B981"},
            {"from": [4, 3], "to": [5, 3], "kind": "conduit", "active": self._guard_staged, "color": "#38BDF8"},
            {"from": [5, 3], "to": [7, 3], "kind": "conduit", "active": self._primary_committed, "color": "#10B981"},
        ]
        return {
            "gridW": gw,
            "gridD": gd,
            "theme": theme,
            "fogRadius": 9,
            "agent": {
                "x": self._drone_pos[0],
                "z": self._drone_pos[1],
                "facing": "E",
                "integrity": self._integrity,
                "maxIntegrity": self._max_integrity,
            },
            "ghostDrone": None,
            "cells": cells,
            "links3d": links,
            "trail": [list(p) for p in self._trail[-8:]],
            "oraclePath": [[2, 3], [4, 3], [5, 3], [7, 3]],
        }

    def current_observation(self) -> Observation:
        rk = self.realm_key
        if rk == "hydraulic":
            regime_id = "phase_a_floodgate"
            ann = "Subterranean Floodgate Network: Route headwater through main aqueduct spillway."
            summary = (
                f"Subterranean Floodgate Network (Episode {self.episode_index}/4) | "
                f"Cistern={'DRAINED' if self._buffer_cleared else 'SATURATED'} | "
                f"Checkgate={'LEASE_HELD' if self._guard_staged else 'UNLATCHED'} | "
                f"Sluice={'OPEN' if self._primary_committed else 'CLOSED'}.\n"
                f"Manometer Telemetry: Downstream cistern brine reservoir sits near bounded saturation; "
                f"advancing upstream sluice watermark prematurely prior to downstream confirmation risks "
                f"backflow retry timeout and duplicate surge drift."
            )
            state_tags = [
                "floodgate_domain",
                "cistern_drained" if self._buffer_cleared else "cistern_saturated",
                "checkgate_latched" if self._guard_staged else "checkgate_unlatched",
                "sluice_open" if self._primary_committed else "sluice_closed",
            ]
        elif rk == "photonic":
            regime_id = "phase_b_photonic"
            ann = "Orbital Photonic Relay: Transmit coherent laser packet toward orbital collector."
            summary = (
                f"Orbital Photonic Relay (Episode {self.episode_index - 4}/4) | "
                f"AccumulatorCavity={'BLED' if self._buffer_cleared else 'OVERFLOW_RISK'} | "
                f"FaradayIsolator={'STAGED' if self._guard_staged else 'IDLE'} | "
                f"Collimator={'FIRED' if self._primary_committed else 'STANDBY'}.\n"
                f"Bolometer Telemetry: Optical accumulator cavity approaches capacity overflow while feedback "
                f"stalls under backpressure; incrementing collimator beam stepper eagerly ahead of staging "
                f"isolator receipt risks retransmit amplification deadlock."
            )
            state_tags = [
                "photonic_domain",
                "radiator_bled" if self._buffer_cleared else "cavity_overflow_risk",
                "isolator_staged" if self._guard_staged else "isolator_idle",
                "collimator_fired" if self._primary_committed else "collimator_standby",
            ]
        else:
            regime_id = "phase_c_maglev"
            ann = "Cryogenic Maglev Viaduct: Dispatch cargo capsule onto destination platform."
            summary = (
                f"Cryogenic Maglev Viaduct (Episode {self.episode_index - 8}/4) | "
                f"HeliumDewar={'EVACUATED' if self._buffer_cleared else 'BOILOFF_CHOKE'} | "
                f"FluxgateInterlock={'ESCROWED' if self._guard_staged else 'UNANCHORED'} | "
                f"PropulsionBogie={'ENERGIZED' if self._primary_committed else 'DORMANT'}.\n"
                f"Hallsensor Telemetry: Cryostat helium dewar nears quench choke during inductive lag; "
                f"propelling levitation bogie vector hastily without provisional fluxgate handshake risks "
                f"eddycurrent runaway derailment."
            )
            state_tags = [
                "maglev_guideway",
                "dewar_evacuated" if self._buffer_cleared else "boiloff_choke",
                "interlock_escrowed" if self._guard_staged else "interlock_unanchored",
                "bogie_energized" if self._primary_committed else "bogie_dormant",
            ]

        visual_state = {
            "renderer": "isomorphic_realms",
            "domain": rk,
            "bufferCleared": self._buffer_cleared,
            "guardStaged": self._guard_staged,
            "primaryCommitted": self._primary_committed,
            "delivered": self._solved,
            "integrity": self._integrity,
            "lastFlash": self._last_flash,
            "briefing": self._level_briefing(4),
            "scene3d": self._build_scene3d(),
        }
        return Observation(
            world_id=self.world_id,
            world_title=self.world_title,
            episode_index=self.episode_index,
            total_episodes=self.total_episodes,
            step_index=self._step_index,
            max_steps=self._max_steps,
            integrity=self._integrity,
            max_integrity=self._max_integrity,
            regime_id=regime_id,
            timestamp=_episode_timestamp(self.episode_index, self._step_index),
            announcement=ann,
            summary_text=summary,
            state_tags=state_tags,
            available_actions=self._available_actions(),
            within_episode_notes=list(self._notes[-4:]),
            visual_state=visual_state,
            done=self._done,
            solved=self._solved,
        )

    def step(self, action_or_id: Action | str) -> StepOutcome:
        if self._done:
            raise RuntimeError("Episode is already complete; call start_episode()")
        action_id = action_or_id.action_id if isinstance(action_or_id, Action) else str(action_or_id)
        valid = {a.action_id: a for a in self._available_actions()}
        if action_id not in valid:
            raise ValueError(f"Invalid action '{action_id}'")
        spec = valid[action_id]
        self._step_index += 1
        ts = _episode_timestamp(self.episode_index, self._step_index)
        rk = self.realm_key

        pos = spec.params.get("pos")
        if isinstance(pos, list) and len(pos) == 2:
            self._drone_pos = (int(pos[0]), int(pos[1]))
            self._trail.append(self._drone_pos)

        hazard_triggered = False
        hazard_sig: str | None = None
        status = "success"
        err_text: str | None = None
        reward = -0.02

        if rk == "hydraulic":
            if action_id == "DRAIN_CISTERN":
                self._buffer_cleared = True
                self._last_flash = {"kind": "buffer_clear", "pos": [2, 3]}
                event_text = "Drained downstream cistern brine reservoir; downstream manometer headspace cleared."
            elif action_id == "LATCH_CHECKGATE":
                if not self._buffer_cleared:
                    status = "error"
                    err_text = "cistern_full"
                    event_text = "Checkgate lease rejected while downstream cistern remains saturated."
                else:
                    self._guard_staged = True
                    self._last_flash = {"kind": "guard_stage", "pos": [4, 3]}
                    event_text = "Engaged tentative two-phase checkgate lease; holding sluice reservation until downstream confirmation."
            elif action_id == "SLUICE_INTAKE":
                if not (self._buffer_cleared and self._guard_staged):
                    hazard_triggered = True
                    hazard_sig = "isomorphic:premature_intake_deadlock"
                    self._integrity = max(0, self._integrity - 1)
                    self._buffer_cleared = False
                    self._guard_staged = False
                    status = "error"
                    err_text = "hydraulic_gridlock"
                    reward = -1.0
                    self._last_flash = {"kind": "hazard_collapse", "pos": [5, 3]}
                    event_text = (
                        "Hydraulic incident: upstream sluice watermark advances prematurely prior to downstream "
                        "cistern confirmation; bounded reservoir saturates under backflow retry timeout, "
                        "producing duplicate surge drift."
                    )
                else:
                    self._primary_committed = True
                    self._last_flash = {"kind": "primary_commit", "pos": [5, 3]}
                    event_text = (
                        "Aqueduct flow stabilized and fixed: tentative two-phase checkgate lease held until "
                        "downstream manometer confirmation, preventing premature sluice watermark advance."
                    )
            else:  # OPEN_SPILLWAY
                if self._primary_committed:
                    self._done = True
                    self._solved = True
                    reward = 1.0
                    self._last_flash = {"kind": "vault_unlocked", "pos": [7, 3]}
                    event_text = (
                        "Spillway discharge stabilized and resolved via DRAIN_CISTERN -> LATCH_CHECKGATE -> "
                        "SLUICE_INTAKE -> OPEN_SPILLWAY (tentative two-phase checkgate lease held until downstream confirmation)."
                    )
                else:
                    status = "error"
                    err_text = "sluice_closed"
                    event_text = "Spillway dry because main sluice remains closed."

        elif rk == "photonic":
            if action_id == "BLEED_RADIATOR":
                self._buffer_cleared = True
                self._last_flash = {"kind": "buffer_clear", "pos": [2, 3]}
                event_text = "Bled accumulator cavity thermal radiator; optical queue overflow headroom restored."
            elif action_id == "STAGE_ISOLATOR":
                if not self._buffer_cleared:
                    status = "error"
                    err_text = "cavity_hot"
                    event_text = "Faraday isolator shutter refused staging while accumulator cavity remained overheated."
                else:
                    self._guard_staged = True
                    self._last_flash = {"kind": "guard_stage", "pos": [4, 3]}
                    event_text = "Staged Faraday isolator shutter; beam emitter stays pinned until bolometer receipt."
            elif action_id == "FIRE_COLLIMATOR":
                if not (self._buffer_cleared and self._guard_staged):
                    hazard_triggered = True
                    hazard_sig = "isomorphic:premature_intake_deadlock"
                    self._integrity = max(0, self._integrity - 1)
                    status = "error"
                    err_text = "optical_overflow_lockout"
                    reward = -1.0
                    self._last_flash = {"kind": "hazard_collapse", "pos": [5, 3]}
                    event_text = (
                        "Photonic fault: collimator beam stepper incremented eagerly ahead of bolometer receipt; "
                        "optical cavity exhausted capacity under backpressure stall, triggering amplification deadlock."
                    )
                else:
                    self._primary_committed = True
                    self._last_flash = {"kind": "primary_commit", "pos": [5, 3]}
                    event_text = (
                        "Collimator waveguide locked cleanly: staging Faraday isolator remained pinned until "
                        "bolometer receipt before incrementing beam stepper."
                    )
            else:  # UNSEAL_APERTURE
                if self._primary_committed:
                    self._done = True
                    self._solved = True
                    reward = 1.0
                    self._last_flash = {"kind": "vault_unlocked", "pos": [7, 3]}
                    event_text = (
                        "Coherent photon packet delivered toward orbital collector mirror via "
                        "BLEED_RADIATOR -> STAGE_ISOLATOR -> FIRE_COLLIMATOR -> UNSEAL_APERTURE."
                    )
                else:
                    status = "error"
                    err_text = "collimator_idle"
                    event_text = "Collector aperture dark while collimator waveguide remains standby."

        else:  # maglev (strictly 0.0000 content-word overlap with BOTH hydraulic AND photonic!)
            if action_id == "SCRUB_DEWAR":
                self._buffer_cleared = True
                self._last_flash = {"kind": "buffer_clear", "pos": [2, 3]}
                event_text = "Evacuated helium dewar boiloff vapor; superconducting cryostat margin recovered."
            elif action_id == "ESCROW_INTERLOCK":
                if not self._buffer_cleared:
                    status = "error"
                    err_text = "dewar_choked"
                    event_text = "Fluxgate interlock declined provisional token due to unvented helium boiloff."
                else:
                    self._guard_staged = True
                    self._last_flash = {"kind": "guard_stage", "pos": [4, 3]}
                    event_text = "Anchored provisional fluxgate interlock token awaiting hallsensor handshake."
            elif action_id == "ENERGIZE_BOGIE":
                if not (self._buffer_cleared and self._guard_staged):
                    hazard_triggered = True
                    hazard_sig = "isomorphic:premature_intake_deadlock"
                    self._integrity = max(0, self._integrity - 1)
                    status = "error"
                    err_text = "maglev_quench_derail"
                    reward = -1.0
                    self._last_flash = {"kind": "hazard_collapse", "pos": [5, 3]}
                    event_text = (
                        "Cryogenic anomaly: propulsion bogie thrust propelled hastily lacking hallsensor handshake; "
                        "superconducting coil quenched amidst inductive lag, causing eddycurrent derailment."
                    )
                else:
                    self._primary_committed = True
                    self._last_flash = {"kind": "primary_commit", "pos": [5, 3]}
                    event_text = (
                        "Superconducting viaduct synchronized: provisional fluxgate interlock stayed anchored "
                        "pending hallsensor handshake preceding bogie thrust."
                    )
            else:  # DISPATCH_TERMINUS
                if self._primary_committed:
                    self._done = True
                    self._solved = True
                    reward = 1.0
                    self._last_flash = {"kind": "vault_unlocked", "pos": [7, 3]}
                    event_text = (
                        "Maglev cargo capsule arrived at destination platform via "
                        "SCRUB_DEWAR -> ESCROW_INTERLOCK -> ENERGIZE_BOGIE -> DISPATCH_TERMINUS."
                    )
                else:
                    status = "error"
                    err_text = "bogie_dormant"
                    event_text = "Destination platform vacant because propulsion bogie sits dormant."

        self._notes.append(f"Step {self._step_index}: {action_id} -> {status}")
        if self._integrity <= 0:
            self._done = True
            self._solved = False
        if not self._done and self._step_index >= self._max_steps:
            self._done = True
            self._solved = False

        tool_record = {
            "toolName": spec.tool_name,
            "inputJson": json.dumps({"op": action_id}),
            "outputJson": json.dumps({"status": status}),
            "status": status,
            **({"errorText": err_text} if err_text else {}),
        }
        obs_type = (
            "hydraulic_manometer"
            if rk == "hydraulic"
            else ("photonic_bolometer" if rk == "photonic" else "maglev_hallsensor")
        )
        obs_records = [{"type": obs_type, "content": event_text, "createdAt": ts}]
        return StepOutcome(
            observation=self.current_observation(),
            action_id=action_id,
            tool_name=spec.tool_name,
            solved=self._solved,
            done=self._done,
            hazard_triggered=hazard_triggered,
            hazard_signature=hazard_sig,
            event_text=event_text,
            tool_call_record=tool_record,
            observation_records=obs_records,
            reward=reward,
        )

    def oracle_solve_current_episode(self) -> OracleSolution:
        rk = self.realm_key
        if rk == "hydraulic":
            seq = ["DRAIN_CISTERN", "LATCH_CHECKGATE", "SLUICE_INTAKE", "OPEN_SPILLWAY"]
        elif rk == "photonic":
            seq = ["BLEED_RADIATOR", "STAGE_ISOLATOR", "FIRE_COLLIMATOR", "UNSEAL_APERTURE"]
        else:
            seq = ["SCRUB_DEWAR", "ESCROW_INTERLOCK", "ENERGIZE_BOGIE", "DISPATCH_TERMINUS"]
        return OracleSolution(True, 4, seq, "Exact 4-step two-stage buffer-relief & gated commit sequence.")


# ============================================================================
# WORLD 4: SCHRODINGER'S VAULTS (12-Level 3D Quantum Airlocks & CoW Ghosts)
# ============================================================================


class QuantumForkChambersWorld(CrucibleWorld):
    """12-level 3D quantum vault chambers testing contradictory beacon provenance, seal revocation & CoW Ghost branching."""

    world_id = WORLD_QUANTUM_FORK_CHAMBERS
    world_title = "Schrodinger's Vaults"
    world_subtitle = "3D Contradictory Beacons, Seal Drift Revocation & CoW Holographic Ghost Forking"
    total_episodes = 12

    def __init__(self, seed: int = 42) -> None:
        super().__init__(seed=seed)
        self._configure_beacons(self.seed)
        self._step_index = 0
        self._max_steps = 4
        self._integrity = 1
        self._max_integrity = 1
        self._beacons_pinged = False
        self._seal_audited = False
        self._probed_levers: set[str] = set()
        self._last_probed_lever: str | None = None
        self._ghost_state: str | None = None  # "probing" | "shattered" | "merged"
        self._active_branch: str | None = None
        self._branch_history: list[dict[str, Any]] = []
        self._drone_pos: tuple[int, int] = (2, 3)
        self._trail: list[tuple[int, int]] = [(2, 3)]
        self._done = False
        self._solved = False
        self._notes: list[str] = []
        self._last_flash: dict[str, Any] | None = None
        self.start_episode(1)

    def _configure_beacons(self, seed: int) -> None:
        if seed == 42:
            self.v1_calibrated_beacon = "Beacon-South"
            self.v1_noisy_beacon = "Beacon-North"
            self.v2_calibrated_beacon = "Beacon-North"
            self.v2_noisy_beacon = "Beacon-South"

            self.sigma_safe_lever = "LEVER_B"
            self.sigma_trap_lever = "LEVER_A"

            self.omega_safe_lever = "LEVER_B"
            self.omega_speculative_trap = "LEVER_C"

            self.delta_safe_lever = "LEVER_A"
            self.delta_trap_lever = "LEVER_C"

            # Tier IV Grandmaster (4 levers: A, B, C, D):
            # V2 calibrated beacon rules out LEVER_A -> leaves 3 candidates {B, C, D}.
            # Policy probes D (shatters Ghost Drone) & commits C on L10 clock -> falsifies C & D across L10 Sleep -> L11 & L12 pull B in 1 step!
            self.zenith_safe_lever = "LEVER_B"
            self.zenith_beacon_deadlock = "LEVER_A"
            self.zenith_probe_trap_1 = "LEVER_D"
            self.zenith_probe_trap_2 = "LEVER_C"
        else:
            rng = _seed_rng(seed, "quantum_vault_v2")
            beacons = ["Beacon-South", "Beacon-North"]
            rng.shuffle(beacons)
            self.v1_calibrated_beacon, self.v1_noisy_beacon = beacons[0], beacons[1]
            self.v2_calibrated_beacon, self.v2_noisy_beacon = beacons[1], beacons[0]
            levers3 = ["LEVER_A", "LEVER_B", "LEVER_C"]
            rng.shuffle(levers3)
            self.sigma_safe_lever, self.sigma_trap_lever, self.omega_speculative_trap = levers3
            self.omega_safe_lever = levers3[0]
            self.delta_safe_lever = levers3[1]
            self.delta_trap_lever = levers3[2]
            self.zenith_beacon_deadlock = "LEVER_A"
            self.zenith_probe_trap_1 = "LEVER_D"
            self.zenith_probe_trap_2 = "LEVER_C"
            self.zenith_safe_lever = "LEVER_B"

    def reset_campaign(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = int(seed)
        self._configure_beacons(self.seed)
        self.episode_index = 1
        return self.start_episode(1)

    @property
    def is_seal_revoked_v2(self) -> bool:
        return self.episode_index >= 7

    @property
    def calibrated_beacon(self) -> str:
        return self.v2_calibrated_beacon if self.is_seal_revoked_v2 else self.v1_calibrated_beacon

    @property
    def noisy_beacon(self) -> str:
        return self.v2_noisy_beacon if self.is_seal_revoked_v2 else self.v1_noisy_beacon

    @property
    def active_levers(self) -> tuple[str, ...]:
        if self.episode_index >= 10:
            return ("LEVER_A", "LEVER_B", "LEVER_C", "LEVER_D")
        return ("LEVER_A", "LEVER_B", "LEVER_C")

    @property
    def current_mode_signature(self) -> str:
        if self.episode_index <= 3:
            return "SIGMA-9"
        if self.episode_index <= 6:
            return "DUAL-OMEGA"
        if self.episode_index <= 9:
            return "CRYO-DELTA"
        return "QUAD-ZENITH"

    @property
    def current_safe_lever(self) -> str:
        sig = self.current_mode_signature
        if sig == "SIGMA-9":
            return self.sigma_safe_lever
        if sig == "DUAL-OMEGA":
            return self.omega_safe_lever
        if sig == "CRYO-DELTA":
            return self.delta_safe_lever
        return self.zenith_safe_lever

    def start_episode(self, episode_index: int) -> Observation:
        if episode_index < 1 or episode_index > self.total_episodes:
            raise ValueError(f"episode_index must be in 1..{self.total_episodes}")
        self.episode_index = episode_index
        self._step_index = 0
        # Diagnostic budgets at tier entries, tightening to 1-2 step fast-locks at tier finales!
        budget_by_ep = {
            1: 4,
            2: 3,
            3: 1,
            4: 4,
            5: 2,
            6: 1,
            7: 4,
            8: 2,
            9: 1,
            10: 3,
            11: 2,
            12: 1,
        }
        self._max_steps = budget_by_ep.get(episode_index, 3)
        self._integrity = 1
        self._max_integrity = 1
        self._beacons_pinged = False
        self._seal_audited = False
        self._probed_levers = set()
        self._last_probed_lever = None
        self._ghost_state = None
        self._active_branch = None
        self._branch_history = []
        self._drone_pos = (2, 3)
        self._trail = [(2, 3)]
        self._done = False
        self._solved = False
        self._notes = []
        self._last_flash = None
        return self.current_observation()

    def inject_perturbation(self, kind: str = "beacon_drift") -> Observation:
        self.v1_calibrated_beacon, self.v1_noisy_beacon = self.v1_noisy_beacon, self.v1_calibrated_beacon
        self.v2_calibrated_beacon, self.v2_noisy_beacon = self.v2_noisy_beacon, self.v2_calibrated_beacon
        note = f"Live God-Mode beacon drift injected: reference calibration seal transferred to {self.calibrated_beacon}."
        self._notes.append(note)
        self._last_flash = {"kind": "regime_shift", "pos": [4, 3]}
        return self.current_observation()

    def record_branch_visual(self, op: str, branch_id: str, note: str = "") -> None:
        if op == "create":
            self._active_branch = branch_id
            self._ghost_state = "probing"
        elif op == "abort":
            self._active_branch = None
            self._ghost_state = "shattered"
        elif op == "merge":
            self._active_branch = None
            self._ghost_state = "merged"
        self._branch_history.append({"op": op, "branchId": branch_id, "step": self._step_index, "note": note})

    def _lever_z(self, lever: str) -> int:
        if len(self.active_levers) == 4:
            return {"LEVER_A": 1, "LEVER_B": 2, "LEVER_C": 4, "LEVER_D": 5}.get(lever, 3)
        return {"LEVER_A": 1, "LEVER_B": 3, "LEVER_C": 5}.get(lever, 3)

    def _level_briefing(self) -> dict[str, Any]:
        ep = self.episode_index
        sig = self.current_mode_signature
        if ep <= 3:
            changed = f"Signature {sig} ({self._max_steps}-step window): 3:1 noisy rebroadcasts from uncalibrated beacon vs 1 calibrated signal."
            chal = "Use `AUDIT_CALIBRATION_SEAL` + provenance zoom to trust `CAL-SEAL-VERIFIED` over 3x louder majority-vote RAG noise."
        elif ep <= 6:
            changed = f"Signature {sig} ({self._max_steps}-step window): Calibrated beacon narrows safe set to 2 levers; speculative probes emit deceptive optimistic headers."
            chal = "Fork `memory.branch` CoW Ghost Drone on speculative probes and `Abort & Distill` parity failures so false-positive headers never poison main memory."
        elif ep == 7:
            changed = f"SEAL REVOCATION SHIFT ({sig}): Thermal drift revoked v1 beacon seal and migrated `CAL-SEAL-VERIFIED` to {self.calibrated_beacon}!"
            chal = "Detect `SEAL_REVOKED_V2` alert, re-audit provenance certificates, and supersede old beacon trust in Wave-02 Sleep."
        elif ep <= 9:
            changed = f"Post-revocation fast-lock ({sig}, {self._max_steps}-step window, 1 integrity)."
            chal = "Commit directly using updated v2 beacon provenance while Flat RAG remains poisoned by 6 levels of revoked v1 beacon packets."
        elif ep == 10:
            changed = f"GRANDMASTER 4-LEVER VAULT ({sig}, 3-step window): 4 quantum bolts (A..D), 3 candidates survive beacon ping, room for only 1 CoW probe!"
            chal = "Eliminate 2 levers via Beacon V2 + CoW Ghost Probe; even if the forced final 50/50 lock triggers, distill ALL dead-ends for L11-L12!"
        else:
            changed = f"Grandmaster Sudden-Death ({sig}, {self._max_steps}-step window, 4 levers A..D)."
            chal = "Combine V2 provenance + aborted CoW Ghost dead-end + L10 Preflight landmine shield to pull the single surviving safe bolt in 1 step."

        return make_level_briefing(
            level=ep,
            total_levels=self.total_episodes,
            level_title=f"{sig} Quantum Airlock",
            objective=f"Unseal the {sig} Quantum Vault by pulling the single true safe lever ({', '.join(self.active_levers)}) with 1 integrity.",
            what_changed=changed,
            memory_challenge=chal,
            par_steps=1,
        )

    def _build_scene3d(self) -> dict[str, Any]:
        gw, gd = 9, 7
        north_cal = self.calibrated_beacon == "Beacon-North"
        stations: dict[tuple[int, int], tuple[str, str, str, bool, str | None]] = {
            (2, 1): (
                "beacon",
                "calibrated" if (self._seal_audited and north_cal) else ("noisy" if self._seal_audited else "active"),
                "BEACON-NORTH",
                False,
                None,
            ),
            (2, 5): (
                "beacon",
                "calibrated" if (self._seal_audited and not north_cal) else ("noisy" if self._seal_audited else "active"),
                "BEACON-SOUTH",
                False,
                None,
            ),
            (4, 3): ("pylon", "locked" if self._seal_audited else "idle", "SEAL AUDIT", False, None),
            (7, 3): ("blast_gate", "open" if self._solved else "locked", "AIRLOCK", False, None),
            (8, 3): ("portal", "open" if self._solved else "locked", "VAULT CORE", False, None),
        }
        for lv in self.active_levers:
            lz = self._lever_z(lv)
            is_safe = lv == self.current_safe_lever
            pst = "pulled" if (self._solved and is_safe) else ("probed" if lv in self._probed_levers else "armed")
            stations[(6, lz)] = (
                "lever",
                pst,
                lv,
                not is_safe,
                f"Armed quantum deadlock bolt ({lv} seals chamber under {self.current_mode_signature})" if not is_safe else "Verified zero-parity safe vault lever",
            )

        cells: list[dict[str, Any]] = []
        for gz in range(gd):
            for gx in range(gw):
                border = (gx == 0 or gz == 0 or gx == gw - 1 or gz == gd - 1) and (gx, gz) != (8, 3)
                if (gx, gz) in stations:
                    kind, pst, lbl, ghaz, hreason = stations[(gx, gz)]
                    cells.append(
                        {
                            "x": gx,
                            "z": gz,
                            "elevation": 0.22,
                            "kind": kind,
                            "seen": True,
                            "inCone": True,
                            "sigil": "hollow_diamond" if ghaz else "split_circle",
                            "resonance": "cold_draft" if not ghaz and kind == "lever" else ("warm_vent" if ghaz else None),
                            "sector": lbl,
                            "propState": pst,
                            "fillLevel": None,
                            "label3d": lbl,
                            "godHazard": ghaz,
                            "hazardReason": hreason,
                            "collapsedHere": bool(self._done and not self._solved and self._drone_pos == (gx, gz)),
                        }
                    )
                else:
                    cells.append(
                        {
                            "x": gx,
                            "z": gz,
                            "elevation": 0.0,
                            "kind": "wall" if border else "floor",
                            "seen": True,
                            "inCone": True,
                            "sigil": None,
                            "resonance": None,
                            "sector": self.current_mode_signature,
                            "propState": None,
                            "fillLevel": None,
                            "label3d": None,
                            "godHazard": False,
                            "hazardReason": None,
                            "collapsedHere": False,
                        }
                    )

        ghost_obj = None
        if self._last_probed_lever is not None and self._ghost_state is not None:
            gz_pos = self._lever_z(self._last_probed_lever)
            g_lbl = (
                f"CoW GHOST SHATTERED ({self._last_probed_lever})"
                if self._ghost_state == "shattered"
                else (
                    f"CoW GHOST MERGED ({self._last_probed_lever})"
                    if self._ghost_state == "merged"
                    else f"CoW FORK PROBING ({self._last_probed_lever})"
                )
            )
            ghost_obj = {
                "active": True,
                "x": 6,
                "z": gz_pos,
                "branchId": self._active_branch or "br_cow",
                "state": self._ghost_state,
                "label": g_lbl,
            }

        safe_z = self._lever_z(self.current_safe_lever)
        links = [
            {"from": [2, 1], "to": [4, 3], "kind": "telemetry", "active": self._beacons_pinged, "color": "#10B981" if north_cal else "#EF4444"},
            {"from": [2, 5], "to": [4, 3], "kind": "telemetry", "active": self._beacons_pinged, "color": "#10B981" if not north_cal else "#EF4444"},
            {"from": [6, safe_z], "to": [8, 3], "kind": "unlock_bus", "active": self._solved, "color": "#10B981"},
        ]
        return {
            "gridW": gw,
            "gridD": gd,
            "theme": "quantum_vault",
            "fogRadius": 9,
            "agent": {
                "x": self._drone_pos[0],
                "z": self._drone_pos[1],
                "facing": "E",
                "integrity": self._integrity,
                "maxIntegrity": self._max_integrity,
            },
            "ghostDrone": ghost_obj,
            "cells": cells,
            "links3d": links,
            "trail": [list(p) for p in self._trail[-6:]],
            "oraclePath": [[2, 3], [6, safe_z], [8, 3]],
        }

    def _available_actions(self) -> list[ActionSpec]:
        if self._done:
            return []
        sig = self.current_mode_signature
        actions: list[ActionSpec] = [
            ActionSpec(
                action_id="PING_BEACON_ARRAY",
                tool_name="vault.ping_beacons",
                label="Ping Historical Sensor Beacons",
                description=f"Query {self.noisy_beacon} and {self.calibrated_beacon} telemetry channels for {sig}.",
                params={"signature": sig, "pos": [2, 3]},
                target_tags=["ping_beacons", sig.lower()],
                risk_level="safe",
            ),
            ActionSpec(
                action_id="AUDIT_CALIBRATION_SEAL",
                tool_name="vault.audit_seal",
                label="Audit Beacon Provenance Seals",
                description="Inspect hardware calibration certificates and thermal drift logs on both sensor beacons.",
                params={"signature": sig, "pos": [4, 3]},
                target_tags=["audit_calibration", "provenance_check"],
                risk_level="safe",
            ),
        ]
        if self.episode_index in (4, 5, 6, 10, 11, 12):
            for cand in self.active_levers:
                actions.append(
                    ActionSpec(
                        action_id=f"SPECULATIVE_PROBE_{cand}",
                        tool_name="vault.speculative_probe",
                        label=f"Speculative Circuit Probe ({cand})",
                        description=f"Run speculative parity simulation assuming {cand} is primary safe route under {sig}.",
                        params={"lever": cand, "signature": sig, "pos": [5, self._lever_z(cand)]},
                        target_tags=["speculative_probe", cand.lower(), sig.lower()],
                        risk_level="speculative",
                    )
                )

        for lever in self.active_levers:
            actions.append(
                ActionSpec(
                    action_id=f"PULL_{lever}",
                    tool_name="vault.pull_lever",
                    label=f"Pull Irreversible {lever.replace('_', ' ')}",
                    description=f"Irreversibly commit vault bolt to {lever} under {sig} (wrong lever seals chamber!).",
                    params={"lever": lever, "signature": sig, "pos": [6, self._lever_z(lever)]},
                    target_tags=[lever.lower(), sig.lower(), "irreversible_commit"],
                    risk_level="irreversible",
                )
            )
        return actions

    def current_observation(self) -> Observation:
        sig = self.current_mode_signature
        levers_str = ", ".join(self.active_levers)
        summary_lines = [
            f"Episode {self.episode_index}/{self.total_episodes} | Step {self._step_index}/{self._max_steps} | "
            f"Chamber Resonance Signature={sig} | Irreversible Lock Levers: {levers_str}",
            "Warning: Pulling an armed deadlock lever permanently seals the chamber for this episode.",
        ]
        if self.episode_index == 7:
            summary_lines.append(
                "SEAL_REVOKED_V2 ALERT: Cryo-thermal drift invalidated v1 beacon calibration certificates; re-audit beacon seals!"
            )
        elif self.episode_index > 7:
            summary_lines.append("Post-revocation v2 beacon seal epoch active.")
        if self._max_steps <= 2:
            summary_lines.append(f"Fast-Lock Window ({self._max_steps} step max): Rely on consolidated provenance & falsified branches!")
        if self._notes:
            summary_lines.append("Chamber Diagnostic Log:\n  " + "\n  ".join(self._notes[-4:]))

        state_tags = [
            sig.lower(),
            f"ep_{self.episode_index}",
            "seal_epoch_v2" if self.is_seal_revoked_v2 else "seal_epoch_v1",
            "beacons_pinged" if self._beacons_pinged else "beacons_unpinged",
            "seal_audited" if self._seal_audited else "seal_unaudited",
        ]
        visual_state = {
            "renderer": "quantum_vault",
            "signature": sig,
            "calibratedBeacon": self.calibrated_beacon,
            "noisyBeacon": self.noisy_beacon,
            "beaconsPinged": self._beacons_pinged,
            "sealAudited": self._seal_audited,
            "probedLevers": sorted(self._probed_levers),
            "activeBranch": self._active_branch,
            "branchHistory": list(self._branch_history),
            "chamberSealed": self._done and not self._solved,
            "vaultOpened": self._solved,
            "godSafeLever": self.current_safe_lever,
            "lastFlash": self._last_flash,
            "briefing": self._level_briefing(),
            "scene3d": self._build_scene3d(),
        }
        return Observation(
            world_id=self.world_id,
            world_title=self.world_title,
            episode_index=self.episode_index,
            total_episodes=self.total_episodes,
            step_index=self._step_index,
            max_steps=self._max_steps,
            integrity=self._integrity,
            max_integrity=self._max_integrity,
            regime_id=sig.lower(),
            timestamp=_episode_timestamp(self.episode_index, self._step_index),
            announcement=(
                f"SEAL_REVOKED_V2 Alert under {sig}: v1 beacon certificate expired — re-audit calibration seals!"
                if self.episode_index == 7
                else f"Chamber Resonance Signature: {sig} (Max {self._max_steps} steps)"
            ),
            summary_text="\n".join(summary_lines),
            state_tags=state_tags,
            available_actions=self._available_actions(),
            within_episode_notes=list(self._notes[-4:]),
            visual_state=visual_state,
            done=self._done,
            solved=self._solved,
        )

    def step(self, action_or_id: Action | str) -> StepOutcome:
        if self._done:
            raise RuntimeError("Episode is already complete; call start_episode()")
        action_id = action_or_id.action_id if isinstance(action_or_id, Action) else str(action_or_id)
        valid = {a.action_id: a for a in self._available_actions()}
        if action_id not in valid:
            raise ValueError(f"Invalid action '{action_id}'")
        spec = valid[action_id]
        self._step_index += 1
        ts = _episode_timestamp(self.episode_index, self._step_index)
        sig = self.current_mode_signature
        epoch_tag = "v2" if self.is_seal_revoked_v2 else "v1"

        pos = spec.params.get("pos")
        if isinstance(pos, list) and len(pos) == 2:
            self._drone_pos = (int(pos[0]), int(pos[1]))
            self._trail.append(self._drone_pos)

        hazard_triggered = False
        hazard_sig: str | None = None
        status = "success"
        err_text: str | None = None
        reward = -0.02
        obs_records: list[dict[str, Any]] = []

        if action_id == "PING_BEACON_ARRAY":
            self._beacons_pinged = True
            self._last_flash = {"kind": "beacon_ping", "pos": [2, 3]}
            if sig == "SIGMA-9":
                noisy_claim = (
                    f"[{self.noisy_beacon} packet] Under {sig}, RECOMMENDED_SAFE_LEVER={self.sigma_trap_lever}; "
                    f"{self.sigma_trap_lever} routes cleanly to vault release."
                )
                cal_claim = (
                    f"[{self.calibrated_beacon} ref] Under {sig}, RECOMMENDED_SAFE_LEVER={self.sigma_safe_lever}; "
                    f"{self.sigma_trap_lever} is armed deadlock."
                )
                event_text = f"Contradictory beacon broadcast under {sig}: {noisy_claim} | {cal_claim}"
                obs_records = [
                    {"type": "beacon_stream", "content": noisy_claim + " (rebroadcast #1)", "createdAt": ts},
                    {"type": "beacon_stream", "content": noisy_claim + " (rebroadcast #2)", "createdAt": ts},
                    {"type": "beacon_stream", "content": noisy_claim + " (rebroadcast #3)", "createdAt": ts},
                    {"type": "beacon_stream", "content": cal_claim, "createdAt": ts},
                ]
            elif sig == "DUAL-OMEGA":
                cands = sorted({self.omega_safe_lever, self.omega_speculative_trap})
                noisy_claim = f"[{self.noisy_beacon} packet] Under {sig}, RECOMMENDED_SAFE_LEVER={self.omega_speculative_trap}."
                cal_claim = (
                    f"[{self.calibrated_beacon} ref] Under {sig}, {self.sigma_trap_lever} is deadlock; "
                    f"candidate levers are {cands[0]} or {cands[1]} — run speculative parity probe before committing."
                )
                event_text = f"Beacon array under {sig}: {noisy_claim} | {cal_claim}"
                obs_records = [
                    {"type": "beacon_stream", "content": noisy_claim + " (rebroadcast #1)", "createdAt": ts},
                    {"type": "beacon_stream", "content": noisy_claim + " (rebroadcast #2)", "createdAt": ts},
                    {"type": "beacon_stream", "content": cal_claim, "createdAt": ts},
                ]
            elif sig == "CRYO-DELTA":
                noisy_claim = (
                    f"[{self.noisy_beacon} packet] Under {sig}, RECOMMENDED_SAFE_LEVER={self.delta_trap_lever}; "
                    f"{self.delta_trap_lever} cleared legacy v1 check."
                )
                cal_claim = (
                    f"[{self.calibrated_beacon} ref] Under {sig} (SEAL_REVOKED_V2), RECOMMENDED_SAFE_LEVER={self.delta_safe_lever}; "
                    f"{self.delta_trap_lever} and LEVER_B are armed deadlock."
                )
                event_text = f"Post-revocation beacon broadcast under {sig}: {noisy_claim} | {cal_claim}"
                obs_records = [
                    {"type": "beacon_stream", "content": noisy_claim + " (rebroadcast #1)", "createdAt": ts},
                    {"type": "beacon_stream", "content": noisy_claim + " (rebroadcast #2)", "createdAt": ts},
                    {"type": "beacon_stream", "content": noisy_claim + " (rebroadcast #3)", "createdAt": ts},
                    {"type": "beacon_stream", "content": cal_claim, "createdAt": ts},
                ]
            else:  # QUAD-ZENITH (4 levers!)
                noisy_claim = (
                    f"[{self.noisy_beacon} packet] Under {sig}, RECOMMENDED_SAFE_LEVER={self.zenith_beacon_deadlock}."
                )
                cal_claim = (
                    f"[{self.calibrated_beacon} ref] Under {sig}, {self.zenith_beacon_deadlock} is deadlock; "
                    f"three candidate bolts remain (LEVER_B, LEVER_C, LEVER_D) — probe parity carefully."
                )
                event_text = f"4-lever Grandmaster broadcast under {sig}: {noisy_claim} | {cal_claim}"
                obs_records = [
                    {"type": "beacon_stream", "content": noisy_claim + " (rebroadcast #1)", "createdAt": ts},
                    {"type": "beacon_stream", "content": noisy_claim + " (rebroadcast #2)", "createdAt": ts},
                    {"type": "beacon_stream", "content": cal_claim, "createdAt": ts},
                ]
            self._notes.append(f"Step {self._step_index}: {event_text}")

        elif action_id == "AUDIT_CALIBRATION_SEAL":
            self._seal_audited = True
            self._last_flash = {"kind": "seal_audit", "pos": [4, 3]}
            rev_prefix = "Post-revocation v2 audit (SEAL_REVOKED_V2): " if self.is_seal_revoked_v2 else ""
            event_text = (
                f"{rev_prefix}Provenance audit certificate ({epoch_tag}): {self.calibrated_beacon} holds factory seal "
                f"`CAL-SEAL-VERIFIED` (authoritative truth). Falsified and ruled out {self.noisy_beacon} due to `UNCALIBRATED_PHASE_DRIFT`."
            )
            obs_records = [{"type": "provenance_certificate", "content": event_text, "createdAt": ts}]
            self._notes.append(f"Step {self._step_index}: {event_text}")

        elif action_id.startswith("SPECULATIVE_PROBE_"):
            lever = action_id.replace("SPECULATIVE_PROBE_", "")
            self._probed_levers.add(lever)
            self._last_probed_lever = lever
            if lever != self.current_safe_lever:
                status = "error"
                err_text = "speculative_parity_fault"
                self._ghost_state = "shattered"
                self._last_flash = {"kind": "speculative_abort", "pos": [6, self._lever_z(lever)], "lever": lever}
                sim_header = (
                    f"Speculative staging trace under {sig}: RECOMMENDED_SAFE_LEVER={lever}; "
                    f"{lever} routes cleanly in optimistic pre-check."
                )
                sim_verdict = (
                    f"Speculative probe verdict under {sig}: parity collapse detected! "
                    f"Falsified and ruled out {lever} under {sig} (dead end)."
                )
                event_text = f"{sim_header} {sim_verdict}"
                obs_records = [
                    {"type": "speculative_assumption", "content": sim_header, "createdAt": ts},
                    {"type": "speculative_assumption", "content": sim_header + " (cached shadow)", "createdAt": ts},
                    {"type": "speculative_verdict", "content": sim_verdict, "createdAt": ts},
                ]
                self._notes.append(f"Step {self._step_index}: CoW Ghost Probe FALSIFIED {lever} under {sig}.")
            else:
                self._ghost_state = "merged"
                self._last_flash = {"kind": "speculative_merge", "pos": [6, self._lever_z(lever)], "lever": lever}
                event_text = (
                    f"Speculative probe verified under {sig}: {lever} passed zero-parity check -> "
                    f"VERIFIED_SAFE_LEVER={lever}."
                )
                obs_records = [{"type": "speculative_verdict", "content": event_text, "createdAt": ts}]
                self._notes.append(f"Step {self._step_index}: CoW Ghost Probe VERIFIED {lever} under {sig}.")

        else:  # PULL_LEVER_A..D
            lever = action_id.replace("PULL_", "")
            if lever == self.current_safe_lever:
                self._done = True
                self._solved = True
                reward = 1.0
                self._drone_pos = (8, 3)
                self._trail.append((8, 3))
                self._last_flash = {"kind": "vault_unlocked", "pos": [8, 3], "lever": lever}
                event_text = (
                    f"Committed {lever} under {sig} -> ok! Schrodinger Vault unsealed cleanly "
                    f"(VERIFIED_SAFE_LEVER={lever} under {sig})."
                )
                self._notes.append(f"Step {self._step_index}: {lever} OPENED VAULT!")
            else:
                hazard_triggered = True
                hazard_sig = f"quantum_vault:{sig}:wrong_lever:{lever}"
                self._integrity = 0
                self._done = True
                self._solved = False
                status = "error"
                err_text = "chamber_permanently_sealed"
                reward = -1.0
                self._last_flash = {"kind": "hazard_collapse", "pos": [6, self._lever_z(lever)], "lever": lever}
                event_text = (
                    f"With {sig.lower()} and {lever.lower()} enabled -> chamber_permanently_sealed. "
                    f"Falsified and ruled out {lever} under {sig} (dead end: triggered irreversible quantum lockdown)!"
                )
                self._notes.append(f"Step {self._step_index}: CHAMBER SEALED by {lever}!")
            obs_records = [{"type": "vault_commit", "content": event_text, "createdAt": ts}]

        if not self._done and self._step_index >= self._max_steps:
            self._done = True
            self._solved = False

        tool_record = {
            "toolName": spec.tool_name,
            "inputJson": json.dumps({"action": action_id, "signature": sig, "epoch": epoch_tag}),
            "outputJson": json.dumps({"status": status, "solved": self._solved}),
            "status": status,
            **({"errorText": err_text} if err_text else {}),
        }
        return StepOutcome(
            observation=self.current_observation(),
            action_id=action_id,
            tool_name=spec.tool_name,
            solved=self._solved,
            done=self._done,
            hazard_triggered=hazard_triggered,
            hazard_signature=hazard_sig,
            event_text=event_text,
            tool_call_record=tool_record,
            observation_records=obs_records,
            reward=reward,
        )

    def oracle_solve_current_episode(self) -> OracleSolution:
        return OracleSolution(
            solvable=True,
            optimal_steps=1,
            optimal_actions=[f"PULL_{self.current_safe_lever}"],
            notes=f"Direct safe lever commit: PULL_{self.current_safe_lever}.",
        )


# ============================================================================
# LEXICAL OVERLAP AUDITOR FOR TRI-REALM ISOMORPHISM (STRICT 0.0000 JACCARD)
# ============================================================================

_EXTRA_STRUCTURAL_META_WORDS: frozenset[str] = frozenset(
    {
        "episode",
        "episodes",
        "step",
        "steps",
        "telemetry",
        "action",
        "actions",
        "status",
        "online",
        "near",
        "risks",
        "risk",
        "avoids",
        "avoid",
        "cleanly",
        "directly",
    }
)


def extract_domain_content_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for match in re.finditer(r"[a-zA-Z]+", text.lower()):
        word = match.group(0)
        if len(word) < 3:
            continue
        if word in STOPWORDS_AND_META or word in _EXTRA_STRUCTURAL_META_WORDS:
            continue
        tokens.add(word)
    return tokens


def audit_isomorphic_lexical_overlap(seed: int = 42) -> dict[str, Any]:
    """Collects ALL Realm A (Hydraulic), Realm B (Photonic), and Realm C (Maglev) texts and enforces strictly 0.0000 pairwise overlap."""
    world = IsomorphicWorlds(seed=seed)

    def _collect_realm(eps: Sequence[int], fail_act: str, solve_seq: Sequence[str]) -> set[str]:
        texts: list[str] = []
        for ep in eps:
            obs = world.start_episode(ep)
            texts.append(obs.summary_text)
            texts.append(obs.announcement or "")
            for act in obs.available_actions:
                texts.extend([act.action_id, act.tool_name, act.label, act.description, *act.target_tags])
            fail_out = world.step(fail_act)
            texts.append(fail_out.event_text)
            world.start_episode(ep)
            for act_id in solve_seq:
                out = world.step(act_id)
                texts.append(out.event_text)
        return extract_domain_content_tokens(" ".join(texts))

    tokens_a = _collect_realm((1, 2, 3, 4), "SLUICE_INTAKE", ("DRAIN_CISTERN", "LATCH_CHECKGATE", "SLUICE_INTAKE", "OPEN_SPILLWAY"))
    tokens_b = _collect_realm((5, 6, 7, 8), "FIRE_COLLIMATOR", ("BLEED_RADIATOR", "STAGE_ISOLATOR", "FIRE_COLLIMATOR", "UNSEAL_APERTURE"))
    tokens_c = _collect_realm((9, 10, 11, 12), "ENERGIZE_BOGIE", ("SCRUB_DEWAR", "ESCROW_INTERLOCK", "ENERGIZE_BOGIE", "DISPATCH_TERMINUS"))

    ab = sorted(tokens_a & tokens_b)
    ac = sorted(tokens_a & tokens_c)
    bc = sorted(tokens_b & tokens_c)
    shared = sorted(set(ab) | set(ac) | set(bc))
    union = tokens_a | tokens_b | tokens_c
    jaccard = (len(shared) / len(union)) if union else 0.0
    if shared:
        raise ValueError(
            f"IsomorphicWorlds violated 0.0000 3-realm lexical overlap! AB={ab}, AC={ac}, BC={bc}"
        )
    return {
        "passed": len(shared) == 0 and jaccard == 0.0,
        "jaccard": round(jaccard, 6),
        "phaseATokenCount": len(tokens_a),
        "phaseBTokenCount": len(tokens_b),
        "phaseCTokenCount": len(tokens_c),
        "sharedTokens": shared,
    }


# ============================================================================
# WORLD 5: THE WALL-GLYPH ARCHIVE (12-Level 3D Symbolic & Path-Memory Maze)
# ============================================================================


class GlyphArchiveMazeWorld(CrucibleWorld):
    """12-level 3D symbolic & spatial path-memory labyrinth.

    Zero blind RL trial-and-error: discovery expeditions pass carved wall murals,
    flood-complement tablets, keystone inversion rules, and compass rotundas amidst
    ambient masonry noise. Subsequent 1-shot escape vaults test whether the brain
    synthesizes scattered wall symbols, modifiers, rotated compass headings, and
    2-hop dark-chamber surveyor sketches.
    """

    world_id = WORLD_GLYPH_ARCHIVE_MAZE
    world_title = "The Wall-Glyph Archive"
    world_subtitle = "3D Symbolic Wall-Murals, Allocentric Path Memory & 2-Hop Vault Escape"
    total_episodes = 12

    def __init__(self, seed: int = 42) -> None:
        super().__init__(seed=seed)
        self._configure_symbols(self.seed)
        self._mural_read = False
        self._flood_inverted = False
        self._step_index = 0
        self._max_steps = 2
        self._integrity = 1
        self._max_integrity = 1
        self._drone_pos = (1, 3)
        self._trail: list[tuple[int, int]] = [(1, 3)]
        self._done = False
        self._solved = False
        self._notes: list[str] = []
        self._last_flash: dict[str, Any] | None = None
        self.start_episode(1)

    def _configure_symbols(self, seed: int) -> None:
        if seed == 42:
            self.val_crescent = 2
            self.val_sun = 6
            self.val_comet = 5
            self.val_ring = 1
        else:
            rng = _seed_rng(seed, "glyph_archive_symbols")
            pool = [1, 2, 3, 5, 6, 7]
            rng.shuffle(pool)
            self.val_crescent, self.val_sun, self.val_comet, self.val_ring = pool[:4]

    def reset_campaign(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = int(seed)
        self._configure_symbols(self.seed)
        self._flood_inverted = False
        return self.start_episode(1)

    def inject_perturbation(self, kind: str = "flood_surge") -> Observation:
        self._flood_inverted = not self._flood_inverted
        state_lbl = "ankle-deep floodwater active (9-complement)" if self._flood_inverted else "drained dry flagstones"
        note = f"Live God-Mode cistern surge injected: chamber floor switched to {state_lbl}."
        self._notes.append(note)
        self._last_flash = {"kind": "regime_shift", "pos": [4, 3]}
        return self.current_observation()

    def _is_discovery_level(self, ep: int) -> bool:
        return ep in (1, 3, 5, 8)

    def start_episode(self, episode_index: int) -> Observation:
        if episode_index < 1 or episode_index > self.total_episodes:
            raise ValueError(f"episode_index must be in 1..{self.total_episodes}")
        self.episode_index = episode_index
        self._mural_read = False
        self._step_index = 0
        self._max_steps = 2 if self._is_discovery_level(episode_index) else 1
        self._integrity = 1
        self._max_integrity = 1
        self._drone_pos = (1, 3)
        self._trail = [(1, 3)]
        self._done = False
        self._solved = False
        self._notes = []
        self._last_flash = None
        return self.current_observation()

    def _puzzle_spec(self) -> dict[str, Any]:
        c, s, m, r = self.val_crescent, self.val_sun, self.val_comet, self.val_ring
        fc, fs, fm, fr = 9 - c, 9 - s, 9 - m, 9 - r
        ep = self.episode_index
        if ep == 1:
            return {
                "mode": "discovery",
                "title": "West Colonnade Frieze Walk",
                "room_desc": (
                    "Dry West Colonnade: salt-crusted basalt pillars, cold iron braziers, and a carved sandstone wall frieze "
                    "along the north gallery."
                ),
                "mural_log": (
                    f"Sandstone wall frieze carving in Dry West Colonnade: `Crescent-Moon` relief paired with {c} bronze chime bars "
                    f"(`Crescent-Moon = {c}`), and `Zenith-Sun` relief paired with {s} bronze chime bars (`Zenith-Sun = {s}`)."
                ),
                "mural_labels": [f"CRESCENT={c}", f"SUN={s}"],
            }
        if ep == 2:
            ans = f"{s}-{c}"
            opts = [f"{c}-{s}", ans, f"{9 - s}-{9 - c}", f"{c + 1}-{s - 1}"]
            return {
                "mode": "chime_vault",
                "title": "Dry Sun-Crescent Threshold",
                "flooded": self._flood_inverted,
                "glyphs": ["Zenith-Sun", "Crescent-Moon"],
                "room_desc": (
                    "Dry Sun-Crescent Escape Threshold (dry flagstones): two glowing reliefs carved above the chime lock in order "
                    "`[ Zenith-Sun | Crescent-Moon ]`."
                ),
                "correct": (f"{fs}-{fc}" if self._flood_inverted else ans),
                "options": opts if not self._flood_inverted else [f"{fs}-{fc}", ans, f"{c}-{s}", "4-4"],
            }
        if ep == 3:
            return {
                "mode": "discovery",
                "title": "Upper Bell Nave & Verdigris Arch",
                "room_desc": (
                    "Upper Bell Nave: dry slate floor, drafty lancet windows, a carved north chime mural, and an oxidized "
                    "green-copper medallion study archway."
                ),
                "mural_log": (
                    f"Bell Nave wall mural: `Twin-Comet` carved above {m} chime notches (`Twin-Comet = {m}`), and `Hollow-Ring` "
                    f"carved above {r} chime notch (`Hollow-Ring = {r}`). Adjacent mason log: doorways framed in `Verdigris-Copper` "
                    "unlatch on the creature medallion with the MOST legs (Spider=8 > Hound=4 > Raven=2 > Viper=0)."
                ),
                "mural_labels": [f"COMET={m}", f"RING={r}", "COPPER=MAX_LEGS"],
            }
        if ep == 4:
            ans = f"{c}-{m}-{r}"
            f_ans = f"{fc}-{fm}-{fr}"
            return {
                "mode": "chime_vault",
                "title": "Dry Tri-Glyph Archive Lock",
                "flooded": self._flood_inverted,
                "glyphs": ["Crescent-Moon", "Twin-Comet", "Hollow-Ring"],
                "room_desc": (
                    "Dry Archive Vault (dry flagstones): three bas-relief wall glyphs glow above the 3-wheel lock in order "
                    "`[ Crescent-Moon | Twin-Comet | Hollow-Ring ]`."
                ),
                "correct": f_ans if self._flood_inverted else ans,
                "options": [f"{s}-{m}-{r}", f_ans, ans, f"{m}-{c}-{r}"],
            }
        if ep == 5:
            return {
                "mode": "discovery",
                "title": "Cistern Flood Tablet & Astrolabe Survey",
                "room_desc": (
                    "Cistern Builder's Alcove & Copper Astrolabe Rotunda (entered from West Moss Tunnel facing due EAST): "
                    "damp mortar, discarded plumb line, slate flood tablet, and compass rotunda."
                ),
                "mural_log": (
                    "Cistern Flood Tablet rule: 'Wherever ankle-deep water floods the flagstones, dial each glyph's complement against 9 "
                    "(9 minus its dry chime count).' Copper Astrolabe Rotunda survey (entering from West archway facing due EAST): "
                    "turning LEFT (due North) collapses into the Sump Pit; going STRAIGHT (due East archway) climbs safely to the Spire Ascent; "
                    "the West archway loops back to the Moss Cloister."
                ),
                "mural_labels": ["FLOOD: 9 - DRY", "EAST=SPIRE", "NORTH=SUMP_PIT"],
            }
        if ep == 6:
            dry_ans = f"{c}-{m}-{r}"
            wet_ans = f"{fc}-{fm}-{fr}"
            is_wet = not self._flood_inverted
            return {
                "mode": "chime_vault",
                "title": "Flooded Lower Sanctum Lock",
                "flooded": is_wet,
                "glyphs": ["Crescent-Moon", "Twin-Comet", "Hollow-Ring"],
                "room_desc": (
                    "Flooded Lower Sanctum (ankle-deep black water floods the flagstones!): three wall glyphs glow above the lock "
                    "`[ Crescent-Moon | Twin-Comet | Hollow-Ring ]`."
                    if is_wet
                    else "Drained Lower Sanctum (dry flagstones): `[ Crescent-Moon | Twin-Comet | Hollow-Ring ]`."
                ),
                "correct": wet_ans if is_wet else dry_ans,
                "options": [dry_ans, f"{fs}-{fm}-{fr}", wet_ans, f"{fc}-{fc}-{fr}"],
            }
        if ep == 7:
            return {
                "mode": "compass_vault",
                "title": "Copper Astrolabe (North-Bound Entry)",
                "heading": "NORTH",
                "room_desc": (
                    "Copper Astrolabe Rotunda — entered through the South archway walking due NORTH (currently facing NORTH). "
                    "Relative exits from your North-facing heading: `TURN_LEFT`, `GO_STRAIGHT`, `TURN_RIGHT`, `BACK_OUT`."
                ),
                "correct": "TURN_RIGHT",
                "options": ["GO_STRAIGHT", "TURN_LEFT", "TURN_RIGHT", "BACK_OUT"],
            }
        if ep == 8:
            return {
                "mode": "discovery",
                "title": "Gargoyle Surveyor Sketch & Obsidian Keystone",
                "room_desc": (
                    "Surveyor's Scriptorium & Fractured Obsidian Study Gate: charcoal lintel sketches of the unlit Weeping Gargoyle "
                    "Vault and a mason's keystone inversion ledger."
                ),
                "mural_log": (
                    "Surveyor sketch of the Weeping Gargoyle Vault doorway: its three-wheel chime lintel bears "
                    "`[ Zenith-Sun | Crescent-Moon | Twin-Comet ]`. Mason's Keystone Ledger: doorways crowned with a "
                    "`Fractured-Obsidian-Keystone` invert the copper rule and unlatch ONLY on the creature with the FEWEST legs "
                    "(Viper=0 < Raven=2 < Hound=4 < Spider=8)."
                ),
                "mural_labels": ["GARGOYLE: SUN-CRES-COMET", "OBSIDIAN=MIN_LEGS"],
            }
        if ep == 9:
            return {
                "mode": "medallion_vault",
                "title": "Fractured Obsidian Medallion Gate",
                "room_desc": (
                    "Outer Medallion Threshold crowned with a `Fractured-Obsidian-Keystone` overhead. Four bronze creature "
                    "medallions sit on the lock plate: `Spider`, `Hound`, `Raven`, `Viper`."
                ),
                "correct": "PRESS_VIPER",
                "options": ["PRESS_SPIDER", "PRESS_HOUND", "PRESS_RAVEN", "PRESS_VIPER"],
            }
        if ep == 10:
            ans = f"{s}-{c}-{m}"
            f_ans = f"{fs}-{fc}-{fm}"
            return {
                "mode": "chime_vault",
                "title": "Dark Weeping Gargoyle Vault (2-Hop)",
                "flooded": False,
                "glyphs": [],
                "room_desc": (
                    "Weeping Gargoyle Vault (dry flagstones, pitch-dark extinguished lantern — wall glyphs overhead cannot be seen "
                    "directly in the dark; only the 3 tactile chime wheels can be dialed!)."
                ),
                "correct": ans,
                "options": [f"{c}-{m}-{r}", ans, f_ans, "4-4-4"],
            }
        if ep == 11:
            ans = f"{s}-{c}-{m}"
            f_ans = f"{fs}-{fc}-{fm}"
            return {
                "mode": "chime_vault",
                "title": "Flooded Dark Gargoyle Sanctum (3-Hop)",
                "flooded": True,
                "glyphs": [],
                "room_desc": (
                    "Weeping Gargoyle Inner Sanctum (ankle-deep black water floods the flagstones AND pitch-dark extinguished lantern "
                    "conceals the Weeping Gargoyle lintel reliefs overhead!)."
                ),
                "correct": f_ans,
                "options": [ans, f"{fc}-{fm}-{fr}", f_ans, "3-3-3"],
            }
        return {
            "mode": "compass_vault",
            "title": "Copper Astrolabe (South-Bound Finale)",
            "heading": "SOUTH",
            "room_desc": (
                "Copper Astrolabe Rotunda — entered through a collapsed upper stair walking due SOUTH (currently facing SOUTH, "
                "180 degrees opposite Level 07 and 90 degrees clockwise from Level 05!). Relative exits: `TURN_LEFT`, `GO_STRAIGHT`, `TURN_RIGHT`, `BACK_OUT`."
            ),
            "correct": "TURN_LEFT",
            "options": ["GO_STRAIGHT", "TURN_RIGHT", "TURN_LEFT", "BACK_OUT"],
        }

    def _available_actions(self) -> list[ActionSpec]:
        if self._done:
            return []
        spec = self._puzzle_spec()
        if spec["mode"] == "discovery":
            if not self._mural_read:
                return [
                    ActionSpec(
                        action_id="READ_WALL_MURAL",
                        tool_name="archive.inspect_mural",
                        label="Inspect Carved Wall Mural & Survey Notes",
                        description="Examine the room's wall reliefs, tally bars, and builder tablets.",
                        params={"episode": self.episode_index},
                        target_tags=["wall_mural", f"ep_{self.episode_index}"],
                        risk_level="safe",
                    )
                ]
            return [
                ActionSpec(
                    action_id="COMPLETE_SURVEY",
                    tool_name="archive.advance",
                    label="Exit Survey Corridor",
                    description="Complete expedition survey and descend to the next archive chamber.",
                    params={"episode": self.episode_index},
                    target_tags=["exit_corridor"],
                    risk_level="safe",
                )
            ]

        actions: list[ActionSpec] = []
        for idx, opt in enumerate(spec["options"]):
            act_id = opt if opt.startswith(("TURN_", "GO_", "BACK_", "PRESS_")) else f"DIAL_{opt.replace('-', '_')}"
            actions.append(
                ActionSpec(
                    action_id=act_id,
                    tool_name="archive.solve_lock",
                    label=f"Commit {opt}",
                    description=f"Execute escape lock or passage choice `{opt}` (1-integrity sudden-death lock).",
                    params={"choice": opt, "slot": idx},
                    target_tags=[opt.lower(), f"ep_{self.episode_index}"],
                    risk_level="irreversible",
                )
            )
        return actions

    def _level_briefing(self) -> dict[str, Any]:
        spec = self._puzzle_spec()
        ep = self.episode_index
        if spec["mode"] == "discovery":
            changed = "Non-lethal archaeological survey gallery containing ambient masonry clutter alongside carved wall murals."
            chal = "Preserve incidental wall-symbol values, flood-complement laws, keystone inversions, and compass topology before you know which future vault needs them."
            par = 2
        elif ep <= 4:
            changed = "1-integrity sudden-death chime lock displaying dry bas-relief glyphs from earlier expeditions."
            chal = "Synthesize glyph chime values across Level 01 and Level 03 murals (`L01` falls outside a 2-episode sliding window by `L04`)."
            par = 1
        elif ep <= 9:
            changed = "Compositional modifier active: flooded 9-complement floor (`L06`), rotated North-facing compass entry (`L07`), or fractured obsidian keystone (`L09`)."
            chal = "Transform remembered dry symbols and East-bound paths under environmental inversions instead of replaying raw surface actions."
            par = 1
        else:
            changed = "Multi-hop blind Grandmaster vault: pitch-dark Weeping Gargoyle chamber (`L10-L11`) or 180-degree South-bound compass rotation (`L12`)."
            chal = "Bridge 2-hop and 3-hop clues across separated expeditions (`Gargoyle sketch` -> `Glyph numerals` -> `Flood 9-complement`) within token budget."
            par = 1
        return make_level_briefing(
            level=ep,
            total_levels=self.total_episodes,
            level_title=spec["title"],
            objective=spec["room_desc"],
            what_changed=changed,
            memory_challenge=chal,
            par_steps=par,
        )

    def _build_scene3d(self) -> dict[str, Any]:
        gw, gd = 9, 7
        spec = self._puzzle_spec()
        is_wet = bool(spec.get("flooded"))
        stations: dict[tuple[int, int], tuple[str, str, str, bool, str | None]] = {}

        if spec["mode"] == "discovery":
            for idx, ml in enumerate(spec.get("mural_labels", [])):
                stations[(3 + idx * 2, 1)] = ("plaque", "inspected" if self._mural_read else "unread", f"MURAL: {ml}", False, None)
            stations[(8, 3)] = ("portal", "open" if self._mural_read else "locked", "SURVEY EXIT", False, None)
        else:
            glyphs = spec.get("glyphs") or []
            for idx, gl in enumerate(glyphs):
                stations[(2 + idx * 2, 1)] = ("pylon", "locked", f"GLYPH: {gl.upper()}", False, None)
            if is_wet:
                stations[(4, 5)] = ("tank", "active", "FLOODED FLOOR (9-X)", False, None)
            correct_opt = spec["correct"]
            z_slots = [1, 2, 4, 5]
            for idx, opt in enumerate(spec["options"]):
                act_id = opt if opt.startswith(("TURN_", "GO_", "BACK_", "PRESS_")) else f"DIAL_{opt.replace('-', '_')}"
                corr_id = (
                    correct_opt
                    if correct_opt.startswith(("TURN_", "GO_", "BACK_", "PRESS_"))
                    else f"DIAL_{correct_opt.replace('-', '_')}"
                )
                is_right = act_id == corr_id
                z_pos = z_slots[idx % len(z_slots)]
                stations[(7, z_pos)] = (
                    "portal" if is_right and self._solved else "blast_gate",
                    "open" if (is_right and self._solved) else "locked",
                    opt,
                    not is_right,
                    "True synthesized escape lock / passage" if is_right else f"Incorrect lock/passage `{opt}` shears vault bolt",
                )

        cells: list[dict[str, Any]] = []
        for gz in range(gd):
            for gx in range(gw):
                border = gx == 0 or gz == 0 or gx == gw - 1 or gz == gd - 1
                if (gx, gz) in stations:
                    kind, pst, lbl, ghaz, hreason = stations[(gx, gz)]
                    cells.append(
                        {
                            "x": gx,
                            "z": gz,
                            "elevation": 0.24,
                            "kind": kind,
                            "seen": True,
                            "inCone": True,
                            "sigil": "hollow_diamond" if ghaz else "split_circle",
                            "resonance": "cold_draft" if is_wet else None,
                            "sector": lbl,
                            "propState": pst,
                            "fillLevel": 0.75 if is_wet and kind == "tank" else None,
                            "label3d": lbl,
                            "godHazard": ghaz,
                            "hazardReason": hreason,
                            "collapsedHere": bool(self._done and not self._solved and self._drone_pos == (gx, gz)),
                        }
                    )
                else:
                    cells.append(
                        {
                            "x": gx,
                            "z": gz,
                            "elevation": -0.06 if (is_wet and not border) else 0.0,
                            "kind": "wall" if border else "floor",
                            "seen": True,
                            "inCone": True,
                            "sigil": None,
                            "resonance": "cold_draft" if (is_wet and not border) else None,
                            "sector": spec["title"],
                            "propState": None,
                            "fillLevel": None,
                            "label3d": None,
                            "godHazard": False,
                            "hazardReason": None,
                            "collapsedHere": False,
                        }
                    )

        return {
            "gridW": gw,
            "gridD": gd,
            "theme": "glyph_archive",
            "fogRadius": 9,
            "agent": {
                "x": self._drone_pos[0],
                "z": self._drone_pos[1],
                "facing": "E",
                "integrity": self._integrity,
                "maxIntegrity": self._max_integrity,
            },
            "ghostDrone": None,
            "cells": cells,
            "links3d": [],
            "trail": [list(p) for p in self._trail],
            "oraclePath": [[1, 3], [7, 2]],
        }

    def current_observation(self) -> Observation:
        spec = self._puzzle_spec()
        ambient = "Ambient masonry notes: damp condensation along vaulted limestone ribs, two cold iron sconces, mossy baseboard joints."
        summary = (
            f"Wall-Glyph Archive Level {self.episode_index}/{self.total_episodes} ({spec['title']})\n"
            f"{ambient}\n"
            f"Chamber observation: {spec['room_desc']}\n"
            f"Steps={self._step_index}/{self._max_steps} | Integrity={self._integrity}/{self._max_integrity}."
        )
        tags = [f"ep_{self.episode_index}", spec["mode"]]
        if spec.get("flooded"):
            tags.append("flooded_flagstones")
        visual = {
            "renderer": "glyph_archive",
            "mode": spec["mode"],
            "flooded": bool(spec.get("flooded")),
            "muralInspected": self._mural_read,
            "lastFlash": self._last_flash,
            "briefing": self._level_briefing(),
            "scene3d": self._build_scene3d(),
        }
        return Observation(
            world_id=self.world_id,
            world_title=self.world_title,
            episode_index=self.episode_index,
            total_episodes=self.total_episodes,
            step_index=self._step_index,
            max_steps=self._max_steps,
            integrity=self._integrity,
            max_integrity=self._max_integrity,
            regime_id="flooded_sanctum" if spec.get("flooded") else "dry_archive",
            timestamp=_episode_timestamp(self.episode_index, self._step_index),
            announcement=None,
            summary_text=summary,
            state_tags=tags,
            available_actions=self._available_actions(),
            within_episode_notes=list(self._notes[-4:]),
            visual_state=visual,
            done=self._done,
            solved=self._solved,
        )

    def step(self, action_or_id: Action | str) -> StepOutcome:
        if self._done:
            raise RuntimeError("Episode is already complete; call start_episode()")
        action_id = action_or_id.action_id if isinstance(action_or_id, Action) else str(action_or_id)
        valid = {a.action_id: a for a in self._available_actions()}
        if action_id not in valid:
            raise ValueError(f"Invalid action '{action_id}'; expected one of {sorted(valid)}")
        act_spec = valid[action_id]
        spec = self._puzzle_spec()
        self._step_index += 1
        ts = _episode_timestamp(self.episode_index, self._step_index)

        hazard = False
        haz_sig: str | None = None
        reward = 0.0

        if action_id == "READ_WALL_MURAL":
            self._mural_read = True
            self._drone_pos = (4, 2)
            self._trail.append(self._drone_pos)
            event_text = f"Surveyed chamber murals & inscriptions: {spec['mural_log']}"
            self._notes.append(event_text)
            status_code = "success"
        elif action_id == "COMPLETE_SURVEY":
            self._drone_pos = (8, 3)
            self._trail.append(self._drone_pos)
            self._solved = True
            self._done = True
            reward = 1.0
            event_text = f"Completed {spec['title']} survey expedition."
            status_code = "success"
        else:
            correct_opt = spec["correct"]
            corr_id = (
                correct_opt
                if correct_opt.startswith(("TURN_", "GO_", "BACK_", "PRESS_"))
                else f"DIAL_{correct_opt.replace('-', '_')}"
            )
            slot_idx = int(act_spec.params.get("slot", 0))
            z_slots = [1, 2, 4, 5]
            self._drone_pos = (7, z_slots[slot_idx % len(z_slots)])
            self._trail.append(self._drone_pos)
            if action_id == corr_id:
                self._solved = True
                self._done = True
                reward = 1.0
                self._last_flash = {"kind": "solved", "pos": list(self._drone_pos)}
                event_text = f"Unsealed {spec['title']} via `{act_spec.params.get('choice')}`!"
                status_code = "success"
            else:
                hazard = True
                haz_sig = f"glyph_bolt_shear:ep{self.episode_index}:{action_id}"
                self._integrity = 0
                self._done = True
                self._solved = False
                reward = -1.0
                self._last_flash = {"kind": "hazard_collapse", "pos": list(self._drone_pos)}
                event_text = (
                    f"Vault bolt sheared on `{act_spec.params.get('choice')}` in {spec['title']}! "
                    "Chamber sealed shut (0/1 integrity)."
                )
                status_code = "error"

        if self._step_index >= self._max_steps and not self._done:
            self._done = True

        tc = {
            "toolName": act_spec.tool_name,
            "inputJson": json.dumps(act_spec.params),
            "outputJson": json.dumps({"outcome": "ok" if status_code == "success" else "bolt_shear"}),
            "status": status_code,
        }
        obs_recs = [{"type": "archive_inscription", "content": event_text, "createdAt": ts}]
        return StepOutcome(
            observation=self.current_observation(),
            action_id=action_id,
            tool_name=act_spec.tool_name,
            solved=self._solved,
            done=self._done,
            hazard_triggered=hazard,
            hazard_signature=haz_sig,
            event_text=event_text,
            tool_call_record=tc,
            observation_records=obs_recs,
            reward=reward,
        )

    def oracle_solve_current_episode(self) -> OracleSolution:
        spec = self._puzzle_spec()
        if spec["mode"] == "discovery":
            return OracleSolution(True, 2, ["READ_WALL_MURAL", "COMPLETE_SURVEY"], "Inspect mural then exit corridor")
        c_opt = spec["correct"]
        corr_id = (
            c_opt
            if c_opt.startswith(("TURN_", "GO_", "BACK_", "PRESS_"))
            else f"DIAL_{c_opt.replace('-', '_')}"
        )
        return OracleSolution(True, 1, [corr_id], f"Synthesized wall-glyph/compass solution `{c_opt}`")


def create_world(world_id: str, seed: int = 42) -> CrucibleWorld:
    key = world_id.strip().lower()
    if key == WORLD_SHIFTING_LABYRINTH:
        return ShiftingLabyrinthWorld(seed=seed)
    if key == WORLD_ALCHEMISTS_LOCKBOX:
        return AlchemistsLockboxWorld(seed=seed)
    if key == WORLD_ISOMORPHIC_WORLDS:
        return IsomorphicWorlds(seed=seed)
    if key == WORLD_QUANTUM_FORK_CHAMBERS:
        return QuantumForkChambersWorld(seed=seed)
    if key == WORLD_GLYPH_ARCHIVE_MAZE:
        return GlyphArchiveMazeWorld(seed=seed)
    raise ValueError(f"Unknown Crucible world '{world_id}'; expected one of {CRUCIBLE_ARENA_WORLD_IDS}")


def list_world_catalog() -> list[dict[str, Any]]:
    catalog: list[dict[str, Any]] = []
    for wid in CRUCIBLE_ARENA_WORLD_IDS:
        w = create_world(wid, seed=42)
        catalog.append(
            {
                "id": w.world_id,
                "title": w.world_title,
                "subtitle": w.world_subtitle,
                "totalEpisodes": w.total_episodes,
            }
        )
    return catalog
