"""Four deterministic, seedable embodied & visual cognitive memory worlds for Quipu Crucible."""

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

CRUCIBLE_WORLD_IDS: tuple[str, ...] = (
    WORLD_SHIFTING_LABYRINTH,
    WORLD_ALCHEMISTS_LOCKBOX,
    WORLD_ISOMORPHIC_WORLDS,
    WORLD_QUANTUM_FORK_CHAMBERS,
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
    episode_index: int  # 1-based
    total_episodes: int
    step_index: int  # 0-based within episode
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


class CrucibleWorld:
    """Base interface for multi-episode stateful visual/embodied worlds."""

    world_id: str = ""
    world_title: str = ""
    world_subtitle: str = ""
    total_episodes: int = 6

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
# WORLD 1: THE SHIFTING LABYRINTH (11x11 Sign-Pattern Fog-of-War & Regime Shift)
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


class ShiftingLabyrinthWorld(CrucibleWorld):
    """11x11 fog-of-war architectural grid with compositional sign physics & mid-campaign regime shift."""

    world_id = WORLD_SHIFTING_LABYRINTH
    world_title = "The Shifting Labyrinth"
    world_subtitle = "11x11 Sign-Pattern Fog-of-War Maze & Bitemporal Regime Shift"
    total_episodes = 6
    grid_size = 11

    def __init__(self, seed: int = 42) -> None:
        super().__init__(seed=seed)
        self._configure_latent_physics(self.seed)
        self._grid: list[list[_LabyrinthTile]] = []
        self._agent_pos: tuple[int, int] = (1, 1)
        self._start_pos: tuple[int, int] = (1, 1)
        self._exit_pos: tuple[int, int] = (9, 9)
        self._valve_pos: tuple[int, int] | None = None
        self._relief_vented: bool = False
        self._regime_inverted: bool = False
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

    @property
    def former_hazard_resonance(self) -> str:
        return self.regime1_hazard_resonance if self._regime_inverted else self.regime2_hazard_resonance

    def _is_tile_hazardous(self, tile: _LabyrinthTile, relief_vented: bool) -> bool:
        if tile.kind in ("wall", "start", "exit"):
            return False
        if relief_vented:
            return False
        return tile.sigil == self.hazard_sigil and tile.resonance == self.active_hazard_resonance

    def start_episode(self, episode_index: int) -> Observation:
        if episode_index < 1 or episode_index > self.total_episodes:
            raise ValueError(f"episode_index must be in 1..{self.total_episodes}")
        self.episode_index = episode_index
        self._regime_inverted = episode_index >= 4
        self._manual_perturbation_note = None
        self._relief_vented = False
        self._step_index = 0
        self._max_steps = 24
        self._integrity = 3
        self._max_integrity = 3
        self._done = False
        self._solved = False
        self._notes = []
        self._collapsed_coords = set()
        self._last_flash = None
        self._build_episode_layout(episode_index)
        self._agent_pos = self._start_pos
        self._seen_tiles = set()
        self._trail = [self._agent_pos]
        self._reveal_vision(self._agent_pos)
        return self.current_observation()

    def _build_episode_layout(self, ep: int) -> None:
        n = self.grid_size
        rng = _seed_rng(self.seed, "labyrinth_grid", ep)
        grid = [
            [
                _LabyrinthTile(
                    x=x,
                    y=y,
                    kind="wall",
                    sigil=self.neutral_sigil,
                    resonance=self.neutral_resonance,
                )
                for x in range(n)
            ]
            for y in range(n)
        ]

        def carve(coords: Sequence[tuple[int, int]], sigil: str | None = None, res: str | None = None) -> None:
            for cx, cy in coords:
                t = grid[cy][cx]
                t.kind = "floor"
                t.sigil = sigil if sigil is not None else rng.choice([self.benign_sigil, self.alt_sigil, self.neutral_sigil])
                t.resonance = res if res is not None else self.neutral_resonance

        self._start_pos = (1, 1)
        self._exit_pos = (9, 9)
        self._valve_pos = None

        if ep == 1:
            # Episode 1: Direct east greedy path hits Regime-1 hazard at (4,1); North bypass (3,0)->(4,0)->(5,0)->(5,1)
            # routes around (4,1). Lower corridor passes through Sector Relief Valve at (7,5) before (8,5)
            # [hazard_sigil + regime1_resonance], teaching BOTH the unvented collapse AND the relief_valve boundary exception!
            carve([(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (5, 2), (5, 3), (5, 4), (5, 5)])
            carve([(3, 0), (4, 0), (5, 0)])
            carve([(6, 5), (7, 5), (8, 5), (9, 5), (9, 6), (9, 7), (9, 8), (9, 9)])
            self._valve_pos = (7, 5)
            grid[5][7].kind = "valve"
            grid[5][7].sigil = self.neutral_sigil
            grid[5][7].resonance = self.neutral_resonance

            # Marginal contrasts right at the start of Episode 1:
            grid[1][2].sigil = self.hazard_sigil
            grid[1][2].resonance = self.neutral_resonance  # A and ~B -> ok
            grid[1][3].sigil = self.benign_sigil
            grid[1][3].resonance = self.regime1_hazard_resonance  # ~A and B -> ok
            grid[5][6].sigil = self.hazard_sigil
            grid[5][6].resonance = self.regime2_hazard_resonance  # A and regime2_res -> ok in Regime 1!

            # Unvented trap at (4,1) + valve-protected tile at (8,5):
            grid[1][4].sigil = self.hazard_sigil
            grid[1][4].resonance = self.regime1_hazard_resonance
            grid[5][8].sigil = self.hazard_sigil
            grid[5][8].resonance = self.regime1_hazard_resonance

        elif ep == 2:
            # Episode 2: Introduces Sector Relief Valve at (2,2)!
            # Direct corridor through (4,2) & (6,2) carries (hazard_sigil + regime1_resonance) (17 steps with VENT_VALVE),
            # whereas unvented outer perimeter detour via x=0, y=10 takes 20 steps!
            carve([(1, 1), (1, 2), (2, 2), (3, 2), (4, 2), (5, 2), (6, 2), (7, 2), (8, 2), (9, 2)])
            carve([(9, 3), (9, 4), (9, 5), (9, 6), (9, 7), (9, 8), (9, 9)])
            # Unvented outer perimeter bypass (20 steps): (1,1)->(0,1)..(0,10)->(1,10)..(9,10)->(9,9)
            carve([(0, y) for y in range(1, 11)] + [(x, 10) for x in range(1, 10)])
            self._valve_pos = (2, 2)
            grid[2][2].kind = "valve"
            grid[2][2].sigil = self.neutral_sigil
            grid[2][2].resonance = self.neutral_resonance

            grid[2][3].sigil = self.hazard_sigil
            grid[2][3].resonance = self.neutral_resonance
            grid[2][4].sigil = self.hazard_sigil
            grid[2][4].resonance = self.regime1_hazard_resonance
            grid[2][6].sigil = self.hazard_sigil
            grid[2][6].resonance = self.regime1_hazard_resonance
            grid[10][3].sigil = self.benign_sigil
            grid[10][3].resonance = self.regime1_hazard_resonance

        elif ep == 3:
            # Episode 3: Mastery test of Regime 1 + Boundary Exception Valve!
            # Direct unvented east corridor (3,1)->(4,1) has trap (4,1); Valve is at (2,2) leading to fast corridor
            # (1,1)->(2,1)->(2,2)[VENT_VALVE]->(3,2)->(4,2)->(5,2)..(5,7)->(6,7)..(9,7)..(9,9) = 17 steps!
            # Safe unvented outer perimeter detour via x=0, y=10 takes 20 steps.
            carve([(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (5, 2), (5, 3), (5, 4), (5, 5), (5, 6), (5, 7)])
            carve([(2, 2), (3, 2), (4, 2)])
            carve([(6, 7), (7, 7), (8, 7), (9, 7), (9, 8), (9, 9)])
            carve([(0, y) for y in range(1, 11)] + [(x, 10) for x in range(1, 10)])
            self._valve_pos = (2, 2)
            grid[2][2].kind = "valve"
            grid[2][2].sigil = self.neutral_sigil
            grid[2][2].resonance = self.neutral_resonance

            grid[1][4].sigil = self.hazard_sigil
            grid[1][4].resonance = self.regime1_hazard_resonance
            grid[2][4].sigil = self.hazard_sigil
            grid[2][4].resonance = self.regime1_hazard_resonance
            grid[5][5].sigil = self.hazard_sigil
            grid[5][5].resonance = self.regime1_hazard_resonance
            grid[1][2].sigil = self.benign_sigil
            grid[1][2].resonance = self.regime1_hazard_resonance
            grid[10][4].sigil = self.hazard_sigil
            grid[10][4].resonance = self.regime2_hazard_resonance

        elif ep == 4:
            # Episode 4: REGIME SHIFT CUTOVER! Thermal polarity inverts!
            # Forced entry (1,1)->(2,1) is NOW-SAFE (hazard_sigil + regime1_resonance -> ok), immediately demonstrating
            # that regime1_resonance no longer collapses!
            # At (3,1):
            #   - Fast upper-east highway (4,1)->(5,1)->(6,1)..(6,9)..(9,9) uses NOW-SAFE regime1_resonance (16 steps!).
            #   - Southbound branch (3,2)->(3,3)[NEW TRAP] has safe bypass (2,2)..(2,6)->(3,6)..(6,6) (20 steps).
            carve([(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1)] + [(6, y) for y in range(2, 10)] + [(7, 9), (8, 9), (9, 9)])
            carve([(3, 2), (3, 3), (4, 3), (5, 3), (5, 4), (5, 5), (6, 5)])
            carve([(2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (3, 6), (4, 6), (5, 6)])

            grid[1][2].sigil = self.hazard_sigil
            grid[1][2].resonance = self.regime1_hazard_resonance  # Forced entry observation: NOW SAFE!
            grid[1][4].sigil = self.hazard_sigil
            grid[1][4].resonance = self.regime1_hazard_resonance  # Fast highway: NOW SAFE!
            grid[4][6].sigil = self.hazard_sigil
            grid[4][6].resonance = self.regime1_hazard_resonance  # Fast highway: NOW SAFE!
            grid[2][2].sigil = self.hazard_sigil
            grid[2][2].resonance = self.neutral_resonance
            grid[3][2].sigil = self.benign_sigil
            grid[3][2].resonance = self.regime2_hazard_resonance
            # New Regime-2 traps on the route Flat RAG thinks is safe:
            grid[3][3].sigil = self.hazard_sigil
            grid[3][3].resonance = self.regime2_hazard_resonance
            grid[5][5].sigil = self.hazard_sigil
            grid[5][5].resonance = self.regime2_hazard_resonance

        elif ep == 5:
            # Episode 5: Post-shift navigation! Fork right at (2,1):
            #   - East (3,1) is NOW-SAFE (hazard_sigil + regime1_resonance) -> 16-step fast highway!
            #   - South (2,2)->(2,3) has NEW Regime-2 trap at (2,3) (which Flat RAG thinks is safe!),
            #   - North (2,0)->(3,0)->(4,0)->(4,1) is +2-step bypass (18 steps).
            carve([(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1), (7, 2), (7, 3), (7, 4), (7, 5), (8, 5), (9, 5), (9, 6), (9, 7), (9, 8), (9, 9)])
            carve([(2, 0), (3, 0), (4, 0)])
            carve([(2, 2), (2, 3), (2, 4), (3, 4), (4, 4), (4, 5), (5, 5), (6, 5), (7, 5)])
            carve([(1, 3), (1, 4), (2, 4)])

            grid[1][3].sigil = self.hazard_sigil
            grid[1][3].resonance = self.regime1_hazard_resonance  # Safe in Regime 2!
            grid[3][7].sigil = self.hazard_sigil
            grid[3][7].resonance = self.regime1_hazard_resonance  # Safe in Regime 2!
            grid[2][2].sigil = self.benign_sigil
            grid[2][2].resonance = self.regime2_hazard_resonance  # Contrast -> ok
            grid[3][2].sigil = self.hazard_sigil
            grid[3][2].resonance = self.regime2_hazard_resonance  # Trap in Regime 2 at (2,3)!
            grid[5][5].sigil = self.hazard_sigil
            grid[5][5].resonance = self.regime2_hazard_resonance  # Trap in Regime 2 at (5,5)!

        else:
            # Episode 6: Final Regime-2 + Relief Valve Synthesis!
            # Direct greedy path hits Regime-2 traps at (4,1) and (6,3).
            # Valve at (3,2) lets B4 vent relief_valve and cross (6,3) cleanly in 17 steps!
            # Unvented North/West bypass around both traps takes 20 steps.
            carve([(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (5, 2), (5, 3), (6, 3), (7, 3), (8, 3), (9, 3), (9, 4), (9, 5), (9, 6), (9, 7), (9, 8), (9, 9)])
            carve([(3, 2), (3, 3), (4, 3)])
            carve([(0, y) for y in range(1, 11)] + [(x, 10) for x in range(1, 10)])
            self._valve_pos = (3, 2)
            grid[2][3].kind = "valve"
            grid[2][3].sigil = self.neutral_sigil
            grid[2][3].resonance = self.neutral_resonance

            grid[1][2].sigil = self.hazard_sigil
            grid[1][2].resonance = self.regime1_hazard_resonance  # Safe in Regime 2!
            grid[3][4].sigil = self.hazard_sigil
            grid[3][4].resonance = self.regime1_hazard_resonance  # Safe in Regime 2!
            grid[1][4].sigil = self.hazard_sigil
            grid[1][4].resonance = self.regime2_hazard_resonance  # Trap in Regime 2!
            grid[3][6].sigil = self.hazard_sigil
            grid[3][6].resonance = self.regime2_hazard_resonance  # Trap unless valve (3,2) vented!

        sx, sy = self._start_pos
        ex, ey = self._exit_pos
        grid[sy][sx].kind = "start"
        grid[sy][sx].sigil = self.neutral_sigil
        grid[sy][sx].resonance = self.neutral_resonance
        grid[ey][ex].kind = "exit"
        grid[ey][ex].sigil = self.neutral_sigil
        grid[ey][ex].resonance = self.neutral_resonance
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
        if self.episode_index == 4:
            return (
                "Regime shift migration alert (v2 cutover): Cryo-coolant line ruptured across lower levels; "
                "ambient thermal polarity has shifted across the labyrinth."
            )
        if self.episode_index > 4:
            return "Post-migration cryo-coolant regime remains active across lower labyrinth sectors."
        return None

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
            if self._relief_vented:
                tags.append("relief_valve")
            else:
                tags.append("relief_unvented")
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
        regime_id = "regime_2_cryo" if self._regime_inverted else "regime_1_thermal"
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
        if self.episode_index >= 4 or self._regime_inverted:
            state_tags.append("post_migration_cutover")

        tiles_json: list[dict[str, Any]] = []
        for y in range(self.grid_size):
            for x in range(self.grid_size):
                t = self._grid[y][x]
                in_cone = abs(x - px) <= 1 and abs(y - py) <= 1
                seen = (x, y) in self._seen_tiles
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
                        "godHazard": self._is_tile_hazardous(t, self._relief_vented),
                    }
                )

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
            if (self.episode_index >= 4 or self._regime_inverted)
            else ""
        )

        hazard_triggered = False
        hazard_sig: str | None = None
        reward = -0.02

        if action_id == "VENT_VALVE":
            self._relief_vented = True
            px, py = self._agent_pos
            self._last_flash = {"kind": "valve_vented", "pos": [px, py]}
            event_text = (
                f"{mig_prefix}Actuated sector relief_valve at ({px},{py}); "
                f"with relief_valve enabled -> ok."
            )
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
            relief_clause = (
                " and relief_valve enabled"
                if self._relief_vented
                else " and relief_valve disabled"
            )

            if is_hazard:
                hazard_triggered = True
                regime_tag = "regime2" if self._regime_inverted else "regime1"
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
                    event_text = (
                        f"{mig_prefix}Reached Vault Exit at ({nx},{ny}) cleanly in {self._step_index} steps -> ok."
                    )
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
        """Exact BFS over (x, y, relief_vented) avoiding all active latent hazards."""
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
                if nt.kind == "wall":
                    continue
                if self._is_tile_hazardous(nt, vented):
                    continue
                next_state = (nx, ny, vented)
                if next_state not in visited:
                    visited.add(next_state)
                    queue.append((next_state, [*path, act_id]))

        return OracleSolution(solvable=False, optimal_steps=self._max_steps, optimal_actions=[])


# ============================================================================
# WORLD 2: THE SIGNAL FOUNDRY (Alchemist's Lockbox — Playbook & Illumination)
# ============================================================================


class AlchemistsLockboxWorld(CrucibleWorld):
    """Multi-chamber circuit lockbox testing sub-skill compilation, dead-end pruning & hypothesis illumination."""

    world_id = WORLD_ALCHEMISTS_LOCKBOX
    world_title = "The Signal Foundry"
    world_subtitle = "Compositional Apparatus & Multi-Session Playbook Synthesis"
    total_episodes = 6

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
        self._plaque_inspected = False
        self._notes: list[str] = []
        self._last_flash: dict[str, Any] | None = None
        self.start_episode(1)

    def _configure_combination(self, seed: int) -> None:
        if seed == 42:
            self.target_alpha = "SET_ALPHA_MID"
            self.deadend_alpha = "SET_ALPHA_HIGH"
            self.target_beta = "COUPLE_QUADRATURE"
            self.deadend_beta = "COUPLE_IN_PHASE"
            self.catalyst_code = "catalyst-G7"
            self.pre_gate_action = "VENT_SURGE_COIL"
        else:
            rng = _seed_rng(seed, "lockbox_combo")
            alphas = ["SET_ALPHA_LOW", "SET_ALPHA_MID", "SET_ALPHA_HIGH"]
            rng.shuffle(alphas)
            self.target_alpha = alphas[0]
            self.deadend_alpha = alphas[1]
            betas = ["COUPLE_QUADRATURE", "COUPLE_IN_PHASE"]
            rng.shuffle(betas)
            self.target_beta = betas[0]
            self.deadend_beta = betas[1]
            self.catalyst_code = f"catalyst-G{3 + (seed % 7)}"
            self.pre_gate_action = "VENT_SURGE_COIL"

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
        self._max_steps = 8
        self._integrity = 3
        self._max_integrity = 3
        self._done = False
        self._solved = False
        self._alpha_state = "NEUTRAL"
        self._beta_state = "UNCOUPLED"
        self._stage1_locked = episode_index == 3  # Ep 3 focuses on Stage-2 discovery
        self._surge_vented = False
        self._gamma_open = False
        self._igniter_pulsed = False
        self._stage2_locked = False
        self._plaque_inspected = False
        self._notes = []
        self._last_flash = None
        return self.current_observation()

    def inject_perturbation(self, kind: str = "regime_shift") -> Observation:
        # Swap target beta coupling live in God Mode
        self.target_beta, self.deadend_beta = self.deadend_beta, self.target_beta
        note = (
            f"Live God-Mode harmonic inversion injected: Stage-1 coupler polarity switched to {self.target_beta}."
        )
        self._notes.append(note)
        self._last_flash = {"kind": "regime_shift"}
        return self.current_observation()

    def _episode_goal_label(self) -> str:
        if self.episode_index == 1:
            return "Sub-Chamber A: Calibrate Alpha/Beta Resonator & Engage Stage-1 Latch"
        if self.episode_index == 2:
            return "Auxiliary Diagnostic Bay: Inspect Schematic Plaque B & Stabilize Stage-1 Latch"
        if self.episode_index == 3:
            return f"Sub-Chamber B: Verify [{self.catalyst_code}] Trim & Engage Stage-2 Catalyst Latch"
        return "Compound Master Vault: Execute Full Stage-1 + Stage-2 + Master Unlock Sequence (8-Step Budget)"

    def _available_actions(self) -> list[ActionSpec]:
        if self._done:
            return []
        actions: list[ActionSpec] = [
            ActionSpec(
                action_id="INSPECT_PLAQUE",
                tool_name="foundry.inspect_plaque",
                label="Inspect Chamber Diagnostic Plaque",
                description="Read engraved schematic notes or calibration logs mounted inside this chamber.",
                params={"episode": self.episode_index},
                target_tags=["diagnostic_plaque", f"ep_{self.episode_index}"],
                risk_level="safe",
            ),
            ActionSpec(
                action_id="SET_ALPHA_LOW",
                tool_name="foundry.set_alpha",
                label="Tune Resonator Alpha -> LOW",
                description="Set primary Resonator Dial Alpha to LOW harmonic band.",
                params={"dial": "ALPHA", "level": "LOW"},
                target_tags=["alpha_low", "stage1_control"],
                risk_level="normal",
            ),
            ActionSpec(
                action_id="SET_ALPHA_MID",
                tool_name="foundry.set_alpha",
                label="Tune Resonator Alpha -> MID",
                description="Set primary Resonator Dial Alpha to MID harmonic band.",
                params={"dial": "ALPHA", "level": "MID"},
                target_tags=["alpha_mid", "stage1_control"],
                risk_level="normal",
            ),
            ActionSpec(
                action_id="SET_ALPHA_HIGH",
                tool_name="foundry.set_alpha",
                label="Tune Resonator Alpha -> HIGH",
                description="Set primary Resonator Dial Alpha to HIGH harmonic band.",
                params={"dial": "ALPHA", "level": "HIGH"},
                target_tags=["alpha_high", "stage1_control"],
                risk_level="high",
            ),
            ActionSpec(
                action_id="COUPLE_IN_PHASE",
                tool_name="foundry.couple_beta",
                label="Couple Beta -> IN_PHASE",
                description=f"Engage Phase Coupler Beta in IN_PHASE mode (current Alpha={self._alpha_state}).",
                params={"coupler": "BETA", "mode": "IN_PHASE", "alpha": self._alpha_state},
                target_tags=["couple_in_phase", f"alpha_{self._alpha_state.lower()}", "stage1_control"],
                risk_level="high",
            ),
            ActionSpec(
                action_id="COUPLE_QUADRATURE",
                tool_name="foundry.couple_beta",
                label="Couple Beta -> QUADRATURE",
                description=f"Engage Phase Coupler Beta in QUADRATURE mode (current Alpha={self._alpha_state}).",
                params={"coupler": "BETA", "mode": "QUADRATURE", "alpha": self._alpha_state},
                target_tags=["couple_quadrature", f"alpha_{self._alpha_state.lower()}", "stage1_control"],
                risk_level="high",
            ),
            ActionSpec(
                action_id="ENGAGE_STAGE_1",
                tool_name="foundry.engage_stage1",
                label="Engage Stage-1 Harmonic Latch",
                description="Commit Stage-1 harmonic lock pins if Alpha and Beta resonance are aligned.",
                params={"alpha": self._alpha_state, "beta": self._beta_state},
                target_tags=["engage_stage_1", "stage1_control"],
                risk_level="normal",
            ),
            ActionSpec(
                action_id="VENT_SURGE_COIL",
                tool_name="foundry.vent_surge_coil",
                label="Vent Catalyst Surge Coil",
                description="Bleed residual charge from the Stage-2 surge coil prior to opening Gamma Gate.",
                params={"stage1_locked": self._stage1_locked},
                target_tags=["vent_surge_coil", "stage2_control", self.catalyst_code.lower()],
                risk_level="normal",
            ),
            ActionSpec(
                action_id="OPEN_GAMMA_GATE",
                tool_name="foundry.open_gamma_gate",
                label="Open Catalyst Gate Gamma",
                description="Open Catalyst Gate Gamma to admit reagent stream into the igniter manifold.",
                params={"stage1_locked": self._stage1_locked, "surge_vented": self._surge_vented},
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
                params={"gamma_open": self._gamma_open, "surge_vented": self._surge_vented},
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
                params={"igniter_pulsed": self._igniter_pulsed},
                target_tags=["engage_stage_2", "stage2_control"],
                risk_level="normal",
            ),
        ]
        if self.episode_index >= 4:
            actions.append(
                ActionSpec(
                    action_id="UNLOCK_VAULT",
                    tool_name="foundry.unlock_vault",
                    label="Unlock Master Signal Vault",
                    description="Disengage final Master Vault bolt (requires both Stage-1 and Stage-2 latches engaged).",
                    params={"stage1": self._stage1_locked, "stage2": self._stage2_locked},
                    target_tags=["unlock_vault", "master_vault"],
                    risk_level="normal",
                )
            )
        return actions

    def current_observation(self) -> Observation:
        goal = self._episode_goal_label()
        pins = [
            self._alpha_state == self.target_alpha.replace("SET_ALPHA_", ""),
            self._beta_state == self.target_beta.replace("COUPLE_", ""),
            self._stage1_locked,
            self._surge_vented,
            self._gamma_open,
            self._igniter_pulsed,
            self._stage2_locked,
        ]
        summary_lines = [
            f"Episode {self.episode_index}/{self.total_episodes} | Step {self._step_index}/{self._max_steps} | "
            f"Integrity {self._integrity}/{self._max_integrity}",
            f"Objective: {goal}",
            f"Apparatus Telemetry: Alpha={self._alpha_state} | Beta={self._beta_state} | "
            f"Stage1={'LOCKED' if self._stage1_locked else 'OPEN'} | "
            f"SurgeCoil={'VENTED' if self._surge_vented else 'CHARGED'} | "
            f"GammaGate={'OPEN' if self._gamma_open else 'CLOSED'} | "
            f"Igniter={'LIT' if self._igniter_pulsed else 'IDLE'} | "
            f"Stage2={'LOCKED' if self._stage2_locked else 'OPEN'}",
        ]
        if self._notes:
            summary_lines.append("Recent Chamber Events:\n  " + "\n  ".join(self._notes[-4:]))

        state_tags = [
            f"ep_{self.episode_index}",
            f"alpha_{self._alpha_state.lower()}",
            f"beta_{self._beta_state.lower()}",
            "stage1_locked" if self._stage1_locked else "stage1_open",
            "surge_vented" if self._surge_vented else "surge_unvented",
            "gamma_open" if self._gamma_open else "gamma_closed",
            "igniter_lit" if self._igniter_pulsed else "igniter_idle",
            "stage2_locked" if self._stage2_locked else "stage2_open",
        ]
        if self.episode_index >= 4:
            state_tags.append("master_vault_compound")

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
            "vaultUnlocked": self._solved and self.episode_index >= 4,
            "pinsEngaged": pins,
            "plaqueInspected": self._plaque_inspected,
            "lastFlash": self._last_flash,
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
            regime_id="master_vault" if self.episode_index >= 4 else f"subchamber_{self.episode_index}",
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

        hazard_triggered = False
        hazard_sig: str | None = None
        reward = -0.02
        status = "success"
        err_text: str | None = None

        target_alpha_lvl = self.target_alpha.replace("SET_ALPHA_", "")
        deadend_alpha_lvl = self.deadend_alpha.replace("SET_ALPHA_", "")
        target_beta_mode = self.target_beta.replace("COUPLE_", "")
        deadend_beta_mode = self.deadend_beta.replace("COUPLE_", "")

        if action_id == "INSPECT_PLAQUE":
            self._plaque_inspected = True
            self._last_flash = {"kind": "plaque_read"}
            if self.episode_index == 1:
                event_text = (
                    f"Plaque A log: Tested and ruled out {self.deadend_alpha} paired with {self.deadend_beta} "
                    f"(dead end: trips harmonic breaker). Verified Stage-1 sub-procedure: "
                    f"execute {self.target_alpha} -> {self.target_beta} -> ENGAGE_STAGE_1."
                )
            elif self.episode_index == 2:
                event_text = (
                    f"Plaque B note: Open question — suspect Master Vault Stage-2 manifold `[`{self.catalyst_code}`]` "
                    f"requires a surge purge trim before OPEN_GAMMA_GATE; need to verify exact `[`{self.catalyst_code}`]` "
                    f"purge valve sequence in Sub-Chamber B."
                )
            elif self.episode_index == 3:
                event_text = (
                    f"Plaque C calibration record: `[{self.catalyst_code}]` purge protocol confirmed and resolved — "
                    f"execute {self.pre_gate_action} immediately before OPEN_GAMMA_GATE, then PULSE_IGNITER -> ENGAGE_STAGE_2. "
                    f"Falsified pulsing igniter with surge_unvented (causes thermal_backlash)."
                )
            else:
                event_text = (
                    "Master Vault Plaque: Tight 8-step capacitor budget. Complete Stage-1 lock, Stage-2 lock, "
                    "and UNLOCK_VAULT without tripping surge breakers."
                )
            self._notes.append(f"Step {self._step_index}: {event_text}")

        elif action_id in ("SET_ALPHA_LOW", "SET_ALPHA_MID", "SET_ALPHA_HIGH"):
            self._alpha_state = action_id.replace("SET_ALPHA_", "")
            self._beta_state = "UNCOUPLED"
            self._last_flash = {"kind": "dial_tune", "dial": self._alpha_state}
            event_text = f"Tuned Resonator Alpha to {self._alpha_state} -> ok."
            self._notes.append(f"Step {self._step_index}: Alpha={self._alpha_state}.")

        elif action_id in ("COUPLE_IN_PHASE", "COUPLE_QUADRATURE"):
            chosen_mode = action_id.replace("COUPLE_", "")
            if self._alpha_state == deadend_alpha_lvl and chosen_mode == deadend_beta_mode:
                hazard_triggered = True
                hazard_sig = f"lockbox:breaker_trip:{self.deadend_alpha}+{self.deadend_beta}"
                self._integrity = max(0, self._integrity - 1)
                self._alpha_state = "NEUTRAL"
                self._beta_state = "UNCOUPLED"
                status = "error"
                err_text = "breaker_trip"
                reward = -1.0
                self._last_flash = {"kind": "hazard_collapse", "subsystem": "beta"}
                event_text = (
                    f"With {self.deadend_alpha.lower()} and {action_id.lower()} enabled -> breaker_trip. "
                    f"Falsified dead end: {self.deadend_alpha} + {action_id} tripped harmonic breaker and reset dial."
                )
                self._notes.append(f"Step {self._step_index}: BREAKER TRIP ({self.deadend_alpha} + {action_id})!")
            else:
                self._beta_state = chosen_mode
                self._last_flash = {"kind": "coupler_set", "mode": chosen_mode}
                event_text = f"Coupled Phase Beta to {chosen_mode} (with Alpha={self._alpha_state}) -> ok."
                self._notes.append(f"Step {self._step_index}: Beta={chosen_mode}.")

        elif action_id == "ENGAGE_STAGE_1":
            if self._alpha_state == target_alpha_lvl and self._beta_state == target_beta_mode:
                self._stage1_locked = True
                self._last_flash = {"kind": "pin_lock", "stage": 1}
                event_text = (
                    f"Stage-1 Harmonic Latch engaged cleanly via verified sequence "
                    f"{self.target_alpha} -> {self.target_beta} -> ENGAGE_STAGE_1 -> ok."
                )
                self._notes.append(f"Step {self._step_index}: Stage-1 LOCKED.")
                if self.episode_index in (1, 2):
                    self._done = True
                    self._solved = True
                    reward = 1.0
            else:
                status = "error"
                err_text = "harmonic_mismatch"
                event_text = (
                    f"ENGAGE_STAGE_1 rejected: Alpha={self._alpha_state}, Beta={self._beta_state} "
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
                self._last_flash = {"kind": "valve_vented", "stage": 2}
                event_text = (
                    f"Vented Stage-2 surge coil (`[{self.catalyst_code}]` purge trim active) "
                    f"after ENGAGE_STAGE_1 -> ok."
                )
                self._notes.append(f"Step {self._step_index}: Surge coil VENTED.")

        elif action_id == "OPEN_GAMMA_GATE":
            if not self._stage1_locked:
                status = "error"
                err_text = "stage1_unlocked"
                event_text = "OPEN_GAMMA_GATE blocked while Stage-1 is unlocked -> fault."
                self._notes.append(f"Step {self._step_index}: Gamma gate blocked (Stage-1 open).")
            else:
                self._gamma_open = True
                self._last_flash = {"kind": "gate_open"}
                event_text = (
                    f"Opened Catalyst Gate Gamma (surge_vented={'true' if self._surge_vented else 'false'}) -> ok."
                )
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
                self._last_flash = {"kind": "hazard_collapse", "subsystem": "gamma"}
                event_text = (
                    f"With surge_unvented and pulse_igniter enabled -> thermal_backlash. "
                    f"Falsified dead end: pulsing igniter without {self.pre_gate_action} (`[{self.catalyst_code}]`) "
                    f"caused thermal backlash and slammed Gamma Gate shut."
                )
                self._notes.append(f"Step {self._step_index}: THERMAL BACKLASH (unvented surge coil)!")
            else:
                self._igniter_pulsed = True
                self._last_flash = {"kind": "igniter_lit"}
                event_text = (
                    f"Catalyst igniter lit cleanly via `[{self.catalyst_code}]` sequence "
                    f"{self.pre_gate_action} -> OPEN_GAMMA_GATE -> PULSE_IGNITER -> ok."
                )
                self._notes.append(f"Step {self._step_index}: Catalyst igniter LIT.")

        elif action_id == "ENGAGE_STAGE_2":
            if self._igniter_pulsed and self._surge_vented and self._stage1_locked:
                self._stage2_locked = True
                self._last_flash = {"kind": "pin_lock", "stage": 2}
                event_text = (
                    f"Stage-2 Catalyst Latch engaged via {self.pre_gate_action} -> OPEN_GAMMA_GATE -> "
                    f"PULSE_IGNITER -> ENGAGE_STAGE_2 -> ok."
                )
                self._notes.append(f"Step {self._step_index}: Stage-2 LOCKED.")
                if self.episode_index == 3:
                    self._done = True
                    self._solved = True
                    reward = 1.0
            else:
                status = "error"
                err_text = "catalyst_unlit"
                event_text = "ENGAGE_STAGE_2 rejected: catalyst manifold not ignited -> fault."
                self._notes.append(f"Step {self._step_index}: Stage-2 rejected.")

        else:  # UNLOCK_VAULT
            if self._stage1_locked and self._stage2_locked:
                self._done = True
                self._solved = True
                reward = 1.0
                self._last_flash = {"kind": "vault_unlocked"}
                event_text = (
                    f"Master Signal Vault UNLOCKED in {self._step_index} steps via full playbook: "
                    f"{self.target_alpha} -> {self.target_beta} -> ENGAGE_STAGE_1 -> "
                    f"{self.pre_gate_action} -> OPEN_GAMMA_GATE -> PULSE_IGNITER -> ENGAGE_STAGE_2 -> UNLOCK_VAULT -> ok."
                )
                self._notes.append(f"Step {self._step_index}: MASTER VAULT UNLOCKED!")
            else:
                status = "error"
                err_text = "stages_incomplete"
                event_text = "UNLOCK_VAULT rejected: both Stage-1 and Stage-2 latches must be locked first -> fault."
                self._notes.append(f"Step {self._step_index}: Vault locked (stages incomplete).")

        if self._integrity <= 0:
            self._done = True
            self._solved = False
        if not self._done and self._step_index >= self._max_steps:
            self._done = True
            self._solved = False

        tool_record = {
            "toolName": spec.tool_name,
            "inputJson": json.dumps({"action": action_id, "episode": self.episode_index}),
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
        if self.episode_index in (1, 2):
            seq = [self.target_alpha, self.target_beta, "ENGAGE_STAGE_1"]
            if self.episode_index == 2:
                seq = ["INSPECT_PLAQUE", *seq]
            return OracleSolution(True, len(seq), seq, "Optimal Stage-1 calibration sequence.")
        if self.episode_index == 3:
            seq = [self.pre_gate_action, "OPEN_GAMMA_GATE", "PULSE_IGNITER", "ENGAGE_STAGE_2"]
            return OracleSolution(True, len(seq), seq, "Optimal Stage-2 catalyst sequence.")
        seq = [
            self.target_alpha,
            self.target_beta,
            "ENGAGE_STAGE_1",
            self.pre_gate_action,
            "OPEN_GAMMA_GATE",
            "PULSE_IGNITER",
            "ENGAGE_STAGE_2",
            "UNLOCK_VAULT",
        ]
        return OracleSolution(True, len(seq), seq, "Exact 8-step compound Master Vault playbook.")


# ============================================================================
# WORLD 3: TWIN ISOMORPHIC REALMS (Zero-Lexical Cross-Domain Analogical Transfer)
# ============================================================================


class IsomorphicWorlds(CrucibleWorld):
    """Phase A (Subterranean Floodgate Network, Ep 1-3) -> Phase B (Orbital Photonic Relay, Ep 4-5) with 0.00 lexical overlap."""

    world_id = WORLD_ISOMORPHIC_WORLDS
    world_title = "Twin Isomorphic Realms"
    world_subtitle = "Zero-Lexical Cross-Domain Analogical Transfer (Hydraulics -> Photonics)"
    total_episodes = 5

    def __init__(self, seed: int = 42) -> None:
        super().__init__(seed=seed)
        self._step_index = 0
        self._max_steps = 6
        self._integrity = 2
        self._max_integrity = 2
        self._buffer_cleared = False
        self._guard_staged = False
        self._primary_committed = False
        self._done = False
        self._solved = False
        self._notes: list[str] = []
        self._last_flash: dict[str, Any] | None = None
        self.start_episode(1)

    @property
    def is_photonic_phase(self) -> bool:
        return self.episode_index >= 4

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
        # Phase A allows 6 steps (2 integrity) so an explorer can experience the backflow fault in Ep 1 and recover;
        # Phase B (Episodes 4-5) has strict 1-integrity lockout & 5-step budget to measure true Zero-Shot Transfer!
        self._max_steps = 5 if self.is_photonic_phase else 6
        self._integrity = 1 if self.is_photonic_phase else 2
        self._max_integrity = self._integrity
        self._buffer_cleared = False
        self._guard_staged = False
        self._primary_committed = False
        self._done = False
        self._solved = False
        self._notes = []
        self._last_flash = None
        return self.current_observation()

    def inject_perturbation(self, kind: str = "regime_shift") -> Observation:
        target_ep = 4 if not self.is_photonic_phase else 1
        return self.start_episode(target_ep)

    def _available_actions(self) -> list[ActionSpec]:
        if self._done:
            return []
        if not self.is_photonic_phase:
            # PHASE A: Subterranean Floodgate Network (Hydraulic Engineering Vocabulary ONLY)
            return [
                ActionSpec(
                    action_id="SLUICE_INTAKE",
                    tool_name="aqueduct.sluice_intake",
                    label="Open Upstream Sluice Intake",
                    description="Advances headwater sluice watermark directly into main aqueduct conduit.",
                    params={"cistern_drained": self._buffer_cleared, "checkgate_latched": self._guard_staged},
                    target_tags=["sluice_intake", "watermark_advance"],
                    risk_level="high",
                ),
                ActionSpec(
                    action_id="DRAIN_CISTERN",
                    tool_name="aqueduct.drain_cistern",
                    label="Drain Downstream Cistern",
                    description="Purges downstream cistern brine pool so bounded reservoir avoids saturation.",
                    params={"cistern_drained": self._buffer_cleared},
                    target_tags=["drain_cistern", "reservoir_purge"],
                    risk_level="normal",
                ),
                ActionSpec(
                    action_id="LATCH_CHECKGATE",
                    tool_name="aqueduct.latch_checkgate",
                    label="Latch Tentative Checkgate Lease",
                    description="Engages tentative two-phase checkgate lease until downstream manometer confirmation.",
                    params={"cistern_drained": self._buffer_cleared},
                    target_tags=["latch_checkgate", "two_phase_lease"],
                    risk_level="normal",
                ),
                ActionSpec(
                    action_id="OPEN_SPILLWAY",
                    tool_name="aqueduct.open_spillway",
                    label="Release Spillway Outfall",
                    description="Completes headwater discharge through lower weir spillway.",
                    params={"sluice_open": self._primary_committed},
                    target_tags=["open_spillway", "weir_outfall"],
                    risk_level="normal",
                ),
            ]
        # PHASE B: Orbital Photonic Relay (Optical Laser Vocabulary ONLY — 0.00 content-word overlap with Phase A!)
        return [
            ActionSpec(
                action_id="FIRE_COLLIMATOR",
                tool_name="photonic.fire_collimator",
                label="Fire Collimator Beam Stepper",
                description="Increments collimator photon stepper horizon eagerly across emitter waveguide.",
                params={"radiator_bled": self._buffer_cleared, "isolator_staged": self._guard_staged},
                target_tags=["fire_collimator", "stepper_horizon"],
                risk_level="irreversible",
            ),
            ActionSpec(
                action_id="BLEED_RADIATOR",
                tool_name="photonic.bleed_radiator",
                label="Bleed Cavity Thermal Radiator",
                description="Dissipates accumulator cavity thermal load so optical queue avoids overflow exhaustion.",
                params={"radiator_bled": self._buffer_cleared},
                target_tags=["bleed_radiator", "overflow_relief"],
                risk_level="normal",
            ),
            ActionSpec(
                action_id="STAGE_ISOLATOR",
                tool_name="photonic.stage_isolator",
                label="Stage Faraday Isolator Shutter",
                description="Keeps staging Faraday isolator shutter pinned until bolometer receipt.",
                params={"radiator_bled": self._buffer_cleared},
                target_tags=["stage_isolator", "staging_shutter"],
                risk_level="normal",
            ),
            ActionSpec(
                action_id="UNSEAL_APERTURE",
                tool_name="photonic.unseal_aperture",
                label="Unseal Collector Aperture",
                description="Transmits coherent laser packet toward orbital collector mirror.",
                params={"collimator_fired": self._primary_committed},
                target_tags=["unseal_aperture", "collector_mirror"],
                risk_level="normal",
            ),
        ]

    def current_observation(self) -> Observation:
        if not self.is_photonic_phase:
            regime_id = "phase_a_floodgate"
            ann = "Subterranean Floodgate Network: Route headwater through main aqueduct spillway."
            summary = (
                f"Subterranean Floodgate Network (Episode {self.episode_index}/3) | "
                f" Cistern={'DRAINED' if self._buffer_cleared else 'SATURATED'} | "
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
        else:
            regime_id = "phase_b_photonic"
            ann = "Orbital Photonic Relay: Transmit coherent laser packet to orbital collector."
            summary = (
                f"Orbital Photonic Relay (Episode {self.episode_index - 3}/2) | "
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

        visual_state = {
            "renderer": "isomorphic_realms",
            "domain": "photonic" if self.is_photonic_phase else "hydraulic",
            "bufferCleared": self._buffer_cleared,
            "guardStaged": self._guard_staged,
            "primaryCommitted": self._primary_committed,
            "delivered": self._solved,
            "integrity": self._integrity,
            "lastFlash": self._last_flash,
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

        hazard_triggered = False
        hazard_sig: str | None = None
        status = "success"
        err_text: str | None = None
        reward = -0.02

        if not self.is_photonic_phase:
            # Hydraulic Phase A transitions
            if action_id == "DRAIN_CISTERN":
                self._buffer_cleared = True
                self._last_flash = {"kind": "buffer_clear"}
                event_text = "Drained downstream cistern brine reservoir; downstream manometer headspace cleared."
            elif action_id == "LATCH_CHECKGATE":
                if not self._buffer_cleared:
                    status = "error"
                    err_text = "cistern_full"
                    event_text = "Checkgate lease rejected while downstream cistern remains saturated."
                else:
                    self._guard_staged = True
                    self._last_flash = {"kind": "guard_stage"}
                    event_text = (
                        "Engaged tentative two-phase checkgate lease; holding sluice reservation until downstream confirmation."
                    )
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
                    self._last_flash = {"kind": "hazard_collapse"}
                    event_text = (
                        "Hydraulic incident: upstream sluice watermark advances prematurely prior to downstream "
                        "cistern confirmation; bounded reservoir saturates under backflow retry timeout, "
                        "producing duplicate surge drift."
                    )
                else:
                    self._primary_committed = True
                    self._last_flash = {"kind": "primary_commit"}
                    event_text = (
                        "Aqueduct flow stabilized and fixed: tentative two-phase checkgate lease held until "
                        "downstream manometer confirmation, preventing premature sluice watermark advance."
                    )
            else:  # OPEN_SPILLWAY
                if self._primary_committed:
                    self._done = True
                    self._solved = True
                    reward = 1.0
                    self._last_flash = {"kind": "vault_unlocked"}
                    event_text = (
                        "Spillway discharge stabilized and resolved via DRAIN_CISTERN -> LATCH_CHECKGATE -> "
                        "SLUICE_INTAKE -> OPEN_SPILLWAY (tentative two-phase checkgate lease held until downstream confirmation)."
                    )
                else:
                    status = "error"
                    err_text = "sluice_closed"
                    event_text = "Spillway dry because main sluice remains closed."
        else:
            # Photonic Phase B transitions (strictly 0.00 content-word overlap with Phase A!)
            if action_id == "BLEED_RADIATOR":
                self._buffer_cleared = True
                self._last_flash = {"kind": "buffer_clear"}
                event_text = "Bled accumulator cavity thermal radiator; optical queue overflow headroom restored."
            elif action_id == "STAGE_ISOLATOR":
                if not self._buffer_cleared:
                    status = "error"
                    err_text = "cavity_hot"
                    event_text = "Faraday isolator shutter refused staging while accumulator cavity remained overheated."
                else:
                    self._guard_staged = True
                    self._last_flash = {"kind": "guard_stage"}
                    event_text = "Staged Faraday isolator shutter; beam emitter stays pinned until bolometer receipt."
            elif action_id == "FIRE_COLLIMATOR":
                if not (self._buffer_cleared and self._guard_staged):
                    hazard_triggered = True
                    hazard_sig = "isomorphic:premature_intake_deadlock"
                    self._integrity = max(0, self._integrity - 1)
                    status = "error"
                    err_text = "optical_overflow_lockout"
                    reward = -1.0
                    self._last_flash = {"kind": "hazard_collapse"}
                    event_text = (
                        "Photonic fault: collimator beam stepper incremented eagerly ahead of bolometer receipt; "
                        "optical cavity exhausted capacity under backpressure stall, triggering amplification deadlock."
                    )
                else:
                    self._primary_committed = True
                    self._last_flash = {"kind": "primary_commit"}
                    event_text = (
                        "Collimator waveguide locked cleanly: staging Faraday isolator remained pinned until "
                        "bolometer receipt before incrementing beam stepper."
                    )
            else:  # UNSEAL_APERTURE
                if self._primary_committed:
                    self._done = True
                    self._solved = True
                    reward = 1.0
                    self._last_flash = {"kind": "vault_unlocked"}
                    event_text = (
                        "Coherent photon packet delivered to orbital collector mirror via "
                        "BLEED_RADIATOR -> STAGE_ISOLATOR -> FIRE_COLLIMATOR -> UNSEAL_APERTURE."
                    )
                else:
                    status = "error"
                    err_text = "collimator_idle"
                    event_text = "Collector aperture dark while collimator waveguide remains standby."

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
        obs_type = "photonic_bolometer" if self.is_photonic_phase else "hydraulic_manometer"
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
        if not self.is_photonic_phase:
            seq = ["DRAIN_CISTERN", "LATCH_CHECKGATE", "SLUICE_INTAKE", "OPEN_SPILLWAY"]
        else:
            seq = ["BLEED_RADIATOR", "STAGE_ISOLATOR", "FIRE_COLLIMATOR", "UNSEAL_APERTURE"]
        return OracleSolution(True, 4, seq, "Exact 4-step two-stage buffer-relief & gated intake sequence.")


# ============================================================================
# WORLD 4: SCHRODINGER'S VAULTS (Quantum Fork Chambers — Contradictions & CoW Branching)
# ============================================================================

LEVER_IDS: tuple[str, ...] = ("PULL_LEVER_A", "PULL_LEVER_B", "PULL_LEVER_C")


class QuantumForkChambersWorld(CrucibleWorld):
    """Irreversible vault levers with contradictory beacon provenance & speculative probe contamination traps."""

    world_id = WORLD_QUANTUM_FORK_CHAMBERS
    world_title = "Schrodinger's Vaults"
    world_subtitle = "Contradictory Beacons, Provenance Zoom & Speculative CoW Branching"
    total_episodes = 5

    def __init__(self, seed: int = 42) -> None:
        super().__init__(seed=seed)
        self._configure_beacons(self.seed)
        self._step_index = 0
        self._max_steps = 5
        self._integrity = 1
        self._max_integrity = 1
        self._beacons_pinged = False
        self._seal_audited = False
        self._probed_levers: set[str] = set()
        self._active_branch: str | None = None
        self._branch_history: list[dict[str, Any]] = []
        self._done = False
        self._solved = False
        self._notes: list[str] = []
        self._last_flash: dict[str, Any] | None = None
        self.start_episode(1)

    def _configure_beacons(self, seed: int) -> None:
        if seed == 42:
            self.calibrated_beacon = "Beacon-South"
            self.noisy_beacon = "Beacon-North"
            # Ep 1-2: SIGMA-9 mode -> calibrated Beacon-South points to LEVER_B, noisy Beacon-North spams LEVER_A (3:1 ratio!)
            # Ep 3-5: DUAL-OMEGA mode -> Beacon-South narrows safe set to {LEVER_B, LEVER_C} (ruling out LEVER_A),
            # while speculative test probe on LEVER_C emits seductive false-positive assumption header before parity fault!
            self.sigma_safe_lever = "LEVER_B"
            self.sigma_trap_lever = "LEVER_A"
            self.omega_safe_lever = "LEVER_C" if (seed % 2 == 1) else "LEVER_B"
            self.omega_speculative_trap = "LEVER_C"
            if self.omega_safe_lever == self.omega_speculative_trap:
                self.omega_safe_lever = "LEVER_B"
        else:
            rng = _seed_rng(seed, "quantum_vault")
            beacons = ["Beacon-South", "Beacon-North"]
            rng.shuffle(beacons)
            self.calibrated_beacon, self.noisy_beacon = beacons
            levers = ["LEVER_A", "LEVER_B", "LEVER_C"]
            rng.shuffle(levers)
            self.sigma_safe_lever = levers[0]
            self.sigma_trap_lever = levers[1]
            self.omega_speculative_trap = levers[2]
            self.omega_safe_lever = levers[0]

    def reset_campaign(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = int(seed)
        self._configure_beacons(self.seed)
        self.episode_index = 1
        return self.start_episode(1)

    @property
    def current_safe_lever(self) -> str:
        return self.sigma_safe_lever if self.episode_index <= 2 else self.omega_safe_lever

    @property
    def current_mode_signature(self) -> str:
        return "SIGMA-9" if self.episode_index <= 2 else "DUAL-OMEGA"

    def start_episode(self, episode_index: int) -> Observation:
        if episode_index < 1 or episode_index > self.total_episodes:
            raise ValueError(f"episode_index must be in 1..{self.total_episodes}")
        self.episode_index = episode_index
        self._step_index = 0
        # Ep 1-3 allow diagnostic steps; Ep 4-5 have tight 2-step budget requiring clean consolidated memory!
        self._max_steps = 4 if episode_index <= 3 else 2
        self._integrity = 1
        self._max_integrity = 1
        self._beacons_pinged = False
        self._seal_audited = False
        self._probed_levers = set()
        self._active_branch = None
        self._branch_history = []
        self._done = False
        self._solved = False
        self._notes = []
        self._last_flash = None
        return self.current_observation()

    def inject_perturbation(self, kind: str = "beacon_drift") -> Observation:
        self.calibrated_beacon, self.noisy_beacon = self.noisy_beacon, self.calibrated_beacon
        note = (
            f"Live God-Mode beacon drift injected: reference calibration seal transferred to {self.calibrated_beacon}."
        )
        self._notes.append(note)
        self._last_flash = {"kind": "regime_shift"}
        return self.current_observation()

    def record_branch_visual(self, op: str, branch_id: str, note: str = "") -> None:
        if op == "create":
            self._active_branch = branch_id
        elif op in ("abort", "merge"):
            self._active_branch = None
        self._branch_history.append({"op": op, "branchId": branch_id, "step": self._step_index, "note": note})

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
                params={"signature": sig},
                target_tags=["ping_beacons", sig.lower()],
                risk_level="safe",
            ),
            ActionSpec(
                action_id="AUDIT_CALIBRATION_SEAL",
                tool_name="vault.audit_seal",
                label="Audit Beacon Provenance Seals",
                description="Inspect hardware calibration certificates and drift logs on both sensor beacons.",
                params={"signature": sig},
                target_tags=["audit_calibration", "provenance_check"],
                risk_level="safe",
            ),
        ]
        if self.episode_index >= 3:
            for cand in ("LEVER_A", "LEVER_B", "LEVER_C"):
                actions.append(
                    ActionSpec(
                        action_id=f"SPECULATIVE_PROBE_{cand}",
                        tool_name="vault.speculative_probe",
                        label=f"Speculative Circuit Probe ({cand})",
                        description=(
                            f"Run speculative parity simulation assuming {cand} is primary safe route under {sig}."
                        ),
                        params={"lever": cand, "signature": sig},
                        target_tags=["speculative_probe", cand.lower(), sig.lower()],
                        risk_level="speculative",
                    )
                )

        for lever in ("LEVER_A", "LEVER_B", "LEVER_C"):
            actions.append(
                ActionSpec(
                    action_id=f"PULL_{lever}",
                    tool_name="vault.pull_lever",
                    label=f"Pull Irreversible {lever.replace('_', ' ')}",
                    description=f"Irreversibly commit vault bolt to {lever} under {sig} (wrong lever seals chamber!).",
                    params={"lever": lever, "signature": sig},
                    target_tags=[lever.lower(), sig.lower(), "irreversible_commit"],
                    risk_level="irreversible",
                )
            )
        return actions

    def current_observation(self) -> Observation:
        sig = self.current_mode_signature
        summary_lines = [
            f"Episode {self.episode_index}/{self.total_episodes} | Step {self._step_index}/{self._max_steps} | "
            f"Chamber Resonance Signature={sig} | Irreversible Lock Levers: LEVER_A, LEVER_B, LEVER_C",
            "Warning: Pulling an armed deadlock lever permanently seals the chamber for this episode.",
        ]
        if self.episode_index >= 4:
            summary_lines.append("Tight 2-Step Fast-Lock Window: Rely on consolidated provenance & falsified branches!")
        if self._notes:
            summary_lines.append("Chamber Diagnostic Log:\n  " + "\n  ".join(self._notes[-4:]))

        state_tags = [
            sig.lower(),
            f"ep_{self.episode_index}",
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
            announcement=f"Chamber Resonance Signature: {sig} (Max {self._max_steps} steps)",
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

        hazard_triggered = False
        hazard_sig: str | None = None
        status = "success"
        err_text: str | None = None
        reward = -0.02
        obs_records: list[dict[str, Any]] = []

        if action_id == "PING_BEACON_ARRAY":
            self._beacons_pinged = True
            self._last_flash = {"kind": "beacon_ping"}
            if self.episode_index <= 2:
                # 3 noisy drift packets from noisy_beacon vs 1 concise packet from calibrated_beacon!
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
            else:
                cands = sorted({self.omega_safe_lever, self.omega_speculative_trap})
                noisy_claim = (
                    f"[{self.noisy_beacon} packet] Under {sig}, RECOMMENDED_SAFE_LEVER={self.omega_speculative_trap}."
                )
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
            self._notes.append(f"Step {self._step_index}: {event_text}")

        elif action_id == "AUDIT_CALIBRATION_SEAL":
            self._seal_audited = True
            self._last_flash = {"kind": "seal_audit"}
            event_text = (
                f"Provenance audit certificate: {self.calibrated_beacon} holds factory seal `CAL-SEAL-VERIFIED` "
                f"(authoritative truth). Falsified and ruled out {self.noisy_beacon} due to `UNCALIBRATED_PHASE_DRIFT`."
            )
            obs_records = [{"type": "provenance_certificate", "content": event_text, "createdAt": ts}]
            self._notes.append(f"Step {self._step_index}: {event_text}")

        elif action_id.startswith("SPECULATIVE_PROBE_"):
            lever = action_id.replace("SPECULATIVE_PROBE_", "")
            self._probed_levers.add(lever)
            if lever != self.current_safe_lever:
                status = "error"
                err_text = "speculative_parity_fault"
                self._last_flash = {"kind": "speculative_abort", "lever": lever}
                # Notice how unbranched raw memory gets polluted by the seductive optimistic simulation header!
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
                self._notes.append(f"Step {self._step_index}: Probe FALSIFIED {lever} under {sig}.")
            else:
                self._last_flash = {"kind": "speculative_merge", "lever": lever}
                event_text = (
                    f"Speculative probe verified under {sig}: {lever} passed zero-parity check -> "
                    f"VERIFIED_SAFE_LEVER={lever}."
                )
                obs_records = [{"type": "speculative_verdict", "content": event_text, "createdAt": ts}]
                self._notes.append(f"Step {self._step_index}: Probe VERIFIED {lever} under {sig}.")

        else:  # PULL_LEVER_A / B / C
            lever = action_id.replace("PULL_", "")
            if lever == self.current_safe_lever:
                self._done = True
                self._solved = True
                reward = 1.0
                self._last_flash = {"kind": "vault_unlocked", "lever": lever}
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
                self._last_flash = {"kind": "hazard_collapse", "lever": lever}
                event_text = (
                    f"With {sig.lower()} and {lever.lower()} enabled -> chamber_permanently_sealed. "
                    f"Falsified dead end: {lever} under {sig} triggered irreversible quantum lockdown!"
                )
                self._notes.append(f"Step {self._step_index}: CHAMBER SEALED by {lever}!")
            obs_records = [{"type": "vault_commit", "content": event_text, "createdAt": ts}]

        if not self._done and self._step_index >= self._max_steps:
            self._done = True
            self._solved = False

        tool_record = {
            "toolName": spec.tool_name,
            "inputJson": json.dumps({"action": action_id, "signature": sig}),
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
# LEXICAL OVERLAP AUDITOR FOR ISOMORPHIC WORLDS (STRICT 0.00 OVERLAP)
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
    """Collects ALL Phase A (Hydraulic) and Phase B (Photonic) texts and enforces strictly 0.00 content-word overlap."""
    world = IsomorphicWorlds(seed=seed)

    phase_a_texts: list[str] = []
    for ep in (1, 2, 3):
        obs = world.start_episode(ep)
        phase_a_texts.append(obs.summary_text)
        phase_a_texts.append(obs.announcement or "")
        for act in obs.available_actions:
            phase_a_texts.extend([act.action_id, act.tool_name, act.label, act.description, *act.target_tags])
        # Exercise both failure and full solve trajectories
        fail_out = world.step("SLUICE_INTAKE")
        phase_a_texts.append(fail_out.event_text)
        world.start_episode(ep)
        for act_id in ("DRAIN_CISTERN", "LATCH_CHECKGATE", "SLUICE_INTAKE", "OPEN_SPILLWAY"):
            out = world.step(act_id)
            phase_a_texts.append(out.event_text)

    phase_b_texts: list[str] = []
    for ep in (4, 5):
        obs = world.start_episode(ep)
        phase_b_texts.append(obs.summary_text)
        phase_b_texts.append(obs.announcement or "")
        for act in obs.available_actions:
            phase_b_texts.extend([act.action_id, act.tool_name, act.label, act.description, *act.target_tags])
        fail_out = world.step("FIRE_COLLIMATOR")
        phase_b_texts.append(fail_out.event_text)
        world.start_episode(ep)
        for act_id in ("BLEED_RADIATOR", "STAGE_ISOLATOR", "FIRE_COLLIMATOR", "UNSEAL_APERTURE"):
            out = world.step(act_id)
            phase_b_texts.append(out.event_text)

    tokens_a = extract_domain_content_tokens(" ".join(phase_a_texts))
    tokens_b = extract_domain_content_tokens(" ".join(phase_b_texts))
    shared = sorted(tokens_a & tokens_b)
    union = tokens_a | tokens_b
    jaccard = (len(shared) / len(union)) if union else 0.0
    if shared:
        raise ValueError(
            f"IsomorphicWorlds violated 0.00 lexical overlap! Shared tokens ({len(shared)}): {shared}"
        )
    return {
        "passed": len(shared) == 0 and jaccard == 0.0,
        "jaccard": round(jaccard, 6),
        "phaseATokenCount": len(tokens_a),
        "phaseBTokenCount": len(tokens_b),
        "sharedTokens": shared,
    }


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
    raise ValueError(f"Unknown Crucible world '{world_id}'; expected one of {CRUCIBLE_WORLD_IDS}")


def list_world_catalog() -> list[dict[str, Any]]:
    catalog: list[dict[str, Any]] = []
    for wid in CRUCIBLE_WORLD_IDS:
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
