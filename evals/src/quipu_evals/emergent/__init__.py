"""Quipu Emergent Brain & Symbolic Path-Memory Benchmark (`quipu_emergent`).

Evaluates whether a memory & thinking system produces answers *more than the sum
of their parts* across longitudinal lived experience and spatial/symbolic paths,
scaling parametrically across 3+ orders of magnitude (`S1` -> `S4`).
"""

from .compiler import (
    EMERGENT_FACULTIES,
    SCALE_PRESETS,
    CompiledCorpus,
    EmergentProbe,
    EmergentSession,
    ScaleConfig,
    compile_emergent_corpus,
    resolve_scale_config,
)
from .graders import (
    ProbeEvaluation,
    grade_emergent_response,
    parse_structured_brain_response,
)
from .runner import (
    EMERGENT_BASELINES,
    format_emergent_leaderboard,
    run_emergent_benchmark,
)

__all__ = [
    "EMERGENT_BASELINES",
    "EMERGENT_FACULTIES",
    "SCALE_PRESETS",
    "CompiledCorpus",
    "EmergentProbe",
    "EmergentSession",
    "ProbeEvaluation",
    "ScaleConfig",
    "compile_emergent_corpus",
    "format_emergent_leaderboard",
    "grade_emergent_response",
    "parse_structured_brain_response",
    "resolve_scale_config",
    "run_emergent_benchmark",
]
