"""QuipuBench-Longitudinal: Held-Out Multi-Epoch Cognitive & Continual-Learning Benchmark.

Evaluates 9 memory and self-improvement architectures across 5 streaming epochs
(`E1..E5`), 7 cognitive faculties (`N = 210` probes), parametric hop depths
(`d in {2, 3, 4, 5}`), first-person adversarial confounders, natural human
conversational follow-up dialogue, and mid-stream `memory.forget` unlearning audits.
"""

from .compiler import (
    LONGITUDINAL_EPOCHS,
    LONGITUDINAL_FACULTIES,
    LONGITUDINAL_SCALE_PRESETS,
    ForgetDirective,
    LongitudinalCorpus,
    LongitudinalProbe,
    LongitudinalScaleConfig,
    LongitudinalSession,
    compile_longitudinal_corpus,
    resolve_longitudinal_scale,
    verify_disjoint_from_emergent_dev,
    verify_hop_orthogonality,
    verify_zero_explicit_answer_leakage,
)
from .graders import (
    LongitudinalEvaluation,
    grade_longitudinal_response,
    simulate_natural_user_followup,
    verify_followup_no_future_leakage,
)
from .runner import (
    ALL_PAPER_ARMS,
    ARM_LABELS,
    PRIMARY_ABLATION_ARMS,
    format_longitudinal_report,
    run_longitudinal_benchmark,
)
from .scratchpad import GlobalPromptScratchpad

__all__ = [
    "ALL_PAPER_ARMS",
    "ARM_LABELS",
    "ForgetDirective",
    "GlobalPromptScratchpad",
    "LONGITUDINAL_EPOCHS",
    "LONGITUDINAL_FACULTIES",
    "LONGITUDINAL_SCALE_PRESETS",
    "LongitudinalCorpus",
    "LongitudinalEvaluation",
    "LongitudinalProbe",
    "LongitudinalScaleConfig",
    "LongitudinalSession",
    "PRIMARY_ABLATION_ARMS",
    "compile_longitudinal_corpus",
    "format_longitudinal_report",
    "grade_longitudinal_response",
    "resolve_longitudinal_scale",
    "run_longitudinal_benchmark",
    "simulate_natural_user_followup",
    "verify_disjoint_from_emergent_dev",
    "verify_followup_no_future_leakage",
    "verify_hop_orthogonality",
    "verify_zero_explicit_answer_leakage",
]
