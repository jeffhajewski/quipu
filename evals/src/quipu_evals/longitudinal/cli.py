"""CLI entry point for `QuipuBench-Longitudinal` (`python -m quipu_evals.longitudinal.cli`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .compiler import LONGITUDINAL_FACULTIES, LONGITUDINAL_SCALE_PRESETS, resolve_longitudinal_scale
from .runner import format_longitudinal_report, run_longitudinal_benchmark


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run QuipuBench-Longitudinal (5-epoch multi-hop, confounder, metathinking & unlearning benchmark)."
    )
    parser.add_argument("--scale", default="S2", choices=sorted(LONGITUDINAL_SCALE_PRESETS))
    parser.add_argument("--sessions", type=int, default=None, help="Override total session count")
    parser.add_argument("--confounders", type=int, default=None, help="Override confounders per probe")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--permutations", type=int, default=1, help="Stream permutations per arm")
    parser.add_argument(
        "--arms",
        default=None,
        help="Comma-separated arm IDs or aliases (e.g. B1,A1,A2,A3,A4,A5,C1,C2,C3,C4)",
    )
    parser.add_argument("--include-competitors", action="store_true", help="Include C1..C4 external competitors")
    parser.add_argument("--budget-tokens", type=int, default=1150)
    parser.add_argument(
        "--feedback-mode",
        default="natural",
        choices=["natural", "oracle"],
        help="Primary 'natural' uses realistic human follow-up turns; 'oracle' is upper-bound ablation only",
    )
    parser.add_argument("--fast-plan", action="store_true", help="Enable confidence-gated options.fastPlan")
    parser.add_argument("--provider", default="openrouter")
    parser.add_argument("--model", default="anthropic/claude-haiku-4.5")
    parser.add_argument(
        "--expand-model",
        default=None,
        help="Optional fast model for Quipu UnifiedQueryPlan (--expand-model passed to daemon)",
    )
    parser.add_argument(
        "--embedding-provider",
        default="local",
        choices=["openrouter", "local", "hash"],
    )
    parser.add_argument("--embedding-model", default="openai/text-embedding-3-small")
    parser.add_argument("--reranker", default="local", choices=["none", "local"])
    parser.add_argument("--reranker-model", default=None)
    parser.add_argument("--reader-prompt", default="engineered", choices=["engineered", "standard"])
    parser.add_argument("--llm-judge", action="store_true")
    parser.add_argument("--offline-ci", action="store_true")
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--no-llm-cache", action="store_true")
    parser.add_argument("--quipu-binary", type=Path, default=None)
    parser.add_argument("--db-dir", type=Path, default=None)
    parser.add_argument("--faculties", nargs="+", choices=list(LONGITUDINAL_FACULTIES), default=None)
    parser.add_argument("--max-probes-per-epoch", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--output", type=Path, default=None)

    args = parser.parse_args(argv)
    scale_cfg = resolve_longitudinal_scale(
        args.scale,
        num_sessions=args.sessions,
        confounders_per_probe=args.confounders,
    )
    report = run_longitudinal_benchmark(
        scale=scale_cfg,
        seed=args.seed,
        arms=args.arms,
        include_competitors=args.include_competitors,
        permutations=args.permutations,
        budget_tokens=args.budget_tokens,
        feedback_mode=args.feedback_mode,
        fast_plan=args.fast_plan,
        provider=args.provider,
        answer_model=args.model,
        expand_model=args.expand_model,
        embedding_provider=args.embedding_provider,
        embedding_model=args.embedding_model,
        reranker=args.reranker,
        reranker_model=args.reranker_model,
        reader_prompt=args.reader_prompt,
        use_llm_judge=args.llm_judge,
        offline_ci_mode=args.offline_ci,
        skip_extract=args.skip_extract,
        no_llm_cache=args.no_llm_cache,
        quipu_binary=args.quipu_binary,
        db_dir=args.db_dir,
        faculties=args.faculties,
        max_probes_per_epoch=args.max_probes_per_epoch,
        concurrency=args.concurrency,
    )
    print(format_longitudinal_report(report))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
