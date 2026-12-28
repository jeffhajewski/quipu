from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from ..competitors import COMPETITOR_IDS
from .compiler import SCALE_PRESETS, resolve_scale_config
from .runner import (
    BASELINE_FULL_CONTEXT,
    EMERGENT_BASELINES,
    format_emergent_leaderboard,
    run_emergent_benchmark,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the Quipu Emergent Brain & Wall-Glyph Path-Memory Benchmark (S1 -> S4 scaling)."
    )
    parser.add_argument("--scale", default="S2", choices=sorted(SCALE_PRESETS), help="Difficulty scale tier (S1=1x .. S4=1000x)")
    parser.add_argument("--sessions", type=int, default=None, help="Override total session count")
    parser.add_argument("--confounders", type=int, default=None, help="Override adversarial confounders per probe")
    parser.add_argument("--obliqueness", type=int, default=None, choices=[1, 2, 3], help="Clue obliqueness level (1..3)")
    parser.add_argument("--room-noise", type=int, default=None, help="Ambient distractor density per symbolic maze chamber")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget-tokens", type=int, default=1050)
    parser.add_argument("--provider", default="openrouter")
    parser.add_argument("--model", default="anthropic/claude-haiku-4.5")
    parser.add_argument(
        "--baselines",
        default=None,
        help="Optional comma-separated baseline/competitor IDs to run",
    )
    parser.add_argument(
        "--include-competitors",
        action="store_true",
        help="Include canonical competitor architectures (Rolling Summary, Mem0, Zep KG, Letta Core Blocks)",
    )
    parser.add_argument("--include-full-context", action="store_true", help="Include brute-force full-context ceiling baseline")
    parser.add_argument("--llm-judge", action="store_true", help="Blend cached LLM semantic judge into synthesis accuracy")
    parser.add_argument("--offline-ci", action="store_true", help="Run offline retrieval & structure check without network LLM calls")
    parser.add_argument("--db-dir", type=Path, default=None, help="Optional directory to persist Quipu .lattice stores")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report output path")
    args = parser.parse_args(argv)

    scale_cfg = resolve_scale_config(
        args.scale,
        num_sessions=args.sessions,
        confounders_per_probe=args.confounders,
        obliqueness=args.obliqueness,
        room_noise_density=args.room_noise,
    )
    if args.baselines:
        baselines = [b.strip() for b in args.baselines.split(",") if b.strip()]
    else:
        baselines = list(EMERGENT_BASELINES)
        if args.include_competitors:
            for cid in COMPETITOR_IDS:
                if cid not in baselines:
                    baselines.append(cid)
        if args.include_full_context and BASELINE_FULL_CONTEXT not in baselines:
            baselines.append(BASELINE_FULL_CONTEXT)

    report = run_emergent_benchmark(
        scale=scale_cfg,
        seed=args.seed,
        baselines=baselines,
        budget_tokens=args.budget_tokens,
        provider=args.provider,
        answer_model=args.model,
        use_llm_judge=args.llm_judge,
        offline_ci_mode=args.offline_ci,
        db_dir=args.db_dir,
    )
    print(format_emergent_leaderboard(report))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
