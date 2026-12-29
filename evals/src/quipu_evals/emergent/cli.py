from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from ..competitors import COMPETITOR_IDS
from .compiler import SCALE_PRESETS, resolve_scale_config
from .runner import (
    BASELINE_FULL_CONTEXT,
    BASELINE_QUIPU_THINKING_GRAPH,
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
        "--embedding-provider",
        default="openrouter",
        choices=["openrouter", "local", "hash"],
        help="Embedding backend: openrouter, local (LatticeDB 0.24.0 GGUF), or hash",
    )
    parser.add_argument(
        "--embedding-model",
        default="openai/text-embedding-3-small",
        help="Embedding model (omitted for --embedding-provider local unless an explicit GGUF preset/path is given)",
    )
    parser.add_argument(
        "--reranker",
        default="none",
        choices=["none", "local"],
        help="Second-stage cross-encoder reranker: none or local (LatticeDB 0.24.0 GGUF)",
    )
    parser.add_argument(
        "--reranker-model",
        default=None,
        help="Optional local GGUF reranker preset or .gguf path (defaults to ms-marco-minilm)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=16,
        help="Parallel worker concurrency for Quipu extract/consolidate job drains",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=6,
        help="Parallel worker threads for probe answer synthesis & grading",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Skip LLM extract/consolidate/summaries/patterns drains during ingestion (fast raw-memory ablation)",
    )
    parser.add_argument(
        "--full-context-max-tokens",
        type=int,
        default=160000,
        help="Token ceiling before B4_full_context_ceiling triggers overflow policy",
    )
    parser.add_argument(
        "--full-context-overflow",
        default="strict",
        choices=["strict", "truncate_middle", "truncate_tail"],
        help="How B4_full_context_ceiling handles corpus or HTTP 400 context overflow",
    )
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
    parser.add_argument(
        "--include-thinking-graph",
        action="store_true",
        help="Include online pre-quential Sidecar Thinking Graph learner (separate .lattice DB, standard prompt)",
    )
    parser.add_argument(
        "--reader-prompt",
        default="engineered",
        choices=["engineered", "standard", "both"],
        help="Reader system prompt mode: engineered (4-point rubric), standard (minimal assistant), or both",
    )
    parser.add_argument(
        "--no-llm-cache",
        action="store_true",
        help="Bypass local eval chat cache so every LLM call and latency measurement hits the live endpoint",
    )
    parser.add_argument("--llm-judge", action="store_true", help="Blend cached LLM semantic judge into synthesis accuracy")
    parser.add_argument("--offline-ci", action="store_true", help="Run offline retrieval & structure check without network LLM calls")
    parser.add_argument("--quipu-binary", type=Path, default=None, help="Optional explicit path to compiled quipu binary")
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Stream ingestion & wave-drain progress to stderr (auto-enabled at >=500 sessions)",
    )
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
        if args.include_thinking_graph and BASELINE_QUIPU_THINKING_GRAPH not in baselines:
            baselines.append(BASELINE_QUIPU_THINKING_GRAPH)

    show_progress = args.progress if args.progress is not None else (scale_cfg.num_sessions >= 500)

    report = run_emergent_benchmark(
        scale=scale_cfg,
        seed=args.seed,
        baselines=baselines,
        budget_tokens=args.budget_tokens,
        provider=args.provider,
        answer_model=args.model,
        embedding_provider=args.embedding_provider,
        embedding_model=args.embedding_model,
        reranker=args.reranker,
        reranker_model=args.reranker_model,
        use_llm_judge=args.llm_judge,
        offline_ci_mode=args.offline_ci,
        quipu_binary=args.quipu_binary,
        db_dir=args.db_dir,
        max_workers=args.max_workers,
        concurrency=args.concurrency,
        skip_extract=args.skip_extract,
        full_context_max_tokens=args.full_context_max_tokens,
        full_context_overflow=args.full_context_overflow,
        reader_prompt=args.reader_prompt,
        no_llm_cache=args.no_llm_cache,
        progress=show_progress,
    )
    print(format_emergent_leaderboard(report))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
