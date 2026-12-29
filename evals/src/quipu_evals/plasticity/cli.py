from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from ..competitors import COMPETITOR_IDS
from .runner import (
    ARM_FULL_CONTEXT,
    PLASTICITY_ARMS,
    format_plasticity_leaderboard,
    run_plasticity_benchmark,
)
from .stream import PLASTICITY_SCALES, resolve_plasticity_scale


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the Quipu Synaptic Plasticity / Conversational Experience Stream Benchmark."
    )
    parser.add_argument("--scale", default="P1", choices=sorted(PLASTICITY_SCALES))
    parser.add_argument("--haystack", type=int, default=None, help="Override Phase-0 seed session count")
    parser.add_argument("--interference", type=int, default=None, help="Override Phase-2 interference session count")
    parser.add_argument("--seed", type=int, default=42)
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
    parser.add_argument("--arms", default=None, help="Optional comma-separated arm/competitor IDs to run")
    parser.add_argument(
        "--include-competitors",
        action="store_true",
        help="Include canonical competitor architectures (Rolling Summary, Mem0, Zep KG, Letta Core Blocks)",
    )
    parser.add_argument(
        "--include-full-context",
        action="store_true",
        help="Include brute-force full-context ceiling arm",
    )
    parser.add_argument("--offline-ci", action="store_true", help="Run zero-network CI plasticity test against Zig daemon")
    parser.add_argument("--quipu-binary", type=Path, default=None, help="Optional explicit path to compiled quipu binary")
    parser.add_argument("--db-dir", type=Path, default=None, help="Optional directory to cache Phase-0 .lattice seed DB")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    cfg = resolve_plasticity_scale(
        args.scale,
        haystack_sessions=args.haystack,
        interference_sessions=args.interference,
    )
    if args.arms:
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    else:
        arms = list(PLASTICITY_ARMS)
        if args.include_competitors:
            for cid in COMPETITOR_IDS:
                if cid not in arms:
                    arms.append(cid)
        if args.include_full_context and ARM_FULL_CONTEXT not in arms:
            arms.append(ARM_FULL_CONTEXT)

    report = run_plasticity_benchmark(
        scale=cfg,
        seed=args.seed,
        arms=arms,
        provider=args.provider,
        answer_model=args.model,
        embedding_provider=args.embedding_provider,
        embedding_model=args.embedding_model,
        reranker=args.reranker,
        reranker_model=args.reranker_model,
        offline_ci_mode=args.offline_ci,
        quipu_binary=args.quipu_binary,
        db_dir=args.db_dir,
    )
    print(format_plasticity_leaderboard(report))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
