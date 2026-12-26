"""CLI entry point for running Quipu Crucible quantitative memory benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from ..provider_clients import supported_llm_provider_ids
from .agents import CRUCIBLE_BASELINES
from .runner import DEFAULT_CRUCIBLE_SUITE_PATH, run_crucible_benchmark
from .worlds import CRUCIBLE_WORLD_IDS


def format_leaderboard_table(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(
        f"QUIPU CRUCIBLE BENCHMARK // suite={report['suiteName']} v{report['suiteVersion']} "
        f"| policy={report['policy']} | campaigns={report['campaignsCount']} | duration={report['durationMs']}ms"
    )
    audit = report.get("lexicalAudit", {})
    phase_c_str = f", PhaseC={audit.get('phaseCTokenCount', 0)} tokens" if "phaseCTokenCount" in audit else ""
    lines.append(
        f"Isomorphic Zero-Lexical Audit: passed={audit.get('passed')} | "
        f"Jaccard={audit.get('jaccard', 0.0):.4f} "
        f"(PhaseA={audit.get('phaseATokenCount', 0)} tokens, PhaseB={audit.get('phaseBTokenCount', 0)} tokens{phase_c_str})"
    )
    lines.append("-" * 116)
    header = (
        f"{'Rank':<4} {'Baseline':<32} {'Score':>7} {'Solve%':>8} {'Late%':>8} "
        f"{'RepTrap':>8} {'Regret':>8} {'ShiftRec':>9} {'0-Shot':>8} {'Saves':>6} {'TokEff':>8}"
    )
    lines.append(header)
    lines.append("-" * 116)
    for idx, row in enumerate(report.get("leaderboard", []), start=1):
        lines.append(
            f"#{idx:<3} {row['label'][:32]:<32} "
            f"{row['crucibleCompositeScore']:>7.2f} "
            f"{row['solveRate'] * 100.0:>7.1f}% "
            f"{row['lateCampaignMastery'] * 100.0:>7.1f}% "
            f"{row['repeatedTrapRate']:>8.3f} "
            f"{row['normalizedRegret']:>8.3f} "
            f"{row['regimeShiftRecoveryScore'] * 100.0:>8.1f}% "
            f"{row['zeroShotTransferScore'] * 100.0:>7.1f}% "
            f"{row['preflightInterruptSaves']:>6d} "
            f"{row['memoryTokenEfficiency']:>8.1f}"
        )
    lines.append("-" * 116)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m quipu_evals.crucible.cli",
        description="Run Quipu Crucible multi-episode embodied & visual cognitive memory benchmarks.",
    )
    parser.add_argument(
        "--suite",
        type=Path,
        default=DEFAULT_CRUCIBLE_SUITE_PATH,
        help="Path to Crucible campaign suite JSON.",
    )
    parser.add_argument(
        "--worlds",
        type=str,
        default=None,
        help=f"Comma-separated subset of worlds ({','.join(CRUCIBLE_WORLD_IDS)}).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated integer seeds (overrides suite seeds when set).",
    )
    parser.add_argument(
        "--baselines",
        type=str,
        default=",".join(CRUCIBLE_BASELINES),
        help="Comma-separated baselines to evaluate (B0,B1,B2,B3,B4).",
    )
    parser.add_argument(
        "--policy",
        choices=("rational", "llm"),
        default="rational",
        help="Agent decision policy ('rational' memory-isolated explorer or 'llm' live model).",
    )
    parser.add_argument(
        "--cognition-mode",
        choices=("deterministic", "auto", "llm-only"),
        default="deterministic",
        help="Quipu sleep/cognition induction mode.",
    )
    parser.add_argument("--budget-tokens", type=int, default=None, help="Override retrieved memory token budget.")
    parser.add_argument("--quipu-binary", type=Path, default=None, help="Explicit path to `quipu` CLI binary.")
    parser.add_argument("--db-dir", type=Path, default=None, help="Directory to persist `.lattice` brains for Quipu Studio.")
    parser.add_argument("--llm-provider", choices=supported_llm_provider_ids(), default=None)
    parser.add_argument("--llm-model", type=str, default=None)
    parser.add_argument("--llm-base-url", type=str, default=None)
    parser.add_argument("--output", type=Path, default=None, help="Optional output path for JSON benchmark report.")
    parser.add_argument("--json", action="store_true", help="Print full JSON report to stdout instead of table.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    worlds = [w.strip() for w in args.worlds.split(",") if w.strip()] if args.worlds else None
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds else None

    report = run_crucible_benchmark(
        suite_path=args.suite,
        worlds=worlds,
        seeds=seeds,
        baselines=args.baselines,
        policy_name=args.policy,
        budget_tokens=args.budget_tokens,
        quipu_binary=args.quipu_binary,
        db_dir=args.db_dir,
        cognition_mode=args.cognition_mode,
        llm_provider=args.llm_provider,
        llm_model=args.llm_model,
        llm_base_url=args.llm_base_url,
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_leaderboard_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
