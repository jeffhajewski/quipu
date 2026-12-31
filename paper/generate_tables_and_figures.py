#!/usr/bin/env python3
"""Programmatically compile publication LaTeX tables and vector figures from frozen JSON benchmark artifacts.

Usage:
    python3 paper/generate_tables_and_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
ARTIFACTS = ROOT / "artifacts"

FROZEN_S2_REPORT = ARTIFACTS / "benchmarks/longitudinal-s2-e2340cf/report.json"
LEIDEN_V2_REPORT = ARTIFACTS / "benchmarks/longitudinal-s2-leiden-v2/report.json"
PERM3_REPORT = ARTIFACTS / "benchmarks/longitudinal-s2-perm3/report.json"
FRONTIER_REPORT = ARTIFACTS / "benchmarks/longitudinal-s2-gpt4o/report.json"
SCALE_REPORTS = {
    s: ARTIFACTS / f"benchmarks/scale-pareto-{s.lower()}/report.json"
    for s in ("S1", "S2", "S3", "S4")
}
LOCOMO_CORE = ARTIFACTS / "sota/locomo/locomo-core-e2340cf/report.json"
LOCOMO_SLEEP = ARTIFACTS / "sota/locomo/locomo-sleep-e2340cf/report.json"
LME_FROZEN = ARTIFACTS / "sota/lme500-rerank-6a40cc1/report.json"
LME_RERANK_V2 = ARTIFACTS / "sota/lme500-rerank-active/report.json"

ARM_SHORT_NAMES = {
    "C4_letta_core_blocks": r"\texttt{C4} Letta / MemGPT Core Blocks",
    "C3_zep_temporal_kg": r"\texttt{C3} Zep / Graphiti Bi-Temporal KG",
    "C1_rolling_summary": r"\texttt{C1} Rolling Summary + Buffer",
    "C2_mem0_fact_store": r"\texttt{C2} Mem0 Atomic Fact Store",
    "B1_flat_hybrid_rag": r"\texttt{B1} Flat Hybrid RAG (BM25 + Dense RRF)",
    "B4_full_context": r"\texttt{B4} Full-Context Window ($\le 185$k tok)",
    "A1_quipu_graph_core": r"\texttt{A1} Quipu Graph Core (No Sleep)",
    "A2_quipu_async_sleep": r"\texttt{A2} Quipu + Consolidative Sleep",
    "A3_global_prompt_scratchpad": r"\texttt{A3} \texttt{A2} + Global Prompt Scratchpad",
    "A4_quipu_synaptic_plasticity": r"\texttt{A4} \texttt{A2} + Bayesian \texttt{SYNAPSE}",
    "A5_quipu_graph_metathink": r"\texttt{A5} Full Quipu (+\texttt{CognitiveCheck})",
}

ORDERED_MAIN_ARMS = (
    "C4_letta_core_blocks",
    "C3_zep_temporal_kg",
    "C1_rolling_summary",
    "C2_mem0_fact_store",
    "B1_flat_hybrid_rag",
    "A1_quipu_graph_core",
    "A4_quipu_synaptic_plasticity",
    "A5_quipu_graph_metathink",
    "A3_global_prompt_scratchpad",
    "A2_quipu_async_sleep",
)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fac(arm: Mapping[str, Any], key: str) -> float:
    return float(((arm.get("byFaculty") or {}).get(key) or {}).get("compositeScore") or 0.0)


def _build_main_s2_table(s2: Mapping[str, Any], v2: Mapping[str, Any] | None) -> str:
    arms = s2.get("arms") or {}
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\caption{\textbf{Held-out \textsc{QuipuBench-Longitudinal} ($S2$, $N=210$ probes across 5 epochs, $B=1{,}150$ tokens, natural dialogue feedback).} Composite score ($[95\%\text{ bootstrap CI}]$), pass rate, signal recall, post-forget leakage rate after mid-stream GDPR/NDA erasures, median local retrieval latency, and per-faculty scores (Causal $d\in\{2..5\}$, Abductive Traps, Belief Drift, Behavioral Contradiction, Hypothesis Unblocking, Apophenia Refusal, and Counterfactual Unlearning). Rows below the dashed rule report the post-freeze \texttt{QuipuMemory} Leiden audit-hub isolation ablation for interactive arms \texttt{A4}/\texttt{A5}.}",
        r"\label{tab:longitudinal_main}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrr|rrrrrrr@{}}",
        r"\toprule",
        r"\textbf{System / Arm} & \textbf{Comp. [95\% CI]} & \textbf{Pass} & \textbf{Rec.} & \textbf{Leak$\downarrow$} & \textbf{$p_{50}$ ms} & \textbf{Caus.} & \textbf{Abd.} & \textbf{Drift} & \textbf{Contr.} & \textbf{Hyp.} & \textbf{Apop.} & \textbf{Unlrn.} \\",
        r"\midrule",
    ]
    for idx, arm_id in enumerate(ORDERED_MAIN_ARMS):
        if arm_id not in arms:
            continue
        if idx == 5:
            lines.append(r"\midrule")
        a = arms[arm_id]
        ci = a.get("compositeBootstrap95") or [a["compositeScore"], a["compositeScore"]]
        leak = float((a.get("forgettingAudit") or {}).get("forgettingLeakageRatePct") or 0.0)
        leak_str = rf"\textbf{{{leak:.1f}\%}}" if leak == 0.0 else rf"\textcolor{{red!75!black}}{{{leak:.1f}\%}}"
        p50 = float((a.get("latencyMs") or {}).get("retrieveP50") or 0.0)
        p50_str = "<1" if p50 < 1.0 else f"{p50:.0f}"
        lines.append(
            f"{ARM_SHORT_NAMES.get(arm_id, arm_id)} & "
            f"\\textbf{{{a['compositeScore']:.2f}}} {{\\scriptsize [{ci[0]:.1f},{ci[1]:.1f}]}} & "
            f"{a['passRatePct']:.1f}\\% & {a['retrievedSignalRecallPct']:.1f}\\% & {leak_str} & {p50_str} & "
            f"{_fac(a, 'compositional_causal_chain'):.1f} & "
            f"{_fac(a, 'abductive_first_person_traps'):.1f} & "
            f"{_fac(a, 'belief_drift_with_catalyst'):.1f} & "
            f"{_fac(a, 'behavioral_contradiction'):.1f} & "
            f"{_fac(a, 'prospective_hypothesis_unblocking'):.1f} & "
            f"{_fac(a, 'apophenia_false_premise'):.1f} & "
            f"{_fac(a, 'counterfactual_unlearning'):.1f} \\\\"
        )

    if v2 is not None:
        v2_arms = v2.get("arms") or {}
        has_v2 = any(k in v2_arms for k in ("A4_quipu_synaptic_plasticity", "A5_quipu_graph_metathink"))
        if has_v2:
            lines.append(r"\midrule")
            for arm_id, tag in (
                ("A4_quipu_synaptic_plasticity", r"\texttt{A4*} +\texttt{QuipuMemory} Leiden Isolation"),
                ("A5_quipu_graph_metathink", r"\texttt{A5*} Full Quipu +\texttt{QuipuMemory} Isolation"),
            ):
                if arm_id not in v2_arms:
                    continue
                a = v2_arms[arm_id]
                ci = a.get("compositeBootstrap95") or [a["compositeScore"], a["compositeScore"]]
                leak = float((a.get("forgettingAudit") or {}).get("forgettingLeakageRatePct") or 0.0)
                leak_str = rf"\textbf{{{leak:.1f}\%}}" if leak == 0.0 else rf"\textcolor{{red!75!black}}{{{leak:.1f}\%}}"
                p50 = float((a.get("latencyMs") or {}).get("retrieveP50") or 0.0)
                lines.append(
                    f"{tag} & "
                    f"\\textbf{{{a['compositeScore']:.2f}}} {{\\scriptsize [{ci[0]:.1f},{ci[1]:.1f}]}} & "
                    f"{a['passRatePct']:.1f}\\% & {a['retrievedSignalRecallPct']:.1f}\\% & {leak_str} & {p50:.0f} & "
                    f"{_fac(a, 'compositional_causal_chain'):.1f} & "
                    f"{_fac(a, 'abductive_first_person_traps'):.1f} & "
                    f"{_fac(a, 'belief_drift_with_catalyst'):.1f} & "
                    f"{_fac(a, 'behavioral_contradiction'):.1f} & "
                    f"{_fac(a, 'prospective_hypothesis_unblocking'):.1f} & "
                    f"{_fac(a, 'apophenia_false_premise'):.1f} & "
                    f"{_fac(a, 'counterfactual_unlearning'):.1f} \\\\"
                )

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def _build_scale_pareto_table(scale_reports: Mapping[str, dict[str, Any] | None]) -> str:
    available = {k: v for k, v in scale_reports.items() if v is not None}
    if not available:
        return "% Scale Pareto runs pending\n"
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\caption{\textbf{Corpus Scaling \& Latency Pareto Analysis ($S1 \to S4$, $37.5\text{k} \to 1.32\text{M}$ tokens).} Sub-second local provenance-graph retrieval (\texttt{A1}/\texttt{A2}) vs.\ Flat Hybrid RAG (\texttt{B1}) and Full-Context Window Stuffing (\texttt{B4}, $\le 185$k tokens).}",
        r"\label{tab:scale_pareto}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"\textbf{Scale (Corpus Tokens)} & \textbf{Arm} & \textbf{Composite} & \textbf{Mean Ctx Tok} & \textbf{Overflow} & \textbf{Retr.\ $p_{50}$ ms} & \textbf{Total $p_{50}$ ms} \\",
        r"\midrule",
    ]
    first = True
    for scale_id in ("S1", "S2", "S3", "S4"):
        rep = available.get(scale_id)
        if rep is None:
            continue
        if not first:
            lines.append(r"\midrule")
        first = False
        corpus_tok = int(rep.get("approxCorpusTokens") or 0)
        arms = rep.get("arms") or {}
        for arm_id in ("B4_full_context", "B1_flat_hybrid_rag", "A1_quipu_graph_core", "A2_quipu_async_sleep"):
            if arm_id not in arms:
                continue
            a = arms[arm_id]
            ctx_tok = float((a.get("contextTokens") or {}).get("mean") or 0.0)
            ovf = float((a.get("contextTokens") or {}).get("windowOverflowPct") or 0.0)
            lat = a.get("latencyMs") or {}
            lines.append(
                f"{scale_id} ({corpus_tok:,}) & {ARM_SHORT_NAMES.get(arm_id, arm_id)} & "
                f"\\textbf{{{a['compositeScore']:.2f}}} & {ctx_tok:,.0f} & {ovf:.0f}\\% & "
                f"{float(lat.get('retrieveP50') or 0.0):.0f} & {float(lat.get('totalP50') or 0.0):.0f} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def _write_accuracy_leakage_svg(s2: Mapping[str, Any], v2: Mapping[str, Any] | None, out_path: Path) -> None:
    arms = dict(s2.get("arms") or {})
    if v2 and "A5_quipu_graph_metathink" in (v2.get("arms") or {}):
        arms["A5_v2"] = v2["arms"]["A5_quipu_graph_metathink"]

    width, height = 720, 420
    pad_l, pad_r, pad_t, pad_b = 75, 40, 40, 60
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def x_pos(leak_pct: float) -> float:
        return pad_l + (min(52.0, max(0.0, leak_pct)) / 52.0) * plot_w

    def y_pos(score: float) -> float:
        return pad_t + plot_h - ((min(72.0, max(34.0, score)) - 34.0) / (72.0 - 34.0)) * plot_h

    palette = {
        "C4_letta_core_blocks": ("#b91c1c", "C4 Letta"),
        "C3_zep_temporal_kg": ("#dc2626", "C3 Zep/Graphiti"),
        "C2_mem0_fact_store": ("#d97706", "C2 Mem0"),
        "C1_rolling_summary": ("#64748b", "C1 Summary"),
        "B1_flat_hybrid_rag": ("#475569", "B1 Flat RAG"),
        "A3_global_prompt_scratchpad": ("#ea580c", "A3 Scratchpad"),
        "A1_quipu_graph_core": ("#0284c7", "A1 Quipu Core"),
        "A4_quipu_synaptic_plasticity": ("#0d9488", "A4 +Synapse"),
        "A5_quipu_graph_metathink": ("#2563eb", "A5 +Metathink"),
        "A2_quipu_async_sleep": ("#059669", "A2 +Sleep"),
        "A5_v2": ("#1d4ed8", "A5* +QuipuMemory"),
    }

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" font-family="Helvetica, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width / 2:.0f}" y="24" text-anchor="middle" font-size="14" font-weight="bold" fill="#0f172a">QuipuBench-Longitudinal (S2): Reasoning Accuracy vs. Post-Forget Leakage</text>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#334155" stroke-width="1.5"/>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#334155" stroke-width="1.5"/>',
        f'<text x="{pad_l + plot_w / 2:.0f}" y="{height - 14}" text-anchor="middle" font-size="12" fill="#1e293b">Post-Forget Leakage Rate (%) — Lower is Better (0% = Provably Compliant)</text>',
        f'<text x="20" y="{pad_t + plot_h / 2:.0f}" text-anchor="middle" font-size="12" fill="#1e293b" transform="rotate(-90 20 {pad_t + plot_h / 2:.0f})">Composite Reasoning Score (N=210)</text>',
    ]
    for tick_x in (0, 10, 20, 30, 40, 50):
        px = x_pos(float(tick_x))
        svg.append(f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + plot_h}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{px:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" font-size="10" fill="#475569">{tick_x}%</text>')
    for tick_y in (35, 45, 55, 65, 70):
        py = y_pos(float(tick_y))
        svg.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + plot_w}" y2="{py:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{pad_l - 10}" y="{py + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{tick_y}</text>')

    label_offsets = {
        "C1_rolling_summary": (10, 4),
        "B1_flat_hybrid_rag": (10, 4),
        "A1_quipu_graph_core": (10, 12),
        "A4_quipu_synaptic_plasticity": (10, 2),
        "A5_quipu_graph_metathink": (10, -8),
        "A2_quipu_async_sleep": (10, -6),
        "A5_v2": (10, -8),
    }
    for arm_id, (color, short_lbl) in palette.items():
        if arm_id not in arms:
            continue
        a = arms[arm_id]
        leak = float((a.get("forgettingAudit") or {}).get("forgettingLeakageRatePct") or 0.0)
        score = float(a["compositeScore"])
        px, py = x_pos(leak), y_pos(score)
        dx, dy = label_offsets.get(arm_id, (10, -6))
        anchor = "end" if leak > 38.0 else "start"
        if anchor == "end":
            dx = -10
        svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>')
        svg.append(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" font-size="10.5" font-weight="600" fill="{color}">{short_lbl} ({score:.1f})</text>')

    svg.append("</svg>\n")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(svg), encoding="utf-8")


def main() -> int:
    s2 = _load_json(FROZEN_S2_REPORT)
    if s2 is None:
        raise SystemExit(f"Missing primary frozen S2 report at {FROZEN_S2_REPORT}")
    v2 = _load_json(LEIDEN_V2_REPORT)
    scales = {k: _load_json(p) for k, p in SCALE_REPORTS.items()}

    out_tex = PAPER_DIR / "generated_tables.tex"
    chunks = [
        "% Auto-generated by paper/generate_tables_and_figures.py — DO NOT EDIT MANUALLY",
        _build_main_s2_table(s2, v2),
        _build_scale_pareto_table(scales),
    ]
    out_tex.write_text("\n".join(chunks), encoding="utf-8")
    _write_accuracy_leakage_svg(s2, v2, FIG_DIR / "fig1_accuracy_vs_leakage.svg")
    print(f"Wrote {out_tex} and {FIG_DIR / 'fig1_accuracy_vs_leakage.svg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
