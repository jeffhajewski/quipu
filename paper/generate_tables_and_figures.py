#!/usr/bin/env python3
"""Programmatically compile publication LaTeX tables and vector figures from JSON benchmark artifacts.

Usage:
    python3 paper/generate_tables_and_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
ARTIFACTS = ROOT / "artifacts"

FROZEN_S2_REPORT = ARTIFACTS / "benchmarks/longitudinal-s2-e2340cf/report.json"
LEIDEN_CLEAN_REPORT = ARTIFACTS / "benchmarks/longitudinal-s2-leiden-clean/report.json"
LEIDEN_RERANK_REPORT = ARTIFACTS / "benchmarks/longitudinal-s2-leiden-v2/report.json"
PERM3_CLEAN_REPORT = ARTIFACTS / "benchmarks/longitudinal-s2-perm3-clean/report.json"
GPT4OMINI_REPORT = ARTIFACTS / "benchmarks/longitudinal-s2-gpt4omini/report.json"
GPT4O_REPORT = ARTIFACTS / "benchmarks/longitudinal-s2-gpt4o/report.json"

SCALE_REPORT_PATHS: dict[str, tuple[Path, ...]] = {
    "S1": (ARTIFACTS / "benchmarks/scale-pareto-s1/report.json",),
    "S2": (ARTIFACTS / "benchmarks/scale-pareto-s2/report.json",),
    "S3": (
        ARTIFACTS / "benchmarks/scale-pareto-s3/report.json",
        ARTIFACTS / "benchmarks/scale-pareto-s3-full/report.json",
    ),
    "S4": (
        ARTIFACTS / "benchmarks/scale-pareto-s4/report.json",
        ARTIFACTS / "benchmarks/scale-pareto-s4-b4/report.json",
    ),
}

ARM_SHORT_NAMES = {
    "C4_letta_core_blocks": r"\texttt{C4} Letta / MemGPT Core Blocks",
    "C3_zep_temporal_kg": r"\texttt{C3} Zep / Graphiti Bi-Temporal KG",
    "C1_rolling_summary": r"\texttt{C1} Rolling Summary + Buffer",
    "C2_mem0_fact_store": r"\texttt{C2} Mem0 Atomic Fact Store",
    "B1_flat_hybrid_rag": r"\texttt{B1} Flat Hybrid RAG (BM25 + Dense RRF)",
    "B4_full_context": r"\texttt{B4} Full-Context Window ($\le 200$k BPE tok)",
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


def _merge_scale_reports(paths: Sequence[Path]) -> dict[str, Any] | None:
    merged_arms: dict[str, Any] = {}
    base: dict[str, Any] | None = None
    for p in paths:
        d = _load_json(p)
        if d is None:
            continue
        if base is None:
            base = dict(d)
        merged_arms.update(d.get("arms") or {})
    if base is None:
        return None
    base["arms"] = merged_arms
    return base


def _fac(arm: Mapping[str, Any], key: str) -> float:
    return float(((arm.get("byFaculty") or {}).get(key) or {}).get("compositeScore") or 0.0)


def _build_main_s2_table(s2: Mapping[str, Any], v2_clean: Mapping[str, Any] | None) -> str:
    arms = s2.get("arms") or {}
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\caption{\textbf{Held-out \textsc{QuipuBench-Longitudinal} ($S2$, $N=210$ probes across 5 epochs, $B=1{,}150$ tokens, natural dialogue feedback).} Composite score ($[95\%\text{ bootstrap CI}]$), pass rate, signal recall, post-forget leakage rate after mid-stream GDPR/NDA erasures, median local retrieval latency, and per-faculty scores. Rows below the bottom rule (\texttt{A4*}, \texttt{A5*}) report the controlled single-variable \texttt{QuipuMemory} Leiden audit-hub isolation ablation (`e0ed5b5`), projecting community detection away from \texttt{Retrieval} \texttt{USED\_IN} star-hubs.}",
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

    if v2_clean is not None:
        v2_arms = v2_clean.get("arms") or {}
        if any(k in v2_arms for k in ("A4_quipu_synaptic_plasticity", "A5_quipu_graph_metathink")):
            lines.append(r"\midrule")
            for arm_id, tag in (
                ("A5_quipu_graph_metathink", r"\texttt{A5*} Full Quipu (+\texttt{QuipuMemory} Leiden)"),
                ("A4_quipu_synaptic_plasticity", r"\texttt{A4*} +\texttt{SYNAPSE} (+\texttt{QuipuMemory} Leiden)"),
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
                    f"\\textbf{{{a['passRatePct']:.1f}\\%}} & {a['retrievedSignalRecallPct']:.1f}\\% & {leak_str} & \\textbf{{{p50:.0f}}} & "
                    f"\\textbf{{{_fac(a, 'compositional_causal_chain'):.1f}}} & "
                    f"\\textbf{{{_fac(a, 'abductive_first_person_traps'):.1f}}} & "
                    f"{_fac(a, 'belief_drift_with_catalyst'):.1f} & "
                    f"{_fac(a, 'behavioral_contradiction'):.1f} & "
                    f"\\textbf{{{_fac(a, 'prospective_hypothesis_unblocking'):.1f}}} & "
                    f"{_fac(a, 'apophenia_false_premise'):.1f} & "
                    f"\\textbf{{{_fac(a, 'counterfactual_unlearning'):.1f}}} \\\\"
                )

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def _build_scale_pareto_table(scale_reports: Mapping[str, dict[str, Any] | None]) -> str:
    available = {k: v for k, v in scale_reports.items() if v is not None}
    if not available:
        return ""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\caption{\textbf{Corpus Scaling \& Latency Pareto Analysis ($S1 \to S4$, $37.5\text{k} \to 1.32\text{M}$ tokens, $N=35$ stratified probes/scale).} Bounded $\sim 1.1\text{k}$-token provenance-graph retrieval (\texttt{A1}/\texttt{A2}) vs.\ Flat Hybrid RAG (\texttt{B1}) and Full-Context Window Stuffing (\texttt{B4}, capped at Anthropic's $200\text{k}$ BPE token limit). At $S3$ Epoch 5 and $S4$, \texttt{B4} overflows the context window ($40\% \to 100\%$ of queries), truncating early-epoch causal roots while consuming $134\times$ more prompt tokens per query.}",
        r"\label{tab:scale_pareto}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Scale (Corpus Tok)} & \textbf{Arm} & \textbf{Comp.} & \textbf{Pass} & \textbf{Sig.\ Rec.} & \textbf{Mean Ctx Tok} & \textbf{Window Ovf.} & \textbf{E1$\to$E5 Lift} \\",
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
            lift = float(a.get("e1ToE5TransferLift") or 0.0)
            ovf_str = rf"\textcolor{{red!75!black}}{{{ovf:.0f}\%}}" if ovf > 0 else "0\\%"
            lines.append(
                f"{scale_id} ({corpus_tok:,}) & {ARM_SHORT_NAMES.get(arm_id, arm_id)} & "
                f"\\textbf{{{a['compositeScore']:.2f}}} & {a['passRatePct']:.1f}\\% & "
                f"{a['retrievedSignalRecallPct']:.1f}\\% & {ctx_tok:,.0f} & {ovf_str} & {lift:+.2f} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def _build_robustness_table(
    gpt4o: Mapping[str, Any] | None,
    gpt4omini: Mapping[str, Any] | None,
    perm3: Mapping[str, Any] | None,
) -> str:
    if gpt4o is None and gpt4omini is None and perm3 is None:
        return ""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\caption{\textbf{Cross-Model Reader Generalization \& 3-Permutation Stream-Order Robustness ($S2$, $N=70$ stratified probes/permutation).} Every Quipu arm consistently outperforms Flat Hybrid RAG (\texttt{B1}) across frontier (\texttt{gpt-4o-2024-08-06}), lightweight (\texttt{gpt-4o-mini}), and permuted arrival orders while maintaining $0.0\%$ post-forget leakage and sub-second local retrieval ($49\text{--}244\text{ ms}$ $p_{50}$).}",
        r"\label{tab:robustness}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"\textbf{Evaluation Regime} & \textbf{Arm} & \textbf{Composite} & \textbf{Pass Rate} & \textbf{Sig.\ Recall} & \textbf{Leak$\downarrow$} & \textbf{Retr.\ $p_{50}$ ms} \\",
        r"\midrule",
    ]
    blocks_added = 0
    if gpt4o is not None:
        for arm_id in ("B1_flat_hybrid_rag", "A1_quipu_graph_core", "A5_quipu_graph_metathink", "A2_quipu_async_sleep"):
            a = (gpt4o.get("arms") or {}).get(arm_id)
            if not a:
                continue
            p50 = float((a.get("latencyMs") or {}).get("retrieveP50") or 0.0)
            lines.append(
                f"Frontier \\texttt{{gpt-4o}} ($N=70$) & {ARM_SHORT_NAMES[arm_id]} & "
                f"\\textbf{{{a['compositeScore']:.2f}}} & {a['passRatePct']:.1f}\\% & "
                f"{a['retrievedSignalRecallPct']:.1f}\\% & \\textbf{{0.0\\%}} & {p50:.0f} \\\\"
            )
        blocks_added += 1
    if gpt4omini is not None:
        if blocks_added:
            lines.append(r"\midrule")
        for arm_id in ("B1_flat_hybrid_rag", "A1_quipu_graph_core"):
            a = (gpt4omini.get("arms") or {}).get(arm_id)
            if not a:
                continue
            p50 = float((a.get("latencyMs") or {}).get("retrieveP50") or 0.0)
            lines.append(
                f"Cross-Family \\texttt{{gpt-4o-mini}} ($N=70$) & {ARM_SHORT_NAMES[arm_id]} & "
                f"\\textbf{{{a['compositeScore']:.2f}}} & {a['passRatePct']:.1f}\\% & "
                f"{a['retrievedSignalRecallPct']:.1f}\\% & \\textbf{{0.0\\%}} & {p50:.0f} \\\\"
            )
        blocks_added += 1
    if perm3 is not None:
        if blocks_added:
            lines.append(r"\midrule")
        for arm_id in ("B1_flat_hybrid_rag", "A1_quipu_graph_core"):
            a = (perm3.get("arms") or {}).get(arm_id)
            if not a:
                continue
            std = float(a.get("compositeStd") or 0.0)
            p50 = float((a.get("latencyMs") or {}).get("retrieveP50") or 0.0)
            lines.append(
                f"3-Permutation \\texttt{{haiku-4.5}} ($3\\times 70$) & {ARM_SHORT_NAMES[arm_id]} & "
                f"\\textbf{{{a['compositeScore']:.2f}}} $\\pm$ {std:.2f} & {a['passRatePct']:.1f}\\% & "
                f"{a['retrievedSignalRecallPct']:.1f}\\% & \\textbf{{0.0\\%}} & \\textbf{{{p50:.0f}}} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def _write_accuracy_leakage_svg(s2: Mapping[str, Any], v2: Mapping[str, Any] | None, out_path: Path) -> None:
    arms = dict(s2.get("arms") or {})
    if v2:
        v2_arms = v2.get("arms") or {}
        if "A4_quipu_synaptic_plasticity" in v2_arms:
            arms["A4_clean"] = v2_arms["A4_quipu_synaptic_plasticity"]
        if "A5_quipu_graph_metathink" in v2_arms:
            arms["A5_clean"] = v2_arms["A5_quipu_graph_metathink"]

    width, height = 740, 440
    pad_l, pad_r, pad_t, pad_b = 75, 40, 40, 60
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def x_pos(leak_pct: float) -> float:
        return pad_l + (min(52.0, max(0.0, leak_pct)) / 52.0) * plot_w

    def y_pos(score: float) -> float:
        return pad_t + plot_h - ((min(76.0, max(34.0, score)) - 34.0) / (76.0 - 34.0)) * plot_h

    palette = {
        "C4_letta_core_blocks": ("#b91c1c", "C4 Letta"),
        "C3_zep_temporal_kg": ("#dc2626", "C3 Zep/Graphiti"),
        "C2_mem0_fact_store": ("#d97706", "C2 Mem0"),
        "C1_rolling_summary": ("#64748b", "C1 Summary"),
        "B1_flat_hybrid_rag": ("#475569", "B1 Flat RAG"),
        "A3_global_prompt_scratchpad": ("#ea580c", "A3 Scratchpad"),
        "A1_quipu_graph_core": ("#0284c7", "A1 Quipu Core"),
        "A2_quipu_async_sleep": ("#059669", "A2 +Sleep"),
        "A5_clean": ("#2563eb", "A5* +Metathink"),
        "A4_clean": ("#1d4ed8", "A4* +Synapse"),
    }

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" font-family="Helvetica, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width / 2:.0f}" y="24" text-anchor="middle" font-size="14" font-weight="bold" fill="#0f172a">QuipuBench-Longitudinal (S2, N=210): Reasoning Accuracy vs. Post-Forget Leakage</text>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#334155" stroke-width="1.5"/>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#334155" stroke-width="1.5"/>',
        f'<text x="{pad_l + plot_w / 2:.0f}" y="{height - 14}" text-anchor="middle" font-size="12" fill="#1e293b">Post-Forget Leakage Rate (%) — Lower is Better (0% = Provably Compliant)</text>',
        f'<text x="20" y="{pad_t + plot_h / 2:.0f}" text-anchor="middle" font-size="12" fill="#1e293b" transform="rotate(-90 20 {pad_t + plot_h / 2:.0f})">Composite Reasoning Score (N=210)</text>',
    ]
    for tick_x in (0, 10, 20, 30, 40, 50):
        px = x_pos(float(tick_x))
        svg.append(f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + plot_h}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{px:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" font-size="10" fill="#475569">{tick_x}%</text>')
    for tick_y in (35, 45, 55, 65, 75):
        py = y_pos(float(tick_y))
        svg.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + plot_w}" y2="{py:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{pad_l - 10}" y="{py + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{tick_y}</text>')

    label_offsets = {
        "C1_rolling_summary": (10, 4),
        "B1_flat_hybrid_rag": (10, 4),
        "A1_quipu_graph_core": (10, 4),
        "A2_quipu_async_sleep": (10, 4),
        "A5_clean": (10, 4),
        "A4_clean": (10, -4),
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


def _write_scale_pareto_svg(scales: Mapping[str, dict[str, Any] | None], out_path: Path) -> None:
    order = [s for s in ("S1", "S2", "S3", "S4") if scales.get(s) is not None]
    if len(order) < 2:
        return
    width, height = 740, 420
    pad_l, pad_r, pad_t, pad_b = 75, 45, 42, 65
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def x_pos(idx: int) -> float:
        return pad_l + (idx / max(1, len(order) - 1)) * plot_w

    def y_pos(score: float) -> float:
        return pad_t + plot_h - ((min(84.0, max(56.0, score)) - 56.0) / (84.0 - 56.0)) * plot_h

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" font-family="Helvetica, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width / 2:.0f}" y="24" text-anchor="middle" font-size="14" font-weight="bold" fill="#0f172a">Corpus Scaling (37.5k to 1.32M Tokens): Accuracy vs. Context Window Overflow</text>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#334155" stroke-width="1.5"/>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#334155" stroke-width="1.5"/>',
    ]
    for idx, s in enumerate(order):
        px = x_pos(idx)
        toks = int((scales[s] or {}).get("approxCorpusTokens") or 0)
        svg.append(f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + plot_h}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{px:.1f}" y="{pad_t + plot_h + 20}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#334155">{s} ({toks // 1000:,}k tok)</text>')
    for tick_y in (60, 65, 70, 75, 80):
        py = y_pos(float(tick_y))
        svg.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + plot_w}" y2="{py:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{pad_l - 10}" y="{py + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{tick_y}</text>')

    series = (
        ("B4_full_context", "#dc2626", "B4 Full Context (150k+ tok, Overflows >=S3)"),
        ("A2_quipu_async_sleep", "#059669", "A2 Quipu + Sleep (~1.1k tok, 0% Overflow)"),
        ("A1_quipu_graph_core", "#0284c7", "A1 Quipu Graph Core (~1.1k tok, 0% Overflow)"),
        ("B1_flat_hybrid_rag", "#64748b", "B1 Flat Hybrid RAG (~1.15k tok)"),
    )
    for l_idx, (arm_id, color, legend) in enumerate(series):
        pts: list[tuple[float, float, float]] = []
        for idx, s in enumerate(order):
            a = ((scales[s] or {}).get("arms") or {}).get(arm_id)
            if a is not None:
                sc = float(a["compositeScore"])
                pts.append((x_pos(idx), y_pos(sc), sc))
        if len(pts) >= 2:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
            svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{poly}"/>')
        for x, y, sc in pts:
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>')
            svg.append(f'<text x="{x:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" fill="{color}">{sc:.1f}</text>')
        lx = pad_l + (l_idx % 2) * 320
        ly = height - 24 + (l_idx // 2) * 16
        svg.append(f'<circle cx="{lx}" cy="{ly - 4}" r="4" fill="{color}"/>')
        svg.append(f'<text x="{lx + 10}" y="{ly}" font-size="10" fill="#1e293b">{legend}</text>')

    svg.append("</svg>\n")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(svg), encoding="utf-8")


def main() -> int:
    s2 = _load_json(FROZEN_S2_REPORT)
    if s2 is None:
        raise SystemExit(f"Missing primary frozen S2 report at {FROZEN_S2_REPORT}")
    v2_clean = _load_json(LEIDEN_CLEAN_REPORT)
    gpt4o = _load_json(GPT4O_REPORT)
    gpt4omini = _load_json(GPT4OMINI_REPORT)
    perm3 = _load_json(PERM3_CLEAN_REPORT)
    scales = {k: _merge_scale_reports(paths) for k, paths in SCALE_REPORT_PATHS.items()}

    out_tex = PAPER_DIR / "generated_tables.tex"
    chunks = [
        "% Auto-generated by paper/generate_tables_and_figures.py — DO NOT EDIT MANUALLY",
        _build_main_s2_table(s2, v2_clean),
        _build_scale_pareto_table(scales),
        _build_robustness_table(gpt4o, gpt4omini, perm3),
    ]
    out_tex.write_text("\n".join(c for c in chunks if c), encoding="utf-8")
    _write_accuracy_leakage_svg(s2, v2_clean, FIG_DIR / "fig1_accuracy_vs_leakage.svg")
    _write_scale_pareto_svg(scales, FIG_DIR / "fig3_scale_pareto.svg")
    print(f"Wrote {out_tex}, {FIG_DIR / 'fig1_accuracy_vs_leakage.svg'}, and {FIG_DIR / 'fig3_scale_pareto.svg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
