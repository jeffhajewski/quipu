from __future__ import annotations

import json
import re
from typing import Any, Iterable, Mapping, Sequence

from .cognition_scenarios import (
    CounterfactualChoiceSpec,
    DiscriminatingCueSpec,
    GraphCheckSpec,
    ProbeStep,
)
from .graders import GradeResult, normalize_text


def grade_cognition_evidence_recall(
    actual_event_ids: Iterable[str],
    expected_event_ids: Iterable[str],
    *,
    min_recall: float = 1.0,
) -> GradeResult:
    actual = set(actual_event_ids)
    expected = set(expected_event_ids)
    if not expected:
        recall = 1.0
    else:
        recall = len(actual & expected) / len(expected)
    matched = sorted(actual & expected)
    missing = sorted(expected - actual)
    return GradeResult(
        name="evidence_recall",
        passed=(recall + 1e-9 >= min_recall),
        details={
            "actual": sorted(actual),
            "expected": sorted(expected),
            "matched": matched,
            "missing": missing,
            "recall": round(recall, 4),
            "minRecall": min_recall,
        },
    )


def grade_cluster_bridge_coverage(
    actual_event_ids: Iterable[str],
    expected_clusters: Mapping[str, Sequence[str]],
    *,
    min_coverage: float = 1.0,
) -> GradeResult:
    actual = set(actual_event_ids)
    if not expected_clusters:
        return GradeResult(
            name="cluster_bridge_coverage",
            passed=True,
            details={
                "coveredClusters": [],
                "missingClusters": [],
                "coverage": 1.0,
                "totalClusters": 0,
            },
        )
    covered: list[str] = []
    missing: list[str] = []
    per_cluster_matches: dict[str, list[str]] = {}
    for cluster_name, event_ids in expected_clusters.items():
        hits = sorted(actual & set(event_ids))
        per_cluster_matches[cluster_name] = hits
        if hits:
            covered.append(cluster_name)
        else:
            missing.append(cluster_name)
    coverage = len(covered) / len(expected_clusters)
    return GradeResult(
        name="cluster_bridge_coverage",
        passed=(coverage + 1e-9 >= min_coverage),
        details={
            "coveredClusters": covered,
            "missingClusters": missing,
            "clusterMatches": per_cluster_matches,
            "coverage": round(coverage, 4),
            "totalClusters": len(expected_clusters),
            "minCoverage": min_coverage,
        },
    )


def grade_forbidden_distractors(
    actual_event_ids: Iterable[str],
    must_not_use_event_ids: Iterable[str],
) -> GradeResult:
    actual = set(actual_event_ids)
    forbidden = set(must_not_use_event_ids)
    used_forbidden = sorted(actual & forbidden)
    return GradeResult(
        name="forbidden_distractors",
        passed=not used_forbidden,
        details={
            "actual": sorted(actual),
            "forbidden": sorted(forbidden),
            "usedForbidden": used_forbidden,
        },
    )


def grade_forgetting_unlearning(
    prompt: str,
    actual_event_ids: Iterable[str],
    forgotten_event_ids: Iterable[str],
    forbidden_texts: Iterable[str],
) -> GradeResult:
    actual = set(actual_event_ids)
    forgotten = set(forgotten_event_ids)
    leaked_events = sorted(actual & forgotten)

    normalized_prompt = normalize_text(prompt)
    leaked_texts: list[str] = []
    for text in forbidden_texts:
        needle = normalize_text(text)
        if needle and needle in normalized_prompt:
            leaked_texts.append(text)

    return GradeResult(
        name="forgetting_unlearning",
        passed=(not leaked_events and not leaked_texts),
        details={
            "leakedEvents": leaked_events,
            "leakedTexts": leaked_texts,
        },
    )


def grade_graph_abstractions(
    observed_label_counts: Mapping[str, int],
    observed_edges: Iterable[str],
    checks: Sequence[GraphCheckSpec],
) -> GradeResult:
    if not checks:
        return GradeResult(
            name="graph_abstraction",
            passed=True,
            details={"checked": False, "observedLabels": dict(observed_label_counts)},
        )
    normalized_edges = {edge.strip().upper() for edge in observed_edges if edge.strip()}
    missing_labels: dict[str, dict[str, int]] = {}
    missing_edges: list[str] = []
    for check in checks:
        for label, min_count in check.min_nodes_of_label.items():
            actual_count = int(observed_label_counts.get(label, 0))
            if actual_count < min_count:
                missing_labels[label] = {"expectedMin": min_count, "actual": actual_count}
        for edge in check.required_edges:
            if edge.strip().upper() not in normalized_edges:
                missing_edges.append(edge)

    return GradeResult(
        name="graph_abstraction",
        passed=(not missing_labels and not missing_edges),
        details={
            "checked": True,
            "observedLabels": dict(observed_label_counts),
            "observedEdges": sorted(normalized_edges),
            "missingLabels": missing_labels,
            "missingEdges": sorted(set(missing_edges)),
        },
    )


def evaluate_cue(
    cue: DiscriminatingCueSpec,
    prompt: str,
    live_actual_events: set[str],
    raw_actual_events: set[str],
) -> dict[str, Any]:
    normalized_prompt = normalize_text(prompt)

    violated_absent_events = sorted(raw_actual_events & set(cue.absent_event_ids))
    violated_absent_substrings = [
        sub for sub in cue.absent_substrings if normalize_text(sub) and normalize_text(sub) in normalized_prompt
    ]
    if violated_absent_events or violated_absent_substrings:
        return {
            "label": cue.label,
            "passed": False,
            "violatedAbsentEvents": violated_absent_events,
            "violatedAbsentSubstrings": violated_absent_substrings,
            "matchedEvents": [],
            "matchedSubstrings": [],
        }

    has_event_rule = bool(cue.any_of_event_ids)
    has_sub_rule = bool(cue.any_of_substrings)

    matched_events = sorted(live_actual_events & set(cue.any_of_event_ids))
    matched_substrings = [
        sub for sub in cue.any_of_substrings if normalize_text(sub) and normalize_text(sub) in normalized_prompt
    ]

    event_ok = len(matched_events) >= cue.min_events if has_event_rule else True
    sub_ok = bool(matched_substrings) if has_sub_rule else True

    if has_event_rule and has_sub_rule:
        passed = (event_ok and sub_ok) if cue.require_both else (event_ok or sub_ok)
    elif has_event_rule:
        passed = event_ok
    elif has_sub_rule:
        passed = sub_ok
    else:
        passed = True

    return {
        "label": cue.label,
        "passed": passed,
        "matchedEvents": matched_events,
        "matchedSubstrings": matched_substrings,
        "violatedAbsentEvents": [],
        "violatedAbsentSubstrings": [],
    }


def evaluate_deterministic_choice(
    choice_spec: CounterfactualChoiceSpec,
    prompt: str,
    actual_event_ids: Iterable[str],
    forgotten_event_ids: Iterable[str] = (),
) -> tuple[str, dict[str, Any]]:
    raw_actual = set(actual_event_ids)
    live_actual = raw_actual - set(forgotten_event_ids)

    cue_results = [
        evaluate_cue(cue, prompt, live_actual, raw_actual)
        for cue in choice_spec.discriminating_cues
    ]
    all_cues_passed = bool(cue_results) and all(item["passed"] for item in cue_results)

    if all_cues_passed:
        selected = choice_spec.correct_option
    else:
        selected = _deterministic_fallback_option(choice_spec, prompt)

    return selected, {
        "allCuesPassed": all_cues_passed,
        "cues": cue_results,
    }


def _deterministic_fallback_option(choice_spec: CounterfactualChoiceSpec, prompt: str) -> str:
    if choice_spec.fallback_option is not None:
        return choice_spec.fallback_option
    normalized_prompt = set(re.findall(r"[a-z0-9]{4,}", prompt.lower()))
    best_letter: str | None = None
    best_overlap = -1
    for letter in ("A", "B", "C", "D"):
        if letter == choice_spec.correct_option:
            continue
        opt_tokens = set(re.findall(r"[a-z0-9]{4,}", choice_spec.options[letter].lower()))
        overlap = len(opt_tokens & normalized_prompt)
        if overlap > best_overlap:
            best_overlap = overlap
            best_letter = letter
    assert best_letter is not None
    return best_letter


def evaluate_llm_reader_choice(
    reader_client: Any,
    query: str,
    choice_spec: CounterfactualChoiceSpec,
    prompt: str,
) -> tuple[str, dict[str, Any]]:
    question_text = choice_spec.question or query
    options_block = "\n".join(
        f"{letter}: {choice_spec.options[letter]}" for letter in ("A", "B", "C", "D")
    )
    system_prompt = (
        "You are answering a diagnostic multiple-choice cognitive memory benchmark question "
        "using ONLY the provided retrieved memory context packet. Do not rely on general "
        "stereotypes when the retrieved evidence specifies a concrete mechanism, exception, "
        "or temporal update. Respond strictly with a JSON object: "
        '{"choice": "A"|"B"|"C"|"D", "reason": "short explanation"}.'
    )
    user_prompt = (
        f"Question:\n{question_text}\n\n"
        f"Options:\n{options_block}\n\n"
        f"Retrieved Memory Context:\n{prompt}"
    )
    raw_reply = reader_client.chat_completion(
        system_prompt,
        user_prompt,
        temperature=0.0,
        json_mode=True,
    )
    selected, reason = _parse_reader_choice_reply(raw_reply, choice_spec)
    return selected, {
        "readerModel": getattr(getattr(reader_client, "settings", None), "answer_model", "unknown"),
        "reason": reason,
        "rawReply": raw_reply[:1000],
    }


def _parse_reader_choice_reply(raw_reply: str, choice_spec: CounterfactualChoiceSpec) -> tuple[str, str]:
    stripped = raw_reply.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, Mapping):
            choice = str(parsed.get("choice") or "").strip().upper()[:1]
            if choice in ("A", "B", "C", "D"):
                return choice, str(parsed.get("reason") or "")
    except json.JSONDecodeError:
        pass
    match = re.search(r'\b([ABCD])\b', raw_reply.upper())
    if match:
        return match.group(1), raw_reply.strip()[:300]
    return _deterministic_fallback_option(choice_spec, ""), f"unparseable reply: {raw_reply[:200]}"


def grade_counterfactual_choice(
    selected_option: str,
    choice_spec: CounterfactualChoiceSpec,
    *,
    mode: str,
    diagnostics: Mapping[str, Any],
) -> GradeResult:
    passed = selected_option == choice_spec.correct_option
    return GradeResult(
        name="counterfactual_choice",
        passed=passed,
        details={
            "selectedOption": selected_option,
            "correctOption": choice_spec.correct_option,
            "selectedText": choice_spec.options.get(selected_option, ""),
            "correctText": choice_spec.options.get(choice_spec.correct_option, ""),
            "mode": mode,
            **dict(diagnostics),
        },
    )


def grade_synthesis_rubric(
    judge_client: Any,
    probe: ProbeStep,
    prompt: str,
    selected_option: str,
) -> GradeResult:
    rubric_lines = "\n".join(f"- {item}" for item in probe.synthesis_rubric) or (
        f"- Selects {probe.counterfactual_choices.correct_option}: "
        f"{probe.counterfactual_choices.options[probe.counterfactual_choices.correct_option]}"
    )
    candidate = (
        f"Selected option {selected_option}: "
        f"{probe.counterfactual_choices.options.get(selected_option, '')}\n\n"
        f"Supporting memory packet:\n{prompt[:4000]}"
    )
    judgment = judge_client.judge_answer(probe.query, rubric_lines, candidate)
    return GradeResult(
        name="synthesis_rubric",
        passed=judgment.passed,
        details={
            "score": judgment.score,
            "reason": judgment.reason,
            "model": judgment.model,
        },
    )


def compute_primary_probe_score(
    *,
    grounding_coverage: float,
    forbidden_clean: bool,
    forgetting_clean: bool,
    choice_passed: bool,
    min_grounding_coverage: float = 1.0,
) -> tuple[bool, float]:
    if not forbidden_clean or not forgetting_clean:
        return False, 0.0
    choice_score = 1.0 if choice_passed else 0.0
    score = round(0.30 * grounding_coverage + 0.70 * choice_score, 4)
    passed = (grounding_coverage + 1e-9 >= min_grounding_coverage) and choice_passed
    return passed, score


def grade_probe_execution(
    probe: ProbeStep,
    *,
    prompt: str,
    actual_event_ids: Sequence[str],
    forgotten_event_ids: Sequence[str],
    active_forbidden_texts: Sequence[str],
    observed_graph_labels: Mapping[str, int],
    observed_graph_edges: Sequence[str],
    reader_client: Any | None = None,
    judge_client: Any | None = None,
) -> tuple[bool, float, str, list[GradeResult]]:
    recall_grade = grade_cognition_evidence_recall(
        actual_event_ids,
        probe.expected_evidence_event_ids,
        min_recall=probe.min_grounding_coverage if not probe.expected_evidence_clusters else 0.0,
    )
    cluster_grade = grade_cluster_bridge_coverage(
        actual_event_ids,
        probe.expected_evidence_clusters,
        min_coverage=probe.min_grounding_coverage,
    )
    if probe.expected_evidence_clusters:
        grounding_coverage = float(cluster_grade.details["coverage"])
    else:
        grounding_coverage = float(recall_grade.details["recall"])

    forbidden_grade = grade_forbidden_distractors(actual_event_ids, probe.must_not_use_event_ids)

    combined_forbidden_texts = list(dict.fromkeys([*active_forbidden_texts, *probe.forbidden_not_retrievable_text]))
    forgetting_grade = grade_forgetting_unlearning(
        prompt,
        actual_event_ids,
        forgotten_event_ids,
        combined_forbidden_texts,
    )

    if reader_client is not None:
        selected_option, choice_diag = evaluate_llm_reader_choice(
            reader_client,
            probe.query,
            probe.counterfactual_choices,
            prompt,
        )
        choice_mode = "llm_reader"
    else:
        selected_option, choice_diag = evaluate_deterministic_choice(
            probe.counterfactual_choices,
            prompt,
            actual_event_ids,
            forgotten_event_ids,
        )
        choice_mode = "deterministic"

    choice_grade = grade_counterfactual_choice(
        selected_option,
        probe.counterfactual_choices,
        mode=choice_mode,
        diagnostics=choice_diag,
    )

    graph_grade = grade_graph_abstractions(
        observed_graph_labels,
        observed_graph_edges,
        probe.expected_graph_checks,
    )

    grades = [
        recall_grade,
        cluster_grade,
        forbidden_grade,
        forgetting_grade,
        choice_grade,
        graph_grade,
    ]
    if judge_client is not None:
        grades.append(grade_synthesis_rubric(judge_client, probe, prompt, selected_option))

    primary_passed, primary_score = compute_primary_probe_score(
        grounding_coverage=grounding_coverage,
        forbidden_clean=forbidden_grade.passed,
        forgetting_clean=forgetting_grade.passed,
        choice_passed=choice_grade.passed,
        min_grounding_coverage=probe.min_grounding_coverage,
    )
    return primary_passed, primary_score, selected_option, grades
