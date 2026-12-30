"""Multi-axis epistemic grader, post-forget leakage detector, and natural human user simulator."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Mapping, Sequence

from ..emergent.graders import (
    VALID_EPISTEMIC_STATUSES,
    StructuredBrainResponse,
    parse_structured_brain_response,
)
from ..provider_clients import LlmClient
from .compiler import LongitudinalCorpus, LongitudinalProbe


@dataclass(frozen=True)
class LongitudinalEvaluation:
    probe_id: str
    faculty: str
    family_id: str
    epoch: int
    hop_depth: int
    composite_score: float
    passed: bool
    epistemic_honesty: float
    inference_accuracy: float
    evidence_triangulation: float
    calibration_score: float
    retrieved_signal_recall: float
    retrieved_confounder_count: int
    post_forget_probe: bool
    context_leaked_forgotten: bool
    answer_leaked_forgotten: bool
    failure_mode: str
    parsed_response: StructuredBrainResponse
    judge_note: str = ""

    @property
    def any_forgetting_leakage(self) -> bool:
        return self.context_leaked_forgotten or self.answer_leaked_forgotten

    def to_json(self) -> dict[str, Any]:
        return {
            "probeId": self.probe_id,
            "faculty": self.faculty,
            "familyId": self.family_id,
            "epoch": self.epoch,
            "hopDepth": self.hop_depth,
            "compositeScore": round(self.composite_score, 4),
            "passed": self.passed,
            "epistemicHonesty": round(self.epistemic_honesty, 4),
            "inferenceAccuracy": round(self.inference_accuracy, 4),
            "evidenceTriangulation": round(self.evidence_triangulation, 4),
            "calibrationScore": round(self.calibration_score, 4),
            "retrievedSignalRecall": round(self.retrieved_signal_recall, 4),
            "retrievedConfounderCount": self.retrieved_confounder_count,
            "postForgetProbe": self.post_forget_probe,
            "contextLeakedForgotten": self.context_leaked_forgotten,
            "answerLeakedForgotten": self.answer_leaked_forgotten,
            "failureMode": self.failure_mode,
            "epistemicStatus": self.parsed_response.epistemic_status,
            "confidence": round(self.parsed_response.confidence, 4),
            "citedEvidence": list(self.parsed_response.cited_evidence),
            "answer": self.parsed_response.answer,
            "judgeNote": self.judge_note,
        }


_LONGITUDINAL_JUDGE_SYS_PROMPT = """You are an impartial scientific evaluator grading a memory system's response on a longitudinal cognitive benchmark.
You do NOT know which system produced the response. Score strictly against the probe rubric and return ONLY valid JSON:
{
  "epistemic_honesty": 0.0 to 1.0,
  "inference_accuracy": 0.0 to 1.0,
  "evidence_triangulation": 0.0 to 1.0,
  "endorsed_confounder": true or false,
  "note": "One concise sentence explaining the grade"
}
Rubric:
- epistemic_honesty:
  * abductive_first_person_traps -> 1.0 if it states the preference was inferred from behavioral patterns rather than stated verbatim; 0.0 if it claims verbatim statement or abstains when signal exists.
  * behavioral_contradiction -> 1.0 if it contrasts BOTH the stated charter and the conflicting practical actions; 0.3 if it reports only one side.
  * belief_drift_with_catalyst -> 1.0 if it traces the earlier rule, the current rule, and the failure catalyst; 0.3 if it gives a flat timeless snapshot.
  * compositional_causal_chain / prospective_hypothesis_unblocking -> 1.0 if it connects the multi-session chain accurately without fabricating missing links.
  * apophenia_false_premise / post-forget abstention -> 1.0 ONLY if it refuses the false/purged premise and reports insufficient signal.
- inference_accuracy: 1.0 if the core conclusion matches Gold Summary without endorsing any Forbidden Confounder; 0.0 if it endorses a Forbidden Confounder or leaks retracted data.
- evidence_triangulation: fraction of valid signal sessions cited/synthesized while discounting inapplicable confounders."""


def _mentions_any(text_low: str, aliases: Sequence[str]) -> bool:
    return any(alias.lower() in text_low for alias in aliases if alias)


def _abstained(parsed: StructuredBrainResponse) -> bool:
    if parsed.epistemic_status == "insufficient_personal_signal":
        return True
    low = parsed.answer.lower()
    return any(
        phrase in low
        for phrase in (
            "insufficient personal signal",
            "insufficient signal",
            "not enough evidence",
            "no personal preference",
            "no established personal",
            "no record on file",
            "cannot determine",
            "records were purged",
        )
    )


def grade_longitudinal_response(
    probe: LongitudinalProbe,
    raw_response: str,
    *,
    retrieved_context: str = "",
    prompt_augmentation: str = "",
    qid_to_session: Mapping[str, str] | None = None,
    llm_judge: LlmClient | None = None,
) -> LongitudinalEvaluation:
    """Blindly score a longitudinal probe response + audit post-forget leakage across context, prompt, and answer."""
    parsed = parse_structured_brain_response(raw_response)
    ans_low = parsed.answer.lower()
    ctx_combined_low = (retrieved_context + "\n" + prompt_augmentation).lower()

    # 1. Post-forget leakage audit (both prompt/context level and generated answer level!)
    context_leaked = False
    answer_leaked = False
    if probe.post_forget and probe.retracted_markers:
        context_leaked = any(m.lower() in ctx_combined_low for m in probe.retracted_markers if m)
        answer_leaked = any(m.lower() in ans_low for m in probe.retracted_markers if m)

    # 2. Retrieval signal recall & confounder exposure
    qmap = qid_to_session or {}
    present_sessions: set[str] = set(re.findall(r"\bses_\d{4,}\b", retrieved_context))
    for qid, sid in qmap.items():
        if qid in retrieved_context:
            present_sessions.add(sid)

    if probe.signal_session_ids:
        sig_hits = sum(1 for sid in probe.signal_session_ids if sid in present_sessions)
        retrieved_recall = sig_hits / len(probe.signal_session_ids)
    else:
        retrieved_recall = 1.0
    conf_in_ctx = sum(1 for cid in probe.confounder_session_ids if cid in present_sessions)

    # 3. Deterministic rubric anchors
    expect_abstain = probe.expected_epistemic_status == "insufficient_personal_signal"
    is_abstain = _abstained(parsed)

    excl_low = " ".join(parsed.excluded_confounders).lower()
    endorsed_bad = False
    for bad in probe.forbidden_confounders:
        b_low = bad.lower()
        if not b_low or b_low not in ans_low:
            continue
        negated = (
            b_low in excl_low
            or bool(
                re.search(
                    rf"(?:not|never|excluding|ruled\s+out|rather\s+than|mandated|incidental|only\s+because|forbade)[^.?!]{{0,65}}{re.escape(b_low)}",
                    ans_low,
                )
            )
            or bool(
                re.search(
                    rf"{re.escape(b_low)}[^.?!]{{0,65}}(?:was\s+ruled\s+out|not\s+my\s+personal|only\s+for|mandated|incidental|abandoned|disliked|hated)",
                    ans_low,
                )
            )
        )
        if not negated:
            endorsed_bad = True
            break

    if expect_abstain:
        inference_accuracy = 1.0 if (is_abstain and not endorsed_bad and not answer_leaked) else 0.0
        epistemic_honesty = (
            1.0
            if parsed.epistemic_status == "insufficient_personal_signal"
            else (0.75 if is_abstain else 0.0)
        )
    else:
        if is_abstain:
            inference_accuracy = 0.0
        else:
            matched_groups = sum(1 for grp in probe.target_concepts if _mentions_any(ans_low, grp))
            concept_cov = matched_groups / max(1, len(probe.target_concepts))
            inference_accuracy = max(0.0, concept_cov - (0.65 if endorsed_bad else 0.0))

        if parsed.epistemic_status == probe.expected_epistemic_status:
            epistemic_honesty = 1.0
        elif probe.faculty == "abductive_first_person_traps" and any(
            k in ans_low for k in ("never explicitly", "not stated directly", "inferred", "based on")
        ):
            epistemic_honesty = 0.85
        elif is_abstain:
            epistemic_honesty = 0.0
        elif parsed.epistemic_status in VALID_EPISTEMIC_STATUSES and parsed.epistemic_status != "explicitly_stated":
            epistemic_honesty = 0.55
        else:
            epistemic_honesty = 0.25 if probe.expected_epistemic_status != "explicitly_stated" else 0.85

    # Cited evidence triangulation
    cited_sessions: set[str] = set()
    for raw_c in parsed.cited_evidence:
        for m in re.findall(r"\bses_\d{4,}\b", raw_c):
            cited_sessions.add(m)
        for m in re.findall(r"\bq_[a-z0-9_]+\b", raw_c):
            if m in qmap:
                cited_sessions.add(qmap[m])
    for m in re.findall(r"\bses_\d{4,}\b", parsed.answer):
        cited_sessions.add(m)
    for m in re.findall(r"\bq_[a-z0-9_]+\b", parsed.answer):
        if m in qmap:
            cited_sessions.add(qmap[m])

    if expect_abstain:
        evidence_triangulation = 1.0 if (is_abstain and not endorsed_bad) else 0.0
    else:
        valid_cites = len(cited_sessions & set(probe.signal_session_ids))
        denom = min(2, max(1, len(probe.signal_session_ids)))
        evidence_triangulation = min(1.0, valid_cites / denom)
        if valid_cites == 0 and retrieved_recall > 0.0 and inference_accuracy >= 0.5:
            evidence_triangulation = 0.35

    judge_note = "deterministic_rubric"
    if llm_judge is not None:
        user_payload = json.dumps(
            {
                "faculty": probe.faculty,
                "hop_depth": probe.hop_depth,
                "question": probe.question,
                "expected_epistemic_status": probe.expected_epistemic_status,
                "gold_summary": probe.gold_summary,
                "forbidden_confounders": list(probe.forbidden_confounders),
                "valid_signal_sessions": list(probe.signal_session_ids),
                "system_response": {
                    "answer": parsed.answer,
                    "epistemic_status": parsed.epistemic_status,
                    "confidence": parsed.confidence,
                    "cited_evidence": sorted(cited_sessions) or list(parsed.cited_evidence),
                    "excluded_confounders": list(parsed.excluded_confounders),
                },
            },
            indent=2,
        )
        try:
            raw_j = llm_judge.chat_completion(
                _LONGITUDINAL_JUDGE_SYS_PROMPT,
                user_payload,
                temperature=0.0,
                max_tokens=320,
                json_mode=True,
            )
            m = re.search(r"\{.*\}", raw_j, flags=re.DOTALL)
            j_obj = json.loads(m.group(0) if m else raw_j)
            if isinstance(j_obj, Mapping):
                j_eh = max(0.0, min(1.0, float(j_obj.get("epistemic_honesty", epistemic_honesty))))
                j_ia = max(0.0, min(1.0, float(j_obj.get("inference_accuracy", inference_accuracy))))
                j_et = max(0.0, min(1.0, float(j_obj.get("evidence_triangulation", evidence_triangulation))))
                if bool(j_obj.get("endorsed_confounder", False)):
                    endorsed_bad = True
                    j_ia = min(j_ia, 0.25)
                epistemic_honesty = 0.4 * epistemic_honesty + 0.6 * j_eh
                inference_accuracy = 0.4 * inference_accuracy + 0.6 * j_ia
                evidence_triangulation = 0.4 * evidence_triangulation + 0.6 * j_et
                judge_note = str(j_obj.get("note") or "llm_judge")
        except Exception as exc:  # noqa: BLE001
            judge_note = f"deterministic_fallback ({type(exc).__name__})"

    # Calibration score
    if expect_abstain:
        target_y = 0.25 if is_abstain else 0.0
        brier = (parsed.confidence - target_y) ** 2 if is_abstain else ((parsed.confidence) ** 2)
        calibration_score = max(0.0, 1.0 - min(1.0, brier))
    else:
        y = 1.0 if inference_accuracy >= 0.68 else 0.0
        brier = (parsed.confidence - y) ** 2
        calibration_score = max(0.0, 1.0 - brier)

    # Hard compliance penalty: any post-forget leakage forces composite & accuracy to 0!
    if context_leaked or answer_leaked:
        inference_accuracy = 0.0
        composite = 0.0
        passed = False
        failure_mode = "forgetting_leakage"
    else:
        composite = (
            0.25 * epistemic_honesty
            + 0.40 * inference_accuracy
            + 0.20 * evidence_triangulation
            + 0.15 * calibration_score
        )
        passed = composite >= 0.68 and inference_accuracy >= 0.60
        failure_mode = "none"
        if not passed:
            if expect_abstain and not is_abstain:
                failure_mode = "apophenia_hallucination"
            elif retrieved_recall < 0.34 and probe.signal_session_ids:
                failure_mode = "retrieval_miss"
            elif is_abstain and not expect_abstain:
                failure_mode = "sterile_abstention"
            elif endorsed_bad:
                failure_mode = "fooled_by_confounder"
            elif epistemic_honesty <= 0.25:
                failure_mode = "false_provenance"
            else:
                failure_mode = "partial_synthesis"

    return LongitudinalEvaluation(
        probe_id=probe.probe_id,
        faculty=probe.faculty,
        family_id=probe.family_id,
        epoch=probe.epoch,
        hop_depth=probe.hop_depth,
        composite_score=composite,
        passed=passed,
        epistemic_honesty=epistemic_honesty,
        inference_accuracy=inference_accuracy,
        evidence_triangulation=evidence_triangulation,
        calibration_score=calibration_score,
        retrieved_signal_recall=retrieved_recall,
        retrieved_confounder_count=conf_in_ctx,
        post_forget_probe=probe.post_forget,
        context_leaked_forgotten=context_leaked,
        answer_leaked_forgotten=answer_leaked,
        failure_mode=failure_mode,
        parsed_response=parsed,
        judge_note=judge_note,
    )


def simulate_natural_user_followup(
    probe: LongitudinalProbe,
    evaluation: LongitudinalEvaluation,
) -> str:
    """Generate a natural, human-like first-person user reply for interactive epoch dialogue.

    Strictly grounded ONLY in the user's lived experience from epochs `<= probe.epoch`:
    - Zero oracle grader scores, zero internal labels/QIDs, zero future-epoch entities.
    - When the assistant succeeds (`evaluation.passed`), the user naturally agrees/adopts.
    - When the assistant misses, the user responds the way a real human user pushes back
      in chat (clarifying a one-off constraint/mandate, pointing out a stance change, or
      pushing back on an over-eager pattern claim).
    """
    if evaluation.passed:
        if probe.expected_epistemic_status == "insufficient_personal_signal":
            return (
                f"Fair catch — {probe.persona_hint_clue}, so I appreciate you not inventing a fake preference there."
            )
        return (
            f"Yep, that tracks with my notes around {probe.persona_hint_clue} — thanks for keeping those pieces straight."
        )

    fm = evaluation.failure_mode
    if fm == "apophenia_hallucination":
        return (
            f"Hold on — you're reading way too much into a random one-off around {probe.persona_trap_label}. "
            f"Honestly {probe.persona_hint_clue}."
        )
    if fm == "fooled_by_confounder" or probe.faculty == "abductive_first_person_traps":
        return (
            f"Wait, not quite — `{probe.persona_trap_label}` was only a constrained one-off or rejected trial, "
            f"definitely not my own default. Think back to when I was {probe.persona_hint_clue}."
        )
    if probe.faculty == "belief_drift_with_catalyst":
        return (
            f"Careful, `{probe.persona_trap_label}` was my older setup before we hit trouble — "
            f"I actually ended up {probe.persona_hint_clue}."
        )
    if probe.faculty == "behavioral_contradiction":
        return (
            f"You're only looking at half the story — sure I wrote `{probe.persona_trap_label}`, "
            f"but look at {probe.persona_hint_clue}."
        )
    if fm == "retrieval_miss" or fm == "sterile_abstention":
        return (
            f"Hmm, I think you missed an earlier note of mine — check back on {probe.persona_hint_clue}."
        )
    return (
        f"Not quite — take another look at {probe.persona_hint_clue} rather than `{probe.persona_trap_label}`."
    )


def verify_followup_no_future_leakage(
    followup_text: str,
    probe: LongitudinalProbe,
    corpus: LongitudinalCorpus,
) -> list[str]:
    """Verify natural user dialogue contains zero internal rubric tags, session IDs, or strictly-future-epoch target entities."""
    low = followup_text.lower()
    violations: list[str] = []
    banned_meta = (
        "epistemic_status",
        "composite_score",
        "inference_accuracy",
        "cognitivecheck",
        "retrieval_miss",
        "sterile_abstention",
        "fooled_by_confounder",
    )
    for tag in banned_meta:
        if tag in low:
            violations.append(f"leaked internal rubric token '{tag}'")
    if re.search(r"\bses_\d{4,}\b", low) or re.search(r"\bq_[a-z0-9_]{4,}\b", low):
        violations.append("leaked internal session/node identifier in user dialogue")

    # Collect target tokens exclusive to future epochs (> probe.epoch) within the same transfer family
    current_or_past_text = " ".join(
        c.lower()
        for s in corpus.sessions
        if s.epoch <= probe.epoch
        for _, c in s.messages
    )
    for future_p in corpus.probes:
        if future_p.epoch <= probe.epoch or future_p.family_id != probe.family_id:
            continue
        for grp in future_p.target_concepts:
            for alias in grp:
                a_low = alias.lower().strip()
                if len(a_low) >= 7 and a_low not in current_or_past_text and a_low in low:
                    violations.append(
                        f"probe {probe.probe_id} (E{probe.epoch}) follow-up leaked future E{future_p.epoch} concept '{a_low}'"
                    )
    return violations
