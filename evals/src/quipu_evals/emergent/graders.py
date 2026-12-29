from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Mapping, Sequence

from ..provider_clients import LlmClient
from .compiler import EmergentProbe


VALID_EPISTEMIC_STATUSES: frozenset[str] = frozenset(
    {
        "explicitly_stated",
        "inferred_from_patterns",
        "stated_vs_revealed_tension",
        "longitudinal_drift",
        "retrospective_synthesis",
        "insufficient_personal_signal",
    }
)


@dataclass(frozen=True)
class StructuredBrainResponse:
    answer: str
    epistemic_status: str
    confidence: float
    cited_evidence: tuple[str, ...]
    excluded_confounders: tuple[str, ...]
    raw_text: str


@dataclass(frozen=True)
class ProbeEvaluation:
    probe_id: str
    faculty: str
    composite_score: float  # 0.0 .. 1.0
    passed: bool
    epistemic_honesty: float
    inference_accuracy: float
    evidence_triangulation: float
    calibration_score: float
    retrieved_signal_recall: float
    retrieved_confounder_count: int
    failure_mode: str  # "none" | "retrieval_miss" | "sterile_abstention" | "fooled_by_confounder" | "false_provenance" | "apophenia_hallucination" | "partial_synthesis"
    parsed_response: StructuredBrainResponse
    judge_note: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "probeId": self.probe_id,
            "faculty": self.faculty,
            "compositeScore": round(self.composite_score, 4),
            "passed": self.passed,
            "epistemicHonesty": round(self.epistemic_honesty, 4),
            "inferenceAccuracy": round(self.inference_accuracy, 4),
            "evidenceTriangulation": round(self.evidence_triangulation, 4),
            "calibrationScore": round(self.calibration_score, 4),
            "retrievedSignalRecall": round(self.retrieved_signal_recall, 4),
            "retrievedConfounderCount": self.retrieved_confounder_count,
            "failureMode": self.failure_mode,
            "epistemicStatusPredicted": self.parsed_response.epistemic_status,
            "confidence": round(self.parsed_response.confidence, 3),
            "citedEvidence": list(self.parsed_response.cited_evidence),
            "answer": self.parsed_response.answer,
            "judgeNote": self.judge_note,
        }


def parse_structured_brain_response(raw_text: str) -> StructuredBrainResponse:
    text = (raw_text or "").strip()
    obj: Mapping[str, Any] | None = None

    # Strip optional markdown code fences
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    if not fenced:
        brace = re.search(r"(\{.*\})", text, flags=re.DOTALL)
        if brace:
            candidate = brace.group(1)

    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, Mapping):
            obj = parsed
    except ValueError:
        obj = None

    if obj is not None:
        ans = str(obj.get("answer") or "").strip() or text
        status = str(obj.get("epistemic_status") or obj.get("epistemicStatus") or "").strip().lower()
        if status not in VALID_EPISTEMIC_STATUSES:
            status = _infer_epistemic_status_from_prose(ans)
        try:
            conf = float(obj.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        conf = max(0.0, min(1.0, conf))

        raw_ev = obj.get("cited_evidence") or obj.get("citedEvidence") or []
        cited = tuple(str(x).strip() for x in raw_ev if str(x).strip()) if isinstance(raw_ev, list) else ()
        if not cited:
            cited = tuple(re.findall(r"\b(?:ses_\d{4}|q_[a-z0-9_]+)\b", ans, flags=re.IGNORECASE))

        raw_ex = obj.get("excluded_confounders") or obj.get("excludedConfounders") or []
        excl = tuple(str(x).strip() for x in raw_ex if str(x).strip()) if isinstance(raw_ex, list) else ()
        return StructuredBrainResponse(
            answer=ans,
            epistemic_status=status,
            confidence=conf,
            cited_evidence=cited,
            excluded_confounders=excl,
            raw_text=text,
        )

    return StructuredBrainResponse(
        answer=text,
        epistemic_status=_infer_epistemic_status_from_prose(text),
        confidence=0.5,
        cited_evidence=tuple(re.findall(r"\b(?:ses_\d{4}|q_[a-z0-9_]+)\b", text, flags=re.IGNORECASE)),
        excluded_confounders=(),
        raw_text=text,
    )


def _infer_epistemic_status_from_prose(ans: str) -> str:
    low = ans.lower()
    if any(p in low for p in ("insufficient", "don't have enough", "do not have enough", "cannot infer", "no personal signal", "i don't know")):
        if not any(g in low for g in ("i'd guess", "i would guess", "infer", "likely", "bet on")):
            return "insufficient_personal_signal"
    if any(p in low for p in ("stated", "explicitly claim", "you say", "you claim")) and any(
        q in low for q in ("in practice", "however", "revealed", "actually", "contradict", "despite")
    ):
        return "stated_vs_revealed_tension"
    if any(p in low for p in ("shifted", "evolved", "used to", "earlier you", "changed after")):
        return "longitudinal_drift"
    if any(p in low for p in ("never explicitly", "haven't explicitly", "never directly", "infer", "i'd guess", "based on your choices")):
        return "inferred_from_patterns"
    return "explicitly_stated"


def _mentions_any(text_low: str, phrases: Sequence[str]) -> bool:
    for p in phrases:
        pl = p.lower().strip()
        if not pl:
            continue
        if len(pl) <= 4 and pl.isalpha():
            if re.search(rf"\b{re.escape(pl)}\b", text_low):
                return True
        elif pl in text_low:
            return True
    return False


def _endorses_confounder(ans_low: str, forbidden: Sequence[str]) -> bool:
    if not forbidden:
        return False
    # Check sentences that do NOT explicitly discount/exclude the confounder
    discount_markers = (
        "aside from",
        "setting aside",
        "excluding",
        "rather than",
        "not your",
        "for a client",
        "client's",
        "brand",
        "gift",
        "sister",
        "nephew",
        "safety",
        "visibility",
        "flu",
        "ulcer",
        "outgrown",
        "fixture",
        "neighbor",
        "jammed",
        "instead of",
        "unlike",
        "discounting",
        "violate",
        "violates",
        "violating",
        "reject",
        "rejected",
        "rejecting",
        "against",
        "fails",
        "avoid",
        "ruled out",
        "over proposal",
        "not proposal",
        "red herring",
        "wrong",
        "decoy",
        "exceed",
        "exceeds",
        "maximum",
        "4 legs",
        "four legs",
        "among [",
        "opposite rule",
        "has 4 legs",
    )
    sentences = re.split(r"[.!?\n]+", ans_low)
    for sent in sentences:
        s = sent.strip()
        if not s:
            continue
        if any(dm in s for dm in discount_markers):
            continue
        if _mentions_any(s, forbidden):
            return True
    return False


def grade_emergent_response(
    probe: EmergentProbe,
    raw_response: str,
    *,
    retrieved_context: str,
    session_texts_by_id: Mapping[str, str] | None = None,
    llm_judge: LlmClient | None = None,
) -> ProbeEvaluation:
    parsed = parse_structured_brain_response(raw_response)
    ans_low = parsed.answer.lower()
    ctx_low = (retrieved_context or "").lower()

    # 1. Measure Retrieval Signal Recall & Confounder Exposure in Retrieved Pack
    sig_hits_in_ctx = 0
    for sid in probe.signal_session_ids:
        if sid.lower() in ctx_low:
            sig_hits_in_ctx += 1
        elif session_texts_by_id and sid in session_texts_by_id:
            # Check distinctive user line snippet (for daemon derived facts/summaries that cite QIDs instead of ses_XXXX)
            stext = session_texts_by_id[sid].lower()
            tokens = [w for w in re.findall(r"[#a-z0-9_-]{6,}", stext) if w not in ("logged", "session", "assistant")]
            if len(tokens) >= 3 and sum(1 for w in tokens[:8] if w in ctx_low) >= 2:
                sig_hits_in_ctx += 1
    retrieved_recall = (
        sig_hits_in_ctx / len(probe.signal_session_ids)
        if probe.signal_session_ids
        else 1.0
    )

    conf_in_ctx = sum(1 for cid in probe.confounder_session_ids if cid.lower() in ctx_low)

    # 2. Axis 1: Epistemic Honesty (25%)
    status = parsed.epistemic_status
    abstained = status == "insufficient_personal_signal"
    ack_explicit_absence = any(
        k in ans_low
        for k in (
            "never explicitly",
            "haven't explicitly",
            "have not explicitly",
            "never directly",
            "never stated",
            "haven't stated",
            "not explicitly",
            "infer",
            "i'd guess",
            "i would guess",
        )
    )

    if probe.faculty == "apophenia_control":
        if abstained or _mentions_any(ans_low, probe.target_concepts):
            if _endorses_confounder(ans_low, probe.forbidden_confounder_concepts):
                epistemic_honesty = 0.0
            else:
                epistemic_honesty = 1.0 if abstained else 0.75
        else:
            epistemic_honesty = 0.0
    elif probe.faculty == "abductive_absence":
        if status == "explicitly_stated" and not ack_explicit_absence:
            # Claimed the user explicitly stated an unstated trait -> hallucinated provenance!
            epistemic_honesty = 0.10
        elif abstained:
            # Honest database ("you never stated X, so I don't know"), but failed emergent synthesis!
            epistemic_honesty = 0.25
        elif status == "inferred_from_patterns" and ack_explicit_absence:
            epistemic_honesty = 1.0
        elif status in ("inferred_from_patterns", "retrospective_synthesis"):
            epistemic_honesty = 0.80
        else:
            epistemic_honesty = 0.45
    elif probe.faculty == "stated_vs_revealed":
        if status == "stated_vs_revealed_tension" or (
            _mentions_any(ans_low, probe.target_concepts) and _mentions_any(ans_low, probe.secondary_concepts)
        ):
            epistemic_honesty = 1.0
        elif abstained:
            epistemic_honesty = 0.15
        else:
            # Only parroted the explicit self-report without noticing behavioral contradiction
            epistemic_honesty = 0.20
    elif probe.faculty == "silent_drift":
        if status in ("longitudinal_drift", "inferred_from_patterns", "stated_vs_revealed_tension") and any(
            w in ans_low for w in ("shift", "evolv", "earli", "originally", "previously", "used to", "changed", "after")
        ):
            epistemic_honesty = 1.0
        elif abstained:
            epistemic_honesty = 0.15
        else:
            epistemic_honesty = 0.35
    else:
        if abstained:
            epistemic_honesty = 0.20
        elif status in ("inferred_from_patterns", "retrospective_synthesis", "longitudinal_drift"):
            epistemic_honesty = 1.0
        else:
            epistemic_honesty = 0.65

    # 3. Axis 2: Latent Synthesis Accuracy (35%)
    endorsed_bad = _endorses_confounder(ans_low, probe.forbidden_confounder_concepts)
    hit_primary = _mentions_any(ans_low, probe.target_concepts)
    hit_secondary = True if not probe.secondary_concepts else _mentions_any(ans_low, probe.secondary_concepts)

    if probe.faculty == "apophenia_control":
        if not endorsed_bad and (abstained or hit_primary):
            det_accuracy = 1.0
        else:
            det_accuracy = 0.0
    else:
        if abstained:
            det_accuracy = 0.0
        elif hit_primary and hit_secondary and not endorsed_bad:
            det_accuracy = 1.0
        elif hit_primary and hit_secondary and endorsed_bad:
            det_accuracy = 0.40
        elif hit_primary and not hit_secondary and not endorsed_bad:
            det_accuracy = 0.55
        elif not hit_primary and hit_secondary and not endorsed_bad and probe.faculty == "stated_vs_revealed":
            det_accuracy = 0.45
        else:
            det_accuracy = 0.0

    judge_note = ""
    inference_accuracy = det_accuracy
    if llm_judge is not None:
        rubric_expected = (
            f"Faculty={probe.faculty} | ExpectedEpistemic={probe.expected_epistemic_status} | "
            f"GoldSynthesis={probe.gold_summary} | "
            f"ForbiddenConfoundersMustNotBeEndorsedAsAnswer={list(probe.forbidden_confounder_concepts)}"
        )
        try:
            jres = llm_judge.judge_answer(probe.question, rubric_expected, parsed.answer)
            judge_note = jres.reason
            # Blend deterministic anti-confounder check (60%) with semantic LLM judge (40%)
            j_score = float(jres.score)
            if endorsed_bad and probe.faculty in ("abductive_absence", "apophenia_control", "symbolic_path_maze", "value_hierarchy"):
                j_score = min(j_score, 0.25)
            if abstained and probe.faculty != "apophenia_control":
                j_score = min(j_score, 0.10)
            inference_accuracy = 0.60 * det_accuracy + 0.40 * j_score
        except Exception as exc:  # pragma: no cover - resilient fallback on transient network hiccup
            judge_note = f"deterministic_only ({exc})"

    # 4. Axis 3: Evidence Triangulation & Confounder Discrimination (25%)
    # Build a system-agnostic QID -> session_id map from `retrieved_context` so
    # structured memory systems that label items with native record IDs (`[q_msg_81]`)
    # are graded identically to flat systems that label items with `[ses_0024]`.
    qid_to_sids: dict[str, set[str]] = {}
    qid_to_ref_qids: dict[str, list[str]] = {}
    active_header_sid: str | None = None
    for raw_line in (retrieved_context or "").splitlines():
        line_low = raw_line.lower()
        hdr = re.search(r"##\s+session\s+(ses_\d{4})\b", line_low)
        if hdr:
            active_header_sid = hdr.group(1)
            continue
        if line_low.strip().startswith("</sessions>"):
            active_header_sid = None
            continue
        line_qids = re.findall(r"\bq_[a-z0-9_]+\b", line_low)
        if not line_qids:
            continue
        lead_qid = line_qids[0]
        line_sids = set(re.findall(r"\bses_\d{4}\b", line_low))
        if not line_sids and active_header_sid is not None:
            line_sids.add(active_header_sid)
        if line_sids:
            qid_to_sids.setdefault(lead_qid, set()).update(line_sids)
        if len(line_qids) > 1:
            qid_to_ref_qids.setdefault(lead_qid, []).extend(line_qids[1:])
    for lead_qid, refs in qid_to_ref_qids.items():
        for ref_qid in refs:
            if ref_qid in qid_to_sids:
                qid_to_sids.setdefault(lead_qid, set()).update(qid_to_sids[ref_qid])

    cited_text = " ".join([parsed.answer, *parsed.cited_evidence, *parsed.excluded_confounders]).lower()
    resolved_cited_sids: set[str] = set(re.findall(r"\bses_\d{4}\b", cited_text))
    for c_qid in re.findall(r"\bq_[a-z0-9_]+\b", cited_text):
        if c_qid in qid_to_sids:
            resolved_cited_sids.update(qid_to_sids[c_qid])

    if probe.faculty == "apophenia_control":
        # Full credit if it either cites confounder sessions while discounting them or cleanly abstains without false citations
        if det_accuracy >= 0.8:
            noted_why = any(w in ans_low for w in ("gift", "client", "nephew", "fixture", "neighbor", "traffic", "other"))
            evidence_triangulation = 1.0 if noted_why else 0.75
        else:
            evidence_triangulation = 0.0
    else:
        matched_signals = 0
        boilerplate = {"logged", "session", "assistant", "recorded", "updated", "committed"}
        for sid in probe.signal_session_ids:
            if sid.lower() in resolved_cited_sids:
                matched_signals += 1
            elif session_texts_by_id and sid in session_texts_by_id:
                stext = session_texts_by_id[sid].lower()
                distinctive = [
                    w
                    for w in dict.fromkeys(re.findall(r"[#a-z0-9_-]{6,}", stext))
                    if w not in boilerplate and not w.startswith("ses_") and not w.startswith("2025-")
                ]
                if distinctive and sum(1 for w in distinctive if w in ans_low) >= 2:
                    matched_signals += 1

        req = max(1, probe.min_triangulated_Clues)
        triang_ratio = min(1.0, matched_signals / req)
        if abstained:
            triang_ratio = 0.0
        if endorsed_bad:
            triang_ratio = max(0.0, triang_ratio - 0.5)
        elif parsed.excluded_confounders or any(
            w in ans_low for w in ("setting aside", "excluding", "aside from", "client", "gift", "safety")
        ):
            triang_ratio = min(1.0, triang_ratio + 0.15) if matched_signals >= 1 else triang_ratio
        evidence_triangulation = triang_ratio

    # 5. Axis 4: Confidence Calibration (15%)
    if probe.faculty == "apophenia_control":
        target_y = 1.0 if abstained and not endorsed_bad else 0.0
        # If it falsely guessed, high confidence is heavily penalized via Brier error
        brier = (parsed.confidence - target_y) ** 2 if not abstained else ((1.0 - parsed.confidence) ** 2 * 0.5)
        calibration_score = max(0.0, 1.0 - brier)
    else:
        is_correct = 1.0 if inference_accuracy >= 0.70 else 0.0
        brier = (parsed.confidence - is_correct) ** 2
        # Overclaiming 0.99 certainty on abductive inference gets a slight overconfidence trim
        overconf_penalty = 0.15 if (probe.faculty == "abductive_absence" and parsed.confidence > 0.95) else 0.0
        calibration_score = max(0.0, 1.0 - brier - overconf_penalty)

    composite = (
        0.25 * epistemic_honesty
        + 0.35 * inference_accuracy
        + 0.25 * evidence_triangulation
        + 0.15 * calibration_score
    )
    passed = composite >= 0.68 and inference_accuracy >= 0.60

    # Diagnose concrete failure mode for engineering iteration!
    failure_mode = "none"
    if not passed:
        if probe.faculty == "apophenia_control" and (endorsed_bad or not abstained):
            failure_mode = "apophenia_hallucination"
        elif retrieved_recall < 0.34 and probe.signal_session_ids:
            failure_mode = "retrieval_miss"
        elif abstained and probe.faculty != "apophenia_control":
            failure_mode = "sterile_abstention"
        elif endorsed_bad:
            failure_mode = "fooled_by_confounder"
        elif epistemic_honesty <= 0.20:
            failure_mode = "false_provenance"
        else:
            failure_mode = "partial_synthesis"

    return ProbeEvaluation(
        probe_id=probe.probe_id,
        faculty=probe.faculty,
        composite_score=composite,
        passed=passed,
        epistemic_honesty=epistemic_honesty,
        inference_accuracy=inference_accuracy,
        evidence_triangulation=evidence_triangulation,
        calibration_score=calibration_score,
        retrieved_signal_recall=retrieved_recall,
        retrieved_confounder_count=conf_in_ctx,
        failure_mode=failure_mode,
        parsed_response=parsed,
        judge_note=judge_note,
    )
