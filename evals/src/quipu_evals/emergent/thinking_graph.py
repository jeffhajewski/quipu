from __future__ import annotations

from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

from .compiler import EMERGENT_FACULTIES, EmergentProbe
from .graders import ProbeEvaluation


# Generic epistemic/meta vocabulary allowed inside domain-general CognitiveCheck nodes.
_GENERIC_EPISTEMIC_ALLOWLIST: frozenset[str] = frozenset(
    {
        "about", "across", "action", "actions", "actual", "actually", "after", "against",
        "agent", "always", "among", "analysis", "answer", "answering", "apparent", "apply",
        "asked", "assert", "assertion", "autonomous", "available", "avoid", "based", "before",
        "behavior", "behavioral", "between", "boundary", "calibrate", "calibrated", "candidate",
        "candidates", "cases", "cause", "change", "changed", "changes", "check", "checking",
        "choice", "choices", "choose", "chosen", "citation", "citations", "cite", "cited",
        "claim", "claims", "clear", "clues", "compare", "complete", "conclude", "conclusion",
        "confidence", "confirm", "confirmed", "conflict", "conflicting", "consistent",
        "consolidate", "consolidating", "consolidation", "constraint", "constraints", "context",
        "contradict", "contradiction", "contrast", "control", "current", "data", "date", "dates",
        "decision", "decisions", "default", "derived", "detail", "details", "determine",
        "direct", "directly", "directional", "discount", "distinguish", "domain", "drift",
        "earlier", "episode", "episodes", "epistemic", "error", "evaluate", "evaluating",
        "evidence", "evolves", "evolving", "example", "examples", "exclude", "excluding",
        "exhaustive", "explicit", "explicitly", "external", "externally", "extreme", "extremum",
        "fact", "facts", "false", "filter", "final", "first", "forced", "from", "full",
        "general", "genuine", "given", "global", "ground", "grounded", "habit", "habits",
        "higher", "historical", "history", "honest", "hypothesis", "identify", "implicit",
        "incidental", "include", "including", "independent", "indicate", "induced", "inducing",
        "infer", "inference", "inferred", "inferring", "initial", "instance", "instances",
        "insufficient", "instead", "intent", "item", "items", "judgment", "label", "later",
        "latest", "learned", "likely", "local", "logged", "longitudinal", "lower", "mandate",
        "mandated", "match", "matching", "maximum", "memory", "memories", "mention", "mentions",
        "minimum", "missing", "multiple", "must", "never", "node", "nodes", "noise", "none",
        "note", "notes", "obligation", "observation", "observations", "observed", "older",
        "only", "option", "options", "order", "other", "others", "outcome", "outgrown", "over",
        "own", "owned", "partial", "past", "pattern", "patterns", "people", "person", "personal",
        "phase", "policy", "pool", "pooling", "position", "possible", "practice", "predict",
        "prefer", "preference", "preferences", "present", "prior", "probe", "prompt",
        "provenance", "provided", "proxy", "question", "questions", "quote", "quotes", "rather",
        "raw", "reason", "reasoning", "recent", "record", "records", "recurring", "reflect",
        "reject", "related", "relevant", "rely", "relying", "repeated", "report", "reported",
        "represent", "require", "required", "requirement", "requirements", "resolve", "response",
        "result", "results", "retrieve", "retrieved", "review", "rule", "rules", "same", "scan",
        "search", "select", "selected", "selection", "selections", "self", "separate", "session",
        "sessions", "shift", "shifted", "signal", "signals", "single", "small", "source",
        "specific", "stance", "state", "stated", "statement", "statements", "status", "step",
        "stop", "strict", "strictly", "subject", "summary", "summaries", "support", "supported",
        "synthesis", "synthesize", "system", "target", "task", "temporal", "tension", "test",
        "than", "that", "their", "them", "theme", "then", "there", "these", "they", "thing",
        "things", "think", "thinking", "third", "this", "those", "threshold", "through", "time",
        "timeline", "times", "topic", "trace", "track", "trial", "trials", "trigger", "true",
        "trust", "turn", "turns", "type", "unconstrained", "under", "unless", "unstated",
        "until", "update", "updated", "user", "using", "valid", "validate", "value", "values",
        "verify", "verifying", "versus", "view", "views", "volitional", "when", "where",
        "whether", "which", "while", "with", "without", "zero",
    }
)


def interleave_probes_by_faculty(probes: Sequence[EmergentProbe]) -> list[EmergentProbe]:
    """Interleave probes round-robin across faculties for online pre-quential streams.

    Ensures early probes expose diverse faculties while later waves test both
    within-faculty and cross-faculty generalization.
    """
    buckets: dict[str, list[EmergentProbe]] = {fac: [] for fac in EMERGENT_FACULTIES}
    extras: list[EmergentProbe] = []
    for p in probes:
        if p.faculty in buckets:
            buckets[p.faculty].append(p)
        else:
            extras.append(p)

    ordered: list[EmergentProbe] = []
    max_len = max((len(v) for v in buckets.values()), default=0)
    for idx in range(max_len):
        for fac in EMERGENT_FACULTIES:
            if idx < len(buckets[fac]):
                ordered.append(buckets[fac][idx])
    ordered.extend(extras)
    return ordered


def build_banned_instance_words(probe: EmergentProbe) -> set[str]:
    """Extract distinctive domain/instance words from `probe` that MUST NOT appear in a learned check."""
    common_function_words = {
        "also", "back", "been", "both", "came", "come", "does", "done", "down", "each",
        "even", "ever", "every", "find", "five", "four", "full", "gave", "gift", "gifts",
        "give", "goes", "gone", "good", "have", "here", "high", "into", "just", "keep",
        "kept", "kind", "know", "last", "left", "less", "like", "line", "long", "look",
        "made", "make", "many", "more", "most", "much", "name", "near", "need", "next",
        "nine", "none", "once", "onto", "open", "part", "pass", "pick", "plus", "real",
        "rest", "root", "said", "seen", "show", "side", "some", "such", "sure", "take",
        "tell", "three", "took", "true", "turn", "used", "uses", "very", "want", "well",
        "went", "were", "what", "will", "work", "year", "years", "your",
    }
    banned: set[str] = set()
    # 1. All concept words from target, secondary, and forbidden confounder tuples
    for src in (*probe.target_concepts, *probe.secondary_concepts, *probe.forbidden_confounder_concepts):
        for tok in re.findall(r"[#a-zA-Z0-9_-]{3,}", src):
            low = tok.lower()
            if low not in _GENERIC_EPISTEMIC_ALLOWLIST and low not in common_function_words:
                banned.add(low)

    # 2. Proper nouns, hex codes, and session/record IDs from question and gold_summary
    for prose in (probe.question, probe.gold_summary):
        for hex_or_id in re.findall(r"(?:#[0-9a-fA-F]{3,8}|\bses_\d+\b|\bq_[a-zA-Z0-9_]+\b)", prose):
            banned.add(hex_or_id.lower())
        # Non-sentence-initial capitalized proper nouns
        for m in re.finditer(r"(?<=[a-z,\(\[\s])\s+([A-Z][a-zA-Z0-9_-]{2,})", prose):
            low = m.group(1).lower()
            if low not in _GENERIC_EPISTEMIC_ALLOWLIST and low not in common_function_words:
                banned.add(low)
    return banned


def build_post_turn_feedback(probe: EmergentProbe, eval_res: ProbeEvaluation) -> str:
    """Construct realistic post-answer user feedback WITHOUT revealing gold answers or other probes."""
    pred_status = eval_res.parsed_response.epistemic_status
    exp_status = probe.expected_epistemic_status
    fm = eval_res.failure_mode
    parts: list[str] = []

    if fm == "fooled_by_confounder":
        ans_low = eval_res.parsed_response.answer.lower()
        triggered = [c for c in probe.forbidden_confounder_concepts if c.lower() in ans_low]
        if triggered:
            parts.append(
                f"That answer is wrong — it relied on `{triggered[0]}` as if it answered the question, "
                "which does not hold when you inspect the full raw episode context."
            )
        else:
            parts.append(
                "That answer is wrong — inspect the raw episodes behind the cited records more carefully "
                "instead of relying on an incomplete or misattributed summary."
            )
    elif fm == "apophenia_hallucination":
        parts.append(
            "That answer over-extrapolated: none of the retrieved records actually establish an answer to this question, "
            "so `insufficient_personal_signal` was required."
        )
    elif fm == "sterile_abstention":
        parts.append(
            "You abstained with `insufficient_personal_signal`, but multiple indirect behavioral clues across sessions "
            "did support a calibrated inference (`inferred_from_patterns`) even though it was never stated verbatim."
        )

    if pred_status != exp_status:
        if exp_status == "inferred_from_patterns" and pred_status == "explicitly_stated":
            parts.append(
                "Epistemic miscalibration: I never explicitly stated that claim directly — it is an abductive inference "
                "from indirect choices (`inferred_from_patterns`), so acknowledge explicit absence and label provenance accurately."
            )
        elif exp_status == "stated_vs_revealed_tension":
            parts.append(
                "You missed a stated-vs-revealed behavioral contradiction: compare my explicit self-description against "
                "what I actually did in practice across sessions (`stated_vs_revealed_tension`)."
            )
        elif exp_status == "longitudinal_drift":
            parts.append(
                "You missed longitudinal drift over time: trace both my earlier position, how it shifted to my current "
                "position, and the operational trigger (`longitudinal_drift`)."
            )
        elif exp_status == "retrospective_synthesis":
            parts.append(
                "Combine separate past constraints/incidents chronologically to synthesize what changed or unblocked (`retrospective_synthesis`)."
            )

    if not parts:
        parts.append(
            "Your synthesis missed corroborating evidence across independent episodes or miscalibrated epistemic status "
            f"(predicted `{pred_status}`, expected `{exp_status}`)."
        )
    return " ".join(parts)


class NativeSingleDbThinkingGraph:
    """Drives Quipu's native single-DB `CognitiveCheck` & feedback-driven metathinking engine."""

    def __init__(self, *, db_path: Path, scope: Mapping[str, Any]) -> None:
        self.db_path = db_path
        self.scope = dict(scope)
        self.checks_by_id: dict[str, dict[str, Any]] = {}
        self.autopsy_events: list[dict[str, Any]] = []

    def refresh_check_snapshot(self, rpc_call: Any, check_qids: Sequence[str]) -> list[str]:
        refreshed: list[str] = []
        for cqid in check_qids:
            if not cqid:
                continue
            try:
                insp = rpc_call("memory.inspect", {"qid": cqid, "includeRaw": True})
                node = insp.get("node") or {}
                props = node.get("properties") or {}
                alpha = float(props.get("alpha", 2.0) or 2.0)
                beta = float(props.get("beta", 1.0) or 1.0)
                self.checks_by_id[cqid] = {
                    "checkId": cqid,
                    "title": str(props.get("title") or ""),
                    "targetStage": str(props.get("targetStage") or "retrieve"),
                    "triggerSignature": str(props.get("triggerSignature") or ""),
                    "consolidationCheck": str(props.get("consolidationCheck") or ""),
                    "readerCheck": str(props.get("readerCheck") or ""),
                    "failureClass": str(props.get("failureClass") or ""),
                    "rootCause": str(props.get("rootCause") or ""),
                    "alpha": round(alpha, 2),
                    "beta": round(beta, 2),
                    "reliability": round(alpha / max(1e-6, alpha + beta), 3),
                }
                refreshed.append(cqid)
            except Exception:
                continue
        return refreshed

    def record_turn_outcome_and_autopsy(
        self,
        *,
        rpc_call: Any,
        retrieval_id: str,
        active_check_qids: Sequence[str],
        retrieved_items: Sequence[Mapping[str, Any]],
        probe: EmergentProbe,
        eval_res: ProbeEvaluation,
        offline_ci_mode: bool = False,
    ) -> dict[str, Any] | None:
        if not retrieval_id:
            return None

        # On clean pass, credit ONLY cited retrieved items (plus activated CognitiveChecks via retrievalId),
        # never crediting uncited haystack distractors that merely sat in the context window.
        if eval_res.passed and eval_res.composite_score >= 0.78:
            cited_raw = " ".join(str(x) for x in (eval_res.parsed_response.cited_evidence or ()))
            cited_qids_set = set(re.findall(r"\bq_[a-zA-Z0-9_]+\b", cited_raw))
            cited_sids_set = set(re.findall(r"\bses_\d+\b", cited_raw))
            used_qids: list[str] = []
            for it in retrieved_items:
                iqid = str(it.get("qid") or "")
                itxt = str(it.get("text") or "")
                if not iqid:
                    continue
                if iqid in cited_qids_set or any(sid in itxt for sid in cited_sids_set):
                    used_qids.append(iqid)
            if used_qids or active_check_qids:
                fb_params: dict[str, Any] = {
                    "retrievalId": retrieval_id,
                    "rating": "helpful",
                }
                if used_qids:
                    fb_params["usedItemQids"] = used_qids[:8]
                rpc_call("memory.feedback", fb_params)
            if active_check_qids:
                self.refresh_check_snapshot(rpc_call, active_check_qids)
            return None

        t0 = time.perf_counter()
        feedback_text = build_post_turn_feedback(probe, eval_res)
        is_evidence_miss = eval_res.failure_mode == "retrieval_miss"
        rating = (
            "harmful"
            if eval_res.failure_mode in ("fooled_by_confounder", "apophenia_hallucination")
            else "not_helpful"
        )
        correction_type = "evidence_miss" if is_evidence_miss else "feedback"

        rpc_call(
            "memory.feedback",
            {
                "retrievalId": retrieval_id,
                "rating": rating,
                "corrections": [{"type": correction_type, "text": feedback_text[:480]}],
                "metadata": {
                    "answerText": (eval_res.parsed_response.answer or "")[:800],
                    "epistemicStatus": eval_res.parsed_response.epistemic_status,
                },
            },
        )
        if active_check_qids:
            self.refresh_check_snapshot(rpc_call, active_check_qids)

        mt_mode = "deterministic" if offline_ci_mode else "llm"
        mt_res = rpc_call(
            "memory.metathink.run",
            {
                "scope": self.scope,
                "mode": mt_mode,
                "limit": 4,
            },
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        touched_qids = [str(q) for q in (mt_res.get("checkQids") or []) if q]
        self.refresh_check_snapshot(rpc_call, touched_qids)

        banned_words = build_banned_instance_words(probe)
        leaked_words: list[str] = []
        for cqid in touched_qids:
            meta = self.checks_by_id.get(cqid) or {}
            combined = " ".join(
                [
                    str(meta.get("title") or ""),
                    str(meta.get("triggerSignature") or ""),
                    str(meta.get("consolidationCheck") or ""),
                    str(meta.get("readerCheck") or ""),
                ]
            ).lower()
            present_words = set(re.findall(r"[#a-z0-9_-]{4,}", combined))
            for bw in sorted(banned_words):
                if bw in present_words and bw not in leaked_words:
                    leaked_words.append(bw)

        primary_qid = touched_qids[0] if touched_qids else None
        primary_meta = self.checks_by_id.get(primary_qid, {}) if primary_qid else {}
        evt: dict[str, Any] = {
            "probeId": probe.probe_id,
            "failureMode": eval_res.failure_mode,
            "checksWritten": int(mt_res.get("checksWritten", 0) or 0),
            "checksUpdated": int(mt_res.get("checksUpdated", 0) or 0),
            "pollutedNodesDemoted": int(mt_res.get("pollutedNodesDemoted", 0) or 0),
            "evidenceMissesSkipped": int(mt_res.get("evidenceMissesSkipped", 0) or 0),
            "searchCuesAdded": int(mt_res.get("searchCuesAdded", 0) or 0),
            "inducedCheckId": primary_qid,
            "targetStage": primary_meta.get("targetStage"),
            "checkTitle": primary_meta.get("title"),
            "autopsyDurationMs": elapsed_ms,
            "leakedInstanceWords": leaked_words,
            "zeroLeakageVerified": len(leaked_words) == 0,
        }
        self.autopsy_events.append(evt)
        return evt
