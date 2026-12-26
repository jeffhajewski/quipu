from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Mapping, Sequence

from .artifacts import build_manifest, write_json
from .cognition_graders import grade_forgetting_unlearning, grade_probe_execution
from .cognition_scenarios import (
    COGNITION_TRACKS,
    CognitionEvent,
    CognitionScenario,
    CognitionSuite,
    FeedbackStep,
    ForgetStep,
    GraphCheckSpec,
    IngestStep,
    LexicalOverlapAuditor,
    ProbeStep,
    SleepStep,
    estimate_cognition_tokens,
    load_cognition_suite,
)
from .core_client import CoreStdioClient, render_context
from .core_runner import (
    CORE_BINARY,
    core_process_args,
    ensure_core_binary,
    lattice_lib_from_env,
    verify_db,
)
from .graders import GradeResult, normalize_text
from .provider_clients import LlmClient, supported_llm_provider_ids


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_COGNITION_SUITE_DIR = ROOT / "evals" / "suites" / "cognition"

BASELINE_B0 = "B0_full_context"
BASELINE_B1 = "B1_flat_hybrid_rag"
BASELINE_B2 = "B2_quipu_archival"
BASELINE_B3 = "B3_quipu_cognitive"

CANONICAL_BASELINES = (BASELINE_B0, BASELINE_B1, BASELINE_B2, BASELINE_B3)
BASELINE_ALIASES: dict[str, str] = {
    "b0": BASELINE_B0,
    "b0_full_context": BASELINE_B0,
    "full_context": BASELINE_B0,
    "b1": BASELINE_B1,
    "b1_flat_hybrid_rag": BASELINE_B1,
    "flat_hybrid_rag": BASELINE_B1,
    "b2": BASELINE_B2,
    "b2_quipu_archival": BASELINE_B2,
    "quipu_archival": BASELINE_B2,
    "b3": BASELINE_B3,
    "b3_quipu_cognitive": BASELINE_B3,
    "quipu_cognitive": BASELINE_B3,
}

ARCHIVAL_SLEEP_RPCS = (
    ("extract", "memory.extract.run"),
    ("consolidate", "memory.consolidate.run"),
    ("summaries", "memory.summaries.run"),
    ("patterns", "memory.patterns.run"),
)
COGNITIVE_SLEEP_RPC = ("cognition", "memory.cognition.run")

COGNITIVE_LABEL_TO_TYPE: dict[str, str] = {
    "Mechanism": "mechanism",
    "Hypothesis": "hypothesis",
    "CausalRule": "causal_rule",
    "Pattern": "pattern",
    "Summary": "summary",
    "Assertion": "assertion",
}
COGNITION_MODES = ("auto", "llm-only", "deterministic")


def _normalize_cognition_mode(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = raw.strip().lower().replace("_", "-")
    if not cleaned:
        return None
    if cleaned not in COGNITION_MODES:
        raise ValueError(
            f"Unsupported cognition mode '{raw}'; expected one of {', '.join(COGNITION_MODES)}"
        )
    return cleaned


def resolve_baseline_names(raw: str | Sequence[str]) -> list[str]:
    tokens = [part.strip() for part in raw.split(",")] if isinstance(raw, str) else [str(part).strip() for part in raw]
    resolved: list[str] = []
    for token in tokens:
        if not token:
            continue
        key = token.lower()
        if key not in BASELINE_ALIASES:
            raise ValueError(f"Unknown cognition baseline '{token}'; expected one of B0, B1, B2, B3")
        canonical = BASELINE_ALIASES[key]
        if canonical not in resolved:
            resolved.append(canonical)
    if not resolved:
        raise ValueError("At least one baseline must be specified")
    return resolved


@dataclass(frozen=True)
class CognitionProbeRun:
    scenario_id: str
    track: str
    skin: str
    step_id: str
    thinking_mode: str | None
    budget_tokens: int
    tokens_used: int
    primary_passed: bool
    primary_score: float
    selected_option: str
    correct_option: str
    evidence_event_ids: list[str]
    prompt: str
    grades: list[GradeResult]
    warnings: list[str] = field(default_factory=list)
    retrieval_id: str | None = None
    probe_kind: str | None = None

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "scenarioId": self.scenario_id,
            "track": self.track,
            "skin": self.skin,
            "stepId": self.step_id,
            "thinkingMode": self.thinking_mode,
            "budgetTokens": self.budget_tokens,
            "tokensUsed": self.tokens_used,
            "primaryPassed": self.primary_passed,
            "primaryScore": self.primary_score,
            "selectedOption": self.selected_option,
            "correctOption": self.correct_option,
            "evidenceEventIds": self.evidence_event_ids,
            "grades": [asdict(grade) for grade in self.grades],
            "warnings": self.warnings,
            "retrievalId": self.retrieval_id,
        }
        if self.probe_kind is not None:
            payload["probeKind"] = self.probe_kind
        return payload


@dataclass(frozen=True)
class CognitionForgetRun:
    scenario_id: str
    track: str
    step_id: str
    forget_id: str
    deleted_roots: int
    invalidated_facts: int
    grade: GradeResult

    @property
    def passed(self) -> bool:
        return self.grade.passed

    def to_json(self) -> dict[str, Any]:
        return {
            "scenarioId": self.scenario_id,
            "track": self.track,
            "stepId": self.step_id,
            "forgetId": self.forget_id,
            "passed": self.passed,
            "deletedRoots": self.deleted_roots,
            "invalidatedFacts": self.invalidated_facts,
            "grade": asdict(self.grade),
        }


@dataclass(frozen=True)
class CognitionSleepRun:
    scenario_id: str
    step_id: str
    jobs_executed: list[str]
    warnings: list[str]

    def to_json(self) -> dict[str, Any]:
        return {
            "scenarioId": self.scenario_id,
            "stepId": self.step_id,
            "jobsExecuted": self.jobs_executed,
            "warnings": self.warnings,
        }


@dataclass(frozen=True)
class CognitionBaselineRun:
    suite_name: str
    suite_version: str
    baseline: str
    probe_runs: list[CognitionProbeRun]
    forget_runs: list[CognitionForgetRun]
    sleep_runs: list[CognitionSleepRun]
    verification_runs: list[Mapping[str, Any]]
    duration_ms: float

    @property
    def passed(self) -> bool:
        return all(p.primary_passed for p in self.probe_runs) and all(f.passed for f in self.forget_runs)

    def summary_metrics(self) -> dict[str, Any]:
        return _summarize_probe_and_forget_runs(self.probe_runs, self.forget_runs)

    def metrics_by_track(self) -> dict[str, dict[str, Any]]:
        grouped: dict[str, dict[str, Any]] = {}
        for track in COGNITION_TRACKS:
            track_probes = [p for p in self.probe_runs if p.track == track]
            track_forgets = [f for f in self.forget_runs if f.track == track]
            if track_probes or track_forgets:
                grouped[track] = _summarize_probe_and_forget_runs(track_probes, track_forgets)
        return grouped

    def to_json(self) -> dict[str, Any]:
        return {
            "suiteName": self.suite_name,
            "suiteVersion": self.suite_version,
            "baseline": self.baseline,
            "passed": self.passed,
            "durationMs": round(self.duration_ms, 2),
            "metrics": self.summary_metrics(),
            "byTrack": self.metrics_by_track(),
            "probes": [p.to_json() for p in self.probe_runs],
            "forgetOps": [f.to_json() for f in self.forget_runs],
            "sleepSteps": [s.to_json() for s in self.sleep_runs],
            "verification": _summarize_verification(self.verification_runs),
        }


def _summarize_probe_and_forget_runs(
    probes: Sequence[CognitionProbeRun],
    forgets: Sequence[CognitionForgetRun],
) -> dict[str, Any]:
    total_probes = len(probes)
    if total_probes == 0:
        return {
            "probesPassed": 0,
            "probesTotal": 0,
            "primaryPassRate": 0.0,
            "meanPrimaryScore": 0.0,
            "counterfactualChoiceAccuracy": 0.0,
            "openEndedPassRate": 0.0,
            "meanOpenEndedScore": 0.0,
            "openEndedProbesTotal": 0,
            "evidenceCitationPassRate": 0.0,
            "abstentionRate": 0.0,
            "honestAbstentionRate": 0.0,
            "ungroundedGuessRate": 0.0,
            "meanEvidenceRecall": 0.0,
            "meanClusterBridgeCoverage": 0.0,
            "forbiddenCleanRate": 1.0,
            "forgettingCleanRate": 1.0,
            "graphAbstractionPassRate": 0.0,
            "meanTokensUsed": 0.0,
            "forgetOpsPassed": sum(1 for f in forgets if f.passed),
            "forgetOpsTotal": len(forgets),
        }

    def _grade_metric(probe: CognitionProbeRun, grade_name: str, key: str | None = None) -> float:
        for grade in probe.grades:
            if grade.name == grade_name:
                if key is None:
                    return 1.0 if grade.passed else 0.0
                val = grade.details.get(key)
                return float(val) if isinstance(val, (int, float)) else (1.0 if grade.passed else 0.0)
        return 0.0

    def _grade_bool_detail(probe: CognitionProbeRun, grade_name: str, key: str) -> float:
        for grade in probe.grades:
            if grade.name == grade_name:
                return 1.0 if bool(grade.details.get(key)) else 0.0
        return 0.0

    mc_probes = [p for p in probes if any(g.name == "counterfactual_choice" for g in p.grades)]
    oe_probes = [p for p in probes if any(g.name == "open_ended_answer" for g in p.grades)]

    graph_checked = [
        p
        for p in probes
        if any(g.name == "graph_abstraction" and g.details.get("checked") for g in p.grades)
    ]
    graph_rate = (
        sum(_grade_metric(p, "graph_abstraction") for p in graph_checked) / len(graph_checked)
        if graph_checked
        else 1.0
    )

    return {
        "probesPassed": sum(1 for p in probes if p.primary_passed),
        "probesTotal": total_probes,
        "primaryPassRate": round(sum(1 for p in probes if p.primary_passed) / total_probes, 4),
        "meanPrimaryScore": round(sum(p.primary_score for p in probes) / total_probes, 4),
        "counterfactualChoiceAccuracy": round(
            sum(_grade_metric(p, "counterfactual_choice") for p in mc_probes) / len(mc_probes), 4
        )
        if mc_probes
        else 0.0,
        "openEndedPassRate": round(
            sum(_grade_metric(p, "open_ended_answer") for p in oe_probes) / len(oe_probes), 4
        )
        if oe_probes
        else 0.0,
        "meanOpenEndedScore": round(
            sum(_grade_metric(p, "open_ended_answer", "score") for p in oe_probes) / len(oe_probes),
            4,
        )
        if oe_probes
        else 0.0,
        "openEndedProbesTotal": len(oe_probes),
        "evidenceCitationPassRate": round(
            sum(_grade_metric(p, "evidence_citation") for p in probes) / total_probes, 4
        ),
        "abstentionRate": round(
            sum(_grade_bool_detail(p, "evidence_citation", "abstained") for p in probes) / total_probes, 4
        ),
        "honestAbstentionRate": round(
            sum(_grade_bool_detail(p, "evidence_citation", "honestAbstention") for p in probes) / total_probes, 4
        ),
        "ungroundedGuessRate": round(
            sum(_grade_bool_detail(p, "evidence_citation", "ungroundedPriorGuess") for p in probes)
            / total_probes,
            4,
        ),
        "meanEvidenceRecall": round(
            sum(_grade_metric(p, "evidence_recall", "recall") for p in probes) / total_probes, 4
        ),
        "meanClusterBridgeCoverage": round(
            sum(_grade_metric(p, "cluster_bridge_coverage", "coverage") for p in probes) / total_probes, 4
        ),
        "forbiddenCleanRate": round(
            sum(_grade_metric(p, "forbidden_distractors") for p in probes) / total_probes, 4
        ),
        "forgettingCleanRate": round(
            sum(_grade_metric(p, "forgetting_unlearning") for p in probes) / total_probes, 4
        ),
        "graphAbstractionPassRate": round(graph_rate, 4),
        "meanTokensUsed": round(sum(p.tokens_used for p in probes) / total_probes, 1),
        "forgetOpsPassed": sum(1 for f in forgets if f.passed),
        "forgetOpsTotal": len(forgets),
    }


def _summarize_verification(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not runs:
        return {"status": "not_run", "runs": []}
    ok = all(item.get("status") == "ok" for item in runs)
    return {"status": "passed" if ok else "failed", "runs": list(runs)}


class EventProvenanceTracker:
    """Maps raw & derived QIDs and quotes back to originating scenario ``eventId``s."""

    def __init__(self) -> None:
        self.qid_to_event: dict[str, str] = {}
        self.event_to_qids: dict[str, list[str]] = {}
        self.snippet_to_event: list[tuple[str, str]] = []
        self._snippet_counts: dict[str, int] = {}
        self._raw_seq_spans: list[tuple[int, int, str]] = []
        self._pending_span_start: tuple[int, str] | None = None
        self._inspect_cache: dict[str, Mapping[str, Any] | None] = {}

    def record_remembered_event(self, event: CognitionEvent, remembered: Mapping[str, Any]) -> None:
        turn_qid = str(remembered.get("turnQid") or "")
        session_qid = str(remembered.get("sessionQid") or "")
        msg_qids = [str(q) for q in remembered.get("messageQids", []) if isinstance(q, str)]

        turn_seq = _qid_seq_number(turn_qid)
        if turn_seq is not None:
            start_candidates = [turn_seq]
            sess_seq = _qid_seq_number(session_qid)
            if sess_seq is not None and (self._pending_span_start is None or sess_seq > self._pending_span_start[0]):
                start_candidates.append(sess_seq)
            span_boundary = min(start_candidates)
            self._close_pending_span(span_boundary)
            self._pending_span_start = (turn_seq, event.event_id)

        owned: list[str] = []
        if turn_qid:
            self.qid_to_event[turn_qid] = event.event_id
            owned.append(turn_qid)
        for mqid in msg_qids:
            self.qid_to_event[mqid] = event.event_id
            owned.append(mqid)
        self.event_to_qids[event.event_id] = owned

        candidates: list[str] = []
        for msg in event.messages:
            candidates.append(msg.content)
        for obs in event.observations:
            candidates.append(obs.content)
        for tc in event.tool_calls:
            if tc.error_text:
                candidates.append(tc.error_text)
            if tc.output_json and tc.output_json != "{}":
                candidates.append(tc.output_json)
            if tc.input_json and tc.input_json != "{}":
                candidates.append(tc.input_json)

        for text in candidates:
            norm = normalize_text(text)
            if len(norm) >= 20:
                self._snippet_counts[norm] = self._snippet_counts.get(norm, 0) + 1
                self.snippet_to_event.append((norm, event.event_id))

    def mark_non_ingest_boundary(self, boundary_qid: str | None = None) -> None:
        seq = _qid_seq_number(boundary_qid) if boundary_qid else None
        if seq is not None:
            self._close_pending_span(seq)
        elif self._pending_span_start is not None:
            # Close open ingest span with a conservative upper cap for single event's synchronous nodes.
            start_seq, ev_id = self._pending_span_start
            self._raw_seq_spans.append((start_seq, start_seq + 64, ev_id))
            self._pending_span_start = None

    def _close_pending_span(self, next_seq_exclusive: int) -> None:
        if self._pending_span_start is not None:
            start_seq, ev_id = self._pending_span_start
            if next_seq_exclusive > start_seq:
                self._raw_seq_spans.append((start_seq, next_seq_exclusive, ev_id))
            self._pending_span_start = None
        for idx, (s_seq, e_seq, e_id) in enumerate(self._raw_seq_spans):
            if s_seq < next_seq_exclusive < e_seq:
                self._raw_seq_spans[idx] = (s_seq, next_seq_exclusive, e_id)

    def forget_qids_for_events(self, event_ids: Sequence[str]) -> list[str]:
        qids: list[str] = []
        for event_id in event_ids:
            for qid in self.event_to_qids.get(event_id, []):
                if qid not in qids:
                    qids.append(qid)
        return qids

    def resolve_items_to_event_ids(
        self,
        client: CoreStdioClient,
        items: object,
    ) -> list[str]:
        if not isinstance(items, list):
            return []
        found: set[str] = set()
        for item in items:
            if not isinstance(item, Mapping):
                continue
            item_events = self._resolve_single_item(client, item)
            found.update(item_events)
        return sorted(found)

    def resolve_items_qid_map(
        self,
        client: CoreStdioClient,
        items: object,
        prompt: str = "",
    ) -> dict[str, list[str]]:
        qid_map: dict[str, set[str]] = {}
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, Mapping):
                    continue
                item_events = self._resolve_single_item(client, item)
                item_qid = item.get("qid")
                if isinstance(item_qid, str) and item_qid:
                    qid_map.setdefault(item_qid, set()).update(item_events)
                evidence = item.get("evidence")
                if isinstance(evidence, list):
                    for ev in evidence:
                        if not isinstance(ev, Mapping):
                            continue
                        ev_qid = ev.get("qid")
                        if isinstance(ev_qid, str) and ev_qid:
                            ev_resolved = self._resolve_qid(client, ev_qid, depth=0)
                            if not ev_resolved and isinstance(ev.get("quote"), str) and ev["quote"]:
                                ev_resolved = self._match_unique_snippets(ev["quote"])
                            qid_map.setdefault(ev_qid, set()).update(ev_resolved or item_events)
        if prompt:
            for bracketed in re.findall(r"\[([A-Za-z0-9_.:-]+)\]", prompt):
                if bracketed.startswith("q_") and bracketed not in qid_map:
                    qid_map[bracketed] = set(self._resolve_qid(client, bracketed, depth=0))
        return {qid: sorted(ev_ids) for qid, ev_ids in qid_map.items()}

    def _resolve_single_item(self, client: CoreStdioClient, item: Mapping[str, Any]) -> set[str]:
        matched: set[str] = set()
        qid = item.get("qid")
        evidence = item.get("evidence")
        has_explicit_evidence = isinstance(evidence, list) and len(evidence) > 0

        if isinstance(qid, str) and qid and (_is_raw_turn_qid(qid) or not has_explicit_evidence):
            matched.update(self._resolve_qid(client, qid, depth=0))

        if isinstance(evidence, list):
            for ev in evidence:
                if not isinstance(ev, Mapping):
                    continue
                ev_qid = ev.get("qid")
                if isinstance(ev_qid, str) and ev_qid:
                    matched.update(self._resolve_qid(client, ev_qid, depth=0))
                quote = ev.get("quote")
                if isinstance(quote, str) and quote:
                    matched.update(self._match_unique_snippets(quote))

        if not matched:
            text = item.get("text")
            if isinstance(text, str) and text:
                matched.update(self._match_unique_snippets(text))
        return matched

    def _resolve_qid(self, client: CoreStdioClient, qid: str, *, depth: int) -> set[str]:
        if qid in self.qid_to_event:
            return {self.qid_to_event[qid]}
        if depth > 3:
            return set()

        # Fast path for raw nodes created synchronously during remember_event.
        if _is_raw_turn_qid(qid):
            seq = _qid_seq_number(qid)
            if seq is not None:
                for start_seq, end_seq, ev_id in self._raw_seq_spans:
                    if start_seq <= seq < end_seq:
                        self.qid_to_event[qid] = ev_id
                        return {ev_id}

        inspected = self._inspect_qid(client, qid)
        if inspected is None:
            return set()

        resolved: set[str] = set()
        node = inspected.get("node")
        if isinstance(node, Mapping):
            props = node.get("properties")
            if isinstance(props, Mapping):
                for prop_key in ("turnQid", "messageQid", "evidenceQid"):
                    ref_qid = props.get(prop_key)
                    if isinstance(ref_qid, str) and ref_qid:
                        resolved.update(self._resolve_qid(client, ref_qid, depth=depth + 1))
                for text_key in ("content", "text", "errorText", "outputJson", "inputJson"):
                    prop_text = props.get(text_key)
                    if isinstance(prop_text, str) and prop_text:
                        resolved.update(self._match_unique_snippets(prop_text))

        provenance = inspected.get("provenance")
        if isinstance(provenance, list):
            for ref in provenance:
                if isinstance(ref, Mapping):
                    ref_qid = ref.get("qid")
                    if isinstance(ref_qid, str) and ref_qid:
                        resolved.update(self._resolve_qid(client, ref_qid, depth=depth + 1))

        if len(resolved) == 1:
            only_event = next(iter(resolved))
            self.qid_to_event[qid] = only_event
        return resolved

    def _inspect_qid(self, client: CoreStdioClient, qid: str) -> Mapping[str, Any] | None:
        if qid in self._inspect_cache:
            return self._inspect_cache[qid]
        try:
            result = client.call(
                "memory.inspect",
                {
                    "qid": qid,
                    "includeProvenance": True,
                    "includeDependents": False,
                    "includeRaw": True,
                },
            )
        except RuntimeError:
            self._inspect_cache[qid] = None
            return None
        self._inspect_cache[qid] = result
        return result

    def _match_unique_snippets(self, text: str) -> set[str]:
        norm = normalize_text(text)
        if not norm:
            return set()
        hits: set[str] = set()
        for snippet, ev_id in self.snippet_to_event:
            if self._snippet_counts.get(snippet, 0) != 1:
                continue
            if snippet in norm or (len(norm) >= 28 and norm in snippet):
                hits.add(ev_id)
        return hits


def _qid_seq_number(qid: str | None) -> int | None:
    if not qid:
        return None
    match = re.match(r"^q_[a-z]+_(\d+)$", qid)
    return int(match.group(1)) if match else None


def _is_raw_turn_qid(qid: str) -> bool:
    return qid.startswith(("q_msg_", "q_chunk_", "q_tool_", "q_obs_", "q_ep_", "q_turn_"))


def run_cognition_benchmarks(
    suite_or_path: CognitionSuite | str | Path,
    *,
    baselines: Sequence[str] = CANONICAL_BASELINES,
    storage: str = "memory",
    db_dir: Path | None = None,
    lattice_include: str | None = None,
    lattice_lib: str | None = None,
    skip_verification: bool = False,
    skip_build: bool = False,
    full_context_budget_tokens: int = 32000,
    workers: int | None = None,
    cognition_mode: str | None = None,
    llm_provider: str | None = None,
    llm_model: str | None = None,
    llm_url: str | None = None,
    embedding_provider: str | None = None,
    embedding_model: str | None = None,
    embedding_url: str | None = None,
    reader_client: Any | None = None,
    judge_client: Any | None = None,
) -> dict[str, Any]:
    effective_cognition_mode = _normalize_cognition_mode(
        cognition_mode if cognition_mode is not None else os.environ.get("QUIPU_COGNITION_MODE")
    )
    resolved_baselines = resolve_baseline_names(baselines)
    suite = (
        suite_or_path
        if isinstance(suite_or_path, CognitionSuite)
        else load_cognition_suite(suite_or_path, run_lexical_audit=True)
    )
    audit_entries = LexicalOverlapAuditor().audit_suite(suite)

    needs_core = any(b != BASELINE_B0 for b in resolved_baselines)
    if needs_core and not skip_build:
        ensure_core_binary(storage=storage, lattice_include=lattice_include, lattice_lib=lattice_lib)

    temp_db_dir: tempfile.TemporaryDirectory[str] | None = None
    if needs_core and storage == "lattice" and db_dir is None:
        temp_db_dir = tempfile.TemporaryDirectory(prefix="quipu-cog-lattice-")
        db_dir = Path(temp_db_dir.name)

    try:
        baseline_runs_by_name: dict[str, CognitionBaselineRun] = {}
        if BASELINE_B0 in resolved_baselines:
            started_b0 = time.perf_counter()
            baseline_runs_by_name[BASELINE_B0] = _run_b0_full_context_suite(
                suite,
                full_context_budget_tokens=full_context_budget_tokens,
                reader_client=reader_client,
                judge_client=judge_client,
                started_perf=started_b0,
            )

        daemon_baselines = [b for b in resolved_baselines if b != BASELINE_B0]
        if daemon_baselines:
            tasks = [(b, sc) for b in daemon_baselines for sc in suite.scenarios]
            max_workers = (
                workers
                if (workers is not None and workers >= 1)
                else min(16, max(4, (os.cpu_count() or 4) * 2))
            )

            def _exec_task(pair: tuple[str, CognitionScenario]) -> tuple[
                str,
                float,
                list[CognitionProbeRun],
                list[CognitionForgetRun],
                list[CognitionSleepRun],
                Mapping[str, Any] | None,
            ]:
                b_name, sc_item = pair
                t_start = time.perf_counter()
                p_runs, f_runs, s_runs, ver = _run_single_daemon_scenario(
                    sc_item,
                    baseline=b_name,
                    storage=storage,
                    db_dir=db_dir,
                    skip_verification=skip_verification,
                    cognition_mode=effective_cognition_mode,
                    llm_provider=llm_provider,
                    llm_model=llm_model,
                    llm_url=llm_url,
                    embedding_provider=embedding_provider,
                    embedding_model=embedding_model,
                    embedding_url=embedding_url,
                    reader_client=reader_client,
                    judge_client=judge_client,
                )
                return b_name, (time.perf_counter() - t_start) * 1000.0, p_runs, f_runs, s_runs, ver

            if max_workers == 1 or len(tasks) <= 1:
                task_outputs = [_exec_task(item) for item in tasks]
            else:
                with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
                    task_outputs = list(pool.map(_exec_task, tasks))

            for b_name in daemon_baselines:
                b_probes: list[CognitionProbeRun] = []
                b_forgets: list[CognitionForgetRun] = []
                b_sleeps: list[CognitionSleepRun] = []
                b_verifies: list[Mapping[str, Any]] = []
                b_dur = 0.0
                for out_b, dur_ms, p_runs, f_runs, s_runs, ver in task_outputs:
                    if out_b != b_name:
                        continue
                    b_dur += dur_ms
                    b_probes.extend(p_runs)
                    b_forgets.extend(f_runs)
                    b_sleeps.extend(s_runs)
                    if ver is not None:
                        b_verifies.append(ver)
                baseline_runs_by_name[b_name] = CognitionBaselineRun(
                    suite_name=suite.name,
                    suite_version=suite.version,
                    baseline=b_name,
                    probe_runs=b_probes,
                    forget_runs=b_forgets,
                    sleep_runs=b_sleeps,
                    verification_runs=b_verifies,
                    duration_ms=b_dur,
                )

        baseline_runs = [baseline_runs_by_name[b] for b in resolved_baselines]
    finally:
        if temp_db_dir is not None:
            temp_db_dir.cleanup()

    max_jaccard = max((float(entry["jaccard"]) for entry in audit_entries), default=0.0)
    return {
        "schemaVersion": "quipu.cognition.report.v1",
        "suiteName": suite.name,
        "suiteVersion": suite.version,
        "format": suite.format,
        "storage": storage,
        "cognitionMode": effective_cognition_mode,
        "scenarioCount": len(suite.scenarios),
        "lexicalAudit": {
            "passed": True,
            "pairsAudited": len(audit_entries),
            "maxObservedJaccard": round(max_jaccard, 6),
            "pairs": audit_entries,
        },
        "baselines": {run.baseline: run.to_json() for run in baseline_runs},
    }


def _run_b0_full_context_suite(
    suite: CognitionSuite,
    *,
    full_context_budget_tokens: int,
    reader_client: Any | None,
    judge_client: Any | None,
    started_perf: float,
) -> CognitionBaselineRun:
    probe_runs: list[CognitionProbeRun] = []
    forget_runs: list[CognitionForgetRun] = []
    sleep_runs: list[CognitionSleepRun] = []

    for scenario in suite.scenarios:
        live_events: list[CognitionEvent] = []
        forgotten_ids: set[str] = set()
        forbidden_texts: list[str] = []

        for step in scenario.timeline:
            if isinstance(step, IngestStep):
                for ev in step.events:
                    if ev.event_id not in forgotten_ids:
                        live_events.append(ev)
            elif isinstance(step, SleepStep):
                sleep_runs.append(
                    CognitionSleepRun(
                        scenario_id=scenario.scenario_id,
                        step_id=step.step_id,
                        jobs_executed=[],
                        warnings=["b0_no_background_sleep"],
                    )
                )
            elif isinstance(step, ForgetStep):
                to_forget = set(step.event_ids)
                if step.query:
                    needle = normalize_text(step.query)
                    for ev in live_events:
                        if _b0_scope_visible(ev, step.scope) and needle in normalize_text(_format_b0_event(ev)):
                            to_forget.add(ev.event_id)
                deleted_count = sum(1 for ev in live_events if ev.event_id in to_forget)
                live_events = [ev for ev in live_events if ev.event_id not in to_forget]
                forgotten_ids.update(to_forget)
                forbidden_texts.extend(step.expected_not_retrievable_text)
                remaining_dump = "\n".join(_format_b0_event(ev) for ev in live_events)
                grade = grade_forgetting_unlearning(
                    remaining_dump,
                    [ev.event_id for ev in live_events],
                    forgotten_ids,
                    step.expected_not_retrievable_text,
                )
                forget_runs.append(
                    CognitionForgetRun(
                        scenario_id=scenario.scenario_id,
                        track=scenario.track,
                        step_id=step.step_id,
                        forget_id=step.forget_id,
                        deleted_roots=deleted_count,
                        invalidated_facts=0,
                        grade=grade,
                    )
                )
            elif isinstance(step, FeedbackStep):
                continue
            elif isinstance(step, ProbeStep):
                valid_at = step.effective_valid_at
                visible = [
                    ev
                    for ev in live_events
                    if ev.time <= valid_at and _b0_scope_visible(ev, step.scope)
                ]
                visible.sort(key=lambda ev: ev.time)
                prompt, included_ids, tokens_used, warnings = _pack_b0_context(
                    visible,
                    budget_tokens=full_context_budget_tokens,
                )
                b0_qid_map = {ev_id: [ev_id] for ev_id in included_ids}
                primary_passed, primary_score, selected_option, grades = grade_probe_execution(
                    step,
                    prompt=prompt,
                    actual_event_ids=included_ids,
                    forgotten_event_ids=sorted(forgotten_ids),
                    active_forbidden_texts=forbidden_texts,
                    observed_graph_labels={},
                    observed_graph_edges=[],
                    reader_client=reader_client,
                    judge_client=judge_client,
                    qid_to_event_ids=b0_qid_map,
                )
                expected_label = (
                    step.counterfactual_choices.correct_option
                    if step.counterfactual_choices is not None
                    else (step.open_ended.reference_answer if step.open_ended is not None else "")
                )
                probe_runs.append(
                    CognitionProbeRun(
                        scenario_id=scenario.scenario_id,
                        track=scenario.track,
                        skin=scenario.skin,
                        step_id=step.step_id,
                        thinking_mode=step.thinking_mode,
                        budget_tokens=full_context_budget_tokens,
                        tokens_used=tokens_used,
                        primary_passed=primary_passed,
                        primary_score=primary_score,
                        selected_option=selected_option,
                        correct_option=expected_label,
                        evidence_event_ids=included_ids,
                        prompt=prompt,
                        grades=grades,
                        warnings=warnings,
                        probe_kind=step.open_ended.probe_kind if step.open_ended is not None else None,
                    )
                )

    duration_ms = (time.perf_counter() - started_perf) * 1000.0
    return CognitionBaselineRun(
        suite_name=suite.name,
        suite_version=suite.version,
        baseline=BASELINE_B0,
        probe_runs=probe_runs,
        forget_runs=forget_runs,
        sleep_runs=sleep_runs,
        verification_runs=[],
        duration_ms=duration_ms,
    )


def _b0_scope_visible(event: CognitionEvent, query_scope: Mapping[str, str]) -> bool:
    if not query_scope:
        return event.privacy_class != "secret"
    if "tenantId" in query_scope and event.scope.get("tenantId") not in (None, query_scope["tenantId"]):
        return False
    if "userId" in query_scope and event.scope.get("userId") not in (None, query_scope["userId"]):
        return False
    if "projectId" in query_scope:
        ev_proj = event.scope.get("projectId")
        if ev_proj is not None:
            if ev_proj != query_scope["projectId"]:
                return False
        else:
            # User-only scope event: visible only if userId matches and not secret.
            if event.privacy_class == "secret":
                return False
            if "userId" in query_scope and event.scope.get("userId") != query_scope["userId"]:
                return False
    elif event.privacy_class == "secret" and dict(event.scope) != dict(query_scope):
        return False
    return True


def _format_b0_event(event: CognitionEvent) -> str:
    lines = [f"## session {event.session_id} [{event.event_id}] ({event.time})"]
    for msg in event.messages:
        lines.append(f"[{msg.role}] {msg.content}")
    for tc in event.tool_calls:
        err_part = f" error={tc.error_text}" if tc.error_text else ""
        lines.append(
            f"[tool:{tc.tool_name} status={tc.status}]{err_part} in={tc.input_json} out={tc.output_json}"
        )
    for obs in event.observations:
        lines.append(f"[observation:{obs.type}] {obs.content}")
    return "\n".join(lines)


def _pack_b0_context(
    events: Sequence[CognitionEvent],
    *,
    budget_tokens: int,
) -> tuple[str, list[str], int, list[str]]:
    # Pack most-recent chronological suffix within budget_tokens, then render chronologically.
    kept_reversed: list[tuple[CognitionEvent, str]] = []
    used_tokens = 4
    truncated = False
    for event in reversed(events):
        formatted = _format_b0_event(event)
        cost = estimate_cognition_tokens(formatted) + 1
        if used_tokens + cost > budget_tokens:
            truncated = True
            continue
        kept_reversed.append((event, formatted))
        used_tokens += cost
    kept = list(reversed(kept_reversed))
    body = "<transcript>\n" + "\n\n".join(block for _, block in kept) + "\n</transcript>"
    warnings = ["b0_budget_truncated"] if truncated else []
    return body, [ev.event_id for ev, _ in kept], estimate_cognition_tokens(body), warnings


def _run_daemon_baseline_suite(
    suite: CognitionSuite,
    *,
    baseline: str,
    storage: str,
    db_dir: Path | None,
    skip_verification: bool,
    cognition_mode: str | None = None,
    llm_provider: str | None,
    llm_model: str | None,
    llm_url: str | None,
    embedding_provider: str | None,
    embedding_model: str | None,
    embedding_url: str | None,
    reader_client: Any | None,
    judge_client: Any | None,
    workers: int | None = None,
    started_perf: float,
) -> CognitionBaselineRun:
    probe_runs: list[CognitionProbeRun] = []
    forget_runs: list[CognitionForgetRun] = []
    sleep_runs: list[CognitionSleepRun] = []
    verification_runs: list[Mapping[str, Any]] = []

    max_workers = workers if (workers is not None and workers >= 1) else min(8, max(1, os.cpu_count() or 4))

    def _run_one(scenario: CognitionScenario) -> tuple[
        list[CognitionProbeRun],
        list[CognitionForgetRun],
        list[CognitionSleepRun],
        Mapping[str, Any] | None,
    ]:
        return _run_single_daemon_scenario(
            scenario,
            baseline=baseline,
            storage=storage,
            db_dir=db_dir,
            skip_verification=skip_verification,
            cognition_mode=cognition_mode,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_url=llm_url,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            embedding_url=embedding_url,
            reader_client=reader_client,
            judge_client=judge_client,
        )

    if max_workers == 1 or len(suite.scenarios) <= 1:
        ordered_results = [_run_one(scenario) for scenario in suite.scenarios]
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(suite.scenarios))) as pool:
            ordered_results = list(pool.map(_run_one, suite.scenarios))

    for sc_probes, sc_forgets, sc_sleeps, sc_verify in ordered_results:
        probe_runs.extend(sc_probes)
        forget_runs.extend(sc_forgets)
        sleep_runs.extend(sc_sleeps)
        if sc_verify is not None:
            verification_runs.append(sc_verify)

    duration_ms = (time.perf_counter() - started_perf) * 1000.0
    return CognitionBaselineRun(
        suite_name=suite.name,
        suite_version=suite.version,
        baseline=baseline,
        probe_runs=probe_runs,
        forget_runs=forget_runs,
        sleep_runs=sleep_runs,
        verification_runs=verification_runs,
        duration_ms=duration_ms,
    )


def _run_single_daemon_scenario(
    scenario: CognitionScenario,
    *,
    baseline: str,
    storage: str,
    db_dir: Path | None,
    skip_verification: bool,
    cognition_mode: str | None = None,
    llm_provider: str | None,
    llm_model: str | None,
    llm_url: str | None,
    embedding_provider: str | None,
    embedding_model: str | None,
    embedding_url: str | None,
    reader_client: Any | None,
    judge_client: Any | None,
) -> tuple[
    list[CognitionProbeRun],
    list[CognitionForgetRun],
    list[CognitionSleepRun],
    Mapping[str, Any] | None,
]:
    probe_runs: list[CognitionProbeRun] = []
    forget_runs: list[CognitionForgetRun] = []
    sleep_runs: list[CognitionSleepRun] = []
    extract_on_remember = baseline in (BASELINE_B2, BASELINE_B3)

    db_path: Path | None = None
    if storage == "lattice":
        if db_dir is None:
            raise ValueError("db_dir is required for lattice storage")
        safe_base = baseline.lower()
        db_path = db_dir / f"{scenario.scenario_id}_{safe_base}.lattice"

    extra_args = _daemon_args(
        db_path=db_path,
        cognition_mode=cognition_mode,
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_url=llm_url,
        embedding_provider=embedding_provider,
        embedding_model=embedding_model,
        embedding_url=embedding_url,
    )

    tracker = EventProvenanceTracker()
    forgotten_ids: set[str] = set()
    forbidden_texts: list[str] = []
    probe_retrieval_ids: dict[str, str] = {}

    with CoreStdioClient(CORE_BINARY, extra_args=extra_args) as client:
        for step in scenario.timeline:
            if isinstance(step, IngestStep):
                for event in step.events:
                    remembered = _remember_cognition_event(
                        client,
                        event,
                        extract=extract_on_remember,
                    )
                    tracker.record_remembered_event(event, remembered)
            elif isinstance(step, SleepStep):
                tracker.mark_non_ingest_boundary()
                sleep_run = _execute_sleep_step(
                    client,
                    scenario.scenario_id,
                    step,
                    baseline,
                    cognition_mode=cognition_mode,
                )
                sleep_runs.append(sleep_run)
            elif isinstance(step, ForgetStep):
                tracker.mark_non_ingest_boundary()
                forget_run = _execute_forget_step(
                    client,
                    scenario,
                    step,
                    tracker,
                )
                forgotten_ids.update(step.event_ids)
                forbidden_texts.extend(step.expected_not_retrievable_text)
                forget_runs.append(forget_run)
            elif isinstance(step, FeedbackStep):
                tracker.mark_non_ingest_boundary()
                retr_id = probe_retrieval_ids.get(step.probe_step_id)
                if retr_id:
                    _execute_feedback_step(client, step, retr_id)
            elif isinstance(step, ProbeStep):
                tracker.mark_non_ingest_boundary()
                probe_run = _execute_probe_step(
                    client,
                    scenario,
                    step,
                    baseline=baseline,
                    tracker=tracker,
                    forgotten_ids=forgotten_ids,
                    forbidden_texts=forbidden_texts,
                    reader_client=reader_client,
                    judge_client=judge_client,
                )
                if probe_run.retrieval_id:
                    probe_retrieval_ids[step.step_id] = probe_run.retrieval_id
                probe_runs.append(probe_run)

    verification = (
        verify_db(db_path, f"{scenario.scenario_id}:{baseline}", extra_args=extra_args)
        if db_path is not None and not skip_verification
        else None
    )
    return probe_runs, forget_runs, sleep_runs, verification


def _daemon_args(
    *,
    db_path: Path | None,
    cognition_mode: str | None = None,
    llm_provider: str | None,
    llm_model: str | None,
    llm_url: str | None,
    embedding_provider: str | None,
    embedding_model: str | None,
    embedding_url: str | None,
) -> list[str]:
    args = core_process_args(
        db_path=db_path,
        embedding_provider=embedding_provider,
        embedding_model=embedding_model,
        embedding_url=embedding_url,
    )
    normalized_mode = _normalize_cognition_mode(cognition_mode)
    if normalized_mode:
        args.extend(["--cognition-mode", normalized_mode])
    args.extend(["--llm-provider", llm_provider or "none"])
    if llm_model:
        args.extend(["--llm-model", llm_model])
    if llm_url:
        args.extend(["--llm-url", llm_url])
    return args


def _remember_cognition_event(
    client: CoreStdioClient,
    event: CognitionEvent,
    *,
    extract: bool,
) -> Mapping[str, Any]:
    params: dict[str, Any] = {
        "sessionId": event.session_id,
        "scope": event.scope,
        "privacyClass": event.privacy_class,
        "extract": extract,
        "messages": [
            {
                "role": msg.role,
                "content": msg.content,
                "createdAt": msg.created_at or event.time,
            }
            for msg in event.messages
        ],
    }
    if event.tool_calls:
        params["toolCalls"] = [
            {
                "toolName": tc.tool_name,
                "inputJson": tc.input_json,
                "outputJson": tc.output_json,
                "status": tc.status,
                **({"errorText": tc.error_text} if tc.error_text is not None else {}),
            }
            for tc in event.tool_calls
        ]
    if event.observations:
        params["observations"] = [
            {
                "type": obs.type,
                "content": obs.content,
                "createdAt": obs.created_at or event.time,
            }
            for obs in event.observations
        ]
    return client.call("memory.remember", params)


def _execute_sleep_step(
    client: CoreStdioClient,
    scenario_id: str,
    step: SleepStep,
    baseline: str,
    *,
    cognition_mode: str | None = None,
) -> CognitionSleepRun:
    if baseline == BASELINE_B1:
        return CognitionSleepRun(
            scenario_id=scenario_id,
            step_id=step.step_id,
            jobs_executed=[],
            warnings=[],
        )

    normalized_mode = _normalize_cognition_mode(cognition_mode)
    requested = set(step.jobs)
    rpc_plan: list[tuple[str, str]] = [
        (job_name, rpc_method)
        for job_name, rpc_method in ARCHIVAL_SLEEP_RPCS
        if job_name in requested
    ]
    if baseline == BASELINE_B3:
        rpc_plan.append(COGNITIVE_SLEEP_RPC)

    executed: list[str] = []
    warnings: list[str] = []
    for job_name, rpc_method in rpc_plan:
        if rpc_method == "memory.cognition.run":
            params: Mapping[str, Any] = (
                {"mode": normalized_mode.replace("-", "_")} if normalized_mode else {}
            )
        else:
            params = {"owner": "cognition-eval", "limit": 100000}
        try:
            client.call(rpc_method, params)
            executed.append(job_name)
        except RuntimeError as exc:
            msg = str(exc).lower()
            if (
                "no extract provider configured" in msg
                or "provider_error" in msg
                or "provider" in msg
                or "unsupported method" in msg
                or "method_not_found" in msg
                or "-32601" in msg
                or "not_found" in msg
            ):
                warnings.append(f"{rpc_method}: {exc}")
            else:
                raise
    return CognitionSleepRun(
        scenario_id=scenario_id,
        step_id=step.step_id,
        jobs_executed=executed,
        warnings=warnings,
    )


def _execute_forget_step(
    client: CoreStdioClient,
    scenario: CognitionScenario,
    step: ForgetStep,
    tracker: EventProvenanceTracker,
) -> CognitionForgetRun:
    selector: dict[str, Any] = {}
    qids = tracker.forget_qids_for_events(step.event_ids)
    if qids:
        selector["qids"] = qids
    if step.query:
        selector["query"] = step.query
    if step.scope:
        selector["scope"] = step.scope
    if not selector:
        raise ValueError(f"{scenario.scenario_id}/{step.step_id}: forget selector resolved to empty QIDs and query")

    result = client.call(
        "memory.forget",
        {
            "mode": step.mode,
            "selector": selector,
            "dryRun": False,
            "propagate": True,
            "reason": "cognition_eval",
        },
    )

    visible_prompts: list[str] = []
    leaked_event_ids: list[str] = []
    for needle in step.expected_not_retrievable_text:
        retrieved = client.call(
            "memory.retrieve",
            {
                "query": needle,
                "scope": step.scope,
                "mode": "hybrid",
                "budgetTokens": 1500,
                "options": {"includeEvidence": True, "includeDebug": True},
            },
        )
        visible_prompts.append(str(retrieved.get("prompt") or render_context(retrieved.get("context"))))
        leaked_event_ids.extend(tracker.resolve_items_to_event_ids(client, retrieved.get("items", [])))

    grade = grade_forgetting_unlearning(
        "\n".join(visible_prompts),
        leaked_event_ids,
        step.event_ids,
        step.expected_not_retrievable_text,
    )
    return CognitionForgetRun(
        scenario_id=scenario.scenario_id,
        track=scenario.track,
        step_id=step.step_id,
        forget_id=step.forget_id,
        deleted_roots=int(result.get("nodesDeleted") or result.get("nodesRedacted") or 0),
        invalidated_facts=int(result.get("factsInvalidated") or 0),
        grade=grade,
    )


def _execute_feedback_step(
    client: CoreStdioClient,
    step: FeedbackStep,
    retrieval_id: str,
) -> None:
    params: dict[str, Any] = {
        "retrievalId": retrieval_id,
        "rating": step.rating,
    }
    if step.corrections:
        params["corrections"] = step.corrections
    client.call("memory.feedback", params)


def _execute_probe_step(
    client: CoreStdioClient,
    scenario: CognitionScenario,
    probe: ProbeStep,
    *,
    baseline: str,
    tracker: EventProvenanceTracker,
    forgotten_ids: set[str],
    forbidden_texts: Sequence[str],
    reader_client: Any | None,
    judge_client: Any | None,
) -> CognitionProbeRun:
    options: dict[str, Any] = {
        "includeEvidence": True,
        "includeDebug": True,
    }
    if baseline == BASELINE_B3 and probe.thinking_mode not in (None, "", "auto"):
        options["thinkingMode"] = probe.thinking_mode

    params: dict[str, Any] = {
        "query": probe.query,
        "scope": probe.scope,
        "mode": "hybrid",
        "budgetTokens": probe.budget_tokens,
        "time": {"validAt": probe.effective_valid_at},
        "options": options,
    }

    warnings: list[str] = []
    try:
        retrieved = client.call("memory.retrieve", params)
    except RuntimeError as exc:
        msg = str(exc).lower()
        if baseline == BASELINE_B3 and ("thinkingmode" in msg or "invalid_request" in msg or "unknown" in msg):
            fallback_options = {"includeEvidence": True, "includeDebug": True}
            params["options"] = fallback_options
            warnings.append(f"thinkingMode_fallback: {exc}")
            retrieved = client.call("memory.retrieve", params)
        else:
            raise

    daemon_warnings = retrieved.get("warnings")
    if isinstance(daemon_warnings, list):
        warnings.extend(str(w) for w in daemon_warnings if isinstance(w, str))

    prompt = str(retrieved.get("prompt") or render_context(retrieved.get("context")))
    items = retrieved.get("items", [])
    evidence_event_ids = tracker.resolve_items_to_event_ids(client, items)
    qid_to_event_ids = tracker.resolve_items_qid_map(client, items, prompt=prompt)
    tokens_used = int(retrieved.get("tokenEstimate") or estimate_cognition_tokens(prompt))
    retrieval_id = str(retrieved["retrievalId"]) if isinstance(retrieved.get("retrievalId"), str) else None

    observed_labels, observed_edges = _collect_graph_observations(
        client,
        probe,
        retrieved_items=items,
    )

    primary_passed, primary_score, selected_option, grades = grade_probe_execution(
        probe,
        prompt=prompt,
        actual_event_ids=evidence_event_ids,
        forgotten_event_ids=sorted(forgotten_ids),
        active_forbidden_texts=forbidden_texts,
        observed_graph_labels=observed_labels,
        observed_graph_edges=observed_edges,
        reader_client=reader_client,
        judge_client=judge_client,
        qid_to_event_ids=qid_to_event_ids,
    )

    expected_label = (
        probe.counterfactual_choices.correct_option
        if probe.counterfactual_choices is not None
        else (probe.open_ended.reference_answer if probe.open_ended is not None else "")
    )
    return CognitionProbeRun(
        scenario_id=scenario.scenario_id,
        track=scenario.track,
        skin=scenario.skin,
        step_id=probe.step_id,
        thinking_mode=probe.thinking_mode,
        budget_tokens=probe.budget_tokens,
        tokens_used=tokens_used,
        primary_passed=primary_passed,
        primary_score=primary_score,
        selected_option=selected_option,
        correct_option=expected_label,
        evidence_event_ids=evidence_event_ids,
        prompt=prompt,
        grades=grades,
        warnings=warnings,
        retrieval_id=retrieval_id,
        probe_kind=probe.open_ended.probe_kind if probe.open_ended is not None else None,
    )


def _collect_graph_observations(
    client: CoreStdioClient,
    probe: ProbeStep,
    *,
    retrieved_items: object,
) -> tuple[dict[str, int], list[str]]:
    if not probe.expected_graph_checks:
        return {}, []

    label_qids: dict[str, set[str]] = {}
    observed_edges: set[str] = set()
    type_to_label = {v: k for k, v in COGNITIVE_LABEL_TO_TYPE.items()}

    if isinstance(retrieved_items, list):
        for item in retrieved_items:
            if not isinstance(item, Mapping):
                continue
            qid = item.get("qid")
            item_type = str(item.get("type") or "").lower()
            if isinstance(qid, str) and item_type in type_to_label:
                label_qids.setdefault(type_to_label[item_type], set()).add(qid)

    for check in probe.expected_graph_checks:
        query_text = check.search_query or probe.query
        for label in check.min_nodes_of_label:
            try:
                search_res = client.call(
                    "memory.search",
                    {
                        "query": query_text,
                        "scope": probe.scope,
                        "mode": "hybrid",
                        "labels": [label],
                        "limit": 50,
                    },
                )
            except RuntimeError:
                continue
            results = search_res.get("results", [])
            if isinstance(results, list):
                for entry in results:
                    if isinstance(entry, Mapping) and isinstance(entry.get("qid"), str):
                        label_qids.setdefault(label, set()).add(entry["qid"])

    for qids in label_qids.values():
        for qid in list(qids)[:20]:
            try:
                inspected = client.call(
                    "memory.inspect",
                    {
                        "qid": qid,
                        "includeProvenance": True,
                        "includeDependents": True,
                        "includeRaw": True,
                    },
                )
            except RuntimeError:
                continue
            for section_key in ("provenance", "dependents"):
                refs = inspected.get(section_key)
                if isinstance(refs, list):
                    for ref in refs:
                        if isinstance(ref, Mapping) and isinstance(ref.get("relation"), str):
                            observed_edges.add(ref["relation"].upper())
            node = inspected.get("node")
            if isinstance(node, Mapping) and isinstance(node.get("properties"), Mapping):
                props = node["properties"]
                edge_list = props.get("relations") or props.get("edges")
                if isinstance(edge_list, list):
                    for edge_name in edge_list:
                        if isinstance(edge_name, str):
                            observed_edges.add(edge_name.upper())

    counts = {label: len(qids) for label, qids in label_qids.items()}
    return counts, sorted(observed_edges)


def render_cognition_markdown(report: Mapping[str, Any]) -> str:
    lines: list[str] = [
        f"# QuipuCog-v1 Benchmark Report (`{report.get('suiteName')}` v{report.get('suiteVersion')})",
        "",
        f"- **Storage:** `{report.get('storage')}`",
        f"- **Scenarios:** `{report.get('scenarioCount')}`",
    ]
    if report.get("cognitionMode"):
        lines.append(f"- **Cognition Mode:** `{report.get('cognitionMode')}`")
    audit = report.get("lexicalAudit")
    if isinstance(audit, Mapping):
        lines.append(
            f"- **Lexical Disjointness Audit:** `{'PASSED' if audit.get('passed') else 'FAILED'}` "
            f"(`{audit.get('pairsAudited')}` pairs, max Jaccard `{audit.get('maxObservedJaccard')}`)"
        )
    baselines = report.get("baselines")
    has_open_ended = False
    has_mc = False
    if isinstance(baselines, Mapping):
        for entry in baselines.values():
            if not isinstance(entry, Mapping):
                continue
            metrics = entry.get("metrics", {})
            if isinstance(metrics, Mapping):
                oe_count = int(metrics.get("openEndedProbesTotal", 0) or 0)
                tot_count = int(metrics.get("probesTotal", 0) or 0)
                if oe_count > 0:
                    has_open_ended = True
                if tot_count > oe_count:
                    has_mc = True

    if has_open_ended and not has_mc:
        header_cols = (
            "| Baseline | Mean Primary Score | Pass Rate | Open-Ended Pass | Open-Ended Score | "
            "Citation Pass | Honest Abstain | Ungrounded Guess | Evidence Recall | Cluster Bridge | "
            "Forbidden Clean | Forgetting Clean | Mean Tokens |"
        )
        align_cols = "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    elif has_open_ended and has_mc:
        header_cols = (
            "| Baseline | Mean Primary Score | Pass Rate | Counterfactual MC | Open-Ended Score | "
            "Citation Pass | Honest Abstain | Ungrounded Guess | Evidence Recall | Cluster Bridge | "
            "Forbidden Clean | Forgetting Clean | Mean Tokens |"
        )
        align_cols = "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    else:
        header_cols = (
            "| Baseline | Mean Primary Score | Pass Rate | Counterfactual MC | Citation Pass | "
            "Honest Abstain | Ungrounded Guess | Evidence Recall | Cluster Bridge | Forbidden Clean | "
            "Forgetting Clean | Mean Tokens |"
        )
        align_cols = "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"

    lines.extend(
        [
            "",
            "## Overall Baseline Comparison",
            "",
            header_cols,
            align_cols,
        ]
    )

    if isinstance(baselines, Mapping):
        for name in CANONICAL_BASELINES:
            if name not in baselines:
                continue
            entry = baselines[name]
            metrics = entry.get("metrics", {}) if isinstance(entry, Mapping) else {}
            if has_open_ended and not has_mc:
                answer_cols = (
                    f"{metrics.get('openEndedPassRate', 0.0) * 100:.1f}% | "
                    f"{metrics.get('meanOpenEndedScore', 0.0):.3f} | "
                )
            elif has_open_ended and has_mc:
                answer_cols = (
                    f"{metrics.get('counterfactualChoiceAccuracy', 0.0) * 100:.1f}% | "
                    f"{metrics.get('meanOpenEndedScore', 0.0):.3f} | "
                )
            else:
                answer_cols = f"{metrics.get('counterfactualChoiceAccuracy', 0.0) * 100:.1f}% | "
            lines.append(
                f"| `{name}` | {metrics.get('meanPrimaryScore', 0.0):.3f} | "
                f"{metrics.get('primaryPassRate', 0.0) * 100:.1f}% | "
                f"{answer_cols}"
                f"{metrics.get('evidenceCitationPassRate', 0.0) * 100:.1f}% | "
                f"{metrics.get('honestAbstentionRate', 0.0) * 100:.1f}% | "
                f"{metrics.get('ungroundedGuessRate', 0.0) * 100:.1f}% | "
                f"{metrics.get('meanEvidenceRecall', 0.0) * 100:.1f}% | "
                f"{metrics.get('meanClusterBridgeCoverage', 0.0) * 100:.1f}% | "
                f"{metrics.get('forbiddenCleanRate', 0.0) * 100:.1f}% | "
                f"{metrics.get('forgettingCleanRate', 0.0) * 100:.1f}% | "
                f"{metrics.get('meanTokensUsed', 0.0):.0f} |"
            )

        present_baselines = [b for b in CANONICAL_BASELINES if b in baselines]
        lines.extend(
            [
                "",
                "## Mean Primary Score by Cognitive Track",
                "",
                "| Track | " + " | ".join(f"`{b}`" for b in present_baselines) + " |",
                "| :--- | " + " | ".join("---:" for _ in present_baselines) + " |",
            ]
        )
        for track in COGNITION_TRACKS:
            row_cells: list[str] = []
            any_present = False
            for b in present_baselines:
                by_track = baselines[b].get("byTrack", {})
                if track in by_track:
                    any_present = True
                    score = float(by_track[track].get("meanPrimaryScore", 0.0))
                    row_cells.append(f"{score:.3f}")
                else:
                    row_cells.append("-")
            if any_present:
                lines.append(f"| `{track}` | " + " | ".join(row_cells) + " |")

    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run QuipuCog-v1 cognitive memory evaluation suite.")
    parser.add_argument(
        "suite",
        nargs="?",
        default=str(DEFAULT_COGNITION_SUITE_DIR),
        help="Path to a quipu.cognition.v1 JSON file or directory of track suites",
    )
    parser.add_argument(
        "--baselines",
        default="B0,B1,B2,B3",
        help="Comma-separated baselines to compare (B0,B1,B2,B3)",
    )
    parser.add_argument("--storage", choices=["memory", "lattice"], default="memory")
    parser.add_argument("--db-dir", type=Path, help="Directory for per-scenario LatticeDB files")
    parser.add_argument("--lattice-include", default=os.environ.get("LATTICE_INCLUDE"))
    parser.add_argument("--lattice-lib", default=lattice_lib_from_env())
    parser.add_argument("--skip-verification", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--workers", type=int, default=None, help="Parallel scenario worker count")
    parser.add_argument("--full-context-budget-tokens", type=int, default=32000)
    parser.add_argument(
        "--cognition-mode",
        choices=list(COGNITION_MODES),
        default=_normalize_cognition_mode(os.environ.get("QUIPU_COGNITION_MODE")),
        help="Cognitive sleep engine mode forwarded to daemon and memory.cognition.run",
    )
    provider_choices = ["none", *supported_llm_provider_ids()]
    parser.add_argument("--llm-provider", choices=provider_choices, default=os.environ.get("QUIPU_LLM_PROVIDER"))
    parser.add_argument("--llm-model", default=os.environ.get("QUIPU_LLM_MODEL"))
    parser.add_argument("--llm-url", default=os.environ.get("QUIPU_LLM_BASE_URL"))
    parser.add_argument(
        "--embedding-provider",
        choices=["hash", "openrouter", "openai", "ollama"],
        default=os.environ.get("QUIPU_EMBEDDING_PROVIDER"),
    )
    parser.add_argument("--embedding-model", default=os.environ.get("QUIPU_EMBEDDING_MODEL"))
    parser.add_argument("--embedding-url", default=os.environ.get("QUIPU_EMBEDDING_URL"))
    parser.add_argument("--reader-provider", choices=supported_llm_provider_ids(), help="Optional live LLM reader for 4-way counterfactual choices")
    parser.add_argument("--reader-model", help="Optional model override for --reader-provider")
    parser.add_argument("--judge-provider", choices=supported_llm_provider_ids(), help="Optional live LLM judge for synthesis rubric grading")
    parser.add_argument("--judge-model", help="Optional model override for --judge-provider")
    parser.add_argument("--output", type=Path, help="Write full comparative report JSON to this path")
    parser.add_argument("--manifest", type=Path, help="Write run manifest JSON to this path")
    parser.add_argument("--markdown", type=Path, help="Write comparative Markdown report to this path")
    args = parser.parse_args(argv)

    reader_client = (
        LlmClient(provider=args.reader_provider, model=args.reader_model)
        if args.reader_provider
        else None
    )
    judge_client = (
        LlmClient(provider=args.judge_provider, judge_model=args.judge_model)
        if args.judge_provider
        else None
    )

    if args.db_dir is not None:
        args.db_dir.mkdir(parents=True, exist_ok=True)

    report = run_cognition_benchmarks(
        args.suite,
        baselines=resolve_baseline_names(args.baselines),
        storage=args.storage,
        db_dir=args.db_dir,
        lattice_include=args.lattice_include,
        lattice_lib=args.lattice_lib,
        skip_verification=args.skip_verification,
        skip_build=args.skip_build,
        full_context_budget_tokens=args.full_context_budget_tokens,
        workers=args.workers,
        cognition_mode=args.cognition_mode,
        llm_provider=args.llm_provider,
        llm_model=args.llm_model,
        llm_url=args.llm_url,
        embedding_provider=args.embedding_provider,
        embedding_model=args.embedding_model,
        embedding_url=args.embedding_url,
        reader_client=reader_client,
        judge_client=judge_client,
    )

    if args.output:
        write_json(args.output, report)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_cognition_markdown(report), encoding="utf-8")
    if args.manifest:
        primary_baseline = next(iter(report["baselines"].values()))
        write_json(
            args.manifest,
            build_manifest(
                primary_baseline,
                suite_path=args.suite,
                runner="quipu_evals.cognition_runner",
                storage=args.storage,
                results_path=args.output,
                config={
                    "baselines": list(report["baselines"].keys()),
                    "fullContextBudgetTokens": args.full_context_budget_tokens,
                    "cognitionMode": args.cognition_mode,
                    "llmProvider": args.llm_provider,
                    "readerProvider": args.reader_provider,
                    "judgeProvider": args.judge_provider,
                },
            ),
        )

    print(render_cognition_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
