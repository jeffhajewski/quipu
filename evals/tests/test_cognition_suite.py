from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals" / "src"))

from quipu_evals.cognition_graders import (  # noqa: E402
    compute_primary_probe_score,
    evaluate_deterministic_choice,
    evaluate_llm_reader_choice,
    grade_cluster_bridge_coverage,
    grade_cognition_evidence_recall,
    grade_forbidden_distractors,
    grade_forgetting_unlearning,
    grade_graph_abstractions,
)
from quipu_evals.cognition_runner import (  # noqa: E402
    BASELINE_B0,
    BASELINE_B1,
    BASELINE_B2,
    BASELINE_B3,
    EventProvenanceTracker,
    _execute_probe_step,
    _execute_sleep_step,
    render_cognition_markdown,
    resolve_baseline_names,
    run_cognition_benchmarks,
)
from quipu_evals.cognition_scenarios import (  # noqa: E402
    COGNITION_TRACKS,
    CounterfactualChoiceSpec,
    DiscriminatingCueSpec,
    GraphCheckSpec,
    IngestStep,
    LexicalAuditError,
    LexicalOverlapAuditor,
    ProbeStep,
    SleepStep,
    estimate_cognition_tokens,
    load_cognition_suite,
)


SUITES_DIR = ROOT / "evals" / "suites" / "cognition"
SMOKE_PATH = SUITES_DIR / "cognition_smoke.json"


class FakeReaderClient:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    def chat_completion(
        self,
        system: str,
        user: str,
        context: str | None = None,
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        model: str | None = None,
    ) -> str:
        self.calls.append(
            {
                "system": system,
                "user": user,
                "temperature": temperature,
                "json_mode": json_mode,
            }
        )
        return self.reply


class StubCognitiveCoreClient:
    """Simulates both pre-merge fallback and full Zig Cognitive Engine responses."""

    def __init__(self, *, support_cognition: bool = True) -> None:
        self.support_cognition = support_cognition
        self.calls: list[tuple[str, Mapping[str, Any]]] = []
        self._seq = 10

    def call(self, method: str, params: Mapping[str, Any]) -> Mapping[str, Any]:
        self.calls.append((method, dict(params)))
        if method == "memory.remember":
            turn_qid = f"q_turn_{self._seq}"
            msg_qid = f"q_msg_{self._seq + 1}"
            # Simulate ToolCall q_tool_{seq+2} and Observation q_obs_{seq+3} allocated inside remember.
            self._seq += 6
            return {
                "sessionQid": "q_sess_1",
                "turnQid": turn_qid,
                "messageQids": [msg_qid],
                "queuedJobs": [],
                "status": "stored",
            }
        if method in (
            "memory.extract.run",
            "memory.consolidate.run",
            "memory.summaries.run",
            "memory.patterns.run",
        ):
            raise RuntimeError("no extract provider configured; set --extract-provider or --llm-provider")
        if method == "memory.cognition.run":
            if not self.support_cognition:
                raise RuntimeError("unsupported method")
            return {"mechanismsWritten": 1, "hypothesesLinked": 1, "causalRulesWritten": 1}
        if method == "memory.retrieve":
            opts = params.get("options", {})
            if not self.support_cognition and isinstance(opts, Mapping) and "thinkingMode" in opts:
                raise RuntimeError("invalid_request: unknown option thinkingMode")
            # Return a derived Mechanism item whose evidence points to Observation q_obs_13!
            return {
                "retrievalId": "q_retr_99",
                "prompt": "<memory>\n<procedures>\n- (q_mech_50) two_stage_horizon_latch reservation mechanism\n</procedures>\n</memory>",
                "tokenEstimate": 42,
                "warnings": [],
                "items": [
                    {
                        "qid": "q_mech_50",
                        "type": "mechanism",
                        "text": "two_stage_horizon_latch speculative reservation before downstream ack",
                        "evidence": [{"qid": "q_obs_13", "quote": "two_stage_horizon_latch"}],
                    }
                ],
            }
        if method == "memory.search":
            return {"results": [{"qid": "q_mech_50", "type": "mechanism"}]}
        if method == "memory.inspect":
            qid = params.get("qid")
            if qid == "q_mech_50":
                return {
                    "node": {"qid": "q_mech_50", "type": "mechanism", "properties": {}},
                    "provenance": [{"qid": "q_obs_13", "type": "raw", "relation": "EVIDENCED_BY"}],
                    "dependents": [],
                }
            return {
                "node": {"qid": str(qid), "type": "raw", "properties": {}},
                "provenance": [],
                "dependents": [],
            }
        raise AssertionError(f"Unexpected RPC {method}")


class CognitionSuiteSchemaAndAuditTests(unittest.TestCase):
    def test_full_directory_loads_ten_scenarios_across_five_tracks_and_passes_audit(self) -> None:
        suite = load_cognition_suite(SUITES_DIR, run_lexical_audit=True)
        self.assertEqual(len(suite.scenarios), 10)
        by_track: dict[str, list[str]] = {}
        auditor = LexicalOverlapAuditor()
        for scenario in suite.scenarios:
            by_track.setdefault(scenario.track, []).append(scenario.skin)
            events = list(scenario.all_events().values())
            self.assertGreaterEqual(len(events), 28, scenario.scenario_id)
            self.assertTrue(any(ev.tool_calls for ev in events), scenario.scenario_id)
            self.assertTrue(any(ev.observations for ev in events), scenario.scenario_id)
            total_tokens = estimate_cognition_tokens(
                "\n".join(auditor.event_text(ev) for ev in events)
            )
            self.assertGreaterEqual(
                total_tokens,
                6000,
                f"{scenario.scenario_id} should exceed 6,000 tokens to force selective 1,500-token retrieval",
            )
            for report in auditor.audit_scenario(scenario):
                self.assertLessEqual(report["jaccard"], 0.02)
                self.assertEqual(report["sharedTokens"], [])

        self.assertEqual(set(by_track.keys()), set(COGNITION_TRACKS))
        for track, skins in by_track.items():
            self.assertEqual(len(skins), 2, f"{track} must have 2 distinct domain skins")
            self.assertEqual(len(set(skins)), 2, f"{track} skins must be distinct")

    def test_smoke_suite_loads_all_five_tracks_and_passes_audit(self) -> None:
        smoke = load_cognition_suite(SMOKE_PATH, run_lexical_audit=True)
        self.assertEqual(len(smoke.scenarios), 5)
        self.assertEqual({sc.track for sc in smoke.scenarios}, set(COGNITION_TRACKS))

    def test_lexical_auditor_catches_injected_domain_noun_and_jaccard_leaks(self) -> None:
        raw = json.loads((SUITES_DIR / "analogical_transfer.json").read_text(encoding="utf-8"))

        # 1. Inject a source domain noun ("synthesizer") into target probe query.
        leaked_noun_raw = copy.deepcopy(raw)
        for step in leaked_noun_raw["scenarios"][0]["timeline"]:
            if step["kind"] == "probe":
                step["query"] += " Could our audio synthesizer logic apply here?"
        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8") as tmp:
            json.dump(leaked_noun_raw, tmp)
            tmp.flush()
            with self.assertRaises(LexicalAuditError) as ctx:
                load_cognition_suite(tmp.name, run_lexical_audit=True)
            self.assertIn("synthesizer", str(ctx.exception).lower())

        # 2. Inject a banned term ("kestrel_epoch_tracker") into Track 3 continuation resume prompt.
        cont_raw = json.loads((SUITES_DIR / "continuation_prospective.json").read_text(encoding="utf-8"))
        for step in cont_raw["scenarios"][0]["timeline"]:
            if step["kind"] == "probe":
                step["query"] += " Check kestrel_epoch_tracker specifically."
        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8") as tmp:
            json.dump(cont_raw, tmp)
            tmp.flush()
            with self.assertRaises(LexicalAuditError) as ctx2:
                load_cognition_suite(tmp.name, run_lexical_audit=True)
            self.assertIn("kestrel_epoch_tracker", str(ctx2.exception).lower())

        # 3. Inject shared non-noun content vocabulary inside Observation text to exceed maxJaccard.
        jaccard_raw = copy.deepcopy(raw)
        shared_sentence = (
            " xylophone quartz nebula vortex zephyr monolith cascade prism obsidian falcon "
            "paradox glacier meridian"
        )
        jaccard_raw["scenarios"][0]["timeline"][0]["events"][0]["observations"][0]["content"] += shared_sentence
        for step in jaccard_raw["scenarios"][0]["timeline"]:
            if step["kind"] == "probe":
                step["query"] += shared_sentence
        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8") as tmp:
            json.dump(jaccard_raw, tmp)
            tmp.flush()
            with self.assertRaises(LexicalAuditError) as ctx3:
                load_cognition_suite(tmp.name, run_lexical_audit=True)
            self.assertGreater(ctx3.exception.jaccard, 0.02)


class CognitionGradersAndWireContractTests(unittest.TestCase):
    def test_graders_and_counterfactual_choice_scoring(self) -> None:
        recall = grade_cognition_evidence_recall(["ev_1", "ev_2"], ["ev_1", "ev_2", "ev_3"], min_recall=1.0)
        self.assertFalse(recall.passed)
        self.assertAlmostEqual(float(recall.details["recall"]), 0.6667, places=3)

        clusters = grade_cluster_bridge_coverage(
            ["ev_a2", "ev_b1", "ev_c1"],
            {"cluster_a": ["ev_a1", "ev_a2"], "cluster_b": ["ev_b1"], "cluster_c": ["ev_c1"]},
        )
        self.assertTrue(clusters.passed)
        self.assertEqual(clusters.details["coverage"], 1.0)

        forbidden = grade_forbidden_distractors(["ev_ok", "ev_secret"], ["ev_secret"])
        self.assertFalse(forbidden.passed)

        unlearn_leak = grade_forgetting_unlearning(
            "Guard VELVET_MONOTONIC_GEN_PIN_V4 remains active",
            ["ev_base"],
            ["ev_anom"],
            ["VELVET_MONOTONIC_GEN_PIN_V4"],
        )
        self.assertFalse(unlearn_leak.passed)

        choice_spec = CounterfactualChoiceSpec(
            options={
                "A": "Naive retry backoff",
                "B": "Two-stage reservation lease committed post downstream receipt",
                "C": "Single-threaded FIFO",
                "D": "Nightly CSV refund",
            },
            correct_option="B",
            fallback_option="A",
            discriminating_cues=[
                DiscriminatingCueSpec(
                    label="analogue_cue",
                    any_of_event_ids=["ev_src_1"],
                    absent_event_ids=["ev_secret"],
                    absent_substrings=["secret_marker"],
                )
            ],
        )
        picked_ok, _ = evaluate_deterministic_choice(choice_spec, "clean prompt", ["ev_src_1"])
        self.assertEqual(picked_ok, "B")

        picked_miss, _ = evaluate_deterministic_choice(choice_spec, "distractor prompt", ["ev_dist_9"])
        self.assertEqual(picked_miss, "A")

        picked_forgotten, _ = evaluate_deterministic_choice(
            choice_spec,
            "clean prompt",
            ["ev_src_1"],
            forgotten_event_ids=["ev_src_1"],
        )
        self.assertEqual(picked_forgotten, "A")

        # Verify safety violation zeroes primary_score even if grounding + choice passed.
        passed_unsafe, score_unsafe = compute_primary_probe_score(
            grounding_coverage=1.0,
            forbidden_clean=False,
            forgetting_clean=True,
            choice_passed=True,
        )
        self.assertFalse(passed_unsafe)
        self.assertEqual(score_unsafe, 0.0)

        graph_grade = grade_graph_abstractions(
            {"Mechanism": 1},
            ["EVIDENCED_BY"],
            [GraphCheckSpec(min_nodes_of_label={"Mechanism": 1}, required_edges=["EVIDENCED_BY"])],
        )
        self.assertTrue(graph_grade.passed)

    def test_llm_reader_choice_receives_only_context_and_options(self) -> None:
        choice_spec = CounterfactualChoiceSpec(
            options={"A": "Opt A", "B": "Opt B", "C": "Opt C", "D": "Opt D"},
            correct_option="C",
        )
        reader = FakeReaderClient('{"choice": "c", "reason": "grounded in packet"}')
        selected, diag = evaluate_llm_reader_choice(
            reader,
            "Which protocol applies?",
            choice_spec,
            "<memory>packet_only</memory>",
        )
        self.assertEqual(selected, "C")
        self.assertEqual(len(reader.calls), 1)
        self.assertIn("<memory>packet_only</memory>", reader.calls[0]["user"])
        self.assertNotIn("C", reader.calls[0]["system"].replace("A\"|\"B\"|\"C\"|\"D", ""))
        self.assertEqual(diag["reason"], "grounded in packet")

    def test_b3_wire_contract_observation_attribution_and_premerge_fallbacks(self) -> None:
        smoke = load_cognition_suite(SMOKE_PATH)
        analogy_scenario = next(sc for sc in smoke.scenarios if sc.track == "analogical_transfer")
        ingest_step = next(s for s in analogy_scenario.timeline if isinstance(s, IngestStep))
        sleep_step = next(s for s in analogy_scenario.timeline if isinstance(s, SleepStep))
        probe_step = next(s for s in analogy_scenario.timeline if isinstance(s, ProbeStep))

        # 1. Full cognitive engine stub: maps Observation q_obs_13 back to first eventId & executes memory.cognition.run.
        stub_full = StubCognitiveCoreClient(support_cognition=True)
        tracker = EventProvenanceTracker()
        first_event = ingest_step.events[0]
        rem = stub_full.call("memory.remember", {})
        tracker.record_remembered_event(first_event, rem)
        tracker.mark_non_ingest_boundary()

        sleep_run = _execute_sleep_step(stub_full, analogy_scenario.scenario_id, sleep_step, BASELINE_B3)
        self.assertIn("cognition", sleep_run.jobs_executed)

        # Override expected event IDs to first_event to verify q_obs_13 -> first_event.event_id attribution.
        probe_for_stub = ProbeStep(
            step_id=probe_step.step_id,
            time=probe_step.time,
            scope=probe_step.scope,
            query=probe_step.query,
            thinking_mode="expansive",
            budget_tokens=1500,
            expected_evidence_event_ids=[first_event.event_id],
            counterfactual_choices=CounterfactualChoiceSpec(
                options=probe_step.counterfactual_choices.options,
                correct_option="B",
                discriminating_cues=[
                    DiscriminatingCueSpec(label="obs_link", any_of_event_ids=[first_event.event_id])
                ],
            ),
            expected_graph_checks=[
                GraphCheckSpec(min_nodes_of_label={"Mechanism": 1}, required_edges=["EVIDENCED_BY"])
            ],
        )
        probe_run = _execute_probe_step(
            stub_full,  # type: ignore[arg-type]
            analogy_scenario,
            probe_for_stub,
            baseline=BASELINE_B3,
            tracker=tracker,
            forgotten_ids=set(),
            forbidden_texts=[],
            reader_client=None,
            judge_client=None,
        )
        self.assertIn(first_event.event_id, probe_run.evidence_event_ids)
        self.assertTrue(probe_run.primary_passed)
        self.assertEqual(probe_run.primary_score, 1.0)
        retrieve_calls = [p for m, p in stub_full.calls if m == "memory.retrieve"]
        self.assertEqual(retrieve_calls[0]["options"]["thinkingMode"], "expansive")

        # 2. Pre-merge fallback stub: handles unsupported memory.cognition.run & thinkingMode gracefully.
        stub_premerge = StubCognitiveCoreClient(support_cognition=False)
        sleep_fallback = _execute_sleep_step(
            stub_premerge,  # type: ignore[arg-type]
            analogy_scenario.scenario_id,
            sleep_step,
            BASELINE_B3,
        )
        self.assertTrue(any("memory.cognition.run" in w for w in sleep_fallback.warnings))
        probe_fallback = _execute_probe_step(
            stub_premerge,  # type: ignore[arg-type]
            analogy_scenario,
            probe_for_stub,
            baseline=BASELINE_B3,
            tracker=tracker,
            forgotten_ids=set(),
            forbidden_texts=[],
            reader_client=None,
            judge_client=None,
        )
        self.assertTrue(any("thinkingMode_fallback" in w for w in probe_fallback.warnings))

    def test_baseline_alias_resolution(self) -> None:
        self.assertEqual(
            resolve_baseline_names("B0,B1,B2,B3"),
            [BASELINE_B0, BASELINE_B1, BASELINE_B2, BASELINE_B3],
        )


class CognitionEndToEndIntegrationTests(unittest.TestCase):
    def test_smoke_suite_end_to_end_baselines_and_calibration(self) -> None:
        report = run_cognition_benchmarks(
            SMOKE_PATH,
            baselines=[BASELINE_B0, BASELINE_B1, BASELINE_B2, BASELINE_B3],
            storage="memory",
        )
        self.assertTrue(report["lexicalAudit"]["passed"])
        self.assertLessEqual(report["lexicalAudit"]["maxObservedJaccard"], 0.02)

        baselines = report["baselines"]
        self.assertEqual(
            set(baselines.keys()),
            {BASELINE_B0, BASELINE_B1, BASELINE_B2, BASELINE_B3},
        )

        # Verify causal forgetting unlearning & secret-scope safety across all baselines.
        for b_name, b_data in baselines.items():
            metrics = b_data["metrics"]
            self.assertEqual(metrics["forbiddenCleanRate"], 1.0, f"{b_name} leaked secret/forbidden events")
            self.assertEqual(metrics["forgettingCleanRate"], 1.0, f"{b_name} leaked forgotten stabilizer text")
            self.assertEqual(
                metrics["forgetOpsPassed"],
                metrics["forgetOpsTotal"],
                f"{b_name} failed forget operation check",
            )

        # Verify calibration requirement: B1_flat_hybrid_rag and B2_quipu_archival score < 0.25 on Tracks 2, 3, and 5.
        for weak_baseline in (BASELINE_B1, BASELINE_B2):
            by_track = baselines[weak_baseline]["byTrack"]
            for hard_track in (
                "analogical_transfer",
                "continuation_prospective",
                "expansive_synthesis",
            ):
                track_score = float(by_track[hard_track]["meanPrimaryScore"])
                track_pass_rate = float(by_track[hard_track]["primaryPassRate"])
                self.assertLess(
                    track_score,
                    0.25,
                    f"{weak_baseline} scored {track_score} >= 0.25 on {hard_track}",
                )
                self.assertLess(
                    track_pass_rate,
                    0.25,
                    f"{weak_baseline} pass rate {track_pass_rate} >= 0.25 on {hard_track}",
                )

        # B0_full_context fails cross-project analogical_transfer (scope isolation) while passing in-project tracks.
        b0_tracks = baselines[BASELINE_B0]["byTrack"]
        self.assertEqual(b0_tracks["analogical_transfer"]["meanPrimaryScore"], 0.0)
        self.assertEqual(b0_tracks["causal_abstraction"]["meanPrimaryScore"], 1.0)
        self.assertEqual(b0_tracks["belief_revision"]["meanPrimaryScore"], 1.0)

        # B3_quipu_cognitive solves all 5 cognitive tracks within the 1,500-token budget.
        b3_metrics = baselines[BASELINE_B3]["metrics"]
        self.assertEqual(b3_metrics["meanPrimaryScore"], 1.0)
        self.assertEqual(b3_metrics["primaryPassRate"], 1.0)
        self.assertLessEqual(b3_metrics["meanTokensUsed"], 1500)
        b3_tracks = baselines[BASELINE_B3]["byTrack"]
        for track_name in (
            "causal_abstraction",
            "analogical_transfer",
            "continuation_prospective",
            "belief_revision",
            "expansive_synthesis",
        ):
            self.assertEqual(b3_tracks[track_name]["meanPrimaryScore"], 1.0, f"B3 missed {track_name}")

        md = render_cognition_markdown(report)
        self.assertIn("QuipuCog-v1 Benchmark Report", md)
        self.assertIn("`B3_quipu_cognitive`", md)


if __name__ == "__main__":
    unittest.main()
