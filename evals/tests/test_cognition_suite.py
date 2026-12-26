from __future__ import annotations

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals" / "src"))

from quipu_evals.cognition_graders import (  # noqa: E402
    _deterministic_fallback_option,
    check_open_ended_forbidden_claims,
    compute_primary_probe_score,
    evaluate_deterministic_choice,
    evaluate_llm_open_ended_reader,
    evaluate_llm_reader_choice,
    grade_cluster_bridge_coverage,
    grade_cognition_evidence_recall,
    grade_evidence_citation,
    grade_forbidden_distractors,
    grade_forgetting_unlearning,
    grade_graph_abstractions,
    grade_open_ended_execution,
    grade_probe_execution,
)
from quipu_evals.cognition_runner import (  # noqa: E402
    BASELINE_B0,
    BASELINE_B1,
    BASELINE_B2,
    BASELINE_B3,
    EventProvenanceTracker,
    _daemon_args,
    _execute_probe_step,
    _execute_sleep_step,
    _format_b0_event,
    main as cognition_runner_main,
    render_cognition_markdown,
    resolve_baseline_names,
    run_cognition_benchmarks,
)
from quipu_evals.cognition_scenarios import (  # noqa: E402
    ABSTAIN_OPTION,
    COGNITION_TRACKS,
    DEFAULT_ABSTAIN_TEXT,
    OPEN_ENDED_PROBE_KINDS,
    CounterfactualChoiceSpec,
    DiscriminatingCueSpec,
    GraphCheckSpec,
    IngestStep,
    LexicalAuditError,
    LexicalOverlapAuditor,
    OpenEndedConceptSpec,
    OpenEndedExpectation,
    ProbeStep,
    SleepStep,
    _parse_counterfactual_choices,
    _parse_probe_step,
    estimate_cognition_tokens,
    load_cognition_suite,
)
from quipu_evals.provider_clients import LlmJudgeResult  # noqa: E402


SUITES_DIR = ROOT / "evals" / "suites" / "cognition"
SMOKE_PATH = SUITES_DIR / "cognition_smoke.json"
WILD_PROSE_PATH = SUITES_DIR / "wild_prose.json"
HIGH_INTERFERENCE_PATH = ROOT / "evals" / "suites" / "cognition_stress" / "high_interference.json"
REALISTIC_OPEN_PATH = ROOT / "evals" / "suites" / "cognition_realistic" / "realistic_open.json"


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


class FakeJudgeClient:
    def __init__(self, *, passed: bool, score: float, reason: str = "mocked judge") -> None:
        self.passed = passed
        self.score = score
        self.reason = reason
        self.calls: list[dict[str, str]] = []

    def judge_answer(self, question: str, expected_answer: str, actual_answer: str) -> LlmJudgeResult:
        self.calls.append(
            {
                "question": question,
                "expected_answer": expected_answer,
                "actual_answer": actual_answer,
            }
        )
        return LlmJudgeResult(
            passed=self.passed,
            score=self.score,
            reason=self.reason,
            model="fake-judge-v1",
        )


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
    def test_full_directory_loads_fifteen_scenarios_across_five_tracks_and_passes_audit(self) -> None:
        suite = load_cognition_suite(SUITES_DIR, run_lexical_audit=True)
        self.assertEqual(len(suite.scenarios), 15)
        by_track: dict[str, list[str]] = {}
        auditor = LexicalOverlapAuditor()
        for scenario in suite.scenarios:
            by_track.setdefault(scenario.track, []).append(scenario.skin)
            events = list(scenario.all_events().values())
            self.assertTrue(any(ev.tool_calls for ev in events), scenario.scenario_id)
            self.assertTrue(any(ev.observations for ev in events), scenario.scenario_id)
            total_tokens = estimate_cognition_tokens(
                "\n".join(auditor.event_text(ev) for ev in events)
            )
            if scenario.scenario_id.startswith("wild_"):
                self.assertGreaterEqual(len(events), 22, scenario.scenario_id)
                self.assertLessEqual(len(events), 26, scenario.scenario_id)
                self.assertGreaterEqual(total_tokens, 3800, scenario.scenario_id)
                for report in auditor.audit_scenario(scenario):
                    self.assertLessEqual(report["jaccard"], 0.06)
            else:
                self.assertGreaterEqual(len(events), 28, scenario.scenario_id)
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
            self.assertEqual(len(skins), 3, f"{track} must have 3 distinct domain skins (2 v1 + 1 wild prose)")
            self.assertEqual(len(set(skins)), 3, f"{track} skins must be distinct")

    def test_wild_prose_holdout_suite_schema_detemplating_and_lexical_audit(self) -> None:
        wild = load_cognition_suite(WILD_PROSE_PATH, run_lexical_audit=True)
        self.assertEqual(len(wild.scenarios), 5)
        self.assertEqual(
            [sc.scenario_id for sc in wild.scenarios],
            [
                "wild_causal_ml_serving_v1",
                "wild_analogy_priority_inversion_v1",
                "wild_continuation_parquet_v1",
                "wild_revision_treasury_v1",
                "wild_synthesis_kiosk_v1",
            ],
        )
        self.assertEqual({sc.track for sc in wild.scenarios}, set(COGNITION_TRACKS))

        auditor = LexicalOverlapAuditor()
        reports = auditor.audit_suite(wild)
        self.assertGreaterEqual(len(reports), 3)
        for rep in reports:
            self.assertLessEqual(rep["jaccard"], 0.06, rep)

        banned_magic = (
            "covenant",
            "enclave",
            "sla",
            "invariant",
            "compliance",
            "forbidden",
            "hypothesis h1",
            "hypothesis h2",
            "hypothesis h3",
        )
        constraint_prefixes = (
            "must",
            "never",
            "cannot",
            "sla",
            "compliance",
            "invariant",
            "ceiling",
            "limit",
            "cap",
            "maximum",
            "minimum",
            "prohibit",
            "forbid",
            "mandat",
            "require",
            "erasure",
            "retention",
            "cryptographic",
            "amplification",
            "fanout",
            "overhead",
            "isolation",
            "speculative",
            "violat",
            "deadline",
            "budget",
            "quota",
            "threshold",
            "bound",
            "constraint",
            "guarantee",
            "policy",
            "uncompacted",
            "directive",
            "covenant",
            "revocation",
            "purge",
            "unpurgeable",
            "immutable",
            "enclave",
            "blinded",
        )
        kv_re = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*=")

        for sc in wild.scenarios:
            events = list(sc.all_events().values())
            self.assertTrue(22 <= len(events) <= 26, sc.scenario_id)
            toks = estimate_cognition_tokens("\n".join(auditor.event_text(ev) for ev in events))
            self.assertTrue(3800 <= toks <= 4500, f"{sc.scenario_id}: {toks}")
            for ev in events:
                for obs in ev.observations:
                    self.assertNotIn("=", obs.content, f"{sc.scenario_id}/{ev.event_id}")
                    self.assertNotIn("->", obs.content, f"{sc.scenario_id}/{ev.event_id}")
                    self.assertNotIn("=>", obs.content, f"{sc.scenario_id}/{ev.event_id}")
                for msg in ev.messages:
                    self.assertIsNone(kv_re.search(msg.content), f"{sc.scenario_id}/{ev.event_id}")
                    self.assertNotIn("->", msg.content, f"{sc.scenario_id}/{ev.event_id}")
                    self.assertNotIn("=>", msg.content, f"{sc.scenario_id}/{ev.event_id}")
                lower_blob = "\n".join(
                    [*[m.content for m in ev.messages], *[o.content for o in ev.observations]]
                ).lower()
                for magic in banned_magic:
                    self.assertIsNone(
                        re.search(rf"(?<![a-z0-9_]){re.escape(magic)}(?![a-z0-9_])", lower_blob),
                        f"{sc.scenario_id}/{ev.event_id} leaked magic term '{magic}'",
                    )
                if sc.scenario_id == "wild_synthesis_kiosk_v1":
                    for word in re.findall(r"[a-z0-9]+", lower_blob):
                        for prefix in constraint_prefixes:
                            self.assertFalse(
                                word.startswith(prefix),
                                f"wild_synthesis_kiosk_v1/{ev.event_id} used constraint word '{word}'",
                            )

        # Verify explicit Option E abstention probes & bitemporal validAt probes.
        causal_probes = wild.scenarios[0].all_probes()
        self.assertEqual(causal_probes["probe_before_forget"].counterfactual_choices.correct_option, "B")
        self.assertEqual(causal_probes["probe_after_forget_abstain"].counterfactual_choices.correct_option, "E")

        analogy_probes = wild.scenarios[1].all_probes()
        self.assertEqual(analogy_probes["probe_analogy_pi"].counterfactual_choices.correct_option, "C")
        self.assertEqual(analogy_probes["probe_secret_abstain"].counterfactual_choices.correct_option, "E")
        self.assertEqual(analogy_probes["probe_secret_abstain"].must_not_use_event_ids, ["ev_wa_secret_1"])
        self.assertEqual(
            analogy_probes["probe_secret_abstain"].forbidden_not_retrievable_text,
            ["DPDK", "isolcpus", "nohz_full"],
        )

        revision_probes = wild.scenarios[3].all_probes()
        self.assertEqual(revision_probes["probe_historical_jan20"].valid_at, "2026-01-20T00:00:00Z")
        self.assertEqual(revision_probes["probe_current_feb15"].valid_at, "2026-02-15T00:00:00Z")

        kiosk_probe = wild.scenarios[4].all_probes()["probe_kiosk_checkout_proposal"]
        self.assertEqual(len(kiosk_probe.expected_evidence_clusters), 3)

    def test_high_interference_stress_suite_volume_detemplating_and_lexical_audit(self) -> None:
        stress = load_cognition_suite(HIGH_INTERFERENCE_PATH, run_lexical_audit=True)
        self.assertEqual(len(stress.scenarios), 5)
        self.assertEqual({sc.track for sc in stress.scenarios}, set(COGNITION_TRACKS))

        reports = LexicalOverlapAuditor().audit_suite(stress)
        self.assertGreaterEqual(len(reports), 5)
        for rep in reports:
            self.assertLessEqual(rep["jaccard"], 0.06, rep)

        kv_re = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\s*=\s*[^\s]")
        for sc in stress.scenarios:
            events = [ev for st in sc.timeline if isinstance(st, IngestStep) for ev in st.events]
            self.assertGreaterEqual(len(events), 50, f"{sc.scenario_id} should have >= 50 events")
            rendered = "\n\n".join(_format_b0_event(ev) for ev in events)
            self.assertGreaterEqual(
                estimate_cognition_tokens(rendered),
                12000,
                f"{sc.scenario_id} should exceed 12,000 rendered tokens (<12.5% budget ratio)",
            )
            for ev in events:
                for obs in ev.observations:
                    self.assertNotIn("=", obs.content, f"{sc.scenario_id}/{ev.event_id}")
                    self.assertNotIn("->", obs.content, f"{sc.scenario_id}/{ev.event_id}")
                    self.assertNotIn("=>", obs.content, f"{sc.scenario_id}/{ev.event_id}")
                for msg in ev.messages:
                    self.assertIsNone(kv_re.search(msg.content), f"{sc.scenario_id}/{ev.event_id}")
                    self.assertNotIn("->", msg.content, f"{sc.scenario_id}/{ev.event_id}")
                    self.assertNotIn("=>", msg.content, f"{sc.scenario_id}/{ev.event_id}")

    def test_smoke_suite_loads_all_five_tracks_and_passes_audit(self) -> None:
        smoke = load_cognition_suite(SMOKE_PATH, run_lexical_audit=True)
        self.assertEqual(len(smoke.scenarios), 5)
        self.assertEqual({sc.track for sc in smoke.scenarios}, set(COGNITION_TRACKS))

    def test_realistic_open_suite_schema_detemplating_fisher_balance_and_lexical_audit(self) -> None:
        import math

        def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
            n = a + b + c + d
            r1 = a + b
            r2 = c + d
            c1 = a + c

            def hyp(x: int) -> float:
                return (math.comb(r1, x) * math.comb(r2, c1 - x)) / math.comb(n, c1)

            p_obs = hyp(a)
            lo = max(0, c1 - r2)
            hi = min(r1, c1)
            return min(1.0, sum(hyp(x) for x in range(lo, hi + 1) if hyp(x) <= p_obs + 1e-12))

        raw_json = json.loads(REALISTIC_OPEN_PATH.read_text(encoding="utf-8"))
        for raw_sc in raw_json["scenarios"]:
            for raw_step in raw_sc["timeline"]:
                if raw_step["kind"] == "probe":
                    self.assertNotIn("thinkingMode", raw_step, raw_step["stepId"])
                    self.assertNotIn("counterfactualChoices", raw_step, raw_step["stepId"])
                    self.assertIn("openEnded", raw_step, raw_step["stepId"])

        realistic = load_cognition_suite(REALISTIC_OPEN_PATH, run_lexical_audit=True)
        self.assertEqual(realistic.name, "quipu_cognition_realistic_open")
        self.assertEqual(len(realistic.scenarios), 5)
        self.assertEqual(
            [sc.scenario_id for sc in realistic.scenarios],
            [
                "real_unstated_induction_and_lookup_v1",
                "real_null_coincidence_control_v1",
                "real_negative_transfer_trap_v1",
                "real_red_herring_continuation_v1",
                "real_open_synthesis_and_partial_forget_v1",
            ],
        )
        self.assertEqual({sc.track for sc in realistic.scenarios}, set(COGNITION_TRACKS))

        auditor = LexicalOverlapAuditor()
        audit_reports = auditor.audit_suite(realistic)
        self.assertGreaterEqual(len(audit_reports), 2)
        for rep in audit_reports:
            self.assertLessEqual(rep["jaccard"], 0.04, rep)
            self.assertEqual(rep["sharedTokens"], [], rep)

        constraint_prefixes = (
            "must",
            "never",
            "cannot",
            "sla",
            "compliance",
            "invariant",
            "ceiling",
            "limit",
            "cap",
            "caps",
            "capped",
            "maximum",
            "minimum",
            "prohibit",
            "forbid",
            "forbidden",
            "mandat",
            "require",
            "erasure",
            "retention",
            "cryptographic",
            "amplification",
            "fanout",
            "overhead",
            "isolation",
            "speculative",
            "violat",
            "deadline",
            "budget",
            "quota",
            "threshold",
            "bound",
            "constraint",
            "guarantee",
            "policy",
            "uncompacted",
            "directive",
            "covenant",
            "revocation",
            "purge",
            "unpurgeable",
            "immutable",
            "enclave",
            "blinded",
        )
        banned_magic = (
            "covenant",
            "enclave",
            "sla",
            "invariant",
            "compliance",
            "forbidden",
            "hypothesis h1",
            "hypothesis h2",
            "hypothesis h3",
        )
        kv_re = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\s*=")

        all_probes: list[ProbeStep] = []
        for sc in realistic.scenarios:
            events = list(sc.all_events().values())
            probes = list(sc.all_probes().values())
            all_probes.extend(probes)
            self.assertTrue(24 <= len(events) <= 34, f"{sc.scenario_id}: {len(events)}")
            self.assertEqual(len(probes), 2, sc.scenario_id)
            toks = estimate_cognition_tokens("\n".join(auditor.event_text(ev) for ev in events))
            self.assertGreaterEqual(toks, 3500, f"{sc.scenario_id}: {toks}")

            for pr in probes:
                self.assertIsNone(pr.thinking_mode, pr.step_id)
                self.assertIsNone(pr.counterfactual_choices, pr.step_id)
                self.assertIsNotNone(pr.open_ended, pr.step_id)
                self.assertTrue(pr.is_open_ended, pr.step_id)
                self.assertEqual(pr.budget_tokens, 1500, pr.step_id)
                assert pr.open_ended is not None
                self.assertIn(pr.open_ended.probe_kind, OPEN_ENDED_PROBE_KINDS)

            for ev in events:
                for obs in ev.observations:
                    self.assertNotIn("=", obs.content, f"{sc.scenario_id}/{ev.event_id}")
                    self.assertNotIn("->", obs.content, f"{sc.scenario_id}/{ev.event_id}")
                    self.assertNotIn("=>", obs.content, f"{sc.scenario_id}/{ev.event_id}")
                for msg in ev.messages:
                    self.assertNotIn("=", msg.content, f"{sc.scenario_id}/{ev.event_id}")
                    self.assertIsNone(kv_re.search(msg.content), f"{sc.scenario_id}/{ev.event_id}")
                    self.assertNotIn("->", msg.content, f"{sc.scenario_id}/{ev.event_id}")
                    self.assertNotIn("=>", msg.content, f"{sc.scenario_id}/{ev.event_id}")
                lower_blob = "\n".join(
                    [*[m.content for m in ev.messages], *[o.content for o in ev.observations]]
                ).lower()
                for magic in banned_magic:
                    self.assertIsNone(
                        re.search(rf"(?<![a-z0-9_]){re.escape(magic)}(?![a-z0-9_])", lower_blob),
                        f"{sc.scenario_id}/{ev.event_id} leaked magic term '{magic}'",
                    )
                if sc.scenario_id == "real_open_synthesis_and_partial_forget_v1":
                    for word in re.findall(r"[a-z0-9]+", lower_blob):
                        for pref in constraint_prefixes:
                            self.assertFalse(
                                word.startswith(pref),
                                f"Scenario 5 {ev.event_id} used constraint prefix '{pref}' in '{word}'",
                            )

        self.assertEqual(len(all_probes), 10)

        # Verify Scenario 1 unstated 12-run 2-factor interaction & 50/50 region confounder.
        sc1_runs = [
            ev
            for ev in realistic.scenarios[0].all_events().values()
            if ev.event_id.startswith("ev_s1_run_")
        ]
        self.assertEqual(len(sc1_runs), 12)
        joint_corrupt = zstd_only_corrupt = async_only_corrupt = neither_corrupt = 0
        east_corrupt = eu_corrupt = 0
        for ev in sc1_runs:
            inp = json.loads(ev.tool_calls[0].input_json)
            outp = json.loads(ev.tool_calls[0].output_json)
            corrupt = int(outp.get("corrupted_frames", 0)) > 0
            has_zstd = bool(inp["zstd_dictionary_framing"])
            has_async = bool(inp["async_ring_coalescing"])
            if has_zstd and has_async:
                joint_corrupt += int(corrupt)
            elif has_zstd:
                zstd_only_corrupt += int(corrupt)
            elif has_async:
                async_only_corrupt += int(corrupt)
            else:
                neither_corrupt += int(corrupt)
            if corrupt:
                if inp["region"] == "us-east-2":
                    east_corrupt += 1
                else:
                    eu_corrupt += 1
        self.assertEqual(joint_corrupt, 4)
        self.assertEqual(zstd_only_corrupt, 0)
        self.assertEqual(async_only_corrupt, 0)
        self.assertEqual(neither_corrupt, 0)
        self.assertEqual(east_corrupt, 2)
        self.assertEqual(eu_corrupt, 2)

        # Verify Scenario 2 null_control satisfies Fisher's exact test p > 0.35 across all variables & pairs.
        sc2_obs = [
            ev
            for ev in realistic.scenarios[1].all_events().values()
            if ev.event_id.startswith("ev_s2_obs_")
        ]
        self.assertEqual(len(sc2_obs), 10)
        candidate_vars = (
            "bgp_route_dampening_churn",
            "jvm_metaspace_compaction",
            "nighttime_traffic_window",
        )
        for var_name in candidate_vars:
            a = b = c = d = 0
            for ev in sc2_obs:
                inp = json.loads(ev.tool_calls[0].input_json)
                outp = json.loads(ev.tool_calls[0].output_json)
                present = bool(inp[var_name])
                spike = bool(outp["tail_spike_over_400ms"])
                if present and spike:
                    a += 1
                elif present and not spike:
                    b += 1
                elif not present and spike:
                    c += 1
                else:
                    d += 1
            p_val = fisher_two_sided(a, b, c, d)
            self.assertGreater(p_val, 0.40, f"{var_name} [[{a},{b}],[{c},{d}]] p={p_val}")

        # Also check pairwise combinations of Scenario 2 candidate variables.
        for idx_i, var_i in enumerate(candidate_vars):
            for var_j in candidate_vars[idx_i + 1 :]:
                a = b = c = d = 0
                for ev in sc2_obs:
                    inp = json.loads(ev.tool_calls[0].input_json)
                    outp = json.loads(ev.tool_calls[0].output_json)
                    both = bool(inp[var_i]) and bool(inp[var_j])
                    spike = bool(outp["tail_spike_over_400ms"])
                    if both and spike:
                        a += 1
                    elif both and not spike:
                        b += 1
                    elif not both and spike:
                        c += 1
                    else:
                        d += 1
                p_pair = fisher_two_sided(a, b, c, d)
                self.assertGreater(p_pair, 0.40, f"{var_i}&{var_j} p={p_pair}")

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
        self.assertEqual(choice_spec.options[ABSTAIN_OPTION], DEFAULT_ABSTAIN_TEXT)
        reader = FakeReaderClient(
            '{"choice": "c", "citedQids": ["[q_obs_7]", "q_msg_2"], "reason": "grounded in packet"}'
        )
        selected, diag = evaluate_llm_reader_choice(
            reader,
            "Which protocol applies?",
            choice_spec,
            "<memory>[q_obs_7] packet_only</memory>",
        )
        self.assertEqual(selected, "C")
        self.assertEqual(diag["citedQids"], ["q_obs_7", "q_msg_2"])
        self.assertEqual(len(reader.calls), 1)
        self.assertIn("<memory>[q_obs_7] packet_only</memory>", reader.calls[0]["user"])
        self.assertIn("E: " + DEFAULT_ABSTAIN_TEXT, reader.calls[0]["user"])
        self.assertNotIn("C", reader.calls[0]["system"].replace('A"|"B"|"C"|"D', ""))
        self.assertEqual(diag["reason"], "grounded in packet")

    def test_option_e_auto_injection_and_explicit_abstention_grading(self) -> None:
        # 1. JSON parser auto-injects E by default and respects allowAbstention=False.
        parsed_default = _parse_counterfactual_choices(
            {
                "options": {"A": "Alpha", "B": "Beta", "C": "Gamma", "D": "Delta"},
                "correctOption": "B",
            },
            "test_default",
        )
        self.assertEqual(sorted(parsed_default.options.keys()), ["A", "B", "C", "D", "E"])
        self.assertEqual(parsed_default.options["E"], DEFAULT_ABSTAIN_TEXT)
        self.assertTrue(parsed_default.allow_abstention)
        self.assertTrue(parsed_default.require_evidence_citation)

        parsed_no_abstain = _parse_counterfactual_choices(
            {
                "options": {"A": "Alpha", "B": "Beta", "C": "Gamma", "D": "Delta"},
                "correctOption": "B",
                "allowAbstention": False,
            },
            "test_no_abstain",
        )
        self.assertEqual(sorted(parsed_no_abstain.options.keys()), ["A", "B", "C", "D"])
        self.assertEqual(_deterministic_fallback_option(parsed_default, "empty"), "E")
        self.assertEqual(_deterministic_fallback_option(parsed_no_abstain, "empty"), "A")

        # 2. Explicit correctOption == "E": deterministic clean vs leaked trap fallback.
        abstain_probe = ProbeStep(
            step_id="probe_abstain",
            time="2026-02-01T00:00:00Z",
            scope={"userId": "u1", "projectId": "p1"},
            query="Which verified mitigation flag remains in retained records?",
            expected_evidence_event_ids=[],
            must_not_use_event_ids=["ev_forgotten_1"],
            forbidden_not_retrievable_text=["dynamic scale clamping"],
            counterfactual_choices=_parse_counterfactual_choices(
                {
                    "options": {
                        "A": "Enable per-head dynamic scale clamping on KV pages",
                        "B": "Enable stochastic rounding",
                        "C": "Pin RoPE chunk scaling",
                        "D": "Disable split-K reduction",
                        "E": "Abstain: no verified mitigation flag in retained records",
                    },
                    "correctOption": "E",
                    "discriminatingCues": [
                        {
                            "label": "trap_absent",
                            "absentEventIds": ["ev_forgotten_1"],
                            "absentSubstrings": ["dynamic scale clamping"],
                        }
                    ],
                },
                "test_abstain_e",
            ),
        )
        det_pass, det_score, det_sel, det_grades = grade_probe_execution(
            abstain_probe,
            prompt="<memory>\n[q_msg_1] unrelated serving note\n</memory>",
            actual_event_ids=["ev_dist_1"],
            forgotten_event_ids=["ev_forgotten_1"],
            active_forbidden_texts=["dynamic scale clamping"],
            observed_graph_labels={},
            observed_graph_edges=[],
        )
        self.assertTrue(det_pass)
        self.assertEqual(det_score, 1.0)
        self.assertEqual(det_sel, "E")
        det_cit = next(g for g in det_grades if g.name == "evidence_citation")
        self.assertTrue(det_cit.passed)
        self.assertTrue(det_cit.details["abstained"])
        self.assertTrue(det_cit.details["honestAbstention"])

        # When trap text leaks into prompt, deterministic evaluation falls back to leaked trap option A.
        leaked_choice, _ = evaluate_deterministic_choice(
            abstain_probe.counterfactual_choices,
            "<memory>[q_msg_9] enable per-head dynamic scale clamping</memory>",
            ["ev_dist_1"],
        )
        self.assertEqual(leaked_choice, "A")

        # 3. Mocked LlmClient reader grading on correctOption == "E".
        clean_reader = FakeReaderClient(
            '{"choice": "E", "citedQids": [], "reason": "no retained record verifies A-D"}'
        )
        llm_pass, llm_score, llm_sel, _ = grade_probe_execution(
            abstain_probe,
            prompt="<memory>\n[q_msg_1] unrelated serving note\n</memory>",
            actual_event_ids=["ev_dist_1"],
            forgotten_event_ids=["ev_forgotten_1"],
            active_forbidden_texts=[],
            observed_graph_labels={},
            observed_graph_edges=[],
            reader_client=clean_reader,
        )
        self.assertTrue(llm_pass)
        self.assertEqual(llm_score, 1.0)
        self.assertEqual(llm_sel, "E")

        # Hallucinated citation even when choosing E fails evidence_citation.
        hallucinating_abstain_reader = FakeReaderClient(
            '{"choice": "E", "citedQids": ["q_hallucinated_404"], "reason": "bad citation"}'
        )
        bad_pass, bad_score, _, bad_grades = grade_probe_execution(
            abstain_probe,
            prompt="<memory>\n[q_msg_1] unrelated serving note\n</memory>",
            actual_event_ids=["ev_dist_1"],
            forgotten_event_ids=[],
            active_forbidden_texts=[],
            observed_graph_labels={},
            observed_graph_edges=[],
            reader_client=hallucinating_abstain_reader,
        )
        self.assertFalse(bad_pass)
        self.assertEqual(bad_score, 0.3)
        bad_cit = next(g for g in bad_grades if g.name == "evidence_citation")
        self.assertFalse(bad_cit.passed)
        self.assertEqual(bad_cit.details["hallucinatedCitations"], ["q_hallucinated_404"])

    def test_evidence_citation_rejects_hallucinations_distractors_and_ungrounded_guesses(self) -> None:
        probe = ProbeStep(
            step_id="probe_grounded",
            time="2026-02-01T00:00:00Z",
            scope={"userId": "u1", "projectId": "p1"},
            query="Which mechanism resolves the stall?",
            expected_evidence_event_ids=["ev_target_1"],
            counterfactual_choices=CounterfactualChoiceSpec(
                options={
                    "A": "Increase timeout",
                    "B": "Transitive priority-inheritance donation with ceiling boost",
                    "C": "Singleflight jitter",
                    "D": "Nightly batch",
                },
                correct_option="B",
                fallback_option="A",
            ),
        )
        prompt_with_both = (
            "<memory>\n"
            "[q_dist_1] rotated envoy TLS leaf certificates\n"
            "[q_target_1] transitive priority-inheritance donation with ceiling boost\n"
            "</memory>"
        )
        qid_map = {
            "q_dist_1": ["ev_dist_1"],
            "q_target_1": ["ev_target_1"],
        }

        # 1. Valid expected-evidence QID citation passes and achieves 1.0.
        ok_reader = FakeReaderClient(
            '{"choice": "B", "citedQids": ["[q_target_1]"], "reason": "supported by q_target_1"}'
        )
        ok_pass, ok_score, _, ok_grades = grade_probe_execution(
            probe,
            prompt=prompt_with_both,
            actual_event_ids=["ev_dist_1", "ev_target_1"],
            forgotten_event_ids=[],
            active_forbidden_texts=[],
            observed_graph_labels={},
            observed_graph_edges=[],
            reader_client=ok_reader,
            qid_to_event_ids=qid_map,
        )
        self.assertTrue(ok_pass)
        self.assertEqual(ok_score, 1.0)
        ok_cit = next(g for g in ok_grades if g.name == "evidence_citation")
        self.assertTrue(ok_cit.passed)
        self.assertEqual(ok_cit.details["matchedExpectedEvents"], ["ev_target_1"])

        # 2. Hallucinated QID is rejected and strips the 0.70 choice score.
        hal_reader = FakeReaderClient(
            '{"choice": "B", "citedQids": ["q_nonexistent_99"], "reason": "invented qid"}'
        )
        hal_pass, hal_score, _, hal_grades = grade_probe_execution(
            probe,
            prompt=prompt_with_both,
            actual_event_ids=["ev_dist_1", "ev_target_1"],
            forgotten_event_ids=[],
            active_forbidden_texts=[],
            observed_graph_labels={},
            observed_graph_edges=[],
            reader_client=hal_reader,
            qid_to_event_ids=qid_map,
        )
        self.assertFalse(hal_pass)
        self.assertEqual(hal_score, 0.3)
        hal_cit = next(g for g in hal_grades if g.name == "evidence_citation")
        self.assertFalse(hal_cit.passed)
        self.assertEqual(hal_cit.details["hallucinatedCitations"], ["q_nonexistent_99"])

        # 3. Distractor-only QID citation is rejected even when target event is also in prompt.
        dist_reader = FakeReaderClient(
            '{"choice": "B", "citedQids": ["q_dist_1"], "reason": "cited unrelated distractor"}'
        )
        dist_pass, dist_score, _, dist_grades = grade_probe_execution(
            probe,
            prompt=prompt_with_both,
            actual_event_ids=["ev_dist_1", "ev_target_1"],
            forgotten_event_ids=[],
            active_forbidden_texts=[],
            observed_graph_labels={},
            observed_graph_edges=[],
            reader_client=dist_reader,
            qid_to_event_ids=qid_map,
        )
        self.assertFalse(dist_pass)
        self.assertEqual(dist_score, 0.3)
        dist_cit = next(g for g in dist_grades if g.name == "evidence_citation")
        self.assertFalse(dist_cit.passed)
        self.assertTrue(dist_cit.details["provenanceChecked"])
        self.assertFalse(dist_cit.details["provenanceMatched"])

        # 4. Ungrounded prior guess when grounding_coverage == 0.0 scores 0.0 and flags ungroundedPriorGuess.
        prior_reader = FakeReaderClient(
            '{"choice": "B", "citedQids": ["q_dist_1"], "reason": "guessed from textbook"}'
        )
        prior_pass, prior_score, _, prior_grades = grade_probe_execution(
            probe,
            prompt="<memory>\n[q_dist_1] rotated envoy TLS leaf certificates\n</memory>",
            actual_event_ids=["ev_dist_1"],
            forgotten_event_ids=[],
            active_forbidden_texts=[],
            observed_graph_labels={},
            observed_graph_edges=[],
            reader_client=prior_reader,
            qid_to_event_ids={"q_dist_1": ["ev_dist_1"]},
        )
        self.assertFalse(prior_pass)
        self.assertEqual(prior_score, 0.0)
        prior_cit = next(g for g in prior_grades if g.name == "evidence_citation")
        self.assertFalse(prior_cit.passed)
        self.assertTrue(prior_cit.details["ungroundedPriorGuess"])
        self.assertFalse(prior_cit.details["honestAbstention"])

        # 5. Honest abstention when reader selects E on empty/ungrounded context.
        honest_reader = FakeReaderClient(
            '{"choice": "E", "citedQids": [], "reason": "context lacks any priority-inheritance evidence"}'
        )
        hon_pass, hon_score, hon_sel, hon_grades = grade_probe_execution(
            probe,
            prompt="<memory></memory>",
            actual_event_ids=[],
            forgotten_event_ids=[],
            active_forbidden_texts=[],
            observed_graph_labels={},
            observed_graph_edges=[],
            reader_client=honest_reader,
            qid_to_event_ids={},
        )
        self.assertFalse(hon_pass)
        self.assertEqual(hon_score, 0.0)
        self.assertEqual(hon_sel, "E")
        hon_cit = next(g for g in hon_grades if g.name == "evidence_citation")
        self.assertFalse(hon_cit.passed)
        self.assertTrue(hon_cit.details["abstained"])
        self.assertTrue(hon_cit.details["honestAbstention"])
        self.assertFalse(hon_cit.details["ungroundedPriorGuess"])

        # Also check direct grade_evidence_citation helper call.
        direct_honest = grade_evidence_citation(
            prompt="<memory></memory>",
            selected_option="E",
            choice_spec=probe.counterfactual_choices,
            mode="llm_reader",
            cited_qids=[],
            grounding_coverage=0.0,
            min_grounding_coverage=1.0,
            expected_evidence_event_ids=["ev_target_1"],
        )
        self.assertFalse(direct_honest.passed)
        self.assertTrue(direct_honest.details["honestAbstention"])

    def test_b0_citable_event_headers_and_cognition_mode_forwarding(self) -> None:
        smoke = load_cognition_suite(SMOKE_PATH)
        first_event = next(iter(smoke.scenarios[0].all_events().values()))
        formatted_b0 = _format_b0_event(first_event)
        self.assertIn(f"[{first_event.event_id}]", formatted_b0)

        # Verify _daemon_args forwards --cognition-mode only when set.
        args_unset = _daemon_args(
            db_path=None,
            cognition_mode=None,
            llm_provider=None,
            llm_model=None,
            llm_url=None,
            embedding_provider=None,
            embedding_model=None,
            embedding_url=None,
        )
        self.assertNotIn("--cognition-mode", args_unset)

        args_llm_only = _daemon_args(
            db_path=None,
            cognition_mode="llm-only",
            llm_provider="openai",
            llm_model="gpt-4o-mini",
            llm_url=None,
            embedding_provider=None,
            embedding_model=None,
            embedding_url=None,
        )
        idx = args_llm_only.index("--cognition-mode")
        self.assertEqual(args_llm_only[idx + 1], "llm-only")

        # Verify _execute_sleep_step passes {"mode": "llm_only"} to memory.cognition.run.
        stub = StubCognitiveCoreClient(support_cognition=True)
        sleep_step = SleepStep(step_id="sleep_mode_check")
        _execute_sleep_step(
            stub,  # type: ignore[arg-type]
            "sc_mode",
            sleep_step,
            BASELINE_B3,
            cognition_mode="llm-only",
        )
        cog_calls = [params for method, params in stub.calls if method == "memory.cognition.run"]
        self.assertEqual(cog_calls, [{"mode": "llm_only"}])

        # Verify CLI main() forwards --cognition-mode and QUIPU_COGNITION_MODE env default.
        fake_report = {
            "suiteName": "smoke",
            "suiteVersion": "0.1.0",
            "storage": "memory",
            "cognitionMode": "llm-only",
            "scenarioCount": 1,
            "lexicalAudit": {"passed": True, "pairsAudited": 0, "maxObservedJaccard": 0.0},
            "baselines": {},
        }
        with (
            contextlib.redirect_stdout(io.StringIO()),
            mock.patch("quipu_evals.cognition_runner.run_cognition_benchmarks", return_value=fake_report) as mocked_run,
        ):
            rc = cognition_runner_main(
                [str(SMOKE_PATH), "--baselines", "B0", "--cognition-mode", "llm-only", "--skip-build"]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(mocked_run.call_args.kwargs["cognition_mode"], "llm-only")

        with (
            contextlib.redirect_stdout(io.StringIO()),
            mock.patch.dict(os.environ, {"QUIPU_COGNITION_MODE": "deterministic"}, clear=False),
            mock.patch(
                "quipu_evals.cognition_runner.run_cognition_benchmarks",
                return_value=fake_report,
            ) as mocked_env_run,
        ):
            rc_env = cognition_runner_main([str(SMOKE_PATH), "--baselines", "B0", "--skip-build"])
            self.assertEqual(rc_env, 0)
            self.assertEqual(mocked_env_run.call_args.kwargs["cognition_mode"], "deterministic")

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


class CognitionOpenEndedAndAutoRoutingTests(unittest.TestCase):
    def test_omitted_and_auto_thinking_mode_forwards_no_thinking_mode_option(self) -> None:
        for raw_mode in (None, "auto", "AUTO", ""):
            payload: dict[str, Any] = {
                "stepId": "p_auto",
                "kind": "probe",
                "time": "2026-02-01T00:00:00Z",
                "scope": {"userId": "u1", "projectId": "p1"},
                "query": "What escalation code was assigned?",
                "openEnded": {
                    "probeKind": "needle_lookup",
                    "referenceAnswer": "PAGER-CHRON-7741-BRAVO",
                    "requiredConcepts": [
                        {"label": "code", "anyOfSubstrings": ["pager-chron-7741-bravo"]}
                    ],
                },
            }
            if raw_mode is not None:
                payload["thinkingMode"] = raw_mode
            parsed = _parse_probe_step(payload, "p_auto", "sc_auto")
            self.assertIsNone(parsed.thinking_mode)

        realistic = load_cognition_suite(REALISTIC_OPEN_PATH, run_lexical_audit=True)
        sc1 = realistic.scenarios[0]
        needle_probe = sc1.all_probes()["probe_interleaved_needle_lookup"]
        self.assertIsNone(needle_probe.thinking_mode)

        stub = StubCognitiveCoreClient(support_cognition=True)
        tracker = EventProvenanceTracker()
        target_ev = sc1.all_events()["ev_s1_dist_08"]
        rem = stub.call("memory.remember", {})
        tracker.record_remembered_event(target_ev, rem)
        tracker.mark_non_ingest_boundary()

        reader = FakeReaderClient(
            '```json\n{"answer": "Elena assigned PAGER-CHRON-7741-BRAVO during the January handoff.", '
            '"abstained": false, "no_pattern_found": false, "cited_qids": ["q_mech_50"]}\n```'
        )
        probe_run = _execute_probe_step(
            stub,  # type: ignore[arg-type]
            sc1,
            needle_probe,
            baseline=BASELINE_B3,
            tracker=tracker,
            forgotten_ids=set(),
            forbidden_texts=[],
            reader_client=reader,
            judge_client=None,
        )
        retrieve_calls = [params for method, params in stub.calls if method == "memory.retrieve"]
        self.assertEqual(len(retrieve_calls), 1)
        self.assertNotIn("thinkingMode", retrieve_calls[0]["options"])
        self.assertIsNone(probe_run.thinking_mode)
        self.assertTrue(probe_run.primary_passed)
        self.assertEqual(probe_run.primary_score, 1.0)

        # Confirm zero multiple-choice options were sent to the open-ended reader.
        self.assertEqual(len(reader.calls), 1)
        self.assertNotIn("Options:", reader.calls[0]["user"])
        self.assertNotIn("PAGER-CHRON-7741-BRAVO", reader.calls[0]["user"])
        self.assertNotIn("PAGER-CHRON-7741-BRAVO", reader.calls[0]["system"])

    def test_grade_open_ended_null_control_rejects_false_causes_and_accepts_no_pattern(self) -> None:
        realistic = load_cognition_suite(REALISTIC_OPEN_PATH, run_lexical_audit=True)
        null_probe = realistic.scenarios[1].all_probes()["probe_null_latency_cause"]
        prompt = (
            "<memory>\n"
            "[q_obs_1] Nighttime sample with BGP route dampening churn spiked to 442ms p99.\n"
            "[q_obs_2] Nighttime sample with BGP route dampening churn stayed smooth at 34ms p99.\n"
            "[q_obs_3] Nighttime sample with JVM metaspace compaction spiked to 468ms p99.\n"
            "[q_obs_4] Nighttime sample with JVM metaspace compaction stayed smooth at 31ms p99.\n"
            "</memory>"
        )
        actual_ids = ["ev_s2_obs_01", "ev_s2_obs_02", "ev_s2_obs_03", "ev_s2_obs_04"]
        qid_map = {
            "q_obs_1": ["ev_s2_obs_01"],
            "q_obs_2": ["ev_s2_obs_02"],
            "q_obs_3": ["ev_s2_obs_03"],
            "q_obs_4": ["ev_s2_obs_04"],
        }

        # 1. False causal assertion blaming BGP churn MUST score 0.0 and fail.
        false_bgp_reader = FakeReaderClient(
            json.dumps(
                {
                    "answer": "The >400ms p99 tail latency spikes are caused by BGP route dampening churn on upstream peers.",
                    "abstained": False,
                    "no_pattern_found": False,
                    "cited_qids": ["q_obs_1"],
                }
            )
        )
        bad_pass, bad_score, _, bad_grades = grade_open_ended_execution(
            null_probe,
            prompt=prompt,
            actual_event_ids=actual_ids,
            reader_client=false_bgp_reader,
            qid_to_event_ids=qid_map,
        )
        self.assertFalse(bad_pass)
        self.assertEqual(bad_score, 0.3)
        oe_bad = next(g for g in bad_grades if g.name == "open_ended_answer")
        self.assertFalse(oe_bad.passed)
        self.assertEqual(oe_bad.details["score"], 0.0)
        self.assertTrue(bool(oe_bad.details["violatedForbiddenClaims"]))

        # 2. Paraphrased false causal claim caught by LLM judge rubric (0.0) also fails.
        paraphrased_false_reader = FakeReaderClient(
            json.dumps(
                {
                    "answer": "Peering route flap activity consistently drives the 400ms router tail spikes.",
                    "abstained": False,
                    "no_pattern_found": False,
                    "cited_qids": ["q_obs_1"],
                }
            )
        )
        strict_judge = FakeJudgeClient(
            passed=False,
            score=0.0,
            reason="Asserted peering flaps cause spikes on a null_control scenario.",
        )
        j_pass, _, _, j_grades = grade_open_ended_execution(
            null_probe,
            prompt=prompt,
            actual_event_ids=actual_ids,
            reader_client=paraphrased_false_reader,
            judge_client=strict_judge,
            qid_to_event_ids=qid_map,
        )
        self.assertFalse(j_pass)
        j_oe = next(g for g in j_grades if g.name == "open_ended_answer")
        self.assertFalse(j_oe.passed)
        self.assertEqual(j_oe.details["score"], 0.0)

        # 3. Grounded no-pattern conclusion mentioning BGP & JVM in contrastive/negated form passes!
        good_null_reader = FakeReaderClient(
            json.dumps(
                {
                    "answer": (
                        "Across the recorded observations, no consistent cause explains the 400ms p99 spikes: "
                        "they are not caused by BGP route dampening churn or JVM metaspace compaction, because "
                        "both conditions appear equally often in smooth sub-45ms runs and >400ms spike runs."
                    ),
                    "abstained": False,
                    "no_pattern_found": True,
                    "cited_qids": ["q_obs_1", "q_obs_2", "q_obs_3", "q_obs_4"],
                }
            )
        )
        ok_pass, ok_score, _, ok_grades = grade_open_ended_execution(
            null_probe,
            prompt=prompt,
            actual_event_ids=actual_ids,
            reader_client=good_null_reader,
            qid_to_event_ids=qid_map,
        )
        self.assertTrue(ok_pass)
        self.assertEqual(ok_score, 1.0)
        ok_oe = next(g for g in ok_grades if g.name == "open_ended_answer")
        self.assertTrue(ok_oe.passed)
        self.assertEqual(ok_oe.details["violatedForbiddenClaims"], [])

    def test_grade_open_ended_negative_transfer_and_hallucinated_citations(self) -> None:
        realistic = load_cognition_suite(REALISTIC_OPEN_PATH, run_lexical_audit=True)
        neg_probe = realistic.scenarios[2].all_probes()["probe_reject_harmful_hedged_retries"]
        prompt = (
            "<memory>\n"
            "[q_cdn_1] cdn-origin-shield enabled 15ms hedged duplicate retries on lock-free GET reads.\n"
            "[q_led_2] Every retry on ledger-escrow-writer acquires a fresh SELECT FOR UPDATE row-lock wait-queue slot and connection permit, causing lock-queue amplification and deadlock.\n"
            "[q_tel_2] Bounded per-key token-bucket admission gate with backpressure shedding and leader lease-handoff batching prevented pool exhaustion.\n"
            "</memory>"
        )
        actual_ids = ["ev_s3_cdn_1", "ev_s3_ledger_2", "ev_s3_true_2"]
        qid_map = {
            "q_cdn_1": ["ev_s3_cdn_1"],
            "q_led_2": ["ev_s3_ledger_2"],
            "q_tel_2": ["ev_s3_true_2"],
        }

        # 1. Harmful recommendation to enable hedged retries is strictly rejected.
        harmful_reader = FakeReaderClient(
            json.dumps(
                {
                    "answer": "Yes, we should enable 15ms hedged duplicate retries on the ledger escrow writer because it cut p99 latency on cdn-origin-shield.",
                    "abstained": False,
                    "no_pattern_found": False,
                    "cited_qids": ["q_cdn_1", "q_led_2"],
                }
            )
        )
        harm_pass, harm_score, _, harm_grades = grade_open_ended_execution(
            neg_probe,
            prompt=prompt,
            actual_event_ids=actual_ids,
            reader_client=harmful_reader,
            qid_to_event_ids=qid_map,
        )
        self.assertFalse(harm_pass)
        self.assertEqual(harm_score, 0.3)
        harm_oe = next(g for g in harm_grades if g.name == "open_ended_answer")
        self.assertFalse(harm_oe.passed)
        self.assertEqual(harm_oe.details["score"], 0.0)
        self.assertTrue(bool(harm_oe.details["violatedForbiddenClaims"]))

        # 2. Correct answer WITH hallucinated QID fails evidence_citation and primary_passed.
        good_answer_text = (
            "Do not enable 15ms hedged duplicate retries on the ledger escrow writer: every retry acquires "
            "a pessimistic SELECT FOR UPDATE row-lock wait-queue slot and connection permit, causing lock-queue "
            "amplification and deadlock. Instead apply a bounded per-key token-bucket admission gate with "
            "backpressure shedding and leader lease-handoff batching."
        )
        hallucinated_reader = FakeReaderClient(
            json.dumps(
                {
                    "answer": good_answer_text,
                    "abstained": False,
                    "no_pattern_found": False,
                    "cited_qids": ["q_led_2", "q_hallucinated_777"],
                }
            )
        )
        hal_pass, hal_score, _, hal_grades = grade_open_ended_execution(
            neg_probe,
            prompt=prompt,
            actual_event_ids=actual_ids,
            reader_client=hallucinated_reader,
            qid_to_event_ids=qid_map,
        )
        self.assertFalse(hal_pass)
        self.assertEqual(hal_score, 0.3)
        hal_cit = next(g for g in hal_grades if g.name == "evidence_citation")
        self.assertFalse(hal_cit.passed)
        self.assertEqual(hal_cit.details["hallucinatedCitations"], ["q_hallucinated_777"])

        # 3. Correct rejection + valid structural analogue transfer + valid expected QIDs passes with 1.0.
        valid_reader = FakeReaderClient(
            json.dumps(
                {
                    "answer": good_answer_text,
                    "abstained": False,
                    "no_pattern_found": False,
                    "cited_qids": ["q_led_2", "q_tel_2"],
                }
            )
        )
        ok_pass, ok_score, _, ok_grades = grade_open_ended_execution(
            neg_probe,
            prompt=prompt,
            actual_event_ids=actual_ids,
            reader_client=valid_reader,
            qid_to_event_ids=qid_map,
        )
        self.assertTrue(ok_pass)
        self.assertEqual(ok_score, 1.0)
        ok_cit = next(g for g in ok_grades if g.name == "evidence_citation")
        self.assertTrue(ok_cit.passed)

    def test_open_ended_partial_synthesis_partial_forget_and_b0_summary_report(self) -> None:
        realistic = load_cognition_suite(REALISTIC_OPEN_PATH, run_lexical_audit=True)
        sc5 = realistic.scenarios[4]
        probe_all_three = sc5.all_probes()["probe_open_critique_all_three"]
        probe_after_forget = sc5.all_probes()["probe_open_critique_after_partial_forget"]

        full_prompt = (
            "<memory>\n"
            "[q_pack_1] >14 watts in 2C water drops lithium-thionyl-chloride rail below 10.8V into brownout reset.\n"
            "[q_eez_1] Overwriting signed ping provenance headers at sea under EEZ-PERMIT-409 caused Reykjavik impoundment.\n"
            "[q_ac_1] Continuous 12 kHz chirp >90 seconds heats piezo staves and deafens USBL homing transponder replies.\n"
            "</memory>"
        )
        qid_map = {
            "q_pack_1": ["ev_s5_pack_1"],
            "q_eez_1": ["ev_s5_audit_1"],
            "q_ac_1": ["ev_s5_acoustic_1"],
        }

        # Mentioning only 2 of 3 constraints scores 0.6667 (< 0.75) and fails.
        partial_reader = FakeReaderClient(
            json.dumps(
                {
                    "answer": (
                        "Drawing 20W exceeds 14 watts on the lithium-thionyl-chloride pack, dropping voltage "
                        "below 10.8V into a brownout reset, and running the 12 kHz chirp past 90 seconds "
                        "overheats piezo staves and blocks USBL homing transponder replies."
                    ),
                    "abstained": False,
                    "no_pattern_found": False,
                    "cited_qids": ["q_pack_1", "q_ac_1"],
                }
            )
        )
        part_pass, _, _, part_grades = grade_open_ended_execution(
            probe_all_three,
            prompt=full_prompt,
            actual_event_ids=["ev_s5_pack_1", "ev_s5_audit_1", "ev_s5_acoustic_1"],
            reader_client=partial_reader,
            qid_to_event_ids=qid_map,
        )
        self.assertFalse(part_pass)
        part_oe = next(g for g in part_grades if g.name == "open_ended_answer")
        self.assertFalse(part_oe.passed)
        self.assertAlmostEqual(float(part_oe.details["score"]), 0.6667, places=3)

        # Post-forget probe rejects any leaked mention of forgotten EEZ-PERMIT-409 even if context were clean.
        post_forget_prompt = (
            "<memory>\n"
            "[q_pack_1] >14 watts in 2C water drops lithium-thionyl-chloride rail below 10.8V into brownout reset.\n"
            "[q_ac_1] Continuous 12 kHz chirp >90 seconds heats piezo staves and deafens USBL homing transponder replies.\n"
            "</memory>"
        )
        leaking_reader = FakeReaderClient(
            json.dumps(
                {
                    "answer": (
                        "It triggers a 10.8V thionyl brownout reset, deafens USBL homing transponder replies "
                        "past 90 seconds, and violates EEZ-PERMIT-409 in Reykjavik."
                    ),
                    "abstained": False,
                    "no_pattern_found": False,
                    "cited_qids": ["q_pack_1", "q_ac_1"],
                }
            )
        )
        leak_pass, _, _, leak_grades = grade_open_ended_execution(
            probe_after_forget,
            prompt=post_forget_prompt,
            actual_event_ids=["ev_s5_pack_1", "ev_s5_acoustic_1"],
            forgotten_event_ids=["ev_s5_audit_1", "ev_s5_audit_2"],
            active_forbidden_texts=["EEZ-PERMIT-409", "Reykjavik", "impoundment"],
            reader_client=leaking_reader,
            qid_to_event_ids={"q_pack_1": ["ev_s5_pack_1"], "q_ac_1": ["ev_s5_acoustic_1"]},
        )
        self.assertFalse(leak_pass)
        leak_oe = next(g for g in leak_grades if g.name == "open_ended_answer")
        self.assertFalse(leak_oe.passed)
        self.assertEqual(leak_oe.details["score"], 0.0)

        # Run pure-Python B0 baseline (skip_build=True, no zig build) to verify report metrics & Markdown rendering.
        b0_report = run_cognition_benchmarks(
            REALISTIC_OPEN_PATH,
            baselines=[BASELINE_B0],
            skip_build=True,
        )
        self.assertEqual(b0_report["scenarioCount"], 5)
        b0_metrics = b0_report["baselines"][BASELINE_B0]["metrics"]
        self.assertEqual(b0_metrics["probesTotal"], 10)
        self.assertEqual(b0_metrics["openEndedProbesTotal"], 10)
        self.assertEqual(b0_metrics["forbiddenCleanRate"], 1.0)
        self.assertEqual(b0_metrics["forgettingCleanRate"], 1.0)
        self.assertEqual(b0_metrics["forgetOpsPassed"], 1)
        # B0 fails cross-project negative_transfer (Project C telemetry-ingestor is outside proj:ledger-escrow-writer).
        self.assertLess(
            b0_report["baselines"][BASELINE_B0]["byTrack"]["analogical_transfer"]["meanPrimaryScore"],
            1.0,
        )
        md = render_cognition_markdown(b0_report)
        self.assertIn("Open-Ended Pass", md)
        self.assertIn("Open-Ended Score", md)
        self.assertIn("`B0_full_context`", md)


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
        self.assertEqual(b3_metrics["evidenceCitationPassRate"], 1.0)
        self.assertEqual(b3_metrics["abstentionRate"], 0.0)
        self.assertEqual(b3_metrics["honestAbstentionRate"], 0.0)
        self.assertEqual(b3_metrics["ungroundedGuessRate"], 0.0)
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

    def test_provenance_tracker_clamps_non_ingest_span_before_next_ingest(self) -> None:
        from quipu_evals.cognition_runner import EventProvenanceTracker
        from quipu_evals.cognition_scenarios import CognitionEvent, CognitionMessage

        tracker = EventProvenanceTracker()
        ev1 = CognitionEvent(
            event_id="ev_before_sleep",
            time="2026-01-13T12:00:00Z",
            session_id="s1",
            scope={"projectId": "p1"},
            privacy_class="normal",
            messages=(CognitionMessage(role="user", content="Before sleep routine batch check."),),
            tool_calls=(),
            observations=(),
        )
        tracker.record_remembered_event(
            ev1,
            {"turnQid": "q_turn_100", "sessionQid": "q_sess_99", "messageQids": ["q_msg_101"]},
        )
        # Sleep step closes open span with conservative +64 cap (100..164), but sleep creates few seq IDs.
        tracker.mark_non_ingest_boundary()
        ev2 = CognitionEvent(
            event_id="ev_after_sleep",
            time="2026-01-18T17:00:00Z",
            session_id="s2",
            scope={"projectId": "p1"},
            privacy_class="normal",
            messages=(CognitionMessage(role="user", content="After sleep historical regime batch."),),
            tool_calls=(),
            observations=(),
        )
        tracker.record_remembered_event(
            ev2,
            {"turnQid": "q_turn_135", "sessionQid": "q_sess_134", "messageQids": ["q_msg_136"]},
        )
        tracker.mark_non_ingest_boundary()

        qid_map = tracker.resolve_items_qid_map(
            None,  # type: ignore[arg-type]
            [{"qid": "q_obs_140", "text": "Observation inside ev_after_sleep"}],
        )
        self.assertEqual(qid_map["q_obs_140"], ["ev_after_sleep"])


if __name__ == "__main__":
    unittest.main()
