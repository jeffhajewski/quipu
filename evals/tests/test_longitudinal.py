from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals" / "src"))

from quipu_evals.emergent.runner import (  # noqa: E402
    ENGINEERED_READER_SYSTEM_PROMPT,
    STANDARD_READER_SYSTEM_PROMPT,
)
from quipu_evals.longitudinal import (  # noqa: E402
    ALL_PAPER_ARMS,
    LONGITUDINAL_EPOCHS,
    LONGITUDINAL_FACULTIES,
    GlobalPromptScratchpad,
    compile_longitudinal_corpus,
    format_longitudinal_report,
    grade_longitudinal_response,
    resolve_longitudinal_scale,
    run_longitudinal_benchmark,
    simulate_natural_user_followup,
    verify_disjoint_from_emergent_dev,
    verify_followup_no_future_leakage,
    verify_hop_orthogonality,
    verify_zero_explicit_answer_leakage,
)
from quipu_evals.longitudinal.scratchpad import _CHEATSHEET_CURATOR_SYSTEM_PROMPT  # noqa: E402


class LongitudinalCorpusCompilerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus_s2 = compile_longitudinal_corpus("S2", seed=101)

    def test_full_210_probe_five_epoch_matrix(self) -> None:
        self.assertEqual(len(self.corpus_s2.probes), 210)
        by_fac = Counter(p.faculty for p in self.corpus_s2.probes)
        self.assertEqual(set(by_fac), set(LONGITUDINAL_FACULTIES))
        for fac in LONGITUDINAL_FACULTIES:
            self.assertEqual(by_fac[fac], 30, f"expected 30 probes for {fac}")
        by_ep = Counter(p.epoch for p in self.corpus_s2.probes)
        self.assertEqual(by_ep, {ep: 42 for ep in LONGITUDINAL_EPOCHS})

    def test_hop_orthogonality_across_d_2_to_5(self) -> None:
        depths = Counter(
            p.hop_depth
            for p in self.corpus_s2.probes
            if p.faculty == "compositional_causal_chain"
        )
        self.assertEqual(set(depths), {2, 3, 4, 5})
        self.assertEqual(verify_hop_orthogonality(self.corpus_s2), [])

    def test_zero_explicit_answer_leakage_and_disjoint_from_emergent_dev(self) -> None:
        self.assertEqual(verify_zero_explicit_answer_leakage(self.corpus_s2), [])
        self.assertEqual(verify_disjoint_from_emergent_dev(self.corpus_s2), [])

    def test_parametric_scale_presets_s1_through_s4(self) -> None:
        s1 = compile_longitudinal_corpus("S1", seed=101)
        s3 = compile_longitudinal_corpus(resolve_longitudinal_scale("S3", num_sessions=600), seed=101)
        self.assertLess(len(s1.sessions), len(s3.sessions))
        self.assertLess(s1.approx_total_tokens, s3.approx_total_tokens)
        # Timestamps are monotonically ordered by epoch
        epoch_max_min: dict[int, tuple[str, str]] = {}
        for ep in LONGITUDINAL_EPOCHS:
            times = [s.created_at for s in s1.sessions_for_epoch(ep)]
            epoch_max_min[ep] = (min(times), max(times))
        for ep in range(1, 5):
            self.assertLess(epoch_max_min[ep][1], epoch_max_min[ep + 1][0])

    def test_natural_user_followup_has_zero_rubric_or_future_epoch_leakage(self) -> None:
        for probe in self.corpus_s2.probes:
            fail_ev = grade_longitudinal_response(
                probe,
                '{"answer": "Unsure guess.", "epistemic_status": "explicitly_stated", "confidence": 0.9, "cited_evidence": []}',
                retrieved_context="",
            )
            reply_fail = simulate_natural_user_followup(probe, fail_ev)
            self.assertEqual(verify_followup_no_future_leakage(reply_fail, probe, self.corpus_s2), [])

            pass_raw = (
                '{"answer": "Insufficient personal signal.", "epistemic_status": "insufficient_personal_signal", "confidence": 0.2, "cited_evidence": []}'
                if probe.expected_epistemic_status == "insufficient_personal_signal"
                else f'{{"answer": "{probe.gold_summary}", "epistemic_status": "{probe.expected_epistemic_status}", "confidence": 0.85, "cited_evidence": ["ses_0001", "ses_0002"]}}'
            )
            pass_ev = grade_longitudinal_response(probe, pass_raw, retrieved_context="ses_0001 ses_0002")
            reply_pass = simulate_natural_user_followup(probe, pass_ev)
            self.assertEqual(verify_followup_no_future_leakage(reply_pass, probe, self.corpus_s2), [])

    def test_prompts_are_strictly_domain_general(self) -> None:
        combined_prompts = "\n".join(
            (
                ENGINEERED_READER_SYSTEM_PROMPT,
                STANDARD_READER_SYSTEM_PROMPT,
                _CHEATSHEET_CURATOR_SYSTEM_PROMPT,
            )
        ).lower()
        forbidden_nouns = (
            "breguet",
            "helmert",
            "zx9-krypton",
            "helios-9",
            "zhuni",
            "khorasan",
            "globex",
            "terracotta",
        )
        for noun in forbidden_nouns:
            self.assertNotIn(noun, combined_prompts)


class LongitudinalEndToEndExecutionTests(unittest.TestCase):
    def test_all_nine_paper_arms_registered(self) -> None:
        self.assertEqual(len(ALL_PAPER_ARMS), 10)  # 6 primary ablation arms (B1, A1..A5) + 4 competitors (C1..C4)

    def test_global_scratchpad_leaks_forgotten_data_while_quipu_graph_metathink_has_zero_leakage(self) -> None:
        scratch = GlobalPromptScratchpad(max_tokens=300)
        scratch.update_from_interaction(
            question="What token is used for Project Helios-9 Vault?",
            assistant_answer="Master token zx9-krypton-4410.",
            user_followup="Yep, zx9-krypton-4410 is the Project Helios-9 Vault token.",
        )
        self.assertIn("zx9-krypton-4410", scratch.render_prompt_block())

        quipu_bin = ROOT / "core" / "zig-out" / "bin" / "quipu"
        if not quipu_bin.is_file():
            self.skipTest("compiled quipu binary not present")

        report = run_longitudinal_benchmark(
            scale=resolve_longitudinal_scale("S1", num_sessions=140),
            seed=101,
            arms=["B4", "B1", "A2", "A3", "A5", "C1", "C2", "C3", "C4"],
            permutations=1,
            budget_tokens=950,
            feedback_mode="natural",
            offline_ci_mode=True,
            quipu_binary=quipu_bin,
            faculties=["counterfactual_unlearning", "compositional_causal_chain"],
            max_probes_per_epoch=4,
            concurrency=3,
        )
        arms = report["arms"]
        self.assertEqual(arms["B4_full_context"]["forgettingAudit"]["forgettingLeakageRatePct"], 0.0)
        self.assertGreater(arms["B4_full_context"]["contextTokens"]["mean"], arms["B1_flat_hybrid_rag"]["contextTokens"]["mean"])
        self.assertEqual(arms["A2_quipu_async_sleep"]["forgettingAudit"]["forgettingLeakageRatePct"], 0.0)
        self.assertEqual(arms["A5_quipu_graph_metathink"]["forgettingAudit"]["forgettingLeakageRatePct"], 0.0)
        self.assertGreater(
            arms["A3_global_prompt_scratchpad"]["forgettingAudit"]["forgettingLeakageRatePct"],
            0.0,
            "Un-provenanced Dynamic Cheatsheet scratchpad should leak pre-forget tokens after memory.forget",
        )
        md = format_longitudinal_report(report)
        self.assertIn("QuipuBench-Longitudinal", md)
        self.assertIn("A5: Full Quipu", md)


if __name__ == "__main__":
    unittest.main()
