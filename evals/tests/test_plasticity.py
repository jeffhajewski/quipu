from __future__ import annotations

import inspect
import unittest

from quipu_evals.plasticity import (
    ARM_FLAT_HYBRID_RAG,
    ARM_QUIPU_BAYESIAN_SYNAPTIC,
    ARM_QUIPU_STATIC_NO_PLASTICITY,
    compile_plasticity_stream,
    format_plasticity_leaderboard,
    run_plasticity_benchmark,
)
import quipu_evals.plasticity.runner as plasticity_runner_mod


class TestSynapticPlasticityStream(unittest.TestCase):
    def test_zero_phase1_answer_leakage_across_all_scales(self) -> None:
        for scale_id in ("P1", "P2", "P3"):
            stream = compile_plasticity_stream(seed=42, scale=scale_id)
            self.assertTrue(stream.leakage_audit_passed, f"Scale {scale_id} leaked a hidden quantitative marker!")
            self.assertEqual(len(stream.arcs), 10)

    def test_anti_crutch_no_explicit_feedback_rpc_in_runner(self) -> None:
        src = inspect.getsource(plasticity_runner_mod)
        self.assertNotIn("memory.feedback", src)

    def test_end_to_end_bayesian_synaptic_learning_slope_beats_static_baselines(self) -> None:
        report = run_plasticity_benchmark(
            scale="P1",
            seed=42,
            arms=[ARM_FLAT_HYBRID_RAG, ARM_QUIPU_STATIC_NO_PLASTICITY, ARM_QUIPU_BAYESIAN_SYNAPTIC],
            offline_ci_mode=True,
        )
        table = format_plasticity_leaderboard(report)
        self.assertIn("QUIPU SYNAPTIC PLASTICITY STREAM", table)

        arms = report["arms"]
        p0 = arms[ARM_FLAT_HYBRID_RAG]
        p1 = arms[ARM_QUIPU_STATIC_NO_PLASTICITY]
        p2 = arms[ARM_QUIPU_BAYESIAN_SYNAPTIC]

        # 1. Static baselines learn 0 SYNAPSE edges; Bayesian Synaptic arm learns real SYNAPSE edges.
        self.assertEqual(p0["synapseEdgesLearned"], 0)
        self.assertEqual(p1["synapseEdgesLearned"], 0)
        self.assertGreater(p2["synapseEdgesLearned"], 0)

        # 2. Bayesian Synaptic arm achieves a strong positive Phase-1 -> Phase-3 recall lift
        #    and strictly outperforms both static arms on Phase-3 partner recall and composite score!
        self.assertGreater(p2["plasticityRecallLift"], 30.0)
        self.assertGreater(p2["phase3PartnerRecall"], p1["phase3PartnerRecall"] + 20.0)
        self.assertGreater(p2["phase3PartnerRecall"], p0["phase3PartnerRecall"] + 10.0)
        self.assertGreater(p2["compositeScore"], p1["compositeScore"] + 15.0)
        self.assertGreater(p2["compositeScore"], p0["compositeScore"] + 12.0)

        # 3. Apophenia topic-shift controls stay 100% clean (zero false topic-shift contamination).
        self.assertEqual(p2["apopheniaFree"], 100.0)


if __name__ == "__main__":
    unittest.main()
