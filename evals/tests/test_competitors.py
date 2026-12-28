from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from quipu_evals.competitors import (
    COMPETITOR_IDS,
    COMPETITOR_LETTA_CORE_BLOCKS,
    COMPETITOR_MEM0_FACT_STORE,
    COMPETITOR_ROLLING_SUMMARY,
    COMPETITOR_ZEP_TEMPORAL_KG,
    SessionRecord,
    estimate_tokens,
    make_competitor_engine,
)
from quipu_evals.emergent.runner import BASELINE_FULL_CONTEXT, run_emergent_benchmark
from quipu_evals.plasticity.runner import ARM_FULL_CONTEXT, run_plasticity_benchmark


class TestCompetitorMemorySystems(unittest.TestCase):
    def _sample_records(self) -> list[SessionRecord]:
        return [
            SessionRecord(
                session_id="ses_0001",
                timestamp="2026-01-05T09:00:00Z",
                user_text="Owl Reliquary lintel displays Zenith-Sun and Crescent-Moon above the bronze portal.",
                assistant_text="Logged Owl Reliquary lintel symbols.",
            ),
            SessionRecord(
                session_id="ses_0002",
                timestamp="2026-01-12T10:00:00Z",
                user_text="I always prefer flat `{ok: false, code}` result unions over exception hierarchies.",
                assistant_text="Noted flat result union preference.",
            ),
            SessionRecord(
                session_id="ses_0003",
                timestamp="2026-02-01T11:00:00Z",
                user_text="Switched Owl Reliquary portal mechanism to eleven-complement chime inversion during flood tide.",
                assistant_text="Updated Owl Reliquary flood tide rule.",
            ),
        ]

    def test_all_four_competitor_engines_ingest_retrieve_and_checkpoint_roundtrip(self) -> None:
        records = self._sample_records()
        with tempfile.TemporaryDirectory() as tmp:
            for cid in COMPETITOR_IDS:
                eng = make_competitor_engine(cid, llm_client=None)
                stats = eng.ingest_sessions(records)
                self.assertTrue(isinstance(stats, dict))

                ctx = eng.retrieve("What symbols and flood rule apply to Owl Reliquary?", budget_tokens=280)
                self.assertIn("ses_000", ctx)
                self.assertLessEqual(estimate_tokens(ctx), 360)

                ckpt = Path(tmp) / f"{cid}.json"
                eng.save_checkpoint(ckpt)
                reloaded = make_competitor_engine(cid, llm_client=None)
                self.assertTrue(reloaded.load_checkpoint(ckpt))
                ctx2 = reloaded.retrieve("What symbols and flood rule apply to Owl Reliquary?", budget_tokens=280)
                self.assertEqual(ctx, ctx2)

    def test_emergent_runner_executes_competitors_and_full_context_offline(self) -> None:
        report = run_emergent_benchmark(
            scale="S1",
            seed=42,
            baselines=[
                COMPETITOR_ROLLING_SUMMARY,
                COMPETITOR_MEM0_FACT_STORE,
                COMPETITOR_ZEP_TEMPORAL_KG,
                COMPETITOR_LETTA_CORE_BLOCKS,
                BASELINE_FULL_CONTEXT,
            ],
            probe_filter=["abd_01_favorite_color", "maz_04_two_hop_gargoyle_escape"],
            offline_ci_mode=True,
        )
        self.assertEqual(len(report["leaderboard"]), 5)
        for cid in (*COMPETITOR_IDS, BASELINE_FULL_CONTEXT):
            self.assertIn(cid, report["baselines"])

    def test_plasticity_runner_executes_competitors_and_full_context_offline(self) -> None:
        report = run_plasticity_benchmark(
            scale="P1",
            seed=42,
            arms=[
                COMPETITOR_ROLLING_SUMMARY,
                COMPETITOR_MEM0_FACT_STORE,
                COMPETITOR_ZEP_TEMPORAL_KG,
                COMPETITOR_LETTA_CORE_BLOCKS,
                ARM_FULL_CONTEXT,
            ],
            offline_ci_mode=True,
        )
        self.assertEqual(len(report["leaderboard"]), 5)
        for cid in (*COMPETITOR_IDS, ARM_FULL_CONTEXT):
            self.assertIn(cid, report["arms"])
            self.assertEqual(report["arms"][cid]["synapseEdgesLearned"], 0)


if __name__ == "__main__":
    unittest.main()
