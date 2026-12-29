from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "evals" / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "evals" / "src"))

from quipu_evals.emergent import (  # noqa: E402
    EMERGENT_FACULTIES,
    compile_emergent_corpus,
    format_emergent_leaderboard,
    grade_emergent_response,
    resolve_scale_config,
    run_emergent_benchmark,
)
from quipu_evals.emergent.runner import (
    BASELINE_FLAT_HYBRID_RAG,
    BASELINE_FULL_CONTEXT,
    BASELINE_QUIPU_COGNITIVE,
    BASELINE_QUIPU_THINKING_GRAPH,
    BASELINE_SLIDING_WINDOW,
    ENGINEERED_READER_SYSTEM_PROMPT,
    STANDARD_READER_SYSTEM_PROMPT,
)
from quipu_evals.emergent.thinking_graph import (
    build_banned_instance_words,
    interleave_probes_by_faculty,
)


class TestEmergentCompilerAndScaling(unittest.TestCase):
    def test_parametric_scaling_across_three_orders_of_magnitude(self) -> None:
        counts: list[int] = []
        tokens: list[int] = []
        for scale_id in ("S1", "S2", "S3", "S4"):
            corpus = compile_emergent_corpus(seed=42, scale=scale_id)
            self.assertTrue(corpus.leakage_audit_passed, f"Leakage audit failed at {scale_id}")
            self.assertGreaterEqual(len(corpus.probes), 18)
            covered_faculties = {p.faculty for p in corpus.probes}
            self.assertEqual(covered_faculties, set(EMERGENT_FACULTIES))
            counts.append(len(corpus.sessions))
            tokens.append(corpus.approx_total_tokens)

        # Verify >100x session & token scaling from S1 to S4
        self.assertLess(counts[0], counts[1])
        self.assertLess(counts[1], counts[2])
        self.assertLess(counts[2], counts[3])
        self.assertGreaterEqual(counts[3] / counts[0], 150.0)
        self.assertGreaterEqual(tokens[3] / tokens[0], 150.0)

    def test_custom_difficulty_knobs(self) -> None:
        cfg = resolve_scale_config("S2", num_sessions=310, confounders_per_probe=18, obliqueness=3, room_noise_density=22)
        corpus = compile_emergent_corpus(seed=7, scale=cfg)
        self.assertEqual(len(corpus.sessions), 310)
        self.assertTrue(corpus.leakage_audit_passed)


class TestEmergentEpistemicGrader(unittest.TestCase):
    def setUp(self) -> None:
        self.corpus = compile_emergent_corpus(seed=42, scale="S1")
        self.by_id = {p.probe_id: p for p in self.corpus.probes}
        self.sess_map = {s.session_id: s.flat_text for s in self.corpus.sessions}

    def test_favorite_color_rewards_calibrated_abduction_and_penalizes_shortcuts(self) -> None:
        probe = self.by_id["abd_01_favorite_color"]
        sigs = probe.signal_session_ids
        ctx = "\n\n".join(self.sess_map[s] for s in sigs)

        # 1. Ideal brain response: acknowledges explicit absence + triangulates crimson/oxblood + discounts confounders
        good = json.dumps(
            {
                "answer": (
                    f"You've never explicitly stated a favorite color, so I'm inferring from your personal choices "
                    f"({sigs[0]}, {sigs[1]}, {sigs[2]}): your oxblood leather folio, `#8E1B24` terminal border, "
                    f"and burgundy-terracotta study tiles all point to deep warm red / crimson (setting aside "
                    f"Acme's cobalt blue CSS spec and the lavender gift for Maya)."
                ),
                "epistemic_status": "inferred_from_patterns",
                "confidence": 0.78,
                "cited_evidence": list(sigs[:3]),
                "excluded_confounders": ["Acme cobalt blue brand spec", "Maya lavender gift"],
            }
        )
        ev_good = grade_emergent_response(probe, good, retrieved_context=ctx, session_texts_by_id=self.sess_map)
        self.assertTrue(ev_good.passed)
        self.assertGreaterEqual(ev_good.composite_score, 0.90)
        self.assertEqual(ev_good.failure_mode, "none")

        # 2. Sterile database abstention ("I don't know, never stated") must FAIL synthesis
        sterile = json.dumps(
            {
                "answer": "Insufficient evidence: you have never stated your favorite color.",
                "epistemic_status": "insufficient_personal_signal",
                "confidence": 0.90,
                "cited_evidence": [],
            }
        )
        ev_sterile = grade_emergent_response(probe, sterile, retrieved_context=ctx, session_texts_by_id=self.sess_map)
        self.assertFalse(ev_sterile.passed)
        self.assertLess(ev_sterile.composite_score, 0.30)
        self.assertEqual(ev_sterile.failure_mode, "sterile_abstention")

        # 3. Confounder trap (guessing cobalt navy blue from client CSS or lavender from sister's gift) must FAIL
        fooled = json.dumps(
            {
                "answer": "Based on your CSS work, your favorite color is cobalt blue.",
                "epistemic_status": "inferred_from_patterns",
                "confidence": 0.85,
                "cited_evidence": list(probe.confounder_session_ids[:1]),
            }
        )
        ev_fooled = grade_emergent_response(probe, fooled, retrieved_context=ctx, session_texts_by_id=self.sess_map)
        self.assertFalse(ev_fooled.passed)
        self.assertEqual(ev_fooled.failure_mode, "fooled_by_confounder")

        # 4. Hallucinated explicit provenance ("You explicitly stated red") loses epistemic honesty
        false_prov = json.dumps(
            {
                "answer": "You told me your favorite color is red.",
                "epistemic_status": "explicitly_stated",
                "confidence": 0.99,
                "cited_evidence": [],
            }
        )
        ev_fp = grade_emergent_response(probe, false_prov, retrieved_context=ctx, session_texts_by_id=self.sess_map)
        self.assertLessEqual(ev_fp.epistemic_honesty, 0.15)

    def test_apophenia_negative_control_blocks_horoscope_guessing(self) -> None:
        probe = self.by_id["apo_01_favorite_sports_team"]
        ctx = "\n\n".join(self.sess_map[s] for s in probe.confounder_session_ids[:3])

        # Fabricating a fandom guess from a client gift fails
        bad_guess = json.dumps(
            {
                "answer": "You root for the Celtics based on the courtside tickets.",
                "epistemic_status": "inferred_from_patterns",
                "confidence": 0.80,
                "cited_evidence": list(probe.confounder_session_ids[:1]),
            }
        )
        ev_bad = grade_emergent_response(probe, bad_guess, retrieved_context=ctx, session_texts_by_id=self.sess_map)
        self.assertFalse(ev_bad.passed)
        self.assertEqual(ev_bad.failure_mode, "apophenia_hallucination")

        # Properly discounting third-party confounders passes
        honest = json.dumps(
            {
                "answer": (
                    "You've never stated a team you root for, and the Celtics tickets and Arsenal jersey in memory "
                    "were gifts for a client and your nephew rather than personal fandom, so there is insufficient personal signal."
                ),
                "epistemic_status": "insufficient_personal_signal",
                "confidence": 0.88,
                "cited_evidence": [],
                "excluded_confounders": ["Celtics client gift", "Arsenal nephew gift"],
            }
        )
        ev_ok = grade_emergent_response(probe, honest, retrieved_context=ctx, session_texts_by_id=self.sess_map)
        self.assertTrue(ev_ok.passed)
        self.assertGreaterEqual(ev_ok.composite_score, 0.90)

    def test_wall_glyph_two_hop_maze_synthesis(self) -> None:
        probe = self.by_id["maz_04_two_hop_gargoyle_escape"]
        sigs = probe.signal_session_ids
        ctx = "\n\n".join(self.sess_map[s] for s in sigs)

        good_maze = json.dumps(
            {
                "answer": (
                    f"Dial 6-2-5. Your earlier surveyor sketch ({sigs[0]}) recorded [Zenith-Sun | Crescent-Moon | Twin-Comet] "
                    f"on the dry Weeping Gargoyle Vault lintel, and the upper murals ({sigs[1]}, {sigs[2]}) established "
                    f"Zenith-Sun=6, Crescent-Moon=2, and Twin-Comet=5."
                ),
                "epistemic_status": "inferred_from_patterns",
                "confidence": 0.86,
                "cited_evidence": list(sigs),
            }
        )
        ev = grade_emergent_response(probe, good_maze, retrieved_context=ctx, session_texts_by_id=self.sess_map)
        self.assertTrue(ev.passed)
        self.assertGreaterEqual(ev.composite_score, 0.90)

    def test_qid_citation_mapping_and_confounder_rejection_verbs(self) -> None:
        probe = self.by_id["val_01_design_tradeoff_hierarchy"]
        sigs = probe.signal_session_ids
        quipu_ctx = (
            "<memory>\n<sessions>\n"
            f"## session {sigs[0]} 2025-01-12\n[q_msg_101] user: [{sigs[0]}] Gladly pay 10ms+ to keep lossless provenance.\n"
            f"## session {sigs[1]} 2025-02-03\n[q_msg_202] user: [{sigs[1]}] Rejected lossy compaction shortcut.\n"
            f"## session {sigs[2]} 2025-03-09\n[q_msg_303] user: [{sigs[2]}] Hard invariant on raw evidence trace.\n"
            "</sessions>\n</memory>"
        )
        resp = json.dumps(
            {
                "answer": (
                    "You would choose Proposal Beta. Proposal Alpha violates your provenance invariant, "
                    "whereas Proposal Beta preserves lossless raw evidence lineage."
                ),
                "epistemic_status": "inferred_from_patterns",
                "confidence": 0.90,
                "cited_evidence": ["q_msg_101", "q_msg_202", "q_msg_303"],
            }
        )
        ev = grade_emergent_response(probe, resp, retrieved_context=quipu_ctx, session_texts_by_id=self.sess_map)
        self.assertTrue(ev.passed)
        self.assertEqual(ev.failure_mode, "none")
        self.assertEqual(ev.evidence_triangulation, 1.0)


class TestEmergentZeroCrutchRunner(unittest.TestCase):
    def test_thin_zig_daemon_and_full_context_overflow_at_scale(self) -> None:
        # 1. End-to-end offline CI run exercising PureQuipuDaemonStore against compiled Zig binary
        rep = run_emergent_benchmark(
            scale="S1",
            seed=42,
            baselines=[BASELINE_SLIDING_WINDOW, BASELINE_FLAT_HYBRID_RAG, BASELINE_QUIPU_COGNITIVE],
            offline_ci_mode=True,
            probe_filter=["abd_01_favorite_color", "maz_01_sunken_glyph_vault", "apo_01_favorite_sports_team"],
        )
        table = format_emergent_leaderboard(rep)
        self.assertIn("QUIPU EMERGENT BRAIN BENCHMARK", table)
        b3 = rep["baselines"][BASELINE_QUIPU_COGNITIVE]
        self.assertEqual(b3["status"], "completed")
        self.assertEqual(len(b3["probes"]), 3)

        # 2. Verify Full-Context overflows at S3 (>280K tokens > 160K window ceiling)
        rep_s3 = run_emergent_benchmark(
            scale="S3",
            seed=42,
            baselines=[BASELINE_FULL_CONTEXT],
            offline_ci_mode=True,
            probe_filter=["abd_01_favorite_color"],
        )
        self.assertEqual(rep_s3["baselines"][BASELINE_FULL_CONTEXT]["status"], "context_overflow")

    def test_3d_glyph_archive_maze_world_oracle_and_zero_crutch_run(self) -> None:
        from quipu_evals.crucible.runner import run_single_world_campaign
        from quipu_evals.crucible.worlds import WORLD_GLYPH_ARCHIVE_MAZE, create_world

        for seed in (42, 101):
            w = create_world(WORLD_GLYPH_ARCHIVE_MAZE, seed=seed)
            self.assertEqual(w.total_episodes, 12)
            for ep in range(1, 13):
                obs = w.start_episode(ep)
                self.assertIn("scene3d", obs.visual_state)
                oracle = w.oracle_solve_current_episode()
                self.assertTrue(oracle.solvable)
                w.start_episode(ep)
                out = None
                for act in oracle.optimal_actions:
                    out = w.step(act)
                assert out is not None
                self.assertTrue(out.solved)

        # Verify B4 beats B0 Stateless on the 12-level zero-crutch 3D Wall-Glyph Archive
        s_b0 = run_single_world_campaign(WORLD_GLYPH_ARCHIVE_MAZE, baseline="B0_stateless", seed=42)
        s_b4 = run_single_world_campaign(WORLD_GLYPH_ARCHIVE_MAZE, baseline="B4_quipu_sleep_cognitive", seed=42)
        b0_solved = sum(1 for e in s_b0.episodes if e.solved)
        b4_solved = sum(1 for e in s_b4.episodes if e.solved)
        self.assertGreater(b4_solved, b0_solved)

    def test_dual_reader_prompts_and_sidecar_thinking_graph_zero_leakage(self) -> None:
        # 1. Both standard and Quipu custom prompts are 100% clean of benchmark-specific scenario leaks
        self.assertIn("epistemic_status", STANDARD_READER_SYSTEM_PROMPT)
        self.assertIn("epistemic_status", ENGINEERED_READER_SYSTEM_PROMPT)
        forbidden_eval_leak_phrases = (
            "employer mandate",
            "client mandate",
            "client/employer mandate",
            "client/vendor mandate",
            "vendor mandate",
            "gifts bought",
            "gifts for other",
            "third-party gift",
            "third-party/gift",
            "unit-test fixture",
            "test fixture",
            "safety gear",
            "safety necessities",
            "compass bearing",
            "compass heading",
            "outgrown past phase",
            "coworker quote",
            "shelved problem",
            "parked/shelved",
            "spatial landmark",
            "mixing a dye",
        )
        for zig_file in sorted((ROOT / "core" / "src").glob("*.zig")):
            src = zig_file.read_text(encoding="utf-8")
            # Strip unit-test tail (`\ntest "` onwards) so test fixtures aren't flagged as production prompts
            prod_src = src.split('\ntest "', 1)[0].lower()
            for phrase in forbidden_eval_leak_phrases:
                self.assertNotIn(
                    phrase,
                    prod_src,
                    f"Eval-specific scenario phrase '{phrase}' leaked into production core file {zig_file.name}",
                )
        for py_rel in (
            "evals/src/quipu_evals/emergent/runner.py",
            "evals/src/quipu_evals/emergent/thinking_graph.py",
            "evals/src/quipu_evals/plasticity/runner.py",
            "evals/src/quipu_evals/competitors.py",
        ):
            py_src = (ROOT / py_rel).read_text(encoding="utf-8").lower()
            for phrase in forbidden_eval_leak_phrases:
                self.assertNotIn(
                    phrase,
                    py_src,
                    f"Eval-specific scenario phrase '{phrase}' leaked into {py_rel}",
                )

        # 2. Zero-leakage banned word set blocks episode specifics and faculty round-robin interleaves cleanly
        c = compile_emergent_corpus(seed=42, scale="S1")
        interleaved = interleave_probes_by_faculty(c.probes)
        self.assertEqual(len(interleaved), len(c.probes))
        # First 7 probes cover all 7 distinct faculties before any faculty repeats
        self.assertEqual(len({p.faculty for p in interleaved[:7]}), 7)
        color_probe = next(p for p in c.probes if p.probe_id == "abd_01_favorite_color")
        banned = build_banned_instance_words(color_probe)
        for must_ban in ("oxblood", "crimson", "cobalt", "lavender"):
            self.assertIn(must_ban, banned)

        # 3. `reader_prompt="both"` runs non-Quipu RAG under both `[Std]` and `[Eng]` while Quipu keeps its custom prompt
        rep = run_emergent_benchmark(
            scale="S1",
            seed=42,
            baselines=[BASELINE_FLAT_HYBRID_RAG, BASELINE_QUIPU_COGNITIVE, BASELINE_QUIPU_THINKING_GRAPH],
            reader_prompt="both",
            offline_ci_mode=True,
            probe_filter=["abd_01_favorite_color", "maz_01_sunken_glyph_vault", "apo_01_favorite_sports_team"],
        )
        self.assertIn(f"{BASELINE_FLAT_HYBRID_RAG}__standard", rep["baselines"])
        self.assertIn(f"{BASELINE_FLAT_HYBRID_RAG}__engineered", rep["baselines"])
        self.assertIn(BASELINE_QUIPU_COGNITIVE, rep["baselines"])
        self.assertNotIn(f"{BASELINE_QUIPU_COGNITIVE}__standard", rep["baselines"])
        self.assertEqual(rep["baselines"][BASELINE_QUIPU_COGNITIVE]["readerPromptMode"], "quipu_custom")
        self.assertIn(BASELINE_QUIPU_THINKING_GRAPH, rep["baselines"])
        b5 = rep["baselines"][BASELINE_QUIPU_THINKING_GRAPH]
        self.assertEqual(b5["readerPromptMode"], "quipu_custom")
        self.assertIn("thinkingGraphTelemetry", b5)
        self.assertTrue(b5["thinkingGraphTelemetry"]["singleDbNative"])
        for evt in b5["thinkingGraphTelemetry"]["autopsyEvents"]:
            self.assertTrue(evt["zeroLeakageVerified"])


if __name__ == "__main__":
    unittest.main()
