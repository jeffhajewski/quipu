"""Comprehensive unit, wire-contract, benchmark & live HTTP server tests for Quipu Crucible."""

from __future__ import annotations

import http.client
import inspect
import json
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals" / "src"))

from quipu_evals.crucible.agents import (  # noqa: E402
    BASELINE_B0_STATELESS,
    BASELINE_B1_SLIDING_WINDOW,
    BASELINE_B2_FLAT_HYBRID_RAG,
    BASELINE_B3_QUIPU_ARCHIVAL,
    BASELINE_B4_QUIPU_COGNITIVE,
    CRUCIBLE_BASELINES,
    LlmAgentPolicy,
    MemoryPacket,
    QuipuSleepCognitiveMemoryAdapter,
    RationalExplorerPolicy,
    resolve_quipu_binary,
)
from quipu_evals.crucible.cli import format_leaderboard_table  # noqa: E402
from quipu_evals.crucible.runner import run_crucible_benchmark  # noqa: E402
from quipu_evals.crucible.server import (  # noqa: E402
    ARENA_UI_PATH,
    CrucibleArenaState,
    create_arena_http_server,
)
from quipu_evals.crucible.worlds import (  # noqa: E402
    CRUCIBLE_WORLD_IDS,
    WORLD_ISOMORPHIC_WORLDS,
    audit_isomorphic_lexical_overlap,
    create_world,
    extract_domain_content_tokens,
)


# Strict Unicode emoji blocks (emoticons, dingbats, transport/map symbols, supplemental pictographs)
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002702-\U000027B0"
    "]"
)


class TestCrucibleWorlds(unittest.TestCase):
    def test_all_four_worlds_deterministic_and_oracle_optimal(self) -> None:
        for world_id in CRUCIBLE_WORLD_IDS:
            for seed in (42, 101):
                w1 = create_world(world_id, seed=seed)
                w2 = create_world(world_id, seed=seed)
                self.assertEqual(w1.total_episodes, 12)
                self.assertEqual(w1.total_episodes, w2.total_episodes)

                for ep in range(1, w1.total_episodes + 1):
                    obs1 = w1.start_episode(ep)
                    obs2 = w2.start_episode(ep)
                    self.assertEqual(obs1.summary_text, obs2.summary_text)
                    self.assertEqual(obs1.state_tags, obs2.state_tags)
                    self.assertIn("scene3d", obs1.visual_state)
                    self.assertIn("briefing", obs1.visual_state)
                    scene = obs1.visual_state["scene3d"]
                    briefing = obs1.visual_state["briefing"]
                    self.assertGreater(len(scene["cells"]), 20)
                    self.assertEqual(briefing["levelNumber"], ep)
                    self.assertEqual(briefing["totalLevels"], 12)

                    oracle = w1.oracle_solve_current_episode()
                    self.assertTrue(oracle.solvable, f"{world_id} seed={seed} ep={ep} must be solvable")
                    self.assertGreaterEqual(oracle.optimal_steps, 1)
                    self.assertLessEqual(oracle.optimal_steps, obs1.max_steps)

                    # Replay exact Oracle action path and verify 0 hazards + solved!
                    w1.start_episode(ep)
                    last_outcome = None
                    for act_id in oracle.optimal_actions:
                        last_outcome = w1.step(act_id)
                        self.assertFalse(
                            last_outcome.hazard_triggered,
                            f"{world_id} seed={seed} ep={ep} oracle triggered hazard on {act_id}",
                        )
                    assert last_outcome is not None
                    self.assertTrue(last_outcome.solved, f"{world_id} seed={seed} ep={ep} oracle did not solve")

    def test_isomorphic_worlds_strict_zero_lexical_overlap(self) -> None:
        for seed in (42, 101, 202):
            audit = audit_isomorphic_lexical_overlap(seed=seed)
            self.assertTrue(audit["passed"])
            self.assertEqual(audit["jaccard"], 0.0)
            self.assertEqual(audit["sharedTokens"], [])
            self.assertGreater(audit["phaseATokenCount"], 40)
            self.assertGreater(audit["phaseBTokenCount"], 40)
            self.assertGreater(audit["phaseCTokenCount"], 40)

        # Verify token extractor catches shared domain nouns if present
        a_toks = extract_domain_content_tokens("Drained downstream cistern reservoir sluice.")
        b_toks = extract_domain_content_tokens("Bled accumulator cavity optical isolator.")
        self.assertEqual(a_toks & b_toks, set())

    def test_live_perturbation_across_all_worlds(self) -> None:
        for world_id in CRUCIBLE_WORLD_IDS:
            world = create_world(world_id, seed=42)
            before = world.start_episode(1)
            after = world.inject_perturbation("regime_shift")
            self.assertNotEqual(before.visual_state, after.visual_state)


class TestCrucibleAgentsAndWireContracts(unittest.TestCase):
    def test_policy_is_baseline_blind_zero_cheat(self) -> None:
        sig = inspect.signature(RationalExplorerPolicy.select_action)
        params = list(sig.parameters.keys())
        self.assertEqual(params, ["self", "obs", "packet"])

        world = create_world("shifting_labyrinth", seed=42)
        obs = world.start_episode(2)
        empty_pkt = MemoryPacket(retrieved_text="", tokens_used=0)

        p_a = RationalExplorerPolicy()
        p_b = RationalExplorerPolicy()
        act_a = p_a.select_action(obs, empty_pkt)
        act_b = p_b.select_action(obs, empty_pkt)
        self.assertEqual(act_a.action_id, act_b.action_id)

    def test_llm_policy_parses_structured_action(self) -> None:
        class _StubLlmClient:
            def chat_completion(self, system: str, user: str, **kwargs: Any) -> str:
                return '```json\n{"action_id": "VENT_VALVE", "reasoning": "Equalize conduit pressure"}\n```'

        world = create_world("shifting_labyrinth", seed=42)
        world.start_episode(2)
        world.step("MOVE_S")
        obs = world.step("MOVE_E").observation  # standing on valve (2,2)
        policy = LlmAgentPolicy(_StubLlmClient())  # type: ignore[arg-type]
        act = policy.select_action(obs, MemoryPacket(retrieved_text="", tokens_used=0))
        self.assertEqual(act.action_id, "VENT_VALVE")
        self.assertIn("Equalize", act.reasoning)

    def test_canonical_wire_contract_for_new_core_rpcs(self) -> None:
        """Verifies B4 natively speaks memory.sleep.run, memory.preflight, memory.zoom & memory.branch.* when present."""
        recorded_calls: list[tuple[str, dict[str, Any]]] = []

        class _NativeWireDaemonStub:
            process = None

            def __exit__(self, *args: object) -> None:
                return None

            def call(self, method: str, params: Mapping[str, Any]) -> Mapping[str, Any]:
                recorded_calls.append((method, dict(params)))
                if method == "memory.remember":
                    return {"turnQid": "q_turn_1", "status": "stored"}
                if method == "memory.retrieve":
                    return {
                        "prompt": "<memory>\n- (q_rule_1) Active rule\n</memory>",
                        "items": [{"qid": "q_rule_1", "type": "causal_rule", "text": "Active rule"}],
                        "tokenEstimate": 18,
                    }
                if method == "memory.preflight":
                    tags = params.get("stateTags", [])
                    is_trap = "warm_vent" in tags and "hollow_diamond" in tags
                    return {
                        "status": "interrupt" if is_trap else "clear",
                        "latencyMs": 0.42,
                        "landmines": [{"qid": "q_rule_1", "text": "Collapse hazard"}] if is_trap else [],
                        "deadEnds": [],
                        "playbooks": [],
                        "wakeups": [],
                        "contradictions": [],
                    }
                if method == "memory.zoom":
                    return {
                        "root": {"qid": params["qid"], "properties": {"state": "current"}},
                        "children": [],
                        "edges": [],
                    }
                if method == "memory.branch.create":
                    return {"branchId": "br_native_1", "status": "created"}
                if method == "memory.branch.abort":
                    return {"branchId": params["branchId"], "status": "aborted", "distilled": bool(params.get("distillFailure"))}
                if method == "memory.branch.merge":
                    return {"branchId": params["branchId"], "status": "merged"}
                if method == "memory.sleep.run":
                    return {
                        "status": "completed",
                        "wavesRun": 2,
                        "drains": {"extract": 2},
                        "rumination": {
                            "contradictionsOpened": 1,
                            "contradictionsResolved": 1,
                            "playbooksCompiled": 1,
                            "crossEpisodeLinksWritten": 2,
                            "outcomesCalibrated": 4,
                            "mechanismsWritten": 1,
                            "hypothesesWritten": 1,
                            "rulesWritten": 1,
                        },
                        "highlights": [
                            {"kind": "Playbook", "qid": "q_pb_1", "text": "Compiled playbook", "edge": "COMPILED"}
                        ],
                    }
                if method == "memory.search":
                    return {"results": []}
                return {}

        adapter = QuipuSleepCognitiveMemoryAdapter(
            world_id="quantum_fork_chambers",
            seed=42,
        )
        try:
            real_client = adapter._client
            if real_client.process is not None:
                real_client.process.terminate()
            real_client.__exit__(None, None, None)
            adapter._client = _NativeWireDaemonStub()  # type: ignore[assignment]

            # 1. Test native preflight + zoom on Shifting Labyrinth
            lab = create_world("shifting_labyrinth", seed=42)
            lab.start_episode(1)
            lab.step("MOVE_E")
            obs_at_3_1 = lab.step("MOVE_E").observation
            pkt = adapter.prepare_step(obs_at_3_1)
            self.assertIn("MOVE_E", pkt.preflight_by_action)
            self.assertEqual(pkt.preflight_by_action["MOVE_E"].status, "interrupt")

            # 2. Test native speculative branching on Quantum Fork Chambers (Level 4 DUAL-OMEGA)
            qworld = create_world("quantum_fork_chambers", seed=42)
            qobs = qworld.start_episode(4)
            probe_spec = next(a for a in qobs.available_actions if a.action_id == "SPECULATIVE_PROBE_LEVER_C")
            br_id = adapter.before_action(qobs, probe_spec)
            self.assertEqual(br_id, "br_native_1")
            probe_out = qworld.step("SPECULATIVE_PROBE_LEVER_C")
            from quipu_evals.crucible.worlds import Action

            br_meta = adapter.record_step(
                qobs,
                Action(action_id=probe_spec.action_id, tool_name=probe_spec.tool_name),
                probe_out,
            )
            self.assertIsNotNone(br_meta)
            assert br_meta is not None
            self.assertEqual(br_meta["op"], "abort")
            self.assertTrue(br_meta["distillFailure"])

            # 3. Test native memory.sleep.run
            sleep_rep = adapter.end_episode_sleep(4)
            self.assertTrue(sleep_rep.native_sleep_rpc)
            self.assertEqual(sleep_rep.rumination["playbooksCompiled"], 1)
            self.assertEqual(sleep_rep.rumination["contradictionsResolved"], 1)

            called_methods = {m for m, _ in recorded_calls}
            for expected_rpc in (
                "memory.remember",
                "memory.preflight",
                "memory.zoom",
                "memory.branch.create",
                "memory.branch.abort",
                "memory.sleep.run",
            ):
                self.assertIn(expected_rpc, called_methods)
        finally:
            if adapter._temp_dir is not None:
                adapter._temp_dir.cleanup()
                adapter._temp_dir = None


class TestCrucibleQuantitativeBenchmarks(unittest.TestCase):
    def test_full_four_world_campaign_b4_outperforms_baselines(self) -> None:
        quipu_bin = resolve_quipu_binary()
        self.assertTrue(quipu_bin.is_file())

        with tempfile.TemporaryDirectory(prefix="crucible-test-dbs-") as td:
            db_dir = Path(td)
            report = run_crucible_benchmark(
                worlds=CRUCIBLE_WORLD_IDS,
                seeds=[42],
                baselines=CRUCIBLE_BASELINES,
                policy_name="rational",
                quipu_binary=quipu_bin,
                db_dir=db_dir,
            )

            table_text = format_leaderboard_table(report)
            self.assertIn("QUIPU CRUCIBLE BENCHMARK", table_text)
            self.assertTrue(report["lexicalAudit"]["passed"])
            self.assertEqual(report["lexicalAudit"]["jaccard"], 0.0)

            by_b = {b: report["baselines"][b]["metrics"] for b in CRUCIBLE_BASELINES}
            b0 = by_b[BASELINE_B0_STATELESS]
            b1 = by_b[BASELINE_B1_SLIDING_WINDOW]
            b2 = by_b[BASELINE_B2_FLAT_HYBRID_RAG]
            b3 = by_b[BASELINE_B3_QUIPU_ARCHIVAL]
            b4 = by_b[BASELINE_B4_QUIPU_COGNITIVE]

            # B4 must rank #1 overall and outperform B0, B1, B2, and B3
            self.assertEqual(report["leaderboard"][0]["baseline"], BASELINE_B4_QUIPU_COGNITIVE)
            for weaker_name, weaker in (("B0", b0), ("B1", b1), ("B2", b2), ("B3", b3)):
                self.assertGreater(
                    b4["crucibleCompositeScore"],
                    weaker["crucibleCompositeScore"] + 12.0,
                    f"B4 composite score should beat {weaker_name} by a wide margin",
                )
                self.assertGreater(
                    b4["solveRate"],
                    weaker["solveRate"],
                    f"B4 solveRate ({b4['solveRate']}) should exceed {weaker_name} ({weaker['solveRate']})",
                )
                self.assertLess(
                    b4["normalizedRegret"],
                    weaker["normalizedRegret"],
                    f"B4 regret ({b4['normalizedRegret']}) should be lower than {weaker_name} ({weaker['normalizedRegret']})",
                )

            # B4 must achieve credible non-100% Grandmaster solve rate (honest blind shock costs on Tier IV)
            self.assertEqual(b4["episodesTotal"], 48)
            self.assertGreaterEqual(b4["solveRate"], 0.80)
            self.assertLess(b4["solveRate"], 1.0, "Grandmaster blind shock transitions must avoid a fake 100% ceiling")

            # B4 target: near-zero repeated-trap rate across all 48 levels!
            self.assertLessEqual(b4["repeatedTrapRate"], 0.05)
            self.assertLess(b4["repeatedTrapRate"], b0["repeatedTrapRate"])
            self.assertLess(b4["repeatedTrapRate"], b2["repeatedTrapRate"])

            # Dual Zero-Shot Analogical Transfer across Realm B (L05) & Realm C (L09): B4 == 100%, B0/B1/B2 == 0%
            self.assertEqual(b4["zeroShotTransferScore"], 1.0)
            self.assertEqual(b0["zeroShotTransferScore"], 0.0)
            self.assertEqual(b1["zeroShotTransferScore"], 0.0)
            self.assertEqual(b2["zeroShotTransferScore"], 0.0)
            self.assertGreater(b4["preflightInterruptSaves"], 0)

            # Verify persistent .lattice brain files were created for Quipu Studio inspection
            lattice_files = list(db_dir.glob("*b4_quipu_sleep_cognitive.lattice"))
            self.assertEqual(len(lattice_files), len(CRUCIBLE_WORLD_IDS))


class TestCrucibleServerAndArenaUi(unittest.TestCase):
    def test_arena_ui_anti_emoji_design_and_js_syntax(self) -> None:
        self.assertTrue(ARENA_UI_PATH.is_file())
        html = ARENA_UI_PATH.read_text(encoding="utf-8")

        # 1. Strict Zero-Emoji Check
        emoji_hits = _EMOJI_RE.findall(html)
        self.assertEqual(emoji_hits, [], f"Emojis are strictly banned in arena_ui.html; found: {emoji_hits}")

        # 2. Design Taste Checks (Geist + Geist Mono, light & dark themes, no #000000 pure black, no Inter)
        self.assertIn('data-theme="dark"', html)
        self.assertIn('[data-theme="light"]', html)
        self.assertIn("Geist", html)
        self.assertIn("Geist Mono", html)
        self.assertIn("tabular-nums", html)
        self.assertIn("100dvh", html)
        self.assertNotIn("#000000", html.lower())
        self.assertNotIn('"Inter"', html)

        # 3. Embedded JS Syntax Validation via `node --check`
        if shutil.which("node"):
            match = re.search(r"<script>([\s\S]*?)</script>", html)
            self.assertIsNotNone(match)
            assert match is not None
            with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
                tf.write(match.group(1))
                js_temp = Path(tf.name)
            try:
                proc = subprocess.run(["node", "--check", str(js_temp)], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, f"node --check failed: {proc.stderr}")
            finally:
                js_temp.unlink(missing_ok=True)

    def test_live_http_arena_endpoints(self) -> None:
        state = CrucibleArenaState()
        use_socketpair = False
        thread: threading.Thread | None = None
        try:
            server = create_arena_http_server("127.0.0.1", 0, state=state)
            host, port = server.server_address[:2]
            base = f"http://{host}:{port}"
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
        except PermissionError:
            use_socketpair = True
            server = create_arena_http_server("127.0.0.1", 0, state=state, bind_and_activate=False)
            base = "http://127.0.0.1:7339"

        def _raw_http_via_socketpair(method: str, path: str, body_bytes: bytes = b"") -> tuple[int, bytes]:
            c_sock, s_sock = socket.socketpair()
            try:
                headers = [
                    f"{method} {path} HTTP/1.1",
                    "Host: 127.0.0.1:7339",
                    "Connection: close",
                ]
                if body_bytes:
                    headers.append("Content-Type: application/json")
                    headers.append(f"Content-Length: {len(body_bytes)}")
                raw_req = ("\r\n".join(headers) + "\r\n\r\n").encode("utf-8") + body_bytes

                def _serve_once() -> None:
                    try:
                        server.RequestHandlerClass(s_sock, ("127.0.0.1", 0), server)
                    finally:
                        s_sock.close()

                t = threading.Thread(target=_serve_once, daemon=True)
                t.start()
                c_sock.sendall(raw_req)
                resp = http.client.HTTPResponse(c_sock)
                resp.begin()
                data = resp.read()
                t.join(timeout=5)
                return resp.status, data
            finally:
                c_sock.close()

        def _request(method: str, path: str, payload: Mapping[str, Any] | None = None) -> tuple[int, bytes]:
            nonlocal use_socketpair
            body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else b""
            if not use_socketpair:
                req = urllib.request.Request(
                    base + path,
                    data=body_bytes if method == "POST" else None,
                    headers={"Content-Type": "application/json"} if method == "POST" else {},
                    method=method,
                )
                try:
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        return resp.status, resp.read()
                except urllib.error.URLError as exc:
                    if isinstance(exc.reason, PermissionError):
                        use_socketpair = True
                    else:
                        raise
            return _raw_http_via_socketpair(method, path, body_bytes)

        def _get_json(path: str) -> dict[str, Any]:
            status, raw = _request("GET", path)
            self.assertEqual(status, 200)
            return json.loads(raw.decode("utf-8"))

        def _post_json(path: str, payload: Mapping[str, Any]) -> dict[str, Any]:
            status, raw = _request("POST", path, payload)
            self.assertEqual(status, 200)
            return json.loads(raw.decode("utf-8"))

        try:
            # GET /
            status, root_bytes = _request("GET", "/")
            self.assertEqual(status, 200)
            self.assertIn("QUIPU CRUCIBLE", root_bytes.decode("utf-8"))

            # GET /api/health & /api/worlds
            health = _get_json("/api/health")
            self.assertEqual(health["status"], "ok")
            worlds_meta = _get_json("/api/worlds")
            self.assertEqual(len(worlds_meta["worlds"]), 5)
            self.assertIn("glyph_archive_maze", [w["id"] for w in worlds_meta["worlds"]])

            # POST /api/race/start (B2 vs B4)
            started = _post_json(
                "/api/race/start",
                {
                    "worldId": "shifting_labyrinth",
                    "seed": 42,
                    "leftBaseline": "B2_flat_hybrid_rag",
                    "rightBaseline": "B4_quipu_sleep_cognitive",
                    "policy": "rational",
                },
            )
            race_id = started["raceId"]
            self.assertTrue(race_id.startswith("race_"))

            # POST /api/race/step
            stepped = _post_json("/api/race/step", {"raceId": race_id, "steps": 2})
            self.assertEqual(stepped["left"]["episodeSteps"], 2)
            self.assertEqual(stepped["right"]["episodeSteps"], 2)

            # POST /api/race/perturb
            perturbed = _post_json("/api/race/perturb", {"raceId": race_id, "kind": "regime_shift"})
            self.assertTrue(perturbed["right"]["observation"]["visual_state"]["regimeInverted"])

            # POST /api/race/next_episode
            next_ep = _post_json("/api/race/next_episode", {"raceId": race_id})
            self.assertEqual(next_ep["right"]["episodeIndex"], 2)
            self.assertIn("mentalModel", next_ep["right"])
            self.assertIn("narrativeLog", next_ep["right"])
            self.assertEqual(len(next_ep["right"]["levelHistory"]), 12)

            # POST /api/race/jump_level (fast-forward cumulative memory & Sleep cycles to Level 07 Regime Shift!)
            jumped = _post_json("/api/race/jump_level", {"raceId": race_id, "targetLevel": 7})
            self.assertEqual(jumped["left"]["episodeIndex"], 7)
            self.assertEqual(jumped["right"]["episodeIndex"], 7)
            self.assertEqual(len(jumped["right"]["completedEpisodes"]), 6)
            self.assertEqual(jumped["right"]["levelHistory"][6]["status"], "active")

            # Human Manual Control Race
            human_race = _post_json(
                "/api/race/start",
                {
                    "previousRaceId": race_id,
                    "worldId": "shifting_labyrinth",
                    "seed": 42,
                    "leftBaseline": "HUMAN",
                    "rightBaseline": "B4_quipu_sleep_cognitive",
                },
            )
            h_step = _post_json(
                "/api/race/step",
                {
                    "raceId": human_race["raceId"],
                    "manualActionLeft": "MOVE_E",
                    "targetSlot": "both",
                },
            )
            self.assertEqual(h_step["left"]["episodeSteps"], 1)
            self.assertEqual(h_step["right"]["episodeSteps"], 1)

            # POST /api/benchmark (single fast world smoke)
            bench = _post_json(
                "/api/benchmark",
                {
                    "worlds": [WORLD_ISOMORPHIC_WORLDS],
                    "seeds": [42],
                    "baselines": ["B2_flat_hybrid_rag", "B4_quipu_sleep_cognitive"],
                },
            )
            self.assertEqual(bench["leaderboard"][0]["baseline"], "B4_quipu_sleep_cognitive")
        finally:
            if thread is not None:
                server.shutdown()
            server.server_close()
            state.close_all()


if __name__ == "__main__":
    unittest.main()
