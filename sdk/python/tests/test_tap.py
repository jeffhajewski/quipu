from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "sdk" / "python" / "src"))

from quipu import Quipu, validate_json_rpc_request  # noqa: E402
from quipu.tap import (  # noqa: E402
    SessionTap,
    clamp_json_payload,
    format_studio_command,
    main as tap_main,
    normalize_transcript_record,
)


CORE_DIR = ROOT / "core"
CORE_BINARY = CORE_DIR / "zig-out" / "bin" / "quipu"


def ensure_core_built() -> None:
    if os.environ.get("QUIPU_SKIP_ZIG_BUILD") == "1" and CORE_BINARY.exists():
        return
    env = os.environ.copy()
    env["ZIG_GLOBAL_CACHE_DIR"] = "/tmp/quipu-zig-cache"
    subprocess.run(["zig", "build"], cwd=str(CORE_DIR), check=True, env=env)


class FakeMemoryTransport:
    """In-process JSON-RPC mock validating every request against Quipu protocol rules."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.seen_idempotency_keys: set[str] = set()
        self._seq = 1

    def __call__(self, request: dict) -> dict:
        validate_json_rpc_request(request)
        self.calls.append(request)
        method = request["method"]
        params = request.get("params", {})
        idx = self._seq
        self._seq += 1

        if method == "memory.remember":
            idem = params.get("idempotencyKey")
            is_dup = bool(idem and idem in self.seen_idempotency_keys)
            if idem:
                self.seen_idempotency_keys.add(idem)
            return {
                "jsonrpc": "2.0",
                "id": request["id"],
                "result": {
                    "sessionQid": "q_sess_tap1",
                    "turnQid": f"q_turn_{idx}",
                    "messageQids": [f"q_msg_{idx}"],
                    "queuedJobs": [],
                    "status": "duplicate" if is_dup else "stored",
                },
            }

        if method == "memory.sleep.run":
            return {
                "jsonrpc": "2.0",
                "id": request["id"],
                "result": {
                    "status": "completed",
                    "mode": params.get("mode", "auto"),
                    "wavesRun": params.get("waves", 2),
                    "drains": {},
                    "rumination": {},
                    "highlights": [],
                },
            }

        return {"jsonrpc": "2.0", "id": request["id"], "result": {"status": "ok"}}


class TapNormalizationTests(unittest.TestCase):
    def test_claude_code_jsonl_normalization_and_tool_clamping(self):
        ctx: dict = {}

        # Non-conversational snapshot lines are skipped cleanly.
        snap = normalize_transcript_record(
            {"type": "file-history-snapshot", "snapshot": {"trackedFileBackups": {}}},
            file_context=ctx,
            probe_git=False,
        )
        self.assertIsNone(snap)

        # User turn with cwd -> projectId auto-detection.
        user_turn = normalize_transcript_record(
            {
                "type": "user",
                "uuid": "u-1",
                "sessionId": "claude-sess-42",
                "timestamp": "2026-04-08T10:00:00Z",
                "cwd": "/Users/dev/workspace/apollo-api",
                "message": {"role": "user", "content": "Always run uv run pytest before committing."},
            },
            file_context=ctx,
            probe_git=False,
        )
        assert user_turn is not None
        self.assertEqual(user_turn.role, "user")
        self.assertEqual(user_turn.session_id, "claude-sess-42")
        self.assertEqual(user_turn.project_id, "repo:apollo-api")
        self.assertEqual(user_turn.timestamp, "2026-04-08T10:00:00Z")
        self.assertEqual(user_turn.source_format, "claude_code")

        # Assistant turn with thinking (skipped), prose, and tool_use containing a mega-blob.
        huge_patch = "X" * 16_000
        asst_turn = normalize_transcript_record(
            {
                "type": "assistant",
                "uuid": "a-1",
                "sessionId": "claude-sess-42",
                "timestamp": "2026-04-08T10:00:05Z",
                "cwd": "/Users/dev/workspace/apollo-api",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Internal scratchpad should not leak."},
                        {"type": "text", "text": "Applying the test harness patch and running pytest."},
                        {
                            "type": "tool_use",
                            "id": "toolu_bash_1",
                            "name": "Bash",
                            "input": {"command": "uv run pytest", "patchBlob": huge_patch},
                        },
                    ],
                },
            },
            file_context=ctx,
            max_tool_bytes=512,
            probe_git=False,
        )
        assert asst_turn is not None
        self.assertEqual(asst_turn.role, "assistant")
        self.assertNotIn("scratchpad", asst_turn.content)
        self.assertIn("Applying the test harness patch", asst_turn.content)
        self.assertEqual(len(asst_turn.tool_calls), 1)
        tc = asst_turn.tool_calls[0]
        self.assertEqual(tc["toolName"], "Bash")
        self.assertLessEqual(len(tc["inputJson"].encode("utf-8")), 512)
        parsed_input = json.loads(tc["inputJson"])
        self.assertIsInstance(parsed_input, dict)

        # Noisy non-error tool_result mega-blob (e.g. Read file output) is skipped by default.
        noisy_read = normalize_transcript_record(
            {
                "type": "user",
                "uuid": "u-read",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_bash_1",
                            "content": "line\n" * 4000,
                            "is_error": False,
                        }
                    ],
                },
            },
            file_context=ctx,
            probe_git=False,
        )
        self.assertIsNone(noisy_read)

        # Error tool_result is captured and correlated back to "Bash" via tool_use_id!
        err_result = normalize_transcript_record(
            {
                "type": "user",
                "uuid": "u-err",
                "timestamp": "2026-04-08T10:00:08Z",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_bash_1",
                            "content": "FAILED tests/test_auth.py::test_token - ConnectionRefusedError on port 5433",
                            "is_error": True,
                        }
                    ],
                },
            },
            file_context=ctx,
            probe_git=False,
        )
        assert err_result is not None
        self.assertEqual(err_result.role, "tool")
        self.assertEqual(err_result.tool_calls[0]["toolName"], "Bash")
        self.assertEqual(err_result.tool_calls[0]["status"], "error")
        self.assertIn("ConnectionRefusedError", err_result.tool_calls[0]["errorText"])
        self.assertEqual(err_result.observations[0]["type"], "tool_error")

    def test_opencode_openai_and_codex_jsonl_normalization(self):
        ctx: dict = {}
        # OpenCode / OpenAI-style JSONL with epoch ms timestamp and function tool_calls
        turn = normalize_transcript_record(
            {
                "role": "assistant",
                "content": "Checking migration status.",
                "timestamp": 1775642400000,
                "session_id": "oc-99",
                "cwd": "/srv/repos/payments-core",
                "tool_calls": [
                    {
                        "id": "call_sql_1",
                        "type": "function",
                        "function": {"name": "run_sql", "arguments": '{"query":"SELECT version FROM schema_migrations"}'},
                    }
                ],
            },
            file_context=ctx,
            probe_git=False,
        )
        assert turn is not None
        self.assertEqual(turn.role, "assistant")
        self.assertEqual(turn.session_id, "oc-99")
        self.assertEqual(turn.project_id, "repo:payments-core")
        self.assertTrue(turn.timestamp and turn.timestamp.endswith("Z"))
        self.assertEqual(turn.tool_calls[0]["toolName"], "run_sql")
        self.assertEqual(json.loads(turn.tool_calls[0]["inputJson"])["query"], "SELECT version FROM schema_migrations")

        # Codex session_meta + response_item envelope
        codex_ctx: dict = {}
        self.assertIsNone(
            normalize_transcript_record(
                {
                    "timestamp": "2026-04-08T11:00:00Z",
                    "type": "session_meta",
                    "payload": {"id": "codex-run-7", "cwd": "/Users/dev/quipu"},
                },
                file_context=codex_ctx,
                probe_git=False,
            )
        )
        codex_msg = normalize_transcript_record(
            {
                "timestamp": "2026-04-08T11:00:02Z",
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Use LatticeDB local GGUF embeddings."}],
                },
            },
            file_context=codex_ctx,
            probe_git=False,
        )
        assert codex_msg is not None
        self.assertEqual(codex_msg.session_id, "codex-run-7")
        self.assertEqual(codex_msg.project_id, "repo:quipu")
        self.assertEqual(codex_msg.content, "Use LatticeDB local GGUF embeddings.")

    def test_clamp_json_payload_strips_data_uris_and_bounds_bytes(self):
        fake_img = "data:image/png;base64," + ("A" * 4096)
        out = clamp_json_payload({"screenshot": fake_img, "ok": True}, max_bytes=256)
        self.assertLessEqual(len(out.encode("utf-8")), 256)
        parsed = json.loads(out)
        self.assertEqual(parsed["screenshot"], "[data-uri omitted]")


class SessionTapCursorAndSleepTests(unittest.TestCase):
    def test_incremental_byte_cursor_partial_line_safety_and_sleep_triggers(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            db_path = str(tmp / "live.lattice")
            cursor_path = tmp / "live.lattice.tap-cursor.json"
            transcript = tmp / "session-a.jsonl"

            lines = [
                json.dumps(
                    {
                        "type": "user",
                        "uuid": "m1",
                        "sessionId": "s-1",
                        "cwd": "/work/my-service",
                        "timestamp": "2026-04-08T12:00:00Z",
                        "message": {"role": "user", "content": "Turn 1: use Postgres 16."},
                    }
                ),
                json.dumps(
                    {
                        "type": "assistant",
                        "uuid": "m2",
                        "sessionId": "s-1",
                        "cwd": "/work/my-service",
                        "timestamp": "2026-04-08T12:00:05Z",
                        "message": {"role": "assistant", "content": "Noted: targeting Postgres 16."},
                    }
                ),
            ]
            transcript.write_text("\n".join(lines) + "\n", encoding="utf-8")

            transport = FakeMemoryTransport()
            client = Quipu(transport=transport)

            tap = SessionTap(
                client,
                [transcript],
                db_path=db_path,
                sleep_every=3,
                probe_git=False,
            )

            first = tap.poll_once()
            self.assertEqual(first.turns_ingested, 2)
            self.assertEqual(first.sleeps_run, 0)
            self.assertTrue(cursor_path.exists())
            self.assertEqual(
                first.studio_command,
                f"quipu --db {db_path} dashboard --read-only --port 7338",
            )

            # Immediate re-run ingests 0 new turns and makes 0 RPC calls.
            calls_before = len(transport.calls)
            second = tap.poll_once()
            self.assertEqual(second.turns_ingested, 0)
            self.assertEqual(len(transport.calls), calls_before)

            # Append an UNFINISHED partial line (no trailing newline): must wait for newline flush.
            partial = json.dumps(
                {
                    "role": "user",
                    "content": "Turn 3: partial flush test",
                    "session_id": "s-1",
                    "cwd": "/work/my-service",
                }
            )
            with transcript.open("ab") as fh:
                fh.write(partial[:25].encode("utf-8"))

            mid = tap.poll_once()
            self.assertEqual(mid.turns_ingested, 0)

            # Finish the line with its remaining bytes + newline: now turn 3 lands AND triggers --sleep-every 3!
            with transcript.open("ab") as fh:
                fh.write((partial[25:] + "\n").encode("utf-8"))

            # Re-instantiate SessionTap to prove cursor reloads cleanly from disk across `--once` runs.
            tap_reloaded = SessionTap(
                client,
                [transcript],
                db_path=db_path,
                sleep_every=3,
                probe_git=False,
            )
            third = tap_reloaded.poll_once()
            self.assertEqual(third.turns_ingested, 1)
            self.assertEqual(third.sleeps_run, 1)

            remember_calls = [c for c in transport.calls if c["method"] == "memory.remember"]
            sleep_calls = [c for c in transport.calls if c["method"] == "memory.sleep.run"]
            self.assertEqual(len(remember_calls), 3)
            self.assertEqual(len(sleep_calls), 1)
            self.assertEqual(sleep_calls[0]["params"]["scope"], {"projectId": "repo:my-service"})

            # Even if the cursor file is deleted, deterministic idempotencyKey prevents duplicate writes!
            cursor_path.unlink()
            tap_reset = SessionTap(client, [transcript], db_path=db_path, probe_git=False)
            replayed = tap_reset.poll_once()
            self.assertEqual(replayed.turns_ingested, 0)
            self.assertEqual(replayed.duplicates_skipped, 3)

    def test_cli_watch_sleep_on_idle_and_banner(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            db_path = str(tmp / "watch.lattice")
            state_file = str(tmp / "custom-state.json")
            transcript = tmp / "opencode.jsonl"
            transcript.write_text(
                json.dumps(
                    {
                        "role": "user",
                        "content": "Remember that port 7338 runs Quipu Studio.",
                        "session_id": "oc-watch-1",
                        "cwd": "/work/quipu",
                        "timestamp": "2026-04-08T14:00:00Z",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            transport = FakeMemoryTransport()
            client = Quipu(transport=transport)
            buf = io.StringIO()

            rc = tap_main(
                [
                    str(transcript),
                    "--db",
                    db_path,
                    "--state-file",
                    state_file,
                    "--watch",
                    "--poll-interval",
                    "0.05",
                    "--max-polls",
                    "2",
                    "--sleep-on-idle",
                    "--idle-seconds",
                    "0.0",
                ],
                client=client,
                out=buf,
            )
            self.assertEqual(rc, 0)
            output = buf.getvalue()
            self.assertIn(format_studio_command(db_path), output)
            self.assertIn("dashboard --read-only --port 7338", output)
            methods = [c["method"] for c in transport.calls]
            self.assertEqual(methods, ["memory.remember", "memory.sleep.run"])

    @unittest.skipUnless(shutil.which("zig"), "zig is not installed")
    def test_end_to_end_tap_into_live_core_process(self):
        ensure_core_built()

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            db_path = str(tmp / "dogfood.lattice")
            transcript = tmp / "claude-dogfood.jsonl"
            transcript.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "type": "user",
                                "uuid": "df-1",
                                "sessionId": "dogfood-sess-1",
                                "cwd": "/Users/dev/dogfood-repo",
                                "timestamp": "2026-04-08T16:00:00Z",
                                "message": {
                                    "role": "user",
                                    "content": "For this repo, use pnpm and run just test before committing.",
                                },
                            }
                        ),
                        json.dumps(
                            {
                                "type": "assistant",
                                "uuid": "df-2",
                                "sessionId": "dogfood-sess-1",
                                "cwd": "/Users/dev/dogfood-repo",
                                "timestamp": "2026-04-08T16:00:04Z",
                                "message": {
                                    "role": "assistant",
                                    "content": [
                                        {"type": "text", "text": "Running just test now."},
                                        {
                                            "type": "tool_use",
                                            "id": "toolu_df_1",
                                            "name": "Bash",
                                            "input": {"command": "just test"},
                                        },
                                    ],
                                },
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            with Quipu.stdio([str(CORE_BINARY), "--db", db_path, "--llm-provider", "none", "serve-stdio"]) as client:
                out = io.StringIO()
                rc = tap_main(
                    [
                        str(transcript),
                        "--db",
                        db_path,
                        "--once",
                        "--sleep-every",
                        "2",
                        "--sleep-mode",
                        "deterministic",
                    ],
                    client=client,
                    out=out,
                )
                self.assertEqual(rc, 0)
                self.assertIn("dashboard --read-only --port 7338", out.getvalue())

                retrieved = client.retrieve(
                    query="What package manager and test command should I use?",
                    scope={"projectId": "repo:dogfood-repo"},
                    session_id="dogfood-sess-2",
                )
                self.assertIn("pnpm", retrieved["prompt"])
                verified = client.verify(leaks=True)
                self.assertEqual(verified["status"], "ok")


if __name__ == "__main__":
    unittest.main()
