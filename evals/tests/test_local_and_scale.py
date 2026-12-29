from __future__ import annotations

import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from typing import Any
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "evals" / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "evals" / "src"))

from quipu_evals.emergent import cli as emergent_cli  # noqa: E402
from quipu_evals.emergent.runner import (  # noqa: E402
    BASELINE_FLAT_HYBRID_RAG,
    BASELINE_FULL_CONTEXT,
    BASELINE_QUIPU_ARCHIVAL,
    BASELINE_QUIPU_COGNITIVE,
    BASELINE_SLIDING_WINDOW,
    build_checkpoint_suffix,
    format_emergent_leaderboard,
    resolve_effective_embedding_provider,
    resolve_explicit_local_embedding_model,
    run_emergent_benchmark,
)
from quipu_evals.plasticity import cli as plasticity_cli  # noqa: E402
from quipu_evals.plasticity.runner import (  # noqa: E402
    ARM_FLAT_HYBRID_RAG,
    ARM_FULL_CONTEXT,
    ARM_QUIPU_BAYESIAN_SYNAPTIC,
    ARM_QUIPU_STATIC_NO_PLASTICITY,
    format_plasticity_leaderboard,
    run_plasticity_benchmark,
)
from quipu_evals.provider_clients import ProviderError  # noqa: E402


_FAKE_QUIPU_SCRIPT = """#!/usr/bin/env python3
import json
from pathlib import Path
import sys

argv = sys.argv[1:]
log_path = Path(sys.argv[0]).with_suffix(".invocations.jsonl")

db_path = None
for idx, tok in enumerate(argv):
    if tok == "--db" and idx + 1 < len(argv):
        db_path = Path(argv[idx + 1])

if db_path is not None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if not db_path.exists():
        # Write >64KB payload so legacy size checks and checkpoint copy checks see a realistic file
        db_path.write_bytes(b"LTDB_FAKE_GGUF_STORE\\n" + (b"0" * 70000))

state_path = Path(str(db_path) + ".fake_state.json") if db_path is not None else None
if state_path is not None and state_path.exists():
    state = json.loads(state_path.read_text(encoding="utf-8"))
else:
    state = {"messages": [], "pending_extract": 0, "pending_consolidate": 0, "synapses": 0}


def save_state() -> None:
    if state_path is not None:
        state_path.write_text(json.dumps(state), encoding="utf-8")


def append_log(record: dict) -> None:
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\\n")


append_log({"event": "startup", "argv": argv})

for raw_line in sys.stdin:
    raw_line = raw_line.strip()
    if not raw_line:
        continue
    req = json.loads(raw_line)
    req_id = req.get("id")
    method = req.get("method")
    params = req.get("params") or {}
    append_log({"event": "rpc", "method": method, "params": params, "db": str(db_path)})

    if method == "memory.remember":
        msgs = params.get("messages") or []
        for m in msgs:
            state["messages"].append(m.get("content", ""))
        if params.get("extract", True):
            state["pending_extract"] += 1
            state["pending_consolidate"] += 1
        if state.get("logged_retrieval"):
            state["synapses"] = state.get("synapses", 0) + 1
        save_state()
        res = {
            "sessionQid": "q_ses_1",
            "turnQid": "q_turn_1",
            "messageQids": ["q_msg_1"],
            "queuedJobs": [],
            "status": "stored",
        }
    elif method in ("memory.extract.run", "memory.consolidate.run"):
        key = "pending_extract" if method == "memory.extract.run" else "pending_consolidate"
        limit = int(params.get("limit", 100000))
        pending = int(state.get(key, 0))
        leased = min(limit, pending)
        state[key] = pending - leased
        save_state()
        res = {"leasedCount": leased, "succeededCount": leased, "failedCount": 0}
    elif method in ("memory.entityResolve.run", "memory.summaries.run", "memory.patterns.run"):
        res = {"leasedCount": 1, "succeededCount": 1, "failedCount": 0}
    elif method == "memory.sleep.run":
        res = {
            "status": "completed",
            "mode": params.get("mode", "auto"),
            "wavesRun": params.get("waves", 2),
            "drains": {"extractions": 0},
            "rumination": {"contradictionsOpened": 1, "rulesWritten": 1},
        }
    elif method == "memory.retrieve":
        opts = params.get("options") or {}
        if opts.get("logRetrieval"):
            state["logged_retrieval"] = True
            save_state()
        sample = "\\n".join(state["messages"][-4:]) if state["messages"] else "[ses_0001] sample memory"
        res = {"prompt": f"<memory>\\n<sessions>\\n{sample}\\n</sessions>\\n</memory>", "context": {}}
    elif method == "memory.dashboard.snapshot":
        res = {"edgeTypeCounts": [{"edgeType": "SYNAPSE", "count": int(state.get("synapses", 0))}]}
    else:
        res = {"status": "ok"}

    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": res}) + "\\n")
    sys.stdout.flush()
"""


def _make_fake_quipu_binary(tmp_dir: Path) -> tuple[Path, Path]:
    script_path = tmp_dir / "fake_quipu.py"
    script_path.write_text(_FAKE_QUIPU_SCRIPT, encoding="utf-8")
    script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    log_path = script_path.with_suffix(".invocations.jsonl")
    return script_path, log_path


def _read_invocations(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.exists():
        return []
    return [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class _FakeChatOnlyLlmClient:
    """Mock LlmClient that forbids `/embeddings` calls to prove zero-API local embedding isolation."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.init_kwargs = kwargs
        self.cache_stats = {"embedHits": 0, "embedMisses": 0, "chatHits": 0, "chatMisses": 0}
        self.chat_calls = 0

    def embed_texts(self, texts: Any) -> list[list[float]]:
        raise AssertionError("embed_texts must NEVER be called when embedding_provider is local or hash!")

    def chat_completion(self, system: str, user: str, *args: Any, **kwargs: Any) -> str:
        self.chat_calls += 1
        return json.dumps(
            {
                "answer": "You've never explicitly stated a favorite color, but oxblood and #8E1B24 point to crimson red.",
                "epistemic_status": "inferred_from_patterns",
                "confidence": 0.78,
                "cited_evidence": ["ses_0001"],
                "excluded_confounders": [],
            }
        )


class TestLocalGgufAndScaleHarness(unittest.TestCase):
    def test_helper_resolution_and_checkpoint_suffix_isolation(self) -> None:
        # Untouched OpenAI default is omitted when embedding_provider == "local"
        self.assertIsNone(resolve_explicit_local_embedding_model("openai/text-embedding-3-small"))
        self.assertIsNone(resolve_explicit_local_embedding_model("text-embedding-3-small"))
        self.assertIsNone(resolve_explicit_local_embedding_model("default"))
        self.assertEqual(resolve_explicit_local_embedding_model("minilm"), "minilm")
        self.assertEqual(resolve_explicit_local_embedding_model("/models/custom-768.gguf"), "/models/custom-768.gguf")

        # Offline CI falls back from hosted openrouter -> hash, but preserves explicit local!
        self.assertEqual(resolve_effective_embedding_provider("openrouter", offline_ci_mode=True), "hash")
        self.assertEqual(resolve_effective_embedding_provider("local", offline_ci_mode=True), "local")
        self.assertEqual(resolve_effective_embedding_provider("local", offline_ci_mode=False), "local")

        # Checkpoint suffixes isolate 1536-d OpenAI, 384-d bge-small, custom GGUF, and hash stores
        self.assertEqual(build_checkpoint_suffix("openrouter", None, offline_ci_mode=False), "")
        self.assertEqual(build_checkpoint_suffix("local", None, offline_ci_mode=False), "_localgguf")
        self.assertEqual(build_checkpoint_suffix("local", "bge-small", offline_ci_mode=False), "_localgguf")
        self.assertEqual(build_checkpoint_suffix("local", "minilm", offline_ci_mode=False), "_localgguf_minilm")
        self.assertEqual(
            build_checkpoint_suffix("local", None, offline_ci_mode=False, skip_extract=True),
            "_localgguf_noextract",
        )

    def test_emergent_cli_local_gguf_and_reranker_flags_and_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_bin, log_path = _make_fake_quipu_binary(tmp_path)
            db_dir = tmp_path / "ckpts"
            out_json = tmp_path / "report.json"

            with patch("quipu_evals.emergent.runner.LlmClient", _FakeChatOnlyLlmClient), patch(
                "sys.stdout", new_callable=io.StringIO
            ) as stdout_buf:
                rc = emergent_cli.main(
                    [
                        "--scale",
                        "S1",
                        "--sessions",
                        "12",
                        "--confounders",
                        "1",
                        "--embedding-provider",
                        "local",
                        "--reranker",
                        "local",
                        "--reranker-model",
                        "ms-marco-minilm",
                        "--concurrency",
                        "20",
                        "--baselines",
                        f"{BASELINE_FLAT_HYBRID_RAG},{BASELINE_QUIPU_ARCHIVAL},{BASELINE_QUIPU_COGNITIVE}",
                        "--quipu-binary",
                        str(fake_bin),
                        "--db-dir",
                        str(db_dir),
                        "--output",
                        str(out_json),
                        "--no-progress",
                    ]
                )

            self.assertEqual(rc, 0)
            rendered = stdout_buf.getvalue()
            self.assertIn("Emb=local:bge-small", rendered)
            self.assertIn("Rerank=local:ms-marco-minilm", rendered)
            self.assertIn("B1: Flat Hybrid RAG (BM25+Local GGUF)", rendered)

            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(report["embeddingProvider"], "local")
            self.assertEqual(report["embeddingModel"], "bge-small")
            self.assertEqual(report["reranker"], "local")
            self.assertEqual(report["rerankerModel"], "ms-marco-minilm")

            # Verify distinct _localgguf.lattice checkpoints were created for B1, B2, and B3
            ckpt_names = sorted(p.name for p in db_dir.glob("*.lattice"))
            self.assertEqual(
                ckpt_names,
                [
                    "emergent_s1_custom_s42_b1_flat_rag_localgguf.lattice",
                    "emergent_s1_custom_s42_b2_archival_localgguf.lattice",
                    "emergent_s1_custom_s42_b3_cognitive_localgguf.lattice",
                ],
            )

            records = _read_invocations(log_path)
            startups = [r["argv"] for r in records if r["event"] == "startup"]
            self.assertGreaterEqual(len(startups), 3)
            for argv in startups:
                self.assertIn("--embedding-provider", argv)
                ep_idx = argv.index("--embedding-provider")
                self.assertEqual(argv[ep_idx + 1], "local")
                # Must omit untouched OpenAI default model & omit --vector-dimensions!
                self.assertNotIn("openai/text-embedding-3-small", argv)
                self.assertNotIn("--embedding-model", argv)
                self.assertNotIn("--vector-dimensions", argv)

            # B1 raw-only store disables LLM/entity/rerank; B2/B3 enable --reranker-url local
            b1_startups = [a for a in startups if any("b1_flat_rag_localgguf" in tok for tok in a)]
            b2_startups = [a for a in startups if any("b2_archival_localgguf" in tok for tok in a)]
            self.assertTrue(b1_startups)
            self.assertTrue(b2_startups)
            self.assertNotIn("--reranker-url", b1_startups[0])
            self.assertIn("--reranker-url", b2_startups[0])
            self.assertEqual(b2_startups[0][b2_startups[0].index("--reranker-url") + 1], "local")
            self.assertIn("--reranker-model", b2_startups[0])
            self.assertEqual(b2_startups[0][b2_startups[0].index("--reranker-model") + 1], "ms-marco-minilm")

            # Check memory.retrieve options: B1 sets rerank=False & needs=["raw"], B2/B3 set rerank=True
            retrieves = [r for r in records if r["event"] == "rpc" and r["method"] == "memory.retrieve"]
            b1_retrieves = [r for r in retrieves if "b1_flat_rag_localgguf" in r["db"]]
            b2_retrieves = [r for r in retrieves if "b2_archival_localgguf" in r["db"]]
            self.assertTrue(b1_retrieves)
            self.assertTrue(b2_retrieves)
            self.assertEqual(b1_retrieves[0]["params"].get("needs"), ["raw"])
            self.assertFalse(b1_retrieves[0]["params"]["options"]["rerank"])
            self.assertFalse(b1_retrieves[0]["params"]["options"]["facts"])
            self.assertTrue(b2_retrieves[0]["params"]["options"]["rerank"])

            # Check high-concurrency wave parameter forwarded to memory.extract.run
            extract_calls = [r for r in records if r["event"] == "rpc" and r["method"] == "memory.extract.run"]
            self.assertTrue(extract_calls)
            self.assertEqual(extract_calls[0]["params"]["concurrency"], 20)

    def test_explicit_local_gguf_model_and_crash_safe_checkpoint_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_bin, log_path = _make_fake_quipu_binary(tmp_path)
            db_dir = tmp_path / "ckpts"
            db_dir.mkdir(parents=True, exist_ok=True)

            # Simulate an interrupted/crashed previous run with a stale .in_progress marker
            crashed_b3 = db_dir / "emergent_s1_s42_b3_cognitive_localgguf_minilm.lattice"
            crashed_b3.write_bytes(b"PARTIAL_CORRUPT_CHECKPOINT" + (b"x" * 80000))
            Path(str(crashed_b3) + ".in_progress").write_text("ingesting\n", encoding="utf-8")

            with patch("quipu_evals.emergent.runner.LlmClient", _FakeChatOnlyLlmClient):
                rep1 = run_emergent_benchmark(
                    scale="S1",
                    seed=42,
                    baselines=[BASELINE_QUIPU_COGNITIVE],
                    embedding_provider="local",
                    embedding_model="minilm",
                    quipu_binary=fake_bin,
                    db_dir=db_dir,
                    probe_filter=["abd_01_favorite_color"],
                    concurrency=4,  # wave_limit = 64 -> drains 57 sessions cleanly
                )
                # Partial checkpoint must have been discarded and re-ingested cleanly!
                b3_stats_1 = rep1["baselines"][BASELINE_QUIPU_COGNITIVE]["ingestStats"]
                self.assertFalse(b3_stats_1["seededFromCheckpoint"])
                self.assertFalse(Path(str(crashed_b3) + ".in_progress").exists())
                self.assertTrue(Path(str(crashed_b3) + ".meta.json").is_file())

                # Verify explicit --embedding-model minilm was passed
                startups = [r["argv"] for r in _read_invocations(log_path) if r["event"] == "startup"]
                self.assertIn("--embedding-model", startups[-1])
                self.assertEqual(startups[-1][startups[-1].index("--embedding-model") + 1], "minilm")

                # Second run against completed B3 checkpoint skips BOTH remember AND sleep!
                log_path.unlink()
                rep2 = run_emergent_benchmark(
                    scale="S1",
                    seed=42,
                    baselines=[BASELINE_QUIPU_COGNITIVE],
                    embedding_provider="local",
                    embedding_model="minilm",
                    quipu_binary=fake_bin,
                    db_dir=db_dir,
                    probe_filter=["abd_01_favorite_color"],
                )
                b3_stats_2 = rep2["baselines"][BASELINE_QUIPU_COGNITIVE]["ingestStats"]
                self.assertTrue(b3_stats_2["seededFromCheckpoint"])
                self.assertTrue(b3_stats_2.get("sleepReusedFromCheckpoint"))
                second_rpcs = [r["method"] for r in _read_invocations(log_path) if r["event"] == "rpc"]
                self.assertNotIn("memory.remember", second_rpcs)
                self.assertNotIn("memory.sleep.run", second_rpcs)

                # Multi-wave drain verification at S2 (300 sessions, concurrency=6 -> wave_limit=64 -> 5 waves)
                rep_waves = run_emergent_benchmark(
                    scale="S2",
                    seed=42,
                    baselines=[BASELINE_QUIPU_ARCHIVAL],
                    embedding_provider="local",
                    quipu_binary=fake_bin,
                    probe_filter=["abd_01_favorite_color"],
                    concurrency=6,
                )
                drains = rep_waves["baselines"][BASELINE_QUIPU_ARCHIVAL]["ingestStats"]["corePipelineDrains"]
                self.assertEqual(drains["extract"]["succeeded"], 300)
                self.assertEqual(drains["extract"]["waves"], 5)
                self.assertEqual(drains["consolidate"]["succeeded"], 300)
                self.assertEqual(drains["consolidate"]["waves"], 5)

    def test_b4_full_context_s3_http_400_overflow_and_truncation_modes(self) -> None:
        # 1. Default strict ceiling at S3 (~299K tokens > 160K ceiling): upfront context_overflow
        rep_strict = run_emergent_benchmark(
            scale="S3",
            seed=42,
            baselines=[BASELINE_FULL_CONTEXT],
            offline_ci_mode=True,
            probe_filter=["abd_01_favorite_color", "apo_01_favorite_sports_team"],
        )
        b4_strict = rep_strict["baselines"][BASELINE_FULL_CONTEXT]
        self.assertEqual(b4_strict["status"], "context_overflow")
        self.assertEqual(b4_strict["contextOverflowCount"], 2)
        self.assertFalse(b4_strict["truncated"])
        self.assertIn("OVFL", format_emergent_leaderboard(rep_strict))

        # 2. Live HTTP 400 context-length error from a 200K model (e.g. claude-haiku-4.5) in strict mode:
        #    must NEVER crash the benchmark run; B0 completes while B4 records context_overflow!
        class _Http400OverflowOnLargePromptClient(_FakeChatOnlyLlmClient):
            def chat_completion(self, system: str, user: str, *args: Any, **kwargs: Any) -> str:
                if len(user) > 200_000:
                    raise ProviderError(
                        "openrouter request failed with HTTP 400: "
                        '{"error":{"message":"This endpoint\'s maximum context length is 200000 tokens. '
                        'However, you requested about 299414 tokens."}}'
                    )
                return super().chat_completion(system, user, *args, **kwargs)

        with patch("quipu_evals.emergent.runner.LlmClient", _Http400OverflowOnLargePromptClient):
            rep_http400 = run_emergent_benchmark(
                scale="S3",
                seed=42,
                baselines=[BASELINE_SLIDING_WINDOW, BASELINE_FULL_CONTEXT],
                full_context_max_tokens=400000,  # Let S3 reach live LLM call to trigger HTTP 400
                full_context_overflow="strict",
                probe_filter=["abd_01_favorite_color", "apo_01_favorite_sports_team"],
                max_workers=2,
            )

        self.assertEqual(rep_http400["baselines"][BASELINE_SLIDING_WINDOW]["status"], "completed")
        b4_http400 = rep_http400["baselines"][BASELINE_FULL_CONTEXT]
        self.assertEqual(b4_http400["status"], "context_overflow")
        self.assertEqual(b4_http400["contextOverflowCount"], 2)
        self.assertFalse(b4_http400["truncated"])
        self.assertEqual(b4_http400["failureTaxonomy"], {"context_overflow": 2})

        # 3. Middle-truncation fallback mode: handles HTTP 400 by dynamically shrinking archive,
        #    completing without crash while honestly recording truncated=True & contextOverflowCount!
        with patch("quipu_evals.emergent.runner.LlmClient", _Http400OverflowOnLargePromptClient):
            rep_trunc = run_emergent_benchmark(
                scale="S3",
                seed=42,
                baselines=[BASELINE_FULL_CONTEXT],
                full_context_max_tokens=180000,
                full_context_overflow="truncate_middle",
                probe_filter=["abd_01_favorite_color", "apo_01_favorite_sports_team"],
                max_workers=1,
            )

        b4_trunc = rep_trunc["baselines"][BASELINE_FULL_CONTEXT]
        self.assertEqual(b4_trunc["status"], "completed")
        self.assertTrue(b4_trunc["truncated"])
        self.assertEqual(b4_trunc["contextOverflowCount"], 2)
        rendered_trunc = format_emergent_leaderboard(rep_trunc)
        self.assertIn("[TRUNC]", rendered_trunc)
        self.assertIn("truncated=True", rendered_trunc)

    def test_plasticity_cli_local_gguf_and_reranker_and_overflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_bin, log_path = _make_fake_quipu_binary(tmp_path)
            db_dir = tmp_path / "plast_ckpts"
            out_json = tmp_path / "plast_report.json"

            with patch("quipu_evals.plasticity.runner.LlmClient", _FakeChatOnlyLlmClient), patch(
                "sys.stdout", new_callable=io.StringIO
            ) as stdout_buf:
                rc = plasticity_cli.main(
                    [
                        "--scale",
                        "P1",
                        "--haystack",
                        "8",
                        "--interference",
                        "4",
                        "--embedding-provider",
                        "local",
                        "--reranker",
                        "local",
                        "--arms",
                        f"{ARM_FLAT_HYBRID_RAG},{ARM_QUIPU_STATIC_NO_PLASTICITY},{ARM_QUIPU_BAYESIAN_SYNAPTIC}",
                        "--quipu-binary",
                        str(fake_bin),
                        "--db-dir",
                        str(db_dir),
                        "--output",
                        str(out_json),
                    ]
                )

            self.assertEqual(rc, 0)
            table = stdout_buf.getvalue()
            self.assertIn("Emb=local:bge-small", table)
            self.assertIn("Rerank=local:ms-marco-minilm", table)
            self.assertIn("P0: Flat Hybrid RAG (Static BM25 + Local GGUF)", table)

            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(report["embeddingProvider"], "local")
            self.assertEqual(report["embeddingModel"], "bge-small")
            self.assertEqual(report["reranker"], "local")
            self.assertEqual(report["arms"][ARM_FLAT_HYBRID_RAG]["synapseEdgesLearned"], 0)
            self.assertGreater(report["arms"][ARM_QUIPU_BAYESIAN_SYNAPTIC]["synapseEdgesLearned"], 0)

            ckpt_names = sorted(p.name for p in db_dir.glob("*.lattice"))
            self.assertEqual(
                ckpt_names,
                [
                    "plast_p1_custom_s42_live_p0_raw_seed_localgguf.lattice",
                    "plast_p1_custom_s42_live_phase0_seed_localgguf.lattice",
                ],
            )

            records = _read_invocations(log_path)
            startups = [r["argv"] for r in records if r["event"] == "startup"]
            for argv in startups:
                self.assertIn("--embedding-provider", argv)
                self.assertEqual(argv[argv.index("--embedding-provider") + 1], "local")
                self.assertNotIn("openai/text-embedding-3-small", argv)
                self.assertNotIn("--vector-dimensions", argv)

            # Verify P3_full_context_ceiling overflow handling does not crash plasticity benchmark
            class _PlasticityHttp400Client(_FakeChatOnlyLlmClient):
                def chat_completion(self, system: str, user: str, *args: Any, **kwargs: Any) -> str:
                    raise ProviderError("openrouter request failed with HTTP 400: maximum context length exceeded")

            with patch("quipu_evals.plasticity.runner.LlmClient", _PlasticityHttp400Client):
                rep_ov = run_plasticity_benchmark(
                    scale="P1",
                    seed=42,
                    arms=[ARM_FULL_CONTEXT],
                    embedding_provider="hash",
                )
            self.assertEqual(rep_ov["arms"][ARM_FULL_CONTEXT]["status"], "context_overflow")
            self.assertIn("OVFL", format_plasticity_leaderboard(rep_ov))


if __name__ == "__main__":
    unittest.main()
