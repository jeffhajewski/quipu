from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import re
import threading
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


def _mock_attribution_reply(user_prompt: str) -> dict[str, object]:
    """Test-only mock LLM fixture for HTTP wire-protocol verification in offline CI."""
    cands: list[tuple[str, str]] = []
    for line in user_prompt.splitlines():
        m = re.match(r"^- \[(q_[a-z0-9_]+)\](?: \(cited\))? (.*)$", line.strip())
        if m:
            cands.append((m.group(1), m.group(2)))
    reply_and_after = user_prompt.split("Assistant Answer:\n", 1)[-1]
    asst_reply, _, next_turn_section = reply_and_after.partition("User Next Turn")
    next_turn_raw = next_turn_section.split(":\n", 1)[-1]
    next_turn_raw = re.sub(r"^\[[^\]]+\]\s*", "", next_turn_raw.strip())
    asst_lower = asst_reply.lower()
    next_turn = next_turn_raw.lower()
    orig_q = user_prompt.split("Retrieved Candidates:", 1)[0].split("Original Question:\n", 1)[-1].lower()

    if any(k in next_turn for k in ("unrelated", "switching gears", "separate question", "pause that", "different topic")):
        return {
            "outcome": "neutral_topic_shift",
            "confirmedQids": [],
            "rejectedQids": [],
            "anchorQids": [],
            "nudgeSearchQuery": "",
        }
    if any(k in next_turn for k in ("drop ", "ignore ", "exclude ", "wasn't", "stick to")):
        piv_parts = re.split(r"stick to|keep our|use our|go with", next_turn, maxsplit=1)
        rej_clause = piv_parts[0]
        aff_clause = piv_parts[1] if len(piv_parts) > 1 else ""
        q_toks = set(re.findall(r"[a-z0-9#_-]{3,}", orig_q))
        rej_toks = set(re.findall(r"[a-z0-9#_-]{3,}", rej_clause)) - q_toks
        aff_toks = set(re.findall(r"[a-z0-9#_-]{3,}", aff_clause))
        rejected = []
        confirmed = []
        for qid, text in cands:
            tset = set(re.findall(r"[a-z0-9#_-]{3,}", text.lower()))
            if len(tset & rej_toks) > len(tset & aff_toks) and (tset & rej_toks):
                rejected.append(qid)
            elif tset & aff_toks:
                confirmed.append(qid)
        if not confirmed and cands:
            confirmed.append(cands[0][0])
        if rejected:
            return {
                "outcome": "selective_correction",
                "confirmedQids": confirmed[:3],
                "rejectedQids": rejected[:4],
                "anchorQids": [],
                "nudgeSearchQuery": "",
            }
    if any(k in next_turn for k in ("hold on", "wait", "careful", "cross-check", "check our", "remember our", "didn't we")):
        stop = {
            "hold", "wait", "careful", "cross", "check", "cross-check", "remember",
            "earlier", "before", "finalizing", "note", "our", "that", "about",
        }
        q_words = set(re.findall(r"[a-z0-9_-]{4,}", orig_q))
        novel = [w for w in re.findall(r"[a-z0-9_-]{4,}", next_turn) if w not in q_words and w not in stop]
        anchors = [
            qid
            for qid, text in cands
            if len(set(re.findall(r"[a-z0-9_-]{4,}", text.lower())) & q_words) >= 2
        ]
        return {
            "outcome": "missing_context_nudge",
            "confirmedQids": [],
            "rejectedQids": [],
            "anchorQids": (anchors or [q for q, _ in cands])[:3],
            "nudgeSearchQuery": " ".join(novel[:8]),
        }
    reply_ids = set(re.findall(r"`([^`]+)`", asst_lower))
    confirmed_adopted = [
        qid
        for qid, text in cands
        if any(rid in text.lower() for rid in reply_ids)
    ]
    return {
        "outcome": "adopted",
        "confirmedQids": (confirmed_adopted or [q for q, _ in cands])[:4],
        "rejectedQids": [],
        "anchorQids": [],
        "nudgeSearchQuery": "",
    }


class _MockLlmServer:
    def __init__(self) -> None:
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:  # noqa: ARG002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                msgs = body.get("messages", [])
                sys_p = msgs[0].get("content", "") if msgs else ""
                usr_p = msgs[-1].get("content", "") if msgs else ""
                if "extract implicit reward signal" in usr_p or "Bayesian memory graph" in sys_p:
                    payload = json.dumps(_mock_attribution_reply(usr_p))
                elif "assertions" in sys_p:
                    payload = json.dumps({"assertions": []})
                else:
                    payload = json.dumps({"answer": "Mock reply.", "answerable": True, "supportQids": [], "confidence": 0.8})
                resp = json.dumps({"choices": [{"message": {"role": "assistant", "content": payload}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}/v1/chat/completions"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_MockLlmServer":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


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
        with _MockLlmServer() as mock_llm:
            report = run_plasticity_benchmark(
                scale="P1",
                seed=42,
                arms=[ARM_FLAT_HYBRID_RAG, ARM_QUIPU_STATIC_NO_PLASTICITY, ARM_QUIPU_BAYESIAN_SYNAPTIC],
                provider="custom",
                answer_model="mock-attribution-v1",
                llm_base_url=mock_llm.url,
                llm_api_key="test-key",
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
