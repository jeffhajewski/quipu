from __future__ import annotations

import json
import os
import shutil
import socket
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "sdk" / "python" / "src"))

from quipu import (  # noqa: E402
    Quipu,
    QuipuLaunchOptions,
    QuipuProtocolError,
    SUPPORTED_METHODS,
    build_dashboard_command,
    build_local_command,
    validate_json_rpc_request,
    validate_json_rpc_response,
    validate_rpc_params,
)


FIXTURE_DIR = ROOT / "protocol" / "conformance"
SCHEMA_DIR = ROOT / "protocol" / "schemas"
CORE_DIR = ROOT / "core"
CORE_BINARY = CORE_DIR / "zig-out" / "bin" / "quipu"


def ensure_core_built() -> None:
    if os.environ.get("QUIPU_SKIP_ZIG_BUILD") == "1" and CORE_BINARY.exists():
        return
    env = os.environ.copy()
    env["ZIG_GLOBAL_CACHE_DIR"] = "/tmp/quipu-zig-cache"
    subprocess.run(["zig", "build"], cwd=str(CORE_DIR), check=True, env=env)


def load_fixtures():
    return [
        json.loads(path.read_text())
        for path in sorted(FIXTURE_DIR.glob("*.json"))
        if path.name != "README.md"
    ]


class ProtocolFixtureTests(unittest.TestCase):
    def test_protocol_schemas_define_public_methods(self):
        for path in sorted(SCHEMA_DIR.glob("*.json")):
            with self.subTest(schema=path.name):
                json.loads(path.read_text())

        methods_schema = json.loads((SCHEMA_DIR / "methods.schema.json").read_text())
        defs = methods_schema["$defs"]
        expected_defs = {
            "systemHealthParams",
            "systemHealthResult",
            "memoryRememberParams",
            "memoryRememberResult",
            "memoryRetrieveParams",
            "memoryRetrieveResult",
            "memoryAnswerParams",
            "memoryAnswerResult",
            "memorySearchParams",
            "memorySearchResult",
            "memoryInspectParams",
            "memoryInspectResult",
            "memoryForgetParams",
            "memoryForgetResult",
            "memoryFeedbackParams",
            "memoryFeedbackResult",
            "memoryCoreGetParams",
            "memoryCoreGetResult",
            "memoryCoreUpdateParams",
            "memoryCoreUpdateResult",
            "memoryCoreConsolidateParams",
            "memoryCoreConsolidateResult",
        }
        self.assertTrue(expected_defs.issubset(defs))
        rpc_schema = json.loads((SCHEMA_DIR / "json-rpc.schema.json").read_text())
        self.assertIn("memory.core.consolidate", rpc_schema["$defs"]["method"]["enum"])
        self.assertIn("answerTrace", defs)
        self.assertIn("answerTrace", defs["memoryAnswerResult"]["properties"])
        self.assertIn("supportValid", defs["answerTrace"]["properties"])
        self.assertIn("supportValid", defs["answerTrace"]["required"])
        self.assertNotIn("evidenceGate", defs["answerTrace"]["properties"])
        self.assertEqual(defs["memoryAnswerResult"]["properties"]["prompt"]["type"], ["string", "null"])
        self.assertIn("slotKey", defs["memoryItem"]["properties"])
        self.assertIn("abstainIfWeak", defs["memoryAnswerParams"]["properties"]["options"]["properties"])
        answer_options = defs["memoryAnswerParams"]["properties"]["options"]["properties"]
        retrieve_options = defs["memoryRetrieveParams"]["properties"]["options"]["properties"]
        self.assertEqual(answer_options["readerReasoning"]["type"], "boolean")
        self.assertEqual(answer_options["temporalHints"]["type"], "boolean")
        self.assertEqual(retrieve_options["temporalHints"]["type"], "boolean")
        self.assertNotIn("readerReasoning", retrieve_options)
        trace = defs["answerTrace"]
        self.assertEqual(trace["properties"]["readerMode"]["enum"], ["none", "direct", "reasoning"])
        self.assertEqual(trace["properties"]["reasoning"]["type"], ["string", "null"])
        self.assertEqual(trace["properties"]["timeReferences"]["type"], ["string", "null"])
        self.assertEqual(trace["properties"]["temporalHints"]["type"], "boolean")
        for optional in ("readerMode", "temporalHints", "timeReferences", "reasoning"):
            self.assertNotIn(optional, trace["required"])

    def test_fixtures_cover_public_methods(self):
        success_methods = {
            fixture["request"]["method"]
            for fixture in load_fixtures()
            if "result" in fixture["response"]
        }
        self.assertTrue(success_methods.issubset(SUPPORTED_METHODS))
        exempt_methods = {
            "system.verify",
            "memory.core.consolidate",
            "memory.sleep.run",
            "memory.metathink.run",
            "memory.world.sync",
            "memory.aggregate",
            "memory.cartridge.export",
            "memory.cartridge.list",
            "memory.preflight",
            "memory.zoom",
            "memory.branch.create",
            "memory.branch.list",
            "memory.branch.diff",
            "memory.branch.merge",
            "memory.branch.abort",
        }
        self.assertTrue((SUPPORTED_METHODS - exempt_methods).issubset(success_methods))

    def test_core_consolidate_schema_and_validation(self):
        defs = json.loads((SCHEMA_DIR / "methods.schema.json").read_text())["$defs"]
        params_schema = defs["memoryCoreConsolidateParams"]
        result_schema = defs["memoryCoreConsolidateResult"]
        self.assertEqual(params_schema["properties"]["limit"]["minimum"], 1)
        self.assertEqual(params_schema["properties"]["blockKey"]["minLength"], 1)
        self.assertEqual(
            result_schema["required"],
            ["blockQid", "blockKey", "status", "sourceCount"],
        )
        self.assertEqual(result_schema["properties"]["status"]["enum"], ["stored", "updated"])

        validate_rpc_params("memory.core.consolidate", {})
        validate_rpc_params(
            "memory.core.consolidate",
            {"scope": {"projectId": "repo:test"}, "blockKey": "project_summary", "limit": 25},
        )
        for bad_params in (
            {"limit": 0},
            {"limit": -5},
            {"limit": True},
            {"limit": 2.5},
            {"blockKey": ""},
            {"scope": "repo:test"},
            {"extra": True},
        ):
            with self.subTest(bad_params=bad_params):
                with self.assertRaises(QuipuProtocolError):
                    validate_rpc_params("memory.core.consolidate", bad_params)

    def test_success_fixtures_validate(self):
        for fixture in load_fixtures():
            with self.subTest(fixture=fixture["name"]):
                validate_json_rpc_response(fixture["response"])
                if "result" in fixture["response"]:
                    validate_json_rpc_request(fixture["request"])
                    validate_rpc_params(fixture["request"]["method"], fixture["request"]["params"])

    def test_memory_answer_fixture_includes_optional_answer_trace(self):
        fixture = json.loads((FIXTURE_DIR / "memory.answer.success.json").read_text())
        result = fixture["response"]["result"]

        self.assertIn("answerTrace", result)
        self.assertEqual(result["answerTrace"]["strategy"], "deterministic_fallback")
        self.assertTrue(result["answerTrace"]["supportValid"])
        self.assertEqual(result["answerTrace"]["validation"]["status"], "accepted")
        self.assertTrue(result["prompt"].startswith("<memory>"))

    def test_rerank_options_are_validated(self):
        methods_schema = json.loads((SCHEMA_DIR / "methods.schema.json").read_text())
        defs = methods_schema["$defs"]
        for method in ("memoryRetrieveParams", "memoryAnswerParams"):
            options = defs[method]["properties"]["options"]["properties"]
            self.assertEqual(options["rerank"]["type"], "boolean")
            self.assertEqual(options["rerankCandidates"]["minimum"], 1)
        self.assertIn("rerank", defs["retrievalTrace"]["properties"])
        self.assertIn("reranker", defs["systemHealthResult"]["properties"]["capabilities"]["properties"])

        for method in ("memory.retrieve", "memory.answer"):
            with self.subTest(method=method):
                validate_rpc_params(method, {"query": "q", "options": {"rerank": False, "rerankCandidates": 20}})
                for options in ({"rerank": "no"}, {"rerankCandidates": 0}, {"rerankCandidates": 2.5},
                                {"rerankCandidates": True}):
                    with self.assertRaises(QuipuProtocolError):
                        validate_rpc_params(method, {"query": "q", "options": options})

    def test_memory_answer_reader_options_fixture_reports_reasoning_and_hints(self):
        fixture = json.loads((FIXTURE_DIR / "memory.answer.reader_options.json").read_text())
        options = fixture["request"]["params"]["options"]
        trace = fixture["response"]["result"]["answerTrace"]

        self.assertTrue(options["readerReasoning"])
        self.assertTrue(options["temporalHints"])
        self.assertEqual(trace["readerMode"], "reasoning")
        self.assertTrue(trace["temporalHints"])
        self.assertEqual(trace["timeReferences"], '"last week" = 2023-05-22 to 2023-05-28')
        self.assertIsInstance(trace["reasoning"], str)
        self.assertNotIn(trace["reasoning"], fixture["response"]["result"]["answer"])
        self.assertIn("## session s-late 2023-05-22 (Mon), 8 days ago", fixture["response"]["result"]["prompt"])

        default_trace = json.loads((FIXTURE_DIR / "memory.answer.success.json").read_text())["response"]["result"]["answerTrace"]
        self.assertEqual(default_trace["readerMode"], "none")
        self.assertFalse(default_trace["temporalHints"])
        self.assertIsNone(default_trace["reasoning"])

    def test_reader_options_are_validated_per_method(self):
        validate_rpc_params(
            "memory.answer",
            {"query": "q", "options": {"readerReasoning": True, "temporalHints": False}},
        )
        validate_rpc_params("memory.retrieve", {"query": "q", "options": {"temporalHints": True}})
        with self.assertRaises(QuipuProtocolError):
            validate_rpc_params("memory.answer", {"query": "q", "options": {"readerReasoning": "yes"}})
        with self.assertRaises(QuipuProtocolError):
            validate_rpc_params("memory.retrieve", {"query": "q", "options": {"readerReasoning": True}})

    def test_fact_keys_option_and_fixture(self):
        defs = json.loads((SCHEMA_DIR / "methods.schema.json").read_text())["$defs"]
        for method in ("memoryRetrieveParams", "memoryAnswerParams"):
            self.assertEqual(defs[method]["properties"]["options"]["properties"]["factKeys"]["type"], "boolean")
        self.assertIn("factKeys", defs["retrievalTrace"]["properties"])
        self.assertIn("assertion", defs["memoryItem"]["properties"]["type"]["enum"])
        capabilities = defs["systemHealthResult"]["properties"]["capabilities"]["properties"]
        self.assertIn("extractor", capabilities)
        self.assertEqual(capabilities["factKeys"]["type"], "boolean")

        for method in ("memory.retrieve", "memory.answer"):
            with self.subTest(method=method):
                validate_rpc_params(method, {"query": "q", "options": {"factKeys": True}})
                with self.assertRaises(QuipuProtocolError):
                    validate_rpc_params(method, {"query": "q", "options": {"factKeys": "yes"}})

        fixture = json.loads((FIXTURE_DIR / "memory.retrieve.fact_keys.json").read_text())
        self.assertTrue(fixture["request"]["params"]["options"]["factKeys"])
        result = fixture["response"]["result"]
        self.assertIn("[event 2023-03-03]", result["prompt"])
        self.assertEqual([item["type"] for item in result["items"]], ["message"])
        self.assertEqual(result["trace"]["factKeys"]["assertionHits"], 1)
        default = json.loads((FIXTURE_DIR / "memory.retrieve.success.json").read_text())
        self.assertNotIn("factKeys", default["response"]["result"]["trace"])

    def test_facts_option_and_fixture(self):
        defs = json.loads((SCHEMA_DIR / "methods.schema.json").read_text())["$defs"]
        for method in ("memoryRetrieveParams", "memoryAnswerParams"):
            self.assertEqual(defs[method]["properties"]["options"]["properties"]["facts"]["type"], "boolean")
        capabilities = defs["systemHealthResult"]["properties"]["capabilities"]["properties"]
        self.assertEqual(capabilities["facts"]["type"], "boolean")

        for method in ("memory.retrieve", "memory.answer"):
            with self.subTest(method=method):
                validate_rpc_params(method, {"query": "q", "options": {"facts": True}})
                with self.assertRaises(QuipuProtocolError):
                    validate_rpc_params(method, {"query": "q", "options": {"facts": "yes"}})

        fixture = json.loads((FIXTURE_DIR / "memory.retrieve.facts.json").read_text())
        self.assertTrue(fixture["request"]["params"]["options"]["facts"])
        result = fixture["response"]["result"]
        self.assertIn("<facts>", result["prompt"])
        self.assertIn("(superseded, 2023-05-25 to 2023-06-10) The user has 1250 followers", result["prompt"])
        self.assertIn("(current, from 2023-06-10) The user is close to 1300 followers", result["prompt"])
        facts = result["context"]["currentFacts"]
        self.assertEqual([(fact["type"], fact["state"]) for fact in facts], [("fact", "superseded"), ("fact", "current")])
        self.assertEqual(facts[0]["validTo"], facts[1]["validFrom"])
        self.assertEqual(result["trace"]["facts"]["superseded"], 1)
        default = json.loads((FIXTURE_DIR / "memory.retrieve.success.json").read_text())
        self.assertNotIn("facts", default["response"]["result"]["trace"])

    def test_a_time_the_question_names_is_resolved_with_no_option(self):
        defs = json.loads((SCHEMA_DIR / "methods.schema.json").read_text())["$defs"]
        for method in ("memoryRetrieveParams", "memoryAnswerParams"):
            self.assertNotIn("timeAnchors", defs[method]["properties"]["options"]["properties"])
        capabilities = defs["systemHealthResult"]["properties"]["capabilities"]["properties"]
        self.assertEqual(capabilities["timeAnchors"]["type"], "boolean")

        for method in ("memory.retrieve", "memory.answer"):
            with self.subTest(method=method):
                with self.assertRaises(QuipuProtocolError):
                    validate_rpc_params(method, {"query": "q", "options": {"timeAnchors": True}})

        fixture = json.loads((FIXTURE_DIR / "memory.retrieve.timeAnchors.json").read_text())
        self.assertNotIn("timeAnchors", fixture["request"]["params"]["options"])
        result = fixture["response"]["result"]
        # The date is worked out for the reader, the session written that day
        # says so, and its message is in the context.
        self.assertIn('Time references: "10 days ago" = 2023-03-15 (Wed)\n', result["prompt"])
        self.assertIn('## session s-smoker 2023-03-15 (Wed): this is the question\'s "10 days ago"\n', result["prompt"])
        self.assertIn("Just got a smoker today", result["prompt"])
        self.assertEqual(result["trace"]["timeAnchors"], {"windows": 1, "items": 1, "tokens": 31})
        default = json.loads((FIXTURE_DIR / "memory.retrieve.success.json").read_text())
        self.assertNotIn("timeAnchors", default["response"]["result"]["trace"])
        self.assertNotIn("the question's", default["response"]["result"]["prompt"])

    def test_pattern_nodes_are_part_of_every_context_with_no_option(self):
        defs = json.loads((SCHEMA_DIR / "methods.schema.json").read_text())["$defs"]
        self.assertIn("pattern", defs["memoryItem"]["properties"]["type"]["enum"])
        for result in ("memoryRetrieveResult", "memoryAnswerResult"):
            self.assertIn("patterns", defs[result]["properties"]["context"]["required"])
        for params in ("memoryRetrieveParams", "memoryAnswerParams"):
            self.assertNotIn("patterns", defs[params]["properties"]["options"]["properties"])
        capability = defs["systemHealthResult"]["properties"]["capabilities"]["properties"]["patterns"]
        self.assertEqual(capability["required"], ["available", "promptVersion", "model"])

        fixture = json.loads((FIXTURE_DIR / "memory.retrieve.patterns.json").read_text())
        self.assertNotIn("patterns", fixture["request"]["params"]["options"])
        result = fixture["response"]["result"]
        self.assertIn("<patterns>\n[q_pat_", result["prompt"])
        self.assertEqual(len(result["context"]["patterns"]), 1)
        pattern = result["context"]["patterns"][0]
        self.assertEqual(pattern["type"], "pattern")
        self.assertIn("Worked out by the memory from 8 occasions, never stated by the person", pattern["text"])
        # Every occasion the finding counts is evidence, quoted.
        self.assertEqual(len(pattern["evidence"]), 8)
        item_qids = {item["qid"] for item in result["items"]}
        for evidence in pattern["evidence"]:
            self.assertIn("sourdough loaf", evidence["quote"])
            self.assertIn(evidence["qid"], item_qids)
        self.assertEqual(
            result["trace"]["patterns"],
            {"candidates": 1, "sentences": 26, "ownedMost": 10, "kept": 1, "tokens": 75},
        )

        plain = json.loads((FIXTURE_DIR / "memory.retrieve.success.json").read_text())
        self.assertEqual(plain["response"]["result"]["context"]["patterns"], [])
        self.assertNotIn("patterns", plain["response"]["result"]["trace"])

    def test_summary_nodes_are_read_first_with_no_option(self):
        defs = json.loads((SCHEMA_DIR / "methods.schema.json").read_text())["$defs"]
        for result in ("memoryRetrieveResult", "memoryAnswerResult"):
            self.assertIn("threads", defs[result]["properties"]["context"]["required"])
        for params in ("memoryRetrieveParams", "memoryAnswerParams"):
            self.assertNotIn("threads", defs[params]["properties"]["options"]["properties"])
            self.assertNotIn("summaries", defs[params]["properties"]["options"]["properties"])

        fixture = json.loads((FIXTURE_DIR / "memory.retrieve.threads.json").read_text())
        self.assertNotIn("threads", fixture["request"]["params"]["options"])
        result = fixture["response"]["result"]
        prompt = result["prompt"]
        # The threads come before the conversations they were built from.
        self.assertLess(prompt.index("<threads>\n"), prompt.index("<sessions>\n"))
        self.assertIn("\n## Sourdough starter Bubbles: The user keeps a starter named Bubbles and looks after it.\n", prompt)
        self.assertIn("[q_msg_21] 2023-05-12 (Fri), 18 days ago: The user gave half of the sourdough starter named Bubbles away.\n", prompt)
        # Each session opened is headed by its summary.
        self.assertIn("## session day-12 2023-05-12 (Fri) | Looking after Bubbles: The user talked about the sourdough starter Bubbles.\n", prompt)

        self.assertEqual(len(result["context"]["threads"]), 1)
        topic = result["context"]["threads"][0]
        self.assertEqual(topic["type"], "summary")
        # Every fact shown under the topic is evidence: its message, quoting the fact.
        self.assertEqual([evidence["qid"] for evidence in topic["evidence"]], ["q_msg_3", "q_msg_9", "q_msg_21"])
        item_qids = {item["qid"] for item in result["items"]}
        for evidence in topic["evidence"]:
            self.assertIn("Bubbles", evidence["quote"])
            self.assertIn(evidence["qid"], item_qids)
        self.assertEqual(
            result["trace"]["threads"],
            {"topics": 1, "sessions": 10, "claims": 4, "shown": 1, "facts": 3, "sessionsOpened": 6, "rawDropped": 0, "tokens": 189},
        )

        plain = json.loads((FIXTURE_DIR / "memory.retrieve.success.json").read_text())
        self.assertEqual(plain["response"]["result"]["context"]["threads"], [])
        self.assertNotIn("threads", plain["response"]["result"]["trace"])
        self.assertNotIn("<threads>", plain["response"]["result"]["prompt"])

    def test_query_expansion_is_part_of_the_retrieve_and_answer_contract(self):
        defs = json.loads((SCHEMA_DIR / "methods.schema.json").read_text())["$defs"]
        self.assertEqual(defs["queryExpansionMode"]["enum"], ["off", "rules", "llm"])
        for method in ("memoryRetrieveParams", "memoryAnswerParams"):
            options = defs[method]["properties"]["options"]["properties"]
            self.assertEqual(options["queryExpansion"], {"$ref": "#/$defs/queryExpansionMode"})
        for trace in ("retrievalTrace", "answerTrace"):
            self.assertEqual(defs[trace]["properties"]["queryExpansion"], {"$ref": "#/$defs/queryExpansionTrace"})
            self.assertNotIn("queryExpansion", defs[trace].get("required", []))
        query = defs["queryExpansionTrace"]["properties"]["queries"]["items"]
        self.assertEqual(query["properties"]["source"]["enum"], ["original", "rules", "llm"])
        self.assertIn("queryExpansion", defs["systemHealthResult"]["properties"]["capabilities"]["properties"])

        for method in ("memory.retrieve", "memory.answer"):
            for mode in ("off", "rules", "llm"):
                with self.subTest(method=method, mode=mode):
                    validate_rpc_params(method, {"query": "q", "options": {"queryExpansion": mode}})
            for bad in ("LLM", "", None, True, ["rules"]):
                with self.subTest(method=method, bad=bad):
                    with self.assertRaises(QuipuProtocolError):
                        validate_rpc_params(method, {"query": "q", "options": {"queryExpansion": bad}})

    def test_thinking_mode_and_cognitive_item_types_contract(self):
        defs = json.loads((SCHEMA_DIR / "methods.schema.json").read_text())["$defs"]
        for expected_mode in ("convergent", "continuation", "expansive"):
            self.assertIn(expected_mode, defs["thinkingMode"]["enum"])
        for method in ("memoryRetrieveParams", "memoryAnswerParams"):
            options = defs[method]["properties"]["options"]["properties"]
            self.assertEqual(options["thinkingMode"], {"$ref": "#/$defs/thinkingMode"})
        item_types = defs["memoryItem"]["properties"]["type"]["enum"]
        for expected_type in ("mechanism", "hypothesis", "causal_rule", "observation", "tool"):
            self.assertIn(expected_type, item_types)
        for result_def in ("memoryRetrieveResult", "memoryAnswerResult"):
            patterns_prop = defs[result_def]["properties"]["context"]["properties"]["patterns"]
            self.assertNotIn("maxItems", patterns_prop)

        for method in ("memory.retrieve", "memory.answer"):
            for mode in ("auto", "convergent", "continuation", "expansive"):
                with self.subTest(method=method, mode=mode):
                    validate_rpc_params(method, {"query": "q", "options": {"thinkingMode": mode}})
                    validate_rpc_params(method, {"query": "q", "thinkingMode": mode})
            for bad in ("creative", "CONVERGENT", "", None, 123, True, False, ["continuation"]):
                with self.subTest(method=method, bad=bad):
                    with self.assertRaises(QuipuProtocolError):
                        validate_rpc_params(method, {"query": "q", "options": {"thinkingMode": bad}})

        calls = []

        def transport(request):
            calls.append(request)
            return {"jsonrpc": "2.0", "id": request["id"], "result": {"ok": True}}

        client = Quipu(transport=transport)
        client.retrieve(
            query="investigate latency spike",
            session_id="sess_py_1",
            options={"thinkingMode": "continuation", "logRetrieval": True},
        )
        client.answer(
            query="cross-project cache analogy",
            session_id="sess_py_1",
            thinking_mode="auto",
            time={"validAt": "2026-04-08T00:00:00Z", "eventStart": "2026-04-01T00:00:00Z", "eventEnd": "2026-04-08T00:00:00Z"},
        )
        self.assertEqual(calls[0]["params"]["sessionId"], "sess_py_1")
        self.assertEqual(calls[0]["params"]["options"]["thinkingMode"], "continuation")
        self.assertEqual(calls[1]["params"]["sessionId"], "sess_py_1")
        self.assertEqual(calls[1]["params"]["options"]["thinkingMode"], "auto")
        self.assertNotIn("thinkingMode", calls[1]["params"])
        self.assertEqual(
            calls[1]["params"]["time"],
            {
                "validAt": "2026-04-08T00:00:00Z",
                "eventWindowStart": "2026-04-01T00:00:00Z",
                "eventWindowEnd": "2026-04-08T00:00:00Z",
            },
        )
        with self.assertRaises(QuipuProtocolError):
            client.retrieve(query="bad mode", options={"thinkingMode": "creative"})

    def test_query_expansion_fixture_reports_queries_in_both_traces(self):
        fixture = json.loads((FIXTURE_DIR / "memory.answer.query_expansion.json").read_text())
        result = fixture["response"]["result"]
        self.assertEqual(fixture["request"]["params"]["options"]["queryExpansion"], "rules")
        expansion = result["answerTrace"]["queryExpansion"]
        self.assertEqual(expansion, result["trace"]["queryExpansion"])
        self.assertEqual(expansion["status"], "expanded")
        self.assertEqual(
            [(query["query"], query["source"]) for query in expansion["queries"]],
            [
                (fixture["request"]["params"]["query"], "original"),
                ("the necklace for my sister", "rules"),
                ("the photo album for my mom", "rules"),
            ],
        )
        item_qids = {item["qid"] for item in result["items"]}
        for query in expansion["queries"]:
            self.assertTrue(set(query["topQids"]) <= item_qids)

        default_trace = json.loads((FIXTURE_DIR / "memory.answer.success.json").read_text())["response"]["result"]["answerTrace"]
        self.assertNotIn("queryExpansion", default_trace)
        health = json.loads((FIXTURE_DIR / "system.health.success.json").read_text())["response"]["result"]
        self.assertEqual(health["capabilities"]["queryExpansion"]["modes"], ["off", "rules", "llm"])

    def test_error_fixture_rejects_bad_request(self):
        fixture = json.loads((FIXTURE_DIR / "memory.retrieve.invalid_request.json").read_text())
        with self.assertRaises(QuipuProtocolError):
            validate_json_rpc_request(fixture["request"])
        validate_json_rpc_response(fixture["response"])


class QuipuClientTests(unittest.TestCase):
    def test_client_delegates_valid_rpc_request_to_transport(self):
        calls = []

        def transport(request):
            calls.append(request)
            return {
                "jsonrpc": "2.0",
                "id": request["id"],
                "result": {
                    "status": "ok",
                    "version": "0.1.0",
                    "protocolVersion": "2026-04-quipu-v1",
                    "schemaVersion": 1,
                    "workers": {},
                },
            }

        client = Quipu(transport=transport)
        result = client.health()

        self.assertEqual(result["status"], "ok")
        self.assertEqual(calls[0]["method"], "system.health")
        validate_json_rpc_request(calls[0])

    def test_client_core_consolidate_and_rich_feedback(self):
        calls = []

        def transport(request):
            calls.append(request)
            if request["method"] == "memory.core.consolidate":
                return {
                    "jsonrpc": "2.0",
                    "id": request["id"],
                    "result": {
                        "blockQid": "q_core_local1",
                        "blockKey": request["params"].get("blockKey", "project_summary"),
                        "status": "stored",
                        "sourceCount": 3,
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": request["id"],
                "result": {
                    "feedbackQid": "q_fb_local1",
                    "queuedJobs": [],
                    "status": "stored",
                },
            }

        client = Quipu(transport=transport)
        consolidated = client.core_consolidate(
            scope={"projectId": "repo:quipu"},
            block_key="architecture_notes",
            limit=20,
        )
        self.assertEqual(consolidated["blockQid"], "q_core_local1")
        self.assertEqual(consolidated["blockKey"], "architecture_notes")
        self.assertEqual(calls[0]["method"], "memory.core.consolidate")
        self.assertEqual(
            calls[0]["params"],
            {"scope": {"projectId": "repo:quipu"}, "blockKey": "architecture_notes", "limit": 20},
        )
        validate_json_rpc_request(calls[0])

        default_consolidated = client.core_consolidate()
        self.assertEqual(default_consolidated["blockKey"], "project_summary")
        self.assertEqual(calls[1]["params"], {})
        validate_json_rpc_request(calls[1])

        fb = client.feedback(
            retrieval_id="q_retr_local1",
            rating="helpful",
            used_item_qids=["q_fact_local1"],
            ignored_item_qids=["q_msg_local2"],
            corrections=[{"type": "fact", "text": "Use pnpm for workspace builds."}],
            metadata={"agent": "test-suite", "turn": 2},
        )
        self.assertEqual(fb["status"], "stored")
        self.assertEqual(calls[2]["method"], "memory.feedback")
        self.assertEqual(
            calls[2]["params"],
            {
                "retrievalId": "q_retr_local1",
                "rating": "helpful",
                "usedItemQids": ["q_fact_local1"],
                "ignoredItemQids": ["q_msg_local2"],
                "corrections": [{"type": "fact", "text": "Use pnpm for workspace builds."}],
                "metadata": {"agent": "test-suite", "turn": 2},
            },
        )
        validate_json_rpc_request(calls[2])

        with self.assertRaises(QuipuProtocolError):
            client.feedback(retrieval_id="q_retr_local1", retrievalId="q_retr_local2", rating="helpful")
        with self.assertRaises(QuipuProtocolError):
            client.feedback(
                retrieval_id="q_retr_local1",
                rating="harmful",
                corrections=[{"type": "fact", "text": ""}],
            )

    def test_local_client_builds_stdio_command(self):
        client = Quipu.local(binary="quipu-test", db_path="/tmp/quipu.lattice")
        try:
            self.assertTrue(hasattr(client.transport, "command"))
            self.assertEqual(client.transport.command, ["quipu-test", "--db", "/tmp/quipu.lattice", "serve-stdio"])
        finally:
            client.close()

    def test_default_client_uses_local_stdio_transport(self):
        previous_binary = os.environ.pop("QUIPU_CORE_BINARY", None)
        previous_db_path = os.environ.pop("QUIPU_DB_PATH", None)
        try:
            client = Quipu()
            try:
                self.assertTrue(hasattr(client.transport, "command"))
                self.assertEqual(client.transport.command, ["quipu", "serve-stdio"])
            finally:
                client.close()
        finally:
            if previous_binary is not None:
                os.environ["QUIPU_CORE_BINARY"] = previous_binary
            if previous_db_path is not None:
                os.environ["QUIPU_DB_PATH"] = previous_db_path

    @unittest.skipUnless(shutil.which("zig"), "zig is not installed")
    def test_stdio_client_calls_core_process(self):
        ensure_core_built()

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = str(Path(tmp_dir) / "sdk-python.lattice")
            with Quipu.stdio([str(CORE_BINARY), "--db", db_path, "--llm-provider", "none", "serve-stdio"]) as client:
                remembered = client.remember(
                    scope={"projectId": "repo:test"},
                    messages=[{"role": "user", "content": "Use pnpm through the SDK."}],
                )
                retrieved = client.retrieve(
                    query="pnpm",
                    scope={"projectId": "repo:test"},
                    needs=["current_facts"],
                    options={"includeDebug": True},
                )

                self.assertEqual(remembered["status"], "stored")
                self.assertIn("The repo uses pnpm as its package manager.", retrieved["prompt"])
                self.assertEqual(len(retrieved["context"]["currentFacts"]), 1)
                self.assertEqual(retrieved["trace"]["keptCount"], 1)

                consolidated = client.core_consolidate(
                    scope={"projectId": "repo:test"},
                    block_key="project_summary",
                    limit=10,
                )
                self.assertEqual(consolidated["blockKey"], "project_summary")
                self.assertEqual(consolidated["status"], "stored")
                self.assertGreaterEqual(consolidated["sourceCount"], 1)

                fb = client.feedback(
                    retrieval_id=retrieved["retrievalId"],
                    rating="helpful",
                    used_item_qids=[retrieved["items"][0]["qid"]],
                )
                self.assertEqual(fb["status"], "stored")

    @unittest.skipUnless(shutil.which("zig"), "zig is not installed")
    def test_local_client_auto_starts_core_stdio(self):
        ensure_core_built()

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = str(Path(tmp_dir) / "sdk-python-local.lattice")
            with Quipu.local(binary=str(CORE_BINARY), db_path=db_path) as client:
                self.assertEqual(client.health()["status"], "ok")

    def test_validation_accepts_speaker_roles_log_audit_and_rejects_bool_nan_and_bad_qids(self):
        validate_rpc_params(
            "memory.remember",
            {"messages": [{"role": "Caroline", "content": "Custom speaker name."}]},
        )
        validate_rpc_params(
            "memory.retrieve",
            {"query": "q", "options": {"logAudit": False, "logRetrieval": False}},
        )
        validate_rpc_params(
            "memory.answer",
            {"query": "q", "options": {"logAudit": False}},
        )

        for bad_role in ("", "   ", 123):
            with self.assertRaises(QuipuProtocolError):
                validate_rpc_params("memory.remember", {"messages": [{"role": bad_role, "content": "hi"}]})

        for bad_hint in (True, False, float("nan"), float("inf"), -0.1, 1.1):
            with self.assertRaises(QuipuProtocolError):
                validate_rpc_params(
                    "memory.remember",
                    {"messages": [{"role": "user", "content": "hi"}], "importanceHint": bad_hint},
                )

        with self.assertRaises(QuipuProtocolError):
            validate_rpc_params("memory.retrieve", {"query": "q", "budgetTokens": True})
        with self.assertRaises(QuipuProtocolError):
            validate_rpc_params("memory.search", {"query": "q", "limit": True})
        with self.assertRaises(QuipuProtocolError):
            validate_rpc_params("memory.inspect", {"qid": "q_"})
        with self.assertRaises(QuipuProtocolError):
            validate_rpc_params("memory.forget", {"mode": "hard_delete", "selector": {"query": "   "}})
        with self.assertRaises(QuipuProtocolError):
            validate_rpc_params("memory.forget", {"mode": "hard_delete", "selector": {"query": None}})

    @unittest.skipUnless(shutil.which("zig"), "zig is not installed")
    def test_concurrent_clients_share_running_unix_socket_daemon(self):
        ensure_core_built()

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = str(Path(tmp_dir) / "shared.lattice")
            sock_path = f"/tmp/quipu-py-test-{os.getpid()}.sock"
            # Verify AF_UNIX bind+listen+connect is permitted in the current sandbox
            probe_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            probe_cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe_srv.bind(sock_path)
                probe_srv.listen(1)
                probe_cli.connect(sock_path)
            except PermissionError as exc:
                self.skipTest(f"AF_UNIX socket connect not permitted in sandbox: {exc}")
            finally:
                probe_cli.close()
                probe_srv.close()
                if os.path.exists(sock_path):
                    os.unlink(sock_path)

            daemon = subprocess.Popen(
                [str(CORE_BINARY), "--db", db_path, "--socket", sock_path, "--llm-provider", "none", "serve"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                # Wait briefly for the Unix domain socket to accept connections.
                import time

                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not os.path.exists(sock_path):
                    time.sleep(0.05)

                with Quipu.local(binary=str(CORE_BINARY), db_path=db_path, socket_path=sock_path) as c1, Quipu.unix(
                    sock_path
                ) as c2:
                    c1.remember(
                        scope={"projectId": "repo:shared"},
                        messages=[{"role": "Alice", "content": "Shared daemon memory entry."}],
                        extract=False,
                    )
                    hits = c2.search(query="Shared daemon", scope={"projectId": "repo:shared"})
                    self.assertEqual(len(hits["results"]), 1)
            finally:
                subprocess.run(
                    [str(CORE_BINARY), "--socket", sock_path, "stop"],
                    check=False,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                try:
                    daemon.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    daemon.kill()
                    daemon.wait(timeout=2)
                if daemon.stdout is not None:
                    daemon.stdout.close()
                if daemon.stderr is not None:
                    daemon.stderr.close()
                if os.path.exists(sock_path):
                    os.unlink(sock_path)

    def test_sleep_preflight_zoom_and_branch_client_methods(self):
        calls = []

        def fake_transport(req):
            calls.append(req)
            return {"jsonrpc": "2.0", "id": req["id"], "result": {"status": "ok", "method": req["method"]}}

        client = Quipu(transport=fake_transport)
        client.sleep_run(scope={"projectId": "repo:crucible"}, waves=2, mode="auto")
        client.preflight(scope={"projectId": "repo:crucible"}, intent="step north", stateTags=["warm_vent"])
        client.zoom(qid="q_play_abc123", depth=2)
        client.branch_create(name="probe-a", note="speculative lever test")
        client.branch_list()
        client.branch_diff("br_1")
        client.branch_merge("br_1")
        client.branch_abort(
            "br_2",
            distillFailure=True,
            scope={"projectId": "repo:crucible"},
            hypothesis="Lever B unlocks gate",
            rejectionReason="Sealed chamber",
            wakeTriggers=["lever_b"],
        )

        self.assertEqual(
            [c["method"] for c in calls],
            [
                "memory.sleep.run",
                "memory.preflight",
                "memory.zoom",
                "memory.branch.create",
                "memory.branch.list",
                "memory.branch.diff",
                "memory.branch.merge",
                "memory.branch.abort",
            ],
        )
        with self.assertRaises(QuipuProtocolError):
            validate_rpc_params("memory.sleep.run", {"waves": 9})
        with self.assertRaises(QuipuProtocolError):
            validate_rpc_params("memory.zoom", {"qid": "bad"})
        with self.assertRaises(QuipuProtocolError):
            validate_rpc_params("memory.branch.diff", {})

    def test_lattice_024_launch_options_read_only_and_verify(self):
        opts = QuipuLaunchOptions(
            binary="quipu-custom",
            db_path="/tmp/vault.lattice",
            encryption_key="xchacha-key",
            embedding_provider="local",
            reranker_url="local",
            cognition_mode="llm_only",
            background=True,
            consolidate=True,
            read_only=True,
        )
        self.assertEqual(
            build_local_command(launch_options=opts),
            [
                "quipu-custom",
                "--db",
                "/tmp/vault.lattice",
                "--encryption-key",
                "xchacha-key",
                "--embedding-provider",
                "local",
                "--reranker-url",
                "local",
                "--cognition-mode",
                "llm-only",
                "--background",
                "on",
                "--consolidate",
                "on",
                "serve-stdio",
                "--read-only",
            ],
        )
        self.assertEqual(
            build_dashboard_command(binary="quipu", db_path="/tmp/vault.lattice", read_only=True, port=7338),
            ["quipu", "--db", "/tmp/vault.lattice", "dashboard", "--read-only", "--port", "7338"],
        )

        calls = []

        def fake_transport(req):
            calls.append(req)
            if req["method"] == "system.verify":
                return {
                    "jsonrpc": "2.0",
                    "id": req["id"],
                    "result": {"status": "ok", "checks": ["schema", "leaks"], "issueCount": 0, "issues": []},
                }
            return {"jsonrpc": "2.0", "id": req["id"], "result": {"ok": True}}

        ro_client = Quipu(transport=fake_transport, read_only=True)
        ro_client.retrieve(query="snapshot check")
        self.assertFalse(calls[0]["params"]["options"]["logRetrieval"])
        self.assertFalse(calls[0]["params"]["options"]["logAudit"])

        ver = ro_client.verify(leaks=True)
        self.assertEqual(ver["status"], "ok")
        self.assertEqual(calls[1]["method"], "system.verify")
        self.assertEqual(calls[1]["params"], {"leaks": True})

        ro_client.branch_list(status="active")
        self.assertEqual(calls[2]["method"], "memory.branch.list")
        self.assertEqual(calls[2]["params"], {"status": "active"})

        ro_client.forget(mode="hard_delete", selector={"query": "probe"}, dry_run=True)
        with self.assertRaises(QuipuProtocolError):
            ro_client.forget(mode="hard_delete", selector={"query": "probe"}, dry_run=False)
        with self.assertRaises(QuipuProtocolError):
            ro_client.remember(messages=[{"role": "user", "content": "blocked"}])
        with self.assertRaises(QuipuProtocolError):
            ro_client.sleep_run()

    def test_metathink_world_sync_aggregate_cartridge_options_and_mounts(self):
        opts = QuipuLaunchOptions(
            binary="quipu-custom",
            db_path="/tmp/main.lattice",
            mounts=["/tmp/c1.lattice", "/tmp/c2.lattice"],
            workspace_root="/workspace/repo",
        )
        self.assertEqual(
            build_local_command(launch_options=opts),
            [
                "quipu-custom",
                "--db",
                "/tmp/main.lattice",
                "--mount",
                "/tmp/c1.lattice",
                "--mount",
                "/tmp/c2.lattice",
                "--workspace-root",
                "/workspace/repo",
                "serve-stdio",
            ],
        )
        self.assertEqual(
            build_dashboard_command(
                binary="quipu",
                db_path="/tmp/main.lattice",
                mounts=["/tmp/c1.lattice"],
                workspace_root="/workspace/repo",
                read_only=True,
                port=7338,
            ),
            [
                "quipu",
                "--db",
                "/tmp/main.lattice",
                "--mount",
                "/tmp/c1.lattice",
                "--workspace-root",
                "/workspace/repo",
                "dashboard",
                "--read-only",
                "--port",
                "7338",
            ],
        )

        calls = []

        def fake_transport(req):
            calls.append(req)
            return {"jsonrpc": "2.0", "id": req["id"], "result": {"ok": True, "method": req["method"]}}

        client = Quipu(transport=fake_transport)
        client.metathink_run(scope={"projectId": "repo:quipu"}, mode="auto", limit=15)
        client.sleep_run(scope={"projectId": "repo:quipu"}, waves=2, metathink=True)
        client.world_sync(scope={"projectId": "repo:quipu"}, workspace_root="/workspace/repo", dry_run=True)
        client.aggregate(scope={"projectId": "repo:quipu"}, slot_key="project.dep", include_evidence=True)
        client.cartridge_export(output_path="/tmp/pack.lattice", name="pack", include_raw=False)
        client.cartridge_list()
        client.retrieve(
            query="Aggregate dependencies",
            thinking_mode="aggregative",
            options={"cacheLayout": "two_tier", "salienceThreshold": 0.4, "twoHop": True},
        )

        self.assertEqual(
            [c["method"] for c in calls],
            [
                "memory.metathink.run",
                "memory.sleep.run",
                "memory.world.sync",
                "memory.aggregate",
                "memory.cartridge.export",
                "memory.cartridge.list",
                "memory.retrieve",
            ],
        )
        self.assertTrue(calls[1]["params"]["metathink"])
        self.assertEqual(calls[2]["params"]["workspaceRoot"], "/workspace/repo")
        self.assertTrue(calls[2]["params"]["dryRun"])
        self.assertEqual(calls[6]["params"]["options"]["thinkingMode"], "aggregative")
        self.assertEqual(calls[6]["params"]["options"]["cacheLayout"], "two_tier")
        self.assertEqual(calls[6]["params"]["options"]["salienceThreshold"], 0.4)
        self.assertTrue(calls[6]["params"]["options"]["twoHop"])

        for bad_method, bad_params in (
            ("memory.metathink.run", {"mode": "bad"}),
            ("memory.metathink.run", {"limit": 0}),
            ("memory.cartridge.export", {}),
            ("memory.retrieve", {"query": "q", "options": {"cacheLayout": "bad"}}),
            ("memory.retrieve", {"query": "q", "options": {"salienceThreshold": 1.2}}),
            ("memory.retrieve", {"query": "q", "options": {"salienceThreshold": True}}),
            ("memory.retrieve", {"query": "q", "options": {"twoHop": "yes"}}),
        ):
            with self.subTest(method=bad_method, params=bad_params):
                with self.assertRaises(QuipuProtocolError):
                    validate_rpc_params(bad_method, bad_params)

        ro_client = Quipu(transport=fake_transport, read_only=True)
        ro_client.aggregate(query="all facts")
        ro_client.cartridge_list()
        ro_client.world_sync(dry_run=True)
        with self.assertRaises(QuipuProtocolError):
            ro_client.metathink_run()
        with self.assertRaises(QuipuProtocolError):
            ro_client.world_sync(dry_run=False)
        with self.assertRaises(QuipuProtocolError):
            ro_client.cartridge_export(output_path="/tmp/pack.lattice")


if __name__ == "__main__":
    unittest.main()
