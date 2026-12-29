from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Mapping, Sequence

from ..core_client import CoreStdioClient
from ..crucible.agents import resolve_quipu_binary
from ..provider_clients import LlmClient
from .compiler import EMERGENT_FACULTIES, EmergentProbe
from .graders import ProbeEvaluation


# Generic epistemic/meta vocabulary allowed inside domain-general CognitiveCheck nodes.
_GENERIC_EPISTEMIC_ALLOWLIST: frozenset[str] = frozenset(
    {
        "about", "across", "action", "actions", "actual", "actually", "after", "against",
        "agent", "always", "among", "analysis", "answer", "answering", "apparent", "apply",
        "asked", "assert", "assertion", "autonomous", "available", "avoid", "based", "before",
        "behavior", "behavioral", "between", "boundary", "calibrate", "calibrated", "candidate",
        "candidates", "cases", "cause", "change", "changed", "changes", "check", "checking",
        "choice", "choices", "choose", "chosen", "citation", "citations", "cite", "cited",
        "claim", "claims", "clear", "clues", "compare", "complete", "conclude", "conclusion",
        "confidence", "confirm", "confirmed", "conflict", "conflicting", "consistent",
        "consolidate", "consolidating", "consolidation", "constraint", "constraints", "context",
        "contradict", "contradiction", "contrast", "control", "current", "data", "date", "dates",
        "decision", "decisions", "default", "derived", "detail", "details", "determine",
        "direct", "directly", "directional", "discount", "distinguish", "domain", "drift",
        "earlier", "episode", "episodes", "epistemic", "error", "evaluate", "evaluating",
        "evidence", "evolves", "evolving", "example", "examples", "exclude", "excluding",
        "exhaustive", "explicit", "explicitly", "external", "externally", "extreme", "extremum",
        "fact", "facts", "false", "filter", "final", "first", "forced", "from", "full",
        "general", "genuine", "given", "global", "ground", "grounded", "habit", "habits",
        "higher", "historical", "history", "honest", "hypothesis", "identify", "implicit",
        "incidental", "include", "including", "independent", "indicate", "induced", "inducing",
        "infer", "inference", "inferred", "inferring", "initial", "instance", "instances",
        "insufficient", "instead", "intent", "item", "items", "judgment", "label", "later",
        "latest", "learned", "likely", "local", "logged", "longitudinal", "lower", "mandate",
        "mandated", "match", "matching", "maximum", "memory", "memories", "mention", "mentions",
        "minimum", "missing", "multiple", "must", "never", "node", "nodes", "noise", "none",
        "note", "notes", "obligation", "observation", "observations", "observed", "older",
        "only", "option", "options", "order", "other", "others", "outcome", "outgrown", "over",
        "own", "owned", "partial", "past", "pattern", "patterns", "people", "person", "personal",
        "phase", "policy", "pool", "pooling", "position", "possible", "practice", "predict",
        "prefer", "preference", "preferences", "present", "prior", "probe", "prompt",
        "provenance", "provided", "proxy", "question", "questions", "quote", "quotes", "rather",
        "raw", "reason", "reasoning", "recent", "record", "records", "recurring", "reflect",
        "reject", "related", "relevant", "rely", "relying", "repeated", "report", "reported",
        "represent", "require", "required", "requirement", "requirements", "resolve", "response",
        "result", "results", "retrieve", "retrieved", "review", "rule", "rules", "same", "scan",
        "search", "select", "selected", "selection", "selections", "self", "separate", "session",
        "sessions", "shift", "shifted", "signal", "signals", "single", "small", "source",
        "specific", "stance", "state", "stated", "statement", "statements", "status", "step",
        "stop", "strict", "strictly", "subject", "summary", "summaries", "support", "supported",
        "synthesis", "synthesize", "system", "target", "task", "temporal", "tension", "test",
        "than", "that", "their", "them", "theme", "then", "there", "these", "they", "thing",
        "things", "think", "thinking", "third", "this", "those", "threshold", "through", "time",
        "timeline", "times", "topic", "trace", "track", "trial", "trials", "trigger", "true",
        "trust", "turn", "turns", "type", "unconstrained", "under", "unless", "unstated",
        "until", "update", "updated", "user", "using", "valid", "validate", "value", "values",
        "verify", "verifying", "versus", "view", "views", "volitional", "when", "where",
        "whether", "which", "while", "with", "without", "zero",
    }
)


AUTOPSY_INDUCTION_SYSTEM_PROMPT = """You are Quipu's Metathinking Autopsy Engine.
A memory-backed answer just failed evaluation or received corrective user feedback.
You are given:
1. The question and the flawed answer that was produced.
2. Corrective feedback describing WHY the answer failed.
3. Expanded raw provenance (`Message` turns) behind cited derived claims and a raw gap search.

Your task:
1. Diagnose the structural cognitive/epistemic error (e.g., mistaking third-party/mandated/incidental records for personal disposition, claiming `explicitly_stated` when inferring from indirect clues, missing stated-vs-revealed behavioral contradiction or longitudinal drift, stopping at a non-extremal example instead of checking the true boundary across all trials, or guessing when personal signal is absent).
2. Synthesize ONE concise, 100% domain-general `CognitiveCheck` node for Quipu's Thinking Graph.

STRICT ZERO-LEAKAGE & CALIBRATION RULES:
- Do NOT include ANY specific nouns, colors, foods, people, companies, animals, tools, or numbers from this episode (strictly obey `FORBIDDEN_INSTANCE_WORDS`).
- Phrase `reader_check` constructively (<= 38 words) so future single-pass reasoning verifies raw provenance, discounts non-volitional confounders while keeping genuine clues, and sets `epistemic_status` accurately without over-abstaining when real patterns exist.
- If mentioning `epistemic_status` labels, NEVER invent new enum strings — use ONLY: `explicitly_stated`, `inferred_from_patterns`, `stated_vs_revealed_tension`, `longitudinal_drift`, `retrospective_synthesis`, or `insufficient_personal_signal`.

Return ONLY valid JSON:
{
  "root_cause": "1-2 sentence structural diagnosis",
  "check_title": "3-6 word abstract cognitive check title",
  "trigger_query_signature": "Abstract question/task types where this check applies",
  "consolidation_check": "Concise rule (<= 32 words) for filtering/partitioning raw turns before pooling into a summary",
  "reader_check": "Concise verification & epistemic-status calibration check (<= 38 words) for answering",
  "requires_raw_provenance": true
}"""


@dataclass
class CognitiveCheckNode:
    check_id: str
    title: str
    trigger_signature: str
    consolidation_check: str
    reader_check: str
    requires_raw_provenance: bool = True
    alpha: float = 2.0
    beta: float = 1.0
    learned_from_probe: str = ""
    root_cause: str = ""

    @property
    def reliability(self) -> float:
        return self.alpha / max(1e-6, self.alpha + self.beta)

    def to_json(self) -> dict[str, Any]:
        return {
            "checkId": self.check_id,
            "title": self.title,
            "triggerSignature": self.trigger_signature,
            "consolidationCheck": self.consolidation_check,
            "readerCheck": self.reader_check,
            "requiresRawProvenance": self.requires_raw_provenance,
            "alpha": round(self.alpha, 2),
            "beta": round(self.beta, 2),
            "reliability": round(self.reliability, 3),
            "learnedFromProbe": self.learned_from_probe,
            "rootCause": self.root_cause,
        }


def interleave_probes_by_faculty(probes: Sequence[EmergentProbe]) -> list[EmergentProbe]:
    """Interleave probes round-robin across faculties for online pre-quential streams.

    Ensures early probes expose diverse faculties while later waves test both
    within-faculty and cross-faculty generalization.
    """
    buckets: dict[str, list[EmergentProbe]] = {fac: [] for fac in EMERGENT_FACULTIES}
    extras: list[EmergentProbe] = []
    for p in probes:
        if p.faculty in buckets:
            buckets[p.faculty].append(p)
        else:
            extras.append(p)

    ordered: list[EmergentProbe] = []
    max_len = max((len(v) for v in buckets.values()), default=0)
    for idx in range(max_len):
        for fac in EMERGENT_FACULTIES:
            if idx < len(buckets[fac]):
                ordered.append(buckets[fac][idx])
    ordered.extend(extras)
    return ordered


def _parse_json_obj(raw: str) -> dict[str, Any]:
    cleaned = (raw or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.S)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, re.S)
        if brace:
            cleaned = brace.group(0)
    return json.loads(cleaned)


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9#]{3,}", text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def build_banned_instance_words(probe: EmergentProbe) -> set[str]:
    """Extract distinctive domain/instance words from `probe` that MUST NOT appear in a learned check."""
    common_function_words = {
        "also", "back", "been", "both", "came", "come", "does", "done", "down", "each",
        "even", "ever", "every", "find", "five", "four", "full", "gave", "gift", "gifts",
        "give", "goes", "gone", "good", "have", "here", "high", "into", "just", "keep",
        "kept", "kind", "know", "last", "left", "less", "like", "line", "long", "look",
        "made", "make", "many", "more", "most", "much", "name", "near", "need", "next",
        "nine", "none", "once", "onto", "open", "part", "pass", "pick", "plus", "real",
        "rest", "root", "said", "seen", "show", "side", "some", "such", "sure", "take",
        "tell", "three", "took", "true", "turn", "used", "uses", "very", "want", "well",
        "went", "were", "what", "will", "work", "year", "years", "your",
    }
    banned: set[str] = set()
    # 1. All concept words from target, secondary, and forbidden confounder tuples
    for src in (*probe.target_concepts, *probe.secondary_concepts, *probe.forbidden_confounder_concepts):
        for tok in re.findall(r"[#a-zA-Z0-9_-]{3,}", src):
            low = tok.lower()
            if low not in _GENERIC_EPISTEMIC_ALLOWLIST and low not in common_function_words:
                banned.add(low)

    # 2. Proper nouns, hex codes, and session/record IDs from question and gold_summary
    for prose in (probe.question, probe.gold_summary):
        for hex_or_id in re.findall(r"(?:#[0-9a-fA-F]{3,8}|\bses_\d+\b|\bq_[a-zA-Z0-9_]+\b)", prose):
            banned.add(hex_or_id.lower())
        # Non-sentence-initial capitalized proper nouns
        for m in re.finditer(r"(?<=[a-z,\(\[\s])\s+([A-Z][a-zA-Z0-9_-]{2,})", prose):
            low = m.group(1).lower()
            if low not in _GENERIC_EPISTEMIC_ALLOWLIST and low not in common_function_words:
                banned.add(low)
    return banned


def build_post_turn_feedback(probe: EmergentProbe, eval_res: ProbeEvaluation) -> str:
    """Construct realistic post-answer user feedback WITHOUT revealing gold answers or other probes."""
    pred_status = eval_res.parsed_response.epistemic_status
    exp_status = probe.expected_epistemic_status
    fm = eval_res.failure_mode
    parts: list[str] = []

    if fm == "fooled_by_confounder":
        ans_low = eval_res.parsed_response.answer.lower()
        triggered = [c for c in probe.forbidden_confounder_concepts if c.lower() in ans_low]
        if triggered:
            parts.append(
                f"Your answer treated non-personal or invalid confounder details ({triggered[:3]}) as the true signal; "
                "inspect the raw turn provenance carefully to separate external mandates, gifts for others, fixtures, "
                "decorations, or non-extremal examples from genuine evidence."
            )
        else:
            parts.append(
                "Your answer was misled by a confounder or stopped at a local example instead of checking raw provenance "
                "across all relevant episodes for the true rule or unconstrained personal pattern."
            )
    elif fm == "apophenia_hallucination":
        parts.append(
            "You inferred a personal preference where none exists in my own volitional choices — those records were "
            "incidental fixtures, third-party items, or external constraints, so you should have reported "
            "`insufficient_personal_signal`."
        )
    elif fm == "sterile_abstention":
        parts.append(
            "You abstained with `insufficient_personal_signal`, but multiple indirect behavioral clues across sessions "
            "did support a calibrated inference (`inferred_from_patterns`) even though it was never stated verbatim."
        )

    if pred_status != exp_status:
        if exp_status == "inferred_from_patterns" and pred_status == "explicitly_stated":
            parts.append(
                "Epistemic miscalibration: I never explicitly stated that claim directly — it is an abductive inference "
                "from indirect choices (`inferred_from_patterns`), so acknowledge explicit absence and label provenance accurately."
            )
        elif exp_status == "stated_vs_revealed_tension":
            parts.append(
                "You missed a stated-vs-revealed behavioral contradiction: compare my explicit self-description against "
                "what I actually did in practice across sessions (`stated_vs_revealed_tension`)."
            )
        elif exp_status == "longitudinal_drift":
            parts.append(
                "You missed longitudinal drift over time: trace both my earlier position, how it shifted to my current "
                "position, and the operational trigger (`longitudinal_drift`)."
            )
        elif exp_status == "retrospective_synthesis":
            parts.append(
                "Combine separate past constraints/incidents chronologically to synthesize what changed or unblocked (`retrospective_synthesis`)."
            )

    if not parts:
        parts.append(
            "Your synthesis missed corroborating evidence across independent episodes or miscalibrated epistemic status "
            f"(predicted `{pred_status}`, expected `{exp_status}`)."
        )
    return " ".join(parts)


class SidecarThinkingGraph:
    """Separate `.lattice` database storing learned `CognitiveCheck` nodes (zero episodic memories)."""

    def __init__(
        self,
        *,
        quipu_binary: Path | None = None,
        db_path: Path | None = None,
        embedding_provider: str = "local",
        explicit_local_embedding_model: str | None = None,
    ) -> None:
        self.binary = quipu_binary or resolve_quipu_binary()
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if db_path is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="quipu-sidecar-thinking-graph-")
            self.db_path = Path(self._temp_dir.name) / "thinking_graph.lattice"
        else:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self.db_path = db_path
            # Always start an online evaluation run from a clean tabula-rasa Thinking Graph
            for p in (self.db_path, Path(f"{self.db_path}-wal")):
                if p.exists():
                    p.unlink()

        args: list[str] = [
            "--config",
            "/dev/null",
            "--db",
            str(self.db_path),
            "--embedding-provider",
            embedding_provider,
            "--background",
            "off",
        ]
        if embedding_provider == "local" and explicit_local_embedding_model:
            args.extend(["--embedding-model", explicit_local_embedding_model])

        self.scope = {"tenantId": "agent_procedural", "projectId": "thinking_graph"}
        self._client: CoreStdioClient | None = CoreStdioClient(self.binary, extra_args=tuple(args))
        self._client.__enter__()
        self.checks_by_id: dict[str, CognitiveCheckNode] = {}
        self.autopsy_events: list[dict[str, Any]] = []

    def close(self) -> None:
        try:
            if self._client is not None:
                self._client.__exit__(None, None, None)
                self._client = None
        finally:
            if self._temp_dir is not None:
                self._temp_dir.cleanup()
                self._temp_dir = None

    def activate_checks(self, query: str, *, limit: int = 2) -> tuple[list[CognitiveCheckNode], float]:
        if not self.checks_by_id or self._client is None:
            return [], 0.0
        t0 = time.perf_counter()
        res = self._client.call(
            "memory.retrieve",
            {
                "query": query,
                "scope": self.scope,
                "mode": "hybrid",
                "budgetTokens": 500,
                "needs": ["raw"],
                "options": {
                    "facts": False,
                    "factKeys": False,
                    "temporalHints": False,
                    "queryExpansion": "off",
                    "logRetrieval": False,
                    "logAudit": False,
                    "rerank": False,
                },
            },
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        activated: list[CognitiveCheckNode] = []
        seen: set[str] = set()
        for item in res.get("items") or []:
            txt = str(item.get("text") or "")
            m = re.search(r"CHECK_ID:(chk_\d+)", txt)
            if not m:
                continue
            cid = m.group(1)
            if cid in seen or cid not in self.checks_by_id:
                continue
            chk = self.checks_by_id[cid]
            if chk.reliability < 0.35:
                continue
            seen.add(cid)
            activated.append(chk)
            if len(activated) >= limit:
                break
        return activated, elapsed_ms

    def augment_context(
        self,
        episodic_client: CoreStdioClient | None,
        retrieved_context: str,
        activated_checks: Sequence[CognitiveCheckNode],
    ) -> tuple[str, float]:
        """Zero-LLM online augmentation: expand missing raw provenance QIDs + append compact check block."""
        if not activated_checks:
            return retrieved_context, 0.0
        t0 = time.perf_counter()
        augmented = retrieved_context

        if episodic_client is not None and any(c.requires_raw_provenance for c in activated_checks):
            # Find `q_msg_...` cited inside derived summaries/facts whose full raw turn isn't already present
            all_mentioned_msgs = list(dict.fromkeys(re.findall(r"\bq_msg_[a-zA-Z0-9_]+\b", retrieved_context)))
            expanded_lines: list[str] = []
            for mqid in all_mentioned_msgs:
                # If raw turn header `[q_msg_X] [ses_...]` is already verbatim in `<sessions>`/`<raw_evidence>`, skip
                if re.search(rf"\[{re.escape(mqid)}\]\s*\[ses_", retrieved_context):
                    continue
                try:
                    insp = episodic_client.call("memory.inspect", {"qid": mqid})
                    props = (insp.get("node") or {}).get("properties") or {}
                    content = props.get("content") or props.get("text")
                    if content and str(content).strip() not in retrieved_context:
                        expanded_lines.append(f"[{mqid}] {str(content).strip()}")
                except Exception:
                    continue
                if len(expanded_lines) >= 4:
                    break
            if expanded_lines:
                augmented += (
                    "\n\n<expanded_raw_provenance>\n"
                    + "\n".join(expanded_lines)
                    + "\n</expanded_raw_provenance>"
                )

        check_lines = [f"- [{c.title}]: {c.reader_check}" for c in activated_checks]
        augmented += (
            "\n\n<activated_thinking_checks>\n"
            + "\n".join(check_lines)
            + "\n</activated_thinking_checks>"
        )
        expand_ms = (time.perf_counter() - t0) * 1000.0
        return augmented, expand_ms

    def update_posteriors(self, activated: Sequence[CognitiveCheckNode], *, passed: bool) -> None:
        for chk in activated:
            if passed:
                chk.alpha += 1.0
            else:
                chk.beta += 0.5

    def _persist_check_node(self, chk: CognitiveCheckNode) -> None:
        assert self._client is not None
        self.checks_by_id[chk.check_id] = chk
        index_doc = (
            f"CHECK_ID:{chk.check_id} | {chk.title}\n"
            f"Triggers: {chk.trigger_signature}\n"
            f"Consolidation: {chk.consolidation_check}\n"
            f"Verification: {chk.reader_check}"
        )
        self._client.call(
            "memory.remember",
            {
                "scope": self.scope,
                "sessionId": f"thinking_node_{chk.check_id}",
                "extract": False,
                "messages": [{"role": "assistant", "content": index_doc}],
            },
        )

    def register_deterministic_check_for_offline_ci(self, probe: EmergentProbe, eval_res: ProbeEvaluation) -> CognitiveCheckNode | None:
        """Offline-CI fallback (no network LLM): induces generic template check cleanly for unit tests."""
        title = (
            "Audit Volitional Agency Versus External Constraints"
            if eval_res.failure_mode in ("fooled_by_confounder", "apophenia_hallucination")
            else "Calibrate Epistemic Provenance Against Raw Evidence"
        )
        new_tokens = _token_set(title)
        for existing in self.checks_by_id.values():
            if _jaccard(new_tokens, _token_set(existing.title)) >= 0.50:
                return existing
        cid = f"chk_{len(self.checks_by_id) + 1:02d}"
        node = CognitiveCheckNode(
            check_id=cid,
            title=title,
            trigger_signature="inferring preferences, rules, behavioral tensions, or drift across sessions",
            consolidation_check="Verify actor agency and check all episodes for boundary counter-examples before pooling.",
            reader_check="Cross-check derived claims against raw turns, discount third-party/mandated items, and calibrate epistemic_status.",
            requires_raw_provenance=True,
            learned_from_probe=probe.probe_id,
            root_cause=f"offline_ci_{eval_res.failure_mode}",
        )
        self._persist_check_node(node)
        return node

    def run_feedback_autopsy(
        self,
        *,
        episodic_client: CoreStdioClient | None,
        episodic_scope: Mapping[str, Any],
        llm_client: LlmClient | None,
        probe: EmergentProbe,
        eval_res: ProbeEvaluation,
        retrieved_context: str,
        offline_ci_mode: bool = False,
    ) -> dict[str, Any]:
        """Asynchronous post-feedback autopsy: expands graph provenance and induces a zero-leakage CognitiveCheck."""
        t0 = time.perf_counter()
        if offline_ci_mode or llm_client is None:
            chk = self.register_deterministic_check_for_offline_ci(probe, eval_res)
            evt = {
                "probeId": probe.probe_id,
                "failureMode": eval_res.failure_mode,
                "inducedCheckId": chk.check_id if chk else None,
                "autopsyDurationMs": round((time.perf_counter() - t0) * 1000.0, 2),
                "zeroLeakageVerified": True,
            }
            self.autopsy_events.append(evt)
            return evt

        # 1. Expand cited derived & raw nodes in episodic `.lattice` DB
        expanded_notes: list[str] = []
        cited_qids = list(
            dict.fromkeys(
                [
                    *re.findall(r"\bq_[a-zA-Z0-9_]+\b", " ".join(eval_res.parsed_response.cited_evidence)),
                    *re.findall(r"\bq_(?:ins|hyp|mec|rul|sum|pat|fac|prf)_[a-zA-Z0-9_]+\b", retrieved_context),
                ]
            )
        )
        if episodic_client is not None:
            for qid in cited_qids[:6]:
                try:
                    insp = episodic_client.call("memory.inspect", {"qid": qid})
                    node = insp.get("node") or {}
                    props = node.get("properties") or {}
                    txt = props.get("content") or props.get("text") or ""
                    if txt:
                        expanded_notes.append(f"CITED [{qid}] ({node.get('type')}): {str(txt)[:360]}")
                    ev_qids = list(props.get("evidenceQids") or [])
                    if props.get("evidenceQid"):
                        ev_qids.append(props["evidenceQid"])
                    for eqid in ev_qids[:4]:
                        einsp = episodic_client.call("memory.inspect", {"qid": eqid})
                        eprops = (einsp.get("node") or {}).get("properties") or {}
                        etxt = eprops.get("content") or eprops.get("text")
                        if etxt:
                            expanded_notes.append(f"  -> RAW_PROVENANCE [{eqid}]: {str(etxt)[:320]}")
                except Exception:
                    continue

            try:
                gap = episodic_client.call(
                    "memory.retrieve",
                    {
                        "query": probe.question,
                        "scope": dict(episodic_scope),
                        "mode": "hybrid",
                        "budgetTokens": 420,
                        "needs": ["raw"],
                        "options": {
                            "facts": False,
                            "queryExpansion": "off",
                            "logRetrieval": False,
                            "logAudit": False,
                            "rerank": False,
                        },
                    },
                )
                for git in (gap.get("items") or [])[:4]:
                    expanded_notes.append(f"RAW_SEARCH [{git.get('qid')}]: {str(git.get('text') or '')[:280]}")
            except Exception:
                pass

        feedback_text = build_post_turn_feedback(probe, eval_res)
        banned_words = build_banned_instance_words(probe)
        banned_preview = sorted(banned_words)[:60]

        base_prompt = (
            f"QUESTION: {probe.question}\n"
            f"WRONG_ANSWER_JSON: {json.dumps({'answer': eval_res.parsed_response.answer[:500], 'epistemic_status': eval_res.parsed_response.epistemic_status, 'confidence': eval_res.parsed_response.confidence})}\n"
            f"USER_FEEDBACK: {feedback_text}\n"
            f"FORBIDDEN_INSTANCE_WORDS (MUST NOT appear anywhere in check_title, trigger_query_signature, consolidation_check, or reader_check): {banned_preview}\n\n"
            "EXPANDED_PROVENANCE:\n" + ("\n".join(expanded_notes[:12]) or retrieved_context[:1400])
        )

        induced_obj: dict[str, Any] | None = None
        leaked: list[str] = []
        for attempt in range(3):
            prompt_now = base_prompt if attempt == 0 else (
                base_prompt
                + f"\n\nRETRY #{attempt}: Your draft leaked forbidden episode words {leaked}. "
                "Replace ALL domain-specific nouns with abstract epistemic terms!"
            )
            try:
                raw_reply = llm_client.chat_completion(
                    AUTOPSY_INDUCTION_SYSTEM_PROMPT,
                    prompt_now,
                    temperature=0.1 if attempt == 0 else 0.2,
                    json_mode=True,
                )
                cand = _parse_json_obj(raw_reply)
            except Exception:
                continue

            combined = " ".join(
                [
                    str(cand.get("check_title", "")),
                    str(cand.get("trigger_query_signature", "")),
                    str(cand.get("consolidation_check", "")),
                    str(cand.get("reader_check", "")),
                ]
            ).lower()
            present_words = set(re.findall(r"[#a-z0-9_-]{4,}", combined))
            leaked = sorted(w for w in banned_words if w in present_words)
            if not leaked:
                induced_obj = cand
                break

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if induced_obj is None:
            evt = {
                "probeId": probe.probe_id,
                "failureMode": eval_res.failure_mode,
                "inducedCheckId": None,
                "rejectedForLeakage": leaked,
                "autopsyDurationMs": elapsed_ms,
                "zeroLeakageVerified": False,
            }
            self.autopsy_events.append(evt)
            return evt

        # Deduplicate against existing checks in `thinking_graph.lattice` so graph stays compact
        cand_sig_tokens = _token_set(f"{induced_obj.get('check_title', '')} {induced_obj.get('reader_check', '')}")
        for existing in self.checks_by_id.values():
            ex_tokens = _token_set(f"{existing.title} {existing.reader_check}")
            if _jaccard(cand_sig_tokens, ex_tokens) >= 0.48:
                evt = {
                    "probeId": probe.probe_id,
                    "failureMode": eval_res.failure_mode,
                    "mergedIntoCheckId": existing.check_id,
                    "autopsyDurationMs": elapsed_ms,
                    "zeroLeakageVerified": True,
                }
                self.autopsy_events.append(evt)
                return evt

        # Cap total induced checks at 6 most-distinct checks to bound prompt token footprint
        if len(self.checks_by_id) >= 6:
            evt = {
                "probeId": probe.probe_id,
                "failureMode": eval_res.failure_mode,
                "inducedCheckId": None,
                "cappedAtMaxChecks": True,
                "autopsyDurationMs": elapsed_ms,
                "zeroLeakageVerified": True,
            }
            self.autopsy_events.append(evt)
            return evt

        cid = f"chk_{len(self.checks_by_id) + 1:02d}"
        node = CognitiveCheckNode(
            check_id=cid,
            title=str(induced_obj.get("check_title") or "Epistemic Provenance Verification").strip(),
            trigger_signature=str(induced_obj.get("trigger_query_signature") or "memory synthesis").strip(),
            consolidation_check=str(induced_obj.get("consolidation_check") or "").strip(),
            reader_check=str(induced_obj.get("reader_check") or "").strip(),
            requires_raw_provenance=bool(induced_obj.get("requires_raw_provenance", True)),
            learned_from_probe=probe.probe_id,
            root_cause=str(induced_obj.get("root_cause") or "").strip(),
        )
        self._persist_check_node(node)
        evt = {
            "probeId": probe.probe_id,
            "failureMode": eval_res.failure_mode,
            "inducedCheckId": node.check_id,
            "checkTitle": node.title,
            "autopsyDurationMs": elapsed_ms,
            "zeroLeakageVerified": True,
        }
        self.autopsy_events.append(evt)
        return evt
