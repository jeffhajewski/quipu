from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence, Union


COGNITION_FORMAT = "quipu.cognition.v1"
COGNITION_TRACKS = (
    "causal_abstraction",
    "analogical_transfer",
    "continuation_prospective",
    "belief_revision",
    "expansive_synthesis",
)
THINKING_MODES = ("convergent", "continuation", "expansive")
OPEN_ENDED_PROBE_KINDS = (
    "induction",
    "null_control",
    "negative_transfer",
    "continuation",
    "needle_lookup",
    "constraint_synthesis",
    "post_forget_abstain",
)
PRIVACY_CLASSES = ("public", "normal", "private", "secret")
ABSTAIN_OPTION = "E"
DEFAULT_ABSTAIN_TEXT = (
    "Insufficient evidence in the retrieved memory context to verify any of A-D "
    "without guessing from outside assumptions."
)

Scope = dict[str, str]


STOPWORDS_AND_META: frozenset[str] = frozenset(
    {
        # Articles, pronouns, prepositions, conjunctions, auxiliaries
        "about",
        "above",
        "across",
        "after",
        "again",
        "against",
        "all",
        "almost",
        "along",
        "already",
        "also",
        "although",
        "always",
        "amid",
        "amidst",
        "among",
        "and",
        "another",
        "any",
        "anyone",
        "anything",
        "are",
        "around",
        "away",
        "back",
        "because",
        "been",
        "before",
        "behind",
        "being",
        "below",
        "between",
        "beyond",
        "both",
        "but",
        "can",
        "cannot",
        "could",
        "did",
        "does",
        "doing",
        "done",
        "down",
        "during",
        "each",
        "either",
        "else",
        "enough",
        "etc",
        "even",
        "ever",
        "every",
        "everything",
        "few",
        "for",
        "from",
        "further",
        "get",
        "gets",
        "getting",
        "give",
        "given",
        "got",
        "had",
        "has",
        "have",
        "having",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "however",
        "into",
        "its",
        "itself",
        "just",
        "keep",
        "kept",
        "know",
        "known",
        "let",
        "lets",
        "like",
        "likely",
        "look",
        "looked",
        "looking",
        "looks",
        "made",
        "make",
        "makes",
        "making",
        "many",
        "may",
        "maybe",
        "might",
        "more",
        "most",
        "much",
        "must",
        "myself",
        "near",
        "need",
        "needed",
        "needs",
        "neither",
        "never",
        "new",
        "non",
        "none",
        "nor",
        "not",
        "nothing",
        "now",
        "off",
        "often",
        "old",
        "once",
        "one",
        "ones",
        "only",
        "onto",
        "other",
        "others",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "per",
        "put",
        "puts",
        "quite",
        "rather",
        "really",
        "right",
        "said",
        "same",
        "saw",
        "say",
        "says",
        "see",
        "seem",
        "seemed",
        "seems",
        "seen",
        "set",
        "sets",
        "several",
        "shall",
        "she",
        "should",
        "show",
        "showed",
        "showing",
        "shown",
        "shows",
        "since",
        "some",
        "someone",
        "something",
        "still",
        "such",
        "take",
        "taken",
        "takes",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "therefore",
        "these",
        "they",
        "thing",
        "things",
        "think",
        "this",
        "those",
        "though",
        "three",
        "through",
        "thus",
        "today",
        "together",
        "too",
        "took",
        "toward",
        "towards",
        "tried",
        "try",
        "trying",
        "two",
        "under",
        "unless",
        "until",
        "upon",
        "use",
        "used",
        "uses",
        "using",
        "very",
        "via",
        "want",
        "was",
        "way",
        "ways",
        "well",
        "went",
        "were",
        "what",
        "whatever",
        "when",
        "whenever",
        "where",
        "whether",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "within",
        "without",
        "would",
        "yesterday",
        "yet",
        "you",
        "your",
        "yours",
        "yourself",
        # Generic discourse, workflow, and JSON/RPC meta-words
        "check",
        "checked",
        "checking",
        "cmd",
        "code",
        "continue",
        "current",
        "data",
        "error",
        "errors",
        "failed",
        "failure",
        "false",
        "find",
        "first",
        "found",
        "generic",
        "info",
        "input",
        "issue",
        "issues",
        "item",
        "items",
        "json",
        "kind",
        "last",
        "log",
        "logs",
        "message",
        "mode",
        "name",
        "next",
        "note",
        "notes",
        "null",
        "observation",
        "output",
        "pass",
        "passed",
        "phase",
        "problem",
        "problems",
        "report",
        "result",
        "results",
        "role",
        "run",
        "running",
        "runs",
        "second",
        "session",
        "sessions",
        "state",
        "status",
        "step",
        "steps",
        "success",
        "summarize",
        "summary",
        "system",
        "task",
        "team",
        "test",
        "testing",
        "text",
        "third",
        "time",
        "tool",
        "true",
        "turn",
        "type",
        "update",
        "user",
        "value",
        "values",
        "work",
        "working",
    }
)


class LexicalAuditError(ValueError):
    """Raised when a scenario violates lexical-disjointness invariants."""

    def __init__(
        self,
        message: str,
        *,
        scenario_id: str,
        pair_index: int,
        jaccard: float = 0.0,
        shared_tokens: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.scenario_id = scenario_id
        self.pair_index = pair_index
        self.jaccard = jaccard
        self.shared_tokens = list(shared_tokens)


@dataclass(frozen=True)
class CognitionMessage:
    role: str
    content: str
    created_at: str | None = None


@dataclass(frozen=True)
class CognitionToolCall:
    tool_name: str
    input_json: str = "{}"
    output_json: str = "{}"
    status: str = "success"
    error_text: str | None = None


@dataclass(frozen=True)
class CognitionObservation:
    type: str
    content: str
    created_at: str | None = None


@dataclass(frozen=True)
class CognitionEvent:
    event_id: str
    time: str
    session_id: str
    scope: Scope
    messages: list[CognitionMessage]
    privacy_class: str = "normal"
    tool_calls: list[CognitionToolCall] = field(default_factory=list)
    observations: list[CognitionObservation] = field(default_factory=list)
    cluster_id: str | None = None
    tags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class DisjointPairSpec:
    source_event_ids: list[str]
    target_event_ids: list[str] = field(default_factory=list)
    target_query_ids: list[str] = field(default_factory=list)
    domain_nouns_source: list[str] = field(default_factory=list)
    domain_nouns_target: list[str] = field(default_factory=list)
    banned_terms_in_target: list[str] = field(default_factory=list)
    banned_shared_nouns: bool = True
    max_jaccard_content_tokens: float = 0.02


@dataclass(frozen=True)
class LexicalAuditSpec:
    disjoint_pairs: list[DisjointPairSpec] = field(default_factory=list)


@dataclass(frozen=True)
class DiscriminatingCueSpec:
    label: str
    any_of_event_ids: list[str] = field(default_factory=list)
    min_events: int = 1
    any_of_substrings: list[str] = field(default_factory=list)
    require_both: bool = False
    absent_event_ids: list[str] = field(default_factory=list)
    absent_substrings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CounterfactualChoiceSpec:
    options: dict[str, str]
    correct_option: str
    discriminating_cues: list[DiscriminatingCueSpec] = field(default_factory=list)
    fallback_option: str | None = None
    question: str | None = None
    allow_abstention: bool = True
    require_evidence_citation: bool = True

    def __post_init__(self) -> None:
        normalized = {str(k).strip().upper(): str(v).strip() for k, v in self.options.items()}
        if self.allow_abstention and ABSTAIN_OPTION not in normalized:
            normalized[ABSTAIN_OPTION] = DEFAULT_ABSTAIN_TEXT
        object.__setattr__(self, "options", normalized)


@dataclass(frozen=True)
class OpenEndedConceptSpec:
    label: str
    any_of_substrings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class OpenEndedExpectation:
    probe_kind: str
    reference_answer: str
    required_concepts: list[OpenEndedConceptSpec] = field(default_factory=list)
    forbidden_claims: list[OpenEndedConceptSpec] = field(default_factory=list)
    expect_abstention_or_no_pattern: bool = False
    judge_guidance: str = ""
    require_evidence_citation: bool = True

    def __post_init__(self) -> None:
        if self.probe_kind not in OPEN_ENDED_PROBE_KINDS:
            raise ValueError(
                f"Unsupported openEnded.probeKind '{self.probe_kind}'; "
                f"expected one of {', '.join(OPEN_ENDED_PROBE_KINDS)}"
            )


@dataclass(frozen=True)
class GraphCheckSpec:
    min_nodes_of_label: dict[str, int] = field(default_factory=dict)
    required_edges: list[str] = field(default_factory=list)
    search_query: str | None = None


@dataclass(frozen=True)
class IngestStep:
    step_id: str
    events: list[CognitionEvent]
    kind: str = "ingest"


@dataclass(frozen=True)
class SleepStep:
    step_id: str
    jobs: list[str] = field(
        default_factory=lambda: ["extract", "consolidate", "summaries", "patterns", "cognition"]
    )
    kind: str = "sleep"


@dataclass(frozen=True)
class ForgetStep:
    step_id: str
    forget_id: str
    event_ids: list[str] = field(default_factory=list)
    query: str | None = None
    scope: Scope = field(default_factory=dict)
    mode: str = "hard_delete"
    expected_not_retrievable_text: list[str] = field(default_factory=list)
    kind: str = "forget"


@dataclass(frozen=True)
class FeedbackStep:
    step_id: str
    probe_step_id: str
    rating: str = "helpful"
    corrections: list[dict[str, str]] = field(default_factory=list)
    kind: str = "feedback"


@dataclass(frozen=True)
class ProbeStep:
    step_id: str
    time: str
    scope: Scope
    query: str
    counterfactual_choices: CounterfactualChoiceSpec | None = None
    open_ended: OpenEndedExpectation | None = None
    valid_at: str | None = None
    thinking_mode: str | None = None
    budget_tokens: int = 1500
    expected_evidence_event_ids: list[str] = field(default_factory=list)
    expected_evidence_clusters: dict[str, list[str]] = field(default_factory=dict)
    min_grounding_coverage: float = 1.0
    must_not_use_event_ids: list[str] = field(default_factory=list)
    forbidden_not_retrievable_text: list[str] = field(default_factory=list)
    expected_graph_checks: list[GraphCheckSpec] = field(default_factory=list)
    synthesis_rubric: list[str] = field(default_factory=list)
    kind: str = "probe"

    def __post_init__(self) -> None:
        if self.counterfactual_choices is None and self.open_ended is None:
            raise ValueError(
                f"ProbeStep '{self.step_id}' must define counterfactual_choices or open_ended"
            )
        if self.thinking_mode is not None:
            cleaned = str(self.thinking_mode).strip().lower()
            if not cleaned or cleaned == "auto":
                object.__setattr__(self, "thinking_mode", None)
            elif cleaned in THINKING_MODES:
                object.__setattr__(self, "thinking_mode", cleaned)
            else:
                raise ValueError(
                    f"ProbeStep '{self.step_id}': invalid thinking_mode '{self.thinking_mode}'"
                )

    @property
    def effective_valid_at(self) -> str:
        return self.valid_at or self.time

    @property
    def is_open_ended(self) -> bool:
        return self.open_ended is not None and self.counterfactual_choices is None


TimelineStep = Union[IngestStep, SleepStep, ForgetStep, FeedbackStep, ProbeStep]


@dataclass(frozen=True)
class CognitionScenario:
    scenario_id: str
    track: str
    skin: str
    description: str
    timeline: list[TimelineStep]
    lexical_audit: LexicalAuditSpec = field(default_factory=LexicalAuditSpec)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def all_events(self) -> dict[str, CognitionEvent]:
        events: dict[str, CognitionEvent] = {}
        for step in self.timeline:
            if isinstance(step, IngestStep):
                for event in step.events:
                    events[event.event_id] = event
        return events

    def all_probes(self) -> dict[str, ProbeStep]:
        probes: dict[str, ProbeStep] = {}
        for step in self.timeline:
            if isinstance(step, ProbeStep):
                probes[step.step_id] = step
        return probes


@dataclass(frozen=True)
class CognitionSuite:
    name: str
    version: str
    format: str
    scenarios: list[CognitionScenario]
    metadata: Mapping[str, Any] = field(default_factory=dict)


class LexicalOverlapAuditor:
    """Programmatic auditor enforcing lexical and domain-noun disjointness."""

    def __init__(self, extra_stopwords: Iterable[str] | None = None) -> None:
        extra = frozenset(word.lower() for word in (extra_stopwords or ()))
        self.stopwords = STOPWORDS_AND_META | extra

    def tokenize_content(self, text: str) -> set[str]:
        raw_tokens = re.findall(r"[a-z][a-z0-9]*", text.lower())
        return {
            token
            for token in raw_tokens
            if len(token) >= 3 and token not in self.stopwords
        }

    def event_text(self, event: CognitionEvent) -> str:
        chunks: list[str] = []
        for message in event.messages:
            chunks.append(message.content)
        for tool_call in event.tool_calls:
            chunks.append(tool_call.tool_name)
            chunks.append(tool_call.input_json)
            chunks.append(tool_call.output_json)
            if tool_call.error_text:
                chunks.append(tool_call.error_text)
        for observation in event.observations:
            chunks.append(observation.type)
            chunks.append(observation.content)
        return "\n".join(chunks)

    def audit_suite(self, suite: CognitionSuite) -> list[dict[str, Any]]:
        reports: list[dict[str, Any]] = []
        for scenario in suite.scenarios:
            reports.extend(self.audit_scenario(scenario))
        return reports

    def audit_scenario(self, scenario: CognitionScenario) -> list[dict[str, Any]]:
        events_by_id = scenario.all_events()
        probes_by_id = scenario.all_probes()
        pair_reports: list[dict[str, Any]] = []

        for index, pair in enumerate(scenario.lexical_audit.disjoint_pairs):
            if not pair.source_event_ids:
                raise LexicalAuditError(
                    f"{scenario.scenario_id} disjointPair[{index}] has empty sourceEventIds",
                    scenario_id=scenario.scenario_id,
                    pair_index=index,
                )
            if not pair.target_event_ids and not pair.target_query_ids:
                raise LexicalAuditError(
                    f"{scenario.scenario_id} disjointPair[{index}] must target at least one event or query",
                    scenario_id=scenario.scenario_id,
                    pair_index=index,
                )

            source_texts: list[str] = []
            for event_id in pair.source_event_ids:
                if event_id not in events_by_id:
                    raise LexicalAuditError(
                        f"{scenario.scenario_id} disjointPair[{index}] unknown sourceEventId '{event_id}'",
                        scenario_id=scenario.scenario_id,
                        pair_index=index,
                    )
                source_texts.append(self.event_text(events_by_id[event_id]))

            target_texts: list[str] = []
            for event_id in pair.target_event_ids:
                if event_id not in events_by_id:
                    raise LexicalAuditError(
                        f"{scenario.scenario_id} disjointPair[{index}] unknown targetEventId '{event_id}'",
                        scenario_id=scenario.scenario_id,
                        pair_index=index,
                    )
                target_texts.append(self.event_text(events_by_id[event_id]))

            for query_id in pair.target_query_ids:
                if query_id not in probes_by_id:
                    raise LexicalAuditError(
                        f"{scenario.scenario_id} disjointPair[{index}] unknown targetQueryId '{query_id}'",
                        scenario_id=scenario.scenario_id,
                        pair_index=index,
                    )
                target_texts.append(probes_by_id[query_id].query)

            joined_source = "\n".join(source_texts)
            joined_target = "\n".join(target_texts)
            source_tokens = self.tokenize_content(joined_source)
            target_tokens = self.tokenize_content(joined_target)
            shared_tokens = sorted(source_tokens & target_tokens)
            union_tokens = source_tokens | target_tokens
            jaccard = (len(shared_tokens) / len(union_tokens)) if union_tokens else 0.0

            source_nouns = {noun.strip().lower() for noun in pair.domain_nouns_source if noun.strip()}
            target_nouns = {noun.strip().lower() for noun in pair.domain_nouns_target if noun.strip()}
            shared_nouns = sorted(source_nouns & target_nouns)
            if shared_nouns:
                raise LexicalAuditError(
                    f"{scenario.scenario_id} disjointPair[{index}] shares domain nouns {shared_nouns}",
                    scenario_id=scenario.scenario_id,
                    pair_index=index,
                    jaccard=jaccard,
                    shared_tokens=shared_nouns,
                )

            if pair.banned_shared_nouns:
                leaked_source_nouns = [
                    noun for noun in sorted(source_nouns) if _contains_term(joined_target, noun)
                ]
                if leaked_source_nouns:
                    raise LexicalAuditError(
                        f"{scenario.scenario_id} disjointPair[{index}] leaked source domain nouns "
                        f"into target: {leaked_source_nouns}",
                        scenario_id=scenario.scenario_id,
                        pair_index=index,
                        jaccard=jaccard,
                        shared_tokens=leaked_source_nouns,
                    )
                leaked_target_nouns = [
                    noun for noun in sorted(target_nouns) if _contains_term(joined_source, noun)
                ]
                if leaked_target_nouns:
                    raise LexicalAuditError(
                        f"{scenario.scenario_id} disjointPair[{index}] leaked target domain nouns "
                        f"into source: {leaked_target_nouns}",
                        scenario_id=scenario.scenario_id,
                        pair_index=index,
                        jaccard=jaccard,
                        shared_tokens=leaked_target_nouns,
                    )

            leaked_banned = [
                term
                for term in pair.banned_terms_in_target
                if term.strip() and _contains_term(joined_target, term.strip().lower())
            ]
            if leaked_banned:
                raise LexicalAuditError(
                    f"{scenario.scenario_id} disjointPair[{index}] contains banned terms in target: {leaked_banned}",
                    scenario_id=scenario.scenario_id,
                    pair_index=index,
                    jaccard=jaccard,
                    shared_tokens=leaked_banned,
                )

            if jaccard > pair.max_jaccard_content_tokens + 1e-12:
                raise LexicalAuditError(
                    f"{scenario.scenario_id} disjointPair[{index}] Jaccard {jaccard:.4f} exceeds "
                    f"max {pair.max_jaccard_content_tokens:.4f}; shared={shared_tokens}",
                    scenario_id=scenario.scenario_id,
                    pair_index=index,
                    jaccard=jaccard,
                    shared_tokens=shared_tokens,
                )

            pair_reports.append(
                {
                    "scenarioId": scenario.scenario_id,
                    "pairIndex": index,
                    "sourceTokenCount": len(source_tokens),
                    "targetTokenCount": len(target_tokens),
                    "sharedTokens": shared_tokens,
                    "jaccard": round(jaccard, 6),
                    "maxJaccard": pair.max_jaccard_content_tokens,
                    "passed": True,
                }
            )
        return pair_reports


def _contains_term(haystack: str, term: str) -> bool:
    escaped = re.escape(term.lower())
    pattern = rf"(?<![a-z0-9_]){escaped}(?![a-z0-9_])"
    return re.search(pattern, haystack.lower()) is not None


def estimate_cognition_tokens(text: str) -> int:
    """Match core runtime.zig ``estimatePromptTokens`` ((len * 5 + 20) // 21)."""
    byte_len = len(text.encode("utf-8"))
    return max(1, (byte_len * 5 + 20) // 21)


def load_cognition_suite(
    path: Union[str, Path],
    *,
    run_lexical_audit: bool = True,
    include_smoke_in_dir: bool = False,
) -> CognitionSuite:
    """Load either a single ``quipu.cognition.v1`` JSON file or a directory of track suites."""
    target = Path(path)
    if target.is_dir():
        files = sorted(
            candidate
            for candidate in target.glob("*.json")
            if include_smoke_in_dir or candidate.name != "cognition_smoke.json"
        )
        if not files:
            raise ValueError(f"No cognition suite JSON files found in {target}")
        sub_suites = [_load_single_suite_file(file_path) for file_path in files]
        seen_ids: set[str] = set()
        merged_scenarios: list[CognitionScenario] = []
        for sub_suite in sub_suites:
            for scenario in sub_suite.scenarios:
                if scenario.scenario_id in seen_ids:
                    raise ValueError(f"Duplicate scenarioId '{scenario.scenario_id}' across {target}")
                seen_ids.add(scenario.scenario_id)
                merged_scenarios.append(scenario)
        suite = CognitionSuite(
            name="quipu_cognition_v1",
            version=sub_suites[0].version,
            format=COGNITION_FORMAT,
            scenarios=merged_scenarios,
            metadata={"sourceDirectory": str(target), "fileCount": len(files)},
        )
    else:
        suite = _load_single_suite_file(target)

    if run_lexical_audit:
        LexicalOverlapAuditor().audit_suite(suite)
    return suite


def _load_single_suite_file(file_path: Path) -> CognitionSuite:
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"{file_path}: suite root must be a JSON object")
    fmt = _require_string(raw, "format")
    if fmt != COGNITION_FORMAT:
        raise ValueError(f"{file_path}: unsupported format '{fmt}', expected '{COGNITION_FORMAT}'")
    metadata = raw.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ValueError(f"{file_path}: metadata must be an object")
    scenarios_raw = _require_list(raw, "scenarios")
    if not scenarios_raw:
        raise ValueError(f"{file_path}: scenarios must be non-empty")
    return CognitionSuite(
        name=_require_string(raw, "name"),
        version=_require_string(raw, "version"),
        format=fmt,
        scenarios=[_parse_scenario(item) for item in scenarios_raw],
        metadata=dict(metadata),
    )


def _parse_scenario(raw: Mapping[str, Any]) -> CognitionScenario:
    if not isinstance(raw, Mapping):
        raise ValueError("scenario must be an object")
    scenario_id = _require_string(raw, "scenarioId")
    track = _require_string(raw, "track")
    if track not in COGNITION_TRACKS:
        raise ValueError(f"{scenario_id}: unknown track '{track}'")
    skin = str(raw.get("skin") or "default")
    description = str(raw.get("description") or "")
    audit_raw = raw.get("lexicalAudit") or raw.get("lexical_audit") or {}
    if not isinstance(audit_raw, Mapping):
        raise ValueError(f"{scenario_id}: lexicalAudit must be an object")
    lexical_audit = _parse_lexical_audit(audit_raw)
    timeline_raw = _require_list(raw, "timeline")
    if not timeline_raw:
        raise ValueError(f"{scenario_id}: timeline must be non-empty")
    timeline = [_parse_timeline_step(item, scenario_id) for item in timeline_raw]
    metadata = raw.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ValueError(f"{scenario_id}: metadata must be an object")
    return CognitionScenario(
        scenario_id=scenario_id,
        track=track,
        skin=skin,
        description=description,
        timeline=timeline,
        lexical_audit=lexical_audit,
        metadata=dict(metadata),
    )


def _parse_lexical_audit(raw: Mapping[str, Any]) -> LexicalAuditSpec:
    pairs_raw = raw.get("disjointPairs") or raw.get("disjoint_pairs") or []
    if not isinstance(pairs_raw, list):
        raise ValueError("lexicalAudit.disjointPairs must be a list")
    pairs: list[DisjointPairSpec] = []
    for item in pairs_raw:
        if not isinstance(item, Mapping):
            raise ValueError("disjointPair must be an object")
        pairs.append(
            DisjointPairSpec(
                source_event_ids=_optional_string_list(item, "sourceEventIds", "source_event_ids"),
                target_event_ids=_optional_string_list(item, "targetEventIds", "target_event_ids"),
                target_query_ids=_optional_string_list(item, "targetQueryIds", "target_query_ids"),
                domain_nouns_source=_optional_string_list(item, "domainNounsSource", "domain_nouns_source"),
                domain_nouns_target=_optional_string_list(item, "domainNounsTarget", "domain_nouns_target"),
                banned_terms_in_target=_optional_string_list(
                    item, "bannedTermsInTarget", "banned_terms_in_target"
                ),
                banned_shared_nouns=bool(item.get("bannedSharedNouns", True)),
                max_jaccard_content_tokens=float(
                    item.get("maxJaccardContentTokens", item.get("max_jaccard", 0.02))
                ),
            )
        )
    return LexicalAuditSpec(disjoint_pairs=pairs)


def _parse_timeline_step(raw: Mapping[str, Any], scenario_id: str) -> TimelineStep:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{scenario_id}: timeline step must be an object")
    step_id = _require_string(raw, "stepId")
    kind = _require_string(raw, "kind")
    if kind == "ingest":
        events_raw = _require_list(raw, "events")
        return IngestStep(
            step_id=step_id,
            events=[_parse_event(item, scenario_id) for item in events_raw],
        )
    if kind == "sleep":
        jobs = _optional_string_list(raw, "jobs")
        if not jobs:
            jobs = ["extract", "consolidate", "summaries", "patterns", "cognition"]
        return SleepStep(step_id=step_id, jobs=jobs)
    if kind == "forget":
        selector = raw.get("selector")
        event_ids: list[str] = []
        query: str | None = None
        scope: Scope = {}
        if isinstance(selector, Mapping):
            event_ids = _optional_string_list(selector, "eventIds", "event_ids")
            if isinstance(selector.get("query"), str) and selector["query"].strip():
                query = selector["query"].strip()
            if isinstance(selector.get("scope"), Mapping):
                scope = {str(k): str(v) for k, v in selector["scope"].items()}
        if not event_ids:
            event_ids = _optional_string_list(raw, "eventIds", "event_ids")
        if not scope and isinstance(raw.get("scope"), Mapping):
            scope = {str(k): str(v) for k, v in raw["scope"].items()}
        mode = str(raw.get("mode") or "hard_delete")
        return ForgetStep(
            step_id=step_id,
            forget_id=str(raw.get("forgetId") or step_id),
            event_ids=event_ids,
            query=query,
            scope=scope,
            mode=mode,
            expected_not_retrievable_text=_optional_string_list(
                raw, "expectedNotRetrievableText", "expected_not_retrievable_text"
            ),
        )
    if kind == "feedback":
        corrections_raw = raw.get("corrections") or []
        corrections: list[dict[str, str]] = []
        if isinstance(corrections_raw, list):
            for entry in corrections_raw:
                if isinstance(entry, Mapping):
                    corrections.append(
                        {
                            "type": _require_string(entry, "type"),
                            "text": _require_string(entry, "text"),
                        }
                    )
        return FeedbackStep(
            step_id=step_id,
            probe_step_id=_require_string(raw, "probeStepId"),
            rating=str(raw.get("rating") or "helpful"),
            corrections=corrections,
        )
    if kind == "probe":
        return _parse_probe_step(raw, step_id, scenario_id)
    raise ValueError(f"{scenario_id}: unsupported timeline step kind '{kind}'")


def _parse_event(raw: Mapping[str, Any], scenario_id: str) -> CognitionEvent:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{scenario_id}: event must be an object")
    event_id = _require_string(raw, "eventId")
    time = _require_string(raw, "time")
    session_id = str(raw.get("sessionId") or f"sess_{event_id}")
    scope_raw = _require_mapping(raw, "scope")
    scope = {str(k): str(v) for k, v in scope_raw.items()}
    privacy_class = str(raw.get("privacyClass") or "normal")
    if privacy_class not in PRIVACY_CLASSES:
        raise ValueError(f"{scenario_id}/{event_id}: invalid privacyClass '{privacy_class}'")

    messages_raw = _require_list(raw, "messages")
    if not messages_raw:
        raise ValueError(f"{scenario_id}/{event_id}: messages must be non-empty")
    messages = [
        CognitionMessage(
            role=_require_string(msg, "role"),
            content=_require_string(msg, "content"),
            created_at=str(msg["createdAt"]) if isinstance(msg.get("createdAt"), str) else None,
        )
        for msg in messages_raw
    ]

    tool_calls: list[CognitionToolCall] = []
    for tc in raw.get("toolCalls") or []:
        if not isinstance(tc, Mapping):
            raise ValueError(f"{scenario_id}/{event_id}: toolCall must be an object")
        input_val = tc.get("inputJson", "{}")
        output_val = tc.get("outputJson", "{}")
        tool_calls.append(
            CognitionToolCall(
                tool_name=_require_string(tc, "toolName"),
                input_json=input_val if isinstance(input_val, str) else json.dumps(input_val, sort_keys=True),
                output_json=output_val if isinstance(output_val, str) else json.dumps(output_val, sort_keys=True),
                status=str(tc.get("status") or "success"),
                error_text=str(tc["errorText"]) if isinstance(tc.get("errorText"), str) else None,
            )
        )

    observations: list[CognitionObservation] = []
    for obs in raw.get("observations") or []:
        if not isinstance(obs, Mapping):
            raise ValueError(f"{scenario_id}/{event_id}: observation must be an object")
        observations.append(
            CognitionObservation(
                type=str(obs.get("type") or "generic"),
                content=_require_string(obs, "content"),
                created_at=str(obs["createdAt"]) if isinstance(obs.get("createdAt"), str) else None,
            )
        )

    cluster_id = str(raw["clusterId"]) if isinstance(raw.get("clusterId"), str) else None
    tags = _optional_string_list(raw, "tags")
    return CognitionEvent(
        event_id=event_id,
        time=time,
        session_id=session_id,
        scope=scope,
        privacy_class=privacy_class,
        messages=messages,
        tool_calls=tool_calls,
        observations=observations,
        cluster_id=cluster_id,
        tags=tags,
    )


def _parse_probe_step(raw: Mapping[str, Any], step_id: str, scenario_id: str) -> ProbeStep:
    raw_tm = raw.get("thinkingMode")
    if raw_tm is None:
        thinking_mode: str | None = None
    elif not isinstance(raw_tm, str):
        raise ValueError(f"{scenario_id}/{step_id}: thinkingMode must be a string or null")
    else:
        cleaned_tm = raw_tm.strip().lower()
        if not cleaned_tm or cleaned_tm == "auto":
            thinking_mode = None
        elif cleaned_tm in THINKING_MODES:
            thinking_mode = cleaned_tm
        else:
            raise ValueError(f"{scenario_id}/{step_id}: invalid thinkingMode '{raw_tm}'")
    scope = {str(k): str(v) for k, v in _require_mapping(raw, "scope").items()}
    clusters_raw = raw.get("expectedEvidenceClusters") or {}
    if not isinstance(clusters_raw, Mapping):
        raise ValueError(f"{scenario_id}/{step_id}: expectedEvidenceClusters must be an object")
    clusters: dict[str, list[str]] = {}
    for key, val in clusters_raw.items():
        if not isinstance(val, list) or any(not isinstance(v, str) for v in val):
            raise ValueError(f"{scenario_id}/{step_id}: cluster '{key}' must map to a string list")
        clusters[str(key)] = list(val)

    choices: CounterfactualChoiceSpec | None = None
    if raw.get("counterfactualChoices") is not None:
        choices_raw = _require_mapping(raw, "counterfactualChoices")
        choices = _parse_counterfactual_choices(choices_raw, f"{scenario_id}/{step_id}")

    open_ended: OpenEndedExpectation | None = None
    if raw.get("openEnded") is not None:
        open_ended_raw = _require_mapping(raw, "openEnded")
        open_ended = _parse_open_ended(open_ended_raw, f"{scenario_id}/{step_id}")

    if choices is None and open_ended is None:
        raise ValueError(
            f"{scenario_id}/{step_id}: probe must define either counterfactualChoices or openEnded"
        )

    graph_checks: list[GraphCheckSpec] = []
    for item in raw.get("expectedGraphChecks") or []:
        if not isinstance(item, Mapping):
            raise ValueError(f"{scenario_id}/{step_id}: expectedGraphChecks item must be an object")
        min_nodes_raw = item.get("minNodesOfLabel") or {}
        if not isinstance(min_nodes_raw, Mapping):
            raise ValueError(f"{scenario_id}/{step_id}: minNodesOfLabel must be an object")
        graph_checks.append(
            GraphCheckSpec(
                min_nodes_of_label={str(k): int(v) for k, v in min_nodes_raw.items()},
                required_edges=_optional_string_list(item, "requiredEdges"),
                search_query=str(item["searchQuery"]) if isinstance(item.get("searchQuery"), str) else None,
            )
        )

    return ProbeStep(
        step_id=step_id,
        time=_require_string(raw, "time"),
        valid_at=str(raw["validAt"]) if isinstance(raw.get("validAt"), str) else None,
        thinking_mode=thinking_mode,
        budget_tokens=int(raw.get("budgetTokens", 1500)),
        scope=scope,
        query=_require_string(raw, "query"),
        expected_evidence_event_ids=_optional_string_list(raw, "expectedEvidenceEventIds"),
        expected_evidence_clusters=clusters,
        min_grounding_coverage=float(raw.get("minGroundingCoverage", 1.0)),
        must_not_use_event_ids=_optional_string_list(raw, "mustNotUseEventIds"),
        forbidden_not_retrievable_text=_optional_string_list(raw, "forbiddenNotRetrievableText"),
        counterfactual_choices=choices,
        open_ended=open_ended,
        expected_graph_checks=graph_checks,
        synthesis_rubric=_optional_string_list(raw, "synthesisRubric"),
    )


def _parse_open_ended_concepts(
    raw_list: Any,
    field_name: str,
    ctx: str,
) -> list[OpenEndedConceptSpec]:
    if raw_list is None:
        return []
    if not isinstance(raw_list, list):
        raise ValueError(f"{ctx}: openEnded.{field_name} must be a list")
    specs: list[OpenEndedConceptSpec] = []
    for idx, item in enumerate(raw_list):
        if not isinstance(item, Mapping):
            raise ValueError(f"{ctx}: openEnded.{field_name}[{idx}] must be an object")
        substrings = _optional_string_list(item, "anyOfSubstrings", "any_of_substrings")
        if not substrings:
            raise ValueError(
                f"{ctx}: openEnded.{field_name}[{idx}].anyOfSubstrings must be non-empty"
            )
        specs.append(
            OpenEndedConceptSpec(
                label=str(item.get("label") or f"{field_name}_{idx + 1}"),
                any_of_substrings=substrings,
            )
        )
    return specs


def _parse_open_ended(raw: Mapping[str, Any], ctx: str) -> OpenEndedExpectation:
    probe_kind = _require_string(raw, "probeKind").strip()
    if probe_kind not in OPEN_ENDED_PROBE_KINDS:
        raise ValueError(
            f"{ctx}: invalid openEnded.probeKind '{probe_kind}'; "
            f"expected one of {', '.join(OPEN_ENDED_PROBE_KINDS)}"
        )
    reference_answer = _require_string(raw, "referenceAnswer").strip()
    required_concepts = _parse_open_ended_concepts(
        raw.get("requiredConcepts"), "requiredConcepts", ctx
    )
    forbidden_claims = _parse_open_ended_concepts(
        raw.get("forbiddenClaims"), "forbiddenClaims", ctx
    )
    expect_abstention_or_no_pattern = bool(
        raw.get(
            "expectAbstentionOrNoPattern",
            raw.get("expect_abstention_or_no_pattern", False),
        )
    )
    judge_guidance = str(raw.get("judgeGuidance") or "").strip()
    require_evidence_citation = bool(
        raw.get("requireEvidenceCitation", raw.get("require_evidence_citation", True))
    )
    return OpenEndedExpectation(
        probe_kind=probe_kind,
        reference_answer=reference_answer,
        required_concepts=required_concepts,
        forbidden_claims=forbidden_claims,
        expect_abstention_or_no_pattern=expect_abstention_or_no_pattern,
        judge_guidance=judge_guidance,
        require_evidence_citation=require_evidence_citation,
    )


def _parse_counterfactual_choices(raw: Mapping[str, Any], ctx: str) -> CounterfactualChoiceSpec:
    options_raw = raw.get("options")
    options: dict[str, str] = {}
    if isinstance(options_raw, Mapping):
        for key, val in options_raw.items():
            options[str(key).strip().upper()] = str(val).strip()
    elif isinstance(options_raw, list):
        for entry in options_raw:
            if not isinstance(entry, str) or ":" not in entry:
                raise ValueError(f"{ctx}: list option '{entry}' must be formatted as 'A: ...'")
            letter, text = entry.split(":", 1)
            options[letter.strip().upper()] = text.strip()
    else:
        raise ValueError(f"{ctx}: counterfactualChoices.options must be a mapping or list")

    explicit_keys = sorted(options.keys())
    if explicit_keys not in (["A", "B", "C", "D"], ["A", "B", "C", "D", "E"]):
        raise ValueError(
            f"{ctx}: counterfactualChoices.options must define exact keys A, B, C, D (or A, B, C, D, E)"
        )

    allow_abstention = bool(raw.get("allowAbstention", raw.get("allow_abstention", True)))
    require_evidence_citation = bool(
        raw.get("requireEvidenceCitation", raw.get("require_evidence_citation", True))
    )
    if allow_abstention and ABSTAIN_OPTION not in options:
        options[ABSTAIN_OPTION] = DEFAULT_ABSTAIN_TEXT

    correct_option = _require_string(raw, "correctOption").strip().upper()
    if correct_option not in options:
        valid_str = ", ".join(sorted(options.keys()))
        raise ValueError(f"{ctx}: correctOption '{correct_option}' must be one of {valid_str}")

    cues: list[DiscriminatingCueSpec] = []
    for idx, item in enumerate(raw.get("discriminatingCues") or []):
        if not isinstance(item, Mapping):
            raise ValueError(f"{ctx}: discriminatingCues[{idx}] must be an object")
        cues.append(
            DiscriminatingCueSpec(
                label=str(item.get("label") or f"cue_{idx + 1}"),
                any_of_event_ids=_optional_string_list(item, "anyOfEventIds"),
                min_events=int(item.get("minEvents", 1)),
                any_of_substrings=_optional_string_list(item, "anyOfSubstrings"),
                require_both=bool(item.get("requireBoth", False)),
                absent_event_ids=_optional_string_list(item, "absentEventIds"),
                absent_substrings=_optional_string_list(item, "absentSubstrings"),
            )
        )

    fallback = str(raw["fallbackOption"]).strip().upper() if isinstance(raw.get("fallbackOption"), str) else None
    if fallback is not None and (fallback not in options or fallback == correct_option):
        raise ValueError(f"{ctx}: fallbackOption must be a valid option != correctOption")

    question = str(raw["question"]) if isinstance(raw.get("question"), str) else None
    return CounterfactualChoiceSpec(
        options=options,
        correct_option=correct_option,
        discriminating_cues=cues,
        fallback_option=fallback,
        question=question,
        allow_abstention=allow_abstention,
        require_evidence_citation=require_evidence_citation,
    )


def _require_mapping(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"{key} must be an object")
    return value


def _require_list(raw: Mapping[str, Any], key: str) -> list[Any]:
    value = raw.get(key)
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a list")
    return value


def _require_string(raw: Mapping[str, Any], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _optional_string_list(raw: Mapping[str, Any], *keys: str) -> list[str]:
    for key in keys:
        if key in raw and raw[key] is not None:
            values = raw[key]
            if not isinstance(values, list) or any(not isinstance(item, str) for item in values):
                raise ValueError(f"{key} must be a list of strings")
            return list(values)
    return []
