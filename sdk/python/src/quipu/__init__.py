from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
import os
import re
import select
import socket
import subprocess
import threading
from typing import Any, Callable, Dict, Literal, Mapping, Optional, Sequence, TypedDict
from urllib.error import HTTPError
from urllib.request import Request, urlopen


JsonRpcTransport = Callable[[Mapping[str, Any]], Mapping[str, Any]]

ThinkingMode = Literal["auto", "convergent", "continuation", "expansive", "aggregative"]
CacheLayout = Literal["single", "two_tier"]
QueryExpansionMode = Literal["off", "rules", "llm"]
EmbeddingProvider = Literal["hash", "local", "ollama", "openai", "openrouter", "openai-compatible"]
CognitionMode = Literal["auto", "llm_only", "llm-only", "deterministic"]
MetathinkMode = Literal["auto", "llm", "llm_only", "llm-only", "deterministic"]
MemoryItemType = Literal[
    "raw",
    "message",
    "episode",
    "memory_card",
    "fact",
    "preference",
    "procedure",
    "core",
    "summary",
    "entity",
    "assertion",
    "pattern",
    "mechanism",
    "hypothesis",
    "causal_rule",
    "playbook",
    "contradiction",
    "inquiry",
    "observation",
    "tool",
]


class QuipuScope(TypedDict, total=False):
    tenantId: Optional[str]
    userId: Optional[str]
    agentId: Optional[str]
    projectId: Optional[str]


class MessageInput(TypedDict, total=False):
    role: str
    content: str
    createdAt: str


class ToolCallRecord(TypedDict, total=False):
    toolName: str
    name: str
    inputJson: str
    outputJson: str
    status: str
    errorText: Optional[str]
    createdAt: str


class ObservationRecord(TypedDict, total=False):
    content: str
    text: str
    type: str
    createdAt: str


class TimeFilter(TypedDict, total=False):
    validAt: Optional[str]
    eventWindowStart: Optional[str]
    eventWindowEnd: Optional[str]
    eventStart: Optional[str]
    eventEnd: Optional[str]


class RetrieveOptions(TypedDict, total=False):
    includeEvidence: bool
    includeDebug: bool
    logTrace: bool
    logRetrieval: bool
    logAudit: bool
    abstainIfWeak: bool
    temporalHints: bool
    factKeys: bool
    facts: bool
    format: Literal["prompt", "json"]
    rerank: bool
    rerankCandidates: int
    queryExpansion: QueryExpansionMode
    thinkingMode: ThinkingMode
    cacheLayout: CacheLayout
    salienceThreshold: float
    twoHop: bool


class AnswerOptions(RetrieveOptions, total=False):
    readerReasoning: bool
    fallbackDeterministic: bool
    llmProvider: str
    llmModel: str
    llmUrl: str


class FeedbackCorrection(TypedDict):
    type: str
    text: str


class SleepRunParams(TypedDict, total=False):
    scope: QuipuScope
    mode: CognitionMode
    waves: int
    metathink: bool
    owner: str
    branchId: str


class MetathinkRunParams(TypedDict, total=False):
    scope: QuipuScope
    mode: MetathinkMode
    limit: int
    branchId: str


class WorldSyncParams(TypedDict, total=False):
    scope: QuipuScope
    workspaceRoot: Optional[str]
    paths: list[str]
    filePaths: list[str]
    gitHead: Optional[str]
    commitSha: Optional[str]
    mode: str
    dryRun: bool
    limit: int
    branchId: str


class AggregateParams(TypedDict, total=False):
    query: str
    scope: QuipuScope
    slotKey: str
    subject: str
    attribute: str
    label: str
    labels: list[str]
    operation: str
    op: str
    groupBy: str
    time: TimeFilter
    mode: Literal["fts", "vector", "hybrid", "graph"]
    limit: int
    includeEvidence: bool
    includeSuperseded: bool
    includeDebug: bool
    branchId: str


class CartridgeExportParams(TypedDict, total=False):
    outputPath: str
    path: str
    name: str
    description: str
    version: str
    scope: QuipuScope
    labels: list[str]
    includeRaw: bool
    includeEpisodes: bool
    maxPrivacyClass: Literal["public", "normal", "private", "secret"]
    privacyMax: Literal["public", "normal", "private", "secret"]
    encryptionKey: str
    overwrite: bool
    branchId: str


class CartridgeListParams(TypedDict, total=False):
    scope: QuipuScope


class PreflightParams(TypedDict, total=False):
    scope: QuipuScope
    intent: str
    toolName: str
    command: str
    filePaths: list[str]
    stateTags: list[str]
    limit: int
    branchId: str


class ZoomParams(TypedDict, total=False):
    qid: str
    depth: int
    limit: int
    branchId: str


class BranchCreateParams(TypedDict, total=False):
    name: str
    note: str
    parentBranchId: Optional[str]


class BranchAbortParams(TypedDict, total=False):
    branchId: str
    distillFailure: bool
    scope: QuipuScope
    hypothesis: str
    rejectionReason: str
    wakeTriggers: list[str]
    evidenceText: str


class VerifyParams(TypedDict, total=False):
    leaks: bool


class SynapseEdgeState(TypedDict, total=False):
    alpha: float
    beta: float
    excitatoryCount: int
    inhibitoryCount: int
    clusterHashes: list[int]
    evidenceQids: list[str]
    updatedAt: Optional[str]


@dataclass(frozen=True)
class QuipuLaunchOptions:
    """Configuration for spawning a local `quipu serve-stdio` or `quipu dashboard` process."""

    binary: str = "quipu"
    db_path: Optional[str] = None
    socket_path: Optional[str] = None
    embedding_provider: Optional[str] = None
    embedding_model: Optional[str] = None
    embedding_url: Optional[str] = None
    embedding_api_key: Optional[str] = None
    vector_dimensions: Optional[int] = None
    reranker_url: Optional[str] = None
    reranker_model: Optional[str] = None
    reranker_api_key: Optional[str] = None
    encryption_key: Optional[str] = None
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None
    llm_base_url: Optional[str] = None
    llm_api_key: Optional[str] = None
    cognition_mode: Optional[str] = None
    background: Optional[bool] = None
    consolidate: Optional[bool] = None
    mounts: Optional[Sequence[str]] = None
    workspace_root: Optional[str] = None
    read_only: bool = False

MAX_SOCKET_PATH_BYTES = 100
DEFAULT_TIMEOUT_SECONDS = 120.0
QID_PATTERN = re.compile(r"^q_[a-z0-9]+_[A-Za-z0-9_-]+$")

ERROR_CODES = {
    "invalid_request",
    "unauthorized",
    "forbidden",
    "not_found",
    "conflict",
    "provider_error",
    "embedding_error",
    "llm_error",
    "storage_error",
    "schema_error",
    "migration_required",
    "version_mismatch",
    "rate_limited",
    "cancelled",
    "internal_error",
}

SUPPORTED_METHODS = {
    "system.health",
    "system.verify",
    "memory.remember",
    "memory.retrieve",
    "memory.answer",
    "memory.search",
    "memory.inspect",
    "memory.forget",
    "memory.feedback",
    "memory.core.get",
    "memory.core.update",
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

SCOPE_KEYS = {"tenantId", "userId", "agentId", "projectId"}
NEEDS = {"core", "current_facts", "preferences", "procedural", "recent_episodes", "raw"}


class QuipuProtocolError(ValueError):
    """Raised when client input does not match the public protocol shape."""


class QuipuRpcError(RuntimeError):
    """Raised when the daemon returns a JSON-RPC error response."""

    def __init__(self, code: str, message: str, details: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = dict(details or {})


def resolve_socket_path(*, db_path: Optional[str] = None, socket_path: Optional[str] = None) -> Optional[str]:
    explicit = socket_path or os.environ.get("QUIPU_SOCKET_PATH")
    if explicit and explicit.strip():
        candidate = explicit.strip()
        return candidate if len(candidate.encode("utf-8")) <= MAX_SOCKET_PATH_BYTES else None
    if not hasattr(socket, "AF_UNIX"):
        return None
    raw_db = db_path or os.environ.get("QUIPU_DB_PATH")
    if not raw_db:
        home = os.environ.get("HOME")
        if home:
            raw_db = os.path.join(home, ".quipu", "default", "quipu.lattice")
    if not raw_db:
        return None
    candidate = f"{os.path.abspath(raw_db)}.sock"
    if len(candidate.encode("utf-8")) <= MAX_SOCKET_PATH_BYTES:
        return candidate
    return None


class QuipuUnixSocketTransport:
    """Thread-safe persistent NDJSON transport over a local `quipu serve` Unix domain socket."""

    def __init__(self, socket_path: str, *, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> None:
        self.socket_path = socket_path
        self.timeout = timeout
        self._lock = threading.Lock()
        self._sock: Optional[socket.socket] = None
        self._reader: Optional[Any] = None

    def __call__(self, request: Mapping[str, Any]) -> Mapping[str, Any]:
        payload = (json.dumps(request, separators=(",", ":")) + "\n").encode("utf-8")
        with self._lock:
            try:
                return self._exchange(payload, request)
            except (BrokenPipeError, ConnectionResetError, EOFError):
                self._close_locked()
                return self._exchange(payload, request)

    def _exchange(self, payload: bytes, request: Mapping[str, Any]) -> Mapping[str, Any]:
        sock, reader = self._ensure_connected()
        sock.sendall(payload)
        line = reader.readline()
        if not line:
            raise EOFError("Quipu Unix socket closed without a response")
        response = json.loads(line.decode("utf-8"))
        if not isinstance(response, Mapping):
            raise RuntimeError("Quipu daemon returned a non-object response")
        if "id" in request and response.get("id") != request.get("id"):
            raise RuntimeError(
                f"Quipu daemon response id mismatch: expected {request.get('id')!r}, got {response.get('id')!r}"
            )
        return response

    def _ensure_connected(self) -> tuple[socket.socket, Any]:
        if self._sock is None or self._reader is None:
            if not hasattr(socket, "AF_UNIX"):
                raise RuntimeError("AF_UNIX sockets are not supported on this platform")
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(self.timeout)
            try:
                sock.connect(self.socket_path)
            except Exception:
                sock.close()
                raise
            self._sock = sock
            self._reader = sock.makefile("rb")
        return self._sock, self._reader

    def _close_locked(self) -> None:
        if self._reader is not None:
            try:
                self._reader.close()
            except OSError:
                pass
            self._reader = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def close(self) -> None:
        with self._lock:
            self._close_locked()


class QuipuHttpTransport:
    """JSON-RPC transport for a `quipu serve --http HOST:PORT` endpoint."""

    def __init__(
        self,
        url: str,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.url = url
        self.timeout = timeout
        self.headers = dict(headers or {})

    def __call__(self, request: Mapping[str, Any]) -> Mapping[str, Any]:
        body = json.dumps(request, separators=(",", ":")).encode("utf-8")
        req_headers = {"content-type": "application/json", **self.headers}
        http_req = Request(self.url, data=body, headers=req_headers, method="POST")
        try:
            with urlopen(http_req, timeout=self.timeout) as resp:
                raw = resp.read()
        except HTTPError as exc:
            raw = exc.read()
            if not raw:
                raise
        response = json.loads(raw.decode("utf-8"))
        if not isinstance(response, Mapping):
            raise RuntimeError("Quipu HTTP endpoint returned a non-object response")
        if "id" in request and response.get("id") != request.get("id"):
            raise RuntimeError(
                f"Quipu HTTP response id mismatch: expected {request.get('id')!r}, got {response.get('id')!r}"
            )
        return response

    def close(self) -> None:
        return None


class QuipuStdioTransport:
    """Thread-safe persistent NDJSON transport for a local `quipu serve-stdio` process.

    When `socket_path` points to a live `quipu serve` Unix domain socket and no
    child process has been spawned yet, requests connect directly over `AF_UNIX`
    and fall back to spawning `command` if the socket is absent or stale.
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        socket_path: Optional[str] = None,
    ) -> None:
        self.command = list(command)
        self.timeout = timeout
        self.socket_path = socket_path
        self.process: Optional[subprocess.Popen[str]] = None
        self._socket_transport: Optional[QuipuUnixSocketTransport] = None
        self._lock = threading.Lock()
        self._stderr_lines: deque[str] = deque(maxlen=64)
        self._stderr_thread: Optional[threading.Thread] = None

    def __call__(self, request: Mapping[str, Any]) -> Mapping[str, Any]:
        with self._lock:
            if self.process is None and self.socket_path and os.path.exists(self.socket_path):
                if self._socket_transport is None:
                    self._socket_transport = QuipuUnixSocketTransport(self.socket_path, timeout=self.timeout)
                try:
                    return self._socket_transport(request)
                except OSError:
                    self._socket_transport.close()
                    self._socket_transport = None

            process = self._ensure_process()
            if process.stdin is None or process.stdout is None:
                raise RuntimeError("Quipu process stdio is unavailable")
            if process.poll() is not None:
                raise RuntimeError(self._exit_message(process))

            payload = json.dumps(request, separators=(",", ":")) + "\n"
            try:
                process.stdin.write(payload)
                process.stdin.flush()
            except BrokenPipeError as exc:
                raise RuntimeError(self._exit_message(process)) from exc

            line = self._readline_with_timeout(process)
            if not line:
                raise RuntimeError(self._exit_message(process))
            response = json.loads(line)
            if not isinstance(response, Mapping):
                raise RuntimeError("Quipu process returned a non-object response")
            if "id" in request and response.get("id") != request.get("id"):
                raise RuntimeError(
                    f"Quipu response id mismatch: expected {request.get('id')!r}, got {response.get('id')!r}"
                )
            return response

    def _readline_with_timeout(self, process: subprocess.Popen[str]) -> str:
        assert process.stdout is not None
        if self.timeout and self.timeout > 0 and os.name != "nt":
            try:
                fd = process.stdout.fileno()
                ready, _, _ = select.select([fd], [], [], self.timeout)
                if not ready:
                    raise TimeoutError(f"Timed out after {self.timeout}s waiting for Quipu response")
            except (OSError, ValueError):
                pass
        return process.stdout.readline()

    def _exit_message(self, process: subprocess.Popen[str]) -> str:
        if self._stderr_thread is not None and process.poll() is not None:
            self._stderr_thread.join(timeout=0.2)
        stderr_text = "".join(self._stderr_lines).strip()
        code = process.poll()
        suffix = f": {stderr_text}" if stderr_text else ""
        return f"Quipu process exited (code={code}) without a response{suffix}"

    def close(self) -> None:
        with self._lock:
            if self._socket_transport is not None:
                self._socket_transport.close()
                self._socket_transport = None
            if self.process is None:
                return
            proc = self.process
            self.process = None
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except OSError:
                    pass
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=0.5)
                self._stderr_thread = None

    def _ensure_process(self) -> subprocess.Popen[str]:
        if self.process is None:
            self._stderr_lines.clear()
            self.process = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            if self.process.stderr is not None:
                stderr_pipe = self.process.stderr

                def _drain() -> None:
                    try:
                        for err_line in stderr_pipe:
                            self._stderr_lines.append(err_line)
                    except (OSError, ValueError):
                        pass

                self._stderr_thread = threading.Thread(target=_drain, name="quipu-stderr-drain", daemon=True)
                self._stderr_thread.start()
        return self.process


def _ensure_object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise QuipuProtocolError(f"{label} must be an object")
    return value


def _reject_extra(value: Mapping[str, Any], allowed: set[str], label: str) -> None:
    extras = sorted(set(value) - allowed)
    if extras:
        raise QuipuProtocolError(f"{label} has unsupported field(s): {', '.join(extras)}")


def _require_non_empty_string(value: Any, label: str) -> None:
    if not isinstance(value, str) or not value:
        raise QuipuProtocolError(f"{label} must be a non-empty string")


def _optional_string(value: Mapping[str, Any], key: str, label: str) -> None:
    if key in value and value[key] is not None and not isinstance(value[key], str):
        raise QuipuProtocolError(f"{label}.{key} must be a string or null")


def _optional_bool(value: Mapping[str, Any], key: str, label: str) -> None:
    if key in value and not isinstance(value[key], bool):
        raise QuipuProtocolError(f"{label}.{key} must be a boolean")


def _validate_rerank_candidates(options: Mapping[str, Any]) -> None:
    if "rerankCandidates" not in options:
        return
    count = options["rerankCandidates"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise QuipuProtocolError("options.rerankCandidates must be a positive integer")


QUERY_EXPANSION_MODES = {"off", "rules", "llm"}
THINKING_MODES = {"auto", "convergent", "continuation", "expansive", "aggregative"}
CACHE_LAYOUTS = {"single", "two_tier"}


def _validate_query_expansion(options: Mapping[str, Any]) -> None:
    if "queryExpansion" not in options:
        return
    mode = options["queryExpansion"]
    if not isinstance(mode, str) or mode not in QUERY_EXPANSION_MODES:
        raise QuipuProtocolError("options.queryExpansion must be off, rules, or llm")


def _validate_thinking_mode(options: Mapping[str, Any], label: str = "options.thinkingMode") -> None:
    if "thinkingMode" not in options:
        return
    mode = options["thinkingMode"]
    if not isinstance(mode, str) or mode not in THINKING_MODES:
        raise QuipuProtocolError(f"{label} must be auto, convergent, continuation, expansive, or aggregative")


def _validate_cache_and_salience_options(options: Mapping[str, Any]) -> None:
    if "cacheLayout" in options:
        layout = options["cacheLayout"]
        if not isinstance(layout, str) or layout not in CACHE_LAYOUTS:
            raise QuipuProtocolError("options.cacheLayout must be single or two_tier")
    if "salienceThreshold" in options:
        thr = options["salienceThreshold"]
        if isinstance(thr, bool) or not isinstance(thr, (int, float)) or not math.isfinite(thr) or thr < 0 or thr > 1:
            raise QuipuProtocolError("options.salienceThreshold must be a number between 0 and 1")
    _optional_bool(options, "twoHop", "options")


def _validate_scope(value: Any, label: str = "scope") -> None:
    scope = _ensure_object(value, label)
    _reject_extra(scope, SCOPE_KEYS, label)
    for key in SCOPE_KEYS:
        _optional_string(scope, key, label)


def _validate_qid(value: Any, label: str) -> None:
    if not isinstance(value, str) or not QID_PATTERN.fullmatch(value):
        raise QuipuProtocolError(f"{label} must be a valid qid string")


def _validate_qid_list(value: Any, label: str) -> None:
    if not isinstance(value, list):
        raise QuipuProtocolError(f"{label} must be a list")
    for index, qid in enumerate(value):
        _validate_qid(qid, f"{label}[{index}]")


def _validate_metadata(value: Any, label: str) -> None:
    _ensure_object(value, label)


def _validate_system_health(params: Mapping[str, Any]) -> None:
    if params:
        raise QuipuProtocolError("system.health params must be empty")


def _validate_system_verify(params: Mapping[str, Any]) -> None:
    _reject_extra(params, {"leaks"}, "system.verify params")
    _optional_bool(params, "leaks", "system.verify params")


def _validate_remember(params: Mapping[str, Any]) -> None:
    allowed = {
        "sessionId",
        "scope",
        "messages",
        "toolCalls",
        "observations",
        "metadata",
        "extract",
        "importanceHint",
        "privacyClass",
        "idempotencyKey",
        "branchId",
    }
    _reject_extra(params, allowed, "memory.remember params")
    _optional_string(params, "branchId", "memory.remember params")
    if "messages" not in params or not isinstance(params["messages"], list) or not params["messages"]:
        raise QuipuProtocolError("memory.remember messages must be a non-empty list")
    _optional_string(params, "sessionId", "memory.remember params")
    _optional_string(params, "idempotencyKey", "memory.remember params")
    _optional_bool(params, "extract", "memory.remember params")
    if "scope" in params:
        _validate_scope(params["scope"])
    if "metadata" in params:
        _validate_metadata(params["metadata"], "metadata")
    if "toolCalls" in params and not isinstance(params["toolCalls"], list):
        raise QuipuProtocolError("toolCalls must be a list")
    if "observations" in params and not isinstance(params["observations"], list):
        raise QuipuProtocolError("observations must be a list")
    if "importanceHint" in params:
        hint = params["importanceHint"]
        if isinstance(hint, bool) or not isinstance(hint, (int, float)) or not math.isfinite(hint) or hint < 0 or hint > 1:
            raise QuipuProtocolError("importanceHint must be between 0 and 1")
    if "privacyClass" in params and params["privacyClass"] not in {"public", "normal", "private", "secret"}:
        raise QuipuProtocolError("privacyClass is invalid")
    for index, message in enumerate(params["messages"]):
        label = f"messages[{index}]"
        message_obj = _ensure_object(message, label)
        _reject_extra(message_obj, {"role", "content", "createdAt"}, label)
        role = message_obj.get("role")
        if not isinstance(role, str) or not role.strip():
            raise QuipuProtocolError(f"{label}.role must be a non-empty string")
        _require_non_empty_string(message_obj.get("content"), f"{label}.content")
        _optional_string(message_obj, "createdAt", label)


def _validate_retrieve(params: Mapping[str, Any]) -> None:
    allowed = {
        "query",
        "sessionId",
        "task",
        "mode",
        "scope",
        "budgetTokens",
        "needs",
        "time",
        "thinkingMode",
        "options",
        "branchId",
    }
    _reject_extra(params, allowed, "memory.retrieve params")
    _optional_string(params, "branchId", "memory.retrieve params")
    _optional_string(params, "sessionId", "memory.retrieve params")
    _require_non_empty_string(params.get("query"), "query")
    _optional_string(params, "task", "memory.retrieve params")
    _validate_thinking_mode(params, "thinkingMode")
    if "mode" in params and params["mode"] not in {"fts", "vector", "hybrid", "graph"}:
        raise QuipuProtocolError("mode is invalid")
    if "scope" in params:
        _validate_scope(params["scope"])
    if "budgetTokens" in params:
        budget = params["budgetTokens"]
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
            raise QuipuProtocolError("budgetTokens must be a positive integer")
    if "needs" in params:
        needs = params["needs"]
        if not isinstance(needs, list) or any(need not in NEEDS for need in needs):
            raise QuipuProtocolError("needs contains an unsupported value")
    if "time" in params:
        time = _ensure_object(params["time"], "time")
        _reject_extra(time, {"validAt", "eventWindowStart", "eventWindowEnd", "eventStart", "eventEnd"}, "time")
        for key in ("validAt", "eventWindowStart", "eventWindowEnd", "eventStart", "eventEnd"):
            _optional_string(time, key, "time")
    if "options" in params:
        options = _ensure_object(params["options"], "options")
        _reject_extra(
            options,
            {
                "includeEvidence",
                "includeDebug",
                "logTrace",
                "logRetrieval",
                "logAudit",
                "abstainIfWeak",
                "format",
                "rerank",
                "rerankCandidates",
                "temporalHints",
                "factKeys",
                "facts",
                "queryExpansion",
                "thinkingMode",
                "cacheLayout",
                "salienceThreshold",
                "twoHop",
            },
            "options",
        )
        for key in (
            "includeEvidence",
            "includeDebug",
            "logTrace",
            "logRetrieval",
            "logAudit",
            "abstainIfWeak",
            "rerank",
            "temporalHints",
            "factKeys",
            "facts",
        ):
            _optional_bool(options, key, "options")
        if "format" in options and options["format"] not in {"prompt", "json"}:
            raise QuipuProtocolError("options.format is invalid")
        _validate_rerank_candidates(options)
        _validate_query_expansion(options)
        _validate_thinking_mode(options)
        _validate_cache_and_salience_options(options)


def _validate_answer(params: Mapping[str, Any]) -> None:
    allowed = {
        "query",
        "sessionId",
        "task",
        "mode",
        "scope",
        "budgetTokens",
        "needs",
        "time",
        "thinkingMode",
        "options",
        "branchId",
    }
    _reject_extra(params, allowed, "memory.answer params")
    _optional_string(params, "branchId", "memory.answer params")
    _optional_string(params, "sessionId", "memory.answer params")
    _require_non_empty_string(params.get("query"), "query")
    _optional_string(params, "task", "memory.answer params")
    _validate_thinking_mode(params, "thinkingMode")
    if "mode" in params and params["mode"] not in {"fts", "vector", "hybrid", "graph"}:
        raise QuipuProtocolError("mode is invalid")
    if "scope" in params:
        _validate_scope(params["scope"])
    if "budgetTokens" in params:
        budget = params["budgetTokens"]
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
            raise QuipuProtocolError("budgetTokens must be a positive integer")
    if "needs" in params:
        needs = params["needs"]
        if not isinstance(needs, list) or any(need not in NEEDS for need in needs):
            raise QuipuProtocolError("needs contains an unsupported value")
    if "time" in params:
        time = _ensure_object(params["time"], "time")
        _reject_extra(time, {"validAt", "eventWindowStart", "eventWindowEnd", "eventStart", "eventEnd"}, "time")
        for key in ("validAt", "eventWindowStart", "eventWindowEnd", "eventStart", "eventEnd"):
            _optional_string(time, key, "time")
    if "options" in params:
        options = _ensure_object(params["options"], "options")
        _reject_extra(
            options,
            {
                "includeEvidence",
                "includeDebug",
                "logTrace",
                "logRetrieval",
                "logAudit",
                "abstainIfWeak",
                "format",
                "rerank",
                "rerankCandidates",
                "readerReasoning",
                "fallbackDeterministic",
                "llmProvider",
                "llmModel",
                "llmUrl",
                "temporalHints",
                "factKeys",
                "facts",
                "queryExpansion",
                "thinkingMode",
                "cacheLayout",
                "salienceThreshold",
                "twoHop",
            },
            "options",
        )
        for key in (
            "includeEvidence",
            "includeDebug",
            "logTrace",
            "logRetrieval",
            "logAudit",
            "abstainIfWeak",
            "rerank",
            "readerReasoning",
            "fallbackDeterministic",
            "temporalHints",
            "factKeys",
            "facts",
        ):
            _optional_bool(options, key, "options")
        for key in ("llmProvider", "llmModel", "llmUrl"):
            _optional_string(options, key, "options")
        if "format" in options and options["format"] not in {"prompt", "json"}:
            raise QuipuProtocolError("options.format is invalid")
        _validate_rerank_candidates(options)
        _validate_query_expansion(options)
        _validate_thinking_mode(options)
        _validate_cache_and_salience_options(options)


def _validate_search(params: Mapping[str, Any]) -> None:
    allowed = {"query", "mode", "labels", "scope", "limit", "includeDeleted", "branchId"}
    _reject_extra(params, allowed, "memory.search params")
    _optional_string(params, "branchId", "memory.search params")
    _require_non_empty_string(params.get("query"), "query")
    if "mode" in params and params["mode"] not in {"fts", "vector", "hybrid", "graph"}:
        raise QuipuProtocolError("mode is invalid")
    if "labels" in params and not isinstance(params["labels"], list):
        raise QuipuProtocolError("labels must be a list")
    if "scope" in params:
        _validate_scope(params["scope"])
    if "limit" in params:
        limit = params["limit"]
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 100:
            raise QuipuProtocolError("limit must be between 1 and 100")
    _optional_bool(params, "includeDeleted", "memory.search params")


def _validate_inspect(params: Mapping[str, Any]) -> None:
    allowed = {"qid", "includeProvenance", "includeDependents", "includeRaw"}
    _reject_extra(params, allowed, "memory.inspect params")
    _validate_qid(params.get("qid"), "qid")
    for key in ("includeProvenance", "includeDependents", "includeRaw"):
        _optional_bool(params, key, "memory.inspect params")


def _validate_forget(params: Mapping[str, Any]) -> None:
    allowed = {"mode", "selector", "propagate", "dryRun", "reason"}
    _reject_extra(params, allowed, "memory.forget params")
    if params.get("mode") not in {"hard_delete", "redact", "expire"}:
        raise QuipuProtocolError("mode is invalid")
    selector = _ensure_object(params.get("selector"), "selector")
    _reject_extra(selector, {"qids", "query", "scope", "timeWindow"}, "selector")
    has_qids = "qids" in selector
    has_query = "query" in selector and selector["query"] is not None
    if not has_qids and not has_query:
        raise QuipuProtocolError("selector.qids or selector.query is required")
    if has_qids:
        _validate_qid_list(selector["qids"], "selector.qids")
    _optional_string(selector, "query", "selector")
    if has_query:
        if not str(selector["query"]).strip():
            raise QuipuProtocolError("selector.query must be a non-empty string")
    if "scope" in selector:
        _validate_scope(selector["scope"])
    if "timeWindow" in selector and selector["timeWindow"] is not None:
        window = _ensure_object(selector["timeWindow"], "timeWindow")
        _reject_extra(window, {"start", "end"}, "timeWindow")
        _optional_string(window, "start", "timeWindow")
        _optional_string(window, "end", "timeWindow")
    _optional_bool(params, "propagate", "memory.forget params")
    _optional_bool(params, "dryRun", "memory.forget params")
    _optional_string(params, "reason", "memory.forget params")


def _validate_feedback(params: Mapping[str, Any]) -> None:
    allowed = {"retrievalId", "rating", "usedItemQids", "ignoredItemQids", "corrections", "metadata"}
    _reject_extra(params, allowed, "memory.feedback params")
    _validate_qid(params.get("retrievalId"), "retrievalId")
    if params.get("rating") not in {"helpful", "not_helpful", "harmful"}:
        raise QuipuProtocolError("rating is invalid")
    for key in ("usedItemQids", "ignoredItemQids"):
        if key in params:
            _validate_qid_list(params[key], key)
    if "corrections" in params:
        corrections = params["corrections"]
        if not isinstance(corrections, list):
            raise QuipuProtocolError("corrections must be a list")
        for index, correction in enumerate(corrections):
            item = _ensure_object(correction, f"corrections[{index}]")
            _reject_extra(item, {"type", "text"}, f"corrections[{index}]")
            _require_non_empty_string(item.get("type"), f"corrections[{index}].type")
            _require_non_empty_string(item.get("text"), f"corrections[{index}].text")
    if "metadata" in params:
        _validate_metadata(params["metadata"], "metadata")


def _validate_core_get(params: Mapping[str, Any]) -> None:
    allowed = {"scope", "blockKey"}
    _reject_extra(params, allowed, "memory.core.get params")
    if "scope" not in params:
        raise QuipuProtocolError("scope is required")
    _validate_scope(params["scope"])
    _optional_string(params, "blockKey", "memory.core.get params")


def _validate_core_update(params: Mapping[str, Any]) -> None:
    allowed = {"blockKey", "scope", "text", "mode", "evidenceQids", "managedBy"}
    _reject_extra(params, allowed, "memory.core.update params")
    _require_non_empty_string(params.get("blockKey"), "blockKey")
    if "scope" not in params:
        raise QuipuProtocolError("scope is required")
    _validate_scope(params["scope"])
    if not isinstance(params.get("text"), str):
        raise QuipuProtocolError("text must be a string")
    if params.get("mode") not in {"replace", "append"}:
        raise QuipuProtocolError("mode is invalid")
    if params.get("managedBy") not in {"user", "system"}:
        raise QuipuProtocolError("managedBy is invalid")
    if "evidenceQids" in params:
        _validate_qid_list(params["evidenceQids"], "evidenceQids")


def _validate_core_consolidate(params: Mapping[str, Any]) -> None:
    allowed = {"scope", "blockKey", "limit", "branchId"}
    _reject_extra(params, allowed, "memory.core.consolidate params")
    _optional_string(params, "branchId", "memory.core.consolidate params")
    if "scope" in params:
        _validate_scope(params["scope"])
    if "blockKey" in params:
        _require_non_empty_string(params["blockKey"], "blockKey")
    if "limit" in params:
        limit = params["limit"]
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise QuipuProtocolError("limit must be a positive integer")


def _validate_sleep_run(params: Mapping[str, Any]) -> None:
    allowed = {"scope", "mode", "waves", "metathink", "owner", "branchId"}
    _reject_extra(params, allowed, "memory.sleep.run params")
    if "scope" in params:
        _validate_scope(params["scope"])
    if "mode" in params and params["mode"] not in {"auto", "llm_only", "llm-only", "deterministic"}:
        raise QuipuProtocolError("mode must be auto, llm_only, or deterministic")
    if "waves" in params:
        waves = params["waves"]
        if isinstance(waves, bool) or not isinstance(waves, int) or waves < 1 or waves > 5:
            raise QuipuProtocolError("waves must be an integer between 1 and 5")
    _optional_bool(params, "metathink", "memory.sleep.run params")
    _optional_string(params, "owner", "memory.sleep.run params")
    _optional_string(params, "branchId", "memory.sleep.run params")


def _validate_metathink_run(params: Mapping[str, Any]) -> None:
    allowed = {"scope", "mode", "limit", "branchId"}
    _reject_extra(params, allowed, "memory.metathink.run params")
    if "scope" in params:
        _validate_scope(params["scope"])
    if "mode" in params and params["mode"] not in {"auto", "llm", "llm_only", "llm-only", "deterministic"}:
        raise QuipuProtocolError("mode must be auto, llm, or deterministic")
    if "limit" in params:
        limit = params["limit"]
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise QuipuProtocolError("limit must be a positive integer")
    _optional_string(params, "branchId", "memory.metathink.run params")


def _validate_world_sync(params: Mapping[str, Any]) -> None:
    allowed = {
        "scope",
        "workspaceRoot",
        "paths",
        "filePaths",
        "gitHead",
        "commitSha",
        "mode",
        "dryRun",
        "limit",
        "branchId",
    }
    _reject_extra(params, allowed, "memory.world.sync params")
    if "scope" in params:
        _validate_scope(params["scope"])
    for key in ("workspaceRoot", "gitHead", "commitSha", "mode", "branchId"):
        _optional_string(params, key, "memory.world.sync params")
    for list_key in ("paths", "filePaths"):
        if list_key in params:
            val = params[list_key]
            if not isinstance(val, list) or any(not isinstance(item, str) for item in val):
                raise QuipuProtocolError(f"{list_key} must be a list of strings")
    _optional_bool(params, "dryRun", "memory.world.sync params")
    if "limit" in params:
        limit = params["limit"]
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise QuipuProtocolError("limit must be a positive integer")


def _validate_aggregate(params: Mapping[str, Any]) -> None:
    allowed = {
        "query",
        "scope",
        "slotKey",
        "subject",
        "attribute",
        "label",
        "labels",
        "operation",
        "op",
        "groupBy",
        "time",
        "mode",
        "limit",
        "includeEvidence",
        "includeSuperseded",
        "includeDebug",
        "branchId",
    }
    _reject_extra(params, allowed, "memory.aggregate params")
    if "scope" in params:
        _validate_scope(params["scope"])
    for key in ("query", "slotKey", "subject", "attribute", "label", "operation", "op", "groupBy", "branchId"):
        _optional_string(params, key, "memory.aggregate params")
    if "labels" in params:
        val = params["labels"]
        if not isinstance(val, list) or any(not isinstance(item, str) for item in val):
            raise QuipuProtocolError("labels must be a list of strings")
    if "mode" in params and params["mode"] not in {"fts", "vector", "hybrid", "graph"}:
        raise QuipuProtocolError("mode is invalid")
    if "time" in params:
        time = _ensure_object(params["time"], "time")
        _reject_extra(time, {"validAt", "eventWindowStart", "eventWindowEnd", "eventStart", "eventEnd"}, "time")
        for key in ("validAt", "eventWindowStart", "eventWindowEnd", "eventStart", "eventEnd"):
            _optional_string(time, key, "time")
    if "limit" in params:
        limit = params["limit"]
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise QuipuProtocolError("limit must be a positive integer")
    for key in ("includeEvidence", "includeSuperseded", "includeDebug"):
        _optional_bool(params, key, "memory.aggregate params")


def _validate_cartridge_export(params: Mapping[str, Any]) -> None:
    allowed = {
        "outputPath",
        "path",
        "name",
        "description",
        "version",
        "scope",
        "labels",
        "includeRaw",
        "includeEpisodes",
        "maxPrivacyClass",
        "privacyMax",
        "encryptionKey",
        "overwrite",
        "branchId",
    }
    _reject_extra(params, allowed, "memory.cartridge.export params")
    out_path = params.get("outputPath") if "outputPath" in params else params.get("path")
    if not isinstance(out_path, str) or not out_path.strip():
        raise QuipuProtocolError("outputPath or path must be a non-empty string")
    if "outputPath" in params:
        _require_non_empty_string(params["outputPath"], "outputPath")
    if "path" in params:
        _require_non_empty_string(params["path"], "path")
    if "scope" in params:
        _validate_scope(params["scope"])
    for key in ("name", "description", "version", "encryptionKey", "branchId"):
        _optional_string(params, key, "memory.cartridge.export params")
    if "labels" in params:
        val = params["labels"]
        if not isinstance(val, list) or any(not isinstance(item, str) for item in val):
            raise QuipuProtocolError("labels must be a list of strings")
    for p_key in ("maxPrivacyClass", "privacyMax"):
        if p_key in params and params[p_key] not in {"public", "normal", "private", "secret"}:
            raise QuipuProtocolError(f"{p_key} is invalid")
    for b_key in ("includeRaw", "includeEpisodes", "overwrite"):
        _optional_bool(params, b_key, "memory.cartridge.export params")


def _validate_cartridge_list(params: Mapping[str, Any]) -> None:
    _reject_extra(params, {"scope"}, "memory.cartridge.list params")
    if "scope" in params:
        _validate_scope(params["scope"])


def _validate_preflight(params: Mapping[str, Any]) -> None:
    allowed = {"scope", "intent", "toolName", "command", "filePaths", "stateTags", "limit", "branchId"}
    _reject_extra(params, allowed, "memory.preflight params")
    if "scope" in params:
        _validate_scope(params["scope"])
    for key in ("intent", "toolName", "command", "branchId"):
        _optional_string(params, key, "memory.preflight params")
    for list_key in ("filePaths", "stateTags"):
        if list_key in params:
            val = params[list_key]
            if not isinstance(val, list) or any(not isinstance(item, str) for item in val):
                raise QuipuProtocolError(f"{list_key} must be a list of strings")
    if "limit" in params:
        limit = params["limit"]
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 32:
            raise QuipuProtocolError("limit must be between 1 and 32")


def _validate_zoom(params: Mapping[str, Any]) -> None:
    allowed = {"qid", "depth", "limit", "branchId"}
    _reject_extra(params, allowed, "memory.zoom params")
    _validate_qid(params.get("qid"), "qid")
    if "depth" in params:
        depth = params["depth"]
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1 or depth > 3:
            raise QuipuProtocolError("depth must be between 1 and 3")
    if "limit" in params:
        limit = params["limit"]
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 100:
            raise QuipuProtocolError("limit must be between 1 and 100")
    _optional_string(params, "branchId", "memory.zoom params")


def _validate_branch_create(params: Mapping[str, Any]) -> None:
    allowed = {"name", "note", "parentBranchId"}
    _reject_extra(params, allowed, "memory.branch.create params")
    for key in ("name", "note", "parentBranchId"):
        _optional_string(params, key, "memory.branch.create params")


def _validate_branch_list(params: Mapping[str, Any]) -> None:
    _reject_extra(params, {"status"}, "memory.branch.list params")
    if "status" in params and params["status"] not in {"active", "merged", "aborted"}:
        raise QuipuProtocolError("status must be active, merged, or aborted")


def _validate_branch_ref(params: Mapping[str, Any]) -> None:
    _reject_extra(params, {"branchId"}, "memory.branch params")
    _require_non_empty_string(params.get("branchId"), "branchId")


def _validate_branch_abort(params: Mapping[str, Any]) -> None:
    allowed = {"branchId", "distillFailure", "scope", "hypothesis", "rejectionReason", "wakeTriggers", "evidenceText"}
    _reject_extra(params, allowed, "memory.branch.abort params")
    _require_non_empty_string(params.get("branchId"), "branchId")
    _optional_bool(params, "distillFailure", "memory.branch.abort params")
    if "scope" in params:
        _validate_scope(params["scope"])
    for key in ("hypothesis", "rejectionReason", "evidenceText"):
        _optional_string(params, key, "memory.branch.abort params")
    if "wakeTriggers" in params:
        wt = params["wakeTriggers"]
        if not isinstance(wt, list) or any(not isinstance(item, str) for item in wt):
            raise QuipuProtocolError("wakeTriggers must be a list of strings")


VALIDATORS = {
    "system.health": _validate_system_health,
    "system.verify": _validate_system_verify,
    "memory.remember": _validate_remember,
    "memory.retrieve": _validate_retrieve,
    "memory.answer": _validate_answer,
    "memory.search": _validate_search,
    "memory.inspect": _validate_inspect,
    "memory.forget": _validate_forget,
    "memory.feedback": _validate_feedback,
    "memory.core.get": _validate_core_get,
    "memory.core.update": _validate_core_update,
    "memory.core.consolidate": _validate_core_consolidate,
    "memory.sleep.run": _validate_sleep_run,
    "memory.metathink.run": _validate_metathink_run,
    "memory.world.sync": _validate_world_sync,
    "memory.aggregate": _validate_aggregate,
    "memory.cartridge.export": _validate_cartridge_export,
    "memory.cartridge.list": _validate_cartridge_list,
    "memory.preflight": _validate_preflight,
    "memory.zoom": _validate_zoom,
    "memory.branch.create": _validate_branch_create,
    "memory.branch.list": _validate_branch_list,
    "memory.branch.diff": _validate_branch_ref,
    "memory.branch.merge": _validate_branch_ref,
    "memory.branch.abort": _validate_branch_abort,
}


def validate_rpc_params(method: str, params: Optional[Mapping[str, Any]] = None) -> None:
    if method not in VALIDATORS:
        raise QuipuProtocolError(f"unsupported method: {method}")
    VALIDATORS[method](_ensure_object(params or {}, "params"))


def validate_json_rpc_request(request: Mapping[str, Any]) -> None:
    envelope = _ensure_object(request, "request")
    _reject_extra(envelope, {"jsonrpc", "id", "method", "params"}, "request")
    if envelope.get("jsonrpc") != "2.0":
        raise QuipuProtocolError("request.jsonrpc must be 2.0")
    if "id" not in envelope:
        raise QuipuProtocolError("request.id is required")
    method = envelope.get("method")
    if not isinstance(method, str):
        raise QuipuProtocolError("request.method must be a string")
    validate_rpc_params(method, envelope.get("params", {}))


def validate_json_rpc_response(response: Mapping[str, Any]) -> None:
    envelope = _ensure_object(response, "response")
    _reject_extra(envelope, {"jsonrpc", "id", "result", "error"}, "response")
    if envelope.get("jsonrpc") != "2.0":
        raise QuipuProtocolError("response.jsonrpc must be 2.0")
    if "id" not in envelope:
        raise QuipuProtocolError("response.id is required")
    has_result = "result" in envelope
    has_error = "error" in envelope
    if has_result == has_error:
        raise QuipuProtocolError("response must contain exactly one of result or error")
    if has_result:
        _ensure_object(envelope["result"], "result")
    if has_error:
        error = _ensure_object(envelope["error"], "error")
        _reject_extra(error, {"code", "message", "details"}, "error")
        if error.get("code") not in ERROR_CODES:
            raise QuipuProtocolError("error.code is invalid")
        _require_non_empty_string(error.get("message"), "error.message")
        if "details" in error:
            _ensure_object(error["details"], "error.details")


_READ_ONLY_MUTATING_METHODS = {
    "memory.remember",
    "memory.feedback",
    "memory.core.update",
    "memory.core.consolidate",
    "memory.sleep.run",
    "memory.metathink.run",
    "memory.cartridge.export",
    "memory.branch.create",
    "memory.branch.merge",
    "memory.branch.abort",
}


def _apply_snake_aliases(raw: Mapping[str, Any], aliases: Mapping[str, str], label: str) -> Dict[str, Any]:
    params = dict(raw)
    for snake_key, camel_key in aliases.items():
        if snake_key in params:
            val = params.pop(snake_key)
            if val is None:
                continue
            if camel_key in params:
                raise QuipuProtocolError(f"{label} received both {snake_key} and {camel_key}")
            params[camel_key] = val
    return params


def _normalize_retrieval_wire_params(raw: Mapping[str, Any], read_only: bool) -> Dict[str, Any]:
    params = dict(raw)
    raw_options = params.get("options")
    options_obj: Optional[Dict[str, Any]] = dict(raw_options) if isinstance(raw_options, Mapping) else None

    if "thinkingMode" in params and isinstance(params["thinkingMode"], str):
        options_obj = dict(options_obj or {})
        if "thinkingMode" not in options_obj:
            options_obj["thinkingMode"] = params["thinkingMode"]
        del params["thinkingMode"]

    if read_only:
        options_obj = dict(options_obj or {})
        options_obj.setdefault("logRetrieval", False)
        options_obj.setdefault("logAudit", False)

    if options_obj is not None:
        params["options"] = options_obj

    raw_time = params.get("time")
    if isinstance(raw_time, Mapping):
        time_obj = dict(raw_time)
        if "eventStart" in time_obj:
            if "eventWindowStart" not in time_obj:
                time_obj["eventWindowStart"] = time_obj["eventStart"]
            del time_obj["eventStart"]
        if "eventEnd" in time_obj:
            if "eventWindowEnd" not in time_obj:
                time_obj["eventWindowEnd"] = time_obj["eventEnd"]
            del time_obj["eventEnd"]
        params["time"] = time_obj

    return params


@dataclass
class Quipu:
    """Thin Quipu SDK client that validates protocol shape and calls a transport."""

    transport: Optional[JsonRpcTransport] = None
    read_only: bool = False
    _next_id: int = field(default=1, init=False, repr=False)
    _id_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.transport is None:
            self.transport = QuipuStdioTransport(
                build_local_command(read_only=self.read_only),
                socket_path=resolve_socket_path(),
            )

    @classmethod
    def local(
        cls,
        command: Optional[Sequence[str]] = None,
        *,
        binary: str = "quipu",
        db_path: Optional[str] = None,
        socket_path: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        embedding_provider: Optional[str] = None,
        embedding_model: Optional[str] = None,
        embedding_url: Optional[str] = None,
        embedding_api_key: Optional[str] = None,
        vector_dimensions: Optional[int] = None,
        reranker_url: Optional[str] = None,
        reranker_model: Optional[str] = None,
        reranker_api_key: Optional[str] = None,
        encryption_key: Optional[str] = None,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        llm_base_url: Optional[str] = None,
        llm_api_key: Optional[str] = None,
        cognition_mode: Optional[str] = None,
        background: Optional[bool] = None,
        consolidate: Optional[bool] = None,
        mounts: Optional[Sequence[str]] = None,
        workspace_root: Optional[str] = None,
        read_only: bool = False,
        launch_options: Optional[QuipuLaunchOptions] = None,
    ) -> "Quipu":
        if command is not None:
            return cls.stdio(command, timeout=timeout, read_only=read_only)
        opts = launch_options or QuipuLaunchOptions(
            binary=binary,
            db_path=db_path,
            socket_path=socket_path,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            embedding_url=embedding_url,
            embedding_api_key=embedding_api_key,
            vector_dimensions=vector_dimensions,
            reranker_url=reranker_url,
            reranker_model=reranker_model,
            reranker_api_key=reranker_api_key,
            encryption_key=encryption_key,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
            llm_api_key=llm_api_key,
            cognition_mode=cognition_mode,
            background=background,
            consolidate=consolidate,
            mounts=mounts,
            workspace_root=workspace_root,
            read_only=read_only,
        )
        return cls(
            transport=QuipuStdioTransport(
                build_local_command(launch_options=opts),
                timeout=timeout,
                socket_path=resolve_socket_path(db_path=opts.db_path, socket_path=opts.socket_path),
            ),
            read_only=opts.read_only,
        )

    @classmethod
    def stdio(
        cls,
        command: Sequence[str],
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        read_only: bool = False,
    ) -> "Quipu":
        return cls(transport=QuipuStdioTransport(command, timeout=timeout), read_only=read_only)

    @classmethod
    def unix(
        cls,
        socket_path: str,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        read_only: bool = False,
    ) -> "Quipu":
        return cls(transport=QuipuUnixSocketTransport(socket_path, timeout=timeout), read_only=read_only)

    @classmethod
    def http(
        cls,
        url: str,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        headers: Optional[Mapping[str, str]] = None,
        read_only: bool = False,
    ) -> "Quipu":
        return cls(
            transport=QuipuHttpTransport(url, timeout=timeout, headers=headers),
            read_only=read_only,
        )

    def close(self) -> None:
        close = getattr(self.transport, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> "Quipu":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def call(self, method: str, params: Optional[Mapping[str, Any]] = None) -> Mapping[str, Any]:
        checked = dict(params or {})
        validate_rpc_params(method, checked)
        if self.read_only:
            is_non_dry_forget = method == "memory.forget" and checked.get("dryRun") is not True
            is_non_dry_world_sync = method == "memory.world.sync" and checked.get("dryRun") is not True
            if method in _READ_ONLY_MUTATING_METHODS or is_non_dry_forget or is_non_dry_world_sync:
                raise QuipuProtocolError(f"Cannot call mutating method {method} on a read-only Quipu client")
        wire_params = (
            _normalize_retrieval_wire_params(checked, self.read_only)
            if method in {"memory.retrieve", "memory.answer"}
            else checked
        )
        with self._id_lock:
            req_id = f"py_{self._next_id}"
            self._next_id += 1
        request: Dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": wire_params,
        }
        assert self.transport is not None
        response = self.transport(request)
        validate_json_rpc_response(response)
        if "error" in response:
            error = response["error"]
            raise QuipuRpcError(error["code"], error["message"], error.get("details"))
        return response["result"]

    def health(self) -> Mapping[str, Any]:
        return self.call("system.health", {})

    def verify(self, *, leaks: Optional[bool] = None, **kwargs: Any) -> Mapping[str, Any]:
        params = dict(kwargs)
        if leaks is not None:
            params["leaks"] = leaks
        return self.call("system.verify", params)

    def remember(self, **kwargs: Any) -> Mapping[str, Any]:
        params = _apply_snake_aliases(
            kwargs,
            {
                "session_id": "sessionId",
                "tool_calls": "toolCalls",
                "importance_hint": "importanceHint",
                "privacy_class": "privacyClass",
                "idempotency_key": "idempotencyKey",
                "branch_id": "branchId",
            },
            "remember",
        )
        return self.call("memory.remember", params)

    def retrieve(self, **kwargs: Any) -> Mapping[str, Any]:
        params = _apply_snake_aliases(
            kwargs,
            {
                "session_id": "sessionId",
                "budget_tokens": "budgetTokens",
                "thinking_mode": "thinkingMode",
                "branch_id": "branchId",
            },
            "retrieve",
        )
        return self.call("memory.retrieve", params)

    def answer(self, **kwargs: Any) -> Mapping[str, Any]:
        params = _apply_snake_aliases(
            kwargs,
            {
                "session_id": "sessionId",
                "budget_tokens": "budgetTokens",
                "thinking_mode": "thinkingMode",
                "branch_id": "branchId",
            },
            "answer",
        )
        return self.call("memory.answer", params)

    def search(self, **kwargs: Any) -> Mapping[str, Any]:
        params = _apply_snake_aliases(
            kwargs,
            {"include_deleted": "includeDeleted", "branch_id": "branchId"},
            "search",
        )
        return self.call("memory.search", params)

    def inspect(self, **kwargs: Any) -> Mapping[str, Any]:
        params = _apply_snake_aliases(
            kwargs,
            {
                "include_provenance": "includeProvenance",
                "include_dependents": "includeDependents",
                "include_raw": "includeRaw",
            },
            "inspect",
        )
        return self.call("memory.inspect", params)

    def forget(self, **kwargs: Any) -> Mapping[str, Any]:
        params = _apply_snake_aliases(kwargs, {"dry_run": "dryRun"}, "forget")
        return self.call("memory.forget", params)

    def feedback(
        self,
        *,
        retrieval_id: Optional[str] = None,
        rating: Optional[str] = None,
        used_item_qids: Optional[Sequence[str]] = None,
        ignored_item_qids: Optional[Sequence[str]] = None,
        corrections: Optional[Sequence[Mapping[str, Any]]] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> Mapping[str, Any]:
        params: Dict[str, Any] = dict(kwargs)
        if retrieval_id is not None:
            if "retrievalId" in params:
                raise QuipuProtocolError("feedback received both retrieval_id and retrievalId")
            params["retrievalId"] = retrieval_id
        if rating is not None:
            params["rating"] = rating
        if used_item_qids is not None:
            if "usedItemQids" in params:
                raise QuipuProtocolError("feedback received both used_item_qids and usedItemQids")
            params["usedItemQids"] = list(used_item_qids)
        if ignored_item_qids is not None:
            if "ignoredItemQids" in params:
                raise QuipuProtocolError("feedback received both ignored_item_qids and ignoredItemQids")
            params["ignoredItemQids"] = list(ignored_item_qids)
        if corrections is not None:
            params["corrections"] = [dict(item) if isinstance(item, Mapping) else item for item in corrections]
        if metadata is not None:
            params["metadata"] = dict(metadata) if isinstance(metadata, Mapping) else metadata
        return self.call("memory.feedback", params)

    def core_get(self, **kwargs: Any) -> Mapping[str, Any]:
        params = _apply_snake_aliases(kwargs, {"block_key": "blockKey"}, "core_get")
        return self.call("memory.core.get", params)

    def core_update(self, **kwargs: Any) -> Mapping[str, Any]:
        params = _apply_snake_aliases(
            kwargs,
            {
                "block_key": "blockKey",
                "evidence_qids": "evidenceQids",
                "managed_by": "managedBy",
            },
            "core_update",
        )
        return self.call("memory.core.update", params)

    def core_consolidate(
        self,
        *,
        scope: Optional[Mapping[str, Optional[str]]] = None,
        block_key: Optional[str] = None,
        limit: Optional[int] = None,
        **kwargs: Any,
    ) -> Mapping[str, Any]:
        params: Dict[str, Any] = dict(kwargs)
        if scope is not None:
            params["scope"] = scope
        if block_key is not None:
            if "blockKey" in params:
                raise QuipuProtocolError("core_consolidate received both block_key and blockKey")
            params["blockKey"] = block_key
        if limit is not None:
            params["limit"] = limit
        return self.call("memory.core.consolidate", params)

    def sleep_run(self, **kwargs: Any) -> Mapping[str, Any]:
        params = _apply_snake_aliases(kwargs, {"branch_id": "branchId"}, "sleep_run")
        return self.call("memory.sleep.run", params)

    def metathink_run(self, **kwargs: Any) -> Mapping[str, Any]:
        params = _apply_snake_aliases(kwargs, {"branch_id": "branchId"}, "metathink_run")
        return self.call("memory.metathink.run", params)

    def world_sync(self, **kwargs: Any) -> Mapping[str, Any]:
        params = _apply_snake_aliases(
            kwargs,
            {
                "workspace_root": "workspaceRoot",
                "file_paths": "filePaths",
                "git_head": "gitHead",
                "commit_sha": "commitSha",
                "dry_run": "dryRun",
                "branch_id": "branchId",
            },
            "world_sync",
        )
        return self.call("memory.world.sync", params)

    def aggregate(self, **kwargs: Any) -> Mapping[str, Any]:
        params = _apply_snake_aliases(
            kwargs,
            {
                "slot_key": "slotKey",
                "group_by": "groupBy",
                "include_evidence": "includeEvidence",
                "include_superseded": "includeSuperseded",
                "include_debug": "includeDebug",
                "branch_id": "branchId",
            },
            "aggregate",
        )
        return self.call("memory.aggregate", params)

    def cartridge_export(self, **kwargs: Any) -> Mapping[str, Any]:
        params = _apply_snake_aliases(
            kwargs,
            {
                "output_path": "outputPath",
                "include_raw": "includeRaw",
                "include_episodes": "includeEpisodes",
                "max_privacy_class": "maxPrivacyClass",
                "privacy_max": "privacyMax",
                "encryption_key": "encryptionKey",
                "branch_id": "branchId",
            },
            "cartridge_export",
        )
        return self.call("memory.cartridge.export", params)

    def cartridge_list(self, **kwargs: Any) -> Mapping[str, Any]:
        return self.call("memory.cartridge.list", dict(kwargs))

    def preflight(self, **kwargs: Any) -> Mapping[str, Any]:
        params = _apply_snake_aliases(
            kwargs,
            {
                "tool_name": "toolName",
                "file_paths": "filePaths",
                "state_tags": "stateTags",
                "branch_id": "branchId",
            },
            "preflight",
        )
        return self.call("memory.preflight", params)

    def zoom(self, **kwargs: Any) -> Mapping[str, Any]:
        params = _apply_snake_aliases(kwargs, {"branch_id": "branchId"}, "zoom")
        return self.call("memory.zoom", params)

    def branch_create(self, **kwargs: Any) -> Mapping[str, Any]:
        params = _apply_snake_aliases(kwargs, {"parent_branch_id": "parentBranchId"}, "branch_create")
        return self.call("memory.branch.create", params)

    def branch_list(self, *, status: Optional[str] = None) -> Mapping[str, Any]:
        params: Dict[str, Any] = {}
        if status is not None:
            params["status"] = status
        return self.call("memory.branch.list", params)

    def branch_diff(self, branch_id: str) -> Mapping[str, Any]:
        return self.call("memory.branch.diff", {"branchId": branch_id})

    def branch_merge(self, branch_id: str) -> Mapping[str, Any]:
        return self.call("memory.branch.merge", {"branchId": branch_id})

    def branch_abort(self, branch_id: str, **kwargs: Any) -> Mapping[str, Any]:
        aliased = _apply_snake_aliases(
            kwargs,
            {
                "distill_failure": "distillFailure",
                "rejection_reason": "rejectionReason",
                "wake_triggers": "wakeTriggers",
                "evidence_text": "evidenceText",
            },
            "branch_abort",
        )
        params: Dict[str, Any] = {"branchId": branch_id, **aliased}
        return self.call("memory.branch.abort", params)


def build_local_command(
    *,
    binary: Optional[str] = None,
    db_path: Optional[str] = None,
    embedding_provider: Optional[str] = None,
    embedding_model: Optional[str] = None,
    embedding_url: Optional[str] = None,
    embedding_api_key: Optional[str] = None,
    vector_dimensions: Optional[int] = None,
    reranker_url: Optional[str] = None,
    reranker_model: Optional[str] = None,
    reranker_api_key: Optional[str] = None,
    encryption_key: Optional[str] = None,
    llm_provider: Optional[str] = None,
    llm_model: Optional[str] = None,
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    cognition_mode: Optional[str] = None,
    background: Optional[bool] = None,
    consolidate: Optional[bool] = None,
    mounts: Optional[Sequence[str]] = None,
    workspace_root: Optional[str] = None,
    read_only: bool = False,
    launch_options: Optional[QuipuLaunchOptions] = None,
) -> list[str]:
    if launch_options is not None:
        return build_local_command(
            binary=launch_options.binary,
            db_path=launch_options.db_path,
            embedding_provider=launch_options.embedding_provider,
            embedding_model=launch_options.embedding_model,
            embedding_url=launch_options.embedding_url,
            embedding_api_key=launch_options.embedding_api_key,
            vector_dimensions=launch_options.vector_dimensions,
            reranker_url=launch_options.reranker_url,
            reranker_model=launch_options.reranker_model,
            reranker_api_key=launch_options.reranker_api_key,
            encryption_key=launch_options.encryption_key,
            llm_provider=launch_options.llm_provider,
            llm_model=launch_options.llm_model,
            llm_base_url=launch_options.llm_base_url,
            llm_api_key=launch_options.llm_api_key,
            cognition_mode=launch_options.cognition_mode,
            background=launch_options.background,
            consolidate=launch_options.consolidate,
            mounts=launch_options.mounts,
            workspace_root=launch_options.workspace_root,
            read_only=launch_options.read_only,
        )

    resolved_binary = (
        (binary if binary and binary != "quipu" else None)
        or os.environ.get("QUIPU_CORE_BINARY")
        or os.environ.get("QUIPU_BIN")
        or binary
        or "quipu"
    )
    command = [resolved_binary]
    resolved_db_path = db_path or os.environ.get("QUIPU_DB_PATH")
    if resolved_db_path:
        command.extend(["--db", resolved_db_path])
    if encryption_key:
        command.extend(["--encryption-key", encryption_key])
    if embedding_provider:
        command.extend(["--embedding-provider", embedding_provider])
    if embedding_model:
        command.extend(["--embedding-model", embedding_model])
    if embedding_url:
        command.extend(["--embedding-url", embedding_url])
    if embedding_api_key:
        command.extend(["--embedding-api-key", embedding_api_key])
    if vector_dimensions is not None:
        command.extend(["--vector-dimensions", str(vector_dimensions)])
    if reranker_url:
        command.extend(["--reranker-url", reranker_url])
    if reranker_model:
        command.extend(["--reranker-model", reranker_model])
    if reranker_api_key:
        command.extend(["--reranker-api-key", reranker_api_key])
    if llm_provider:
        command.extend(["--llm-provider", llm_provider])
    if llm_model:
        command.extend(["--llm-model", llm_model])
    if llm_base_url:
        command.extend(["--llm-base-url", llm_base_url])
    if llm_api_key:
        command.extend(["--llm-api-key", llm_api_key])
    if cognition_mode:
        normalized_cog = "llm-only" if cognition_mode == "llm_only" else cognition_mode
        command.extend(["--cognition-mode", normalized_cog])
    if background is not None:
        command.extend(["--background", "on" if background else "off"])
    if consolidate is not None:
        command.extend(["--consolidate", "on" if consolidate else "off"])
    if mounts:
        for mount_path in mounts:
            if mount_path and mount_path.strip():
                command.extend(["--mount", mount_path.strip()])
    if workspace_root and workspace_root.strip():
        command.extend(["--workspace-root", workspace_root.strip()])
    command.append("serve-stdio")
    if read_only:
        command.append("--read-only")
    return command


def build_dashboard_command(
    *,
    binary: Optional[str] = None,
    db_path: Optional[str] = None,
    encryption_key: Optional[str] = None,
    mounts: Optional[Sequence[str]] = None,
    workspace_root: Optional[str] = None,
    host: Optional[str] = None,
    port: Optional[int] = 7338,
    open_browser: bool = False,
    read_only: bool = True,
) -> list[str]:
    resolved_binary = (
        (binary if binary and binary != "quipu" else None)
        or os.environ.get("QUIPU_CORE_BINARY")
        or os.environ.get("QUIPU_BIN")
        or binary
        or "quipu"
    )
    command = [resolved_binary]
    resolved_db_path = db_path or os.environ.get("QUIPU_DB_PATH")
    if resolved_db_path:
        command.extend(["--db", resolved_db_path])
    if encryption_key:
        command.extend(["--encryption-key", encryption_key])
    if mounts:
        for mount_path in mounts:
            if mount_path and mount_path.strip():
                command.extend(["--mount", mount_path.strip()])
    if workspace_root and workspace_root.strip():
        command.extend(["--workspace-root", workspace_root.strip()])
    command.append("dashboard")
    if read_only:
        command.append("--read-only")
    if host:
        command.extend(["--host", host])
    if port is not None:
        command.extend(["--port", str(port)])
    if open_browser:
        command.append("--open")
    return command


def _default_local_command(*, binary: Optional[str] = None, db_path: Optional[str] = None) -> list[str]:
    return build_local_command(binary=binary, db_path=db_path)


__all__ = [
    "AggregateParams",
    "AnswerOptions",
    "BranchAbortParams",
    "BranchCreateParams",
    "CacheLayout",
    "CartridgeExportParams",
    "CartridgeListParams",
    "CognitionMode",
    "EmbeddingProvider",
    "FeedbackCorrection",
    "MemoryItemType",
    "MessageInput",
    "MetathinkMode",
    "MetathinkRunParams",
    "ObservationRecord",
    "PreflightParams",
    "QueryExpansionMode",
    "Quipu",
    "QuipuHttpTransport",
    "QuipuLaunchOptions",
    "QuipuProtocolError",
    "QuipuRpcError",
    "QuipuScope",
    "QuipuStdioTransport",
    "QuipuUnixSocketTransport",
    "RetrieveOptions",
    "SUPPORTED_METHODS",
    "SleepRunParams",
    "SynapseEdgeState",
    "ThinkingMode",
    "TimeFilter",
    "ToolCallRecord",
    "VerifyParams",
    "WorldSyncParams",
    "ZoomParams",
    "build_dashboard_command",
    "build_local_command",
    "resolve_socket_path",
    "validate_json_rpc_request",
    "validate_json_rpc_response",
    "validate_rpc_params",
]
