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
from typing import Any, Callable, Dict, Mapping, Optional, Sequence
from urllib.error import HTTPError
from urllib.request import Request, urlopen


JsonRpcTransport = Callable[[Mapping[str, Any]], Mapping[str, Any]]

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
THINKING_MODES = {"convergent", "continuation", "expansive"}


def _validate_query_expansion(options: Mapping[str, Any]) -> None:
    if "queryExpansion" not in options:
        return
    mode = options["queryExpansion"]
    if not isinstance(mode, str) or mode not in QUERY_EXPANSION_MODES:
        raise QuipuProtocolError("options.queryExpansion must be off, rules, or llm")


def _validate_thinking_mode(options: Mapping[str, Any]) -> None:
    if "thinkingMode" not in options:
        return
    mode = options["thinkingMode"]
    if not isinstance(mode, str) or mode not in THINKING_MODES:
        raise QuipuProtocolError("options.thinkingMode must be convergent, continuation, or expansive")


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
    allowed = {"query", "task", "mode", "scope", "budgetTokens", "needs", "time", "options", "branchId"}
    _reject_extra(params, allowed, "memory.retrieve params")
    _optional_string(params, "branchId", "memory.retrieve params")
    _require_non_empty_string(params.get("query"), "query")
    _optional_string(params, "task", "memory.retrieve params")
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
        _reject_extra(time, {"validAt", "eventWindowStart", "eventWindowEnd"}, "time")
        for key in ("validAt", "eventWindowStart", "eventWindowEnd"):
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


def _validate_answer(params: Mapping[str, Any]) -> None:
    allowed = {"query", "task", "mode", "scope", "budgetTokens", "needs", "time", "options", "branchId"}
    _reject_extra(params, allowed, "memory.answer params")
    _optional_string(params, "branchId", "memory.answer params")
    _require_non_empty_string(params.get("query"), "query")
    _optional_string(params, "task", "memory.answer params")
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
        _reject_extra(time, {"validAt", "eventWindowStart", "eventWindowEnd"}, "time")
        for key in ("validAt", "eventWindowStart", "eventWindowEnd"):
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
                "temporalHints",
                "factKeys",
                "facts",
                "queryExpansion",
                "thinkingMode",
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
    allowed = {"scope", "mode", "waves", "owner", "branchId"}
    _reject_extra(params, allowed, "memory.sleep.run params")
    if "scope" in params:
        _validate_scope(params["scope"])
    if "mode" in params and params["mode"] not in {"auto", "llm_only", "llm-only", "deterministic"}:
        raise QuipuProtocolError("mode must be auto, llm_only, or deterministic")
    if "waves" in params:
        waves = params["waves"]
        if isinstance(waves, bool) or not isinstance(waves, int) or waves < 1 or waves > 5:
            raise QuipuProtocolError("waves must be an integer between 1 and 5")
    _optional_string(params, "owner", "memory.sleep.run params")
    _optional_string(params, "branchId", "memory.sleep.run params")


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
    _reject_extra(params, set(), "memory.branch.list params")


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


@dataclass
class Quipu:
    """Thin Quipu SDK client that validates protocol shape and calls a transport."""

    transport: Optional[JsonRpcTransport] = None
    _next_id: int = field(default=1, init=False, repr=False)
    _id_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.transport is None:
            self.transport = QuipuStdioTransport(
                _default_local_command(),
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
    ) -> "Quipu":
        if command is not None:
            return cls.stdio(command, timeout=timeout)
        return cls(
            transport=QuipuStdioTransport(
                _default_local_command(binary=binary, db_path=db_path),
                timeout=timeout,
                socket_path=resolve_socket_path(db_path=db_path, socket_path=socket_path),
            )
        )

    @classmethod
    def stdio(cls, command: Sequence[str], *, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> "Quipu":
        return cls(transport=QuipuStdioTransport(command, timeout=timeout))

    @classmethod
    def unix(cls, socket_path: str, *, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> "Quipu":
        return cls(transport=QuipuUnixSocketTransport(socket_path, timeout=timeout))

    @classmethod
    def http(
        cls,
        url: str,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        headers: Optional[Mapping[str, str]] = None,
    ) -> "Quipu":
        return cls(transport=QuipuHttpTransport(url, timeout=timeout, headers=headers))

    def close(self) -> None:
        close = getattr(self.transport, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> "Quipu":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def call(self, method: str, params: Optional[Mapping[str, Any]] = None) -> Mapping[str, Any]:
        validate_rpc_params(method, params or {})
        with self._id_lock:
            req_id = f"py_{self._next_id}"
            self._next_id += 1
        request: Dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": dict(params or {}),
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

    def remember(self, **kwargs: Any) -> Mapping[str, Any]:
        return self.call("memory.remember", kwargs)

    def retrieve(self, **kwargs: Any) -> Mapping[str, Any]:
        return self.call("memory.retrieve", kwargs)

    def answer(self, **kwargs: Any) -> Mapping[str, Any]:
        return self.call("memory.answer", kwargs)

    def search(self, **kwargs: Any) -> Mapping[str, Any]:
        return self.call("memory.search", kwargs)

    def inspect(self, **kwargs: Any) -> Mapping[str, Any]:
        return self.call("memory.inspect", kwargs)

    def forget(self, **kwargs: Any) -> Mapping[str, Any]:
        return self.call("memory.forget", kwargs)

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
        return self.call("memory.core.get", kwargs)

    def core_update(self, **kwargs: Any) -> Mapping[str, Any]:
        return self.call("memory.core.update", kwargs)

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
        return self.call("memory.sleep.run", kwargs)

    def preflight(self, **kwargs: Any) -> Mapping[str, Any]:
        return self.call("memory.preflight", kwargs)

    def zoom(self, **kwargs: Any) -> Mapping[str, Any]:
        return self.call("memory.zoom", kwargs)

    def branch_create(self, **kwargs: Any) -> Mapping[str, Any]:
        return self.call("memory.branch.create", kwargs)

    def branch_list(self) -> Mapping[str, Any]:
        return self.call("memory.branch.list", {})

    def branch_diff(self, branch_id: str) -> Mapping[str, Any]:
        return self.call("memory.branch.diff", {"branchId": branch_id})

    def branch_merge(self, branch_id: str) -> Mapping[str, Any]:
        return self.call("memory.branch.merge", {"branchId": branch_id})

    def branch_abort(self, branch_id: str, **kwargs: Any) -> Mapping[str, Any]:
        params: Dict[str, Any] = {"branchId": branch_id, **kwargs}
        return self.call("memory.branch.abort", params)


def _default_local_command(*, binary: Optional[str] = None, db_path: Optional[str] = None) -> list[str]:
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
    command.append("serve-stdio")
    return command


__all__ = [
    "Quipu",
    "QuipuHttpTransport",
    "QuipuProtocolError",
    "QuipuRpcError",
    "QuipuStdioTransport",
    "QuipuUnixSocketTransport",
    "SUPPORTED_METHODS",
    "resolve_socket_path",
    "validate_json_rpc_request",
    "validate_json_rpc_response",
    "validate_rpc_params",
]
