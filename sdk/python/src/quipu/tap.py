"""Incremental live coding-agent session tap (`python3 -m quipu.tap`).

Tails or batch-ingests JSONL coding-agent transcripts (Claude Code, OpenCode,
Codex, and OpenAI-compatible chat logs) into Quipu via `memory.remember`,
persisting byte-offset cursors so repeated `--once` runs and `--watch` loops
ingest only newly appended turns without duplicating messages.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, TextIO

from . import Quipu


DEFAULT_MAX_TOOL_BYTES = 2048
DEFAULT_MAX_MESSAGE_BYTES = 32768
DEFAULT_STUDIO_PORT = 7338
CURSOR_VERSION = 1

_DATA_URI_RE = re.compile(r"data:[a-zA-Z0-9.+/-]+;base64,[A-Za-z0-9+/=\s]{128,}")
_BASE64_BLOB_RE = re.compile(r"^[A-Za-z0-9+/=\r\n]{512,}$")

_NON_CONVERSATIONAL_TYPES = {
    "file-history-snapshot",
    "progress",
    "queue-operation",
    "system",
    "summary",
    "ping",
    "heartbeat",
    "event_msg",
    "turn_context",
}


@dataclass
class NormalizedTurn:
    """Normalized turn ready for `Quipu.remember(...)`."""

    role: str
    content: str
    session_id: Optional[str] = None
    timestamp: Optional[str] = None
    cwd: Optional[str] = None
    project_id: Optional[str] = None
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    observations: List[Dict[str, Any]] = field(default_factory=list)
    source_uuid: Optional[str] = None
    source_format: str = "generic"


@dataclass
class TapStats:
    """Summary counters for one `SessionTap.poll_once()` or `watch()` run."""

    files_scanned: int = 0
    lines_read: int = 0
    turns_ingested: int = 0
    duplicates_skipped: int = 0
    lines_skipped: int = 0
    tool_calls_ingested: int = 0
    sleeps_run: int = 0
    sessions_touched: List[str] = field(default_factory=list)
    studio_command: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filesScanned": self.files_scanned,
            "linesRead": self.lines_read,
            "turnsIngested": self.turns_ingested,
            "duplicatesSkipped": self.duplicates_skipped,
            "linesSkipped": self.lines_skipped,
            "toolCallsIngested": self.tool_calls_ingested,
            "sleepsRun": self.sleeps_run,
            "sessionsTouched": list(self.sessions_touched),
            "studioCommand": self.studio_command,
        }


def default_db_path() -> str:
    env_db = os.environ.get("QUIPU_DB_PATH")
    if env_db and env_db.strip():
        return env_db.strip()
    home = os.environ.get("HOME") or str(Path.home())
    return os.path.join(home, ".quipu", "default", "quipu.lattice")


def default_state_file(db_path: Optional[str] = None) -> str:
    resolved_db = db_path or default_db_path()
    return f"{resolved_db}.tap-cursor.json"


def format_studio_command(
    db_path: Optional[str] = None,
    *,
    binary: str = "quipu",
    port: int = DEFAULT_STUDIO_PORT,
) -> str:
    resolved_db = db_path or default_db_path()
    bin_token = shlex.quote(binary) if " " in binary else binary
    db_token = shlex.quote(resolved_db) if any(ch.isspace() for ch in resolved_db) else resolved_db
    return f"{bin_token} --db {db_token} dashboard --read-only --port {port}"


def normalize_timestamp(raw: Any) -> Optional[str]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        ts = float(raw)
        # Convert millisecond epoch timestamps (> year 2286 in seconds) to seconds.
        if ts > 1e11:
            ts = ts / 1000.0
        if ts <= 0:
            return None
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        if text.isdigit():
            return normalize_timestamp(int(text))
        return text
    return None


def _normalize_git_origin(origin_url: str) -> Optional[str]:
    trimmed = origin_url.strip()
    if not trimmed:
        return None
    if trimmed.startswith(("/", "./", "../")) or re.match(r"^[A-Za-z]:[\\/]", trimmed):
        base = os.path.basename(trimmed.rstrip("/\\"))
        if base.lower().endswith(".git"):
            base = base[:-4]
        return f"repo:{base}" if base else None
    if "://" in trimmed:
        try:
            from urllib.parse import unquote, urlparse

            parsed = urlparse(trimmed)
            slug = unquote(parsed.path).strip("/")
            if slug.lower().endswith(".git"):
                slug = slug[:-4]
            if parsed.scheme == "file":
                slug = os.path.basename(slug)
            return f"repo:{slug}" if slug else None
        except Exception:
            return None
    scp_match = re.match(r"^(?:[^@/\s]+@)?[^:/\s]+:(.+)$", trimmed)
    if scp_match:
        slug = scp_match.group(1).strip("/")
        if slug.lower().endswith(".git"):
            slug = slug[:-4]
        return f"repo:{slug}" if slug else None
    base = os.path.basename(trimmed.rstrip("/\\"))
    if base.lower().endswith(".git"):
        base = base[:-4]
    return f"repo:{base}" if base else None


class _CwdProjectCache:
    def __init__(self) -> None:
        self._cache: Dict[str, Optional[str]] = {}

    def resolve(self, cwd: Optional[str], *, probe_git: bool = True) -> Optional[str]:
        if not cwd or not isinstance(cwd, str):
            return None
        cleaned = cwd.strip()
        if not cleaned:
            return None
        if cleaned in self._cache:
            return self._cache[cleaned]

        project_id: Optional[str] = None
        if probe_git and os.path.isdir(cleaned):
            try:
                origin = subprocess.run(
                    ["git", "config", "--get", "remote.origin.url"],
                    cwd=cleaned,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=1.0,
                    check=False,
                )
                if origin.returncode == 0 and origin.stdout.strip():
                    project_id = _normalize_git_origin(origin.stdout.strip())
                if not project_id:
                    top = subprocess.run(
                        ["git", "rev-parse", "--show-toplevel"],
                        cwd=cleaned,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        text=True,
                        timeout=1.0,
                        check=False,
                    )
                    if top.returncode == 0 and top.stdout.strip():
                        base = os.path.basename(top.stdout.strip().rstrip("/\\"))
                        if base:
                            project_id = f"repo:{base}"
            except (OSError, subprocess.SubprocessError):
                project_id = None

        if not project_id:
            base = os.path.basename(cleaned.rstrip("/\\"))
            if base and base not in {".", "..", "~"}:
                project_id = f"repo:{base}"

        self._cache[cleaned] = project_id
        return project_id


_DEFAULT_CWD_CACHE = _CwdProjectCache()


def cwd_to_project_id(cwd: Optional[str], *, probe_git: bool = True) -> Optional[str]:
    """Derive a stable `repo:<name>` Quipu `projectId` from a transcript `cwd`."""
    return _DEFAULT_CWD_CACHE.resolve(cwd, probe_git=probe_git)


def clamp_text(text: str, max_bytes: int = DEFAULT_MAX_TOOL_BYTES) -> str:
    """Sanitize data URIs / base64 mega-blobs and clamp UTF-8 length safely."""
    if not text:
        return ""
    cleaned = _DATA_URI_RE.sub("[data-uri omitted]", text)
    stripped = cleaned.strip()
    if len(stripped) >= 512 and _BASE64_BLOB_RE.match(stripped):
        return f"[base64 blob omitted ({len(stripped)} chars)]"
    encoded = cleaned.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return cleaned
    omitted = len(encoded) - max_bytes
    prefix = encoded[:max_bytes].decode("utf-8", errors="ignore")
    return f"{prefix}…[truncated {omitted} bytes]"


def _sanitize_value(value: Any, max_string_bytes: int, depth: int = 0) -> Any:
    if depth > 5:
        return "[nested value omitted]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return clamp_text(value, max_string_bytes)
    if isinstance(value, Mapping):
        out: Dict[str, Any] = {}
        for idx, (k, v) in enumerate(value.items()):
            if idx >= 32:
                out["__truncated_keys__"] = len(value) - 32
                break
            out[str(k)] = _sanitize_value(v, max_string_bytes, depth + 1)
        return out
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        items = [_sanitize_value(item, max_string_bytes, depth + 1) for item in list(value)[:24]]
        if len(value) > 24:
            items.append(f"…[{len(value) - 24} more items]")
        return items
    return clamp_text(str(value), max_string_bytes)


def clamp_json_payload(payload: Any, max_bytes: int = DEFAULT_MAX_TOOL_BYTES) -> str:
    """Return a valid, size-bounded JSON string suitable for `ToolCall.inputJson`/`outputJson`."""
    if payload is None:
        return "{}"
    parsed = payload
    if isinstance(payload, str):
        trimmed = payload.strip()
        if not trimmed:
            return "{}"
        if trimmed.startswith(("{", "[")):
            try:
                parsed = json.loads(trimmed)
            except ValueError:
                parsed = {"text": clamp_text(trimmed, max(64, max_bytes - 32))}
        else:
            parsed = {"text": clamp_text(trimmed, max(64, max_bytes - 32))}

    per_field_limit = max(96, max_bytes // 2)
    sanitized = _sanitize_value(parsed, per_field_limit)
    serialized = json.dumps(sanitized, ensure_ascii=False, separators=(",", ":"))
    if len(serialized.encode("utf-8")) <= max_bytes:
        return serialized
    fallback_text = clamp_text(serialized, max(64, max_bytes - 48))
    return json.dumps({"truncated": fallback_text}, ensure_ascii=False, separators=(",", ":"))


def _extract_block_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, Mapping):
        for key in ("text", "content", "output"):
            val = content.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return ""
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, Mapping):
                btype = str(item.get("type") or "").lower()
                if btype in {"thinking", "redacted_thinking", "tool_use", "tool_result", "image"}:
                    continue
                text_val = item.get("text")
                if isinstance(text_val, str) and text_val.strip():
                    parts.append(text_val.strip())
                elif btype in {"", "text", "input_text", "output_text"} and isinstance(item.get("content"), str):
                    cval = item["content"].strip()
                    if cval:
                        parts.append(cval)
        return "\n".join(parts).strip()
    return ""


def _extract_tool_result_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, Mapping):
                if item.get("type") == "image":
                    parts.append("[image omitted]")
                elif isinstance(item.get("text"), str) and item["text"].strip():
                    parts.append(item["text"].strip())
        return "\n".join(parts).strip()
    if isinstance(content, Mapping):
        return json.dumps(content, ensure_ascii=False, separators=(",", ":"))
    return ""


def _normalize_openai_tool_calls(
    raw_calls: Any,
    *,
    timestamp: Optional[str],
    max_tool_bytes: int,
    tool_map: Dict[str, str],
) -> List[Dict[str, Any]]:
    if not isinstance(raw_calls, Sequence) or isinstance(raw_calls, (str, bytes, bytearray)):
        return []
    normalized: List[Dict[str, Any]] = []
    for item in raw_calls:
        if not isinstance(item, Mapping):
            continue
        fn = item.get("function") if isinstance(item.get("function"), Mapping) else None
        tool_name = (
            (fn.get("name") if fn else None)
            or item.get("toolName")
            or item.get("tool_name")
            or item.get("name")
        )
        if not isinstance(tool_name, str) or not tool_name.strip():
            continue
        clean_name = tool_name.strip()
        call_id = item.get("id") or item.get("call_id") or item.get("tool_call_id")
        if isinstance(call_id, str) and call_id.strip():
            tool_map[call_id.strip()] = clean_name
            if len(tool_map) > 64:
                oldest_key = next(iter(tool_map))
                tool_map.pop(oldest_key, None)

        raw_input = (
            (fn.get("arguments") if fn else None)
            if (fn and "arguments" in fn)
            else item.get("inputJson", item.get("input", item.get("arguments")))
        )
        raw_output = item.get("outputJson", item.get("output", item.get("result")))
        is_err = bool(item.get("is_error") or item.get("isError") or item.get("status") == "error" or item.get("error"))
        status = "error" if is_err else str(item.get("status") or "success")

        record: Dict[str, Any] = {
            "toolName": clean_name,
            "inputJson": clamp_json_payload(raw_input, max_tool_bytes),
            "outputJson": clamp_json_payload(raw_output, max_tool_bytes),
            "status": status,
        }
        err_val = item.get("errorText") or item.get("error")
        if isinstance(err_val, str) and err_val.strip():
            record["errorText"] = clamp_text(err_val.strip(), max_tool_bytes)
        if timestamp:
            record["createdAt"] = timestamp
        normalized.append(record)
    return normalized


def normalize_transcript_record(
    record: Mapping[str, Any],
    *,
    file_context: Optional[Dict[str, Any]] = None,
    max_tool_bytes: int = DEFAULT_MAX_TOOL_BYTES,
    max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
    include_tool_results: bool = False,
    include_system: bool = False,
    probe_git: bool = True,
) -> Optional[NormalizedTurn]:
    """Auto-detect and normalize a single JSONL transcript object into a `NormalizedTurn`.

    Mutates `file_context` (when provided) to remember sticky `session_id`, `cwd`,
    and recent `tool_use_id -> tool_name` mappings across adjacent lines of a file.
    Returns `None` for metadata-only or skipped non-conversational lines.
    """
    ctx = file_context if file_context is not None else {}
    tool_map: Dict[str, str] = ctx.setdefault("tool_names", {})

    rec_type = str(record.get("type") or "").strip()
    rec_type_lower = rec_type.lower()

    timestamp = normalize_timestamp(
        record.get("timestamp")
        or record.get("createdAt")
        or record.get("created_at")
        or record.get("time")
    )
    session_id_raw = (
        record.get("sessionId")
        or record.get("session_id")
        or record.get("conversation_id")
        or record.get("conversationId")
        or record.get("thread_id")
    )
    if isinstance(session_id_raw, str) and session_id_raw.strip():
        ctx["session_id"] = session_id_raw.strip()
    cwd_raw = record.get("cwd") or record.get("workingDirectory") or record.get("working_directory")
    if isinstance(cwd_raw, str) and cwd_raw.strip():
        ctx["cwd"] = cwd_raw.strip()

    # 1. Codex CLI `session_meta` & `response_item` envelopes
    if rec_type_lower == "session_meta" and isinstance(record.get("payload"), Mapping):
        payload = record["payload"]
        if isinstance(payload.get("id"), str) and payload["id"].strip():
            ctx["session_id"] = payload["id"].strip()
        if isinstance(payload.get("cwd"), str) and payload["cwd"].strip():
            ctx["cwd"] = payload["cwd"].strip()
        return None

    if rec_type_lower == "response_item" and isinstance(record.get("payload"), Mapping):
        payload = dict(record["payload"])
        p_type = str(payload.get("type") or "").lower()
        if p_type == "message":
            unwrapped: Dict[str, Any] = {
                "role": payload.get("role"),
                "content": payload.get("content"),
                "timestamp": timestamp,
                "session_id": ctx.get("session_id"),
                "cwd": ctx.get("cwd"),
            }
            return normalize_transcript_record(
                unwrapped,
                file_context=ctx,
                max_tool_bytes=max_tool_bytes,
                max_message_bytes=max_message_bytes,
                include_tool_results=include_tool_results,
                include_system=include_system,
                probe_git=probe_git,
            )
        if p_type in {"function_call", "custom_tool_call"}:
            tname = str(payload.get("name") or "tool").strip() or "tool"
            cid = payload.get("call_id") or payload.get("id")
            if isinstance(cid, str) and cid.strip():
                tool_map[cid.strip()] = tname
            tc = {
                "toolName": tname,
                "inputJson": clamp_json_payload(payload.get("arguments", payload.get("input")), max_tool_bytes),
                "outputJson": "{}",
                "status": "success",
            }
            if timestamp:
                tc["createdAt"] = timestamp
            cwd_val = ctx.get("cwd")
            return NormalizedTurn(
                role="assistant",
                content=f"Called tool: {tname}",
                session_id=ctx.get("session_id"),
                timestamp=timestamp,
                cwd=cwd_val,
                project_id=cwd_to_project_id(cwd_val, probe_git=probe_git),
                tool_calls=[tc],
                source_format="codex",
            )
        if p_type in {"function_call_output", "custom_tool_call_output"}:
            cid = str(payload.get("call_id") or "").strip()
            tname = tool_map.get(cid, "tool_result")
            out_raw = payload.get("output")
            out_text = _extract_tool_result_text(out_raw)
            is_err = bool(payload.get("is_error")) or out_text.lower().startswith(("error:", "traceback"))
            if not is_err and not include_tool_results:
                return None
            tc = {
                "toolName": tname,
                "inputJson": "{}",
                "outputJson": clamp_json_payload(out_raw, max_tool_bytes),
                "status": "error" if is_err else "success",
            }
            observations: List[Dict[str, Any]] = []
            if is_err and out_text:
                clamped_err = clamp_text(out_text, max_tool_bytes)
                tc["errorText"] = clamped_err
                obs: Dict[str, Any] = {"type": "tool_error", "content": clamped_err}
                if timestamp:
                    obs["createdAt"] = timestamp
                observations.append(obs)
            if timestamp:
                tc["createdAt"] = timestamp
            summary = clamp_text(out_text, 600) or f"Tool {tname} output"
            cwd_val = ctx.get("cwd")
            return NormalizedTurn(
                role="tool",
                content=f"Tool {tname} {'failed' if is_err else 'result'}: {summary}",
                session_id=ctx.get("session_id"),
                timestamp=timestamp,
                cwd=cwd_val,
                project_id=cwd_to_project_id(cwd_val, probe_git=probe_git),
                tool_calls=[tc],
                observations=observations,
                source_format="codex",
            )
        return None

    if rec_type_lower in _NON_CONVERSATIONAL_TYPES:
        return None
    if record.get("isMeta") is True:
        return None

    session_id: Optional[str] = ctx.get("session_id")
    cwd_val: Optional[str] = ctx.get("cwd")
    explicit_project = record.get("projectId") or record.get("project_id")
    project_id = (
        explicit_project.strip()
        if isinstance(explicit_project, str) and explicit_project.strip()
        else cwd_to_project_id(cwd_val, probe_git=probe_git)
    )
    source_uuid = str(record["uuid"]).strip() if isinstance(record.get("uuid"), str) and record["uuid"].strip() else None

    # 2. Claude Code format (`type: "user" | "assistant"` with nested `message` or top-level `content`)
    is_claude_envelope = rec_type_lower in {"user", "assistant"} and (
        isinstance(record.get("message"), Mapping) or "content" in record
    )
    msg_obj: Mapping[str, Any] = (
        record["message"] if isinstance(record.get("message"), Mapping) else record
    )

    raw_role = msg_obj.get("role") or (rec_type_lower if rec_type_lower in {"user", "assistant", "tool"} else None)
    if not isinstance(raw_role, str) or not raw_role.strip():
        return None
    role = raw_role.strip().lower()
    if role in {"system", "developer"} and not include_system:
        return None

    raw_content = msg_obj.get("content")
    text_body = _extract_block_text(raw_content)

    tool_calls: List[Dict[str, Any]] = []
    observations: List[Dict[str, Any]] = []

    # Collect OpenAI/OpenCode style `tool_calls` or legacy `function_call`
    if "tool_calls" in msg_obj or "toolCalls" in msg_obj:
        tool_calls.extend(
            _normalize_openai_tool_calls(
                msg_obj.get("tool_calls") or msg_obj.get("toolCalls"),
                timestamp=timestamp,
                max_tool_bytes=max_tool_bytes,
                tool_map=tool_map,
            )
        )
    elif "tool_calls" in record or "toolCalls" in record:
        tool_calls.extend(
            _normalize_openai_tool_calls(
                record.get("tool_calls") or record.get("toolCalls"),
                timestamp=timestamp,
                max_tool_bytes=max_tool_bytes,
                tool_map=tool_map,
            )
        )
    if isinstance(msg_obj.get("function_call"), Mapping):
        tool_calls.extend(
            _normalize_openai_tool_calls(
                [msg_obj["function_call"]],
                timestamp=timestamp,
                max_tool_bytes=max_tool_bytes,
                tool_map=tool_map,
            )
        )

    # Collect Anthropic / Claude Code content-block `tool_use` and `tool_result` items
    has_only_tool_results = False
    any_error_tool_result = False
    tool_result_summaries: List[str] = []

    if isinstance(raw_content, Sequence) and not isinstance(raw_content, (str, bytes, bytearray)):
        saw_tool_result = False
        for block in raw_content:
            if not isinstance(block, Mapping):
                continue
            btype = str(block.get("type") or "").lower()
            if btype == "tool_use":
                tname = str(block.get("name") or block.get("toolName") or "tool").strip() or "tool"
                tid = block.get("id")
                if isinstance(tid, str) and tid.strip():
                    tool_map[tid.strip()] = tname
                    if len(tool_map) > 64:
                        tool_map.pop(next(iter(tool_map)), None)
                tc_item: Dict[str, Any] = {
                    "toolName": tname,
                    "inputJson": clamp_json_payload(block.get("input"), max_tool_bytes),
                    "outputJson": "{}",
                    "status": "success",
                }
                if timestamp:
                    tc_item["createdAt"] = timestamp
                tool_calls.append(tc_item)
            elif btype == "tool_result":
                saw_tool_result = True
                tid_str = str(block.get("tool_use_id") or "").strip()
                tname = (
                    tool_map.get(tid_str)
                    or (str(block["name"]).strip() if isinstance(block.get("name"), str) and block["name"].strip() else None)
                    or "tool_result"
                )
                is_err = bool(block.get("is_error"))
                res_text = _extract_tool_result_text(block.get("content"))
                if is_err:
                    any_error_tool_result = True
                if is_err or include_tool_results:
                    tc_res: Dict[str, Any] = {
                        "toolName": tname,
                        "inputJson": "{}",
                        "outputJson": clamp_json_payload(block.get("content"), max_tool_bytes),
                        "status": "error" if is_err else "success",
                    }
                    if is_err and res_text:
                        clamped_err = clamp_text(res_text, max_tool_bytes)
                        tc_res["errorText"] = clamped_err
                        obs_item: Dict[str, Any] = {"type": "tool_error", "content": clamped_err}
                        if timestamp:
                            obs_item["createdAt"] = timestamp
                        observations.append(obs_item)
                    if timestamp:
                        tc_res["createdAt"] = timestamp
                    tool_calls.append(tc_res)
                    short_res = clamp_text(res_text, 600) or ("error" if is_err else "ok")
                    tool_result_summaries.append(
                        f"Tool {tname} {'failed' if is_err else 'result'}: {short_res}"
                    )
        has_only_tool_results = saw_tool_result and not text_body

    # Handle OpenAI/OpenCode `role == "tool"` messages
    if role == "tool":
        call_id = str(msg_obj.get("tool_call_id") or record.get("tool_call_id") or "").strip()
        tname = (
            (str(msg_obj.get("name")).strip() if isinstance(msg_obj.get("name"), str) and msg_obj.get("name").strip() else None)
            or tool_map.get(call_id)
            or "tool_result"
        )
        is_err = bool(
            msg_obj.get("is_error")
            or record.get("is_error")
            or record.get("status") == "error"
            or text_body.lower().startswith(("error:", "traceback"))
        )
        if not is_err and not include_tool_results:
            return None
        if not tool_calls:
            tc_tool: Dict[str, Any] = {
                "toolName": tname,
                "inputJson": "{}",
                "outputJson": clamp_json_payload(raw_content, max_tool_bytes),
                "status": "error" if is_err else "success",
            }
            if is_err and text_body:
                clamped_err = clamp_text(text_body, max_tool_bytes)
                tc_tool["errorText"] = clamped_err
                obs_tool: Dict[str, Any] = {"type": "tool_error", "content": clamped_err}
                if timestamp:
                    obs_tool["createdAt"] = timestamp
                observations.append(obs_tool)
            if timestamp:
                tc_tool["createdAt"] = timestamp
            tool_calls.append(tc_tool)
        summary_body = clamp_text(text_body, 600) or ("error" if is_err else "ok")
        text_body = f"Tool {tname} {'failed' if is_err else 'result'}: {summary_body}"

    if has_only_tool_results:
        if not any_error_tool_result and not include_tool_results:
            return None
        role = "tool"
        text_body = "\n".join(tool_result_summaries) or "Tool execution result"

    if not text_body:
        if tool_calls:
            names = ", ".join(tc["toolName"] for tc in tool_calls[:6])
            text_body = f"Called tool(s): {names}"
        else:
            return None

    clamped_message = clamp_text(text_body, max_message_bytes)
    if not clamped_message.strip():
        return None

    fmt = "claude_code" if is_claude_envelope else "openai_jsonl"
    return NormalizedTurn(
        role=role,
        content=clamped_message,
        session_id=session_id,
        timestamp=timestamp,
        cwd=cwd_val,
        project_id=project_id,
        tool_calls=tool_calls,
        observations=observations,
        source_uuid=source_uuid,
        source_format=fmt,
    )


def discover_transcript_files(paths: Sequence[str | Path]) -> List[Path]:
    """Expand files and directories into a deterministic sorted list of `.jsonl` files."""
    discovered: List[Path] = []
    seen: set[str] = set()
    for raw in paths:
        p = Path(raw).expanduser()
        if p.is_file():
            key = os.path.abspath(str(p))
            if key not in seen and not key.endswith(".tap-cursor.json"):
                seen.add(key)
                discovered.append(Path(key))
        elif p.is_dir():
            for child in sorted(p.rglob("*.jsonl")):
                if not child.is_file():
                    continue
                key = os.path.abspath(str(child))
                if key not in seen and not key.endswith(".tap-cursor.json"):
                    seen.add(key)
                    discovered.append(Path(key))
    return discovered


class TapCursorStore:
    """Atomic JSON cursor store tracking per-file byte offsets and sleep counters."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self.files: Dict[str, Dict[str, Any]] = {}
        self.turns_since_sleep: int = 0
        self.sessions_since_sleep: List[str] = []
        self.total_turns_ingested: int = 0
        self.total_sleeps_run: int = 0
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, Mapping):
            return
        files = data.get("files")
        if isinstance(files, Mapping):
            self.files = {
                str(k): dict(v) for k, v in files.items() if isinstance(v, Mapping)
            }
        stats = data.get("stats")
        if isinstance(stats, Mapping):
            self.turns_since_sleep = int(stats.get("turns_since_sleep", 0) or 0)
            raw_sess = stats.get("sessions_since_sleep", [])
            if isinstance(raw_sess, list):
                self.sessions_since_sleep = [str(s) for s in raw_sess if isinstance(s, str)]
            self.total_turns_ingested = int(stats.get("total_turns_ingested", 0) or 0)
            self.total_sleeps_run = int(stats.get("total_sleeps_run", 0) or 0)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": CURSOR_VERSION,
            "files": self.files,
            "stats": {
                "turns_since_sleep": self.turns_since_sleep,
                "sessions_since_sleep": self.sessions_since_sleep,
                "total_turns_ingested": self.total_turns_ingested,
                "total_sleeps_run": self.total_sleeps_run,
            },
        }
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_path, self.path)


class SessionTap:
    """Incremental JSONL coding-agent session tap backed by a Quipu client."""

    def __init__(
        self,
        client: Optional[Quipu],
        paths: Sequence[str | Path],
        *,
        db_path: Optional[str] = None,
        state_file: Optional[str | Path] = None,
        scope_override: Optional[Mapping[str, Optional[str]]] = None,
        extract: bool = True,
        include_tool_results: bool = False,
        include_system: bool = False,
        max_tool_bytes: int = DEFAULT_MAX_TOOL_BYTES,
        max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
        sleep_every: Optional[int] = None,
        sleep_every_sessions: Optional[int] = None,
        sleep_on_idle: bool = False,
        idle_seconds: float = 30.0,
        sleep_mode: str = "auto",
        sleep_waves: int = 2,
        studio_port: int = DEFAULT_STUDIO_PORT,
        binary: str = "quipu",
        dry_run: bool = False,
        probe_git: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.client = client
        self.paths = list(paths)
        self.db_path = db_path or default_db_path()
        self.state_file = Path(state_file) if state_file else Path(default_state_file(self.db_path))
        self.cursor = TapCursorStore(self.state_file)
        self.scope_override: Dict[str, Optional[str]] = {
            k: v for k, v in (scope_override or {}).items() if v is not None
        }
        self.extract = extract
        self.include_tool_results = include_tool_results
        self.include_system = include_system
        self.max_tool_bytes = max_tool_bytes
        self.max_message_bytes = max_message_bytes
        self.sleep_every = sleep_every if (sleep_every and sleep_every > 0) else None
        self.sleep_every_sessions = (
            sleep_every_sessions if (sleep_every_sessions and sleep_every_sessions > 0) else None
        )
        self.sleep_on_idle = sleep_on_idle
        self.idle_seconds = max(0.0, idle_seconds)
        self.sleep_mode = sleep_mode
        self.sleep_waves = sleep_waves
        self.studio_port = studio_port
        self.binary = binary
        self.dry_run = dry_run
        self.probe_git = probe_git
        self._clock = clock
        self._last_ingest_monotonic: Optional[float] = None
        self._last_scope: Optional[Dict[str, Optional[str]]] = (
            dict(self.scope_override) if self.scope_override else None
        )

    @property
    def studio_command(self) -> str:
        return format_studio_command(self.db_path, binary=self.binary, port=self.studio_port)

    def _build_scope(self, turn: NormalizedTurn) -> Dict[str, Optional[str]]:
        scope: Dict[str, Optional[str]] = {}
        if turn.project_id:
            scope["projectId"] = turn.project_id
        scope.update(self.scope_override)
        return scope

    def _idempotency_key(self, file_key: str, line_offset: int, turn: NormalizedTurn) -> str:
        h = hashlib.sha256()
        h.update(b"quipu:tap:v1:")
        h.update((turn.session_id or file_key).encode("utf-8", errors="replace"))
        h.update(b"\x1f")
        if turn.source_uuid:
            h.update(turn.source_uuid.encode("utf-8", errors="replace"))
        else:
            h.update(f"{file_key}:{line_offset}:{turn.role}:{turn.content}".encode("utf-8", errors="replace"))
        return f"tap:{h.hexdigest()[:24]}"

    def _trigger_sleep(self, stats: TapStats) -> None:
        if self.dry_run or self.client is None:
            return
        sleep_kwargs: Dict[str, Any] = {
            "mode": self.sleep_mode,
            "waves": self.sleep_waves,
            "owner": "quipu-tap",
        }
        if self._last_scope:
            sleep_kwargs["scope"] = dict(self._last_scope)
        self.client.sleep_run(**sleep_kwargs)
        stats.sleeps_run += 1
        self.cursor.turns_since_sleep = 0
        self.cursor.sessions_since_sleep = []
        self.cursor.total_sleeps_run += 1

    def _maybe_trigger_periodic_sleep(self, stats: TapStats) -> None:
        if self.sleep_every is not None and self.cursor.turns_since_sleep >= self.sleep_every:
            self._trigger_sleep(stats)
            return
        if (
            self.sleep_every_sessions is not None
            and len(self.cursor.sessions_since_sleep) >= self.sleep_every_sessions
        ):
            self._trigger_sleep(stats)

    def poll_once(self, *, finalize_idle: bool = False) -> TapStats:
        """Scan all configured transcript files from their saved byte offsets."""
        stats = TapStats(studio_command=self.studio_command)
        files = discover_transcript_files(self.paths)
        stats.files_scanned = len(files)
        cursor_dirty = False

        for file_path in files:
            file_key = os.path.abspath(str(file_path))
            try:
                st = file_path.stat()
            except OSError:
                continue

            entry = dict(self.cursor.files.get(file_key) or {})
            saved_offset = int(entry.get("offset", 0) or 0)
            saved_inode = entry.get("inode")

            # Reset cursor if the file shrunk or was replaced by a smaller file.
            if st.st_size < saved_offset or (saved_inode is not None and saved_inode != st.st_ino and st.st_size < saved_offset):
                saved_offset = 0
                entry["tool_names"] = {}

            if st.st_size == saved_offset:
                continue

            file_ctx: Dict[str, Any] = {
                "session_id": entry.get("session_id") or file_path.stem,
                "cwd": entry.get("cwd"),
                "tool_names": dict(entry.get("tool_names") or {}),
            }

            new_offset = saved_offset
            try:
                with file_path.open("rb") as fh:
                    fh.seek(saved_offset)
                    while True:
                        line_start = fh.tell()
                        raw_line = fh.readline()
                        if not raw_line:
                            break
                        # Only consume complete newline-terminated lines so concurrent
                        # writers mid-flush are retried cleanly on the next poll.
                        if not raw_line.endswith(b"\n"):
                            break
                        new_offset = fh.tell()
                        stats.lines_read += 1

                        line_str = raw_line.decode("utf-8", errors="replace").strip()
                        if not line_str:
                            stats.lines_skipped += 1
                            continue
                        try:
                            record = json.loads(line_str)
                        except ValueError:
                            stats.lines_skipped += 1
                            continue
                        if not isinstance(record, Mapping):
                            stats.lines_skipped += 1
                            continue

                        turn = normalize_transcript_record(
                            record,
                            file_context=file_ctx,
                            max_tool_bytes=self.max_tool_bytes,
                            max_message_bytes=self.max_message_bytes,
                            include_tool_results=self.include_tool_results,
                            include_system=self.include_system,
                            probe_git=self.probe_git,
                        )
                        if turn is None:
                            stats.lines_skipped += 1
                            continue

                        session_id = turn.session_id or file_path.stem
                        scope = self._build_scope(turn)
                        if scope:
                            self._last_scope = dict(scope)

                        msg_obj: Dict[str, Any] = {
                            "role": turn.role,
                            "content": turn.content,
                        }
                        if turn.timestamp:
                            msg_obj["createdAt"] = turn.timestamp

                        rem_params: Dict[str, Any] = {
                            "sessionId": session_id,
                            "messages": [msg_obj],
                            "extract": self.extract,
                            "idempotencyKey": self._idempotency_key(file_key, line_start, turn),
                            "metadata": {"source": "quipu.tap", "format": turn.source_format},
                        }
                        if scope:
                            rem_params["scope"] = scope
                        if turn.tool_calls:
                            rem_params["toolCalls"] = turn.tool_calls
                        if turn.observations:
                            rem_params["observations"] = turn.observations

                        if not self.dry_run and self.client is not None:
                            res = self.client.remember(**rem_params)
                            if res.get("status") == "duplicate":
                                stats.duplicates_skipped += 1
                                continue

                        stats.turns_ingested += 1
                        stats.tool_calls_ingested += len(turn.tool_calls)
                        if session_id not in stats.sessions_touched:
                            stats.sessions_touched.append(session_id)

                        self._last_ingest_monotonic = self._clock()
                        if not self.dry_run:
                            entry["turns_ingested"] = int(entry.get("turns_ingested", 0) or 0) + 1
                            self.cursor.turns_since_sleep += 1
                            self.cursor.total_turns_ingested += 1
                            if session_id not in self.cursor.sessions_since_sleep:
                                self.cursor.sessions_since_sleep.append(session_id)
                            self._maybe_trigger_periodic_sleep(stats)
            except OSError:
                continue

            if new_offset != saved_offset and not self.dry_run:
                entry["offset"] = new_offset
                entry["inode"] = st.st_ino
                entry["session_id"] = file_ctx.get("session_id")
                entry["cwd"] = file_ctx.get("cwd")
                entry["tool_names"] = dict(list((file_ctx.get("tool_names") or {}).items())[-64:])
                entry["updated_at"] = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                self.cursor.files[file_key] = entry
                cursor_dirty = True

        if finalize_idle and self.sleep_on_idle and self.cursor.turns_since_sleep > 0 and not self.dry_run:
            self._trigger_sleep(stats)
            cursor_dirty = True

        if cursor_dirty and not self.dry_run:
            self.cursor.save()

        return stats

    def watch(
        self,
        *,
        poll_interval: float = 1.0,
        max_polls: Optional[int] = None,
        out: Optional[TextIO] = None,
        quiet: bool = False,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> TapStats:
        """Continuously tail transcript files until interrupted or `max_polls` reached."""
        stream = out or sys.stdout
        if not quiet:
            stream.write(
                f"[quipu.tap] Watching {len(self.paths)} path(s) -> {self.db_path}\n"
                f"[quipu.tap] Live zero-lock Quipu Studio: {self.studio_command}\n"
            )
            stream.flush()

        aggregate = TapStats(studio_command=self.studio_command)
        polls = 0
        try:
            while True:
                step = self.poll_once(finalize_idle=False)
                aggregate.files_scanned = max(aggregate.files_scanned, step.files_scanned)
                aggregate.lines_read += step.lines_read
                aggregate.turns_ingested += step.turns_ingested
                aggregate.duplicates_skipped += step.duplicates_skipped
                aggregate.lines_skipped += step.lines_skipped
                aggregate.tool_calls_ingested += step.tool_calls_ingested
                aggregate.sleeps_run += step.sleeps_run
                for sid in step.sessions_touched:
                    if sid not in aggregate.sessions_touched:
                        aggregate.sessions_touched.append(sid)

                if step.turns_ingested > 0 and not quiet:
                    stream.write(
                        f"[quipu.tap] +{step.turns_ingested} turn(s) "
                        f"({step.tool_calls_ingested} tool call(s), {step.sleeps_run} sleep(s))\n"
                    )
                    stream.flush()

                if (
                    self.sleep_on_idle
                    and not self.dry_run
                    and self.cursor.turns_since_sleep > 0
                    and self._last_ingest_monotonic is not None
                    and (self._clock() - self._last_ingest_monotonic) >= self.idle_seconds
                ):
                    idle_stats = TapStats()
                    self._trigger_sleep(idle_stats)
                    if idle_stats.sleeps_run > 0:
                        self.cursor.save()
                        aggregate.sleeps_run += idle_stats.sleeps_run
                        if not quiet:
                            stream.write("[quipu.tap] Idle threshold reached; completed memory.sleep.run\n")
                            stream.flush()

                polls += 1
                if max_polls is not None and polls >= max_polls:
                    break
                sleep_fn(max(0.05, poll_interval))
        except KeyboardInterrupt:
            if not self.dry_run:
                self.cursor.save()
        return aggregate


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m quipu.tap",
        description="Incrementally tap coding-agent JSONL session transcripts into Quipu.",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="One or more JSONL transcript files or directories containing *.jsonl sessions.",
    )
    parser.add_argument("--db", dest="db_path", default=None, help="Quipu .lattice database path.")
    parser.add_argument("--socket", dest="socket_path", default=None, help="Quipu daemon Unix socket path.")
    parser.add_argument("--http", dest="http_url", default=None, help="Quipu HTTP JSON-RPC endpoint URL.")
    parser.add_argument("--binary", default="quipu", help="Quipu CLI binary path (default: quipu).")
    parser.add_argument(
        "--state-file",
        default=None,
        help="Byte-offset cursor state file (default: <db>.tap-cursor.json).",
    )
    parser.add_argument("--project", "--project-id", dest="project_id", default=None, help="Override scope.projectId.")
    parser.add_argument("--user", "--user-id", dest="user_id", default=None, help="Optional scope.userId.")
    parser.add_argument("--agent", "--agent-id", dest="agent_id", default=None, help="Optional scope.agentId.")
    parser.add_argument("--tenant", "--tenant-id", dest="tenant_id", default=None, help="Optional scope.tenantId.")
    parser.add_argument(
        "--embedding-provider",
        default=None,
        help="Embedding provider when spawning Quipu (e.g., local, ollama, openai, openrouter).",
    )
    parser.add_argument("--reranker-url", default=None, help="Reranker URL or 'local' when spawning Quipu.")
    parser.add_argument("--encryption-key", default=None, help="Vault encryption passphrase when spawning Quipu.")
    parser.add_argument("--llm-provider", default=None, help="LLM provider when spawning Quipu.")
    parser.add_argument("--llm-model", default=None, help="LLM model when spawning Quipu.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--once", action="store_true", help="Ingest newly appended turns once and exit (default).")
    mode_group.add_argument("--watch", action="store_true", help="Continuously poll transcript files for new turns.")
    parser.add_argument("--poll-interval", type=float, default=1.0, help="Seconds between polls in --watch mode.")
    parser.add_argument("--max-polls", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--no-extract", action="store_true", help="Disable inline/background extraction on remember.")
    parser.add_argument(
        "--include-tool-results",
        action="store_true",
        help="Ingest non-error tool result turns in addition to assistant tool calls and tool failures.",
    )
    parser.add_argument("--include-system", action="store_true", help="Include system/developer role messages.")
    parser.add_argument(
        "--max-tool-bytes",
        type=int,
        default=DEFAULT_MAX_TOOL_BYTES,
        help=f"Maximum bytes per clamped tool input/output JSON (default: {DEFAULT_MAX_TOOL_BYTES}).",
    )
    parser.add_argument(
        "--sleep-every",
        type=int,
        default=None,
        help="Trigger memory.sleep.run automatically every N ingested turns.",
    )
    parser.add_argument(
        "--sleep-every-sessions",
        type=int,
        default=None,
        help="Trigger memory.sleep.run automatically every N distinct sessions.",
    )
    parser.add_argument(
        "--sleep-on-idle",
        action="store_true",
        help="Trigger memory.sleep.run when idle after ingesting new turns.",
    )
    parser.add_argument(
        "--idle-seconds",
        type=float,
        default=30.0,
        help="Idle seconds before --sleep-on-idle triggers in --watch mode (default: 30).",
    )
    parser.add_argument(
        "--sleep-mode",
        choices=("auto", "llm_only", "deterministic"),
        default="auto",
        help="Cognition mode for automatic memory.sleep.run passes.",
    )
    parser.add_argument("--sleep-waves", type=int, default=2, help="Waves (1..5) for automatic sleep passes.")
    parser.add_argument(
        "--studio-port",
        type=int,
        default=DEFAULT_STUDIO_PORT,
        help=f"Port printed in the --read-only Quipu Studio command (default: {DEFAULT_STUDIO_PORT}).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Parse and count turns without writing to Quipu.")
    parser.add_argument("--json", action="store_true", help="Emit summary statistics as JSON.")
    parser.add_argument("--quiet", action="store_true", help="Suppress human-readable status banners.")
    return parser


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    client: Optional[Quipu] = None,
    out: Optional[TextIO] = None,
) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    stream = out or sys.stdout

    resolved_db = args.db_path or default_db_path()
    scope_override = {
        "projectId": args.project_id,
        "userId": args.user_id,
        "agentId": args.agent_id,
        "tenantId": args.tenant_id,
    }

    owned_client: Optional[Quipu] = None
    active_client = client
    if active_client is None and not args.dry_run:
        if args.http_url:
            owned_client = Quipu.http(args.http_url)
        elif args.socket_path and not args.db_path:
            owned_client = Quipu.unix(args.socket_path)
        else:
            owned_client = Quipu.local(
                binary=args.binary,
                db_path=resolved_db,
                socket_path=args.socket_path,
                embedding_provider=args.embedding_provider,
                reranker_url=args.reranker_url,
                encryption_key=args.encryption_key,
                llm_provider=args.llm_provider,
                llm_model=args.llm_model,
            )
        active_client = owned_client

    try:
        tap = SessionTap(
            active_client,
            args.paths,
            db_path=resolved_db,
            state_file=args.state_file,
            scope_override=scope_override,
            extract=not args.no_extract,
            include_tool_results=args.include_tool_results,
            include_system=args.include_system,
            max_tool_bytes=args.max_tool_bytes,
            sleep_every=args.sleep_every,
            sleep_every_sessions=args.sleep_every_sessions,
            sleep_on_idle=args.sleep_on_idle,
            idle_seconds=args.idle_seconds,
            sleep_mode=args.sleep_mode,
            sleep_waves=args.sleep_waves,
            studio_port=args.studio_port,
            binary=args.binary,
            dry_run=args.dry_run,
        )

        if args.watch:
            stats = tap.watch(
                poll_interval=args.poll_interval,
                max_polls=args.max_polls,
                out=stream,
                quiet=args.quiet or args.json,
            )
        else:
            stats = tap.poll_once(finalize_idle=True)

        if args.json:
            stream.write(json.dumps(stats.to_dict(), indent=2) + "\n")
        elif not args.quiet and not args.watch:
            stream.write(
                f"[quipu.tap] Ingested {stats.turns_ingested} turn(s) across "
                f"{len(stats.sessions_touched)} session(s) "
                f"({stats.tool_calls_ingested} tool call(s), {stats.sleeps_run} sleep(s)).\n"
                f"[quipu.tap] Watch live in Quipu Studio (zero lock contention):\n"
                f"  {stats.studio_command}\n"
            )
        stream.flush()
        return 0
    finally:
        if owned_client is not None:
            owned_client.close()


if __name__ == "__main__":
    raise SystemExit(main())
