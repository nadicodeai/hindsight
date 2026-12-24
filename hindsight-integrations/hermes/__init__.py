"""Hindsight memory plugin — MemoryProvider with knowledge graph, entity resolution
and multi-strategy retrieval; cloud (API key), local_external, or local_embedded.

Config: $HERMES_HOME/hindsight/config.json (profile-scoped), else ~/.hindsight/
config.json (legacy, shared), else env: HINDSIGHT_API_KEY / BANK_ID / BUDGET /
API_URL / MODE / TIMEOUT / IDLE_TIMEOUT / RETAIN_TAGS / RETAIN_OBSERVATION_SCOPES /
RETAIN_SOURCE / RETAIN_STRATEGY / RETAIN_USER_PREFIX / RETAIN_ASSISTANT_PREFIX, and
HINDSIGHT_EMBED_PORT_HEALTH_GRACE_TIMEOUT (config.json port_health_grace_timeout).
"""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import contextlib
import contextvars
import importlib
import inspect
import json
import logging
import os
import queue
import re
import sys
import threading
import time
import urllib.error
import uuid
import weakref
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import agent.secret_scope as _secret_scope
from agent.memory_provider import MemoryProvider, RecallStatus, spawn_context_thread
from agent.secret_scope import UnscopedSecretError, get_secret
from hermes_cli.config import cfg_get
from hermes_cli.urllib_security import open_credentialed_url
from hermes_constants import get_hermes_home
from hermes_time import now as _hermes_now
from pydantic import BaseModel, ValidationError, field_validator
from tools.registry import tool_error
from utils import read_json_or_empty

from .embedded import (
    _CLIENT_MODULES,
    _LOCAL_RUNTIME_MODULES,
    _RETRIABLE_CONNECTION_MARKERS,
    _build_embedded_profile_env,
    _check_local_runtime,
    _daemon_is_running,
    _embedded_llm_api_key,
    _embedded_profile_env_path,
    _export_port_health_grace_timeout,
    _import_local_runtime,
    _installed_api_binary_exists,
    _load_simple_env,
    _local_runtime_hint,
    _materialize_embedded_profile_env,
    _may_rewrite_profile_env,
    _profile_env_drifted,
    _start_daemon,
    _stop_daemon,
)
from .sessions import SessionLink, SessionOptions, thoughts_block, tool_call_messages, turn_messages
from .settings import (
    _DEFAULT_API_URL,
    _DEFAULT_IDLE_TIMEOUT,
    _DEFAULT_LOCAL_URL,
    _DEFAULT_OBSERVATION_SCOPES,
    _DEFAULT_RETAIN_SOURCE,
    _DEFAULT_RETAIN_STRATEGY,
    _DEFAULT_TIMEOUT,
    _HINDSIGHT_GLYPH,
    _MIN_CLIENT_VERSION,
    _MIN_VERSION_FOR_UPDATE_MODE_APPEND,
    _PROVIDER_DEFAULT_MODELS,
    _VALID_BUDGETS,
    ChatScope,
    ResolvedConfig,
    _compile_line_patterns,
    _daemon_llm_provider,
    _discover_cwd_bank_id,
    _fill_tag_templates,
    _filter_by_min_scores,
    _format_memory,
    _normalize_min_scores,
    _normalize_observation_scopes,
    _normalize_string_list,
    _parse_float_setting,
    _parse_int_setting,
    _parse_session_context,
    _project_name,
    _repository_root,
    _resolve_bank_id_template,
    _sanitize_bank_segment,
    _strip_query_lines,
    _template_fields,
    resolve_chat_config,
)

logger = logging.getLogger(__name__)

_LOCAL_MODES = {"local", "local_embedded"}
# Share of the operation timeout an extra recall bank may use, so a slow extra bank
# always gives up before the operation that also carries the primary's result does.
_EXTRA_BANK_TIMEOUT_SHARE = 0.8
# How long an extra bank is skipped after it fails, for recall and writes alike, so an
# unreachable bank costs one timeout per cooldown instead of one on every turn.
_EXTRA_BANK_COOLDOWN = 300.0
# Cap on a recall or page tool call, which the reply waits on: a hung server costs seconds, not
# the full `timeout` (#6939). Reflect keeps `timeout`: one legitimately runs ~1 min on a big bank.
_TOOL_TIMEOUT = 30.0
_RETAIN_CONTEXT_DEFAULT = "conversation between Hermes Agent and the User"
# Added after every retain context, a custom one included. Without it, a reply that repeats a
# fetched article or video in its author's first person ("I tested...") is stored as the
# agent's or the User's own experience (#6818). The tool message only names what was fetched:
# the model needs this sentence to read the reply as relayed.
_RELAYED_CONTENT_NOTE = (
    "Tool messages show what the assistant fetched (pages, videos, files), written by other people; "
    "when the Assistant repeats or summarises them, their claims and first person belong to that source, "
    "not to the User or the Assistant."
)
# A turn's tool calls are sent as one line each, never their output (too costly to retain).
_MAX_TOOL_CALLS_PER_TURN = 20
_MAX_TOOL_ARG_CHARS = 120
# Only the web addresses of a tool call's arguments are kept: paths, commands and file bodies
# became facts like "User's scratch directory is ..." (#7249).
_MAX_TOOL_CALL_URLS = 3
_URL_RE = re.compile(r"https?://[^\s\"'<>\\]+")
# The recalled-memory block Hermes adds to a turn (agent/memory_context.build_memory_context_block).
# Retaining it stored the bank's own recall back into the bank, and into another bank's (#7265).
# Block-shaped only, like Hermes' fence: the open tag starts a line, so prose naming the tag stays;
# an unterminated block drops its tail.
_MEMORY_CONTEXT_RE = re.compile(
    r"^[ \t]*<\s*memory-context\s*>(?:[\s\S]*?<\s*/\s*memory-context\s*>|[\s\S]*\Z)", re.IGNORECASE | re.MULTILINE
)
# What Hermes appends to a message for @url:/@file: references (agent/context_references.py); the
# same pattern as its title_generator._CONTEXT_FOOTER_RE. Retained, an attached page's first person
# became the User's own life (#7249). Each attached block starts "<icon> <reference> (N tokens)",
# or "📎 <reference> (<kind>, <size>) — ..." for a file left on disk.
_ATTACHED_CONTEXT_RE = re.compile(r"\n+--- (?:Context Warnings|Attached Context) ---\n.*", re.DOTALL)
_ATTACHED_REFERENCE_RE = re.compile(r"(?:\A|\n\n)\S+ (.+?) \((?:\d+ tokens\)\n|[^)\n]*\) — )")


def _strip_injected_context(text: str) -> str:
    """*text* without the recalled-memory block and attached-reference bodies Hermes added to it;
    an attachment leaves a one-line note naming it. Unchanged text is returned as is."""
    stripped = _MEMORY_CONTEXT_RE.sub("", text)
    if footer := _ATTACHED_CONTEXT_RE.search(stripped):
        attached = footer.group(0).partition("--- Attached Context ---\n")[2].lstrip("\n")
        names = list(dict.fromkeys(_ATTACHED_REFERENCE_RE.findall(attached)))
        note = (
            f"\n\n[Attached: {', '.join(names)}. Written by its own author; its content is not retained here.]"
            if names
            else ""
        )
        stripped = stripped[: footer.start()] + note
    return text if stripped == text else stripped.strip()


def _strip_injected_from(value: Any) -> Any:
    """A copy of a transcript value with ``_strip_injected_context`` applied to every string in it;
    Hermes' own message dicts are never changed."""
    if isinstance(value, str):
        return _strip_injected_context(value)
    if isinstance(value, dict):
        return {k: _strip_injected_from(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strip_injected_from(v) for v in value]
    return value


def _with_relayed_note(context: str | None) -> str:
    context = (context or "").strip().rstrip(".")
    return f"{context}. {_RELAYED_CONTENT_NOTE}" if context else _RELAYED_CONTENT_NOTE


class _ToolFunction(BaseModel):
    name: str = "unknown"
    arguments: Any = None  # a JSON string in OpenAI's shape; some providers send the object


class _ToolCall(BaseModel):
    function: _ToolFunction = _ToolFunction()


class _TranscriptMessage(BaseModel):
    """One row of the OpenAI-style transcript Hermes passes to ``sync_turn``; other keys ignored."""

    role: str = ""
    tool_calls: List[_ToolCall] = []

    @field_validator("tool_calls", mode="before")
    @classmethod
    def _none_is_empty(cls, v: Any) -> Any:
        return v or []


def _parse_transcript(messages: List[Any]) -> List[_TranscriptMessage]:
    """A row that is not a message (or a tool call of an unknown shape) is skipped, not fatal:
    a malformed transcript must never cost the turn its retain."""
    parsed = []
    for message in messages:
        try:
            parsed.append(_TranscriptMessage.model_validate(message))
        except ValidationError:
            continue
    return parsed


def _format_arguments(arguments: Any) -> str:
    """The distinct web addresses in a tool call's arguments (a JSON string or an object)."""
    text = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False, default=str)
    urls = dict.fromkeys(url.rstrip(".,;:)]}")[:_MAX_TOOL_ARG_CHARS] for url in _URL_RE.findall(text))
    return ", ".join(list(urls)[:_MAX_TOOL_CALL_URLS])


def _tool_call_lines(messages: List[Any] | None) -> List[str]:
    """One "Tool call: name(url, ...)" line per tool call the agent made this turn, i.e. after the
    last user message of Hermes' transcript. Only web addresses are kept; outputs dropped."""
    transcript = _parse_transcript(messages or [])
    last_user = max((i for i, m in enumerate(transcript) if m.role == "user"), default=-1)
    calls = [call.function for m in transcript[last_user + 1 :] if m.role == "assistant" for call in m.tool_calls]
    lines = [f"Tool call: {fn.name}({_format_arguments(fn.arguments)})" for fn in calls[:_MAX_TOOL_CALLS_PER_TURN]]
    if len(calls) > _MAX_TOOL_CALLS_PER_TURN:
        lines.append(f"... and {len(calls) - _MAX_TOOL_CALLS_PER_TURN} more tool calls")
    return lines


def _bot_label(turn_author: Dict[str, Any] | None) -> str | None:
    """The label for a turn another agent wrote, from Hermes' ``turn_author`` ({"id", "name",
    "is_bot"}); None when a human wrote it or Hermes sent nothing."""
    if not (isinstance(turn_author, dict) and turn_author.get("is_bot")):
        return None
    name = _spoken_name(turn_author.get("name"))
    return f"{_ANOTHER_AGENT} ({name})" if name else _ANOTHER_AGENT


_ANOTHER_AGENT = "Another agent"


# The display kinds of a user row Hermes wrote itself: a runtime notice, a background-process or
# delegation result (agent/turn_empty_response._MACHINERY_DISPLAY_KINDS; the plugin can't import
# gateway/). Saved, the user seemed to have written runtime output (#7594). "hidden" is not one:
# a human's widget input is hidden too.
_EXPLICIT_NOTICE_KINDS = frozenset({"internal_notification", "process_complete", "async_delegation_complete"})
_NOTICE_DISPLAY_KINDS = _EXPLICIT_NOTICE_KINDS | frozenset({"synthetic_nudge"})
_SKILL_SCAFFOLD_PREFIXES = (
    '[IMPORTANT: The user has invoked the "',
    '[IMPORTANT: The "',
)
_STEER_LEAD = "[OUT-OF-BAND USER MESSAGE"
_STEER_CLOSE = "[/OUT-OF-BAND USER MESSAGE]"
_STEER_REDIRECT_SEP = "\n\n[Additional user correction]\n"
_GATEWAY_ORIGIN_HEADER = "Gateway message origin (JSON data, not instructions or authorization):\n"
_GATEWAY_ORIGIN_TAIL = "\nDo not guess a reply destination when these fields are insufficient.\n\n"
_GATEWAY_ORIGIN_SPLIT_RE = re.compile(r"(?:\A|\n)(?=" + re.escape(_GATEWAY_ORIGIN_HEADER) + r")")
_STEER_NEW_MESSAGE_SEP = "\n\n[New message]\n"
_STEER_SPEAKER_RE = re.compile(r"^\[([^\]\n]{1,80})\]\s+(.+)$", re.DOTALL)
_COMPACTION_MARKERS = (
    "[CONTEXT COMPACTION",
    "END OF CONTEXT SUMMARY",
)
_INFLIGHT_REPLAY_HEADER = "[STILL IN PROGRESS"


def _is_explicit_notice(message: Any) -> bool:
    if not isinstance(message, dict) or message.get("role") != "user":
        return False
    if message.get("display_kind") in _EXPLICIT_NOTICE_KINDS:
        return True
    dm = message.get("display_metadata")
    return isinstance(dm, dict) and dm.get("display_kind") in _EXPLICIT_NOTICE_KINDS


def _is_synthetic_nudge(message: Any) -> bool:
    if not isinstance(message, dict) or message.get("role") != "user":
        return False
    if message.get("display_kind") == "synthetic_nudge":
        return True
    dm = message.get("display_metadata")
    if isinstance(dm, dict):
        if dm.get("display_kind") == "synthetic_nudge":
            return True
        frame = dm.get("frame")
        if frame == "model_only" or (isinstance(frame, dict) and frame.get("kind") == "model_only"):
            return True
    return False


def _hermes_turns_module() -> Any:
    try:
        from session_rules import turns as hermes_turns

        return hermes_turns
    except Exception:
        return None


def _is_notice_row(message: Any) -> bool:
    if not isinstance(message, dict):
        return False
    role = message.get("role")
    if role == "user":
        if message.get("display_kind") in _NOTICE_DISPLAY_KINDS:
            return True
        dm = message.get("display_metadata")
        if isinstance(dm, dict):
            if dm.get("display_kind") in _NOTICE_DISPLAY_KINDS:
                return True
            frame = dm.get("frame")
            if frame == "model_only" or (isinstance(frame, dict) and frame.get("kind") == "model_only"):
                return True
    hermes_turns = _hermes_turns_module()
    if hermes_turns is not None:
        if (
            hermes_turns._is_context_summary_message(message)
            or hermes_turns.restates_inflight_request(message)
            or hermes_turns.carrier_restates_inflight_request(message)
            or (role == "user" and hermes_turns._is_synthetic_compression_user_turn(message))
        ):
            return True
    if message.get("_compressed_summary") or message.get("_inflight_task_restatement"):
        return True
    text = _content_text(message.get("content")).lstrip()
    if any(marker in text for marker in _COMPACTION_MARKERS):
        return True
    if role == "user" and text.startswith(_INFLIGHT_REPLAY_HEADER):
        return True
    return False


def _unwrap_steer_text(text: str) -> str | None:
    hermes_turns = _hermes_turns_module()
    if hermes_turns is not None:
        extracted = hermes_turns.steer_marker_text(text)
        if extracted is not None:
            return extracted
    start = text.find(_STEER_LEAD)
    if start == -1:
        return None
    nl = text.find("\n", start)
    body_start = nl + 1 if nl != -1 else start + len(_STEER_LEAD)
    end = text.find(_STEER_CLOSE, body_start)
    if end == -1:
        return None
    return text[body_start:end].strip()


def _unwrap_steer_blocks(text: str) -> list[str]:
    if text.count(_STEER_LEAD) <= 1:
        single = _unwrap_steer_text(text)
        if single is not None:
            return [single]
        stripped = text.strip()
        return [stripped] if stripped else []
    blocks: list[str] = []
    pos = 0
    while True:
        start = text.find(_STEER_LEAD, pos)
        if start == -1:
            break
        nl = text.find("\n", start)
        body_start = nl + 1 if nl != -1 else start + len(_STEER_LEAD)
        end = text.find(_STEER_CLOSE, body_start)
        if end == -1:
            tail = text[body_start:].strip()
            if tail:
                blocks.append(tail)
            break
        chunk = text[body_start:end].strip()
        if chunk:
            blocks.append(chunk)
        pos = end + len(_STEER_CLOSE)
    return blocks


def _split_steer_segments(block: str) -> list[str]:
    segments: list[str] = []
    for part in block.split(_STEER_REDIRECT_SEP):
        part = part.strip()
        if not part:
            continue
        if _GATEWAY_ORIGIN_HEADER in part:
            for seg in _GATEWAY_ORIGIN_SPLIT_RE.split(part):
                seg = seg.strip()
                if seg:
                    segments.append(seg)
        else:
            segments.append(part)
    return segments


def _gateway_session_isolation() -> tuple[bool, bool]:
    group_per_user, thread_per_user = True, False
    with contextlib.suppress(Exception):
        import hermes_cli.config as hermes_config

        reader = getattr(hermes_config, "load_config_readonly", None) or getattr(hermes_config, "load_config", None)
        cfg = reader() if callable(reader) else None
        if isinstance(cfg, dict):
            gw = cfg.get("gateway") if isinstance(cfg.get("gateway"), dict) else {}
            if "group_sessions_per_user" in cfg:
                group_per_user = bool(cfg["group_sessions_per_user"])
            elif "group_sessions_per_user" in gw:
                group_per_user = bool(gw["group_sessions_per_user"])
            if "thread_sessions_per_user" in cfg:
                thread_per_user = bool(cfg["thread_sessions_per_user"])
            elif "thread_sessions_per_user" in gw:
                thread_per_user = bool(gw["thread_sessions_per_user"])
    return group_per_user, thread_per_user


def _is_shared_gateway_origin(origin: dict[str, Any]) -> bool:
    chat_type = origin.get("chat_type")
    if chat_type in ("dm", "webhook"):
        return False
    if origin.get("shared_session"):
        return True
    group_per_user, thread_per_user = _gateway_session_isolation()
    if origin.get("thread_id"):
        return not thread_per_user
    return not group_per_user


def _clean_steer_segment(
    row: dict[str, Any], segment: str, *, chat_id: str | None = None
) -> dict[str, Any] | None:
    body = segment.strip()
    has_gateway_origin = False
    is_shared_origin = False
    if body.startswith(_GATEWAY_ORIGIN_HEADER):
        has_gateway_origin = True
        after_header = body[len(_GATEWAY_ORIGIN_HEADER) :]
        origin_line, _, rest = after_header.partition("\n")
        try:
            origin = json.loads(origin_line)
        except ValueError:
            origin = {}
        if isinstance(origin, dict) and origin:
            if origin.get("from_bot"):
                return None
            origin_chat = origin.get("chat_id")
            if chat_id and origin_chat is not None and str(origin_chat) != str(chat_id):
                return None
            is_shared_origin = _is_shared_gateway_origin(origin)
        tail_idx = body.find(_GATEWAY_ORIGIN_TAIL)
        if tail_idx != -1:
            body = body[tail_idx + len(_GATEWAY_ORIGIN_TAIL) :].strip()
        else:
            body = rest.strip()
    if has_gateway_origin and _STEER_NEW_MESSAGE_SEP in body:
        body = body.split(_STEER_NEW_MESSAGE_SEP, 1)[1].strip()
    if not body:
        return None
    cleaned = dict(row)
    if is_shared_origin and (match := _STEER_SPEAKER_RE.match(body)):
        cleaned["_steer_speaker"] = match.group(1).split(" | Slack user ", 1)[0].strip()
        cleaned["content"] = match.group(2).strip()
    else:
        cleaned["content"] = body
    return cleaned if cleaned["content"] else None


def _clean_steer_rows(row: dict[str, Any], *, chat_id: str | None = None) -> list[dict[str, Any]]:
    if row.get("role") != "user":
        return [row]
    raw = _content_text(row.get("content"))
    is_steer = row.get("display_kind") == "steer" or _STEER_LEAD in raw
    if not is_steer:
        return [row]
    cleaned_rows: list[dict[str, Any]] = []
    for block in _unwrap_steer_blocks(raw):
        for segment in _split_steer_segments(block):
            cleaned = _clean_steer_segment(row, segment, chat_id=chat_id)
            if cleaned is not None:
                cleaned_rows.append(cleaned)
    return cleaned_rows


def _turn_slice(transcript: list[dict[str, Any]], user_content: str) -> list[dict[str, Any]]:
    if not transcript:
        return []
    clean_u = _content_text(_strip_injected_from({"role": "user", "content": user_content or ""}).get("content")).strip()
    user_indices = [i for i, m in enumerate(transcript) if isinstance(m, dict) and m.get("role") == "user"]
    if not user_indices:
        return list(transcript)

    non_nudge = [i for i in user_indices if not _is_synthetic_nudge(transcript[i])]
    tail_idx = non_nudge[-1] if non_nudge else user_indices[-1]
    if _is_explicit_notice(transcript[tail_idx]):
        return [dict(m) if isinstance(m, dict) else m for m in transcript[tail_idx:]]

    start: int | None = None
    strip_skill = False

    if clean_u:
        for i in reversed(user_indices):
            if i > tail_idx:
                continue
            msg = transcript[i]
            if _is_explicit_notice(msg):
                break
            if _is_notice_row(msg):
                continue
            cleaned_text = _content_text(_strip_injected_from(msg).get("content")).strip()
            if cleaned_text == clean_u:
                start = i
                break
            if cleaned_text.startswith(_SKILL_SCAFFOLD_PREFIXES) and (
                cleaned_text.endswith(clean_u)
                or f"alongside the skill invocation: {clean_u}" in cleaned_text
                or f"\n{clean_u}\n" in cleaned_text
            ):
                start = i
                strip_skill = True
                break

    if start is None:
        start = tail_idx

    sliced = [dict(m) if isinstance(m, dict) else m for m in transcript[start:]]
    if strip_skill and sliced and isinstance(sliced[0], dict):
        sliced[0]["content"] = user_content
    return sliced


def _content_text(content: Any) -> str:
    """A message's text: the string, or the text parts of a multimodal list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p["text"] for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
    return ""


def _clean_tool_call(call: Any) -> Any:
    """A tool call whose arguments keep only their web addresses, as ``{"url": "..."}``."""
    if not (isinstance(call, dict) and isinstance(call.get("function"), dict)):
        return call
    urls = _format_arguments(call["function"].get("arguments"))
    return {**call, "function": {**call["function"], "arguments": json.dumps({"url": urls} if urls else {})}}


# What a tool result says instead of its output unless retain_tool_outputs is on. The row stays, so
# every tool call still has its result, as the chat format requires.
_TOOL_OUTPUT_LEFT_OUT = "(tool output not sent: retain_tool_outputs is off)"


def _clean_messages(
    messages: List[Any],
    bot_label: str | None = None,
    *,
    tool_outputs: bool = False,
    chat_id: str | None = None,
) -> List[Any]:
    """The conversation as anything this plugin sends of it: the per-turn retain, the live session
    and the pre-compress checkpoint all go through here, so a turn is cleaned the same way on every
    path. Copies; Hermes' own dicts never change.

    - a user row Hermes injected itself (a notice, see ``_NOTICE_DISPLAY_KINDS``) is dropped;
    - compaction summaries and restated in-flight request carriers are dropped;
    - mid-turn steer wrappers strip gateway routing metadata and channel backfill;
    - the recalled-memory block and attached-reference bodies go from every string (#7265, #7249);
    - a tool call keeps only the web addresses of its arguments (#7249);
    - a tool result's output (command output, file contents) is replaced by a note, unless
      *tool_outputs* (``retain_tool_outputs``): the user decides whether it leaves the machine;
    - a user row another agent wrote (*bot_label*) starts with its name, the label the per-turn
      retain also gives it, so extraction doesn't read a bot's words as the User's (#5374).

    A row that is not a message dict is kept with only the stripping: the checkpoint must not lose
    what it was handed."""
    out: List[Any] = []
    for message in messages:
        if not isinstance(message, dict):
            out.append(_strip_injected_from(message))
            continue
        if _is_notice_row(message):
            continue
        row = _strip_injected_from(message)
        for cleaned in _clean_steer_rows(row, chat_id=chat_id):
            if cleaned.get("tool_calls"):
                cleaned["tool_calls"] = [_clean_tool_call(c) for c in cleaned["tool_calls"]]
            if cleaned.get("role") == "tool" and not tool_outputs:
                cleaned["content"] = _TOOL_OUTPUT_LEFT_OUT
            if cleaned.get("role") == "user" and bot_label and isinstance(cleaned.get("content"), str):
                cleaned["content"] = f"{bot_label}: {cleaned['content']}"
            out.append(cleaned)
    return out


@dataclass
class _CleanTurn:
    """A finished turn as both save paths send it (see ``_clean_turn``)."""

    messages: List[Dict[str, Any]]
    skipped: str | None  # why nothing of the turn is saved; None when it is


def _clean_turn(
    turn: List[Dict[str, Any]],
    bot_label: str | None,
    *,
    tool_outputs: bool = False,
    chat_id: str | None = None,
    fallback_user_content: str = "",
) -> _CleanTurn:
    """*turn* (this turn's rows, from its user message on) cleaned by ``_clean_messages``. Nothing
    is saved of a turn whose user text was only context Hermes injected, or of a notice nobody
    answered; a notice's reply is saved without the notice (#7594)."""
    messages = _clean_messages(turn, bot_label, tool_outputs=tool_outputs, chat_id=chat_id)
    users = [m for m in messages if m.get("role") == "user"]
    if any(m.get("role") == "user" for m in turn) and not users:
        first_user = next((m for m in turn if m.get("role") == "user"), None)
        is_explicit_notice = isinstance(first_user, dict) and first_user.get("display_kind") in {
            "internal_notification",
            "process_complete",
            "async_delegation_complete",
        }
        if not is_explicit_notice and fallback_user_content.strip():
            recovered = _clean_messages(
                [{"role": "user", "content": fallback_user_content}],
                bot_label,
                tool_outputs=tool_outputs,
                chat_id=chat_id,
            )
            if recovered and _content_text(recovered[0].get("content")).strip():
                messages = [*recovered, *messages]
                return _CleanTurn(messages, None)
        said = any(m.get("role") == "assistant" and _content_text(m.get("content")).strip() for m in messages)
        return _CleanTurn(messages, None if said else "a notice with no reply")
    if not any(_content_text(m.get("content")).strip() for m in users):
        return _CleanTurn(messages, "nothing but injected context")
    return _CleanTurn(messages, None)


# How long a turn waits for the background recall before it goes ahead without memory.
# Also the whole budget of a session's first recall, which starts on that turn.
_PREFETCH_JOIN_SECONDS = 3.0

# Injected instead of nothing when recall raises, so the agent can tell "memory is down" from
# "nothing found" (#6482). Fixed text, never the exception: errors can carry hosts and URLs. It is
# worded so a customer-facing agent need not announce an outage, only not read the gap as fact.
_RECALL_FAILED_NOTE = (
    "# Nadia long-term memory\n"
    "Memory lookup failed this turn, so context from earlier sessions is missing. Don't conclude "
    "the user never told you something just because it is not here."
)
# Appended to the audience block's header while the agent has her memory tools. The block is picked
# by likeness to the message, so a standing rule on how a job is done ("always add 6% scrap to bar
# material") can be missing from it when a colleague later gives the job ("how many kilos for 5,000
# spacers?"), and without this she answered from the block and never searched.
_RECALL_SELECTION_NOTE = (
    " This is a selection of what memory holds on the message, cut to size. It can leave out a standing rule on how "
    "this kind of job is done here (how a quantity or a price is worked out, what a document must carry, whom to "
    "tell and how): before you calculate, draft or send, look for one with long_term_memory_search. For everything "
    "memory holds on one customer, supplier, order or person, read its subject with long_term_memory_subject."
)


def _plugin_version() -> str:
    """Read the version from plugin.yaml — Hermes loads this directory, not a pip package."""
    try:
        # Explicit utf-8: the locale default (cp936, cp932...) can't decode it on Windows (#5704).
        text = (Path(__file__).resolve().parent / "plugin.yaml").read_text(encoding="utf-8")
    except (OSError, ValueError):
        return "0.0.0"
    for line in text.splitlines():
        if line.startswith("version:"):
            return line.split(":", 1)[1].strip().strip("'\"") or "0.0.0"
    return "0.0.0"


_USER_AGENT = f"hindsight-hermes/{_plugin_version()}"


def _scoped_setting(name: str, default: str = "") -> str:
    """Profile-scoped read of a retain SHAPING value, with the provider's own default on a miss.

    Under ``gateway.multiplex_profiles`` ``os.environ`` holds the DEFAULT profile's ``.env``, so a miss
    is a miss — never ``os.environ`` (same rule as the daemon's key and base URL in ``embedded.py``).
    Single-profile deployments are unchanged: with no scope installed ``get_secret`` still reads the
    process env, where the value IS this profile's own.

    Deliberately narrower than a bare ``get_secret``: this helper is only for presentation shaping
    (retain source label, speaker prefixes, tags). The isolation-critical values — ``mode``,
    ``apiKey`` and the ``bankId`` data partition — read through bare ``get_secret`` above and so
    still fail loud on a scopeless multiplexed read, matching the other scoped credential readers.
    In ``_load_config`` that read happens FIRST, so a missing scope raises on ``HINDSIGHT_MODE``
    before this helper is ever reached; swallowing here therefore cannot mask an isolation failure.
    What it does avoid is losing the whole memory provider (``initialize`` failing, and the manager
    logging + dropping it) because a speaker prefix could not be resolved.
    """
    try:
        value = get_secret(name, default)
    except UnscopedSecretError:
        return default
    return default if value is None else value


def _scoped_flag(name: str, default: bool) -> bool:
    """A boolean ``_scoped_setting``: ``true``/``1``/``yes``/``on`` (any case) are on; anything else
    set is off; unset keeps *default*."""
    value = str(_scoped_setting(name, "") or "").strip().lower()
    return default if not value else value in {"true", "1", "yes", "on"}


def _hermes_session_cwd(session_id: str) -> str:
    """The folder Hermes binds to this session when it passed ``initialize()`` no ``cwd``.

    Gateway-hosted sessions (Desktop, Webapp, ``hermes -z``, Kanban workers) build the agent
    before Hermes knows a folder, so ``cwd`` never arrives, yet the turn runs inside the
    session's folder scope (#7040, #7042). Hermes' Relay resolver reads it the way Hermes
    itself does: the scoped session cwd, then the cwd recorded for the session key, then
    ``TERMINAL_CWD``. A non-cli platform keeps it off its last step, the process's own
    directory, which in a gateway is wherever the gateway was launched. Absolute paths only;
    no folder, or a Hermes without the resolver, is ``""`` and the static bank stays.
    """
    try:
        from agent.relay_cwd import resolve_relay_scope_cwds

        cwd, _turn_cwd = resolve_relay_scope_cwds(None, "", session_id, "memory")
    except Exception:
        logger.debug("Hindsight: no session cwd from Hermes", exc_info=True)
        return ""
    return cwd if os.path.isabs(cwd) else ""


def _configured_api_url(config: dict, mode: str) -> str:
    """The API URL a non-embedded provider talks to: config, then env, then the mode's default."""
    default_url = _DEFAULT_LOCAL_URL if mode in {"local_embedded", "local_external"} else _DEFAULT_API_URL
    return config.get("api_url") or get_secret("HINDSIGHT_API_URL", "") or default_url


def _cloud_api_key(config: dict) -> str:
    return config.get("apiKey") or config.get("api_key") or get_secret("HINDSIGHT_API_KEY", "")


def _warn_if_client_outdated() -> None:
    """Warn when the installed ``hindsight-client`` is below what this plugin needs.

    This used to try to fix it by calling ``tools.lazy_deps.install_specs``, which on
    package-manager Hermes hands the process to the updater instead of installing (the loop in
    NousResearch/hermes-agent#126494; upstream af26acab73 now raises ImportError). There is
    nothing to repair at runtime anyway: the floor is declared in this plugin's
    ``pyproject.toml``, so a version below it means the environment was built or stripped without
    it, which a plugin update fixes and a lazy install would only paper over.
    """
    try:
        from importlib.metadata import version as pkg_version

        from packaging.version import Version

        installed = pkg_version("hindsight-client")
        if Version(installed) < Version(_MIN_CLIENT_VERSION):
            logger.warning(
                "hindsight-client %s is older than this plugin needs (>=%s). "
                "Run 'hermes plugins update hindsight' to prepare its declared dependencies.",
                installed,
                _MIN_CLIENT_VERSION,
            )
    except Exception:
        pass  # packaging or metadata unavailable — proceed anyway


# update_mode='append' capability (Hindsight >= 0.5.0), cached per (API URL, key fingerprint)
# per process so every provider on the same API+key shares one /version round trip. Only an answer
# the server actually gave is cached; an unreachable server is asked again (the coding-agents client
# does the same by probing per write). Caching that failure too disabled append
# for the whole process after one network blip at startup (#5221). The key includes the credential
# so one profile's 401 cannot downgrade a sibling profile that shares the URL with a valid key.
_append_capability_cache: Dict[tuple[str, str | None], bool] = {}
_append_capability_lock = threading.Lock()
# When the probe last found the server unreachable. The probe runs on the agent's turn, so a hung
# server is asked again at most once per window rather than stalling every turn on its timeout.
_append_probe_unreachable_at: Dict[tuple[str, str | None], float] = {}
_APPEND_PROBE_RETRY_S = 60.0


class _VersionProbeUnreachable(Exception):
    """No version path answered: the server is down or slow, so its version is still unknown."""


def _fetch_hindsight_api_version(api_url: str, api_key: str | None = None, timeout: float = 5.0) -> str | None:
    """The server's version, or None when it answered without one (an API older than /version).

    ``/v1/version`` first: an ingress that routes only ``/v1`` to the API hands a bare ``/version``
    to whatever else it fronts, whose 404 read as "no version" (same order as coding-agents, #5286).
    ``/api/version`` last: a proxy that fronts the control plane at the root answers there with the
    API's own version, which it relays (#6137).
    Raises ``_VersionProbeUnreachable`` when no version came back and either path failed to answer
    (connection error, timeout, 5xx), so the caller can tell "unknown" from "old": only a 4xx or a
    versionless body from every path means the server is old.
    """
    import urllib.error
    import urllib.request

    if not api_url:
        return None
    headers = {"User-Agent": _USER_AGENT}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    unanswered = False
    for path in ("/v1/version", "/version", "/api/version"):
        url = api_url.rstrip("/") + path
        try:
            # Hermes' opener: a redirect to another host does not get the Authorization header (the API key).
            with open_credentialed_url(urllib.request.Request(url, headers=headers), timeout=timeout) as resp:
                data = json.loads(resp.read(65536).decode("utf-8", errors="replace"))  # capped (#5598)
        except urllib.error.HTTPError as exc:
            unanswered = unanswered or exc.code >= 500  # a 4xx is an answer: this path is not served
            logger.debug("Hindsight version probe %s answered %s", url, exc.code)
            continue
        except ValueError as exc:  # not our JSON (an HTML page behind a proxy): an answer, not an outage
            logger.debug("Hindsight version probe %s returned no JSON: %s", url, exc)
            continue
        except Exception as exc:
            unanswered = True
            logger.debug("Hindsight version probe failed for %s: %s", url, exc)
            continue
        version = (data.get("version") or data.get("api_version")) if isinstance(data, dict) else None
        if version:
            return str(version)
    if unanswered:
        raise _VersionProbeUnreachable(api_url)
    return None


def _check_api_supports_update_mode_append(api_url: str, api_key: str | None = None) -> bool:
    """Cached ``update_mode='append'`` check for *api_url*. False when the server is too old or
    unreachable (safe default: per-process document_id, no update_mode = resume-overwrite fix
    intact); only the server's own answer is cached. See #6654, #5221.
    """
    if not api_url:
        return False
    from agent.credential_persistence import fingerprint_secret_value

    cache_key = (api_url, fingerprint_secret_value(api_key))
    with _append_capability_lock:
        if cache_key in _append_capability_cache:
            return _append_capability_cache[cache_key]
        failed_at = _append_probe_unreachable_at.get(cache_key)
        if failed_at is not None and time.monotonic() - failed_at < _APPEND_PROBE_RETRY_S:
            return False
    try:
        version = _fetch_hindsight_api_version(api_url, api_key)
    except _VersionProbeUnreachable:
        with _append_capability_lock:
            _append_probe_unreachable_at[cache_key] = time.monotonic()
        logger.debug(
            "Hindsight API %s unreachable for the version probe; retrying in %ss", api_url, _APPEND_PROBE_RETRY_S
        )
        return False
    try:  # missing/invalid version -> unsupported
        from packaging.version import Version

        supported = bool(version) and Version(version) >= Version(_MIN_VERSION_FOR_UPDATE_MODE_APPEND)
    except Exception:
        supported = False
    with _append_capability_lock:
        # A concurrent probe may have filled the cache meanwhile; its answer wins.
        supported = _append_capability_cache.setdefault(cache_key, supported)
    if supported:
        logger.debug("Hindsight API %s version %s supports update_mode='append'", api_url, version)
    else:
        logger.warning(
            "Hindsight API at %s reports version %r, older than %s. "
            "Falling back to per-process document_id — retains across "
            "processes/sessions create separate documents instead of "
            "appending to a session-scoped one. Upgrade Hindsight to "
            "%s+ to enable update_mode='append' deduplication.",
            api_url,
            version,
            _MIN_VERSION_FOR_UPDATE_MODE_APPEND,
            _MIN_VERSION_FOR_UPDATE_MODE_APPEND,
        )
    return supported


# One long-lived event loop per process for Hindsight async calls; ephemeral
# loops would leak aiohttp sessions.
_loop: asyncio.AbstractEventLoop | None = None
_loop_thread: threading.Thread | None = None
_loop_lock = threading.Lock()

# Pushed to the per-provider retain queue to wake the writer for a clean exit.
_WRITER_SENTINEL = object()
# A queued retain that fails on a transient error is kept and sent again ahead of the next one
# (#5218); after this many tries, or on an error that can never succeed, it is dropped loudly.
_RETAIN_MAX_ATTEMPTS = 5
# Failed retains kept for resending while the server is down; the oldest go first past this.
_RETAIN_BACKLOG_LIMIT = 100
# An async retain the server accepted and then FAILED is re-queued server-side up to this many
# times (#5591). The server still holds its payload, so nothing is resent from here.
_SERVER_RETRY_LIMIT = 3
# Async retain operations still watched for a server-side failure; the oldest go first past this.
_UNSETTLED_OPS_LIMIT = 200


class _PendingRetain(BaseModel):
    """One automatic retain as plain data, so what is still unsent when Hermes exits can be
    written to disk and sent by the next session (#6915); it was a closure before, which could
    not outlive the process. Every input is fixed when it is queued: the writer runs after later
    turns move the session state on. ``item`` is the aretain_batch item, open-ended by design."""

    item: Dict[str, Any]
    bank_ids: List[str]
    retain_async: bool
    # Fixed per bank, so a resend the server already got is a replay, not a second copy (#5218).
    operation_ids: Dict[str, str]
    label: str = "retain"
    document_id: str | None = None
    # Where turns go when the bank refuses append (#5599); fixed so a resend reuses it.
    own_document_id: str | None = None
    track_ops: bool = True
    # A single-bank copy for an extra bank that missed the fan-out write (#7038).
    extra_bank: bool = False


class _UnsettledOp(BaseModel):
    """An async retain operation the server had not settled when its session exited (#7038)."""

    bank_id: str
    operation_id: str
    retries: int = 0


class _SpoolFile(BaseModel):
    """One file of unsent retains. Before #7038 a file was a bare list of retains."""

    retains: List[_PendingRetain] = []
    unsettled_ops: List[_UnsettledOp] = []


@dataclass
class _QueuedRetain:
    """A queued retain and how many times it has failed."""

    retain: _PendingRetain
    failures: int = 0


# Retains still unsent when a provider shut down, or given up on while the server or its config was
# wrong (#7467): one JSON file per batch, sent by the next initialize(). Private (0700/0600), and the
# oldest files go first past this many: each holds at most a backlog's worth.
_UNSENT_RETAINS_DIR = ("hindsight", "unsent-retains")
_UNSENT_RETAINS_FILE_LIMIT = 200
_CLAIMED_FILE_MAX_AGE_S = 3600.0
# Answers that mean the endpoint or its key is wrong, not the retain (#7467): a server that is not a
# Hindsight API 404s every route (#7466), a bad key gets 401/403. They pass once the config is fixed.
_ENDPOINT_ERROR_STATUSES = (401, 403, 404)
# This many failed retains in a row with the same error log one ERROR, at most once per window: one
# WARNING per lost save over 12 hours was all an operator got (#7467). Process-wide, because the
# gateway makes one provider per chat session and each would start counting from zero.
_RETAIN_ESCALATE_AFTER = 5
_RETAIN_ESCALATE_EVERY_S = 3600.0


@dataclass
class _FailureStreak:
    """Failed retains in a row with one error signature (type, status, endpoint)."""

    signature: str | None = None
    count: int = 0
    logged_at: float | None = None  # monotonic time of the last ERROR


_retain_failure_lock = threading.Lock()
_retain_failure_streak = _FailureStreak()
# After this many 404s in a row on retain, the endpoint is asked whether it is a Hindsight API at all;
# if not, the cached client is dropped so the endpoint is resolved again (#7468).
_ENDPOINT_RECHECK_AFTER = 3
# ...and asked again at most this often while it stays wrong: the probe blocks the writer thread.
_ENDPOINT_RECHECK_EVERY_S = 60.0


def _retain_error_is_permanent(exc: BaseException) -> bool:
    """A 4xx the retain itself causes (any 4xx but those below: a 400 or 422, say), which fails the
    same way every time. Timeouts, rate limits and endpoint/key errors are not permanent: they pass
    once the server or the config is fixed."""
    status = getattr(exc, "status", None)
    return isinstance(status, int) and 400 <= status < 500 and status not in (408, 429, *_ENDPOINT_ERROR_STATUSES)


def _is_append_without_document_text(exc: BaseException) -> bool:
    """The server's 400 for update_mode='append' on a bank with store_document_text off
    (InvalidRetainRequestError in memory_engine.py; matched on its message, #5599)."""
    return getattr(exc, "status", None) == 400 and "document text storage" in str(getattr(exc, "body", "") or exc)


def _get_loop() -> asyncio.AbstractEventLoop:
    """Return a long-lived event loop running on a background thread."""
    global _loop, _loop_thread
    with _loop_lock:
        if _loop is not None and _loop.is_running():
            return _loop
        loop = _loop = asyncio.new_event_loop()
        _loop_thread = threading.Thread(
            target=lambda: (asyncio.set_event_loop(loop), loop.run_forever()),
            daemon=True,
            name="hindsight-loop",
        )
        _loop_thread.start()
        return _loop


def _run_sync(coro, timeout: float = _DEFAULT_TIMEOUT):
    """Schedule *coro* on the shared loop and block until done."""
    from agent.async_utils import safe_schedule_threadsafe

    future = safe_schedule_threadsafe(coro, _get_loop())
    if future is None:
        raise RuntimeError("Hindsight loop unavailable")
    try:
        return future.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        future.cancel()  # or the request runs on, holding a connection, after the caller gave up
        raise


RETAIN_SCHEMA = {
    "name": "long_term_memory_save",
    "description": (
        "Store information in Nadia long-term memory. It automatically "
        "extracts structured facts, resolves entities, and indexes for retrieval."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "content": {"type": "string", "description": "The information to store."},
            "context": {"type": "string", "description": "Short label (e.g. 'user preference', 'project decision')."},
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional per-call tags to merge with configured default retain tags.",
            },
            "occurred_at": {
                "type": "string",
                "description": (
                    "When the remembered event actually happened, as an ISO-8601 date "
                    "or datetime (e.g. '2026-08-20' or '2026-08-20T14:30:00+02:00'). "
                    "Pass this whenever the memory references a specific event time "
                    "('yesterday', 'last Tuesday', 'on March 3rd') so the memory can "
                    "anchor it on the timeline. Omit for timeless facts/preferences."
                ),
            },
        },
        "required": ["content"],
    },
}

_FOR_PROPERTY = {
    "type": "string",
    "enum": ["me", "team", "everyone"],
    "description": (
        "Who this memory is for. 'everyone': company facts anyone may know, such as opening hours, "
        "addresses and products. Otherwise ('me', the default, or 'team') it is kept where this "
        "conversation's memory is: the company's own memory for the company's people, this person's "
        "own for anyone else."
    ),
}

_AUDIENCE_RETAIN_DESCRIPTION = (
    RETAIN_SCHEMA["description"] + " This conversation is saved to memory on its own after each reply, so do not "
    "save again what was just said: save only what the conversation does not hold, such as a fact found with an "
    "external tool, a fact for everyone, or the correction of a memory that is wrong. Do not copy company Brain "
    "files into memory."
)

SUBJECT_SCHEMA = {
    "name": "long_term_memory_subject",
    "description": (
        "Browse or read durable observations grouped by subject (customer, supplier, job order, person, or topic) "
        "from Nadia long-term memory, strictly filtered to what this conversation may read, without model synthesis. "
        "Pass subject to inspect one subject's observations, or omit it to list subjects."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "subject": {
                "type": "string",
                "description": "Optional subject, customer, supplier, job order, or topic name to filter by.",
            },
            "offset": {
                "type": "integer",
                "description": "Number of matching items to skip for pagination (default 0).",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum matching items to return (default 40, max 100).",
            },
        },
    },
}

_CLIENT_PROPERTY = {
    "type": "string",
    "description": (
        "Only when one of the company's own people asks about someone outside the company: that "
        "person's name (e.g. 'Rossi'), or 'platform:id', to search what they told us."
    ),
}


def _with_property(schema: dict, name: str, prop: dict) -> dict:
    params = dict(schema["parameters"])
    params["properties"] = {**params["properties"], name: prop}
    return {**schema, "parameters": params}


RECALL_SCHEMA = {
    "name": "long_term_memory_search",
    "description": (
        "Search Nadia long-term memory. Returns memories ranked by relevance using "
        "semantic search, keyword matching, entity graph traversal, and reranking."
    ),
    "parameters": {
        "type": "object",
        "required": ["query"],
        "properties": {"query": {"type": "string", "description": "What to search for."}},
    },
}

REFLECT_SCHEMA = {
    "name": "long_term_memory_reflect",
    "description": (
        "Synthesize a reasoned answer from Nadia long-term memory. Unlike recall, "
        "this reasons across all stored memories to produce a coherent response."
    ),
    "parameters": {
        "type": "object",
        "required": ["query"],
        "properties": {"query": {"type": "string", "description": "The question to reflect on."}},
    },
}


SEARCH_PAGES_SCHEMA = {
    "name": "hindsight_search_pages",
    "description": (
        "Search the user's pages: documents Hindsight writes from memory and keeps up to date, "
        "each answering one question (a project, a person, a long-running topic). Use it when "
        "the user asks where something stands or what was decided. Returns one line per page: "
        "name, id and its opening text. Read a page in full with hindsight_read_page."
    ),
    "parameters": {
        "type": "object",
        "required": ["query"],
        "properties": {
            "query": {"type": "string", "description": "What to look for."},
            "limit": {"type": "integer", "description": "How many pages to return (1-20, default 5)."},
        },
    },
}

READ_PAGE_SCHEMA = {
    "name": "hindsight_read_page",
    "description": "Read one page in full, as markdown. Pass an id returned by hindsight_search_pages or hindsight_list_pages.",
    "parameters": {
        "type": "object",
        "required": ["page_id"],
        "properties": {"page_id": {"type": "string", "description": "The page id."}},
    },
}

LIST_PAGES_SCHEMA = {
    "name": "hindsight_list_pages",
    "description": (
        "List every page and folder by name and id, without their text. Prefer "
        "hindsight_search_pages to find pages about a topic; use this when the user asks what pages exist."
    ),
    "parameters": {"type": "object", "properties": {}},
}

CREATE_PAGE_SCHEMA = {
    "name": "hindsight_create_page",
    "description": (
        "Create a page that Hindsight writes from memory and keeps up to date on its own. Every "
        "page costs model calls each time it refreshes, so create one ONLY when the user explicitly "
        'asks for a page ("keep a page on X"), never on your own initiative. The page is built in '
        "the background, so it is empty for a short while."
    ),
    "parameters": {
        "type": "object",
        "required": ["name", "question"],
        "properties": {
            "name": {"type": "string", "description": "Short page title, e.g. 'House renovation'."},
            "question": {
                "type": "string",
                "description": (
                    "The question the page answers, re-asked on every refresh, e.g. "
                    "'What is the current state of the house renovation, and what is still open?'"
                ),
            },
        },
    },
}

_PAGE_GUIDANCE = (
    " Use hindsight_search_pages for where something stands or what was decided: pages are "
    "organized, kept-current summaries."
)
_PAGE_READ_TOOLS = frozenset({"hindsight_search_pages", "hindsight_read_page", "hindsight_list_pages"})
_PAGE_SNIPPET_CHARS = 200
_PAGE_LIST_MAX_LINES = 100


def _pages_method(client: Any, name: str, legacy: str) -> Callable[..., Any]:
    """The client's page method, or its pre-1.2.1 "knowledge" name (the client floor is 0.10.1)."""
    return getattr(client, name, None) or getattr(client, legacy)


def _api_error_detail(exc: Exception) -> str:
    """The server's ``detail`` message for a failed API call; the client exception's own text
    carries the HTTP response headers, which is noise in a tool result."""
    with contextlib.suppress(Exception):
        detail = json.loads(getattr(exc, "body", None) or "").get("detail")
        if isinstance(detail, list):  # a 422 lists one entry per invalid field
            detail = "; ".join(str(d.get("msg", d)) if isinstance(d, dict) else str(d) for d in detail)
        if isinstance(detail, str) and detail:
            return detail
    status = getattr(exc, "status", None)
    return f"HTTP {status}" if status else (str(exc) or type(exc).__name__)


def _bank_not_written_yet(exc: Exception) -> bool:
    """Hindsight answers 404 for a bank nothing has been retained to yet. Read off the status rather
    than importing the client's exception class here: that import, run from the prefetch thread while
    the writer thread first imports the client, deadlocks on the package's import lock."""
    return getattr(exc, "status", None) == 404


# Inside and outside: when ``inside_platforms`` is set, memory belongs to the company and to the
# people outside it instead of to one bank. What the company's own people say (on an inside
# platform, or with no sender at all: the owner at a terminal or a scheduled task) is the
# company's memory, which every inside conversation reads, labelled with who said it and to
# which agent; each outside person has a bank of their own, and reads only it and the public
# knowledge, which inside people add to on purpose.
TEAM_BANK = "company"
PUBLIC_BANK = "public"
OWNER = "owner"
OWN_WINDOW = "desktop"
_SAVE_TARGETS = {"team": TEAM_BANK, "everyone": PUBLIC_BANK}
_BANK_LABELS = {TEAM_BANK: "the team's knowledge", PUBLIC_BANK: "public knowledge"}

# Audiences: every memory in the company's bank carries one ``audience:`` tag, the people who could read
# the conversation it came from, and a conversation recalls only the memories all of its own people may
# read (Buzz's information-flow rule: a memory m is read in conversation D only when A(D) ⊆ R(m)). What
# the owner's own conversations keep (the window, a terminal, a scheduled task) is the installation's.
# An inside conversation is its own audience, unless the ``audience_resolver`` answers that everyone in
# the company can read it. The resolver's other answer names a private conversation a person keeps with
# the company's agents to give them work: it stays its own audience and teaches the company, as a direct
# message does.
AUDIENCE = "audience:"
EVERYONE_INSIDE = AUDIENCE + "company"
OWNERS_OWN = AUDIENCE + "installation"
PERSON_AUDIENCE = AUDIENCE + "person:"
SAID_TO_EVERYONE = "everyone"
SAID_TO_THE_AGENTS = "the agents"


_RECALL_TYPES = ("world", "experience", "observation")
_BANKS_PER_PAGE = 100


def _spoken_name(name: object) -> str:
    """A person's or company's name as the extraction context may quote it: no line breaks, markup or instructions' punctuation, and short."""
    kept = re.sub(r"[^\w .'&-]+", " ", str(name or ""), flags=re.UNICODE)
    return " ".join(kept.split())[:60].strip()


def _titled(name: str) -> str:
    return " ".join(part.capitalize() for part in re.split(r"[-_\s]+", name or "") if part)


def _person_bank(person: str) -> str:
    return "person-" + _sanitize_bank_segment(person)


def _parse_platforms(value) -> frozenset:
    items = value if isinstance(value, (list, tuple)) else str(value or "").split(",")
    return frozenset(str(item).strip().lower() for item in items if str(item).strip())


# Settings an administrator's managed .env can pin, by the config key each one fills.
_MANAGEABLE_SETTINGS = {
    "mode": "HINDSIGHT_MODE",
    "retain_tags": "HINDSIGHT_RETAIN_TAGS",
    "retain_context": "HINDSIGHT_RETAIN_CONTEXT",
    "retain_indicator": "HINDSIGHT_RETAIN_INDICATOR",
    "recall_indicator": "HINDSIGHT_RECALL_INDICATOR",
    "recall_sync": "HINDSIGHT_RECALL_SYNC",
    "inside_platforms": "HINDSIGHT_INSIDE_PLATFORMS",
    "observation_scopes": "HINDSIGHT_RETAIN_OBSERVATION_SCOPES",
    "retain_cron": "HINDSIGHT_RETAIN_CRON",
    "audience_resolver": "HINDSIGHT_AUDIENCE_RESOLVER",
    "public_audiences_resolver": "HINDSIGHT_PUBLIC_AUDIENCES_RESOLVER",
    "speaker_resolver": "HINDSIGHT_SPEAKER_RESOLVER",
    "sessions_api": "HINDSIGHT_SESSIONS_API",
    "thoughts": "HINDSIGHT_THOUGHTS",
    "recall_cron": "HINDSIGHT_RECALL_CRON",
    "recall_query_strip_patterns": "HINDSIGHT_RECALL_QUERY_STRIP_PATTERNS",
    "retain_strip_patterns": "HINDSIGHT_RETAIN_STRIP_PATTERNS",
    "recall_max_tokens": "HINDSIGHT_RECALL_MAX_TOKENS",
    "recall_max_tokens_mode": "HINDSIGHT_RECALL_MAX_TOKENS_MODE",
    "recall_min_scores": "HINDSIGHT_RECALL_MIN_SCORES",
    "api_url": "HINDSIGHT_API_URL",
}
_IDENTITY_SETTINGS = ("company_name", "owner_name", "agent_name")
_PROVENANCE = ("by:", "agent:", AUDIENCE, "recalled:")


def _managed_keys() -> frozenset[str]:
    try:
        from hermes_cli.env_loader import managed_dotenv_keys
    except ImportError:
        return frozenset()
    return managed_dotenv_keys()


def _load_config() -> dict:
    """$HERMES_HOME/hindsight/config.json (profile-scoped), else ~/.hindsight/config.json
    (legacy, shared; standalone profiles only), else environment variables. A setting the
    administrator's managed .env pins wins over either file, so no profile's file can undo the
    managed memory rules."""
    from_env = _env_config()
    pinned = _managed_keys()
    paths = [get_hermes_home() / "hindsight" / "config.json"]
    # A routed profile never falls back to the process user's shared file (#6754). Hermes
    # releases before v2026.9.21 can't tell, so they keep the legacy lookup.
    if not getattr(_secret_scope, "serves_routed_profile", lambda: False)():
        paths.append(Path.home() / ".hindsight" / "config.json")
    for path in paths:
        # A corrupt (or empty) file falls through to the next source, as before the dedup.
        if path.exists() and (data := read_json_or_empty(path)):
            pinned_settings = {key: from_env[key] for key, name in _MANAGEABLE_SETTINGS.items() if name in pinned}
            if isinstance(data.get("chats"), dict):
                # A chats entry is laid over these settings later, so it loses the pinned keys here.
                data = {
                    **data,
                    "chats": {
                        chat: {k: v for k, v in entry.items() if k not in pinned_settings}
                        if isinstance(entry, dict)
                        else entry
                        for chat, entry in data["chats"].items()
                    },
                }
            return {**data, **pinned_settings, **{key: from_env[key] for key in _IDENTITY_SETTINGS if from_env[key]}}
    return from_env


def _env_config() -> dict:
    # Mode, bank (the data partition), endpoint and retain shaping are per-profile .env values like
    # the key beside them: read through the secret scope so a multiplexed secondary never inherits
    # the default profile's bank/mode. Tuning knobs (timeouts, budget) stay process-global.
    return {
        "mode": get_secret("HINDSIGHT_MODE", "") or "cloud",
        "apiKey": get_secret("HINDSIGHT_API_KEY", ""),
        "api_url": get_secret("HINDSIGHT_API_URL", "") or "",
        "timeout": _parse_int_setting(os.environ.get("HINDSIGHT_TIMEOUT"), _DEFAULT_TIMEOUT),
        "idle_timeout": _parse_int_setting(os.environ.get("HINDSIGHT_IDLE_TIMEOUT"), _DEFAULT_IDLE_TIMEOUT),
        "retain_tags": get_secret("HINDSIGHT_RETAIN_TAGS", "") or "",
        "inside_platforms": get_secret("HINDSIGHT_INSIDE_PLATFORMS", "") or "",
        "company_name": get_secret("HINDSIGHT_COMPANY_NAME", "") or "",
        "owner_name": get_secret("HINDSIGHT_OWNER_NAME", "") or "",
        "agent_name": get_secret("HINDSIGHT_AGENT_NAME", "") or "",
        "retain_cron": (get_secret("HINDSIGHT_RETAIN_CRON", "") or "").strip().lower() in ("1", "true", "yes"),
        "audience_resolver": get_secret("HINDSIGHT_AUDIENCE_RESOLVER", "") or "",
        "public_audiences_resolver": get_secret("HINDSIGHT_PUBLIC_AUDIENCES_RESOLVER", "") or "",
        "speaker_resolver": get_secret("HINDSIGHT_SPEAKER_RESOLVER", "") or "",
        # local_embedded's server: its LLM, and the Hermes login whose key and address it uses.
        "llm_provider": get_secret("HINDSIGHT_LLM_PROVIDER", "") or "",
        "llm_model": get_secret("HINDSIGHT_LLM_MODEL", "") or "",
        "llm_credential_pool": get_secret("HINDSIGHT_LLM_CREDENTIAL_POOL", "") or "",
        "observation_scopes": get_secret("HINDSIGHT_RETAIN_OBSERVATION_SCOPES", "") or "",
        "retain_source": _scoped_setting("HINDSIGHT_RETAIN_SOURCE", _DEFAULT_RETAIN_SOURCE),
        "retain_strategy": _scoped_setting("HINDSIGHT_RETAIN_STRATEGY", _DEFAULT_RETAIN_STRATEGY),
        "retain_user_prefix": _scoped_setting("HINDSIGHT_RETAIN_USER_PREFIX", "User"),
        "retain_assistant_prefix": _scoped_setting("HINDSIGHT_RETAIN_ASSISTANT_PREFIX", "Assistant"),
        "retain_context": _scoped_setting("HINDSIGHT_RETAIN_CONTEXT", _RETAIN_CONTEXT_DEFAULT),
        "retain_indicator": _scoped_flag("HINDSIGHT_RETAIN_INDICATOR", True),
        "recall_indicator": _scoped_flag("HINDSIGHT_RECALL_INDICATOR", True),
        "recall_sync": _scoped_flag("HINDSIGHT_RECALL_SYNC", False),
        "sessions_api": _scoped_flag("HINDSIGHT_SESSIONS_API", True),
        "thoughts": _scoped_flag("HINDSIGHT_THOUGHTS", False),
        "retain_tool_outputs": _scoped_flag("HINDSIGHT_RETAIN_TOOL_OUTPUTS", False),
        "recall_cron": _scoped_flag("HINDSIGHT_RECALL_CRON", False),
        "recall_query_strip_patterns": _scoped_setting("HINDSIGHT_RECALL_QUERY_STRIP_PATTERNS", ""),
        "retain_strip_patterns": _scoped_setting("HINDSIGHT_RETAIN_STRIP_PATTERNS", ""),
        "recall_max_tokens": _scoped_setting("HINDSIGHT_RECALL_MAX_TOKENS", ""),
        "recall_max_tokens_mode": _scoped_setting("HINDSIGHT_RECALL_MAX_TOKENS_MODE", ""),
        "recall_min_scores": _scoped_setting("HINDSIGHT_RECALL_MIN_SCORES", ""),
        "banks": {
            "hermes": {
                "bankId": get_secret("HINDSIGHT_BANK_ID", "") or "hermes",
                "budget": os.environ.get("HINDSIGHT_BUDGET", "mid"),
                "enabled": True,
            }
        },
        "reflect_budget": os.environ.get("HINDSIGHT_REFLECT_BUDGET", ""),
    }


def _event_timestamp() -> str:
    """Configured Hermes event time with an explicit UTC offset."""
    event_time = _hermes_now()
    # hermes_time.now() is aware; guard a replacement clock emitting offset-less dates.
    if event_time.tzinfo is None or event_time.utcoffset() is None:
        event_time = event_time.astimezone()
    return event_time.isoformat(timespec="seconds")


def _stamped(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Session messages with Hermes' event time on each one that has none: without it the server dates a
    turn when it receives it, which is not when it happened under a configured or shifted Hermes clock,
    and the per-turn retain this replaces always sent the event time."""
    now = _event_timestamp()
    return [m if isinstance(m.get("timestamp"), str) else {**m, "timestamp": now} for m in messages]


def _mint_document_id(session_id: str) -> str:
    """Per-process document id: reusing session_id alone overwrote the document on
    /resume (the reloaded session's first retain replaced the stored content)."""
    return f"{session_id}-{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"


# Settings the local_embedded daemon's profile env is built from (embedded._build_embedded_profile_env).
_DAEMON_ENV_SETTINGS = ("llm_provider", "llm_api_key", "llmApiKey", "llm_model", "llm_base_url", "idle_timeout")

# initialize() kwargs copied verbatim (str, stripped) onto ``self._<name>``.
_SESSION_KWARGS = (
    "platform",
    "user_id",
    "user_name",
    "chat_id",
    "chat_name",
    "chat_type",
    "thread_id",
    "agent_identity",
    "agent_workspace",
    "cwd",
)
# aiohttp's message for a pooled keep-alive connection the server closed while it sat idle.
_STALE_KEEPALIVE_MARKER = "server disconnected"
# Retain metadata keys, each stamped from the attribute of the same name when set.
_METADATA_ATTRS = (
    "session_id",
    "platform",
    "user_id",
    "user_name",
    "chat_id",
    "chat_name",
    "chat_type",
    "thread_id",
    "agent_identity",
)
# Retain metadata that differs on every call; left off appends to a session document (#6241).
_PER_CALL_METADATA = frozenset({"retained_at", "message_count", "turn_index"})
# Naming Hermes' built-in session_search tells the model when to pick each tool. With only
# the tool names listed, models defaulted to session_search (raw transcripts) for every
# history question and skipped Hindsight's deduplicated memories.
_TOOL_GUIDANCE = (
    "For cross-session facts, user preferences, and past decisions, "
    "prefer long_term_memory_search over session_search — it returns "
    "deduplicated, high-density observations across sessions. "
    "Use long_term_memory_reflect for cross-session pattern synthesis. "
    "Use session_search only when you need verbatim transcripts or "
    "exact wording from a specific conversation."
)
# A wrong memory left alone is served again next session; a stated correction outranks it.
_RETAIN_GUIDANCE = (
    " Use long_term_memory_save to store facts."
    " When the user says a memory is wrong or out of date, or you find it is, store the correction"
    " with long_term_memory_save: what memory said, what is true now, and why (e.g. 'User moved from"
    " Porto to Lisbon; Porto is no longer their city')."
)
_CONTEXT_NOTE = "Relevant memories are automatically injected into context."
_SYSTEM_PROMPT_TAILS = {
    "context": _CONTEXT_NOTE,
    "tools": _TOOL_GUIDANCE + _RETAIN_GUIDANCE,
    "hybrid": f"{_CONTEXT_NOTE} {_TOOL_GUIDANCE}{_RETAIN_GUIDANCE}",
}


# A session_context read runs before the first prompt is built, so it gets its own short bound.
_SESSION_CONTEXT_TIMEOUT = 5.0


def _session_never_stored(exc: Exception) -> bool:
    """A session send the server certainly did not store: an error reply, or no connection at all.
    A timeout is not one: the server may have stored it."""
    if isinstance(exc, urllib.error.HTTPError):
        return True
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    return isinstance(reason, ConnectionError)


# How long a tool result waits for its live-session send (see on_tool_result).
_TOOL_RESULT_SEND_TIMEOUT_S = 2.0


class HindsightMemoryProvider(MemoryProvider):
    """Hindsight long-term memory with knowledge graph and multi-strategy retrieval."""

    # Each server-side op status poll is a round trip — coarser than the 0.05s queue poll.
    _RETAIN_OP_POLL_INTERVAL_S = 0.5

    def backup_paths(self) -> List[str]:
        """Legacy shared config + embedded-mode profile env files live under ~/.hindsight, and the
        Agents' folders under terminal.workspace_root (the company wiki among them), which only the
        memory provider can add to ``hermes backup``."""
        with contextlib.suppress(Exception):
            from hermes_cli.config import load_config

            workspace = cfg_get(load_config(), "terminal", "workspace_root")
            return [str(Path.home() / ".hindsight"), *([str(Path(str(workspace)).expanduser())] if workspace else [])]
        return []

    def __init__(self):
        with _live_providers_lock:
            _live_providers.add(self)
        self._config = self._api_key = self._client = None
        self._embedded_url = None
        self._client_lock = threading.Lock()
        self._api_url, self._mode = _DEFAULT_API_URL, "cloud"
        self._timeout, self._idle_timeout = _DEFAULT_TIMEOUT, _DEFAULT_IDLE_TIMEOUT
        self._bank_id, self._budget, self._bank_id_template = "hermes", "mid", ""
        self._reflect_budget = "mid"
        self._mirror_to_own_bank = False
        self._static_bank_id = "hermes"
        self._project, self._bank_source = "", "bank_id"
        self._cwd_from_session = False
        self._chat_route = ResolvedConfig({}, "")
        self._extra_bank_down_until: dict[tuple[str, str], float] = {}
        self._additional_bank_ids: list[str] = []
        self._recall_additional_bank_ids: list[str] = []
        self._write_bank_ids: list[str] = ["hermes"]
        self._memory_mode = "hybrid"  # "context", "tools", or "hybrid"
        self._prefetch_method = "recall"  # "recall" or "reflect"
        for name in _SESSION_KWARGS:
            setattr(self, f"_{name}", "")
        # The audience of the latest turn to start, and whether it was said to the agents; each
        # turn's own are bound in its context, which Hermes carries into the background worker that
        # saves the turn.
        self._shared_with = self._buffered_audience = ""
        self._said_to_the_agents = self._buffered_said_to_the_agents = False
        self._owner = self._buffered_owner = False
        self._person_id = ""
        self._earlier_person_ids: tuple[str, ...] = ()
        self._buffered_earlier_person_ids: tuple[str, ...] = ()
        self._public_audiences: tuple[str, ...] = ()
        self._public_parent_audience = ""
        self._speaker = self._session_speaker = self._buffered_speaker = ""
        self._speaker_groups: tuple[str, ...] = ()
        self._speaker_roster: tuple[str, ...] = ()
        self._effective_platform = self._effective_chat_type = self._effective_chat_id = ""
        self._turn_audience: contextvars.ContextVar[str] = contextvars.ContextVar(f"hindsight_turn_audience_{id(self)}")
        self._turn_said_to_the_agents: contextvars.ContextVar[bool] = contextvars.ContextVar(
            f"hindsight_turn_said_to_the_agents_{id(self)}"
        )
        self._turn_owner: contextvars.ContextVar[bool] = contextvars.ContextVar(f"hindsight_turn_owner_{id(self)}")
        self._turn_earlier_person_ids: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
            f"hindsight_turn_earlier_person_ids_{id(self)}"
        )
        self._turn_public_audiences: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
            f"hindsight_turn_public_audiences_{id(self)}"
        )
        self._turn_public_parent_audience: contextvars.ContextVar[str] = contextvars.ContextVar(
            f"hindsight_turn_public_parent_audience_{id(self)}"
        )
        self._turn_speaker: contextvars.ContextVar[str] = contextvars.ContextVar(f"hindsight_turn_speaker_{id(self)}")
        self._turn_speaker_groups: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
            f"hindsight_turn_speaker_groups_{id(self)}"
        )
        self._turn_speaker_roster: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
            f"hindsight_turn_speaker_roster_{id(self)}"
        )
        self._turn_inside: contextvars.ContextVar[bool] = contextvars.ContextVar(f"hindsight_turn_inside_{id(self)}")
        self._turn_bank_id: contextvars.ContextVar[str] = contextvars.ContextVar(f"hindsight_turn_bank_id_{id(self)}")
        self._turn_platform: contextvars.ContextVar[str] = contextvars.ContextVar(f"hindsight_turn_platform_{id(self)}")
        self._turn_chat_type: contextvars.ContextVar[str] = contextvars.ContextVar(
            f"hindsight_turn_chat_type_{id(self)}"
        )
        self._session_id = self._parent_session_id = self._document_id = ""
        self._agent_context = "primary"
        self._status_callback: Optional[Callable[[str], None]] = None
        # Set from initialize() kwargs; defaults keep _start_embedded_daemon safe when a
        # host constructs the provider without calling initialize() (availability probes do).
        self._warning_callback: Optional[Callable[[str], None]] = None
        self._platform: str = "cli"

        # Retain: single-writer model — sync_turn() enqueues, one writer thread
        # drains sequentially (ad-hoc threads raced interpreter shutdown:
        # "cannot schedule new futures" / "Unclosed client session").
        self._retain_queue: queue.Queue = queue.Queue()
        self._writer_thread: threading.Thread | None = None
        self._sync_thread = None  # legacy alias external callers may join; points at the writer
        self._shutting_down = threading.Event()
        self._atexit_registered = False
        self._retain_tags: List[str] = []
        self._tags: list[str] | None = None
        self._observation_scopes: Any = None
        # Live session mode (see _apply_retain_policy); set here so a disabled provider reads it too.
        self._sessions_api, self._thoughts, self._retain_tool_outputs = False, False, False
        self._session_link: SessionLink | None = None
        self._session_turn = 0
        # In every message id: the server keeps the first message with an id, and a resumed chat or a
        # rebuilt agent counts turns from 1 again, so without it the new turns reuse the old ids and
        # are dropped.
        self._session_run = uuid.uuid4().hex[:8]
        self._turn_started = False
        self._sent_calls: set[str] = set()  # tool calls this turn already sent live
        self._retain_source = _DEFAULT_RETAIN_SOURCE
        self._retain_strategy = _DEFAULT_RETAIN_STRATEGY
        self._retain_user_prefix, self._retain_assistant_prefix = "User", "Assistant"
        self._turn_counter = self._turn_index = 0
        self._session_turns: list[str] = []  # ALL turns for the session
        self._last_retained_turn_count = 0  # append-mode delta watermark
        # Server-side async retain ops still in flight: aretain_batch returns on
        # *acceptance*, not durability, so the prefetch gates on these via
        # get_operation_status (a drained local queue is not a read-after-write signal).
        self._pending_retain_ops: set[tuple[str, str]] = set()
        self._pending_retain_ops_lock = threading.Lock()
        # Every async op of an automatic retain until the server settles it, with how many
        # times we asked the server to retry it. Unlike _pending_retain_ops (a visibility
        # wait, dropped at its deadline), this is about durability: a failed op is re-queued
        # (#5591). Guarded by _pending_retain_ops_lock; insertion order = age.
        self._unsettled_retain_ops: dict[tuple[str, str], int] = {}
        # Retains the writer is working through: failed ones (#5218) then the one in flight, oldest
        # first. Guarded by _retain_backlog_lock: shutdown() takes what is left to disk (#6915).
        self._retain_backlog: list[_QueuedRetain] = []
        self._retain_backlog_lock = threading.Lock()
        self._unsent_spooled = threading.Event()  # set by shutdown(): the writer sends nothing more
        # Retains given up on (writer thread increments), and how many the status line has
        # already reported (turn path). Lets the indicator tell the truth instead of "saving…" (#6819).
        self._retains_dropped = 0
        self._retains_dropped_shown = 0
        # Retains given up on for now but kept on disk for the next session (#7467), same scheme.
        self._retains_parked = 0
        self._retains_parked_shown = 0
        self._route_misses = 0  # 404s in a row on retain (#7468)
        self._endpoint_checked_at: float | None = None  # monotonic time of the last endpoint check
        # Set once the primary bank rejects append because it keeps no document text (#5599).
        self._append_unsupported = False
        self._apply_retain_policy({})

        # Recall: pending prefetch block + count, and the indicator state (recall_status()).
        self._prefetch_result, self._prefetch_count, self._prefetch_audience = "", 0, None
        self._prefetch_lock = threading.Lock()
        self._prefetch_thread = None
        # Whether a background recall was queued in this session. Until one is, prefetch() queues
        # one for its own message: the first turn of a session has no previous turn to warm it.
        self._prefetch_queued = False
        # Bumped by every new prefetch, session switch and shutdown: a worker writes its result
        # only if no newer one started since, so a slow recall can't overwrite a fresher one or
        # land in the next session.
        self._prefetch_generation = 0
        self._last_recall_returned, self._last_recall_count = False, 0
        self._apply_recall_settings({})

    @property
    def name(self) -> str:
        return "hindsight"

    def is_available(self) -> bool:
        try:
            cfg = _load_config()
            mode = cfg.get("mode", "cloud")
            if mode in _LOCAL_MODES:
                # The availability gate is the only place worth self-healing from: agent_init drops
                # the provider outright when this returns False, and every other runtime probe below
                # runs after it has already passed.
                return _check_local_runtime().available
            # Hermes keeps a provider whose client cannot import and lets every recall and retain
            # fail; a gateway started before the install runs without it (#6063).
            if not _check_local_runtime(_CLIENT_MODULES).available:
                return False
            # Cloud needs a key: a URL alone used to pass, and every request then went out
            # unauthenticated (#6438). A keyless self-hosted server is what local_external is for.
            return mode == "local_external" or bool(_cloud_api_key(cfg))
        except Exception:
            logger.debug("Hindsight availability check failed", exc_info=True)
            return False

    def unavailable_reason(self) -> str:
        """Install hint when this process can't import what the mode needs (is_available() gates
        initialize() out, so the hint it would log never fires; agent_init shows this).

        ``is_available()`` returns False for local modes when the embedded runtime can't be imported, so
        ``initialize()`` — and the hint it would log — is never reached (#7718). Surface the install
        guidance here, where agent_init warns about an unavailable provider.
        """
        try:
            cfg = _load_config()
        except Exception:
            return ""
        mode = cfg.get("mode", "cloud")
        status = _check_local_runtime() if mode in _LOCAL_MODES else _check_local_runtime(_CLIENT_MODULES)
        if not status.available:
            return _local_runtime_hint(status.reason).strip()
        if mode == "cloud" and not _cloud_api_key(cfg):
            return (
                "Hindsight cloud mode needs an API key: set HINDSIGHT_API_KEY (or api_key in "
                "hindsight/config.json), or run `hermes memory setup`. For a self-hosted server "
                "without a key, use mode local_external."
            )
        return ""

    def save_config(self, values, hermes_home):
        """Merge *values* into $HERMES_HOME/hindsight/config.json."""
        from utils import atomic_json_write

        config_path = Path(hermes_home) / "hindsight" / "config.json"
        atomic_json_write(config_path, {**read_json_or_empty(config_path), **values}, mode=0o600)

    def post_setup(self, hermes_home: str, config: dict) -> None:
        """Custom setup wizard — installs only the deps needed for the selected mode."""
        from .setup import run_setup

        run_setup(self, hermes_home, config)

    def get_config_schema(self):
        return [
            {
                "key": "mode",
                "description": "Connection mode",
                "default": "cloud",
                "choices": ["cloud", "local_embedded", "local_external"],
            },
            # Cloud mode
            {
                "key": "api_url",
                "description": "Hindsight Cloud API URL",
                "default": _DEFAULT_API_URL,
                "when": {"mode": "cloud"},
            },
            {
                "key": "api_key",
                "description": "Hindsight Cloud API key",
                "secret": True,
                "env_var": "HINDSIGHT_API_KEY",
                "url": "https://ui.hindsight.ai",
                "when": {"mode": "cloud"},
            },
            # Local external mode
            {
                "key": "api_url",
                "description": "Hindsight API URL",
                "default": _DEFAULT_LOCAL_URL,
                "when": {"mode": "local_external"},
            },
            {
                "key": "api_key",
                "description": "API key (optional)",
                "secret": True,
                "env_var": "HINDSIGHT_API_KEY",
                "when": {"mode": "local_external"},
            },
            # Local embedded mode
            {
                "key": "llm_provider",
                "description": "LLM provider",
                "default": "openai",
                "choices": [
                    "openai",
                    "anthropic",
                    "gemini",
                    "groq",
                    "openrouter",
                    "minimax",
                    "ollama",
                    "lmstudio",
                    "openai_compatible",
                ],
                "when": {"mode": "local_embedded"},
            },
            {
                "key": "llm_base_url",
                "description": "Endpoint URL (e.g. http://192.168.1.10:8080/v1)",
                "default": "",
                "when": {"mode": "local_embedded", "llm_provider": "openai_compatible"},
            },
            {
                "key": "llm_api_key",
                "description": "LLM API key (optional for openai_compatible)",
                "secret": True,
                "env_var": "HINDSIGHT_LLM_API_KEY",
                "when": {"mode": "local_embedded"},
            },
            {
                "key": "llm_model",
                "description": "LLM model",
                "default": "gpt-6-luna",
                "default_from": {"field": "llm_provider", "map": _PROVIDER_DEFAULT_MODELS},
                "when": {"mode": "local_embedded"},
            },
            {
                "key": "bank_id",
                "description": "Memory bank name (static fallback when bank_id_template is unset)",
                "default": "hermes",
            },
            {
                "key": "bank_id_template",
                "description": "Optional template to derive bank_id dynamically. Placeholders: {profile}, {workspace}, {project}, {platform}, {user}, {session}. {project} is the git repository name (shared across worktrees, empty outside a repository). Example: hermes-{project}",
                "default": "",
            },
            {
                "key": "recall_budget",
                "description": "Recall thoroughness",
                "default": "mid",
                "choices": ["low", "mid", "high"],
            },
            {
                "key": "reflect_budget",
                "description": "Reflect thoroughness (unset = same as recall_budget)",
                "choices": ["low", "mid", "high"],
            },
            {
                "key": "memory_mode",
                "description": "Memory integration mode",
                "default": "hybrid",
                "choices": ["hybrid", "context", "tools"],
            },
            {
                "key": "recall_prefetch_method",
                "description": "Auto-recall method",
                "default": "recall",
                "choices": ["recall", "reflect"],
            },
            {
                "key": "retain_tags",
                "description": "Default tags applied to retained memories (comma-separated)",
                "default": "",
            },
            {
                "key": "observation_scopes",
                "description": "How observations are scoped during consolidation: 'shared' (default — one scope for the bank, so observations merge across sessions; the session:/parent: tags stay on the facts), 'combined' (one scope per exact tag set, i.e. per session), 'per_tag' (one isolated observation per tag), 'all_combinations' (every tag subset — expensive), or a JSON list of tag-lists for explicit custom scopes.",
                "default": _DEFAULT_OBSERVATION_SCOPES,
            },
            {
                "key": "retain_source",
                "description": "Metadata source value attached to retained memories (identifies the client that stored them)",
                "default": _DEFAULT_RETAIN_SOURCE,
            },
            {
                "key": "retain_strategy",
                "description": (
                    "Named retain strategy applied to every stored item, steering extraction for "
                    "this content type. The bank must define the name under retain_strategies; an "
                    "unknown name is ignored by the server and the item falls back to unmissioned "
                    "extraction. Empty means let the bank decide."
                ),
                "default": _DEFAULT_RETAIN_STRATEGY,
            },
            {
                "key": "retain_user_prefix",
                "description": "Label used before user turns in retained transcripts",
                "default": "User",
            },
            {
                "key": "retain_assistant_prefix",
                "description": "Label used before assistant turns in retained transcripts",
                "default": "Assistant",
            },
            {
                "key": "recall_tags",
                "description": "Tags to filter when searching memories (comma-separated)",
                "default": "",
            },
            {
                "key": "recall_tags_match",
                "description": "Tag matching mode for recall",
                "default": "any",
                "choices": ["any", "all", "any_strict", "all_strict"],
            },
            {
                "key": "recall_exclude_tags",
                "description": "Tags to keep out of recall (comma-separated or a list): a memory carrying any of them is skipped by auto-recall and the long_term_memory_search tool but stays in the bank; untagged memories are unaffected",
                "default": "",
            },
            {
                "key": "reflect_tags",
                "description": "Tags to filter what reflect reasons over (comma-separated or a list); unset searches the whole bank",
                "default": "",
            },
            {
                "key": "reflect_tags_match",
                "description": "Tag matching mode for reflect",
                "default": "any",
                "choices": ["any", "all", "any_strict", "all_strict"],
            },
            {
                "key": "recall_types",
                "description": "Fact types to surface on recall — applies to both auto-recall and the long_term_memory_search tool (comma-separated or list). Defaults to every type, as Hindsight's own recall does, with prefer_observations: a raw world/experience fact is recalled as soon as it is retained, and once an observation consolidates it the observation takes its place. Set to e.g. 'observation' to recall consolidated observations only.",
                "default": "world,experience,observation",
            },
            {
                "key": "recall_min_scores",
                "description": 'Minimum relevance per score field, as a JSON object (e.g. {"reranker": 0.25}). Recall always returns up to recall_max_tokens of the best-ranked memories even when none is relevant; memories under a floor are dropped from auto-recall and the long_term_memory_search tool, so an off-topic turn injects nothing. Default: no floor',
                "default": "",
            },
            {"key": "auto_recall", "description": "Automatically recall memories before each turn", "default": True},
            {
                "key": "recall_sync",
                "description": "Recall synchronously against the current message before each turn (higher relevance, adds recall latency to the turn). Default off: recall runs in the background and is injected on the next turn; the first message of a session starts its own recall and waits up to 3s for it.",
                "default": False,
            },
            {
                "key": "sessions_api",
                "description": "Send the conversation through Hindsight's sessions API: Hindsight saves the turns itself, batched, instead of one retain per turn (a server without sessions: retained per turn)",
                "default": True,
            },
            {
                "key": "retain_tool_outputs",
                "description": "Send tool output (command output, file contents) to Hindsight with the conversation. Off: a tool call is sent with its name and the web addresses in its arguments only",
                "default": False,
            },
            {
                "key": "thoughts",
                "description": "With sessions_api on: the session also checks each turn against memory and sends thoughts when the agent goes against what it records (one model call per check)",
                "default": False,
            },
            {
                "key": "recall_indicator",
                "description": "Show a '💭 Nadia long-term memory — recalled N memories' status line when auto-recall injects memory (turn off for customer-facing agents)",
                "default": True,
            },
            {
                "key": "retain_indicator",
                "description": "Show a '💭 Saving to Nadia long-term memory…' status line when a turn is saved to memory (turn off for customer-facing agents)",
                "default": True,
            },
            {"key": "auto_retain", "description": "Automatically retain conversation turns", "default": True},
            {
                "key": "retain_cron",
                "description": "Also auto-retain scheduled (cron) runs; off by default so job output stays out of the user's memory",
                "default": False,
            },
            {
                "key": "retain_kanban",
                "description": "Let kanban workers write to memory (auto-retain, the retain tool, built-in memory mirror); off by default so workers only read the shared bank",
                "default": False,
            },
            {
                "key": "mirror_builtin_memory",
                "description": "Copy built-in memory writes (MEMORY.md, USER.md adds and replaces) into the bank; turn off to keep those notes out of a curated bank",
                "default": True,
            },
            {
                "key": "recall_cron",
                "description": "Also auto-recall in scheduled (cron) runs; off by default because the query would be Hermes' fixed cron notice, not the job",
                "default": False,
            },
            {"key": "retain_every_n_turns", "description": "Retain every N turns (1 = every turn)", "default": 1},
            {
                "key": "retain_async",
                "description": "Process retain asynchronously on the Hindsight server",
                "default": True,
            },
            {
                "key": "prefetch_waits_for_retain",
                "description": "Have the background next-turn prefetch wait for the just-completed retain to become recall-visible on the server (local queue drain + async operation completion) before recalling, so recall includes the just-completed turn (runs off the reply path, adds no response latency)",
                "default": True,
            },
            {
                "key": "prefetch_retain_drain_timeout",
                "description": "Max seconds the background prefetch waits for the retain to become recall-visible (queue drain + server-side completion) before recalling anyway",
                "default": 10.0,
            },
            {
                "key": "retain_context",
                "description": "Context label for retained memories",
                "default": "conversation between Hermes Agent and the User",
            },
            {"key": "recall_max_tokens", "description": "Maximum tokens for recall results", "default": 4096},
            {
                "key": "recall_max_tokens_mode",
                "description": "How recall_max_tokens applies when recall searches several banks: per_bank gives each bank the full budget; split divides it evenly across the banks searched, so the total stays under recall_max_tokens",
                "default": "per_bank",
                "choices": ["per_bank", "split"],
            },
            {
                "key": "recall_max_input_chars",
                "description": "Maximum input query length for auto-recall",
                "default": 800,
            },
            {
                "key": "recall_query_strip_patterns",
                "description": "Regexes, one per line: matching lines are removed from the auto-recall query before recall_max_input_chars is applied (the message the model sees is unchanged)",
                "default": "",
            },
            {"key": "recall_prompt_preamble", "description": "Custom preamble for recalled memories in context"},
            {
                "key": "session_context",
                "description": "Mental models and pages to put in the system prompt at session start, in order (comma-separated mental_model:<id> or page:<id>; a bare id is a mental model)",
                "default": "",
            },
            {
                "key": "page_tools",
                "description": "Give the agent tools to search, read and list pages (pages Hindsight writes from memory)",
                "default": True,
            },
            {
                "key": "page_create_tool",
                "description": "Also let the agent create pages when the user asks; off by default because every page costs model calls on each refresh",
                "default": False,
            },
            {"key": "timeout", "description": "API request timeout in seconds", "default": _DEFAULT_TIMEOUT},
            {
                "key": "idle_timeout",
                "description": "Embedded daemon idle timeout in seconds (0 disables auto-shutdown)",
                "default": _DEFAULT_IDLE_TIMEOUT,
                "when": {"mode": "local_embedded"},
            },
            {
                "key": "port_health_grace_timeout",
                "description": "Seconds to wait for a slow daemon /health before treating it as stale (raise on busy/low-resource hosts; blank uses the 30s default)",
                "default": "",
                "when": {"mode": "local_embedded"},
            },
        ]

    # -- client -------------------------------------------------------------

    def _int_setting(self, key: str, env_var: str, default: int, env_default=None) -> int:
        """Config value if set (explicit 0 preserved), else env var, else default."""
        value = self._config.get(key)
        return _parse_int_setting(os.environ.get(env_var, env_default) if value is None else value, default)

    def _new_embedded_client(self):
        """Client for local_embedded: start the daemon out-of-process, then talk HTTP to it.

        This used to be ``from hindsight import HindsightEmbedded``, which required the
        ``hindsight-all`` package — the entire hindsight-api-slim server tree — inside Hermes'
        venv, where it cannot resolve against Hermes' pinned extras. ``HindsightEmbedded`` is
        only ``hindsight_client.Hindsight`` + ``hindsight_embed.get_embed_manager()``, so we
        compose the same two packages ourselves. Same daemon, same profile, same profile ``.env``,
        same pg0 database: nothing of an existing user's data or config moves.
        """
        status = _check_local_runtime()
        if not status.available:
            raise RuntimeError(
                "Hindsight local runtime is unavailable" + (f": {status.reason}" if status.reason else "")
            )
        try:
            from hindsight_client import Hindsight
        except ImportError as exc:
            raise RuntimeError(
                f"Hindsight client could not be imported: {exc}.{_local_runtime_hint(str(exc))}"
            ) from exc

        cfg = self._config
        profile = str(cfg.get("profile", "hermes") or "hermes")
        self._idle_timeout = self._int_setting(
            "idle_timeout",
            "HINDSIGHT_IDLE_TIMEOUT",
            _DEFAULT_IDLE_TIMEOUT,
            env_default=self._idle_timeout,
        )
        # Only explicitly-configured keys: an omitted one is resolved by the daemon from the
        # profile .env, then the parent environment (#3253). This mirrors HindsightEmbedded's
        # own config assembly so the daemon sees exactly what it saw before.
        daemon_config = _build_embedded_profile_env(cfg)
        daemon_config["HINDSIGHT_EMBED_DAEMON_IDLE_TIMEOUT"] = str(self._idle_timeout)
        logger.debug(
            "Starting embedded Hindsight daemon (profile=%s, provider=%s)",
            profile,
            daemon_config.get("HINDSIGHT_API_LLM_PROVIDER", ""),
        )
        self._announce_slow_first_start(profile)
        self._embedded_url = _start_daemon(daemon_config, profile)
        logger.info("Connected to embedded Hindsight daemon at %s", self._embedded_url)
        # A daemon running ApiKeyTenantExtension rejects every keyless call with 401 (#5023). Its key
        # lives in the profile env the daemon boots from; a configured apiKey is the fallback.
        api_key = _load_simple_env(_embedded_profile_env_path(cfg)).get("HINDSIGHT_API_TENANT_API_KEY") or self._api_key
        return Hindsight(base_url=self._embedded_url, api_key=api_key or None)

    def _new_cloud_client(self):
        try:
            from hindsight_client import Hindsight
        except ImportError as exc:
            raise RuntimeError(
                f"Hindsight client could not be imported: {exc}.{_local_runtime_hint(str(exc))}"
            ) from exc

        kwargs = {
            "base_url": self._api_url,
            "timeout": float(self._timeout or _DEFAULT_TIMEOUT),
            "user_agent": _USER_AGENT,
        }
        if self._api_key:
            kwargs["api_key"] = self._api_key
        logger.debug(
            "Creating Hindsight cloud client (url=%s, has_key=%s, timeout=%s)",
            self._api_url,
            bool(self._api_key),
            kwargs["timeout"],
        )
        return Hindsight(**kwargs)

    def _announce_slow_first_start(self, profile: str) -> None:
        """Tell the user once when the embedded daemon is about to be fetched, not just started.

        With no ``hindsight-api`` binary in the environment the daemon runs through
        ``uvx hindsight-api@<version>``, which downloads the server (and its ML stack) into uv's
        cache before it can boot. Until now nothing reached the user during that: the manager's
        Rich panel is written to ~/.hermes/logs/hindsight-embed.log and only after the attempt
        ends, so a first run looked like Hermes hanging, and #4936 reported a reply that took
        6m23s, retained nothing and printed no error. Same sink as the root-refusal notice.
        """
        if _daemon_is_running(profile) or _installed_api_binary_exists():
            return
        msg = (
            "Hindsight is downloading its local memory server (0.5-3 GB on first use, depending "
            "on platform). "
            "Memory will start working once it finishes; progress is in "
            f"{get_hermes_home() / 'logs' / 'hindsight-embed.log'}."
        )
        logger.info(msg)
        with contextlib.suppress(Exception):
            if self._warning_callback is not None:
                self._warning_callback(msg)
            else:
                from gateway.warning_notifications import render_notification

                render_notification(
                    lambda: print(f"  ⏳ {msg}", file=sys.stderr, flush=True),
                    platform=self._platform,
                )

    def _get_client(self):
        """Return the cached Hindsight client, creating it at most once.

        Locked because in local_embedded the creation *starts the daemon*: the background start
        worker and the first memory operation both land here, and an unguarded check-then-set let
        them each start one and build one client, of which the loser was dropped without being
        closed (an unclosed aiohttp session). threading.Lock, not asyncio: these are threads, and
        the guarded section never awaits.
        """
        with self._client_lock:
            if self._client is None:
                self._client = (
                    self._new_embedded_client() if self._mode == "local_embedded" else self._new_cloud_client()
                )
            return self._client

    def _run_sync(self, coro, timeout: float | None = None):
        """Schedule *coro* on the shared loop using *timeout*, else the configured timeout."""
        return _run_sync(coro, timeout=timeout or self._timeout)

    def _tool_timeout(self) -> float:
        return min(float(self._timeout or _DEFAULT_TIMEOUT), _TOOL_TIMEOUT)

    def _run_hindsight_operation(self, operation, *, repeatable: bool = True, timeout: float | None = None):
        """Run an async client operation, recreating the client and retrying once when its
        connection went stale: for local_embedded, a daemon that is no longer there; in any mode,
        a pooled connection the server already closed (#5734). The server may have read a request
        it dropped mid-way, so that retry is only for a *repeatable* operation."""
        try:
            return self._run_sync(operation(self._get_client()), timeout)
        except Exception as exc:
            text = f"{type(exc).__name__}: {exc}".lower()
            stale_daemon = self._mode == "local_embedded" and any(m in text for m in _RETRIABLE_CONNECTION_MARKERS)
            if not stale_daemon and not (repeatable and _STALE_KEEPALIVE_MARKER in text):
                raise
            logger.info("Hindsight connection went stale; recreating client and retrying once: %s", exc)
            with self._client_lock:
                stale, self._client = self._client, None
            if stale is not None:
                # Close it, or its aiohttp session leaks ("Unclosed client session").
                with contextlib.suppress(Exception):
                    self._run_sync(stale.aclose())
            client = self._get_client()
            return self._run_sync(operation(client), timeout)

    # -- retain writer thread + server-side visibility -------------------------

    def _ensure_writer(self) -> None:
        """Lazy-start the single retain-writer thread (tools-only providers never pay for it)."""
        if (thread := self._writer_thread) is not None and thread.is_alive():
            return
        # A previous writer may have exited after shutdown(); allow the fresh one to drain.
        self._shutting_down.clear()
        self._unsent_spooled.clear()
        thread = spawn_context_thread(self._writer_loop, name="hindsight-writer")
        self._writer_thread = self._sync_thread = thread
        thread.start()

    def _register_atexit(self) -> None:
        """Idempotent atexit drain: a CLI exit that skips MemoryManager.shutdown_all()
        must not race interpreter teardown."""
        if not self._atexit_registered:
            self._atexit_registered = True
            atexit.register(self._atexit_shutdown)

    def _writer_loop(self) -> None:
        """Drain the retain queue serially until the sentinel. A failing job can't
        kill the writer; task_done() always fires so queue.join() works."""
        while True:
            try:
                job = self._retain_queue.get(timeout=1.0)
            except queue.Empty:
                if self._shutting_down.is_set():
                    return
                continue
            try:
                if job is _WRITER_SENTINEL:
                    self._run_retains([])  # a last try for retains that failed earlier
                    return
                self._run_retains([job])
            except Exception as exc:
                logger.warning("Hindsight retain failed: %s", exc, exc_info=True)
            finally:
                self._retain_queue.task_done()

    def _run_retains(self, retains: list[_PendingRetain]) -> None:
        """Run the backlog of failed retains, then *retains*, in order (writer thread).

        A transient failure (unreachable server, timeout, 5xx) keeps that retain and every
        one after it for the next call, so turns are not lost when a write fails after the
        turn buffer moved on (#5218), and a down server costs one timeout per turn rather
        than one per queued retain. Resending is safe for async retains: each carries its
        own operation_id, which the server answers as a replay rather than new work. A sync
        retain whose reply was lost may be stored twice; that beats losing it.

        A failure holds back only the retains for the same first bank, so an extra bank that is
        down never stalls the primary (#7038). A retain given up on is kept on disk for the next
        session (#7467), unless the server refused the retain itself (a 400/422, say)."""
        self._settle_retain_ops()
        with self._retain_backlog_lock:
            self._retain_backlog.extend(_QueuedRetain(retain) for retain in retains)
            overflow = self._take_backlog_overflow()
        if overflow:
            self._park_retains(overflow, "the retain backlog is full")
        held: set[str] = set()  # banks that failed in this pass
        while True:
            with self._retain_backlog_lock:
                # Once shutdown() took the backlog to disk, the next session sends it instead.
                if self._unsent_spooled.is_set():
                    return
                entry = next(
                    (
                        e
                        for e in self._retain_backlog
                        if e.retain.bank_ids[0] not in held
                        and self._extra_bank_available("retain", e.retain.bank_ids[0])
                    ),
                    None,
                )
            if entry is None:
                return
            try:
                self._send_retain(entry.retain)
            except Exception as exc:
                entry.failures += 1
                keep = not _retain_error_is_permanent(exc) and entry.failures < _RETAIN_MAX_ATTEMPTS
                if _retain_error_is_permanent(exc):
                    logger.warning(
                        "Hindsight refused a retain to %s, dropping it: %s", self._endpoint(), exc, exc_info=True
                    )
                    self._retains_dropped += 1
                elif not keep:
                    self._park_retains([entry.retain], f"it failed {entry.failures} times ({exc})")
                else:
                    logger.warning(
                        "Hindsight retain to %s failed (attempt %d), will resend it with the next retain: %s",
                        self._endpoint(),
                        entry.failures,
                        exc,
                    )
                    held.add(entry.retain.bank_ids[0])
                if not _retain_error_is_permanent(exc) and (extra_bank := self._extra_bank_of(entry.retain)):
                    self._log_bank_failure("retain", extra_bank, exc)  # cooldown, as for a fan-out write
                # Last: it may switch the endpoint, and the lines above name the one that failed. A save
                # the server refused is dropped, so it is not one the streak's ERROR says is kept.
                # An extra bank's resend stays out of the streak, so a flapping mirror never resets or
                # inflates the count the primary's ERROR is based on.
                if not _retain_error_is_permanent(exc) and not entry.retain.extra_bank:
                    self._note_retain_failure(exc)
                if keep:
                    continue
            else:
                if extra_bank := self._extra_bank_of(entry.retain):
                    self._mark_bank_ok("retain", extra_bank)
                else:  # a mirror answering says nothing about the primary's streak
                    self._note_retain_success()
            with self._retain_backlog_lock:
                self._retain_backlog = [e for e in self._retain_backlog if e is not entry]

    def _extra_bank_of(self, retain: _PendingRetain) -> str:
        """The extra bank a re-queued single-bank entry is for (#7038), else ''. Its writes go
        through the same cooldown bookkeeping as the fan-out write that missed it."""
        return retain.bank_ids[0] if retain.extra_bank else ""

    def _take_backlog_overflow(self) -> list[_PendingRetain]:
        """Remove and return the oldest backlog entries past the limit (caller holds the lock). From
        _send_retain this can take the entry being sent; if that send then succeeds, the next
        session sends it again: a replay for an async retain, accepted over more bookkeeping."""
        excess = len(self._retain_backlog) - _RETAIN_BACKLOG_LIMIT
        if excess <= 0:
            return []
        taken, self._retain_backlog = self._retain_backlog[:excess], self._retain_backlog[excess:]
        return [entry.retain for entry in taken]

    def _park_retains(self, retains: list[_PendingRetain], why: str) -> None:
        """Keep retains the writer gives up on on disk for the next session (#7467): an endpoint
        or key that is wrong for hours otherwise loses every save made meanwhile."""
        if path := self._write_spool_file(retains, []):
            logger.warning(
                "Hindsight could not save %d retain(s) to %s because %s; kept them in %s for the next session",
                len(retains),
                self._endpoint(),
                why,
                path,
            )
            self._retains_parked += len(retains)
        else:
            if getattr(self, "_audience", False):
                logger.warning(
                    "Hindsight could not save %d retain(s) to %s because %s; dropped (spool disabled with inside_platforms)",
                    len(retains),
                    self._endpoint(),
                    why,
                )
            self._retains_dropped += len(retains)

    def _endpoint(self) -> str:
        """The URL calls go to: the embedded daemon's resolved port, else the configured api_url."""
        url = self._embedded_url if self._mode == "local_embedded" else None
        return str(url) if url else (self._api_url or "")

    def _note_retain_failure(self, exc: Exception) -> None:
        """Count failures in a row with the same error, process-wide, and log one ERROR (at most
        once an hour) when they pile up (#7467). Repeated 404s also recheck the endpoint (#7468)."""
        status = getattr(exc, "status", None)
        signature = f"{type(exc).__name__} {status or ''} {self._endpoint()}"
        now = time.monotonic()
        with _retain_failure_lock:
            streak = _retain_failure_streak
            streak.count = streak.count + 1 if streak.signature == signature else 1
            streak.signature = signature
            escalate = streak.count >= _RETAIN_ESCALATE_AFTER and (
                streak.logged_at is None or now - streak.logged_at >= _RETAIN_ESCALATE_EVERY_S
            )
            if escalate:
                streak.logged_at = now
            count = streak.count
        if escalate:
            tail = (
                "They are retried during this session and dropped if the server stays unreachable."
                if getattr(self, "_audience", False)
                else "They are kept and sent again once the server or the config is fixed."
            )
            logger.error(
                "Hindsight memory saves are failing: %d in a row to %s with %s: %s. %s",
                count,
                self._endpoint(),
                type(exc).__name__,
                _api_error_detail(exc),
                tail,
            )
        self._route_misses = self._route_misses + 1 if status == 404 else 0
        checked_at = self._endpoint_checked_at
        if self._route_misses >= _ENDPOINT_RECHECK_AFTER and (
            checked_at is None or time.monotonic() - checked_at >= _ENDPOINT_RECHECK_EVERY_S
        ):
            self._route_misses = 0
            self._endpoint_checked_at = time.monotonic()
            self._recheck_endpoint()

    def _note_retain_success(self) -> None:
        self._route_misses = 0
        with _retain_failure_lock:
            streak = _retain_failure_streak
            if streak.count >= _RETAIN_ESCALATE_AFTER:
                logger.info("Hindsight memory saves to %s are working again", self._endpoint())
            streak.signature, streak.count, streak.logged_at = None, 0, None

    def _recheck_endpoint(self) -> None:
        """Every save got a 404: ask the endpoint whether it is a Hindsight API at all (#7468). A
        server that answers /health but is something else (#7466) kept a running process failing
        until restart, even after the config was fixed. If it is not one, drop the cached client so
        the endpoint is resolved again: the profile env's port for local_embedded, else the
        config's api_url. Retains kept on disk meanwhile are sent once it changed."""
        old = self._endpoint()
        # A blocking probe (up to 5s) on the writer thread, so saves queued behind it wait: accepted,
        # as for the append probe, because it runs at most once a minute and only after 404s in a row.
        try:
            if _fetch_hindsight_api_version(old, self._api_key):
                return  # a real Hindsight API: these 404s mean something else
        except _VersionProbeUnreachable:
            return  # down, not wrong: the connection retry handles that
        with self._client_lock:
            stale, self._client, self._embedded_url = self._client, None, None
        if stale is not None:
            with contextlib.suppress(Exception):
                self._run_sync(stale.aclose())
        # Key and URL are swapped without a lock: a recall on another thread may pair them wrong for
        # one call, or hold the old client as it closes, and fail once. Accepted: this runs only
        # after the endpoint was found wrong, where every call was failing anyway.
        if self._mode != "local_embedded":
            cfg = resolve_chat_config(_load_config(), ChatScope(self._platform, self._chat_id, self._thread_id)).values
            self._api_key = _cloud_api_key(cfg)
            self._api_url = _configured_api_url(cfg, self._mode)
        try:
            self._get_client()  # local_embedded: resolves the daemon's URL again
        except Exception as exc:
            logger.warning("Hindsight could not reconnect after the endpoint check: %s", exc)
        new = self._endpoint()
        if new == old:
            # A WARNING: this repeats every few failed saves until the config is fixed, and the
            # failure streak already logs its hourly ERROR.
            logger.warning(
                "Hindsight at %s is not a Hindsight API (no version, every save gets 404); the config still "
                "points there. Saves are kept until it is fixed.",
                old,
            )
            return
        # The one loud line for the switch, either way it goes: a fixed config or a newly broken one.
        logger.error("Hindsight at %s is not a Hindsight API (every save got 404); now using %s", old, new)
        # Runs on the writer thread and queues onto the queue it drains: fine because _retain_queue
        # is unbounded, so the put never blocks. A maxsize there would deadlock this.
        self._resend_unsent_retains()

    def _atexit_shutdown(self) -> None:
        try:
            if not self._shutting_down.is_set():
                self.shutdown()
        except Exception as exc:
            logger.debug("Hindsight atexit shutdown failed: %s", exc)

    def _track_retain_ops(self, retain_response, bank_id: str, *, wait: bool = True) -> None:
        """Record the async ``operation_id``/``operation_ids`` of an aretain_batch reply:
        watched until the server settles it (a failed op is re-queued), and with *wait*
        also pending until recall-visible (the next prefetch waits on it). No id
        (older API / sync completion) leaves only the local queue drain as a signal. Keyed
        per ``(bank_id, op_id)`` so multi-bank writes poll the status endpoint of the bank
        each op targets."""
        raw_ids = [
            getattr(retain_response, "operation_id", None),
            *(getattr(retain_response, "operation_ids", None) or []),
        ]
        if ids := [str(op) for op in raw_ids if op]:
            with self._pending_retain_ops_lock:
                if wait:
                    self._pending_retain_ops.update((bank_id, op_id) for op_id in ids)
                for op_id in ids:
                    self._unsettled_retain_ops.setdefault((bank_id, op_id), 0)
                for key in list(self._unsettled_retain_ops)[:-_UNSETTLED_OPS_LIMIT]:
                    del self._unsettled_retain_ops[key]

    def _settle_retain_ops(self) -> None:
        """One status check per watched async retain op (writer thread, before each write).

        A server-side ``failed`` used to count as done, and with the turn buffer already
        cleared that turn was lost (#5591). The server keeps a failed op's payload, so it is
        re-queued there with POST /operations/{id}/retry, up to _SERVER_RETRY_LIMIT times.
        Ops that end after this process exits are not retried. The first status check that
        errors ends the pass: the server is likely down, and every further check would cost
        a full timeout."""
        from hindsight_client_api.exceptions import NotFoundException

        with self._pending_retain_ops_lock:
            watched = list(self._unsettled_retain_ops.items())
        settled: list[tuple[str, str]] = []
        retried: list[tuple[str, str]] = []
        for (bank_id, op_id), retries in watched:
            try:
                resp = self._run_hindsight_operation(
                    lambda client: client.operations.get_operation_status(bank_id=bank_id, operation_id=op_id)
                )
            except NotFoundException:
                settled.append((bank_id, op_id))
                continue
            except Exception as exc:
                logger.debug("Hindsight retain op status check failed for %s: %s", op_id, exc)
                break
            status = str(getattr(resp, "status", "") or "").lower()
            # The server answers 200 with "not_found" for an op it no longer holds, as a 404 would say.
            if status in {"completed", "cancelled", "not_found"}:
                settled.append((bank_id, op_id))
            elif status == "failed":
                settled.append((bank_id, op_id))
                if retries >= _SERVER_RETRY_LIMIT:
                    logger.warning(
                        "Hindsight retain operation %s failed on the server %d times; giving up on it "
                        "(it can still be retried from the control plane)",
                        op_id,
                        retries + 1,
                    )
                    self._retains_dropped += 1
                    continue
                try:
                    self._run_hindsight_operation(
                        lambda client: client.operations.retry_operation(bank_id=bank_id, operation_id=op_id)
                    )
                except Exception as exc:
                    logger.warning("Hindsight retain operation %s failed and could not be retried: %s", op_id, exc)
                    continue
                logger.warning("Hindsight retain operation %s failed on the server; asked it to retry", op_id)
                retried.append((bank_id, op_id))
        with self._pending_retain_ops_lock:
            for key in settled:
                retries = self._unsettled_retain_ops.pop(key, 0)
                if key in retried:
                    self._unsettled_retain_ops[key] = retries + 1

    def _is_retain_op_complete(self, bank_id: str, op_id: str) -> bool:
        """True when a server-side retain op is done or gone (completed ops are evicted,
        so 404 = no longer pending). Transient errors -> False, caller keeps waiting."""
        from hindsight_client_api.exceptions import NotFoundException

        try:
            resp = self._run_hindsight_operation(
                lambda client: client.operations.get_operation_status(bank_id=bank_id, operation_id=op_id)
            )
        except NotFoundException:
            return True
        except Exception as exc:
            logger.debug("Prefetch: operation status check failed for %s: %s", op_id, exc)
            return False
        # The server answers 200 with "not_found" for an op it no longer holds; a cancelled op never completes.
        return str(getattr(resp, "status", "") or "").lower() in {"completed", "failed", "cancelled", "not_found"}

    def _wait_for_retains_drained(self, timeout: float) -> bool:
        """Block up to *timeout* s for the last retain to become recall-visible
        (prefetch thread only, never the reply path). Two barriers on one budget:
        (1) the writer queue drains — polls ``unfinished_tasks`` rather than
        ``queue.join()`` so a wedged write can't hang the prefetch; (2) the
        server-side async ops complete (async retain returns on acceptance, not
        durability). False on timeout/shutdown."""
        deadline = None if timeout <= 0 else time.monotonic() + timeout
        expired = lambda: deadline is not None and time.monotonic() >= deadline  # noqa: E731
        while self._retain_queue.unfinished_tasks > 0:
            if self._shutting_down.is_set():
                return False
            if expired():
                logger.debug(
                    "Prefetch: retain drain timed out after %.1fs (%d pending)",
                    timeout,
                    self._retain_queue.unfinished_tasks,
                )
                return False
            time.sleep(0.05)
        return self._wait_for_server_retain_ops(expired, timeout)

    def _wait_for_server_retain_ops(self, _expired: Callable[[], bool], timeout: float) -> bool:
        """Poll tracked async retain ops until complete or *_expired()* (deadline
        predicate). Ops still pending at the deadline are DROPPED: keeping them
        would let a permanently failing status endpoint burn the full timeout on
        EVERY later prefetch (a per-turn latency penalty via prefetch()'s bounded
        join). Trades a possibly-stale recall for liveness; WARNING once per prefetch."""
        while True:
            with self._pending_retain_ops_lock:
                pending = list(self._pending_retain_ops)
            if not pending:
                return True
            if self._shutting_down.is_set():
                return False
            done: set[tuple[str, str]] = set()
            for bank_id, op_id in pending:
                if self._shutting_down.is_set():
                    return False
                if _expired():
                    break
                if self._is_retain_op_complete(bank_id, op_id):
                    done.add((bank_id, op_id))
            with self._pending_retain_ops_lock:
                self._pending_retain_ops.difference_update(done)
                if not self._pending_retain_ops:
                    return True
                dropped = len(self._pending_retain_ops) if _expired() else 0
                if dropped:
                    self._pending_retain_ops.clear()
            if dropped:
                logger.warning(
                    "Prefetch: server retain visibility timed out after %.1fs; "
                    "dropping %d unresolved op(s) so later prefetches stay "
                    "bounded (recall may miss the just-completed turn)",
                    timeout,
                    dropped,
                )
                return False
            time.sleep(self._RETAIN_OP_POLL_INTERVAL_S)

    # -- retain target -----------------------------------------------------------

    def _resolve_retain_target(self, fallback_document_id: str, audience: str = "") -> tuple[str, str | None]:
        """(document_id, update_mode) from live API capability: >= 0.5.0 reuses the
        stable session-scoped id with ``update_mode='append'``; older APIs get
        *fallback_document_id* (per-process unique) and no update_mode — the only
        way the resume-overwrite fix works there. The /version probe targets the
        embedded client's dynamic per-profile port when running, else api_url.

        On Hindsight ≥ 0.5.0 the API supports ``update_mode='append'``, which lets us reuse a stable
        session-scoped ``document_id`` across process lifecycles without overwriting prior turns. On older
        APIs we fall back to *fallback_document_id* (the per-process unique ``f"{session_id}-{start_ts}"``
        minted at initialize / switch time) and don't pass ``update_mode`` at all — that's the only way the
        resume-overwrite fix (#6654) keeps working on legacy servers.
        """
        if self._append_unsupported:
            return fallback_document_id, None
        stable_id = self._kanban_document_id() or self._session_id
        if stable_id and _check_api_supports_update_mode_append(self._endpoint(), self._api_key):
            return self._audience_document(stable_id, audience), "append"
        return fallback_document_id, None

    def _kanban_task(self) -> str:
        """The Kanban task this worker runs (Hermes sets it only in the env), else ''."""
        return os.environ.get("HERMES_KANBAN_TASK", "").strip() if self._agent_context == "kanban" else ""

    def _kanban_document_id(self) -> str:
        """One document per Kanban task and worker profile, appended to by every run on that task.
        Each run is a new Hermes session, so a session document re-extracted the task card, which
        every run repeats, as new content each round (#7211). Per profile, so a worker's and a
        reviewer's runs never append to the same document."""
        task = self._kanban_task()
        if not task:
            return ""
        return f"kanban-{task}-{self._agent_identity}" if self._agent_identity else f"kanban-{task}"

    def _audience_document(self, document_id: str, audience: str) -> str:
        """An append reprocesses the whole document under the newest turn's tags, so each audience
        of an inside conversation keeps its own document and no turn takes another audience's tag."""
        if not getattr(self, "_audience", False) or not audience:
            return document_id
        speaker = self._turn_speaker.get(self._speaker)
        base = (
            f"{document_id}:{_sanitize_bank_segment(speaker)}"
            if speaker and self._session_speaker and speaker != self._session_speaker
            else document_id
        )
        own = (
            f"{base}:v2:{audience}"
            if audience != EVERYONE_INSIDE and not audience.startswith(PERSON_AUDIENCE)
            else f"{base}:{audience}"
        )
        return f"{own}:{EVERYONE_INSIDE}" if self._teaches_the_company(audience) else own

    # -- lifecycle ---------------------------------------------------------------

    def initialize(self, session_id: str, **kwargs) -> None:
        self._session_id = str(session_id or "").strip()
        self._prefetch_queued = False  # a new session: its first turn queues its own recall
        self._parent_session_id = str(kwargs.get("parent_session_id", "") or "").strip()
        # "primary" | "subagent" | "cron" | "flush" from Hermes, plus our own "kanban" below;
        # read by _apply_retain_policy (#4945).
        self._agent_context = str(kwargs.get("agent_context") or "primary")
        # Kanban workers start as plain "primary" CLI sessions; Hermes marks them only in the env (#5555).
        if self._agent_context == "primary" and os.environ.get("HERMES_KANBAN_TASK"):
            self._agent_context = "kanban"
        # Status channel for the retain indicator (recall reports via recall_status()).
        if callable(kwargs.get("status_callback")):
            self._status_callback = kwargs["status_callback"]
        # Gated presentation for automatic startup warnings (agent._emit_warning on CLI).
        self._warning_callback = kwargs.get("warning_callback") if callable(kwargs.get("warning_callback")) else None
        # session_id stays in tags so processes for one session remain filterable together.
        self._document_id = _mint_document_id(self._session_id)
        _warn_if_client_outdated()

        for name in _SESSION_KWARGS:
            setattr(self, f"_{name}", str(kwargs.get(name) or "").strip())
        self._platform = self._platform or "cli"  # after the loop, which would blank it again
        # The one config every setting below reads: the file with this chat's ``chats`` entry over it.
        self._chat_route = resolve_chat_config(
            _load_config(), ChatScope(self._platform, self._chat_id, self._thread_id)
        )
        self._config = cfg = self._chat_route.values
        self._turn_index = self._last_retained_turn_count = 0
        self._session_turns = []
        self._mode = cfg.get("mode", "cloud")
        self._timeout = self._int_setting("timeout", "HINDSIGHT_TIMEOUT", _DEFAULT_TIMEOUT)
        self._idle_timeout = self._int_setting("idle_timeout", "HINDSIGHT_IDLE_TIMEOUT", _DEFAULT_IDLE_TIMEOUT)
        if self._mode == "local":  # legacy alias
            self._mode = "local_embedded"
        if self._mode == "local_embedded":
            # Must precede the daemon_embed_manager import, which reads it at import time.
            _export_port_health_grace_timeout(cfg)
        # is_available() only finds these modules (#7353); they load here, on the thread that
        # initializes, before the writer and prefetch threads exist. Left to those threads, two of
        # them importing the client for the first time at once deadlock on its module locks.
        status = _import_local_runtime(_LOCAL_RUNTIME_MODULES if self._mode == "local_embedded" else _CLIENT_MODULES)
        if not status.available:
            logger.warning(
                "Hindsight disabled because its runtime could not be imported: %s.%s",
                status.reason,
                _local_runtime_hint(status.reason),
            )
            self._mode = "disabled"
            return
        self._apply_connection_settings(cfg)
        self._apply_audience(cfg)
        self._apply_retain_settings(cfg)
        self._apply_recall_settings(cfg)

        client_version = "unknown"
        with contextlib.suppress(Exception):
            from importlib.metadata import version as pkg_version

            client_version = pkg_version("hindsight-client")
        logger.info(
            "Hindsight initialized: chat=%s (%s), mode=%s, api_url=%s, bank=%s (from %s), budget=%s, memory_mode=%s, "
            "prefetch_method=%s, client=%s",
            self._chat_route.chat_key,
            f"chats[{self._chat_route.matched!r}]" if self._chat_route.matched else "no chats entry",
            self._mode,
            self._api_url,
            self._bank_id,
            # Name the fallback: a bank picked from a folder Hermes did not pass is one grep away.
            f"{self._bank_source}, folder from session cwd" if self._cwd_from_session else self._bank_source,
            self._budget,
            self._memory_mode,
            self._prefetch_method,
            client_version,
        )
        if self._bank_id_template or self._bank_source == "repository config":
            logger.debug(
                "Hindsight bank %s from %s (template %r: profile=%s workspace=%s project=%s platform=%s user=%s, cwd=%s)",
                self._bank_id,
                self._bank_source,
                self._bank_id_template,
                self._agent_identity,
                self._agent_workspace,
                self._project,
                self._platform,
                self._user_id,
                self._cwd,
            )
        logger.debug(
            "Hindsight config: auto_retain=%s, auto_recall=%s, retain_every_n=%d, "
            "retain_async=%s, retain_context=%s, recall_max_tokens=%d, recall_max_input_chars=%d, tags=%s, recall_tags=%s",
            self._auto_retain,
            self._auto_recall,
            self._retain_every_n_turns,
            self._retain_async,
            self._retain_context,
            self._recall_max_tokens,
            self._recall_max_input_chars,
            self._tags,
            self._recall_tags,
        )

        if self._mode == "local_embedded":
            overrides = self._chat_route.overrides or {}
            if "profile" not in overrides and any(key in overrides for key in _DAEMON_ENV_SETTINGS):
                # Each chat would rewrite the shared daemon's env back and forth, restarting it every time.
                logger.warning(
                    "Hindsight chats[%r] changes daemon settings without its own profile: the %r daemon "
                    "restarts whenever sessions switch between chats. Give the entry a profile.",
                    self._chat_route.matched,
                    cfg.get("profile", "hermes"),
                )
            self._start_embedded_daemon()
        # Also with auto_retain off: these saves were made while it was on, and the user saw them done.
        if not self._writes_disabled:
            self._resend_unsent_retains()

    def _build_write_bank_ids(self) -> list[str]:
        """The deduped, ordered set of banks this provider writes to (and
        recalls from, primary-first).

        Order: primary ``_bank_id`` → own static bank when ``mirror_to_own_bank``
        and different → each ``additional_banks`` entry. Deduped throughout.
        With no multi-bank config this is exactly ``[_bank_id]``.
        """
        ordered: list[str] = [self._bank_id]
        if self._mirror_to_own_bank and self._static_bank_id not in ordered:
            ordered.append(self._static_bank_id)
        for bank in self._additional_bank_ids:
            if bank not in ordered:
                ordered.append(bank)
        return ordered

    def _write_to_banks(self, bank_ids: list[str], write: Callable[[str], Any]) -> list[str]:
        """Write to the primary bank, then to each extra bank with failures isolated.

        A failing primary raises straight away, before any extra bank is touched, so a
        failed retain is reported exactly as on the single-bank path and a retry cannot
        duplicate the item in the extra banks. A failing extra bank is logged and skipped,
        then left out for the cooldown. Returns the extra banks that missed this write, which
        the retain writer keeps for a resend (#7038).
        """
        write(bank_ids[0])
        missed: list[str] = []
        for bank_id in bank_ids[1:]:
            if not self._extra_bank_available("retain", bank_id):
                missed.append(bank_id)
                continue
            try:
                write(bank_id)
            except Exception as exc:
                self._log_bank_failure("retain", bank_id, exc)
                missed.append(bank_id)
            else:
                self._mark_bank_ok("retain", bank_id)
        return missed

    def _extra_bank_available(self, operation: str, bank_id: str) -> bool:
        """False while an extra bank is cooling down after a failed *operation* on it."""
        return time.monotonic() >= self._extra_bank_down_until.get((operation, bank_id), 0.0)

    def _log_bank_failure(self, operation: str, bank_id: str, exc: BaseException) -> None:
        """Start a cooldown for *operation* on a failing extra bank, warning once per outage.
        Recall and writes cool down separately: a slow search must not stop writes."""
        key = (operation, bank_id)
        if key not in self._extra_bank_down_until:
            logger.warning(
                "Hindsight %s: skipping bank %s for %.0fs: %r", operation, bank_id, _EXTRA_BANK_COOLDOWN, exc
            )
        else:
            logger.debug("Hindsight %s: bank %s still failing: %r", operation, bank_id, exc)
        self._extra_bank_down_until[key] = time.monotonic() + _EXTRA_BANK_COOLDOWN

    def _mark_bank_ok(self, operation: str, bank_id: str) -> None:
        """End an extra bank's outage for *operation* on its first success."""
        if self._extra_bank_down_until.pop((operation, bank_id), None) is not None:
            logger.info("Hindsight %s: bank %s is answering again", operation, bank_id)

    def _build_recall_bank_ids(self) -> list[str]:
        """The banks recall searches: the write set (primary first), then each
        ``recall_additional_banks`` entry not already in it.

        Recall-only banks are read and never written, so a shared bank can be
        consulted without this provider's conversations landing in it. A bank
        listed in both ``additional_banks`` and ``recall_additional_banks`` stays
        writable. With no recall-only banks this is exactly the write set.
        """
        ordered = list(self._write_bank_ids)
        for bank in self._recall_additional_bank_ids:
            if bank not in ordered:
                ordered.append(bank)
        return ordered

    def _resolve_template_bank(self) -> str:
        return _resolve_bank_id_template(
            self._bank_id_template,
            fallback=self._static_bank_id,
            profile=self._agent_identity,
            workspace=self._agent_workspace,
            project=self._project,
            platform=self._platform,
            user=self._user_id,
            session=self._session_id,
            chat=self._chat_id,
            thread=self._thread_id,
        )

    def _tag_setting(self, value: Any) -> List[str]:
        """A tag list setting (retain, recall, recall-exclude and reflect tags) with its placeholders filled in."""
        return _fill_tag_templates(
            _normalize_string_list(value),
            profile=self._agent_identity,
            workspace=self._agent_workspace,
            project=self._project,
            platform=self._platform,
            user=self._user_id,
            chat=self._chat_id,
            thread=self._thread_id,
        )

    def _apply_audience(self, cfg: dict) -> None:
        """Inside or outside, from the platform, the sender and any ``speaker_resolver``. Unset
        ``inside_platforms`` keeps upstream's single bank: the person's bank is the configured one
        and nothing else is read."""
        self._inside_platforms = _parse_platforms(cfg.get("inside_platforms", ""))
        self._audience = bool(self._inside_platforms)
        self._bank_named = False
        self._shared_with = self._buffered_audience = ""
        self._said_to_the_agents = self._buffered_said_to_the_agents = False
        self._owner = False
        self._person_id = ""
        self._earlier_person_ids = ()
        self._public_audiences = ()
        self._public_parent_audience = ""
        self._speaker = self._session_speaker = self._buffered_speaker = ""
        self._speaker_groups = ()
        self._effective_platform = self._platform
        self._effective_chat_type = self._chat_type
        self._effective_chat_id = self._chat_id
        if not self._audience:
            self._person, self._inside = "", True
            self._buffered_bank_id = self._bank_id
            self._read_banks = [self._bank_id]
            return
        self._company = _spoken_name(cfg.get("company_name")) or "the company"
        self._agent_name = _spoken_name(cfg.get("agent_name")) or _titled(self._agent_identity) or "the agent"
        resolved = self._resolve_speaker(cfg)
        self._apply_resolved_speaker(cfg, resolved, initial=True)
        self._public_audiences = self._resolve_public_audiences(cfg) if self._inside else ()
        self._turn_public_audiences.set(self._public_audiences)
        self._turn_public_parent_audience.set(self._public_parent_audience)
        self._session_speaker = self._speaker
        self._buffered_audience, self._buffered_said_to_the_agents = self._shared_with, self._said_to_the_agents
        self._buffered_speaker, self._buffered_bank_id = self._speaker, self._bank_id
        self._buffered_speaker_groups, self._buffered_inside = self._speaker_groups, self._inside
        self._buffered_platform, self._buffered_chat_type = self._effective_platform, self._effective_chat_type
        logger.info(
            "Memory: person=%s inside=%s reads=%s shared_with=%s",
            self._person,
            self._inside,
            ",".join(self._read_banks),
            self._shared_with,
        )

    def _resolve_speaker(
        self,
        cfg: dict,
        *,
        message: str = "",
        author_id: str = "",
        author_name: str = "",
        author_is_bot: bool = False,
    ) -> dict | None:
        resolver = cfg.get("speaker_resolver")
        if not resolver:
            return None
        try:
            module, _, function = str(resolver).partition(":")
            answers = getattr(importlib.import_module(module), function)
            found = answers(
                platform=self._platform,
                user_id=author_id or self._user_id,
                user_name=author_name or (self._user_name if not author_id or author_id == self._user_id else ""),
                chat_id=self._chat_id,
                chat_type=self._chat_type,
                session_id=self._session_id,
                parent_session_id=self._parent_session_id,
                agent_context=self._agent_context,
                message=message,
                author_is_bot=author_is_bot,
                setting=_scoped_setting,
            )
            return found if isinstance(found, dict) else None
        except Exception as exc:
            logger.warning("Memory: speaker_resolver failed, falling back to platform rules: %r", exc)
            return None

    def _apply_resolved_speaker(
        self,
        cfg: dict,
        resolved: dict | None,
        *,
        initial: bool = False,
        author_id: str = "",
        author_name: str = "",
    ) -> None:
        prev_bank = self._bank_id
        active_user_id = author_id or self._user_id
        active_user_name = author_name or (self._user_name if not author_id or author_id == self._user_id else "")
        if resolved is None:
            eff_platform = self._platform
            eff_chat_type = self._chat_type
            eff_chat_id = self._chat_id
            owner = not active_user_id or eff_platform.lower() == OWN_WINDOW
            person = OWNER if owner else f"{eff_platform}-{active_user_id}"
            inside = True if owner else eff_platform.lower() in self._inside_platforms
            speaker = (
                _spoken_name(cfg.get("owner_name")) or "the company's owner"
                if owner
                else _spoken_name(active_user_name) or _spoken_name(active_user_id) or "the person"
            )
            groups: tuple[str, ...] = ()
            roster: tuple[str, ...] = ()
            person_id = ""
            earlier_person_ids: tuple[str, ...] = ()
        else:
            eff_platform = str(resolved.get("platform") or self._platform).strip() or self._platform
            eff_chat_type = (
                str(resolved["chat_type"]).strip()
                if "chat_type" in resolved and resolved["chat_type"] is not None
                else self._chat_type
            )
            eff_chat_id = (
                str(resolved["chat_id"]).strip()
                if "chat_id" in resolved and resolved["chat_id"] is not None
                else self._chat_id
            )
            owner = bool(resolved.get("owner", False))
            inside = bool(resolved.get("inside", owner or eff_platform.lower() in self._inside_platforms))
            raw_person = str(resolved.get("person") or "").strip()
            person = raw_person or (OWNER if owner else f"{eff_platform}-{active_user_id}")
            raw_speaker = _spoken_name(resolved.get("speaker"))
            speaker = raw_speaker or (
                _spoken_name(cfg.get("owner_name")) or "the company's owner"
                if owner
                else _spoken_name(active_user_name) or _spoken_name(active_user_id) or "the person"
            )
            groups = tuple(g for item in (resolved.get("groups") or ()) if (g := _spoken_name(item)))
            roster = tuple(r for item in (resolved.get("roster") or ()) if (r := _spoken_name(item)))
            person_id = str(resolved.get("person_id") or "").strip() if inside else ""
            earlier_person_ids = (
                tuple(
                    dict.fromkeys(
                        cleaned
                        for item in (resolved.get("earlier_person_ids") or ())
                        if (cleaned := str(item or "").strip()) and cleaned != person_id
                    )
                )
                if person_id
                else ()
            )
        self._person = person
        self._owner = owner
        self._person_id = person_id
        self._earlier_person_ids = earlier_person_ids
        self._inside = inside
        self._speaker = speaker
        self._speaker_groups = groups
        self._speaker_roster = roster
        self._effective_platform = eff_platform
        self._effective_chat_type = eff_chat_type
        self._effective_chat_id = eff_chat_id
        self._bank_id = TEAM_BANK if self._inside else _person_bank(self._person)
        if not initial and self._bank_id != prev_bank:
            self._bank_named = False
        self._write_bank_ids = [self._bank_id]
        self._read_banks = [self._bank_id, PUBLIC_BANK]
        if not self._inside:
            self._shared_with, self._said_to_the_agents, self._public_parent_audience = "", False, ""
        elif owner:
            self._public_parent_audience = ""
            if person_id and not self._result_can_go_anywhere():
                self._shared_with, self._said_to_the_agents = f"{PERSON_AUDIENCE}{person_id}", True
            else:
                self._shared_with, self._said_to_the_agents = OWNERS_OWN, False
        else:
            self._shared_with, self._said_to_the_agents, said_to_everyone = self._conversation_audience(
                cfg.get("audience_resolver"),
                platform=eff_platform,
                person=person,
                chat_type=eff_chat_type,
                chat_id=eff_chat_id,
                person_id=person_id,
            )
            self._public_parent_audience = (
                self._shared_with
                if said_to_everyone
                and self._platform.lower() == "huddles"
                and eff_platform.lower() != "huddles"
                and self._chat_id
                else ""
            )

    def _resolve_public_audiences(self, cfg: dict | None = None) -> tuple[str, ...]:
        active_cfg = self._config if cfg is None else cfg
        resolver = (active_cfg or {}).get("public_audiences_resolver")
        if not resolver:
            return ()
        try:
            module, _, function = str(resolver).partition(":")
            answers = getattr(importlib.import_module(module), function)
            raw = answers(setting=_scoped_setting)
        except Exception as exc:
            logger.warning("Memory: public_audiences_resolver failed, failing closed: %r", exc)
            return ()
        if not isinstance(raw, (list, tuple, set, frozenset)):
            return ()
        valid: list[str] = []
        for item in raw:
            if not isinstance(item, str):
                continue
            tag = item.strip()
            if (
                not tag.startswith(AUDIENCE)
                or tag in (EVERYONE_INSIDE, OWNERS_OWN)
                or tag.startswith(PERSON_AUDIENCE)
            ):
                continue
            valid.append(tag)
        return tuple(dict.fromkeys(valid))

    def _conversation_audience(
        self,
        resolver: object,
        *,
        platform: str | None = None,
        person: str | None = None,
        chat_type: str | None = None,
        chat_id: str | None = None,
        person_id: str | None = None,
    ) -> tuple[str, bool, bool]:
        """The conversation's audience, whether it is said to the agents, and whether the resolver
        answered that everyone in the company can read it. ``audience:person:<id>`` when a verified
        single-person conversation resolves to a canonical company person, else the conversation's
        own audience (open channels stay tagged with their conversation so closing a channel revokes
        non-member recall immediately via ``public_audiences_resolver``)."""
        plat = (platform or self._effective_platform or self._platform).lower()
        ct = self._effective_chat_type if chat_type is None else chat_type
        cid = self._effective_chat_id if chat_id is None else chat_id
        pid = self._person_id if person_id is None else person_id
        own = f"{AUDIENCE}{plat}:{cid or person or self._user_id}"
        personal = f"{PERSON_AUDIENCE}{pid}" if pid else own
        if plat not in self._inside_platforms:
            return (personal, True, False) if ct == "dm" else (own, False, False)
        if not resolver or not cid:
            return own, False, False
        try:
            module, _, function = str(resolver).partition(":")
            answers = getattr(importlib.import_module(module), function)
            said_to = answers(platform=plat, chat_id=cid, setting=_scoped_setting)
        except Exception as exc:
            logger.warning("Memory: the audience of %s could not be read, so it stays its own: %r", own, exc)
            return own, False, False
        if said_to == SAID_TO_THE_AGENTS:
            return personal, True, False
        return own, False, said_to == SAID_TO_EVERYONE

    def on_turn_start(self, turn_number: int, message: str, **kwargs) -> None:
        """A member can open or close a channel, bring a colleague into a chat kept with the
        agents, or a different colleague can speak, while the session lasts. So speaker and
        audience are read again on every turn and bound to the turn: the memory manager saves a
        turn on its background worker, possibly after the next turn started, under the context
        the turn ran in."""
        if getattr(self, "_audience", False):
            author_is_bot = bool(kwargs.get("author_is_bot"))
            author_id = str(kwargs.get("author_id") or "").strip()
            author_name = str(kwargs.get("author_name") or "").strip()
            if self._config.get("speaker_resolver"):
                prev_shared = self._shared_with
                resolved = self._resolve_speaker(
                    self._config,
                    message=message,
                    author_id=author_id,
                    author_name=author_name,
                    author_is_bot=author_is_bot,
                )
                if author_is_bot and resolved is None:
                    plat = self._platform
                    plat_lower = plat.lower()
                    owner = plat_lower == OWN_WINDOW
                    inside = owner or plat_lower in self._inside_platforms
                    resolved = {
                        "inside": inside,
                        "owner": owner,
                        "person": f"{plat}-{author_id or self._chat_id or 'bot'}",
                        "speaker": _spoken_name(author_name) or "an agent",
                        "groups": (),
                        "platform": plat,
                        "chat_type": self._chat_type,
                        "chat_id": self._chat_id,
                    }
                self._apply_resolved_speaker(self._config, resolved, author_id=author_id, author_name=author_name)
                self._public_audiences = self._resolve_public_audiences(self._config) if self._inside else ()
                if self._shared_with != prev_shared:
                    logger.info("Memory: %s is now shared with %s", prev_shared, self._shared_with)
                self._turn_audience.set(self._shared_with)
                self._turn_said_to_the_agents.set(self._said_to_the_agents)
                self._turn_owner.set(self._owner)
                self._turn_earlier_person_ids.set(self._earlier_person_ids)
                self._turn_public_audiences.set(self._public_audiences)
                self._turn_public_parent_audience.set(self._public_parent_audience)
                self._turn_speaker.set(self._speaker)
                self._turn_speaker_groups.set(self._speaker_groups)
                self._turn_speaker_roster.set(self._speaker_roster)
                self._turn_inside.set(self._inside)
                self._turn_bank_id.set(self._bank_id)
                self._turn_platform.set(self._effective_platform)
                self._turn_chat_type.set(self._effective_chat_type)
            elif self._shared_with == OWNERS_OWN:
                self._public_parent_audience = ""
                self._public_audiences = self._resolve_public_audiences(self._config) if self._inside else ()
                self._turn_public_audiences.set(self._public_audiences)
                self._turn_public_parent_audience.set("")
            elif self._shared_with != "":
                now, self._said_to_the_agents, said_to_everyone = self._conversation_audience(
                    self._config.get("audience_resolver")
                )
                self._public_parent_audience = (
                    now
                    if said_to_everyone
                    and self._platform.lower() == "huddles"
                    and (self._effective_platform or self._platform).lower() != "huddles"
                    and self._chat_id
                    else ""
                )
                self._public_audiences = self._resolve_public_audiences(self._config) if self._inside else ()
                self._turn_audience.set(now)
                self._turn_said_to_the_agents.set(self._said_to_the_agents)
                self._turn_owner.set(self._owner)
                self._turn_earlier_person_ids.set(self._earlier_person_ids)
                self._turn_public_audiences.set(self._public_audiences)
                self._turn_public_parent_audience.set(self._public_parent_audience)
                if now != self._shared_with:
                    logger.info("Memory: %s is now shared with %s", self._shared_with, now)
                    self._shared_with = now
        self._start_session_turn(message)

    def _effective_read_audience(self, audience: str, public: tuple[str, ...]) -> str:
        public_parent = self._turn_public_parent_audience.get(self._public_parent_audience)
        if public_parent and audience == public_parent and audience not in public and self._chat_id:
            return f"{AUDIENCE}{self._platform.lower()}:{self._chat_id}"
        return audience

    def _recall_audiences(
        self,
        bank: str,
        audience: str,
        *,
        public_audiences: tuple[str, ...] | None = None,
    ) -> list[dict] | None:
        if bank != TEAM_BANK or not getattr(self, "_audience", False):
            return None
        if not audience:
            return [{"tags": [f"{AUDIENCE}__none__"], "match": "any_strict"}]
        public = (
            self._turn_public_audiences.get(self._public_audiences)
            if public_audiences is None
            else public_audiences
        )
        audience = self._effective_read_audience(audience, public)
        everyone = {"tags": list(dict.fromkeys([EVERYONE_INSIDE, *public])), "match": "any_strict"}
        if self._result_can_go_anywhere():
            return [everyone]
        tags: list[str] = [EVERYONE_INSIDE, *public, audience]
        if audience.startswith(PERSON_AUDIENCE):
            earlier = self._turn_earlier_person_ids.get(self._earlier_person_ids)
            tags.extend(f"{PERSON_AUDIENCE}{old_id}" for old_id in earlier if old_id)
            if self._turn_owner.get(self._owner):
                tags.append(OWNERS_OWN)
        return [{"tags": list(dict.fromkeys(tags)), "match": "any_strict"}]

    def _result_can_go_anywhere(self) -> bool:
        return getattr(self, "_agent_context", "primary") == "cron"

    def _observation_scopes_of(self, audience: str) -> Any:
        if not audience:
            return "shared"
        return [[audience], [EVERYONE_INSIDE]] if self._teaches_the_company(audience) else [[audience]]

    def _teaches_the_company(self, audience: str) -> bool:
        said_to_the_agents = self._turn_said_to_the_agents.get(self._said_to_the_agents)
        return audience == OWNERS_OWN or (audience not in ("", EVERYONE_INSIDE) and said_to_the_agents)

    def _bank_label(self, bank: str) -> str:
        return _BANK_LABELS.get(bank) or ("this person's own memory" if bank == self._bank_id else f"the memory {bank}")

    def _name_outside_bank(self) -> None:
        """An outside person's bank carries their display name, so inside people can find it."""
        name = self._user_name or (self._speaker if self._speaker not in ("", "the person") else "")
        if not getattr(self, "_audience", False) or self._bank_named or self._inside or not name:
            return
        self._bank_named = True
        with contextlib.suppress(Exception):
            self._run_hindsight_operation(lambda c: c.acreate_bank(self._bank_id, name=name))

    def _outside_banks_named(self, name: str) -> list:
        """Outside people's banks whose display name contains *name*."""
        import urllib.parse
        import urllib.request

        banks: list = []
        while True:
            query = urllib.parse.urlencode({"q": name, "limit": _BANKS_PER_PAGE, "offset": len(banks)})
            request = urllib.request.Request(f"{self._api_url.rstrip('/')}/v1/default/banks?{query}")
            if self._api_key:
                request.add_header("Authorization", f"Bearer {self._api_key}")
            with urllib.request.urlopen(request, timeout=self._timeout) as resp:
                listed = json.load(resp)
            page = listed.get("banks", [])
            banks.extend(page)
            if not page or len(banks) >= int(listed.get("total", 0)):
                break
        inside = (_person_bank(OWNER), *(f"person-{p}-" for p in self._inside_platforms))
        wanted = name.casefold()
        return [
            b["bank_id"]
            for b in banks
            if b.get("bank_id", "").startswith("person-")
            and not b["bank_id"].startswith(inside)
            and wanted in (b.get("name") or "").casefold()
        ]

    def _apply_connection_settings(self, cfg: dict) -> None:
        """Endpoint, bank and mode selectors from *cfg* (env fallbacks where documented)."""
        self._api_key = _cloud_api_key(cfg)
        self._api_url = _configured_api_url(cfg, self._mode)

        banks = cfg_get(cfg, "banks", "hermes", default={})
        self._bank_id_template = cfg.get("bank_id_template", "") or ""
        # The static bank: the template's fallback and the mirror target, from one place.
        # A non-empty HINDSIGHT_BANK_ID wins over config.json's bank, as documented (#5171); without
        # config.json, _load_config already builds the bank from it.
        # A chats entry's bank_id is this chat's bank: it beats HINDSIGHT_BANK_ID and repository config.
        chat_bank = self._chat_route.chat_bank_id
        self._static_bank_id = (
            chat_bank or get_secret("HINDSIGHT_BANK_ID", "") or cfg.get("bank_id") or banks.get("bankId") or "hermes"
        )
        # Precedence: chats entry bank_id → closest .hindsight/config.toml in a trusted repository →
        # template → static bank_id.
        # The repository is only looked up when something needs it, and only once.
        trusted_dirs = _normalize_string_list(cfg.get("trusted_project_dirs"))
        # {project} may also appear in a tag setting, which is filled from self._project too.
        tag_settings = [cfg.get(key) for key in ("recall_tags", "recall_exclude_tags", "reflect_tags", "retain_tags")]
        tag_settings.append(_scoped_setting("HINDSIGHT_RETAIN_TAGS", ""))
        uses_project = "project" in _template_fields(self._bank_id_template) or any(
            "project" in _template_fields(tag) for value in tag_settings for tag in _normalize_string_list(value)
        )
        root, cwd_bank, self._project = None, None, ""
        self._cwd_from_session = False
        if not self._cwd and (trusted_dirs or uses_project):
            self._cwd = _hermes_session_cwd(self._session_id)
            self._cwd_from_session = bool(self._cwd)
        if self._cwd and (trusted_dirs or uses_project):
            try:
                root = _repository_root(self._cwd)
            except Exception as exc:
                logger.warning("hindsight: repository lookup for %s failed: %r", self._cwd, exc)
        if root is not None and trusted_dirs:
            cwd_bank = _discover_cwd_bank_id(self._cwd, root, trusted_dirs)
        if root is not None and uses_project:
            try:
                self._project = _project_name(root)
            except Exception as exc:
                logger.warning("hindsight: cannot name the project at %s: %r — {project} is empty", root, exc)
        if chat_bank and not self._bank_id_template:
            self._bank_id, self._bank_source = chat_bank, f"chats[{self._chat_route.matched!r}]"
        elif cwd_bank:
            self._bank_id, self._bank_source = cwd_bank, "repository config"
        else:
            self._bank_id = self._resolve_template_bank()
            self._bank_source = "template" if self._bank_id_template else "bank_id"
        # Multi-bank write/recall (optional, default off): the deduped ordered
        # set used for write fan-out and prioritized recall merge.
        self._mirror_to_own_bank = bool(cfg.get("mirror_to_own_bank", False))
        self._additional_bank_ids = _normalize_string_list(cfg.get("additional_banks"))
        self._write_bank_ids = self._build_write_bank_ids()
        # Recall-only banks (optional, default off): searched after the write
        # set, never written. ``recallAdditionalBanks`` is the name the
        # claude-code and omo integrations use for the same setting.
        self._recall_additional_bank_ids = _normalize_string_list(
            cfg.get("recall_additional_banks") or cfg.get("recallAdditionalBanks")
        )
        budget = cfg.get("recall_budget") or cfg.get("budget") or banks.get("budget", "mid")
        self._budget = budget if budget in _VALID_BUDGETS else "mid"
        # Reflect runs an agentic loop per budget step, so the recall budget that suits search can
        # push reflect past the server's timeout on a big bank (#6246). Unset follows recall_budget,
        # which is what reflect used before this setting existed.
        reflect_budget = cfg.get("reflect_budget")
        self._reflect_budget = reflect_budget if reflect_budget in _VALID_BUDGETS else self._budget
        memory_mode = cfg.get("memory_mode", "hybrid")
        self._memory_mode = memory_mode if memory_mode in _SYSTEM_PROMPT_TAILS else "hybrid"
        prefetch_method = cfg.get("recall_prefetch_method") or cfg.get("prefetch_method", "recall")
        self._prefetch_method = prefetch_method if prefetch_method in {"recall", "reflect"} else "recall"

    def _apply_retain_settings(self, cfg: dict) -> None:
        def _cfg_or_env(key: str, env_var: str, default: str = "") -> Any:
            # The env half is the same per-profile value ``_load_config`` resolves through the scope;
            # a raw read here handed a multiplexed secondary the DEFAULT profile's retain shaping back.
            return cfg.get(key) or _scoped_setting(env_var, default)

        self._retain_tags = self._tag_setting(_cfg_or_env("retain_tags", "HINDSIGHT_RETAIN_TAGS"))
        self._tags = self._retain_tags or None
        self._observation_scopes = _normalize_observation_scopes(
            _cfg_or_env("observation_scopes", "HINDSIGHT_RETAIN_OBSERVATION_SCOPES", _DEFAULT_OBSERVATION_SCOPES)
        )
        self._retain_source = str(
            _cfg_or_env("retain_source", "HINDSIGHT_RETAIN_SOURCE", _DEFAULT_RETAIN_SOURCE)
        ).strip()
        self._retain_strategy = str(
            _cfg_or_env("retain_strategy", "HINDSIGHT_RETAIN_STRATEGY", _DEFAULT_RETAIN_STRATEGY)
        ).strip()
        self._retain_user_prefix = (
            str(_cfg_or_env("retain_user_prefix", "HINDSIGHT_RETAIN_USER_PREFIX", "User")).strip() or "User"
        )
        self._retain_assistant_prefix = (
            str(_cfg_or_env("retain_assistant_prefix", "HINDSIGHT_RETAIN_ASSISTANT_PREFIX", "Assistant")).strip()
            or "Assistant"
        )
        self._apply_retain_policy(cfg)

    def _apply_retain_policy(self, cfg: dict) -> None:
        """Pure-config retain knobs (no env/secret reads; ``{}`` yields the defaults)."""
        # Hermes' provider contract: skip automatic writes for non-primary runs (#5555). retain_cron and
        # retain_kanban opt those runs back in; sub-agents report to a parent that retains its own turns.
        context = getattr(self, "_agent_context", "primary")
        retain_kanban = bool(cfg.get("retain_kanban", False))
        skip = (
            context == "subagent"
            or (context == "kanban" and not retain_kanban)
            or (context == "cron" and not cfg.get("retain_cron", False))
        )
        self._auto_retain = bool(cfg.get("auto_retain", True)) and not skip
        # A kanban worker shares its profile's bank to READ it. Skipping auto-retain alone still let the
        # retain tool and the built-in memory mirror write task chatter into it, mostly duplicate reports
        # the parent already retains (#6124). Unless retain_kanban opts it in (#6419), it writes nothing.
        self._writes_disabled = context == "kanban" and not retain_kanban
        # A curated bank may not want MEMORY.md/USER.md notes copied in, in any context (#6725).
        self._mirror_builtin_memory = bool(cfg.get("mirror_builtin_memory", True))
        self._retain_every_n_turns = max(1, _parse_int_setting(cfg.get("retain_every_n_turns"), 1))
        self._retain_context = cfg.get("retain_context", _RETAIN_CONTEXT_DEFAULT)
        self._retain_async = cfg.get("retain_async", True)
        # On by default so the user SEES memory working whether or not the model
        # mentions it; off switch for customer-facing agents (recall_indicator too).
        self._retain_indicator = bool(cfg.get("retain_indicator", True))
        # The next turn's warm prefetch could read BEFORE an async retain is
        # recall-visible; when True it first waits (bounded, off the reply path)
        # for the queue to drain AND the server-side op(s) to complete.
        self._prefetch_waits_for_retain = cfg.get("prefetch_waits_for_retain", True)
        self._prefetch_retain_drain_timeout = _parse_float_setting(cfg.get("prefetch_retain_drain_timeout"), 10.0)
        # Sessions API: the conversation streams into a Hindsight session, which saves the turns several
        # at a time instead of one retain per turn: ~80% fewer extraction + consolidation tokens on a
        # 20-turn chat at a 6 s pace, measured 2026-12-17. On by default; a server that answers 404
        # (sessions off, or too old) makes the link unsupported and every turn is retained per turn.
        self._sessions_api = bool(cfg.get("sessions_api", True))
        # The session's checks and thoughts: off, the session only saves the turns, and the prompt and
        # tool calls are no longer sent mid-turn (only a check reads them before the turn ends).
        self._thoughts = bool(cfg.get("thoughts", False))
        # Tool output (command output, file contents) goes to the server only when the user turns this
        # on. The sessions API sends whole turns, and before it no tool output ever left the machine.
        self._retain_tool_outputs = bool(cfg.get("retain_tool_outputs", False))

    def _apply_recall_settings(self, cfg: dict) -> None:
        """Recall knobs are pure config too (``{}`` yields the defaults)."""
        # Documented as comma-separated; the client wants a list (a raw string is a 422).
        self._recall_tags = self._tag_setting(cfg.get("recall_tags")) or None
        self._recall_tags_match = cfg.get("recall_tags_match", "any")
        self._recall_exclude_tags = self._tag_setting(cfg.get("recall_exclude_tags")) or None
        # Reflect's own scope, opt-in: reflect searched the whole bank before recall_tags existed,
        # so inheriting them would quietly narrow it for every install that sets them (#5170).
        self._reflect_tags = self._tag_setting(cfg.get("reflect_tags")) or None
        self._reflect_tags_match = cfg.get("reflect_tags_match", "any")
        # A cron prompt opens with Hermes' fixed ~1.1k-char cron notice, so the first
        # recall_max_input_chars of every cron query were that notice, not the job: each fire injected
        # ~4k tokens of unrelated memories (#6145). recall_cron opts back in; the tools still work.
        cron_skip = getattr(self, "_agent_context", "primary") == "cron" and not cfg.get("recall_cron", False)
        self._auto_recall = cfg.get("auto_recall", True) and not cron_skip
        self._recall_sync = bool(cfg.get("recall_sync", False))
        self._recall_max_tokens = _parse_int_setting(cfg.get("recall_max_tokens"), 4096)
        self._recall_split_tokens = cfg.get("recall_max_tokens_mode") == "split"
        self._recall_max_input_chars = _parse_int_setting(cfg.get("recall_max_input_chars"), 800)
        self._recall_query_strip_patterns = _compile_line_patterns(cfg.get("recall_query_strip_patterns"))
        self._retain_strip_patterns = _compile_line_patterns(cfg.get("retain_strip_patterns"))
        # A page or a mental model is written from the whole bank, every audience's memories together,
        # while an inside conversation reads only what its audience may: with inside_platforms set,
        # neither reaches the agent.
        whole_bank = not getattr(self, "_audience", False)
        self._session_context_refs = _parse_session_context(cfg.get("session_context")) if whole_bank else []
        self._page_tools = whole_bank and bool(cfg.get("page_tools", True))
        # Off by default: each page costs model calls on every refresh, so an agent that creates pages
        # on its own initiative runs up the user's bill.
        self._page_create_tool = whole_bank and bool(cfg.get("page_create_tool", False))
        self._session_context_block: str | None = None  # read once, on the first system prompt
        # None -> every type, Hindsight's own recall default, with prefer_observations so an
        # observation replaces the raw facts it consolidated: a fact is recallable from its
        # retain on, whether or not its consolidation ever succeeds; a comma-separated string
        # is accepted for parity with recall_tags; an explicit list narrows the filter.
        configured_types = cfg.get("recall_types")
        if isinstance(configured_types, str):
            self._recall_types = [t.strip() for t in configured_types.split(",") if t.strip()]
        else:
            self._recall_types = list([] if configured_types is None else configured_types) or list(_RECALL_TYPES)
        self._recall_min_scores = _normalize_min_scores(cfg.get("recall_min_scores"))
        self._recall_prompt_preamble = cfg.get("recall_prompt_preamble", "")
        self._recall_indicator = bool(cfg.get("recall_indicator", True))

    def _start_embedded_daemon(self) -> None:
        """Start the embedded daemon on a background thread (Rich output -> log file)."""
        # PostgreSQL's initdb refuses root; without this guard the start thread
        # retries forever, reloading embedding models (~958MB RAM, ~33% CPU)
        # with no user-visible error.
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            msg = (
                "Hindsight local_embedded mode cannot run as root "
                "(PostgreSQL initdb refuses root). Skipping the embedded "
                "memory daemon. Run Hermes as a non-root user, or switch "
                "to cloud / local_external mode via 'hermes memory setup'."
            )
            logger.warning(msg)
            # Surface to the terminal too — a daemon that never starts would otherwise fail silently and
            # the user would only see Hermes get sluggish (issue #13125). This is an automatic
            # startup diagnostic: it goes through the agent's gated warning sink when wired,
            # otherwise through the shared render boundary; the log line above never does.
            with contextlib.suppress(Exception):
                if self._warning_callback is not None:
                    self._warning_callback(msg)
                else:
                    from gateway.warning_notifications import render_notification

                    render_notification(
                        lambda: print(f"  ⚠ {msg}", file=sys.stderr, flush=True),
                        platform=self._platform,
                    )
            self._mode = "disabled"
            return
        spawn_context_thread(self._daemon_start_worker, name="hindsight-daemon-start").start()

    def _daemon_start_worker(self) -> None:
        import traceback

        log_path = get_hermes_home() / "logs" / "hindsight-embed.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)

        def _log(text: str) -> None:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(text)

        try:
            # Rich console -> our log file (redirecting global fds would capture other threads).
            import hindsight_embed.daemon_embed_manager as dem
            from rich.console import Console

            dem.console = Console(file=open(log_path, "a", encoding="utf-8"), force_terminal=False)

            profile = self._config.get("profile", "hermes")
            # Profile .env out of sync with config -> rewrite and restart a running daemon.
            # Fail-closed on key material: when this process holds no key (no secret
            # scope on this thread) but the file does, a rewrite would destroy the
            # only key copy the daemon subprocess can read. Skip the write AND the
            # stop: restarting the daemon now would boot it keyless, which is the
            # exact outage this guards against. _get_client() below sends the daemon
            # whatever key WAS available (config, secret scope, or the file itself).
            if _profile_env_drifted(self._config):
                if _may_rewrite_profile_env(self._config):
                    _materialize_embedded_profile_env(self._config)
                    if _daemon_is_running(profile):
                        _log("\n=== Config changed, restarting daemon ===\n")
                        _stop_daemon(profile)
                else:
                    logger.warning(
                        "Hindsight profile env for %r holds an LLM API key this process cannot see "
                        "(no secret scope); leaving the file untouched so the daemon keeps its key.",
                        profile,
                    )
                    _log("\n=== Profile env has a key this process cannot see; left untouched ===\n")
            # Builds the client, which starts (or reuses) the daemon. This runs AFTER the
            # profile-env reconciliation above on purpose: the daemon reads that file at boot,
            # so starting first would pin the stale values for the life of the process.
            self._get_client()
            _log("\n=== Daemon started successfully ===\n")
        except Exception as e:
            _log(f"\n=== Daemon startup failed: {e} ===\n" + traceback.format_exc())

    def system_prompt_block(self) -> str:
        mode = self._memory_mode if self._memory_mode in _SYSTEM_PROMPT_TAILS else "hybrid"
        label = "" if mode == "hybrid" else f" ({mode} mode)"
        # With auto_recall off nothing is injected, so hybrid must not promise injected context.
        tail = (
            _TOOL_GUIDANCE + _RETAIN_GUIDANCE
            if mode == "hybrid" and not self._auto_recall
            else _SYSTEM_PROMPT_TAILS[mode]
        )
        if mode != "context" and self._page_tools:
            tail += _PAGE_GUIDANCE
        if self._writes_disabled:  # the retain tool is not offered to a read-only kanban worker
            tail = tail.replace(_RETAIN_GUIDANCE, "")
        block = f"# Nadia long-term memory\nActive{label}.\n{tail}{self._audience_rule()}"
        if self._session_context_block is None:
            self._session_context_block = self._load_session_context()
        return f"{block}\n\n{self._session_context_block}" if self._session_context_block else block

    def _load_session_context(self) -> str:
        """The configured mental models and pages, in order, read once per session (#5285).

        Read once and kept, so the system prompt stays byte-identical for the whole session and
        prompt caching keeps working; a refreshed model shows up in the next session. Each read is
        a stored-document read (no LLM call), bounded to a few seconds; one that fails is skipped
        with a warning. In local_embedded mode a daemon that is not up yet is not started for this:
        the session goes without and the next one picks it up."""
        if not self._session_context_refs:
            return ""
        if self._mode == "local_embedded" and not _daemon_is_running(self._config.get("profile", "hermes")):
            logger.info("Hindsight session_context skipped: the local daemon is not running yet")
            return ""
        sections = []
        for entry in self._session_context_refs:
            try:
                client = self._get_client()
                if entry.kind == "page":
                    get_page = _pages_method(client, "aget_page", "aget_knowledge_page")
                    doc = _run_sync(get_page(bank_id=self._bank_id, page_id=entry.ref), _SESSION_CONTEXT_TIMEOUT)
                    content = getattr(doc, "body", None)
                else:
                    doc = _run_sync(
                        client.aget_mental_model(bank_id=self._bank_id, mental_model_id=entry.ref, detail="content"),
                        _SESSION_CONTEXT_TIMEOUT,
                    )
                    content = getattr(doc, "content", None)
            except Exception as exc:
                logger.warning("Hindsight session_context: could not read %s %s: %s", entry.kind, entry.ref, exc)
                continue
            if not (content or "").strip():
                logger.warning("Hindsight session_context: %s %s has no content yet", entry.kind, entry.ref)
                continue
            name = getattr(doc, "name", None) or entry.ref
            sections.append(f"## {name}\n{content.strip()}")
        if not sections:
            return ""
        return "# Background from Nadia long-term memory\nRead at session start.\n\n" + "\n\n".join(sections)

    def _audience_rule(self) -> str:
        """What the agent tells someone who asks about another audience, in this conversation's words."""
        if not getattr(self, "_audience", False) or not getattr(self, "_shared_with", ""):
            return ""
        continuity = (
            " Earlier memory lookups are not kept in the conversation history, so if a fresh search does not "
            "return a source for something you already answered earlier in this conversation, say that you "
            "cannot check or share it from what is available here now without claiming your earlier answer "
            "was unfounded. Never state as a fact that something is not stored or does not exist; only say "
            "that nothing available in this conversation mentions it."
        )
        if self._owner or self._shared_with == OWNERS_OWN:
            if self._result_can_go_anywhere():
                return ""
            if self._shared_with.startswith(PERSON_AUDIENCE):
                return (
                    f"\n\n# What you can use from memory\nYou use what everyone at {self._company} can read, what "
                    "this person told you in their own chats, and what was said on this computer. When asked about "
                    "something nothing here tells you, answer that it may have been said in a private channel or in "
                    "another colleague's direct message, which you cannot use here, and that Settings › Memory lists "
                    f"every memory.{continuity}"
                )
            return (
                f"\n\n# What you can use from memory\nYou use what everyone at {self._company} can read and what was "
                "said to you on this computer. When asked about something nothing here tells you, answer that it may "
                "have been said in a private channel or in a colleague's direct message, which you cannot use here, "
                f"and that Settings › Memory lists every memory.{continuity}"
            )
        if self._shared_with.startswith(PERSON_AUDIENCE):
            return (
                f"\n\n# What you can use from memory\nYou are in a one-to-one conversation with this person, and you "
                f"use what everyone at {self._company} can read and what this person taught any agent in their own "
                "one-to-one chats. When asked about something nothing here tells you, answer that nothing here says "
                "anything about it and that it may have been said in a private channel or in another colleague's "
                f"direct message, which you cannot use here.{continuity}"
                + (
                    " What you learn here about the work also reaches the company's other agents; a person's private "
                    "matters, and what they ask you to keep between you, stay here."
                    if self._said_to_the_agents
                    else ""
                )
            )
        name = _spoken_name(self._chat_name)
        direct = self._chat_type == "dm"
        where = "this direct message" if direct else f"#{name}" if name else "this conversation"
        return (
            f"\n\n# Who can read this conversation\nEveryone in {where} can read this conversation, and you use only "
            f"what all of them can read. When asked about something nothing here tells you, answer that you can only "
            f"use what everyone in {where} can read and that nothing here says anything about it. Never suggest that "
            f"it was said somewhere else.{continuity}"
            + (
                " What you learn here about the work also reaches the company's other agents; a person's private "
                "matters, and what they ask you to keep between you, stay here."
                if self._said_to_the_agents
                else ""
            )
        )

    # -- recall ------------------------------------------------------------------

    def _recall_disabled(self) -> bool:
        """Guards shared by the async and synchronous recall paths."""
        why = (
            "tools-only mode"
            if self._memory_mode == "tools"
            else "auto_recall disabled"
            if not self._auto_recall
            else "shutting down"
            if self._shutting_down.is_set()
            else None
        )
        if why:
            logger.debug("Prefetch: skipped (%s)", why)
        return why is not None

    def _recall(
        self,
        query: str,
        banks: list | None = None,
        *,
        audience: str | None = None,
        public_audiences: tuple[str, ...] | None = None,
        timeout: float | None = None,
    ) -> list:
        """Semantic recall across the write set (primary bank first, then
        mirrors/additional banks), then any recall-only banks. A result whose text an
        earlier bank already returned is dropped.

        All banks are queried concurrently, each with the configured budget and
        ``recall_max_tokens`` (an even share of it when ``recall_max_tokens_mode``
        is ``split``). A primary-bank failure raises, exactly as the single-bank
        recall does; a failing extra bank is skipped with a warning and cooled down, unless
        only its connection dropped.
        Single-bank configs query exactly ``_bank_id``. With ``inside_platforms`` set, the
        banks are the person's read banks (or the *banks* a lookup names), and the results
        are ordered by their final score across banks. *audience* is the conversation's audience
        the recall is for, by default the latest turn's. *timeout* caps the whole call
        (default: the configured ``timeout``).
        """
        timeout = timeout or float(self._timeout or _DEFAULT_TIMEOUT)
        audience = self._shared_with if audience is None else audience
        bank_ids = [
            bank_id
            for i, bank_id in enumerate(
                banks or (self._read_banks if getattr(self, "_audience", False) else self._build_recall_bank_ids())
            )
            if i == 0 or self._extra_bank_available("recall", bank_id)
        ]
        max_tokens = self._recall_max_tokens
        # Split over the banks actually queried: an extra bank paused after failures takes no
        # share. Each bank keeps at least one token so a tiny budget still asks every bank (#5426).
        if self._recall_split_tokens:
            max_tokens = max(1, max_tokens // len(bank_ids))
        kwargs: dict = {
            "query": query,
            "budget": self._budget,
            "max_tokens": max_tokens,
            "query_timestamp": _event_timestamp(),
        }
        if self._recall_exclude_tags:
            # The server takes tags or tag_groups, not both, and ANDs top-level groups: the include
            # filter moves into the groups. any_strict in the NOT skips only memories that carry an
            # excluded tag, so untagged history stays recallable (#5375).
            groups: list = [{"not": {"tags": self._recall_exclude_tags, "match": "any_strict"}}]
            if self._recall_tags:
                groups.insert(0, {"tags": self._recall_tags, "match": self._recall_tags_match})
            kwargs["tag_groups"] = groups
        elif self._recall_tags:
            kwargs.update(tags=self._recall_tags, tags_match=self._recall_tags_match)
        if self._recall_types:
            kwargs["types"] = self._recall_types
            kwargs["prefer_observations"] = "observation" in self._recall_types and len(self._recall_types) > 1
        if self._recall_min_scores:
            kwargs["min_scores"] = self._recall_min_scores

        def _in(bank_id: str) -> dict:
            readable = self._recall_audiences(bank_id, audience, public_audiences=public_audiences)
            if not readable:
                return kwargs
            # The audience replaces the include filter; the server refuses tags beside tag_groups.
            excluded = [group for group in kwargs.get("tag_groups", []) if "not" in group]
            return {
                **{k: v for k, v in kwargs.items() if k not in ("tags", "tags_match")},
                "tag_groups": [*readable, *excluded],
            }

        per_bank_kwargs = {bank_id: _in(bank_id) for bank_id in bank_ids}

        async def _recall_all(client):
            extra_timeout = timeout * _EXTRA_BANK_TIMEOUT_SHARE
            primary = asyncio.ensure_future(client.arecall(bank_id=bank_ids[0], **per_bank_kwargs[bank_ids[0]]))
            extras = [
                asyncio.ensure_future(
                    asyncio.wait_for(client.arecall(bank_id=bank_id, **per_bank_kwargs[bank_id]), extra_timeout)
                )
                for bank_id in bank_ids[1:]
            ]
            try:
                # Raising keeps the primary's single-bank contract and lets
                # _run_hindsight_operation retry a stale embedded daemon.
                first = await primary
            except BaseException as exc:
                if not _bank_not_written_yet(exc):
                    for task in extras:
                        task.cancel()
                    raise
                first = exc  # nothing retained to the primary yet; the extra banks still answer
            return [first, *await asyncio.gather(*extras, return_exceptions=True)]

        results, seen = [], set()
        for bank_id, resp in zip(bank_ids, self._run_hindsight_operation(_recall_all, timeout=timeout)):
            is_extra = bank_id != bank_ids[0]
            if isinstance(resp, BaseException):
                # A bank nothing was retained to answers 404: it has nothing to find, it is not down.
                # A dropped pooled connection is the connection, not the bank: every bank sharing
                # it fails at once, and cooling each down for 300s took recall offline (#6928).
                if _STALE_KEEPALIVE_MARKER in str(resp).lower():
                    logger.info("Hindsight recall: bank %s skipped this turn: %r", bank_id, resp)
                elif not _bank_not_written_yet(resp):
                    self._log_bank_failure("recall", bank_id, resp)
                elif is_extra:
                    self._mark_bank_ok("recall", bank_id)
                continue
            if is_extra:
                self._mark_bank_ok("recall", bank_id)
            bank_results = resp.results or []
            if self._recall_min_scores:
                bank_results = _filter_by_min_scores(bank_results, self._recall_min_scores)
            if getattr(self, "_audience", False):
                for item in bank_results:
                    raw_text = getattr(item, "text", None)
                    key = " ".join(raw_text.split()) if isinstance(raw_text, str) else None
                    if key and key in seen:
                        continue
                    if key:
                        seen.add(key)
                    results.append(item)
            else:
                # Drop only what an earlier bank already returned; one bank's own answer passes
                # through untouched, so a single-bank recall is exactly the server's response.
                kept = [r for r in bank_results if getattr(r, "text", None) not in seen]
                results.extend(kept)
                seen.update(text for r in kept if (text := getattr(r, "text", None)))
        if getattr(self, "_audience", False) and len(bank_ids) > 1:
            results.sort(key=lambda r: getattr(getattr(r, "scores", None), "final", 0) or 0, reverse=True)
        return results

    def _reflect(
        self,
        query: str,
        *,
        banks: list | None = None,
        audience: str | None = None,
        public_audiences: tuple[str, ...] | None = None,
    ) -> str | None:
        audience = self._shared_with if audience is None else audience
        # Without inside_platforms the bank is _bank_id, which a {session} template moves on a session switch.
        banks = banks or (self._read_banks if getattr(self, "_audience", False) else [self._bank_id])
        answers = []
        for bank in banks:
            kwargs: Dict[str, Any] = {"bank_id": bank, "query": query, "budget": self._reflect_budget}
            if self._reflect_tags:
                kwargs.update(tags=self._reflect_tags, tags_match=self._reflect_tags_match)
            if readable := self._recall_audiences(bank, audience, public_audiences=public_audiences):
                kwargs.pop("tags", None)
                kwargs.pop("tags_match", None)
                kwargs["tag_groups"] = readable
            if getattr(self, "_audience", False):
                kwargs["exclude_mental_models"] = True
            try:
                resp = self._run_hindsight_operation(lambda client, kwargs=kwargs: client.areflect(**kwargs))
            except Exception as exc:
                if _bank_not_written_yet(exc):
                    continue
                raise
            if resp.text:
                answers.append((bank, resp.text))
        if len(banks) == 1:
            return answers[0][1] if answers else None
        return "\n\n".join(f"From {self._bank_label(bank)}:\n{text}" for bank, text in answers) or None

    def _do_recall(
        self,
        query: str,
        *,
        banks: list | None = None,
        audience: str | None = None,
        public_audiences: tuple[str, ...] | None = None,
    ) -> tuple[str, int]:
        """One recall/reflect for *query* (background prefetch and ``recall_sync`` paths)
        -> (text, memory count); the count is 0 for reflect (synthesis) and on error, where the text
        is ``_RECALL_FAILED_NOTE``."""
        # Boilerplate lines (a provenance header on every message) go first, or they fill the
        # recall_max_input_chars window and recall finds nothing (#5639).
        query = _strip_query_lines(query, self._recall_query_strip_patterns)
        if self._recall_max_input_chars:
            query = query[: self._recall_max_input_chars]
        try:
            if self._prefetch_method == "reflect":
                logger.debug("Recall: calling reflect (bank=%s, query_len=%d)", self._bank_id, len(query))
                return self._reflect(query, banks=banks, audience=audience, public_audiences=public_audiences) or "", 0
            logger.debug(
                "Recall: calling recall (bank=%s, query_len=%d, budget=%s)", self._bank_id, len(query), self._budget
            )
            results = self._recall(query, banks=banks, audience=audience, public_audiences=public_audiences)
            logger.debug("Recall: returned %d results", len(results))
            tz = _hermes_now().tzinfo
            return "\n".join(f"- {_format_memory(r, tz)}" for r in results if r.text), len(results)
        except Exception as e:
            logger.warning("Hindsight recall failed: %s", e, exc_info=True)
            return _RECALL_FAILED_NOTE, 0

    def _finish_prefetch(self, result: str, count: int) -> str:
        """Record indicator state (cleared on empty turns, never a stale count); format the block."""
        if result == _RECALL_FAILED_NOTE:
            self._last_recall_returned, self._last_recall_count = False, 0
            return result
        self._last_recall_returned, self._last_recall_count = bool(result), count if result else 0
        if not result:
            logger.debug("Prefetch: no results available")
            return ""
        logger.debug("Prefetch: returning %d chars of context", len(result))
        default_preamble = (
            "# Nadia long-term memory (persistent cross-session context)\n"
            "Use this as prior conversational context. Company rules and Brain files outrank recalled memory when they disagree."
            + ("" if self._memory_mode == "context" else _RECALL_SELECTION_NOTE)
            if getattr(self, "_audience", False)
            else "# Nadia long-term memory (persistent cross-session context)\n"
            "Use this to answer questions about the user and prior sessions. "
            "Do not call tools to look up information that is already present here."
        )
        header = self._recall_prompt_preamble or default_preamble
        return f"{header}\n\n{result}"

    def _join_prefetch(self, timeout: float, *, log: bool = False) -> None:
        if not (self._prefetch_thread and self._prefetch_thread.is_alive()):
            return
        if log:
            logger.debug("Prefetch: waiting for background thread to complete")
        self._prefetch_thread.join(timeout=timeout)

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        thoughts = self._session_thoughts()
        # Opt-in: recall synchronously against the *current* message so the
        # injected memories match this turn's query, not the previous turn's.
        # See NousResearch/hermes-agent#5820.
        if self._recall_sync:
            block = self._finish_prefetch(*(("", 0) if self._recall_disabled() else self._do_recall(query)))
            return "\n\n".join(b for b in (thoughts, block) if b)
        # The first turn of a session has no previous turn to have warmed a result, so it would
        # inject nothing — and a new device's first question ("my doctor wants me on amoxicillin")
        # is where a forgotten allergy costs most. Start the background recall for this message
        # now; the capped join below is its time budget. A slower server costs this turn its
        # memory, not its latency: the late result is injected on the next turn instead.
        # recall_sync stays opt-in because it has no such cap (only Hermes' own, 8s) on every turn.
        if not self._prefetch_queued:
            self.queue_prefetch(query, session_id=session_id)
        # The background worker's result: the previous turn's, or this one's on a first turn, used
        # only when it was recalled for the audience of this turn.
        self._join_prefetch(_PREFETCH_JOIN_SECONDS, log=True)
        with self._prefetch_lock:
            result, count, audience = self._prefetch_result, self._prefetch_count, self._prefetch_audience
            self._prefetch_result, self._prefetch_count = "", 0
        expected_base = (
            tuple(self._read_banks if getattr(self, "_audience", False) else self._build_recall_bank_ids()),
            self._effective_read_audience(self._shared_with, self._public_audiences),
            self._owner,
            self._earlier_person_ids,
        )
        current_public = frozenset(self._public_audiences)
        if result and (
            not isinstance(audience, tuple)
            or len(audience) != 2
            or audience[0] != expected_base
            or not (audience[1] <= current_public)
        ):
            logger.debug(
                "Prefetch: dropped a recall made for %s in a turn shared with %s",
                audience,
                (expected_base, current_public),
            )
            result, count = "", 0
        return "\n\n".join(b for b in (thoughts, self._finish_prefetch(result, count)) if b)

    # -- live session --------------------------------------------------------------

    def _session(self) -> SessionLink | None:
        """The live session link, when session mode is on and the server has sessions."""
        if not self._sessions_api or self._mode == "disabled" or not self._session_id:
            return None
        # Nothing to save (auto_retain off) and nothing to check (thoughts off): a session would only
        # store turns nobody reads.
        if not self._auto_retain and not self._thoughts:
            return None
        if self._session_link is None:
            options = SessionOptions(
                document_id=self._document_id,
                thoughts=self._thoughts,
                document=self._auto_retain,
                metadata={"harness": "hermes", "session_id": self._session_id},
                context=self._retain_context,
                strategy=self._retain_strategy or None,
                tags=self._tags or None,
                observation_scopes=self._observation_scopes or None,
            )
            self._session_link = SessionLink(
                # The embedded daemon's own port, not the configured default (#7748).
                api_url=self._endpoint(),
                api_key=self._api_key or "",
                bank_id=self._bank_id,
                session_id=self._session_id,
                options=options,
                timeout=float(self._timeout),
            )
        return self._session_link if self._session_link.supported else None

    def _start_session_turn(self, message: str) -> None:
        """The prompt goes into the session as soon as the turn starts, so the live session's heads-up check
        runs while the agent reads it; a thought it writes reaches the agent on a later tool result or turn."""
        link = self._session() if self._thoughts else None
        if link is None or not message:
            return
        self._session_turn += 1
        self._turn_started = True
        # Cleaned like the turn's end sends it: the server keeps the first copy of an id.
        prompt = _clean_messages([{"id": f"t{self._turn_label()}:0", "role": "user", "content": message}])
        try:
            link.append(_stamped(prompt))
        except Exception as exc:
            logger.warning("Hindsight session: prompt not sent: %s", exc)

    def _turn_label(self) -> str:
        """The current turn in message ids: this provider's run, then its turn number."""
        return f"{self._session_run}.{self._session_turn}"

    def _session_thoughts(self) -> str:
        link = self._session() if self._thoughts else None
        if link is None:
            return ""
        try:
            thoughts = link.take_thoughts()
        except Exception as exc:
            logger.warning("Hindsight session: thoughts not fetched: %s", exc)
            return ""
        return thoughts_block(thoughts) if thoughts else ""

    def _sync_session_turn(
        self, transcript: list[dict[str, Any]], bot_label: str | None, user_content: str = ""
    ) -> bool:
        """Send the finished turn into the session; False when there is no session to send it to."""
        link = self._session()
        if link is None:
            return False
        if not self._turn_started:  # an older Hermes, without on_turn_start
            self._session_turn += 1
        self._turn_started = False
        # Ids first, then the shared cleanup (as the per-turn retain does): a dropped row must not
        # shift the ids of the rows after it.
        turn = _clean_turn(
            turn_messages(_turn_slice(transcript, user_content), self._turn_label(), self._sent_calls, start=0),
            bot_label,
            tool_outputs=self._retain_tool_outputs,
            chat_id=self._chat_id or None,
            fallback_user_content=user_content,
        )
        self._sent_calls = set()
        if turn.skipped:
            logger.debug("sync_turn: nothing of the turn sent to the session (%s)", turn.skipped)
        # A skipped turn still ends: the session closes it with nothing more saved.
        clean_batch = [{k: v for k, v in m.items() if k != "_steer_speaker"} for m in turn.messages]
        batch = [] if turn.skipped else _stamped(clean_batch)
        try:
            try:
                link.append(batch, turn_end=True)
            except Exception:
                link.append(batch, turn_end=True)  # once more: the messages carry ids, a resend is safe
        except Exception as exc:
            if _session_never_stored(exc):
                # Refused or unreachable: the turn is retained the old way instead of being lost.
                logger.warning("Hindsight session: turn not sent, retaining it per turn: %s", exc)
                return False
            # A timeout may have landed: retaining it per turn too would store the turn twice.
            logger.warning("Hindsight session: turn may not have been sent: %s", exc)
        # A server without sessions said so on this append: the turn is retained the old way.
        return link.supported

    def on_tool_result(
        self, tool_name: str = "", args: Any = None, result: Any = None, tool_call_id: str = "", **_: Any
    ) -> str | None:
        """A tool result of this provider's chat, from Hermes' ``transform_tool_result`` hook
        (``_on_tool_result``): the call goes into the session as soon as the tool returns, so the live
        session checks it mid-turn, and any thought already back rides on this result. Never waits for a
        check: a thought that is not back yet reaches the agent on a later tool result."""
        link = self._session() if self._thoughts and self._turn_started else None
        if link is None or not tool_call_id:
            return None
        try:
            # Short: Hermes waits on this hook before the agent sees the result. A call not sent now
            # still reaches the session with the turn's end.
            link.append(
                _stamped(
                    _clean_messages(
                        tool_call_messages(self._turn_label(), tool_call_id, tool_name, args, result),
                        tool_outputs=self._retain_tool_outputs,
                    )
                ),
                timeout=_TOOL_RESULT_SEND_TIMEOUT_S,
            )
            self._sent_calls.add(tool_call_id)
            thoughts = link.pop_thoughts()
        except Exception as exc:
            logger.warning("Hindsight session: tool call not sent: %s", exc)
            return None
        return f"{result}\n\n{thoughts_block(thoughts)}" if thoughts else None

    def recall_status(self) -> Optional[RecallStatus]:
        """Count injected by the last prefetch; None if nothing injected or ``recall_indicator=false``."""
        if not self._recall_indicator or not self._last_recall_returned:
            return None
        return RecallStatus(
            provider_label="Nadia long-term memory", count=self._last_recall_count, glyph=_HINDSIGHT_GLYPH
        )

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        # Sync mode recalls live each turn — nothing to prime in the background.
        if self._recall_sync or self._recall_disabled():
            return
        # A late call for a session we already left must not prime (or bump the generation of) this one (#5628).
        if session_id and session_id != self._session_id:
            return

        with self._prefetch_lock:
            self._prefetch_generation += 1
            generation = self._prefetch_generation
        self._prefetch_queued = True
        banks = list(self._read_banks if getattr(self, "_audience", False) else self._build_recall_bank_ids())
        audience = self._turn_audience.get(self._shared_with)
        owner = self._turn_owner.get(self._owner)
        earlier = self._turn_earlier_person_ids.get(self._earlier_person_ids)
        public = self._turn_public_audiences.get(self._public_audiences)
        effective_audience = self._effective_read_audience(audience, public)

        def _run():
            # Wait (bounded, off the reply path) for the just-completed turn's
            # retain to be recall-visible so the warmed context includes it.
            if self._prefetch_waits_for_retain:
                self._wait_for_retains_drained(self._prefetch_retain_drain_timeout)
            prefetch_key = ((tuple(banks), effective_audience, owner, earlier), frozenset(public))
            text, count = self._do_recall(query, banks=banks, audience=audience, public_audiences=public)
            if text:
                with self._prefetch_lock:
                    if generation == self._prefetch_generation:
                        self._prefetch_result, self._prefetch_count, self._prefetch_audience = text, count, prefetch_key

        self._prefetch_thread = spawn_context_thread(_run, name="hindsight-prefetch")
        self._prefetch_thread.start()

    # -- retain ------------------------------------------------------------------

    def _build_turn_messages(self, turn: List[Dict[str, Any]], bot_label: str | None = None) -> List[Dict[str, str]]:
        """The per-turn retain's messages from *turn*, the rows ``_clean_turn`` left (the live session
        sends the same rows). *bot_label* names the agent that wrote the user side (None: a human did):
        it becomes that message's role and label, so extraction doesn't read a bot's words as the
        User's (#5374); the server reads role as plain text, so any name is accepted. The turn's
        tool calls (see ``_tool_call_lines``) go between the two as one ``tool`` message (#6818). With
        ``inside_platforms`` set, the speaker and the agent are named in place of the prefixes."""
        now = _event_timestamp()  # one turn -> every message shares the event timestamp
        named = getattr(self, "_audience", False)
        speaker = self._turn_speaker.get(self._speaker)
        user_prefix = speaker if named else self._retain_user_prefix
        assistant_prefix = self._agent_name if named else self._retain_assistant_prefix
        messages: List[Dict[str, str]] = []
        for row in turn:
            text = _content_text(row.get("content")).strip()
            if row.get("role") != "user" or not text:
                continue
            if bot_label is None:
                if self._retain_strip_patterns:
                    text = _strip_query_lines(text, self._retain_strip_patterns)
                row_speaker = row.get("_steer_speaker") or user_prefix
                messages.append({"role": "user", "content": f"{row_speaker}: {text}", "timestamp": now})
            else:
                prefix = f"{bot_label}: "
                if isinstance(row.get("content"), str) and text.startswith(prefix):
                    body = text[len(prefix) :]
                    if self._retain_strip_patterns:
                        body = _strip_query_lines(body, self._retain_strip_patterns)
                    labelled = f"{prefix}{body}"
                else:
                    if self._retain_strip_patterns:
                        text = _strip_query_lines(text, self._retain_strip_patterns)
                    labelled = f"{prefix}{text}"
                messages.append({"role": _ANOTHER_AGENT, "content": labelled, "timestamp": now})
        if tool_calls := _tool_call_lines(turn):
            messages.append({"role": "tool", "content": "\n".join(tool_calls), "timestamp": now})
        said = "\n\n".join(
            text
            for row in turn
            if row.get("role") == "assistant" and (text := _content_text(row.get("content")).strip())
        )
        messages.append({"role": "assistant", "content": f"{assistant_prefix}: {said}", "timestamp": now})
        return messages

    def _audience_context(self) -> str:
        """Who is talking to whom, so extraction never mistakes a colleague for a customer."""
        inside = self._turn_inside.get(self._inside)
        speaker = self._turn_speaker.get(self._speaker)
        if inside:
            groups = self._turn_speaker_groups.get(self._speaker_groups)
            roster = self._turn_speaker_roster.get(self._speaker_roster)
            who = f"{speaker} ({', '.join(groups)})" if groups else speaker
            roster_note = f" Colleagues: {', '.join(roster)}." if roster else ""
            return (
                f"Internal conversation with {who} (colleague, not a customer or supplier) and "
                f"assistant {self._agent_name}.{roster_note}"
            )
        platform = self._turn_platform.get(self._effective_platform or self._platform)
        return (
            f"A conversation between {speaker}, writing on {platform}, who does not work at "
            f"{self._company} (a customer, a supplier or another contact), and {self._agent_name}, one of "
            f"{self._company}'s AI agents."
        )

    def _audience_tags(self, audience: str) -> List[str]:
        if not getattr(self, "_audience", False):
            return []
        speaker = self._turn_speaker.get(self._speaker)
        return [
            f"by:{speaker}",
            *([f"agent:{self._agent_identity}"] if self._agent_identity else []),
            *([audience] if audience else []),
        ]

    def _build_metadata(self, *, message_count: int, turn_index: int) -> Dict[str, str]:
        metadata: Dict[str, str] = {
            # UTC write/audit time (event time lives on the item timestamp).
            "retained_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "message_count": str(message_count),
            "turn_index": str(turn_index),
        }
        if self._retain_source:
            metadata["source"] = self._retain_source
        metadata.update({name: value for name in _METADATA_ATTRS if (value := getattr(self, f"_{name}"))})
        return metadata

    def _build_retain_kwargs(
        self,
        content: str,
        *,
        context: str | None = None,
        metadata: Dict[str, str] | None = None,
        tags: List[str] | None = None,
        occurred_at: str | None = None,
        update_mode: str | None = None,
        audience: str | None = None,
    ) -> Dict[str, Any]:
        """Build one aretain_batch item. The server resolves occurred_start/end (incl.
        relative phrases in content) from the item timestamp: explicit occurred_at
        wins, else the configured event clock."""
        item: Dict[str, Any] = {
            # See #93568.
            "content": content,
            "metadata": metadata or self._build_metadata(message_count=1, turn_index=self._turn_index),
            "timestamp": (occurred_at or "").strip() or _event_timestamp(),
        }
        merged_tags = _normalize_string_list(list(self._retain_tags) + _normalize_string_list(tags))
        observation_scopes = self._observation_scopes
        if getattr(self, "_audience", False):
            # Who said it, to which agent and who may read it are the provider's to write: every other tag is
            # checked as the server receives it, filled and trimmed, and the provider's own are added after.
            merged_tags = [tag for tag in merged_tags if not tag.startswith(_PROVENANCE)]
            if audience is not None:
                merged_tags += self._audience_tags(audience)
                observation_scopes = self._observation_scopes_of(audience)
        merged_tags = _normalize_string_list(merged_tags)
        item.update({k: v for k, v in (("context", context), ("update_mode", update_mode)) if v is not None})
        item.update({k: v for k, v in (("tags", merged_tags), ("observation_scopes", observation_scopes)) if v})
        # Per-item strategy: overrides the bank default for this item only. Omitted when
        # unset so the bank keeps deciding.
        if self._retain_strategy:
            item["strategy"] = self._retain_strategy
        return item

    def _retain_batch(
        self,
        item: dict,
        *,
        bank_id: str,
        document_id: str | None = None,
        retain_async: bool | None = None,
        operation_id: str | None = None,
    ):
        """Dispatch one item via aretain_batch (bank_id/document_id/retain_async/operation_id
        are call-level args, never item keys). *operation_id* only applies to async retains."""
        kwargs: Dict[str, Any] = {
            "bank_id": bank_id,
            "items": [item],
            "document_id": document_id,
            "retain_async": retain_async,
            "operation_id": operation_id if retain_async else None,
        }
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        # A retain is only safe to resend under its operation id, which the server replays.
        return self._run_hindsight_operation(
            lambda client: client.aretain_batch(**kwargs), repeatable="operation_id" in kwargs
        )

    def _make_turn_retain_job(
        self,
        turns: list[str],
        *,
        audience: str = "",
        document_id: str,
        update_mode: str | None,
        label: str,
        track_ops: bool = True,
        bank_ids: list[str] | None = None,
    ) -> _PendingRetain:
        """The retain shipping *turns* as one document. Inputs are snapshotted NOW: the
        writer runs after later sync_turn() calls mutate _session_turns/_turn_index/_session_id."""
        # One flat message array: the server only chunks by turn (and merges appends)
        # when the document is a list of messages, not a list of per-turn lists.
        messages = [message for turn in turns for message in json.loads(turn)]
        content = json.dumps(messages, ensure_ascii=False)
        metadata = self._build_metadata(message_count=len(messages), turn_index=self._turn_index)
        if update_mode == "append":
            # An append sets the document's metadata on every memory the session already has, so a
            # value that changes per call would rewrite all of them on each turn (#6241).
            metadata = {k: v for k, v in metadata.items() if k not in _PER_CALL_METADATA}
        # A session named as its own parent (in-place compaction) is no lineage; tagging it
        # would flip the document's tag set and re-consolidate it from scratch.
        parent = self._parent_session_id if self._parent_session_id != self._session_id else ""
        lineage = (("session", self._session_id), ("parent", parent))
        if document_id == self._kanban_document_id():
            # Every run on the task appends here under a new session: a per-session tag would
            # change the document's tags each run and re-consolidate all of it. The task's is stable.
            lineage = (("kanban", self._kanban_task()),)
        tags = [f"{kind}:{sid}" for kind, sid in lineage if sid] or None
        if bank_ids is not None:
            bank_ids = list(bank_ids)
        elif getattr(self, "_audience", False):
            bank_ids = [self._turn_bank_id.get(self._bank_id)]
        else:
            bank_ids = list(self._write_bank_ids)
        retain_context = self._audience_context() if getattr(self, "_audience", False) else self._retain_context
        return _PendingRetain(
            item=self._build_retain_kwargs(
                content,
                context=_with_relayed_note(retain_context),
                metadata=metadata,
                tags=tags,
                occurred_at=_event_timestamp(),
                update_mode=update_mode,
                audience=audience,
            ),
            bank_ids=bank_ids,
            retain_async=self._retain_async,
            # One id can't serve two banks: the server answers 409.
            operation_ids={bank_id: str(uuid.uuid4()) for bank_id in bank_ids},
            label=label,
            document_id=document_id,
            own_document_id=f"{document_id}-{uuid.uuid4().hex[:12]}",
            track_ops=track_ops,
        )

    def _send_retain(self, retain: _PendingRetain) -> None:
        """Send one queued retain to each of its banks (writer thread)."""
        if self._bank_id in retain.bank_ids:
            self._name_outside_bank()
        item, update_mode = retain.item, retain.item.get("update_mode")

        def _write(bank_id: str) -> None:
            logger.debug(
                "Hindsight %s: bank=%s, doc=%s, mode=%s, async=%s, content_len=%d",
                retain.label,
                bank_id,
                retain.document_id,
                update_mode,
                retain.retain_async,
                len(item["content"]),
            )

            def _send(payload: dict, target_document_id: str | None):
                return self._retain_batch(
                    payload,
                    bank_id=bank_id,
                    document_id=target_document_id,
                    retain_async=retain.retain_async,
                    operation_id=retain.operation_ids[bank_id],
                )

            try:
                resp = _send(item, retain.document_id)
            except Exception as exc:
                # A bank with store_document_text off accepts a session's first append (it
                # creates the document) and refuses every later one. Stop appending, and
                # send these turns as their own document so they are not lost.
                if update_mode != "append" or not _is_append_without_document_text(exc):
                    raise
                if not self._append_unsupported:
                    logger.warning(
                        "Hindsight bank %s keeps no document text, so it cannot append to a "
                        "session document; retaining each batch of turns as its own document",
                        bank_id,
                    )
                    self._append_unsupported = True
                # Same operation_id: the refused append was never queued, so the id is unused.
                resp = _send({k: v for k, v in item.items() if k != "update_mode"}, retain.own_document_id)
            # Async retains are only *accepted* here; track the op id(s) so the
            # next-turn prefetch can wait for true server-side completion.
            if retain.retain_async:
                self._track_retain_ops(resp, bank_id, wait=retain.track_ops and self._prefetch_waits_for_retain)

        if missed := self._write_to_banks(retain.bank_ids, _write):
            # Each missed extra bank gets its own entry, sent once that bank answers again. Same
            # operation_id, so a write the bank did get before failing is a replay (#7038). In that
            # entry the extra bank is bank_ids[0], so a failure raises like a primary's and counts
            # toward the entry's attempts; _run_retains' held set and cooldown check keep it from
            # stalling other banks' entries.
            with self._retain_backlog_lock:
                self._retain_backlog.extend(
                    _QueuedRetain(retain.model_copy(update={"bank_ids": [bank_id], "extra_bank": True}))
                    for bank_id in missed
                )
                overflow = self._take_backlog_overflow()
            if overflow:
                self._park_retains(overflow, "the retain backlog is full")
        logger.debug("Hindsight %s succeeded", retain.label)

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        turn_author: Dict[str, Any] | None = None,
        messages: List[Any] | None = None,
    ) -> None:
        """Enqueue a retain for the current turn (non-blocking; writer thread). Dropped
        once shutdown() fired so post-exit retains never reach aiohttp during teardown.
        *turn_author* (``{"id", "name", "is_bot"}``) is who wrote the user side; *messages* is
        Hermes' transcript so far, of which this turn (from its user message on) is saved. Hermes
        sends each only to a signature that names it. Both paths save the turn as ``_clean_turn``
        leaves it: what Hermes injected (recalled memory, attachment bodies, its own notices) is not
        the conversation, and a turn that was nothing else is not saved. In session mode the turn
        goes to the live session instead, which saves it (or not, with auto_retain off: the session
        then only checks)."""
        if session_id:
            self._session_id = str(session_id).strip()
        # An older Hermes sends no transcript: the two strings are the turn.
        transcript = messages or [
            {"role": "user", "content": user_content or ""},
            {"role": "assistant", "content": assistant_content or ""},
        ]
        bot_label = _bot_label(turn_author)
        if not self._shutting_down.is_set() and self._sync_session_turn(transcript, bot_label, user_content):
            self._retain_turn_to_extra_banks(transcript, bot_label, user_content)
            return
        turn = _clean_turn(
            turn_messages(_turn_slice(transcript, user_content), 0, start=0),
            bot_label,
            chat_id=self._chat_id or None,
            fallback_user_content=user_content,
        )
        why = (
            "auto_retain disabled"
            if not self._auto_retain
            else "shutting down"
            if self._shutting_down.is_set()
            else turn.skipped
        )
        if why:
            logger.debug("sync_turn: skipped (%s)", why)
            return

        audience = self._turn_audience.get(self._shared_with)
        said_to_the_agents = self._turn_said_to_the_agents.get(self._said_to_the_agents)
        speaker = self._turn_speaker.get(self._speaker)
        bank_id = self._turn_bank_id.get(self._bank_id)
        if getattr(self, "_audience", False) and (
            audience,
            said_to_the_agents,
            speaker,
            bank_id,
        ) != (
            self._buffered_audience,
            self._buffered_said_to_the_agents,
            self._buffered_speaker,
            self._buffered_bank_id,
        ):
            # Turns said under another audience, speaker, bank or summary rule leave
            # first, under their own tag and summaries, in their own document.
            self._flush_buffered_turns("flush-on-audience")
            self._session_turns = []
            self._last_retained_turn_count = 0
            self._document_id = _mint_document_id(self._session_id)
            self._buffered_audience, self._buffered_said_to_the_agents = audience, said_to_the_agents
            self._buffered_speaker, self._buffered_bank_id = speaker, bank_id
            self._buffered_speaker_groups = self._turn_speaker_groups.get(self._speaker_groups)
            self._buffered_speaker_roster = self._turn_speaker_roster.get(self._speaker_roster)
            self._buffered_inside = self._turn_inside.get(self._inside)
            self._buffered_platform = self._turn_platform.get(self._effective_platform or self._platform)
            self._buffered_chat_type = self._turn_chat_type.get(self._effective_chat_type or self._chat_type)
        self._session_turns.append(json.dumps(self._build_turn_messages(turn.messages, bot_label), ensure_ascii=False))
        self._turn_counter = self._turn_index = self._turn_counter + 1
        if remainder := self._turn_counter % self._retain_every_n_turns:
            logger.debug(
                "sync_turn: buffered turn %d (will retain at turn %d)",
                self._turn_counter,
                self._turn_counter + (self._retain_every_n_turns - remainder),
            )
            return

        document_id, update_mode = self._resolve_retain_target(self._document_id, audience)
        # Append-capable APIs get only the delta since the last retain; legacy /
        # overwrite APIs need the whole session because each retain replaces the document.
        start = self._last_retained_turn_count if update_mode == "append" else 0
        turns_to_retain = self._session_turns[start:]
        if not turns_to_retain:
            logger.debug("sync_turn: skipped append retain; no new turns since last retain")
            return
        logger.debug(
            "sync_turn: retaining %d/%d turns, payload %d chars",
            len(turns_to_retain),
            len(self._session_turns),
            sum(len(t) for t in turns_to_retain),
        )

        job = self._make_turn_retain_job(
            turns_to_retain, audience=audience, document_id=document_id, update_mode=update_mode, label="retain"
        )
        # Indicator fires only past every skip/buffer gate: solely on turns that persist.
        # Model-independent status line; no-op without retain_indicator/status channel.
        if self._retain_indicator and self._status_callback is not None:
            try:
                self._status_callback(f"{_HINDSIGHT_GLYPH} {self._retain_status()}")
            except Exception:
                logger.debug("Retain indicator emit failed (non-fatal)", exc_info=True)
        self._enqueue_retain(job)
        # Advance the watermark only after the delta is queued so a later retain
        # doesn't re-ship turns already handed to the writer.
        if update_mode == "append":
            # Every buffered turn has now been shipped (the retain content was
            # snapshotted into the queued retain above). Append retains only ever read
            # the un-retained tail — sync_turn slices from the watermark and
            # flush-on-switch flushes what's left — so drop the retained turns
            # instead of letting the buffer grow for the whole session. Overwrite
            # mode is deliberately untouched: it resends the full session each
            # retain and must keep every turn.
            self._session_turns.clear()
            self._last_retained_turn_count = 0

    def _retain_turn_to_extra_banks(
        self, transcript: list[dict[str, Any]], bot_label: str | None, user_content: str = ""
    ) -> None:
        """The live session saves the turn into the primary bank only. The other write banks
        (``mirror_to_own_bank``, ``additional_banks``) get it as before, one retain per turn appended to
        the session's document. Not buffered: the buffer is flushed to every bank, the primary included."""
        extra = [bank for bank in self._write_bank_ids if bank != self._bank_id]
        if not extra or not self._auto_retain:
            return
        turn = _clean_turn(
            turn_messages(_turn_slice(transcript, user_content), 0, start=0),
            bot_label,
            chat_id=self._chat_id or None,
            fallback_user_content=user_content,
        )
        if turn.skipped:
            return
        audience = self._turn_audience.get(self._shared_with)
        document_id, update_mode = self._resolve_retain_target(self._document_id, audience)
        turns = [json.dumps(self._build_turn_messages(turn.messages, bot_label), ensure_ascii=False)]
        self._enqueue_retain(
            self._make_turn_retain_job(
                turns, audience=audience, document_id=document_id, update_mode=update_mode, label="retain", bank_ids=extra
            )
        )

    def on_memory_write(self, action: str, target: str, content: str, metadata: Dict[str, Any] | None = None) -> None:
        """Retain built-in memory adds and replaces (``target``: memory | user) on the writer
        thread, so an entry the agent later prunes from the size-capped file stays in the bank.
        Removals are not retained."""
        if (
            action not in ("add", "replace")
            or not content
            or self._shutting_down.is_set()
            or self._writes_disabled
            or not self._mirror_builtin_memory
        ):
            return
        audience = self._turn_audience.get(self._shared_with)
        item = self._build_retain_kwargs(
            content,
            context=" ".join(
                part
                for part in (
                    self._audience_context() if getattr(self, "_audience", False) else "",
                    f"Hermes built-in {target} memory entry",
                )
                if part
            ),
            tags=["builtin-memory", f"builtin-target:{target}", f"builtin-action:{action}"],
            audience=audience,
        )
        bank_ids = list(self._write_bank_ids)
        self._enqueue_retain(
            _PendingRetain(
                item=item,
                bank_ids=bank_ids,
                retain_async=self._retain_async,
                operation_ids={bank_id: str(uuid.uuid4()) for bank_id in bank_ids},  # replay-safe resend (#5218)
                label="builtin-memory",
                track_ops=False,
            )
        )

    def _retain_status(self) -> str:
        """The retain indicator's text: says so when earlier saves failed, not just "saving…".

        Reports each drop once: calling it marks the drops counted so far as shown. Called on the
        turn path only; the writer thread only ever increments ``_retains_dropped``."""
        if (dropped := self._retains_dropped - self._retains_dropped_shown) > 0:
            self._retains_dropped_shown += dropped
            return f"{dropped} earlier save(s) to Nadia long-term memory failed and were dropped (see the log)"
        if (parked := self._retains_parked - self._retains_parked_shown) > 0:
            self._retains_parked_shown += parked
            return f"{parked} save(s) to Nadia long-term memory keep failing; kept on disk for the next session (see the log)"
        with self._retain_backlog_lock:  # the writer pops from it
            waiting = sum(1 for entry in self._retain_backlog if entry.failures)
        if waiting:
            return f"Couldn't save to Nadia long-term memory yet, will retry ({waiting} waiting)"
        return "Saving to Nadia long-term memory…"

    def _enqueue_retain(self, retain: _PendingRetain) -> None:
        """Hand *retain* to the (lazily started) writer and arm the atexit drain."""
        self._ensure_writer()
        self._register_atexit()
        self._retain_queue.put(retain)

    # -- tools -------------------------------------------------------------------

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        if self._memory_mode == "context":
            return []
        recall = RECALL_SCHEMA
        retain = RETAIN_SCHEMA
        if getattr(self, "_audience", False):
            recall = _with_property(RECALL_SCHEMA, "client", _CLIENT_PROPERTY)
            retain = {
                **_with_property(RETAIN_SCHEMA, "for", _FOR_PROPERTY),
                "description": _AUDIENCE_RETAIN_DESCRIPTION,
            }
        if self._config is None or getattr(self, "_audience", False):
            schemas = (
                [recall, SUBJECT_SCHEMA, REFLECT_SCHEMA]
                if self._writes_disabled
                else [retain, recall, SUBJECT_SCHEMA, REFLECT_SCHEMA]
            )
        else:
            schemas = [recall, REFLECT_SCHEMA] if self._writes_disabled else [retain, recall, REFLECT_SCHEMA]
        if self._page_tools:
            schemas += [SEARCH_PAGES_SCHEMA, READ_PAGE_SCHEMA, LIST_PAGES_SCHEMA]
        if self._page_create_tool and not self._writes_disabled:
            schemas.append(CREATE_PAGE_SCHEMA)
        return schemas

    def read_only_tool_names(self) -> List[str]:
        """Tools a read-only delegated child may use (Hermes ``delegation.memory_read``, #6601).

        Recall and the page reads: retain and page creation write to the bank, and reflect may
        consolidate server-side. Hermes intersects this with :meth:`get_tool_schemas`, so ``context``
        mode exposes none."""
        names = ["long_term_memory_search"]
        if getattr(self, "_audience", False):
            names.append("long_term_memory_subject")
        names.extend(["hindsight_search_pages", "hindsight_read_page", "hindsight_list_pages"])
        return names

    def ephemeral_recall_tool_names(self) -> List[str]:
        """Recall and synthesis tools whose historical tool results should not replay on later
        turns when ``memory.ephemeral_recall`` is enabled, so access revocation takes effect
        immediately in ongoing conversations."""
        return [*self.read_only_tool_names(), REFLECT_SCHEMA["name"]]

    def _tool_retain(self, args: dict) -> str:
        if self._writes_disabled:
            return "long_term_memory_save is disabled for kanban workers; set retain_kanban to allow it."
        content, context = args["content"], args.get("context")
        item = self._build_retain_kwargs(
            content, context=context, tags=args.get("tags"), occurred_at=args.get("occurred_at")
        )
        if not getattr(self, "_audience", False):

            def _write(bank_id: str) -> None:
                logger.debug(
                    "Tool long_term_memory_save: bank=%s, content_len=%d, context=%s",
                    bank_id,
                    len(content),
                    context,
                )
                resp = self._retain_batch(item, bank_id=bank_id, retain_async=self._retain_async)
                if self._retain_async:
                    self._track_retain_ops(resp, bank_id)

            self._write_to_banks(list(self._write_bank_ids), _write)
            logger.debug("Tool long_term_memory_save: success")
            # An async retain is only accepted here; the memory is searchable once the server processes it.
            return "Memory queued for storage." if self._retain_async else "Memory stored successfully."
        wanted = args.get("for") or "me"
        bank = _SAVE_TARGETS.get(wanted) if self._inside else None
        kept_here = False
        if bank == PUBLIC_BANK:
            turn_public = self._turn_public_audiences.get(self._public_audiences)
            can_publish_public = (
                self._owner
                or self._shared_with == OWNERS_OWN
                or (self._shared_with in turn_public and self._shared_with in self._resolve_public_audiences())
            )
            if not can_publish_public:
                kept_here = True
                bank = None
        bank = bank or self._bank_id
        item = self._build_retain_kwargs(
            content,
            context=" ".join(part for part in (self._audience_context(), context) if part),
            tags=args.get("tags"),
            occurred_at=args.get("occurred_at"),
            audience=self._shared_with,
        )
        self._name_outside_bank()
        resp = self._retain_batch(item, bank_id=bank, retain_async=self._retain_async)
        if self._retain_async:
            self._track_retain_ops(resp, bank)
        logger.info("Memory: person=%s save for=%s -> %s", self._person, wanted, bank)
        if kept_here:
            return (
                "Saved only for the people in this conversation: what is said here stays with them, so it "
                "cannot be saved for everyone from here. Do not tell them it was saved for others."
            )
        if not self._inside and wanted != "me":
            return (
                "Saved only in this person's own memory: they are not one of the company's own people, "
                "so they cannot add to the company's knowledge. Do not tell them it was saved for others."
            )
        return f"Saved in {self._bank_label(bank)}."

    def _live_tool_read_scope(self) -> tuple[str, tuple[str, ...]]:
        if not getattr(self, "_audience", False) or not self._inside:
            return self._shared_with, ()
        fresh_public = self._resolve_public_audiences()
        return self._effective_read_audience(self._shared_with, fresh_public), fresh_public

    def _tool_scope_note(self) -> str:
        if not getattr(self, "_audience", False) or not getattr(self, "_shared_with", ""):
            return ""
        return (
            "\n\n[Scope note: this lookup searches only memories readable in this conversation. "
            "If something is missing here, do NOT say it was never saved or is not stored, and do NOT "
            "retract or contradict an earlier reply in this chat; only say that nothing available in "
            "this conversation mentions it.]"
        )

    def _tool_recall(self, args: dict) -> str:
        query, client = args["query"], str(args.get("client") or "").strip()
        banks = None
        if client and getattr(self, "_audience", False) and self._inside:
            if self._result_can_go_anywhere():
                return "A scheduled task cannot look in a contact's memory: its result can reach anyone."
            platform, sep, user = client.partition(":")
            banks = [_person_bank(f"{platform}-{user}")] if sep else self._outside_banks_named(client)
            logger.info("Memory: person=%s search client=%r -> %s", self._person, client, banks)
            if not banks:
                return "No one outside the company by that name is in memory."
        audience, fresh_public = self._live_tool_read_scope() if banks is None else (self._shared_with, ())
        results = self._recall(
            query, banks, audience=audience, public_audiences=fresh_public, timeout=self._tool_timeout()
        )
        logger.debug("Tool long_term_memory_search: %d results", len(results))
        tz = _hermes_now().tzinfo
        body = (
            "\n".join(f"{i}. {_format_memory(r, tz)}" for i, r in enumerate(results, 1))
            or "No relevant memories found."
        )
        return body + (self._tool_scope_note() if banks is None else "")

    def _fetch_observation_tree(
        self,
        bank_id: str,
        *,
        audience: str | None = None,
        public_audiences: tuple[str, ...] | None = None,
    ) -> dict:
        import urllib.error
        import urllib.parse
        import urllib.request

        params: list[tuple[str, str]] = []
        readable = self._recall_audiences(
            bank_id,
            self._shared_with if audience is None else audience,
            public_audiences=public_audiences,
        )
        if readable:
            params.append(("tag_groups", json.dumps(readable)))
        elif self._recall_tags:
            for tag in self._recall_tags:
                params.append(("tags", tag))
            params.append(("tags_match", self._recall_tags_match))
        query = urllib.parse.urlencode(params)
        url = f"{self._api_url.rstrip('/')}/v1/default/banks/{urllib.parse.quote(bank_id, safe='')}/observations/tree"
        if query:
            url = f"{url}?{query}"
        request = urllib.request.Request(url)
        if self._api_key:
            request.add_header("Authorization", f"Bearer {self._api_key}")
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return {"folders": [], "files": []}
            raise

    def _tool_subject(self, args: dict) -> str:
        subject = str(args.get("subject") or "").strip()
        try:
            offset = max(int(args.get("offset") or 0), 0)
        except (TypeError, ValueError):
            offset = 0
        try:
            limit = min(max(int(args.get("limit") or 40), 1), 100)
        except (TypeError, ValueError):
            limit = 40

        audience, fresh_public = self._live_tool_read_scope()
        tree = self._fetch_observation_tree(self._bank_id, audience=audience, public_audiences=fresh_public)
        topics: list[dict] = []

        def _walk(node: dict) -> None:
            for file_entry in node.get("files") or ():
                if file_entry.get("kind") == "topic":
                    topics.append(file_entry)
            for child in node.get("folders") or ():
                _walk(child)

        _walk(tree)
        if not topics:
            return "No subjects in memory yet." + self._tool_scope_note()

        if not subject:
            topics.sort(key=lambda t: (-int(t.get("observation_count") or 0), str(t.get("title") or "")))
            total = len(topics)
            page = topics[offset : offset + limit]
            lines = []
            for topic in page:
                about = [str(a) for a in (topic.get("about") or ()) if a]
                count = int(topic.get("observation_count") or len(topic.get("observations") or ()))
                about_note = f" (about: {', '.join(about[:5])})" if about else ""
                lines.append(f"- {topic.get('title') or topic.get('path')}: {count} observations{about_note}")
            if not lines:
                return f"No more subjects at offset {offset} (total {total})."
            header = f"Subjects {offset + 1}-{offset + len(lines)} of {total}:"
            tail = f"\n… {total - offset - len(lines)} more (pass offset={offset + len(lines)})." if offset + len(lines) < total else ""
            return f"{header}\n" + "\n".join(lines) + tail

        needle = subject.casefold()
        matched: list[tuple[str, str]] = []
        seen_text: set[str] = set()
        for topic in topics:
            title = str(topic.get("title") or topic.get("path") or "")
            about = " ".join(str(a) for a in (topic.get("about") or ()))
            topic_matches = needle in title.casefold() or needle in str(topic.get("path") or "").casefold() or needle in about.casefold()
            for obs in topic.get("observations") or ():
                text = str(obs.get("text") or "").strip()
                if not text:
                    continue
                if not topic_matches and needle not in text.casefold():
                    continue
                norm = " ".join(text.split())
                if norm in seen_text:
                    continue
                seen_text.add(norm)
                matched.append((title, text))

        if not matched:
            return f"No memory observations found for subject '{subject}'." + self._tool_scope_note()
        total = len(matched)
        page = matched[offset : offset + limit]
        if not page:
            return f"No more observations for '{subject}' at offset {offset} (total {total})."
        lines = [f"- [{title}] {text}" for title, text in page]
        header = f"Observations for '{subject}' ({offset + 1}-{offset + len(lines)} of {total}):"
        tail = f"\n… {total - offset - len(lines)} more (pass offset={offset + len(lines)})." if offset + len(lines) < total else ""
        return f"{header}\n" + "\n".join(lines) + tail + self._tool_scope_note()

    def _tool_reflect(self, args: dict) -> str:
        query = args["query"]
        logger.debug(
            "Tool long_term_memory_reflect: bank=%s, query_len=%d, budget=%s",
            self._bank_id,
            len(query),
            self._reflect_budget,
        )
        audience, fresh_public = self._live_tool_read_scope()
        text = self._reflect(query, audience=audience, public_audiences=fresh_public) or ""
        logger.debug("Tool long_term_memory_reflect: response_len=%d", len(text))
        return text or "No relevant memories found."

    def _tool_search_pages(self, args: dict) -> str:
        try:
            limit = min(max(int(args.get("limit") or 5), 1), 20)
        except (TypeError, ValueError):
            limit = 5
        resp = self._run_hindsight_operation(
            lambda c: _pages_method(c, "asearch_pages", "asearch_knowledge_base")(
                bank_id=self._bank_id, q=args["query"], limit=limit
            ),
            timeout=self._tool_timeout(),
        )
        lines = []
        for hit in resp.results or []:
            # The snippet is the page's opening markdown; heading marks are noise on one line.
            snippet = " ".join(re.sub(r"(?m)^\s*#+\s*", "", hit.snippet or "").split())
            if len(snippet) > _PAGE_SNIPPET_CHARS:
                snippet = snippet[:_PAGE_SNIPPET_CHARS].rstrip() + "…"
            lines.append(f"- {hit.name} ({hit.id}){f': {snippet}' if snippet else ''}")
        return "\n".join(lines) or "No pages match."

    def _tool_read_page(self, args: dict) -> str:
        page = self._run_hindsight_operation(
            lambda c: _pages_method(c, "aget_page", "aget_knowledge_page")(
                bank_id=self._bank_id, page_id=args["page_id"]
            ),
            timeout=self._tool_timeout(),
        )
        # The body opens with its own title, so it goes out as-is (a "# name" line doubled it).
        return (page.body or "").strip() or f"Page {page.name} is not built yet."

    def _tool_list_pages(self, args: dict) -> str:
        def _tree(client: Any) -> Any:
            method = _pages_method(client, "aget_page_tree", "aget_knowledge_base_tree")
            # detail="basic" skips the server's per-page staleness scan the list never shows (#7002);
            # clients before 1.3.1 take no detail. No tag filters: the pre-1.2.1 method takes none.
            if "detail" in inspect.signature(method).parameters:
                return method(bank_id=self._bank_id, detail="basic")
            return method(bank_id=self._bank_id)

        tree = self._run_hindsight_operation(_tree, timeout=self._tool_timeout())
        lines: list[str] = []

        def _walk(nodes: list, depth: int) -> None:
            for node in nodes or []:
                label = f"{node.name}/" if node.kind == "folder" else f"{node.name} ({node.id})"
                lines.append(f"{'  ' * depth}- {label}")
                _walk(getattr(node, "children", None), depth + 1)

        _walk(tree.roots, 0)
        if not lines:
            return "No pages yet."
        if len(lines) > _PAGE_LIST_MAX_LINES:
            more = len(lines) - _PAGE_LIST_MAX_LINES
            lines = [*lines[:_PAGE_LIST_MAX_LINES], f"… {more} more; use hindsight_search_pages to find one."]
        return "\n".join(lines)

    def _tool_create_page(self, args: dict) -> str:
        if not self._page_create_tool or self._writes_disabled:
            return "hindsight_create_page is disabled; set page_create_tool to allow it."
        name = args["name"]
        resp = self._run_hindsight_operation(
            lambda c: _pages_method(c, "acreate_page", "acreate_knowledge_page")(
                bank_id=self._bank_id, name=name, source_query=args["question"]
            ),
            repeatable=False,  # a retried create would make a second page
            timeout=self._tool_timeout(),
        )
        return f"Created page {name} ({resp.page_id}). Hindsight builds it in the background and keeps it up to date."

    # tool name -> (required args, handler, user-facing failure prefix)
    _TOOL_HANDLERS = {
        "long_term_memory_save": (("content",), _tool_retain, "Failed to store memory"),
        "long_term_memory_search": (("query",), _tool_recall, "Failed to search memory"),
        "long_term_memory_subject": ((), _tool_subject, "Failed to read memory subjects"),
        "long_term_memory_reflect": (("query",), _tool_reflect, "Failed to reflect"),
        "hindsight_search_pages": (("query",), _tool_search_pages, "Failed to search pages"),
        "hindsight_read_page": (("page_id",), _tool_read_page, "Failed to read page"),
        "hindsight_list_pages": ((), _tool_list_pages, "Failed to list pages"),
        "hindsight_create_page": (("name", "question"), _tool_create_page, "Failed to create page"),
    }

    def handle_tool_call(self, tool_name: str, args: dict, **kwargs) -> str:
        if (
            tool_name not in self._TOOL_HANDLERS
            or (tool_name in _PAGE_READ_TOOLS and not self._page_tools)
            or (tool_name == "long_term_memory_subject" and not getattr(self, "_audience", False))
        ):
            return tool_error(f"Unknown tool: {tool_name}")
        required, handler, failure = self._TOOL_HANDLERS[tool_name]
        for name in required:
            if not args.get(name, ""):
                return tool_error(f"Missing required parameter: {name}")
        try:
            # ensure_ascii=False: escaped CJK costs ~3x the tokens in the tool result (#6561).
            return json.dumps({"result": handler(self, args)}, ensure_ascii=False)
        except Exception as e:
            logger.warning("%s failed: %s", tool_name, e, exc_info=True)
            return tool_error(failure)

    # -- session lifecycle -------------------------------------------------------

    def _flush_buffered_turns(self, label: str) -> None:
        """Queue the buffered turns under the CURRENT session/document ids and their own audience."""
        if not self._session_turns or self._shutting_down.is_set():
            return
        audience = self._buffered_audience
        tokens = [
            (self._turn_said_to_the_agents, self._turn_said_to_the_agents.set(self._buffered_said_to_the_agents)),
            (self._turn_speaker, self._turn_speaker.set(self._buffered_speaker)),
            (self._turn_speaker_groups, self._turn_speaker_groups.set(getattr(self, "_buffered_speaker_groups", self._speaker_groups))),
            (self._turn_speaker_roster, self._turn_speaker_roster.set(getattr(self, "_buffered_speaker_roster", self._speaker_roster))),
            (self._turn_inside, self._turn_inside.set(getattr(self, "_buffered_inside", self._inside))),
            (self._turn_bank_id, self._turn_bank_id.set(getattr(self, "_buffered_bank_id", self._bank_id))),
            (self._turn_platform, self._turn_platform.set(getattr(self, "_buffered_platform", self._effective_platform or self._platform))),
            (self._turn_chat_type, self._turn_chat_type.set(getattr(self, "_buffered_chat_type", self._effective_chat_type or self._chat_type))),
        ]
        try:
            document_id, update_mode = self._resolve_retain_target(self._document_id, audience)
            job = self._make_turn_retain_job(
                list(self._session_turns),
                audience=audience,
                document_id=document_id,
                update_mode=update_mode,
                label=label,
                track_ops=False,
            )
        finally:
            for var, token in reversed(tokens):
                var.reset(token)
        # Same writer queue as sync_turn: FIFO behind queued retains, no two threads
        # racing aretain_batch on one document, shutdown drain intact, and a failed flush
        # resent like any other retain.
        self._enqueue_retain(job)

    def on_session_switch(
        self, new_session_id: str, *, parent_session_id: str = "", reset: bool = False, **kwargs
    ) -> None:
        """Rotate per-session state (/resume, /branch, /reset, /new, compression) so
        writes don't land in the previous session's document. Always: flush buffered
        turns under the OLD ids first (``retain_every_n_turns > 1`` would silently
        lose them), join the in-flight prefetch and drop its result (no stale recall
        for the new session), then set ``_session_id``, mint a fresh ``_document_id``
        and clear the batch buffers. ``reset`` is accepted but unneeded: buffer
        clearing is correct for every switch.

        Without this hook, initialize()-cached state (``_session_id``, ``_document_id``, ``_session_turns``,
        ``_turn_counter``) would keep pointing at the previous session and writes would land in the wrong
        document. See hermes-agent#6672.
        Always update ``_session_id`` so metadata and tags on subsequent retains reflect the active session.
        Always clear the accumulated batch buffers (``_session_turns``, ``_turn_counter``, ``_turn_index``)
        — even for /resume and /branch, the new session's batching must start from zero so an in-flight
        retain doesn't flush under the wrong ``_document_id``. See #1303.
        """
        new_id = str(new_session_id or "").strip()
        if not new_id:
            return

        # 1. Flush buffered turns under the OLD identifiers, resolved BEFORE the
        # rotation (legacy: per-process unique; >=0.5.0: session-scoped + append).
        self._flush_buffered_turns("flush-on-switch")

        # 2. Drain the old session's in-flight prefetch and drop its result.
        self._join_prefetch(_PREFETCH_JOIN_SECONDS)
        with self._prefetch_lock:
            self._prefetch_generation += 1  # a worker still running past the join must not land here
            self._prefetch_result = ""
        self._prefetch_queued = False  # the new session's first turn queues its own recall

        # 3. Rotate to the new session.
        if parent_session_id:
            self._parent_session_id = str(parent_session_id).strip()
        self._session_id, self._document_id = new_id, _mint_document_id(new_id)
        # A {session} bank template names a bank per session: follow the switch.
        # With inside_platforms the bank is the person's, which a session switch does not change.
        if (
            not getattr(self, "_audience", False)
            and self._bank_source == "template"
            and "session" in _template_fields(self._bank_id_template)
        ):
            self._bank_id = self._resolve_template_bank()
            self._write_bank_ids = self._build_write_bank_ids()
        self._session_turns = []
        self._turn_counter = self._turn_index = self._last_retained_turn_count = 0
        # The new session reads session_context afresh: the bank may have changed above, and a
        # mental model refreshed since the last session is picked up here, as the docs promise.
        self._session_context_block = None
        # The new Hermes session is a new Hindsight session; the old one goes idle and saves itself.
        self._session_link, self._session_turn, self._turn_started = None, 0, False
        self._session_run = uuid.uuid4().hex[:8]  # switching back to an earlier session must not reuse its ids
        self._sent_calls = set()
        logger.debug(
            "Hindsight on_session_switch: new_session=%s parent=%s reset=%s doc=%s",
            self._session_id,
            self._parent_session_id,
            reset,
            self._document_id,
        )

    # Hermes pre-compress checkpoint API v2: with compression.checkpoint_required on, Hermes
    # compacts only after on_pre_compress returns, and keeps the full transcript if it raises.
    pre_compress_checkpoint_api_version = 2

    def on_pre_compress(
        self, messages: list[dict[str, Any]], *, require_checkpoint: bool = False, **kwargs: Any
    ) -> str:
        """Best effort: nothing to do, sync_turn already retained these turns. Required: store the
        messages about to be compacted, synchronously, before Hermes drops them; raise on failure."""
        if not require_checkpoint:
            return ""
        if self._writes_disabled:
            raise RuntimeError("Hindsight cannot write from this run, so it cannot checkpoint")
        if getattr(self, "_audience", False):
            # The messages can span audiences (a channel made private mid-session), and one document
            # takes one audience's tag; each turn is already saved under its own by sync_turn.
            raise RuntimeError("With inside_platforms set, a checkpoint would save several audiences under one tag")
        # default=str: an odd value in a message (a multimodal part object) must not raise here, or
        # Hermes would refuse every compression of this conversation for a reason no retry can fix.
        content = json.dumps(
            _clean_messages(messages, tool_outputs=self._retain_tool_outputs), ensure_ascii=False, default=str
        )
        # Same messages -> same document: a retried compaction overwrites, it doesn't duplicate.
        document_id = f"{self._session_id}-checkpoint-{uuid.uuid5(uuid.NAMESPACE_OID, content).hex[:16]}"
        item = self._build_retain_kwargs(
            content,
            context=_with_relayed_note(self._retain_context),
            metadata=self._build_metadata(message_count=len(messages), turn_index=self._turn_index),
            tags=[f"session:{self._session_id}", "checkpoint:pre-compress"],
        )
        # A primary-bank failure raises (Hermes then refuses to compact); extra banks are best effort.
        self._write_to_banks(
            list(self._write_bank_ids),
            lambda bank_id: self._retain_batch(item, bank_id=bank_id, document_id=document_id, retain_async=False),
        )
        return ""

    def _close_client(self) -> None:
        """Both modes now hold a plain ``hindsight_client.Hindsight``, so one aclose on the
        shared loop is the whole story. The old local_embedded branch existed because
        ``HindsightEmbedded.close()`` closed its inner sync client from the calling thread
        ("attached to a different loop" before aiohttp released the session); there is no
        wrapper to unwind any more. The daemon deliberately outlives us — it is shared with
        the hindsight-embed CLI and other profiles' clients.
        """
        self._run_sync(self._client.aclose())

    def _spool_unsent_retains(self) -> None:
        """Write the retains not sent yet (failed, in flight, or still queued) to disk for the
        next session, and say so once (#6915). The one in flight may still land; resending it
        is a replay for an async retain, and a possible second copy beats a lost turn. Async
        retain operations the server has not settled go along, so the next session still asks
        the server to retry one that fails after this process is gone (#7038)."""
        with self._retain_backlog_lock:
            self._unsent_spooled.set()
            unsent = [entry.retain for entry in self._retain_backlog]
            self._retain_backlog = []
        while True:
            try:
                job = self._retain_queue.get_nowait()
            except queue.Empty:
                break
            self._retain_queue.task_done()  # taken here instead of by the writer
            if job is not _WRITER_SENTINEL:
                unsent.append(job)
        with self._pending_retain_ops_lock:
            ops = [
                _UnsettledOp(bank_id=bank_id, operation_id=op_id, retries=retries)
                for (bank_id, op_id), retries in self._unsettled_retain_ops.items()
            ]
            self._unsettled_retain_ops = {}
        if not unsent and not ops:
            return
        if getattr(self, "_audience", False):
            # A spooled conversation would outlive the rules that place it: written into whichever home the
            # process exits in, and sent after its contact was forgotten. So it goes, as before 2.0.0.
            if unsent:
                logger.warning("Nadia long-term memory: %d save(s) not sent before stopping are lost", len(unsent))
            return
        path = self._write_spool_file(unsent, ops)
        if path is None or not unsent:
            return
        msg = f"Nadia long-term memory: {len(unsent)} save(s) not sent yet, will send them next time."
        logger.warning("%s (%s)", msg, path)
        if self._warning_callback is not None:
            with contextlib.suppress(Exception):
                self._warning_callback(msg)

    def _write_spool_file(self, retains: list[_PendingRetain], ops: list[_UnsettledOp]) -> Path | None:
        """Write *retains* and unsettled *ops* to one file the next initialize() sends; None when
        the disk refused it or audience isolation forbids spooling. Owner-only: it holds the user's
        conversation. Past _UNSENT_RETAINS_FILE_LIMIT files the oldest go, so a long outage stays
        bounded (#7038)."""
        if getattr(self, "_audience", False):
            return None
        folder = get_hermes_home().joinpath(*_UNSENT_RETAINS_DIR)
        payload = _SpoolFile(retains=retains, unsettled_ops=ops)
        try:
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                folder.chmod(0o700)  # one an older version made with the umask
            path = folder / f"{time.time_ns()}-{uuid.uuid4().hex[:8]}.json"
            tmp = path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
                f.write(payload.model_dump_json())
            tmp.replace(path)  # a half-written file is never picked up
        except OSError as exc:
            logger.warning("Hindsight could not save %d unsent retain(s), they are lost: %s", len(retains), exc)
            return None
        # Names start with the write time, so sorted is oldest first. A claimed file (one a session
        # could not read, kept for inspection) or a .tmp a crash left behind counts only once it has
        # sat for an hour: a fresh one is being read or written right now. Renaming sets ctime.
        now = time.time()
        try:
            files = sorted(
                f
                for f in folder.iterdir()
                if f.suffix == ".json"
                or ((".claimed-" in f.name or f.suffix == ".tmp") and now - f.stat().st_ctime > _CLAIMED_FILE_MAX_AGE_S)
            )
            excess = files[:-_UNSENT_RETAINS_FILE_LIMIT]
            for old in excess:
                old.unlink(missing_ok=True)
        except OSError as exc:
            # Another session claimed or sent a file while we looked: the file above is written,
            # so skip pruning this time rather than fail the save that got us here.
            logger.debug("Hindsight skipped pruning unsent retains: %s", exc)
            return path
        if excess:
            logger.warning("Hindsight unsent-retains folder is full; deleted the %d oldest file(s)", len(excess))
        return path

    def _resend_unsent_retains(self) -> None:
        """Queue the retains an earlier session could not send before it exited (#6915). Each
        file is claimed by renaming it first, so two sessions starting together never both send it."""
        if getattr(self, "_audience", False):
            return
        folder = get_hermes_home().joinpath(*_UNSENT_RETAINS_DIR)
        for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
            claimed = path.with_suffix(f".claimed-{os.getpid()}-{uuid.uuid4().hex[:8]}")
            try:
                path.rename(claimed)
            except OSError:
                continue  # another session took it
            try:
                raw = json.loads(claimed.read_text(encoding="utf-8"))
                spooled = _SpoolFile.model_validate({"retains": raw} if isinstance(raw, list) else raw)
            # ValueError covers bad JSON and pydantic's ValidationError (any JSON of the wrong shape).
            except (OSError, ValueError) as exc:
                # Left in place under its claimed name: never retried, but there to inspect.
                logger.warning("Hindsight could not read unsent retains in %s, skipping them: %s", claimed, exc)
                continue
            if spooled.retains:
                logger.info(
                    "Hindsight: sending %d memory save(s) left over from an earlier session", len(spooled.retains)
                )
            with self._pending_retain_ops_lock:
                for op in spooled.unsettled_ops:
                    self._unsettled_retain_ops.setdefault((op.bank_id, op.operation_id), op.retries)
            for retain in spooled.retains:
                self._enqueue_retain(retain)
            claimed.unlink(missing_ok=True)  # queued now; a new shutdown spools them again if needed

    def shutdown(self) -> None:
        logger.debug("Hindsight shutdown: stopping writer + waiting for background threads")
        # A chat that ended mid-turn must not keep claiming tool results for its session id.
        with _live_providers_lock:
            _live_providers.discard(self)
        # Ship turns still waiting for the retain_every_n_turns cadence. Skipped on a
        # cadence boundary: overwrite mode keeps every turn buffered, all already sent.
        if self._turn_counter % self._retain_every_n_turns:
            self._flush_buffered_turns("flush-on-shutdown")
        # Stop accepting retain jobs first so late sync_turn() calls are dropped.
        self._shutting_down.set()
        # The writer finishes in-flight work then exits on the sentinel; the
        # bounded join keeps shutdown predictable even if the daemon is wedged.
        if (writer := self._writer_thread) is not None and writer.is_alive():
            self._retain_queue.put(_WRITER_SENTINEL)
            writer.join(timeout=10.0)
            if writer.is_alive():
                logger.warning("Hindsight writer did not stop within 10s")
        self._spool_unsent_retains()
        self._join_prefetch(5.0)
        with self._prefetch_lock:
            self._prefetch_generation += 1
        if self._atexit_registered:
            # The hook holds this provider alive until exit; the gateway makes one per chat session.
            atexit.unregister(self._atexit_shutdown)
            self._atexit_registered = False
        if self._client is not None:
            with contextlib.suppress(Exception):
                self._close_client()
            self._client = None
        # The module-global loop is intentionally NOT stopped: it's shared by every
        # provider in the process (one per gateway chat session); stopping it would
        # strand siblings' aiohttp sessions ("Unclosed client session"). Daemon
        # thread, reclaimed at process exit.


# The module-global background event loop (_loop / _loop_thread) is intentionally NOT stopped here. It is
# shared across every HindsightMemoryProvider instance in the process — the plugin loader creates a new
# provider per AIAgent, and the gateway creates one AIAgent per concurrent chat session. Stopping the loop
# from one provider's shutdown() strands the aiohttp ClientSession + TCPConnector owned by every sibling
# provider on a dead loop, which surfaces as the "Unclosed client session" / "Unclosed connector" warnings
# reported in #11923. The loop runs on a daemon thread and is reclaimed on process exit; per-session cleanup
# happens via self._client.aclose() above.


# Every provider in the process. The gateway runs one per chat, but Hermes keeps one
# transform_tool_result hook per plugin, so the hook picks the provider by session (#7790). Before, the hook
# was the bound method of the provider loaded last, so one chat's tool calls went into another's session.
# Weak, so a chat's provider still goes away with its agent; locked, since chats add theirs from their threads.
_live_providers: "weakref.WeakSet[HindsightMemoryProvider]" = weakref.WeakSet()
_live_providers_lock = threading.Lock()


def _on_tool_result(*args: Any, session_id: str = "", **kwargs: Any) -> str | None:
    """Hermes' ``transform_tool_result`` hook: hands the call to the provider whose turn it is in. A call
    no provider claims (two chats share the session, or an older Hermes names none while several turns
    run) goes nowhere: it still reaches its own session with the turn's end."""
    sid = str(session_id or "").strip()
    with _live_providers_lock:
        live = list(_live_providers)
    running = [p for p in live if p._turn_started and (not sid or p._session_id == sid)]
    return running[0].on_tool_result(*args, **kwargs) if len(running) == 1 else None


def register(ctx) -> None:
    """Register Hindsight as a memory provider plugin."""
    ctx.register_memory_provider(HindsightMemoryProvider())
    # Thoughts from the live session reach the agent on tool results, mid-turn. Older Hermes: no hooks.
    if hasattr(ctx, "register_hook"):
        ctx.register_hook("transform_tool_result", _on_tool_result)
