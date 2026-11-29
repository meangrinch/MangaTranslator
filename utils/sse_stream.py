"""Shared SSE (Server-Sent Events) streaming support for chat completions.

Cloudflare-fronted OpenAI-compatible endpoints (and similar reverse proxies)
close the connection with HTTP 524 "A timeout occurred" when the origin stays
silent longer than the proxy's idle window (~100 s). A whole-page translation
request easily generates for that long, so a non-streaming request is killed
mid-generation and the provider bills the wasted tokens.

The fix is the one Cloudflare itself recommends: stream the completion. With
``"stream": true`` the server sends ``text/event-stream`` chunks as tokens are
produced, so bytes keep flowing through the proxy and the idle timeout is
never hit (a 3-minute generation streams through untouched).

This module is deliberately dependency-free and lives beside the other
``utils`` helpers so both HTTP stacks can import it without cycles:

- ``utils/endpoints/_http.py`` (plain requests path),
- ``utils/cf_bypass/transports.py`` (curl_cffi / requests bypass transports),
- ``utils/cf_bypass/stealth.py`` (in-browser fetch fallback),
- ``utils/endpoints/openai_compatible.py`` (payload wiring + stream fallback).

The reassembler converts the SSE wire format back into a synthetic
``chat.completion`` body, so response classification, retry logic and the
``read_chat_reply`` parser keep working unchanged on both streaming and
non-streaming replies.
"""

from __future__ import annotations

import json
from typing import Any

# How many leading non-empty lines to scan when deciding whether a body is SSE.
_SSE_SNIFF_LINES = 5


def is_streaming_payload(payload: Any) -> bool:
    """Whether this JSON payload asks the server to stream its completion."""
    return isinstance(payload, dict) and payload.get("stream") is True


def consume_stream_text(response: Any) -> str:
    """Read a streaming HTTP response fully and return it as UTF-8 text.

    Works for ``requests`` and ``curl_cffi`` responses alike: both expose
    ``iter_content()`` yielding raw bytes. Decoding explicitly as UTF-8 avoids
    the charset misdetection both libraries can otherwise apply to an
    ``text/event-stream`` body (which would mojibake non-ASCII translations).

    The response is always closed, releasing the connection back to the pool.
    Falls back to ``.text`` for objects that do not stream (test fakes).
    """
    iter_content = getattr(response, "iter_content", None)
    if callable(iter_content):
        chunks: list[bytes] = []
        try:
            for chunk in iter_content():
                if chunk:
                    chunks.append(bytes(chunk))
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
        return b"".join(chunks).decode("utf-8", errors="replace")
    return str(getattr(response, "text", "") or "")


def looks_like_sse(raw_text: str) -> bool:
    """Whether a response body is an SSE stream (starts with ``data:`` events)."""
    seen = 0
    for line in raw_text.splitlines():
        if not line.strip():
            continue
        seen += 1
        if seen > _SSE_SNIFF_LINES:
            return False
        if line.startswith("data:"):
            return True
    return False


def _sse_data_events(raw_text: str):
    """Yield the JSON string of every ``data:`` event, skipping ``[DONE]``."""
    for line in raw_text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue  # comments (``: keep-alive``), event names, blanks
        data = line[len("data:"):].strip()
        if not data or data == "[DONE]":
            continue
        yield data


def reassemble_chat_completion(raw_text: str) -> str | None:
    """Turn an SSE chat stream into a synthetic ``chat.completion`` JSON body.

    Merges ``choices[0].delta.content`` fragments into a single
    ``message.content``, keeps the last ``finish_reason`` and ``usage``, and
    carries a mid-stream ``error`` event into the synthetic body so the
    endpoint's error handling reports it as usual.

    Returns None when the text is not an SSE stream (or carries no readable
    events), telling the caller to treat it as a normal response body.
    """
    if not raw_text or not looks_like_sse(raw_text):
        return None

    content_parts: list[str] = []
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    error: Any = None
    stream_meta: dict[str, Any] = {}
    saw_event = False

    for data in _sse_data_events(raw_text):
        try:
            event = json.loads(data)
        except json.JSONDecodeError:
            continue  # keep-alive/garbage lines must not kill the stream read
        if not isinstance(event, dict):
            continue
        saw_event = True
        for key in ("id", "created", "model"):
            if event.get(key) is not None and key not in stream_meta:
                stream_meta[key] = event[key]
        if event.get("error"):
            error = event["error"]
        if isinstance(event.get("usage"), dict) and event["usage"]:
            usage = event["usage"]
        for choice in event.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict):
                piece = delta.get("content")
                if isinstance(piece, str):
                    content_parts.append(piece)
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]

    if not saw_event:
        return None

    if error is not None:
        return json.dumps({"error": error}, ensure_ascii=False)

    completion: dict[str, Any] = {
        "id": stream_meta.get("id"),
        "object": "chat.completion",
        "created": stream_meta.get("created"),
        "model": stream_meta.get("model"),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "".join(content_parts)},
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        completion["usage"] = usage
    return json.dumps(completion, ensure_ascii=False)


def final_stream_text(raw_text: str) -> str:
    """A streaming body's downstream text: the reassembled JSON when possible.

    Falls back to the raw wire text when reassembly does not apply, preserving
    the original body for diagnostics and normal (non-SSE) replies.
    """
    return reassemble_chat_completion(raw_text) or raw_text
