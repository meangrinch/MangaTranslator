"""Tests for SSE streaming support (HTTP 524 fix) and retry-status coverage.

Covers:
- ``utils/sse_stream.py`` - SSE detection, stream consumption, chat completion
  reassembly (content merge, finish reason, usage, mid-stream errors, UTF-8).
- ``utils/endpoints/_http.py`` - 408/52x retry coverage on the plain path,
  streaming request/response handling.
- ``utils/endpoints/openai_compatible.py`` - stream payload wiring and the
  automatic non-streaming fallback when a server rejects ``stream``.
- ``utils/cf_bypass/transports.py`` - streaming through the bypass transports.
- ``core/pipeline.py`` - the root-cause surfacing in "All bubbles failed.".
- Settings round-trip for ``openai_compatible_streaming``.
"""

import json

import pytest
import requests

from core.config import TranslationConfig
from utils.cf_bypass.detector import TransportResponse, classify
from utils.cf_bypass.transports import RequestsTransport
from utils.endpoints._http import RETRY_STATUSES, post_with_retries
from utils.endpoints.openai_compatible import (
    _is_streaming_rejection,
    call_openai_compatible_endpoint,
)
from utils.exceptions import TranslationError
from utils.sse_stream import (
    consume_stream_text,
    is_streaming_payload,
    looks_like_sse,
    reassemble_chat_completion,
)


def sse_stream(*chunks, finish="stop", usage=None, done=True):
    """Build an SSE wire text from delta content pieces."""
    lines = [
        'data: {"id":"x1","object":"chat.completion.chunk","created":1,'
        '"model":"gpt-6.2-sol","choices":[{"index":0,"delta":{"role":"assistant"},'
        '"finish_reason":null}]}'
    ]
    for piece in chunks:
        lines.append(
            "data: "
            + json.dumps(
                {
                    "id": "x1",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "gpt-6.2-sol",
                    "choices": [
                        {"index": 0, "delta": {"content": piece}, "finish_reason": None}
                    ],
                }
            )
        )
    lines.append(
        "data: "
        + json.dumps(
            {
                "id": "x1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gpt-6.2-sol",
                "choices": [
                    {"index": 0, "delta": {}, "finish_reason": finish}
                ],
                **({"usage": usage} if usage else {}),
            }
        )
    )
    if done:
        lines.append("data: [DONE]")
    return "\n\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# utils/sse_stream.py
# --------------------------------------------------------------------------


def test_is_streaming_payload():
    assert is_streaming_payload({"stream": True})
    assert is_streaming_payload({"stream": True, "model": "m"})
    assert not is_streaming_payload({"stream": False})
    assert not is_streaming_payload({})
    assert not is_streaming_payload(None)
    assert not is_streaming_payload("stream")


def test_looks_like_sse():
    assert looks_like_sse("data: {...}")
    assert looks_like_sse("\n\ndata: {...}")
    assert not looks_like_sse('{"choices": []}')
    assert not looks_like_sse("")
    assert not looks_like_sse("<html>no events here</html>")


def test_reassemble_merges_deltas_finish_reason_and_usage():
    raw = sse_stream("1. Hello ", "world", usage={"prompt_tokens": 5, "completion_tokens": 4})
    body = json.loads(reassemble_chat_completion(raw))
    assert body["object"] == "chat.completion"
    assert body["model"] == "gpt-6.2-sol"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["choices"][0]["message"]["content"] == "1. Hello world"
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"] == {"prompt_tokens": 5, "completion_tokens": 4}


def test_reassemble_preserves_utf8_and_newlines():
    raw = sse_stream("Halo — ünïcode ✓\n", "baris kedua")
    body = json.loads(reassemble_chat_completion(raw))
    assert body["choices"][0]["message"]["content"] == "Halo — ünïcode ✓\nbaris kedua"


def test_reassemble_carries_midstream_error_event():
    raw = (
        'data: {"error": {"message": "boom mid-stream", "type": "server_error"}}\n\n'
        "data: [DONE]\n"
    )
    body = json.loads(reassemble_chat_completion(raw))
    assert body["error"]["message"] == "boom mid-stream"


def test_reassemble_returns_none_for_non_sse_and_empty_streams():
    assert reassemble_chat_completion("") is None
    assert reassemble_chat_completion('{"choices": []}') is None
    assert reassemble_chat_completion("<html>524 page</html>") is None
    # keep-alive comments only, no events: nothing to reassemble
    assert reassemble_chat_completion(": keep-alive\n\n: keep-alive\n") is None


def test_reassemble_empty_content_stream():
    raw = sse_stream(finish="content_filter")
    body = json.loads(reassemble_chat_completion(raw))
    assert body["choices"][0]["message"]["content"] == ""
    assert body["choices"][0]["finish_reason"] == "content_filter"


class _FakeStreamResponse:
    """A requests/curl_cffi-like streaming response yielding bytes chunks."""

    def __init__(self, text, status_code=200, headers=None):
        self.text_value = text
        self.status_code = status_code
        self.headers = headers or {}
        self.closed = False

    def iter_content(self):
        data = self.text_value.encode("utf-8")
        for i in range(0, len(data), 7):
            yield data[i : i + 7]

    def close(self):
        self.closed = True


def test_consume_stream_text_reads_chunks_utf8_and_closes():
    response = _FakeStreamResponse("héllo — ✓")
    assert consume_stream_text(response) == "héllo — ✓"
    assert response.closed is True


def test_consume_stream_text_falls_back_to_text_attr():
    class NoIter:
        text = "plain body"

    assert consume_stream_text(NoIter()) == "plain body"


# --------------------------------------------------------------------------
# utils/endpoints/_http.py - retry statuses + streaming
# --------------------------------------------------------------------------


def test_retry_statuses_cover_cloudflare_origin_range():
    assert {408, 429, 500, 502, 503, 504, 529} <= RETRY_STATUSES
    assert {520, 521, 522, 523, 524, 525, 526} <= RETRY_STATUSES


def test_bypass_detector_classifies_524_as_retryable_from_cloudflare():
    response = TransportResponse(
        524, "<html>524: A timeout occurred</html>", {"cf-ray": "abc123"}
    )
    outcome, from_cf = classify(response)
    assert outcome.name == "RETRYABLE"
    assert from_cf is True


def test_bypass_detector_classifies_408_as_retryable():
    response = TransportResponse(408, "request timeout")
    outcome, _ = classify(response)
    assert outcome.name == "RETRYABLE"


class _FakeReply:
    """Mimics requests.Response enough for post_with_retries."""

    def __init__(self, status_code, body=None, text=None):
        self.status_code = status_code
        self._body = body
        self._text = text if text is not None else json.dumps(body or {})
        self.headers = {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(response=self)

    def json(self):
        if self._body is None:
            raise json.JSONDecodeError("no body", self._text, 0)
        return self._body

    @property
    def text(self):
        return self._text


class _FakeStreamReply(_FakeReply):
    def __init__(self, sse_text, status_code=200):
        super().__init__(status_code, body=None, text=sse_text)
        self._stream = _FakeStreamResponse(sse_text)

    def iter_content(self):
        yield from self._stream.iter_content()


@pytest.fixture
def net(monkeypatch):
    from types import SimpleNamespace

    state = SimpleNamespace(queue=[], sleeps=[])

    def fake(url, **kwargs):
        reply = state.queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(requests, "post", fake)
    import time as _time

    monkeypatch.setattr(_time, "sleep", state.sleeps.append)
    return state


def test_plain_path_retries_524_then_succeeds(net):
    net.queue = [
        _FakeReply(524, text="<!DOCTYPE html>524 timeout"),
        _FakeReply(200, body={"text": "ok"}),
    ]
    assert (
        post_with_retries(
            "http://x", {}, {}, lambda result: result["text"], label="Test"
        )
        == "ok"
    )
    assert net.sleeps == [1.0]


def test_plain_path_524_exhausts_with_matching_message(net):
    net.queue = [_FakeReply(524, text="cloudflare timeout")] * 3
    with pytest.raises(
        TranslationError, match="Test API HTTP Error: Status 524 after 3 attempts"
    ):
        post_with_retries(
            "http://x", {}, {}, lambda result: result["text"], label="Test",
            max_retries=2,
        )


def test_plain_path_streams_and_reassembles(net):
    raw = sse_stream("1. Hello ", "world")
    net.queue = [_FakeStreamReply(raw)]
    assert (
        post_with_retries(
            "http://x",
            {},
            {"stream": True},
            lambda result: result["choices"][0]["message"]["content"],
            label="Test",
        )
        == "1. Hello world"
    )


def test_plain_path_stream_payload_gets_stream_flag(net):
    seen = {}

    def fake(url, **kwargs):
        seen.update(kwargs)
        reply = _FakeStreamReply(sse_stream("hi"))
        seen["stream"] = kwargs.get("stream")
        return reply

    import time as _time

    net_sleeps = []
    from utils import cancellation as _cancellation  # noqa: F401  (side effect free)

    monkeypatch_sleep = pytest.MonkeyPatch()
    monkeypatch_sleep.setattr(_time, "sleep", net_sleeps.append)
    try:
        import utils.endpoints._http as http_mod

        monkeypatch_sleep.setattr(http_mod.requests, "post", fake)
        result = post_with_retries(
            "http://x",
            {},
            {"stream": True},
            lambda r: r["choices"][0]["message"]["content"],
            label="Test",
        )
        assert result == "hi"
        assert seen["stream"] is True
    finally:
        monkeypatch_sleep.undo()


def test_plain_path_non_streaming_payload_gets_no_stream_flag(net):
    seen = {}

    def fake(url, **kwargs):
        seen.update(kwargs)
        return _FakeReply(200, body={"text": "ok"})

    import utils.endpoints._http as http_mod

    net_monkey = pytest.MonkeyPatch()
    net_monkey.setattr(http_mod.requests, "post", fake)
    try:
        assert (
            post_with_retries(
                "http://x", {}, {}, lambda r: r["text"], label="Test"
            )
            == "ok"
        )
        assert "stream" not in seen
    finally:
        net_monkey.undo()


# --------------------------------------------------------------------------
# utils/endpoints/openai_compatible.py
# --------------------------------------------------------------------------


@pytest.fixture
def post(monkeypatch):
    from types import SimpleNamespace

    fake = SimpleNamespace(
        sent=None, queue=[], body={"choices": [{"message": {"content": "1: Hi"}}]}
    )

    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return fake.queue.pop(0) if fake.queue else fake.body

        @property
        def text(self):
            return json.dumps(fake.queue.pop(0) if fake.queue else fake.body)

    def fake_post(url, json=None, **kwargs):
        fake.sent = json
        reply = fake.queue.pop(0) if fake.queue else None
        if isinstance(reply, Exception):
            raise reply
        return FakeResponse() if reply is None else reply

    monkeypatch.setattr(requests, "post", fake_post)
    return fake


def _raising_reply(status, text):
    class R:
        status_code = status

        def raise_for_status(self):
            raise requests.exceptions.HTTPError(response=self)

        @property
        def text(self):
            return text

    return R()


def test_openai_compatible_sends_stream_true_by_default(post):
    call_openai_compatible_endpoint(
        "http://localhost:1/v1", None, "local-model", [{"text": "go"}], {}
    )
    assert post.sent["stream"] is True


def test_openai_compatible_streaming_disabled_sends_no_flag(post):
    call_openai_compatible_endpoint(
        "http://localhost:1/v1",
        None,
        "local-model",
        [{"text": "go"}],
        {},
        streaming=False,
    )
    assert "stream" not in post.sent


def test_openai_compatible_streaming_falls_back_when_rejected(monkeypatch):
    import utils.endpoints._http as http_mod

    calls = []

    class RejectStream:
        status_code = 400
        headers = {}
        text = "{'error': {'message': 'stream is not supported'}}"

        def raise_for_status(self):
            raise requests.exceptions.HTTPError(response=self)

    class OkReply:
        status_code = 200
        headers = {}

        def __init__(self):
            self._body = {"choices": [{"message": {"content": "1: Hi"}}]}
            self.text = json.dumps(self._body)

        def raise_for_status(self):
            pass

        def json(self):
            return self._body

    def fake_post(url, json=None, **kwargs):
        calls.append(dict(json) if json else json)
        return RejectStream() if len(calls) == 1 else OkReply()

    monkeypatch.setattr(http_mod.requests, "post", fake_post)
    result = call_openai_compatible_endpoint(
        "http://localhost:1/v1", None, "local-model", [{"text": "go"}], {}
    )
    assert result == "1: Hi"
    # First attempt asked to stream, the fallback dropped the flag
    assert calls[0]["stream"] is True
    assert "stream" not in calls[1]


def test_streaming_rejection_detector():
    assert _is_streaming_rejection(
        TranslationError("Status 400: stream is not supported")
    )
    assert not _is_streaming_rejection(TranslationError("Status 400: bad model"))
    assert not _is_streaming_rejection(TranslationError("Status 500: stream boom"))


def test_openai_compatible_streaming_via_real_sse_response(monkeypatch):
    raw = sse_stream("1. Alpha ", "beta")

    class StreamOk:
        status_code = 200

        def raise_for_status(self):
            pass

        def iter_content(self):
            data = raw.encode("utf-8")
            for i in range(0, len(data), 11):
                yield data[i : i + 11]

        def close(self):
            pass

    calls = []

    def fake_post(url, json=None, **kwargs):
        calls.append(json)
        return StreamOk()

    import utils.endpoints._http as http_mod

    monkeypatch.setattr(http_mod.requests, "post", fake_post)
    result = call_openai_compatible_endpoint(
        "http://localhost:1/v1", None, "local-model", [{"text": "go"}], {}
    )
    assert result == "1. Alpha beta"
    assert calls[0]["stream"] is True


# --------------------------------------------------------------------------
# utils/cf_bypass/transports.py - streaming through the bypass transports
# --------------------------------------------------------------------------


def test_requests_transport_streams_and_reassembles():
    raw = sse_stream("trans ", "ported")
    transport = RequestsTransport(user_agent="TestUA/1.0")
    captured = {}

    class FakeSession:
        headers = {}

        def request(self, method, url, headers=None, json=None, timeout=None,
                    cookies=None, stream=False):
            captured["stream"] = stream
            captured["json"] = json
            return _FakeStreamResponse(raw)

    transport._session = FakeSession()
    response = transport.post(
        "https://example.invalid/v1/chat/completions",
        {"Authorization": "Bearer x"},
        {"model": "m", "stream": True},
        30,
    )
    assert captured["stream"] is True
    body = json.loads(response.text)
    assert body["choices"][0]["message"]["content"] == "trans ported"
    assert response.ok


def test_requests_transport_non_streaming_unchanged():
    transport = RequestsTransport(user_agent="TestUA/1.0")
    captured = {}

    class FakeSession:
        headers = {}

        def request(self, method, url, headers=None, json=None, timeout=None,
                    cookies=None, stream=False):
            captured["stream"] = stream
            return _FakeReply(200, body={"ok": True})

    transport._session = FakeSession()
    response = transport.post(
        "https://example.invalid/v1/chat/completions",
        {"Authorization": "Bearer x"},
        {"model": "m"},
        30,
    )
    assert captured["stream"] is False
    assert response.json() == {"ok": True}


# --------------------------------------------------------------------------
# core/pipeline.py - root cause surfacing
# --------------------------------------------------------------------------


def test_all_bubbles_failed_surfaces_last_error():
    from core.config import MangaTranslatorConfig
    from core.pipeline import _translate_or_error_texts

    config = MangaTranslatorConfig(yolo_model_path="dummy.pt")
    config.translation.provider = "OpenAI-Compatible"

    def failing():
        raise TranslationError(
            "OpenAI-Compatible API HTTP Error: Status 524 after 6 attempts: "
            "<html>timeout</html>"
        )

    with pytest.raises(TranslationError, match="Status 524 after 6 attempts"):
        _translate_or_error_texts(
            failing,
            [{"bbox": [0, 0, 1, 1]}],
            2,
            config,
            None,
        )


# --------------------------------------------------------------------------
# Settings round-trip
# --------------------------------------------------------------------------


def test_translation_config_has_streaming_default_on():
    assert TranslationConfig().openai_compatible_streaming is True


def test_call_llm_endpoint_forwards_streaming_flag(monkeypatch):
    """core/services/translation.py must hand the config flag to the endpoint."""
    from core.services import translation as translation_mod

    seen = {}

    def fake_endpoint(*args, **kwargs):
        seen["streaming"] = kwargs.get("streaming")
        seen["base_url"] = kwargs.get("base_url")
        return "1: Hi"

    monkeypatch.setattr(
        translation_mod, "call_openai_compatible_endpoint", fake_endpoint
    )
    config = TranslationConfig(
        provider="OpenAI-Compatible",
        openai_compatible_url="http://localhost:1/v1",
        openai_compatible_api_key="",
        model_name="local-model",
        openai_compatible_streaming=False,
    )
    result = translation_mod._call_llm_endpoint(
        config, [], "go", system_prompt="sys"
    )
    assert result == "1: Hi"
    assert seen["streaming"] is False
    assert seen["base_url"] == "http://localhost:1/v1"

    # Default (streaming on) is forwarded as True
    config2 = TranslationConfig(
        provider="OpenAI-Compatible",
        openai_compatible_url="http://localhost:1/v1",
        model_name="local-model",
    )
    translation_mod._call_llm_endpoint(config2, [], "go")
    assert seen["streaming"] is True


def test_settings_round_trip_preserves_streaming_flag(tmp_path, monkeypatch):
    from ui import settings_manager

    monkeypatch.setattr(settings_manager, "CONFIG_FILE", tmp_path / "config.json")
    settings_manager.save_config(
        {"openai_compatible_streaming": False, "provider": "OpenAI-Compatible"}
    )
    saved = settings_manager.get_saved_settings()
    assert saved["openai_compatible_streaming"] is False

    from ui.ui_models import UIConfigState

    state = UIConfigState.from_dict(saved)
    assert state.provider_settings.openai_compatible_streaming is False

    from ui.ui_models import map_ui_to_backend_config

    mapped = map_ui_to_backend_config(
        state, fonts_base_dir=tmp_path, target_device="cpu", is_batch=False
    )
    assert mapped.translation.openai_compatible_streaming is False
