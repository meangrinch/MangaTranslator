import json
import time
from collections.abc import Callable
from typing import Any, TypeVar

import requests

from utils.cancellation import raise_if_cancelled
from utils.cf_bypass import get_bypass_manager
from utils.exceptions import TranslationError
from utils.logging import log_message
from utils.sse_stream import (
    consume_stream_text,
    is_streaming_payload,
    reassemble_chat_completion,
)

T = TypeVar("T")

COMMON_STATUS_HINTS = {
    400: "Check payload",
    401: "Check API key",
    403: "Permission denied, check API key/plan",
}
# Rate limits and transient server overloads (529 is Anthropic's "overloaded"),
# request timeouts (408) and Cloudflare origin failures (520-526 - including 524,
# the "origin timed out" error long LLM generations hit behind Cloudflare).
# Keep in sync with utils/cf_bypass/detector.py (CF_ORIGIN_STATUSES there
# covers 520-526 on the bypass path).
RETRY_STATUSES = {408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 525, 526, 529}


def api_error(error: Any, label: str) -> TranslationError:
    """Build the error to raise for the `error` a response body carries."""
    message = (
        error.get("message", "Unknown error") if isinstance(error, dict) else str(error)
    )
    return TranslationError(f"{label} API returned error: {message}")


def post_with_retries(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    parse: Callable[[dict[str, Any]], T],
    *,
    label: str,
    debug: bool = False,
    timeout: int = 300,
    max_retries: int = 3,
    base_delay: float = 1.0,
    status_hints: dict[int, str] | None = None,
) -> T:
    """
    POST `payload` and return `parse(response_json)`, retrying rate limits (429),
    server overloads (5xx) and connection errors with exponential backoff.

    Args:
        url (str): Endpoint URL.
        headers (Dict[str, str]): Request headers.
        payload (Dict[str, Any]): JSON request body.
        parse (Callable): Turns the JSON response body into the endpoint's return value.
        label (str): Provider name used in log and error messages.
        debug (bool): Whether to print debugging information.
        timeout (int): Request timeout in seconds.
        max_retries (int): Maximum number of retries for rate limiting and connection errors.
        base_delay (float): Initial delay for retries in seconds.
        status_hints (Optional[Dict[int, str]]): Advice appended to the error for a given HTTP status.

    Raises:
        TranslationError: If the call fails after retries, returns a non-429 HTTP error,
                          or `parse` cannot read the response body.
    """
    # Cloudflare bypass: when enabled, the request goes through the bypass
    # manager (TLS impersonation, cookie persistence, stealth escalation).
    # When disabled this is a single boolean check with no overhead.
    bypass_manager = get_bypass_manager()
    if bypass_manager.is_enabled():
        return bypass_manager.post_with_retries(
            url=url,
            headers=headers,
            payload=payload,
            parse=parse,
            label=label,
            debug=debug,
            timeout=timeout,
            max_retries=max_retries,
            base_delay=base_delay,
            status_hints=status_hints,
        )

    # SSE streaming: when the payload asks for a stream (OpenAI-Compatible
    # translations do by default), read the response incrementally. Chunks
    # keep flowing through Cloudflare's proxy, which otherwise cuts silent
    # long generations with HTTP 524 after ~100 s.
    streaming = is_streaming_payload(payload)

    # core/pipeline.py matches on the wording of these errors ("429", "rate limit", ...)
    attempts = max_retries + 1
    for attempt in range(attempts):
        raise_if_cancelled()
        delay = min(base_delay * (2**attempt), 16.0)  # Exponential backoff, max 16s
        can_retry = attempt < max_retries
        log_message(
            f"{label} API request to {url} (attempt {attempt + 1}/{attempts})",
            verbose=debug,
        )
        try:
            # Non-streaming payloads keep the exact original call (no extra
            # kwargs); only a streaming payload adds ``stream=True``.
            if streaming:
                response = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=timeout,
                    stream=True,
                )
            else:
                response = requests.post(
                    url, headers=headers, json=payload, timeout=timeout
                )
            response.raise_for_status()
        except requests.exceptions.HTTPError as e:
            status_code = e.response.status_code
            error_text = e.response.text[:500]
            if status_code not in RETRY_STATUSES:
                reason = f"Status {status_code}: {error_text}"
                hint = (status_hints or {}).get(status_code)
                if hint:
                    reason += f" ({hint})"
                raise TranslationError(f"{label} API HTTP Error: {reason}") from e
            if not can_retry:
                if status_code == 429:
                    raise TranslationError(
                        f"{label} API HTTP Error: Rate limited after {attempts} attempts: {error_text}"
                    ) from e
                raise TranslationError(
                    f"{label} API HTTP Error: Status {status_code} after {attempts} attempts: {error_text}"
                ) from e
            log_message(f"HTTP {status_code}, retrying in {delay:.1f}s", verbose=debug)
        except requests.exceptions.RequestException as e:
            if not can_retry:
                raise TranslationError(
                    f"{label} API Connection Error after retries: {e!s}"
                ) from e
            log_message(
                f"Connection error, retrying in {delay:.1f}s: {e!s}", verbose=debug
            )
        else:
            log_message(f"Processing {label} response", verbose=debug)
            try:
                return parse(_response_json(response, streaming=streaming))
            except (json.JSONDecodeError, KeyError, IndexError, TypeError) as e:
                raise TranslationError(
                    f"Error processing successful {label} API response: {e!s}"
                ) from e
        time.sleep(delay)

    raise TranslationError(
        f"Failed to get response from {label} API after {attempts} attempts."
    )


def _response_json(response: Any, *, streaming: bool) -> Any:
    """The response's JSON body, reassembling an SSE stream when present.

    A server may ignore the ``stream`` request flag and answer with a normal
    JSON body; that body passes through unchanged.
    """
    if not streaming:
        return response.json()
    raw = consume_stream_text(response)
    reassembled = reassemble_chat_completion(raw)
    return json.loads(reassembled if reassembled is not None else raw)
