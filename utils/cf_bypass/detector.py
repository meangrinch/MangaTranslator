"""Cloudflare response classification.

Decides, from status code / headers / body, whether a response is a normal
API reply, a Cloudflare challenge (WAF / Turnstile / managed challenge), a
Cloudflare origin-side error, or a plain provider error.  The bypass manager
uses this to pick the right escalation step.
"""

from __future__ import annotations

from enum import Enum, auto
from typing import Any

# Cloudflare-specific origin failures (proxy could not reach the origin).
# These are retryable, but they often mean the provider is unstable rather
# than that we are blocked, so they count towards session rotation.
CF_ORIGIN_STATUSES = {520, 521, 522, 523, 524, 525, 526}

# Statuses the base HTTP layer already retries (utils/endpoints/_http.py),
# excluding the CF origin range above which is handled separately here.
# Keep in sync with RETRY_STATUSES in utils/endpoints/_http.py.
RETRY_STATUSES = {408, 429, 500, 502, 503, 504, 529}

# Substrings that identify a Cloudflare challenge/interstitial page.  Checked
# case-insensitively against the first slice of the body only.
CHALLENGE_MARKERS = (
    "just a moment",
    "cf-chl",
    "challenge-platform",
    "turnstile",
    "cf-browser-verification",
    "checking your browser",
    "attention required! | cloudflare",
    "you have been blocked",
)

# How much of the body is scanned for markers (challenges are small pages).
_MARKER_SCAN_BYTES = 4096


class Outcome(Enum):
    """What a response means for the bypass strategy."""

    OK = auto()  # 2xx the caller should parse
    CHALLENGE = auto()  # Cloudflare wants a browser (WAF/Turnstile/CAPTCHA)
    RATE_LIMITED = auto()  # 429 backoff, not a challenge
    RETRYABLE = auto()  # transient 5xx / CF origin error, backoff + retry
    FATAL = auto()  # provider rejected the request outright (400/401/404...)


class TransportResponse:
    """Minimal response view shared by every bypass transport.

    Mirrors the handful of ``requests.Response`` attributes the bypass layer
    needs, so transports (curl_cffi, requests, in-browser fetch) look alike.
    """

    def __init__(
        self,
        status_code: int,
        text: str,
        headers: dict[str, str] | None = None,
        cookies: list[dict[str, Any]] | None = None,
        user_agent: str | None = None,
    ) -> None:
        self.status_code = int(status_code)
        self.text = text
        self.headers = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
        # Browser transports only: the page context's cookies and User-Agent
        # at request time, so a successful in-browser fetch can graft its
        # clearance back onto the fast curl_cffi session (see manager).
        self.cookies = cookies
        self.user_agent = user_agent

    @property
    def ok(self) -> bool:
        return 200 <= self.status_code < 300

    def json(self) -> Any:
        import json

        return json.loads(self.text)


def _body_snippet(body: str) -> str:
    return body[:_MARKER_SCAN_BYTES].lower()


def _header(response: TransportResponse, name: str) -> str:
    return response.headers.get(name.lower(), "")


def _looks_like_html(response: TransportResponse) -> bool:
    snippet = _body_snippet(response.text).lstrip()
    return snippet.startswith(("<!doctype", "<html"))


def is_cloudflare_response(response: TransportResponse) -> bool:
    """Whether Cloudflare itself (not the provider) produced this response."""
    if _header(response, "cf-mitigated"):
        return True
    if _header(response, "cf-ray") or _header(response, "server") == "cloudflare":
        return True
    return any(marker in _body_snippet(response.text) for marker in CHALLENGE_MARKERS)


def is_challenge_response(response: TransportResponse) -> bool:
    """Whether the response is an interactive Cloudflare challenge/block page.

    True for:
    - any response carrying ``cf-mitigated: challenge`` (modern CF signal),
    - 403/429/503 with Cloudflare fingerprints (WAF block or interstitial),
    - HTML challenge pages served with an unexpected status (200 included).
    """
    if _header(response, "cf-mitigated"):
        # "challenge", "block" or "captcha" - all need the bypass ladder
        return True

    snippet = _body_snippet(response.text)
    has_markers = any(marker in snippet for marker in CHALLENGE_MARKERS)

    if response.status_code in (403, 429, 503):
        if has_markers:
            return True
        # Cloudflare-fronted host answering 403/503 with HTML, no JSON API error
        return bool(is_cloudflare_response(response) and _looks_like_html(response))

    # Challenge interstitials sometimes come back with status 200, and odd
    # 5xx statuses; the CF origin range (520-526) is an origin failure, not
    # a challenge, no matter what the error page says
    if response.status_code in CF_ORIGIN_STATUSES:
        return False
    return bool(has_markers and (response.status_code == 200 or response.status_code >= 500))


def classify(response: TransportResponse) -> tuple[Outcome, bool]:
    """Classify a response into an Outcome plus a Cloudflare flag.

    Returns:
        (outcome, is_cloudflare): ``is_cloudflare`` says the response came
        from Cloudflare rather than the provider, which the manager uses to
        decide whether session rotation or a stealth solve can help.
    """
    from_cf = is_cloudflare_response(response)

    # Challenge first: interstitials are sometimes served with status 200
    if is_challenge_response(response):
        return (Outcome.CHALLENGE, True)

    if 200 <= response.status_code < 300:
        return (Outcome.OK, from_cf)

    if response.status_code == 429:
        return (Outcome.RATE_LIMITED, from_cf)

    if response.status_code in CF_ORIGIN_STATUSES:
        return (Outcome.RETRYABLE, True)

    if response.status_code in RETRY_STATUSES:
        return (Outcome.RETRYABLE, from_cf)

    return (Outcome.FATAL, from_cf)
