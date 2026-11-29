"""HTTP transports for the Cloudflare bypass layer.

Each transport sends one POST (or GET) and returns a
``detector.TransportResponse``.  The preferred transport impersonates a real
browser's TLS fingerprint with ``curl_cffi`` (defeating JA3/JA4 checks); when
that library is missing the layer degrades to a plain ``requests`` transport
that still keeps cookies and the User-Agent consistent, and the manager logs
that the fingerprint layer is unavailable.
"""

from __future__ import annotations

import threading
from typing import Any

import requests

from utils.cf_bypass.detector import TransportResponse
from utils.cf_bypass.settings import FALLBACK_USER_AGENT
from utils.sse_stream import (
    consume_stream_text,
    final_stream_text,
    is_streaming_payload,
)

try:  # Optional dependency: TLS fingerprint impersonation
    from curl_cffi import requests as curl_requests

    CURL_CFFI_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the environment
    curl_requests = None
    CURL_CFFI_AVAILABLE = False


# Headers the caller may set per request that must instead stay bound to the
# session identity.  A per-request User-Agent would override the transport's
# UA, breaking the TLS-fingerprint/User-Agent/cf_clearance consistency the
# whole bypass layer depends on (Cloudflare binds the clearance cookie to the
# UA that earned it).
_SESSION_BOUND_HEADERS = ("user-agent",)


def strip_session_bound_headers(headers: dict[str, str] | None) -> dict[str, str]:
    """Drop per-request headers that must stay session-consistent.

    The bypass layer owns the User-Agent: it always matches the active
    impersonation profile (or the stealth browser's harvested UA), on every
    request of the session.  Provider headers such as Authorization and
    Content-Type pass through untouched.
    """
    if not headers:
        return {}
    return {
        key: value
        for key, value in headers.items()
        if str(key).lower() not in _SESSION_BOUND_HEADERS
    }


class TransportError(Exception):
    """A transport-level failure (connection, TLS, timeout)."""


class BaseTransport:
    """One HTTP session bound to a single TLS/UA identity."""

    name = "base"

    def post(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
        cookies: dict[str, str] | None = None,
    ) -> TransportResponse:
        raise NotImplementedError

    def get(
        self,
        url: str,
        headers: dict[str, str],
        timeout: float,
        cookies: dict[str, str] | None = None,
    ) -> TransportResponse:
        raise NotImplementedError

    def current_cookies(self) -> dict[str, str]:
        """Cookies the session currently holds (for persistence)."""
        return {}

    def close(self) -> None:
        pass


class RequestsTransport(BaseTransport):
    """Plain-requests fallback (weakest layer, used without curl_cffi).

    Keeps the User-Agent and cookies fixed for the session's lifetime and
    sends browser-like default headers, which is enough for endpoints that
    only run cheap UA/cookie checks instead of full TLS fingerprinting.
    """

    name = "requests"

    def __init__(self, user_agent: str | None = None) -> None:
        self._session = requests.Session()
        self._user_agent = user_agent or FALLBACK_USER_AGENT
        self._session.headers.update(
            {
                "User-Agent": self._user_agent,
                "Accept": "application/json, text/plain, */*",
                "Accept-Language": "en-US,en;q=0.9",
                "Sec-Fetch-Site": "same-origin",
            }
        )
        self._lock = threading.Lock()

    def _request(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        timeout: float,
        cookies: dict[str, str] | None,
        json_body: dict[str, Any] | None,
    ) -> TransportResponse:
        merged = dict(self._session.headers)
        # Keep the session's User-Agent (it is part of the session identity);
        # a caller UA would desync it from the cookies/fingerprint.
        merged.update(strip_session_bound_headers(headers))
        # SSE streaming: read the body incrementally so bytes keep flowing
        # through Cloudflare's proxy (a silent long generation is cut with
        # HTTP 524 at ~100 s otherwise); the SSE events are reassembled into
        # a normal completion body below. Non-streaming requests keep the
        # exact original call.
        streaming = is_streaming_payload(json_body)
        try:
            with self._lock:
                if streaming:
                    response = self._session.request(
                        method,
                        url,
                        headers=merged,
                        json=json_body,
                        timeout=timeout,
                        cookies=cookies,
                        stream=True,
                    )
                else:
                    response = self._session.request(
                        method,
                        url,
                        headers=merged,
                        json=json_body,
                        timeout=timeout,
                        cookies=cookies,
                    )
        except requests.exceptions.RequestException as e:
            raise TransportError(str(e)) from e
        text = (
            final_stream_text(consume_stream_text(response))
            if streaming
            else response.text
        )
        return TransportResponse(
            response.status_code,
            text,
            dict(response.headers),
        )

    def post(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
        cookies: dict[str, str] | None = None,
    ) -> TransportResponse:
        return self._request("POST", url, headers, timeout, cookies, payload)

    def get(
        self,
        url: str,
        headers: dict[str, str],
        timeout: float,
        cookies: dict[str, str] | None = None,
    ) -> TransportResponse:
        return self._request("GET", url, headers, timeout, cookies, None)

    def current_cookies(self) -> dict[str, str]:
        with self._lock:
            return {c.name: c.value for c in self._session.cookies}

    def close(self) -> None:
        with self._lock:
            self._session.close()


class CurlCffiTransport(BaseTransport):
    """curl_cffi session impersonating a browser's exact TLS fingerprint.

    ``impersonate`` makes libcurl replay a real Chrome/Firefox TLS
    ClientHello (JA3/JA4, HTTP/2 settings, header order), and curl_cffi
    sends the matching User-Agent automatically - never overridden, so the
    UA stays consistent with the fingerprint for every request of the
    session.  The optional ``user_agent`` pins an externally harvested UA
    (stealth browser) instead; the profile must then match its family.
    """

    name = "curl_cffi"

    def __init__(
        self,
        impersonate: str = "chrome",
        user_agent: str | None = None,
        proxy: str | None = None,
    ) -> None:
        if not CURL_CFFI_AVAILABLE:
            raise TransportError(
                "curl_cffi is not installed; install it with: pip install curl_cffi"
            )
        self._impersonate = impersonate
        self._proxy = proxy
        kwargs: dict[str, Any] = {"impersonate": impersonate}
        if proxy:
            kwargs["proxies"] = {"http": proxy, "https": proxy}
        self._session = curl_requests.Session(**kwargs)
        if user_agent:
            # Pin the harvested UA; the profile family must match (Firefox
            # clearance cookies are bound to the Firefox UA that earned them).
            self._session.headers.update({"User-Agent": user_agent})
        self._user_agent = user_agent
        self._lock = threading.Lock()

    @property
    def impersonate(self) -> str:
        return self._impersonate

    def _request(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        timeout: float,
        cookies: dict[str, str] | None,
        json_body: dict[str, Any] | None,
    ) -> TransportResponse:
        # SSE streaming, same rationale as the requests transport: keep bytes
        # flowing so Cloudflare never trips its ~100 s origin idle timeout.
        # curl_cffi needs the body accumulated from iter_content() explicitly
        # (its .text does not read a streamed response); non-streaming
        # requests keep the exact original call.
        streaming = is_streaming_payload(json_body)
        try:
            with self._lock:
                if streaming:
                    response = self._session.request(
                        method,
                        url,
                        headers=strip_session_bound_headers(headers) or None,
                        json=json_body,
                        timeout=timeout,
                        cookies=cookies,
                        stream=True,
                    )
                else:
                    response = self._session.request(
                        method,
                        url,
                        headers=strip_session_bound_headers(headers) or None,
                        json=json_body,
                        timeout=timeout,
                        cookies=cookies,
                    )
        except Exception as e:  # curl_cffi raises its own error types
            raise TransportError(f"{type(e).__name__}: {e}") from e
        text = (
            final_stream_text(consume_stream_text(response))
            if streaming
            else response.text
        )
        return TransportResponse(
            response.status_code,
            text,
            dict(response.headers),
        )

    def post(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
        cookies: dict[str, str] | None = None,
    ) -> TransportResponse:
        return self._request("POST", url, headers, timeout, cookies, payload)

    def get(
        self,
        url: str,
        headers: dict[str, str],
        timeout: float,
        cookies: dict[str, str] | None = None,
    ) -> TransportResponse:
        return self._request("GET", url, headers, timeout, cookies, None)

    def current_cookies(self) -> dict[str, str]:
        try:
            with self._lock:
                jar = self._session.cookies
                return {c.name: c.value for c in jar}
        except Exception:
            return {}

    def close(self) -> None:
        try:
            with self._lock:
                self._session.close()
        except Exception:
            pass


def make_transport(
    profile: str,
    user_agent: str | None,
    proxy: str | None,
) -> BaseTransport:
    """Build the transport for a session profile.

    ``profile == "requests"`` (or a missing curl_cffi install) yields the
    plain-requests fallback; anything else is a curl_cffi impersonation
    target.
    """
    if profile != "requests" and CURL_CFFI_AVAILABLE:
        return CurlCffiTransport(
            impersonate=profile, user_agent=user_agent, proxy=proxy
        )
    return RequestsTransport(user_agent=user_agent)
