"""Camoufox stealth layer: solves Cloudflare challenges with a real browser.

Camoufox (https://github.com/daijro/camoufox) is an anti-detect Firefox
build.  This module keeps at most one browser process alive per run, driven
from a dedicated worker thread (playwright's sync API is not thread-safe),
with:

- ``humanize=True`` and human-like mouse/typing curves,
- a single OS identity (``os=["windows"]`` by default) fixed for the whole
  process, so the fingerprint never changes mid-session,
- ``headless=True`` normally, or a full-rendering virtual display
  (``headless="virtual"`` on Linux / a visible window on desktops) when the
  user disables headless mode - needed for GPU/WebGL-heavy checks and for
  solving interactive CAPTCHAs by hand.

The solver harvests ``cf_clearance`` cookies plus the browser's User-Agent
so the cheaper curl_cffi transports can reuse them; it can also execute the
API request inside the live page (``browser_fetch``) as a last-resort
transport whose fingerprint is, by construction, flawless.

Everything here is optional: when ``camoufox`` is not installed the manager
skips this layer and reports what to install.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from utils.cf_bypass.detector import TransportResponse
from utils.cf_bypass.settings import (
    DEFAULT_STEALTH_OS,
    STEALTH_OS_CHOICES,
)
from utils.logging import log_message
from utils.sse_stream import reassemble_chat_completion

try:  # Optional dependency: stealth browser
    from camoufox.sync_api import Camoufox

    CAMOUFOX_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the environment
    Camoufox = None  # type: ignore[assignment]
    CAMOUFOX_AVAILABLE = False

# Longest the caller will wait for a single browser operation to return.
_OP_TIMEOUT_MARGIN = 60.0


class StealthUnavailableError(RuntimeError):
    """The stealth browser cannot be used (missing or failed to launch)."""


@dataclass
class StealthResult:
    """What a successful challenge solve produced."""

    user_agent: str = ""
    cookies: list[dict[str, Any]] = field(default_factory=list)
    solved: bool = False  # Whether a challenge actually cleared


class _Job:
    """One request submitted to the browser worker thread."""

    def __init__(self, fn: Callable[[Any], Any]) -> None:
        self.fn = fn
        self.done = threading.Event()
        self.result: Any = None
        self.error: BaseException | None = None


def _playwright_proxy(proxy: str) -> dict[str, str]:
    """Translate a proxy URL into Playwright's proxy option dict.

    Playwright wants credentials as separate ``username``/``password`` fields
    rather than embedded in the server URL; URLs like
    ``http://user:pass@host:8080`` are split (and percent-escapes decoded)
    accordingly.
    """
    from urllib.parse import unquote, urlsplit

    parts = urlsplit(proxy)
    if parts.scheme and parts.hostname:
        server = f"{parts.scheme}://{parts.hostname}"
        if parts.port:
            server += f":{parts.port}"
    else:
        return {"server": proxy}
    options = {"server": server}
    if parts.username:
        options["username"] = unquote(parts.username)
    if parts.password:
        options["password"] = unquote(parts.password)
    return options


class StealthSolver:
    """Single-flight Camoufox solver driven from its own thread."""

    def __init__(
        self,
        headless: bool = True,
        proxy: str | None = None,
        os_name: str = DEFAULT_STEALTH_OS,
        debug: bool = False,
    ) -> None:
        if not CAMOUFOX_AVAILABLE:
            raise StealthUnavailableError(
                "camoufox is not installed. Install the stealth layer with: "
                "pip install 'camoufox[geoip]' && python -m camoufox fetch"
            )
        if os_name not in STEALTH_OS_CHOICES:
            os_name = DEFAULT_STEALTH_OS
        self._headless = headless
        self._proxy = proxy
        self._os = os_name
        self._debug = debug
        self._jobs: queue.Queue[_Job | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._launch_error: str | None = None
        self._launch_done = threading.Event()
        self._solve_lock = threading.Lock()
        self._closed = False
        self._started = False

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        """Launch the browser worker (idempotent, safe to call repeatedly)."""
        if self._started:
            return
        self._started = True
        self._thread = threading.Thread(
            target=self._worker, name="cf-bypass-stealth", daemon=True
        )
        self._thread.start()
        # Surface launch failures eagerly so callers can fall back
        self._launch_done.wait(timeout=180.0)

    def close(self) -> None:
        """Stop the worker and close the browser."""
        self._closed = True
        if self._thread is not None and self._thread.is_alive():
            self._jobs.put(None)
            self._thread.join(timeout=30.0)
        self._thread = None
        self._started = False

    @property
    def proxy(self) -> str | None:
        return self._proxy

    def alive(self) -> bool:
        return (
            self._thread is not None
            and self._thread.is_alive()
            and not self._closed
            and self._launch_error is None
        )

    # -- public operations ---------------------------------------------------

    def solve(self, url: str, timeout: float, debug: bool = False) -> StealthResult:
        """Open ``url`` and wait for the Cloudflare challenge to clear.

        Navigates with a real browser (humanized input), tries to click
        through Turnstile-style checkboxes when they appear, then returns the
        harvested User-Agent and cookies.  ``timeout`` bounds the wait for
        the challenge to clear.
        """
        # Single-flight: parallel callers wait instead of racing browsers
        with self._solve_lock:
            return self._submit(
                lambda browser: self._solve_in_browser(browser, url, timeout, debug),
                timeout=timeout + _OP_TIMEOUT_MARGIN,
            )

    def browser_fetch(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any] | None,
        timeout: float,
        method: str = "POST",
    ) -> TransportResponse:
        """Run an HTTP request from inside the live browser page's JS context.

        The request inherits the page's full fingerprint (TLS, headers,
        cookies, JS environment), which no standalone client can fake.  The
        response carries the page context's cookies and User-Agent so the
        manager can graft a clearance earned mid-fetch back onto the fast
        curl_cffi session.  ``method="GET"`` supports authenticated GETs
        (model lists) that a plain navigation could not send headers for.
        """
        return self._submit(
            lambda browser: self._fetch_in_browser(
                browser, url, headers, payload, method
            ),
            timeout=timeout + _OP_TIMEOUT_MARGIN,
        )

    def browser_get(self, url: str, timeout: float) -> TransportResponse:
        """GET ``url`` by navigating the browser to it and reading the body.

        Used for light UI fetches (model lists) when the whole request must
        come from the browser context.  JSON bodies render as plain text,
        which ``innerText`` returns verbatim.
        """
        return self._submit(
            lambda browser: self._get_in_browser(browser, url),
            timeout=timeout + _OP_TIMEOUT_MARGIN,
        )

    # -- worker internals ------------------------------------------------------

    def _worker(self) -> None:
        browser = None
        try:
            browser = self._launch_browser()
        except BaseException as e:  # Includes launch option failures
            self._launch_error = f"{type(e).__name__}: {e}"
            log_message(
                f"Cloudflare bypass: stealth browser failed to launch: "
                f"{self._launch_error}",
                always_print=True,
            )
        finally:
            self._launch_done.set()
        try:
            while not self._closed:
                job = self._jobs.get()
                if job is None:
                    break
                if browser is None:
                    job.error = StealthUnavailableError(
                        "stealth browser is not running "
                        f"({self._launch_error or 'closed'})"
                    )
                else:
                    try:
                        job.result = job.fn(browser)
                    except BaseException as e:
                        job.error = e
                job.done.set()
        finally:
            if browser is not None:
                try:
                    browser.__exit__(None, None, None)
                except Exception:
                    pass

    def _launch_browser(self):
        """Launch Camoufox with escalating fallbacks for display and geoip."""
        headless_mode: bool | str = True if self._headless else "virtual"
        kwargs: dict[str, Any] = {
            "headless": headless_mode,
            "humanize": True,
            "os": [self._os],
            "i_know_what_im_doing": True,
        }
        if self._proxy:
            kwargs["proxy"] = _playwright_proxy(self._proxy)
        attempts: list[dict[str, Any]] = [kwargs]
        if headless_mode is not True:
            # Virtual display needs Xvfb; fall back to headless if missing
            headless_variant = dict(kwargs, headless=True)
            attempts.append(headless_variant)
        # geoip makes the fingerprint's locale/timezone match the exit IP;
        # it needs an extra database, so try it first and drop it on failure.
        with_geoip = dict(kwargs, geoip=True)
        attempts.insert(0, with_geoip)

        last_error: Exception | None = None
        for attempt_kwargs in attempts:
            try:
                return Camoufox(**attempt_kwargs).__enter__()
            except Exception as e:
                last_error = e
                log_message(
                    "Cloudflare bypass: stealth launch variant failed "
                    f"(headless={attempt_kwargs.get('headless')!r}, "
                    f"geoip={attempt_kwargs.get('geoip', False)}): {e}",
                    verbose=self._debug,
                )
        raise last_error if last_error else StealthUnavailableError(
            "stealth browser could not launch"
        )

    def _submit(self, fn: Callable[[Any], Any], timeout: float) -> Any:
        """Run ``fn`` on the worker thread and wait for its result."""
        if not self._started:
            self.start()
        if self._launch_error is not None:
            raise StealthUnavailableError(
                f"stealth browser is not available: {self._launch_error}"
            )
        job = _Job(fn)
        self._jobs.put(job)
        if not job.done.wait(timeout=timeout):
            raise StealthUnavailableError(
                f"stealth browser operation timed out after {timeout:.0f}s"
            )
        if job.error is not None:
            raise job.error
        return job.result

    # -- in-browser operations -------------------------------------------------

    def _solve_in_browser(
        self, browser, url: str, timeout: float, debug: bool
    ) -> StealthResult:
        import time as _time

        page = browser.new_page()
        try:
            log_message(
                f"Cloudflare bypass: stealth browser solving challenge at {url}",
                verbose=debug,
            )
            page.goto(url, timeout=max(30_000, int(timeout * 1000) // 2))

            deadline = _time.monotonic() + timeout
            clicked_turnstile = 0
            clean_checks = 0  # Consecutive checks with no challenge showing
            while _time.monotonic() < deadline:
                cookies = {c["name"]: c for c in page.context.cookies()}
                clearance = cookies.get("cf_clearance")
                challenge_visible = self._challenge_still_showing(page)
                if clearance and not challenge_visible:
                    return StealthResult(
                        user_agent=page.evaluate("navigator.userAgent"),
                        cookies=page.context.cookies(),
                        solved=True,
                    )
                if clearance and challenge_visible:
                    # Clearance exists but the interstitial is still up:
                    # give the redirect a moment before concluding
                    page.wait_for_timeout(1000)
                    if not self._challenge_still_showing(page):
                        return StealthResult(
                            user_agent=page.evaluate("navigator.userAgent"),
                            cookies=page.context.cookies(),
                            solved=True,
                        )
                if not challenge_visible:
                    # A host that never challenges (or stopped challenging)
                    # does not need a solve: leave after a short grace period
                    clean_checks += 1
                    if clean_checks >= 3 and not clearance:
                        break
                else:
                    clean_checks = 0
                    # Best effort: click the Turnstile checkbox for the user
                    if clicked_turnstile < 3 and self._try_click_turnstile(page):
                        clicked_turnstile += 1
                page.wait_for_timeout(1500)

            # Timeout or no challenge: return whatever we have (still useful)
            harvested = page.context.cookies()
            return StealthResult(
                user_agent=page.evaluate("navigator.userAgent"),
                cookies=harvested,
                solved=bool(harvested)
                and any(c["name"] == "cf_clearance" for c in harvested),
            )
        finally:
            try:
                page.close()
            except Exception:
                pass

    def _challenge_still_showing(self, page) -> bool:
        try:
            content = page.content()[:4096].lower()
        except Exception:
            return False
        return any(
            marker in content
            for marker in (
                "just a moment",
                "challenge-platform",
                "turnstile",
                "checking your browser",
                "verify you are human",
            )
        )

    def _try_click_turnstile(self, page) -> bool:
        """Click the Turnstile checkbox / verify button when it is present."""
        selectors = [
            "label:has-text('Verify you are human')",
            "input[type='checkbox']",
            "[id*='turnstile'] label",
            ".cf-turnstile",
        ]
        for selector in selectors:
            try:
                locator = page.locator(selector).first
                if locator.count() == 0:
                    continue
                if locator.is_visible():
                    locator.click(timeout=2000)
                    page.wait_for_timeout(1500)
                    return True
            except Exception:  # noqa: S112 - best-effort clicking, try the next
                continue
        # The widget often sits inside a cross-origin iframe
        try:
            for frame in page.frames:
                if "challenges.cloudflare.com" not in (frame.url or ""):
                    continue
                for selector in ("input[type='checkbox']", "label", ".ctp-checkbox-label"):
                    locator = frame.locator(selector).first
                    if locator.count() > 0:
                        locator.click(timeout=2000)
                        page.wait_for_timeout(1500)
                        return True
        except Exception:
            pass
        return False

    def _get_in_browser(self, browser, url: str) -> TransportResponse:
        """Navigate to ``url`` and read status, headers and body text."""
        page = browser.new_page()
        try:
            response = page.goto(url, timeout=60_000, wait_until="domcontentloaded")
            status = response.status if response is not None else 0
            headers = dict(response.headers) if response is not None else {}
            body = page.evaluate(
                "() => document.body ? document.body.innerText : ''"
            )
            return TransportResponse(status, body or "", headers)
        finally:
            try:
                page.close()
            except Exception:
                pass

    def _fetch_in_browser(
        self,
        browser,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any] | None,
        method: str = "POST",
    ) -> TransportResponse:
        """Run fetch() inside a page on the target origin."""
        import json as _json

        page = browser.new_page()
        try:
            # Land on the origin first so the fetch is same-origin and the
            # browser's cookies apply (a JSON error body is fine to land on)
            origin = url.split("/", 3)
            origin_url = "/".join(origin[:3]) or url
            try:
                page.goto(origin_url, timeout=30_000, wait_until="domcontentloaded")
            except Exception:
                pass  # The page state is enough; fetch still carries cookies

            # The bypass layer owns the User-Agent; browsers refuse to set it
            # in fetch() anyway (forbidden header), so strip it defensively.
            safe_headers = {
                str(k): v
                for k, v in (headers or {}).items()
                if str(k).lower() != "user-agent"
            }
            header_json = _json.dumps(safe_headers)
            body_json = _json.dumps(payload) if payload is not None else None
            verb = "GET" if str(method).upper() == "GET" else "POST"
            script = """
            async ([url, headers, body, verb]) => {
                const response = await fetch(url, {
                    method: verb,
                    headers: JSON.parse(headers),
                    body: body === null ? undefined : body,
                    credentials: 'include',
                });
                const text = await response.text();
                const headersOut = {};
                response.headers.forEach((v, k) => { headersOut[k] = v; });
                return {status: response.status, text: text, headers: headersOut};
            }
            """
            result = page.evaluate(script, [url, header_json, body_json, verb])
            # Harvest the live identity so the fast transports can take over
            # on the next request once the clearance is grafted.
            cookies: list[dict[str, Any]] = []
            user_agent: str | None = None
            try:
                cookies = page.context.cookies()
                user_agent = page.evaluate("navigator.userAgent")
            except Exception:
                pass
            # An SSE streaming payload answers with the raw event-stream wire
            # text; the browser buffered it while bytes kept flowing (so the
            # proxy stayed warm). Reassemble it into a normal completion body
            # so classification and parsing downstream work unchanged.
            body_text = str(result.get("text", "") or "")
            reassembled = reassemble_chat_completion(body_text)
            if reassembled is not None:
                body_text = reassembled
            return TransportResponse(
                result.get("status", 0),
                body_text,
                result.get("headers", {}),
                cookies=cookies or None,
                user_agent=user_agent,
            )
        finally:
            try:
                page.close()
            except Exception:
                pass
