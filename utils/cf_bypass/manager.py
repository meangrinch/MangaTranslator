"""The Cloudflare bypass manager: layered strategy and session lifecycle.

One process-wide :class:`CloudflareBypassManager` instance (see
``get_bypass_manager``) owns the bypass layer.  ``post_with_retries`` in
``utils/endpoints/_http.py`` delegates every provider request here while the
bypass is enabled; with the bypass off that function never touches this
module beyond a boolean check, so the standard requests path keeps its exact
behaviour and overhead.

Layered strategy (mode "auto"), applied per endpoint host:

1. **TLS fingerprint layer** - curl_cffi session impersonating a real
   browser's ClientHello (JA3/JA4, HTTP/2 frame settings), with the matching
   User-Agent kept for the whole session and Cloudflare cookies
   (``cf_clearance``, ``__cf_bm``) persisted to disk and reused.
2. **Session rotation** - on repeated challenges the session moves to the
   next impersonation profile, drops stale cookies and advances to the next
   configured proxy (IP rotation), with randomized backoff in between.
3. **Stealth solve** - a Camoufox browser (humanize=True, fixed OS identity)
   opens the endpoint, clears the challenge, and its clearance cookie plus
   User-Agent are grafted onto the curl_cffi session (Firefox profile, since
   the clearance is UA-bound).
4. **In-browser fetch** - if even the grafted session keeps getting
   challenged, the request itself runs inside the live browser page via
   ``fetch()``, which carries a flawless fingerprint by construction.  A
   successful in-browser fetch grafts the page's cookies/UA back onto the
   session so later requests return to the fast transports.  On the final
   retry of a challenged call the stealth browser gets one last-chance solve
   before the host is paused.

The bypass layer owns the User-Agent: per-request UA headers are stripped so
the UA, TLS fingerprint and ``cf_clearance`` cookie stay bound to one
identity for the whole session (see ``transports.strip_session_bound_headers``).

Repeated failure escalates a per-host cooldown (fail fast, never spam an
endpoint that already blocked this client), and every wait honours user
cancellation.
"""

from __future__ import annotations

import json
import random
import threading
import time
from collections.abc import Callable
from typing import Any, TypeVar
from urllib.parse import urlsplit

from utils.cancellation import raise_if_cancelled
from utils.cf_bypass.detector import (
    Outcome,
    TransportResponse,
    classify,
)
from utils.cf_bypass.settings import (
    BACKOFF_JITTER,
    BLOCK_COOLDOWN_LADDER,
    FIREFOX_PROFILES,
    MAX_BACKOFF_SECONDS,
    STEALTH_OS_CHOICES,
    BypassSettings,
)
from utils.cf_bypass.state import HostSession, StateStore
from utils.cf_bypass.transports import (
    CURL_CFFI_AVAILABLE,
    BaseTransport,
    TransportError,
    make_transport,
)
from utils.exceptions import TranslationError
from utils.logging import log_message

try:  # Optional dependency: stealth browser
    from utils.cf_bypass.stealth import (
        StealthSolver,
        StealthUnavailableError,
    )

    STEALTH_AVAILABLE = True
except ImportError:  # pragma: no cover - camoufox pulls playwright
    StealthSolver = None  # type: ignore[assignment]
    StealthUnavailableError = RuntimeError  # type: ignore[assignment,misc]
    STEALTH_AVAILABLE = False

T = TypeVar("T")

# A stealth solve run at most this recently makes waiting threads reuse it
# instead of launching a second browser solve for the same host.
_SOLVE_REUSE_WINDOW = 45.0


def _jittered_delay(base_delay: float, attempt: int) -> float:
    """Exponential backoff with random jitter (never retry in lockstep)."""
    delay = min(base_delay * (2**attempt), MAX_BACKOFF_SECONDS)
    return delay * random.uniform(*BACKOFF_JITTER)


def _sleep_interruptible(seconds: float) -> None:
    """Sleep in small chunks so user cancellation is honoured promptly."""
    deadline = time.monotonic() + max(0.0, seconds)
    while True:
        raise_if_cancelled()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.25, remaining))


class _HostRuntime:
    """In-memory runtime state for one endpoint host."""

    def __init__(self, session: HostSession) -> None:
        self.session = session
        self.transport: BaseTransport | None = None
        self.transport_generation = -1
        self.send_lock = threading.Lock()
        self.solve_lock = threading.Lock()
        self.last_solve_at = 0.0
        self.use_browser_fetch = False

    def reset_transport(self) -> None:
        transport, self.transport = self.transport, None
        self.transport_generation = -1
        if transport is not None:
            try:
                transport.close()
            except Exception:
                pass


class CloudflareBypassManager:
    """Coordinates the bypass layers for all translation provider requests."""

    def __init__(self, state_store: StateStore | None = None) -> None:
        self._settings = BypassSettings()
        self._debug = False
        self._lock = threading.RLock()
        self._state_store = state_store if state_store is not None else StateStore()
        self._runtimes: dict[str, _HostRuntime] = {}
        self._stealth: Any = None  # StealthSolver, lazily created
        self._stealth_launched_with_proxy: str | None = None
        # Fixed for the whole process: the stealth browser never changes its
        # OS identity mid-session.
        self._stealth_os = random.choice(STEALTH_OS_CHOICES)
        self._warned_no_curl = False

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    @property
    def settings(self) -> BypassSettings:
        with self._lock:
            return self._settings

    def is_enabled(self) -> bool:
        """Whether requests should be routed through the bypass layer.

        Kept as a cheap method call: the disabled path of
        ``post_with_retries`` polls this on every request.
        """
        return self._settings.enabled

    def configure(self, settings: BypassSettings, debug: bool = False) -> None:
        """Apply new settings; resets live sessions when the identity changes.

        Idempotent: identical settings are a no-op, so callers can invoke it
        before every request cheaply.
        """
        with self._lock:
            if settings == self._settings and debug == self._debug:
                return
            changed = settings != self._settings
            self._settings = settings
            self._debug = debug
            if not changed:
                return
            if not settings.enabled or not settings.allows_stealth:
                self._close_stealth_locked()
            # Transports hold the old proxy/identity; rebuild lazily
            for runtime in self._runtimes.values():
                runtime.reset_transport()

    def close(self) -> None:
        """Tear down all sessions and the stealth browser."""
        with self._lock:
            self._close_stealth_locked()
            for runtime in self._runtimes.values():
                runtime.reset_transport()
            self._runtimes.clear()

    # ------------------------------------------------------------------
    # Public request entry points
    # ------------------------------------------------------------------

    def post_with_retries(
        self,
        *,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        parse: Callable[[dict[str, Any]], T],
        label: str,
        debug: bool = False,
        timeout: int = 300,
        max_retries: int = 3,
        base_delay: float = 1.0,
        status_hints: dict[int, str] | None = None,
    ) -> T:
        """Bypass-aware twin of ``utils.endpoints._http.post_with_retries``.

        Keeps the base function's error message contract (status codes and
        the phrases ``core/pipeline.py`` matches on) while adding Cloudflare
        challenge handling, session rotation and stealth escalation.
        """
        host = urlsplit(url).netloc or url
        runtime = self._runtime_for(host)
        attempts = max_retries + 1
        hints = status_hints or {}
        # One extra stealth-solve chance on the final attempt, used at most
        # once per call so the escalation stays bounded.
        last_chance_solve_used = False

        attempt = 0
        while attempt < attempts:
            raise_if_cancelled()
            self._check_block(runtime, label)

            log_message(
                f"{label} API request to {url} via Cloudflare bypass "
                f"(attempt {attempt + 1}/{attempts})",
                verbose=debug,
            )
            try:
                response = self._send(runtime, url, headers, payload, timeout, debug)
            except TransportError as e:
                if attempt >= max_retries:
                    raise TranslationError(
                        f"{label} API Connection Error after retries: {e!s}"
                    ) from e
                log_message(
                    f"Connection error, retrying: {e!s}", verbose=debug
                )
                _sleep_interruptible(_jittered_delay(base_delay, attempt))
                attempt += 1
                continue

            outcome, from_cf = classify(response)

            if outcome is Outcome.OK:
                self._on_success(runtime, response)
                log_message(f"Processing {label} response", verbose=debug)
                try:
                    return parse(response.json())
                except (json.JSONDecodeError, KeyError, IndexError, TypeError) as e:
                    # 200 + challenge markers were classified earlier, so
                    # this is a provider-side body problem: same wording as
                    # the base layer
                    raise TranslationError(
                        f"Error processing successful {label} API response: {e!s}"
                    ) from e

            if outcome is Outcome.FATAL:
                reason = f"Status {response.status_code}: {response.text[:500]}"
                hint = hints.get(response.status_code)
                if hint:
                    reason += f" ({hint})"
                self._remember_failure(runtime, response)
                raise TranslationError(f"{label} API HTTP Error: {reason}")

            if outcome is Outcome.RATE_LIMITED:
                self._remember_failure(runtime, response)
                if attempt >= max_retries:
                    raise TranslationError(
                        f"{label} API HTTP Error: Rate limited after "
                        f"{attempts} attempts: {response.text[:500]}"
                    )
                log_message(
                    f"HTTP {response.status_code}, retrying in "
                    f"{_jittered_delay(base_delay, attempt):.1f}s",
                    verbose=debug,
                )
                _sleep_interruptible(_jittered_delay(base_delay, attempt))
                attempt += 1
                continue

            if outcome is Outcome.RETRYABLE:
                self._remember_failure(runtime, response)
                if attempt >= max_retries:
                    raise TranslationError(
                        f"{label} API HTTP Error: Status {response.status_code} "
                        f"after {attempts} attempts: {response.text[:500]}"
                    )
                # Cloudflare origin errors (520-526) often clear after a
                # session/IP change; rotate every other retry
                if from_cf and (attempt + 1) % 2 == 0:
                    self._rotate_session(runtime, reason="origin error")
                log_message(
                    f"HTTP {response.status_code} (Cloudflare={from_cf}), "
                    f"retrying in {_jittered_delay(base_delay, attempt):.1f}s",
                    verbose=debug,
                )
                _sleep_interruptible(_jittered_delay(base_delay, attempt))
                attempt += 1
                continue

            # Outcome.CHALLENGE.  On the final permitted attempt, give the
            # stealth browser one last chance (it may not have been reached
            # yet when retries are scarce) before pausing the endpoint.
            if (
                attempt >= max_retries
                and not last_chance_solve_used
                and self._settings.allows_stealth
                and not runtime.session.has_clearance()
            ):
                last_chance_solve_used = True
                if self._stealth_solve(runtime, url, debug):
                    # Grafted identity deserves one bonus attempt; if the
                    # challenge persists after it, the host gets paused.
                    attempts += 1
                    log_message(
                        "Cloudflare challenge persisted on the final attempt; "
                        "stealth solve grafted a clearance, retrying once more",
                        verbose=debug,
                    )
                    _sleep_interruptible(_jittered_delay(base_delay, attempt))
                    attempt += 1
                    continue

            delay = self._handle_challenge(
                runtime, url, response, attempt, max_retries, base_delay, label, debug
            )
            _sleep_interruptible(delay)
            attempt += 1

        raise TranslationError(
            f"Failed to get response from {label} API after {attempts} attempts."
        )

    def get_json(
        self,
        url: str,
        headers: dict[str, str],
        timeout: int = 20,
        label: str = "Model list",
    ) -> dict[str, Any]:
        """GET ``url`` and return the parsed JSON, bypass-aware.

        A light-weight flow for UI-side fetches (e.g. the OpenAI-Compatible
        ``/models`` list): two plain attempts, then one session rotation,
        then one stealth solve, then a clear error.
        """
        host = urlsplit(url).netloc or url
        runtime = self._runtime_for(host)
        last_error = "unknown error"
        for attempt in range(4):
            raise_if_cancelled()
            self._check_block(runtime, label, quiet=True)
            try:
                response = self._send(
                    runtime, url, headers, None, timeout, self._debug, method="GET"
                )
            except TransportError as e:
                last_error = str(e)
                _sleep_interruptible(_jittered_delay(1.0, attempt))
                continue
            outcome, _ = classify(response)
            if outcome is Outcome.OK:
                self._on_success(runtime, response)
                try:
                    return response.json()
                except json.JSONDecodeError as e:
                    raise RuntimeError(
                        f"{label}: invalid JSON from {url}: {e}"
                    ) from e
            last_error = f"HTTP {response.status_code}: {response.text[:200]}"
            if outcome is Outcome.CHALLENGE:
                if attempt == 1:
                    self._rotate_session(runtime, reason="challenge")
                elif attempt == 2:
                    self._stealth_solve(runtime, url, self._debug)
            _sleep_interruptible(_jittered_delay(1.0, attempt))
        raise RuntimeError(f"{label}: Cloudflare bypass could not fetch {url}: {last_error}")

    # ------------------------------------------------------------------
    # Sending
    # ------------------------------------------------------------------

    def _send(
        self,
        runtime: _HostRuntime,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any] | None,
        timeout: float,
        debug: bool,
        method: str = "POST",
    ) -> TransportResponse:
        """Send one request through the session's current transport."""
        with self._lock:
            settings = self._settings
            proxy = self._proxy_for(runtime.session)
            use_browser = (
                settings.mode == "stealth"
                or (runtime.use_browser_fetch and settings.allows_stealth)
            )

        if use_browser:
            solver = self._ensure_stealth(proxy, debug)
            if solver is not None:
                # The stealth browser is the transport itself
                if method == "GET":
                    if headers:
                        # Authenticated GETs (model lists) need the headers, so
                        # run a same-origin fetch() instead of a navigation
                        return solver.browser_fetch(
                            url, headers, None, timeout, method="GET"
                        )
                    return solver.browser_get(url, timeout)
                return solver.browser_fetch(url, headers, payload or {}, timeout)
            # Stealth unavailable and requested: fall through to the normal
            # transport with a loud warning rather than failing outright

        transport = self._transport_for(runtime, proxy)
        cookies = runtime.session.cookie_jar()
        try:
            if method == "GET":
                response = transport.get(url, headers, timeout, cookies=cookies)
            else:
                response = transport.post(
                    url, headers, payload or {}, timeout, cookies=cookies
                )
        finally:
            self._sync_transport_cookies(runtime, transport)
        return response

    def _proxy_for(self, session: HostSession) -> str | None:
        """The proxy for this session, robust to a shrunken proxy list.

        The user can trim ``cf_bypass_proxies`` at any time while a stored
        session still points past the end of the new list; wrapping the index
        keeps that a rotation instead of a crash.
        """
        with self._lock:
            proxies = self._settings.proxies
        if not proxies:
            return None
        return proxies[session.proxy_index % len(proxies)]

    def _transport_for(self, runtime: _HostRuntime, proxy: str | None) -> BaseTransport:
        """Return the live transport, rebuilding it on identity changes."""
        with self._lock:
            session = runtime.session
            if (
                runtime.transport is not None
                and runtime.transport_generation == session.generation
            ):
                return runtime.transport
            if runtime.transport is not None:
                runtime.reset_transport()
            if (
                not CURL_CFFI_AVAILABLE
                and not self._warned_no_curl
                and self._settings.enabled
            ):
                self._warned_no_curl = True
                log_message(
                    "Cloudflare bypass: curl_cffi is not installed; using plain "
                    "requests without TLS fingerprint impersonation. Install "
                    "with: pip install curl_cffi",
                    always_print=True,
                )
            transport = make_transport(session.profile, session.user_agent, proxy)
            runtime.transport = transport
            runtime.transport_generation = session.generation
            return transport

    def _sync_transport_cookies(self, runtime: _HostRuntime, transport: BaseTransport) -> None:
        """Fold cookies the transport received back into the session state."""
        try:
            current = transport.current_cookies()
        except Exception:
            return
        if not current:
            return
        stored = {c.name: c for c in runtime.session.cookies}
        changed = any(
            name not in stored or stored[name].value != value
            for name, value in current.items()
            if name in ("cf_clearance", "__cf_bm", "cf_chl", "__cfruid")
        )
        if changed:
            records = runtime.session.harvest_relevant(
                [
                    {"name": name, "value": value, "expires": None}
                    for name, value in current.items()
                ]
                + [c.__dict__ for c in runtime.session.cookies]
            )
            runtime.session.set_cookies(records)
            self._persist(runtime)

    # ------------------------------------------------------------------
    # Challenge escalation
    # ------------------------------------------------------------------

    def _handle_challenge(
        self,
        runtime: _HostRuntime,
        url: str,
        response: TransportResponse,
        attempt: int,
        max_retries: int,
        base_delay: float,
        label: str,
        debug: bool,
    ) -> float:
        """Escalate after a Cloudflare challenge; returns the delay to sleep."""
        session = runtime.session
        session.consecutive_challenges += 1
        session.last_status = response.status_code
        session.last_error_text = response.text[:500]
        challenges = session.consecutive_challenges

        if attempt >= max_retries:
            # Ladder exhausted: block the host so we stop hammering it
            level = min(session.block_level, len(BLOCK_COOLDOWN_LADDER) - 1)
            cooldown = BLOCK_COOLDOWN_LADDER[level]
            session.register_block(cooldown)
            session.block_level += 1
            self._persist(runtime)
            log_message(
                f"Cloudflare challenge persisted after {attempt + 1} attempts; "
                f"pausing {session.host} for {cooldown:.0f}s",
                verbose=debug,
                always_print=True,
            )
            raise TranslationError(
                f"{label} API HTTP Error: Status {response.status_code} after "
                f"{attempt + 1} attempts: Cloudflare challenge could not be "
                f"bypassed; pausing this endpoint for {cooldown:.0f}s. "
                f"{response.text[:300]}"
            )

        delay = _jittered_delay(base_delay, attempt)

        if challenges % 3 == 1:
            # First challenge of a streak: plain retry (often transient)
            log_message(
                f"Cloudflare challenge (HTTP {response.status_code}), retrying "
                f"in {delay:.1f}s",
                verbose=debug,
            )
            return delay
        if challenges % 3 == 2:
            # Second: rotate the session identity (TLS profile + proxy IP)
            self._rotate_session(runtime, reason="challenge")
            log_message(
                f"Cloudflare challenge again; rotated session to profile "
                f"{session.profile}, retrying in {delay:.1f}s",
                verbose=debug,
            )
            return delay

        # Third and beyond: escalate to the stealth browser
        applied = self._stealth_solve(runtime, url, debug)
        if applied:
            log_message(
                f"Stealth solve succeeded; clearance grafted onto session "
                f"(profile {session.profile}), retrying in {delay:.1f}s",
                verbose=debug,
            )
            return delay

        # Stealth solve unavailable/failed. In modes that allow a browser,
        # route the next attempt through the live browser page; the
        # curl_cffi-only mode keeps rotating instead, as promised.
        if self._settings.allows_stealth:
            proxy = self._proxy_for(runtime.session)
            if self._ensure_stealth(proxy, debug) is not None:
                runtime.use_browser_fetch = True
                log_message(
                    "Stealth solve did not yield a clearance; routing the next "
                    "request through the stealth browser page",
                    verbose=debug,
                )
                return delay
        self._rotate_session(runtime, reason="challenge (no stealth)")
        return delay

    def _stealth_solve(self, runtime: _HostRuntime, url: str, debug: bool) -> bool:
        """Run a Camoufox solve and graft the clearance onto the session.

        Returns True when fresh cookies/UA were applied.  Serialized per host
        so a burst of challenged requests triggers at most one browser solve;
        threads arriving while a recent solve is still warm reuse it.
        """
        if not self._settings.allows_stealth:
            return False
        with runtime.solve_lock:
            if time.monotonic() - runtime.last_solve_at < _SOLVE_REUSE_WINDOW:
                return runtime.session.has_clearance()
            proxy = self._proxy_for(runtime.session)
            solver = self._ensure_stealth(proxy, debug)
            if solver is None:
                return False
            try:
                result = solver.solve(
                    url, timeout=float(self._settings.stealth_timeout), debug=debug
                )
            except StealthUnavailableError as e:
                log_message(
                    f"Cloudflare bypass: stealth solver unavailable: {e}",
                    always_print=True,
                )
                return False
            except Exception as e:
                log_message(
                    f"Cloudflare bypass: stealth solve failed: {e}", verbose=debug
                )
                return False
            finally:
                runtime.last_solve_at = time.monotonic()

            session = runtime.session
            if result and result.cookies:
                session.user_agent = result.user_agent or session.user_agent
                session.set_cookies(session.harvest_relevant(result.cookies))
                # The clearance is bound to the browser's UA: Firefox family
                session.profile = FIREFOX_PROFILES[0]
                session.generation += 1
                runtime.reset_transport()
                runtime.use_browser_fetch = False
                self._persist(runtime)
                return True
            return False

    def _rotate_session(self, runtime: _HostRuntime, reason: str) -> None:
        """New TLS profile, fresh cookies, next proxy (IP rotation)."""
        with self._lock:
            proxy_count = len(self._settings.proxies)
        session = runtime.session
        session.next_proxy_index(proxy_count)
        profile = session.rotate_profile()
        runtime.reset_transport()
        runtime.use_browser_fetch = False
        self._persist(runtime)
        log_message(
            f"Cloudflare bypass: rotated session for {session.host} "
            f"({reason}; profile={profile}, proxy_index={session.proxy_index})"
        )

    # ------------------------------------------------------------------
    # Bookkeeping
    # ------------------------------------------------------------------

    def _on_success(
        self, runtime: _HostRuntime, response: TransportResponse | None = None
    ) -> None:
        """Reset challenge bookkeeping; graft browser identity when present.

        A successful in-browser ``fetch()`` carries the stealth page's cookies
        and User-Agent on the response; grafting them onto the session (and
        dropping ``use_browser_fetch`` once a clearance exists) sends the next
        requests back through the fast curl_cffi transport instead of keeping
        every request inside the slow browser.
        """
        session = runtime.session
        grafted = False
        if response is not None and getattr(response, "cookies", None):
            records = session.harvest_relevant(response.cookies)
            if records:
                new_names = {r.name for r in records}
                merged = records + [
                    c for c in session.cookies if c.name not in new_names
                ]
                session.set_cookies(merged)
                user_agent = getattr(response, "user_agent", None)
                if user_agent:
                    session.user_agent = user_agent
                    if "Firefox/" in user_agent:
                        # Camoufox is Firefox-based; the clearance is UA-bound
                        session.profile = FIREFOX_PROFILES[0]
                    session.generation += 1
                    runtime.reset_transport()
                grafted = True
            if session.has_clearance():
                runtime.use_browser_fetch = False
        if session.consecutive_challenges or session.block_level or grafted:
            session.consecutive_challenges = 0
            session.block_level = 0
            session.blocked_until = 0.0
            self._persist(runtime)

    def _remember_failure(
        self, runtime: _HostRuntime, response: TransportResponse
    ) -> None:
        runtime.session.last_status = response.status_code
        runtime.session.last_error_text = response.text[:500]
        self._persist(runtime)

    def _check_block(self, runtime: _HostRuntime, label: str, quiet: bool = False) -> None:
        """Fail fast while a host is in cooldown instead of spamming it."""
        remaining = runtime.session.blocked_remaining()
        if remaining <= 0:
            return
        session = runtime.session
        message = (
            f"{label} API HTTP Error: Cloudflare protection is blocking this "
            f"endpoint; requests paused for {remaining:.0f}s longer "
            f"(last: Status {session.last_status}). "
            f"{session.last_error_text[:200]}"
        )
        if not quiet:
            log_message(
                f"Cloudflare block active on {session.host} "
                f"({remaining:.0f}s remaining); failing fast",
                always_print=True,
            )
        raise TranslationError(message)

    def _runtime_for(self, host: str) -> _HostRuntime:
        with self._lock:
            runtime = self._runtimes.get(host)
            if runtime is None:
                session = self._state_store.load(host)
                runtime = _HostRuntime(session)
                self._runtimes[host] = runtime
            return runtime

    def _persist(self, runtime: _HostRuntime) -> None:
        self._state_store.save(runtime.session)

    # ------------------------------------------------------------------
    # Stealth browser lifecycle
    # ------------------------------------------------------------------

    def _ensure_stealth(self, proxy: str | None, debug: bool) -> Any:
        """Return a live StealthSolver, launching it if needed."""
        if not STEALTH_AVAILABLE:
            if not self._warned_no_stealth:
                self._warned_no_stealth = True
                log_message(
                    "Cloudflare bypass: camoufox is not installed; the stealth "
                    "layer is disabled. Install with: "
                    "pip install 'camoufox[geoip]' && python -m camoufox fetch",
                    always_print=True,
                )
            return None
        with self._lock:
            solver = self._stealth
            needs_relaunch = (
                solver is None
                or not solver.alive()
                or (
                    proxy != self._stealth_launched_with_proxy
                    and (proxy or self._stealth_launched_with_proxy)
                )
            )
            if needs_relaunch:
                if solver is not None:
                    try:
                        solver.close()
                    except Exception:
                        pass
                    self._stealth = None
                log_message(
                    "Cloudflare bypass: launching stealth browser "
                    f"(headless={self._settings.headless}, os={self._stealth_os}"
                    f"{f', proxy={proxy}' if proxy else ''})",
                    verbose=debug,
                )
                solver = StealthSolver(
                    headless=self._settings.headless,
                    proxy=proxy,
                    os_name=self._stealth_os,
                    debug=debug,
                )
                solver.start()
                if solver.alive():
                    self._stealth = solver
                    self._stealth_launched_with_proxy = proxy
                else:
                    try:
                        solver.close()
                    except Exception:
                        pass
                    return None
            return self._stealth

    def _close_stealth_locked(self) -> None:
        solver, self._stealth = self._stealth, None
        self._stealth_launched_with_proxy = None
        if solver is not None:
            try:
                solver.close()
            except Exception:
                pass

    _warned_no_stealth = False


# ----------------------------------------------------------------------
# Process-wide singleton API
# ----------------------------------------------------------------------

_MANAGER: CloudflareBypassManager | None = None
_MANAGER_LOCK = threading.Lock()


def get_bypass_manager() -> CloudflareBypassManager:
    """The process-wide manager instance."""
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is None:
            _MANAGER = CloudflareBypassManager()
        return _MANAGER


def configure_bypass(config: Any, debug: bool = False) -> None:
    """Configure the manager from a TranslationConfig or a settings mapping.

    Cheap and idempotent; called before every LLM dispatch so CLI, web UI and
    batch paths all stay in sync without extra wiring.
    """
    from utils.cf_bypass.settings import (
        settings_from_mapping,
        settings_from_translation_config,
    )

    if isinstance(config, dict):
        settings = settings_from_mapping(config)
    else:
        settings = settings_from_translation_config(config)
    get_bypass_manager().configure(settings, debug=debug)


def bypass_enabled() -> bool:
    """Whether the bypass layer is currently active."""
    return _MANAGER is not None and _MANAGER.is_enabled()


def reset_bypass_manager() -> None:
    """Drop the singleton (tests and hard reconfiguration)."""
    global _MANAGER
    with _MANAGER_LOCK:
        manager, _MANAGER = _MANAGER, None
    if manager is not None:
        manager.close()
