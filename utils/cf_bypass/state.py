"""Per-host bypass session state and its persistence to disk.

A ``HostSession`` bundles everything that must stay consistent for one
endpoint host: the active TLS impersonation profile, the pinned User-Agent,
the Cloudflare cookies (``cf_clearance``, ``__cf_bm``...) and the block
cooldown bookkeeping.  Sessions survive restarts through a small JSON file
next to the app config, so a ``cf_clearance`` solved once is reused by later
runs instead of being re-earned on every launch.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from utils.cf_bypass.settings import (
    CHROME_PROFILES,
    FIREFOX_PROFILES,
    chrome_profiles,
    firefox_profiles,
)

# Cookies worth persisting.  ``cf_clearance`` is the prize; ``__cf_bm`` is the
# bot-management cookie that keeps the WAF calm between requests.
_CF_COOKIE_NAMES = ("cf_clearance", "__cf_bm", "cf_chl", "__cfruid")

# Cookies older than this are dropped even without a recorded expiry.
_MAX_COOKIE_AGE_SECONDS = 60 * 60 * 24 * 7


def state_file_path() -> Path:
    """Path of the on-disk bypass state (lives next to the app config)."""
    base = Path(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")))
    return base / "MangaTranslator" / "cf_bypass_state.json"


@dataclass
class CookieRecord:
    """A single stored cookie."""

    name: str
    value: str
    domain: str = ""
    path: str = "/"
    expires: float | None = None  # epoch seconds; None = session cookie

    def is_expired(self, now: float | None = None) -> bool:
        if self.expires is None:
            return False
        return self.expires <= (now if now is not None else time.time())


@dataclass
class HostSession:
    """Bookkeeping for one endpoint host."""

    host: str
    # curl_cffi impersonation target ("chrome", "firefox135", ...) or
    # "requests" for the plain-requests fallback transport.
    profile: str = CHROME_PROFILES[0]
    # Pinned User-Agent.  None = let the transport use its profile default,
    # which keeps UA and TLS fingerprint matched automatically.  Set when the
    # stealth browser harvested a clearance bound to its own UA.
    user_agent: str | None = None
    cookies: list[CookieRecord] = field(default_factory=list)
    proxy_index: int = 0
    # Escalation bookkeeping
    consecutive_challenges: int = 0
    last_status: int | None = None
    last_error_text: str = ""
    block_level: int = 0
    blocked_until: float = 0.0  # epoch seconds; 0 = not blocked
    # Bumped whenever the session identity changes (rotation, stealth solve).
    # Threads waiting out another thread's stealth solve watch this counter.
    generation: int = 0

    # -- cookies ---------------------------------------------------------

    def cookie_jar(self) -> dict[str, str]:
        """Stored cookies as a plain name -> value mapping."""
        now = time.time()
        return {
            c.name: c.value
            for c in self.cookies
            if not c.is_expired(now) and c.value
        }

    def set_cookies(self, cookies: list[CookieRecord]) -> None:
        """Replace the stored cookies (already filtered for relevance)."""
        self.cookies = [c for c in cookies if c.value]

    def _domain_matches_host(self, domain: str) -> bool:
        """Whether a cookie's domain applies to this session's host.

        Turnstile/managed challenges run in an iframe on
        ``challenges.cloudflare.com`` and leave cookies for that domain; those
        must not be replayed to the API host.  Empty domains (transport jars,
        older state files) are kept for compatibility.
        """
        cookie_domain = str(domain or "").lower().lstrip(".")
        if not cookie_domain:
            return True
        host = self.host.lower()
        if host.count(":") == 1:
            # Cookie domains never carry a port, but the session host may
            # (Cloudflare also proxies non-standard HTTPS ports like 8443).
            host = host.rsplit(":", 1)[0]
        return host == cookie_domain or host.endswith(f".{cookie_domain}")

    def harvest_relevant(
        self, cookies: list[dict[str, Any]]
    ) -> list[CookieRecord]:
        """Keep only Cloudflare cookies for this host from a browser/transport jar."""
        now = time.time()
        records: list[CookieRecord] = []
        for cookie in cookies:
            name = str(cookie.get("name", ""))
            if name not in _CF_COOKIE_NAMES:
                continue
            domain = str(cookie.get("domain", ""))
            if not self._domain_matches_host(domain):
                continue
            expires = cookie.get("expires")
            if isinstance(expires, (int, float)) and expires > 0:
                if expires <= now:
                    continue  # already expired
            else:
                expires = None
            records.append(
                CookieRecord(
                    name=name,
                    value=str(cookie.get("value", "")),
                    domain=str(cookie.get("domain", "")),
                    path=str(cookie.get("path", "/") or "/"),
                    expires=expires,
                )
            )
        return records

    def has_clearance(self) -> bool:
        """Whether a live cf_clearance cookie is stored."""
        now = time.time()
        return any(
            c.name == "cf_clearance" and not c.is_expired(now)
            for c in self.cookies
        )

    # -- rotation / blocking ----------------------------------------------

    def rotate_profile(self) -> str:
        """Advance to the next TLS profile, staying in the right family.

        Chrome-family profiles rotate among themselves unless a stealth
        harvest pinned a Firefox User-Agent, in which case only Firefox
        profiles are valid (the clearance cookie is UA-bound). Only profiles
        the installed curl_cffi build actually supports are walked, so a
        rotation can never land on an impersonation target the current
        release cannot create a session for.
        """
        if self.user_agent and "Firefox/" in self.user_agent:
            family = firefox_profiles()
        else:
            family = chrome_profiles()
        try:
            index = (family.index(self.profile) + 1) % len(family)
        except ValueError:
            index = 0
        self.profile = family[index]
        # Cookies earned under the old identity are worthless now
        self.cookies = []
        self.user_agent = None
        self.generation += 1
        return self.profile

    def next_proxy_index(self, proxy_count: int) -> int:
        """Advance the proxy index (IP rotation) when proxies are configured."""
        if proxy_count > 0:
            self.proxy_index = (self.proxy_index + 1) % proxy_count
        return self.proxy_index

    def register_block(self, cooldown_seconds: float) -> float:
        """Mark the host blocked and return the new blocked_until timestamp."""
        self.blocked_until = time.time() + cooldown_seconds
        self.consecutive_challenges = 0
        return self.blocked_until

    def blocked_remaining(self) -> float:
        """Seconds left in the active block (0 when not blocked)."""
        remaining = self.blocked_until - time.time()
        return remaining if remaining > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "user_agent": self.user_agent,
            "cookies": [
                {
                    "name": c.name,
                    "value": c.value,
                    "domain": c.domain,
                    "path": c.path,
                    "expires": c.expires,
                }
                for c in self.cookies
            ],
            "proxy_index": self.proxy_index,
            "block_level": self.block_level,
            "blocked_until": self.blocked_until,
        }

    @classmethod
    def from_dict(cls, host: str, data: dict[str, Any]) -> HostSession:
        session = cls(host=host)
        defaults = chrome_profiles()
        profile = str(data.get("profile") or defaults[0])
        # A persisted profile (state written by another machine or an older
        # curl_cffi) may be unknown to the installed build; fall back to the
        # default family head instead of crashing session creation later.
        if profile not in defaults and profile not in firefox_profiles():
            profile = defaults[0]
        session.profile = profile
        session.user_agent = data.get("user_agent")
        if not isinstance(session.user_agent, str):
            session.user_agent = None
        session.proxy_index = int(data.get("proxy_index") or 0)
        session.block_level = int(data.get("block_level") or 0)
        session.blocked_until = float(data.get("blocked_until") or 0.0)
        now = time.time()
        for raw in data.get("cookies", []) or []:
            if not isinstance(raw, dict):
                continue
            name = str(raw.get("name", ""))
            if name not in _CF_COOKIE_NAMES:
                continue
            expires = raw.get("expires")
            if isinstance(expires, (int, float)) and expires <= now:
                continue
            session.cookies.append(
                CookieRecord(
                    name=name,
                    value=str(raw.get("value", "")),
                    domain=str(raw.get("domain", "")),
                    path=str(raw.get("path", "/") or "/"),
                    expires=expires if isinstance(expires, (int, float)) else None,
                )
            )
        return session


class StateStore:
    """Thread-safe JSON persistence for host sessions.

    Writes are atomic (tmp file + rename) and best-effort: a failure to
    persist never breaks a translation run.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = path if path is not None else state_file_path()
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] | None = None

    def load(self, host: str) -> HostSession:
        """Load the stored session for ``host`` (fresh session when absent)."""
        with self._lock:
            data = self._read_all()
            host_data = data.get(host)
        if not isinstance(host_data, dict):
            return HostSession(host=host)
        try:
            return HostSession.from_dict(host, host_data)
        except (TypeError, ValueError):
            return HostSession(host=host)

    def save(self, session: HostSession) -> None:
        with self._lock:
            data = self._read_all()
            data[session.host] = session.to_dict()
            self._write_all(data)

    def clear(self, host: str | None = None) -> None:
        with self._lock:
            data = self._read_all()
            if host is None:
                data = {}
            else:
                data.pop(host, None)
            self._write_all(data)

    # -- internals ---------------------------------------------------------

    def _read_all(self) -> dict[str, Any]:
        if self._cache is not None:
            return self._cache
        try:
            with open(self._path, encoding="utf-8") as f:
                loaded = json.load(f)
            self._cache = loaded if isinstance(loaded, dict) else {}
        except (OSError, json.JSONDecodeError):
            self._cache = {}
        return self._cache

    def _write_all(self, data: dict[str, Any]) -> None:
        self._cache = data
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._path.with_suffix(".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp_path, self._path)
        except OSError:
            # Persistence is an optimization, never a hard requirement
            pass
