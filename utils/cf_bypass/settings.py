"""Settings and shared constants for the Cloudflare bypass layer.

The bypass layer is a drop-in transport upgrade for
``utils/endpoints/_http.py::post_with_retries``.  When enabled it routes
provider HTTP traffic through browser-impersonating transports so endpoints
fronted by Cloudflare (WAF, Turnstile, CAPTCHA) accept it, and escalates to a
stealth Camoufox browser when cheap transports keep getting challenged.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any

# Bypass strategy choices exposed in the UI/config.
# "auto": layered - curl_cffi TLS impersonation first, escalating to the
#         Camoufox stealth solver (and finally in-browser fetch) on challenges.
# "curl_cffi": TLS fingerprint impersonation only, never launch a browser.
# "stealth": every request goes through the live Camoufox browser context.
BYPASS_MODES = ("auto", "curl_cffi", "stealth")
DEFAULT_BYPASS_MODE = "auto"

# curl_cffi impersonation targets, newest first.  Session rotation walks this
# list so a fingerprint Cloudflare has flagged is not retried forever.
# "chrome" is special: every curl_cffi release maps it to that release's
# newest fingerprint, so it stays current without code changes.
# ``resolve_impersonation_profiles`` below drops profiles the installed
# curl_cffi build cannot impersonate (older/newer releases ship different
# target lists), so rotating never crashes on an unsupported name.
CHROME_PROFILES = ("chrome", "chrome142", "chrome136", "chrome131", "edge101", "safari")
FIREFOX_PROFILES = ("firefox", "firefox155", "firefox135")

# Cooldowns (seconds) applied when a host stays blocked after the full bypass
# ladder ran out of attempts.  Each escalation level pauses longer so a blocked
# endpoint is never hammered with the same technique over and over.
BLOCK_COOLDOWN_LADDER = (60.0, 180.0, 600.0)

# Relative jitter (uniform factor) applied to every backoff delay so parallel
# workers never retry in lockstep.
BACKOFF_JITTER = (0.5, 1.5)

# Fixed User-Agent for the plain-requests fallback transport (used only when
# curl_cffi is not installed).  Matches a common desktop Chrome build.
FALLBACK_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"
)

# OS identity the Camoufox stealth browser claims, kept fixed for the whole
# process lifetime so the fingerprint never changes mid-session.
STEALTH_OS_CHOICES = ("windows", "macos", "linux")
DEFAULT_STEALTH_OS = "windows"

# Cap for a single exponential backoff delay.
MAX_BACKOFF_SECONDS = 30.0


@dataclass(frozen=True)
class BypassSettings:
    """Immutable snapshot of the user's Cloudflare bypass configuration."""

    enabled: bool = False
    # "auto" | "curl_cffi" | "stealth" (BYPASS_MODES)
    mode: str = DEFAULT_BYPASS_MODE
    # True  -> Camoufox headless=True (no display at all).
    # False -> full rendering: "virtual" Xvfb display on Linux, a visible
    #          window on desktop systems (lets the user solve interactive
    #          CAPTCHAs by hand).
    headless: bool = True
    # Seconds to wait for a Cloudflare challenge to clear in the stealth
    # browser before giving up on that solve attempt.
    stealth_timeout: int = 90
    # Optional proxy URLs (http/https/socks5).  Sessions rotate through them,
    # which also rotates the exit IP when the provider blocks one.
    proxies: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.mode not in BYPASS_MODES:
            raise ValueError(
                f"Unknown Cloudflare bypass mode: {self.mode!r} "
                f"(expected one of {', '.join(BYPASS_MODES)})"
            )
        # Tolerate a comma-separated string (the config.json/CLI shape) so a
        # direct BypassSettings(...) call can never end up iterating a string.
        if isinstance(self.proxies, str):
            object.__setattr__(self, "proxies", _parse_proxies(self.proxies))

    @property
    def allows_stealth(self) -> bool:
        """Whether the stealth browser may be launched in this mode."""
        return self.mode in ("auto", "stealth")

    def with_mode(self, mode: str) -> BypassSettings:
        """Return a copy of these settings with a different mode."""
        return replace(self, mode=mode)


def _parse_proxies(raw: Any) -> tuple[str, ...]:
    """Split a comma/newline separated proxy string into clean URLs."""
    if not raw:
        return ()
    if isinstance(raw, str):
        candidates = raw.replace("\n", ",").split(",")
    elif isinstance(raw, (list, tuple)):
        candidates = list(raw)
    else:
        candidates = [raw]
    return tuple(
        str(p).strip() for p in candidates if str(p).strip()
    )


@lru_cache(maxsize=1)
def _installed_impersonate_targets() -> frozenset[str] | None:
    """Impersonation targets this curl_cffi build supports.

    Returns None when curl_cffi is missing or cannot be introspected (older
    builds expose no target list), telling callers to keep the profile
    candidates unfiltered rather than guessing.
    """
    try:
        from typing import get_args

        from curl_cffi.requests.impersonate import BrowserTypeLiteral

        targets = get_args(BrowserTypeLiteral)
        if targets:
            return frozenset(str(target) for target in targets)
    except Exception:
        pass
    return None


def resolve_impersonation_profiles(candidates: Sequence[str]) -> tuple[str, ...]:
    """Filter profile candidates down to what the installed curl_cffi supports.

    Session rotation walks these tuples, and ``CurlCffiTransport`` cannot
    create a session for a name the installed release does not know - a
    mismatched profile would otherwise crash the request instead of rotating.
    """
    if not candidates:
        return tuple(candidates)
    supported = _installed_impersonate_targets()
    if supported is None:
        return tuple(candidates)
    filtered = tuple(profile for profile in candidates if profile in supported)
    if filtered:
        return filtered
    # Every candidate is unknown to this build (a future API change).  Bare
    # "chrome" tracks the newest fingerprint in every curl_cffi release, so
    # prefer it when the candidate list had it; otherwise keep legacy
    # behaviour and let the transport surface the error.
    return ("chrome",) if "chrome" in candidates else tuple(candidates)


def chrome_profiles() -> tuple[str, ...]:
    """Chrome-family rotation profiles usable with this curl_cffi build."""
    return resolve_impersonation_profiles(CHROME_PROFILES)


def firefox_profiles() -> tuple[str, ...]:
    """Firefox-family rotation profiles usable with this curl_cffi build."""
    return resolve_impersonation_profiles(FIREFOX_PROFILES)


def settings_from_mapping(mapping: dict[str, Any]) -> BypassSettings:
    """Build BypassSettings from a flat settings dict (config.json shape)."""
    mode = str(mapping.get("cf_bypass_mode") or DEFAULT_BYPASS_MODE)
    if mode not in BYPASS_MODES:
        mode = DEFAULT_BYPASS_MODE
    timeout = mapping.get("cf_bypass_timeout")
    try:
        # Same bounds as the web UI's number input (15..600 seconds)
        timeout = min(600, max(15, int(timeout))) if timeout is not None else 90
    except (TypeError, ValueError):
        timeout = 90
    return BypassSettings(
        enabled=bool(mapping.get("cf_bypass_enabled", False)),
        mode=mode,
        headless=bool(mapping.get("cf_bypass_headless", True)),
        stealth_timeout=timeout,
        proxies=_parse_proxies(mapping.get("cf_bypass_proxies")),
    )


def settings_from_translation_config(config: Any) -> BypassSettings:
    """Build BypassSettings from a core.config.TranslationConfig (duck-typed)."""
    return settings_from_mapping(
        {
            "cf_bypass_enabled": getattr(config, "cf_bypass_enabled", False),
            "cf_bypass_mode": getattr(config, "cf_bypass_mode", DEFAULT_BYPASS_MODE),
            "cf_bypass_headless": getattr(config, "cf_bypass_headless", True),
            "cf_bypass_timeout": getattr(config, "cf_bypass_timeout", 90),
            "cf_bypass_proxies": getattr(config, "cf_bypass_proxies", ""),
        }
    )
