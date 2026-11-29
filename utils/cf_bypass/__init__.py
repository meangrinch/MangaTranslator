"""Modular Cloudflare bypass layer for MangaTranslator's LLM providers.

Activated by the ``cf_bypass_enabled`` setting (web UI Config tab, config.json
or the ``--cf-bypass`` CLI flag).  While enabled, every translation provider
request routed through ``utils/endpoints/_http.py::post_with_retries`` is
sent through this layer; while disabled, that function behaves exactly as
before with no additional overhead.

Layers (see ``manager.CloudflareBypassManager``):
1. curl_cffi TLS fingerprint impersonation (JA3/JA4) with persistent
   Cloudflare cookies (``cf_clearance``) and a session-consistent User-Agent,
2. session rotation - new impersonation profile, fresh cookies, next proxy,
3. Camoufox stealth browser solving challenges (humanize=True, fixed OS
   identity, headless or virtual display) with the harvested clearance
   grafted back onto the fast transport,
4. in-browser ``fetch()`` as a last-resort transport.

Public API (used by the rest of the app):
- ``get_bypass_manager()`` - process-wide manager
- ``configure_bypass(config)`` - apply settings (TranslationConfig or dict)
- ``bypass_enabled()`` - quick active check
- ``reset_bypass_manager()`` - drop all state (tests)
"""

from utils.cf_bypass.detector import (
    CF_ORIGIN_STATUSES,
    CHALLENGE_MARKERS,
    Outcome,
    TransportResponse,
    classify,
    is_challenge_response,
    is_cloudflare_response,
)
from utils.cf_bypass.manager import (
    CloudflareBypassManager,
    bypass_enabled,
    configure_bypass,
    get_bypass_manager,
    reset_bypass_manager,
)
from utils.cf_bypass.settings import (
    BYPASS_MODES,
    BypassSettings,
    settings_from_mapping,
    settings_from_translation_config,
)
from utils.cf_bypass.state import StateStore, state_file_path
from utils.cf_bypass.transports import (
    CURL_CFFI_AVAILABLE,
    CurlCffiTransport,
    RequestsTransport,
)

__all__ = [
    "BYPASS_MODES",
    "CF_ORIGIN_STATUSES",
    "CHALLENGE_MARKERS",
    "CURL_CFFI_AVAILABLE",
    "BypassSettings",
    "CloudflareBypassManager",
    "CurlCffiTransport",
    "Outcome",
    "RequestsTransport",
    "StateStore",
    "TransportResponse",
    "bypass_enabled",
    "classify",
    "configure_bypass",
    "get_bypass_manager",
    "is_challenge_response",
    "is_cloudflare_response",
    "reset_bypass_manager",
    "settings_from_mapping",
    "settings_from_translation_config",
    "state_file_path",
]
