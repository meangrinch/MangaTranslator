"""Tests for the Cloudflare bypass layer (utils/cf_bypass)."""

import json
import time
from types import SimpleNamespace
from typing import ClassVar

import pytest
import requests

from ui import settings_manager
from utils.cf_bypass import (
    BypassSettings,
    CloudflareBypassManager,
    TransportResponse,
    bypass_enabled,
    classify,
    configure_bypass,
    get_bypass_manager,
    is_challenge_response,
    reset_bypass_manager,
    settings_from_mapping,
    settings_from_translation_config,
)
from utils.cf_bypass.detector import CF_ORIGIN_STATUSES, Outcome
from utils.cf_bypass.manager import _jittered_delay, _sleep_interruptible
from utils.cf_bypass.state import CookieRecord, HostSession, StateStore
from utils.cf_bypass.transports import (
    CURL_CFFI_AVAILABLE,
    RequestsTransport,
    make_transport,
)
from utils.endpoints import _http
from utils.exceptions import CancellationError, TranslationError

HOST = "api.example.com"
URL = f"https://{HOST}/v1/chat/completions"
LABEL = "OpenAI-Compatible"


def ok_body():
    return {"choices": [{"message": {"content": "hello"}}]}


def challenge_response(status=403):
    return TransportResponse(
        status,
        "<html><title>Just a moment...</title>"
        "<script src='/cdn-cgi/challenge-platform/...'></script></html>",
        {"cf-mitigated": "challenge", "cf-ray": "abc123"},
    )


class FakeTransport:
    """Scripted transport: pops one reply (response or exception) per POST."""

    name = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.posts = []
        self.cookies = {}

    def post(self, url, headers, payload, timeout, cookies=None):
        self.posts.append({"url": url, "cookies": dict(cookies or {})})
        return self._reply()

    def get(self, url, headers, timeout, cookies=None):
        self.posts.append({"url": url, "cookies": dict(cookies or {})})
        return self._reply()

    def _reply(self):
        reply = self.replies.pop(0) if self.replies else TransportResponse(200, "{}")
        if isinstance(reply, Exception):
            raise reply
        return reply

    def current_cookies(self):
        return dict(self.cookies)

    def close(self):
        pass


@pytest.fixture()
def manager(tmp_path):
    """A manager with disk state under tmp_path and instant sleeps."""
    mgr = CloudflareBypassManager(state_store=StateStore(tmp_path / "state.json"))
    mgr.configure(BypassSettings(enabled=True, mode="curl_cffi"), debug=False)
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)

    mgr._sleeps = sleeps
    original_sleep = _sleep_interruptible
    import utils.cf_bypass.manager as manager_module

    manager_module._sleep_interruptible = fake_sleep
    yield mgr
    manager_module._sleep_interruptible = original_sleep
    mgr.close()


def install_transport(mgr, transport):
    """Pin a scripted transport so no real network is touched."""
    runtime = mgr._runtime_for(HOST)
    runtime.transport = transport
    runtime.transport_generation = runtime.session.generation
    mgr._transport_for = lambda runtime, proxy=None: transport
    return runtime


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "body", "headers", "outcome"),
    [
        (200, '{"ok": 1}', {}, Outcome.OK),
        (200, '{"data": []}', {}, Outcome.OK),
        (403, "<html>Just a moment...</html>", {"cf-mitigated": "challenge"}, Outcome.CHALLENGE),
        (403, '<html>cf-chl-widget turnstile</html>', {"cf-ray": "x"}, Outcome.CHALLENGE),
        (503, "<html>Checking your browser</html>", {"server": "cloudflare"}, Outcome.CHALLENGE),
        (200, "<html>Verify you are human - Turnstile</html>", {}, Outcome.CHALLENGE),
        (403, "<html>you have been blocked</html>", {"server": "cloudflare"}, Outcome.CHALLENGE),
        (403, '{"error": "invalid key"}', {}, Outcome.FATAL),
        (429, '{"error": "rate limited"}', {}, Outcome.RATE_LIMITED),
        (429, "<html>Just a moment...</html>", {"cf-ray": "x"}, Outcome.CHALLENGE),
        (524, "<html>cloudflare</html>", {"cf-ray": "x"}, Outcome.RETRYABLE),
        (522, "<html>cloudflare</html>", {"server": "cloudflare"}, Outcome.RETRYABLE),
        (502, "bad gateway", {}, Outcome.RETRYABLE),
        (500, "boom", {}, Outcome.RETRYABLE),
        (401, '{"error": "unauthorized"}', {}, Outcome.FATAL),
        (400, '{"error": "bad request"}', {}, Outcome.FATAL),
    ],
)
def test_classification(status, body, headers, outcome):
    result, _ = classify(TransportResponse(status, body, headers))
    assert result is outcome


def test_challenge_detection_details():
    assert is_challenge_response(challenge_response())
    assert not is_challenge_response(TransportResponse(403, '{"error": "nope"}', {}))
    # Origin-range statuses are never challenges, even with CF fingerprints
    for status in CF_ORIGIN_STATUSES:
        assert not is_challenge_response(
            TransportResponse(status, "<html>cloudflare ray id 123</html>", {"cf-ray": "1"})
        )


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def test_settings_defaults():
    settings = BypassSettings()
    assert settings.enabled is False
    assert settings.mode == "auto"
    assert settings.allows_stealth is True
    assert BypassSettings(mode="curl_cffi").allows_stealth is False


def test_settings_rejects_unknown_mode():
    with pytest.raises(ValueError, match="Unknown Cloudflare bypass mode"):
        BypassSettings(mode="turbo")


def test_settings_from_mapping_parses_everything():
    settings = settings_from_mapping(
        {
            "cf_bypass_enabled": True,
            "cf_bypass_mode": "stealth",
            "cf_bypass_headless": False,
            "cf_bypass_timeout": 45,
            "cf_bypass_proxies": "http://p1:8080, socks5://p2:9050",
        }
    )
    assert settings.enabled is True
    assert settings.mode == "stealth"
    assert settings.headless is False
    assert settings.stealth_timeout == 45
    assert settings.proxies == ("http://p1:8080", "socks5://p2:9050")


def test_settings_from_mapping_falls_back_to_defaults():
    settings = settings_from_mapping({})
    assert settings == BypassSettings()
    assert settings_from_mapping({"cf_bypass_mode": "bogus"}).mode == "auto"


def test_settings_from_translation_config_duck_typed():
    config = SimpleNamespace(
        cf_bypass_enabled=True,
        cf_bypass_mode="curl_cffi",
        cf_bypass_headless=False,
        cf_bypass_timeout=30,
        cf_bypass_proxies="http://proxy:3128",
    )
    settings = settings_from_translation_config(config)
    assert settings.enabled is True
    assert settings.mode == "curl_cffi"
    assert settings.proxies == ("http://proxy:3128",)
    # Missing attributes degrade to defaults
    assert settings_from_translation_config(SimpleNamespace()) == BypassSettings()


def test_translation_config_has_bypass_fields():
    from core.config import TranslationConfig

    config = TranslationConfig()
    assert config.cf_bypass_enabled is False
    assert config.cf_bypass_mode == "auto"
    assert config.cf_bypass_headless is True
    assert config.cf_bypass_timeout == 90
    assert config.cf_bypass_proxies == ""


# ---------------------------------------------------------------------------
# Session state and persistence
# ---------------------------------------------------------------------------


def test_session_cookie_jar_filters_expired():
    session = HostSession(
        host=HOST,
        cookies=[
            CookieRecord(name="cf_clearance", value="live", expires=time.time() + 60),
            CookieRecord(name="cf_clearance", value="dead", expires=time.time() - 60),
            CookieRecord(name="__cf_bm", value="bm"),
        ],
    )
    assert session.cookie_jar() == {"cf_clearance": "live", "__cf_bm": "bm"}
    assert session.has_clearance() is True


def test_session_rotation_changes_identity():
    session = HostSession(host=HOST, profile="chrome")
    session.cookies = [CookieRecord(name="cf_clearance", value="x")]
    first = session.rotate_profile()
    assert first != "chrome"
    assert session.cookies == []
    assert session.user_agent is None
    assert session.generation == 1

    # A pinned Firefox UA keeps rotation inside the Firefox family
    session.user_agent = "Mozilla/5.0 ... Firefox/158.0"
    session.profile = "firefox135"
    assert session.rotate_profile().startswith("firefox")


def test_session_block_ladder():
    session = HostSession(host=HOST)
    assert session.blocked_remaining() == 0.0
    session.register_block(60.0)
    assert 0 < session.blocked_remaining() <= 60.0
    assert session.consecutive_challenges == 0


def test_state_store_round_trip(tmp_path):
    store = StateStore(tmp_path / "state.json")
    session = HostSession(host=HOST, profile="firefox135")
    session.user_agent = "Mozilla/5.0 ... Firefox/158.0"
    session.cookies = [
        CookieRecord(name="cf_clearance", value="abc", expires=time.time() + 3600)
    ]
    session.blocked_until = time.time() + 30
    store.save(session)

    loaded = store.load(HOST)
    assert loaded.profile == "firefox135"
    assert loaded.user_agent.startswith("Mozilla/5.0")
    assert loaded.cookie_jar() == {"cf_clearance": "abc"}
    assert loaded.blocked_remaining() > 0

    fresh = HostSession(host="other.example.com")
    assert store.load("other.example.com") == fresh  # absent host -> fresh session


def test_state_store_survives_corrupt_file(tmp_path):
    path = tmp_path / "state.json"
    path.write_text("{not json")
    store = StateStore(path)
    assert store.load(HOST) == HostSession(host=HOST)
    session = HostSession(host=HOST, profile="chrome131")
    store.save(session)  # overwrites the corrupt file
    assert StateStore(path).load(HOST).profile == "chrome131"


# ---------------------------------------------------------------------------
# Transports
# ---------------------------------------------------------------------------


def test_make_transport_prefers_curl_cffi():
    transport = make_transport("chrome131", None, None)
    if CURL_CFFI_AVAILABLE:
        assert transport.name == "curl_cffi"
    else:
        assert transport.name == "requests"


def test_make_transport_falls_back_to_requests(monkeypatch):
    import utils.cf_bypass.transports as transports_module

    monkeypatch.setattr(transports_module, "CURL_CFFI_AVAILABLE", False)
    transport = make_transport("chrome131", None, None)
    assert isinstance(transport, RequestsTransport)
    transport.close()


def test_requests_transport_pins_user_agent_and_cookies(monkeypatch):
    seen = {}

    class FakeSession:
        def __init__(self):
            self.headers = {}
            self.cookies = []

        def request(self, method, url, headers=None, json=None, timeout=None, cookies=None):
            seen["headers"] = headers
            seen["cookies"] = cookies
            return SimpleNamespace(
                status_code=200, text='{"ok": 1}', headers={"Server": "x"}
            )

        def close(self):
            pass

    monkeypatch.setattr(requests, "Session", FakeSession)
    transport = RequestsTransport(user_agent="TestUA/1.0")
    response = transport.post(URL, {"Authorization": "Bearer k"}, {"a": 1}, 30)
    assert response.status_code == 200
    assert seen["headers"]["User-Agent"] == "TestUA/1.0"
    assert seen["headers"]["Authorization"] == "Bearer k"
    transport.close()


# ---------------------------------------------------------------------------
# Manager: happy paths and error contract
# ---------------------------------------------------------------------------


def test_manager_disabled_uses_plain_requests(monkeypatch):
    """Off = the exact original code path, bypass untouched."""
    reset_bypass_manager()
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(url)
        return SimpleNamespace(
            status_code=200,
            text="{}",
            headers={},
            raise_for_status=lambda: None,
            json=lambda: ok_body(),
        )

    monkeypatch.setattr(_http.requests, "post", fake_post)
    result = _http.post_with_retries(
        URL, {"Authorization": "Bearer k"}, {"model": "m"},
        lambda body: body["choices"][0]["message"]["content"],
        label=LABEL, max_retries=1,
    )
    assert result == "hello"
    assert calls == [URL]


def test_manager_returns_parsed_body_on_ok(manager):
    install_transport(manager, FakeTransport([TransportResponse(200, json.dumps(ok_body()))]))
    result = manager.post_with_retries(
        url=URL, headers={}, payload={"model": "m"},
        parse=lambda body: body["choices"][0]["message"]["content"],
        label=LABEL, max_retries=3,
    )
    assert result == "hello"


def test_manager_fatal_status_raises_with_hint(manager):
    install_transport(
        manager,
        FakeTransport([TransportResponse(401, '{"error": "bad key"}')]),
    )
    with pytest.raises(TranslationError, match="Status 401.*Check API key"):
        manager.post_with_retries(
            url=URL, headers={}, payload={}, parse=lambda b: b, label=LABEL,
            status_hints={401: "Check API key"},
        )


def test_manager_retries_rate_limits_with_backoff(manager):
    install_transport(
        manager,
        FakeTransport(
            [
                TransportResponse(429, '{"error": "slow down"}'),
                TransportResponse(429, '{"error": "slow down"}'),
                TransportResponse(200, json.dumps(ok_body())),
            ]
        ),
    )
    result = manager.post_with_retries(
        url=URL, headers={}, payload={}, parse=lambda b: "ok", label=LABEL,
        base_delay=1.0, max_retries=3,
    )
    assert result == "ok"
    assert len(manager._sleeps) == 2
    # Randomized backoff stays within the jittered bounds
    for delay in manager._sleeps:
        assert 0.0 < delay <= 30.0 * 1.5


def test_manager_rate_limit_exhausted_message_contract(manager):
    install_transport(
        manager, FakeTransport([TransportResponse(429, "rate")] * 4)
    )
    with pytest.raises(
        TranslationError, match="Rate limited after 4 attempts"
    ):
        manager.post_with_retries(
            url=URL, headers={}, payload={}, parse=lambda b: b,
            label=LABEL, max_retries=3,
        )


def test_manager_retryable_exhausted_message_contract(manager):
    install_transport(
        manager, FakeTransport([TransportResponse(502, "bg")] * 4)
    )
    with pytest.raises(TranslationError, match="Status 502 after 4 attempts"):
        manager.post_with_retries(
            url=URL, headers={}, payload={}, parse=lambda b: b,
            label=LABEL, max_retries=3,
        )


def test_manager_connection_error_retries_then_succeeds(manager):
    from utils.cf_bypass.transports import TransportError

    install_transport(
        manager,
        FakeTransport(
            [
                TransportError("Connection reset by peer"),
                TransportResponse(200, json.dumps(ok_body())),
            ]
        ),
    )
    result = manager.post_with_retries(
        url=URL, headers={}, payload={},
        parse=lambda b: b["choices"][0]["message"]["content"],
        label=LABEL, max_retries=2,
    )
    assert result == "hello"


def test_manager_connection_error_exhausted_contract(manager):
    from utils.cf_bypass.transports import TransportError

    install_transport(manager, FakeTransport([TransportError("boom")] * 4))
    with pytest.raises(TranslationError, match="Connection Error after retries"):
        manager.post_with_retries(
            url=URL, headers={}, payload={}, parse=lambda b: b,
            label=LABEL, max_retries=3,
        )


def test_manager_unparseable_ok_body_contract(manager):
    install_transport(manager, FakeTransport([TransportResponse(200, "not json")]))
    with pytest.raises(
        TranslationError, match="Error processing successful OpenAI-Compatible"
    ):
        manager.post_with_retries(
            url=URL, headers={}, payload={}, parse=lambda b: b, label=LABEL,
        )


# ---------------------------------------------------------------------------
# Manager: challenge escalation ladder
# ---------------------------------------------------------------------------


def test_first_challenge_retries_same_session(manager):
    runtime = install_transport(
        manager,
        FakeTransport(
            [
                challenge_response(),
                TransportResponse(200, json.dumps(ok_body())),
            ]
        ),
    )
    profile_before = runtime.session.profile
    result = manager.post_with_retries(
        url=URL, headers={}, payload={}, parse=lambda b: "ok",
        label=LABEL, max_retries=3,
    )
    assert result == "ok"
    assert runtime.session.profile == profile_before


def test_second_challenge_rotates_session(manager):
    runtime = install_transport(
        manager,
        FakeTransport(
            [
                challenge_response(),
                challenge_response(),
                TransportResponse(200, json.dumps(ok_body())),
            ]
        ),
    )
    runtime.session.cookies = [CookieRecord(name="cf_clearance", value="stale")]
    profile_before = runtime.session.profile
    result = manager.post_with_retries(
        url=URL, headers={}, payload={}, parse=lambda b: "ok",
        label=LABEL, max_retries=3,
    )
    assert result == "ok"
    assert runtime.session.profile != profile_before
    assert runtime.session.cookies == []  # stale identity dropped


def test_third_challenge_escalates_to_stealth(manager):
    fake = FakeTransport(
        [
            challenge_response(),
            challenge_response(),
            challenge_response(),
            TransportResponse(200, json.dumps(ok_body())),
        ]
    )
    runtime = install_transport(manager, fake)
    solves = []

    def fake_solve(runtime_arg, url, debug):
        solves.append(url)
        runtime_arg.session.user_agent = "Mozilla/5.0 ... Firefox/158.0"
        runtime_arg.session.set_cookies(
            [CookieRecord(name="cf_clearance", value="fresh")]
        )
        runtime_arg.session.profile = "firefox"
        runtime_arg.session.generation += 1
        return True

    manager._stealth_solve = fake_solve
    result = manager.post_with_retries(
        url=URL, headers={}, payload={}, parse=lambda b: "ok",
        label=LABEL, max_retries=3,
    )
    assert result == "ok"
    assert solves == [URL]
    assert runtime.session.has_clearance() is True
    # The clearance cookie rides along on the next request
    last_post = fake.posts[-1]
    assert last_post["cookies"].get("cf_clearance") == "fresh"


def test_challenge_exhaustion_blocks_and_fails_fast(manager):
    runtime = install_transport(
        manager, FakeTransport([challenge_response()] * 4)
    )
    with pytest.raises(TranslationError) as excinfo:
        manager.post_with_retries(
            url=URL, headers={}, payload={}, parse=lambda b: b,
            label=LABEL, max_retries=3,
        )
    assert "Status 403 after 4 attempts" in str(excinfo.value)
    assert "Cloudflare challenge could not be bypassed" in str(excinfo.value)
    assert runtime.session.blocked_remaining() > 0

    # While blocked, further calls fail fast without touching the transport
    transport = FakeTransport([TransportResponse(200, json.dumps(ok_body()))])
    manager._transport_for = lambda runtime, proxy=None: transport
    with pytest.raises(TranslationError, match="Cloudflare protection is blocking"):
        manager.post_with_retries(
            url=URL, headers={}, payload={}, parse=lambda b: b, label=LABEL,
        )
    assert transport.posts == []  # no request was sent: no spamming

    # Cooldown expiry lifts the block
    runtime.session.blocked_until = time.time() - 1
    result = manager.post_with_retries(
        url=URL, headers={}, payload={}, parse=lambda b: "ok",
        label=LABEL, max_retries=1,
    )
    assert result == "ok"


def test_block_level_escalates_cooldowns(manager):
    from utils.cf_bypass.settings import BLOCK_COOLDOWN_LADDER

    runtime = install_transport(manager, FakeTransport([challenge_response()] * 8))
    with pytest.raises(TranslationError):
        manager.post_with_retries(
            url=URL, headers={}, payload={}, parse=lambda b: b,
            label=LABEL, max_retries=3,
        )
    assert runtime.session.block_level == 1
    remaining_first = runtime.session.blocked_remaining()
    assert remaining_first <= BLOCK_COOLDOWN_LADDER[0]

    runtime.session.blocked_until = time.time() - 1  # lift cooldown
    with pytest.raises(TranslationError):
        manager.post_with_retries(
            url=URL, headers={}, payload={}, parse=lambda b: b,
            label=LABEL, max_retries=3,
        )
    assert runtime.session.blocked_remaining() > remaining_first


def test_stealth_unavailable_keeps_rotating(manager):
    """curl_cffi mode never launches a browser; rotation continues instead."""
    runtime = install_transport(
        manager,
        FakeTransport(
            [
                challenge_response(),
                challenge_response(),
                challenge_response(),
                TransportResponse(200, json.dumps(ok_body())),
            ]
        ),
    )
    manager._stealth_solve = lambda *a, **k: False
    profiles = [runtime.session.profile]
    result = manager.post_with_retries(
        url=URL, headers={}, payload={}, parse=lambda b: "ok",
        label=LABEL, max_retries=3,
    )
    assert result == "ok"
    assert runtime.session.profile != profiles[0]


def test_origin_errors_rotate_after_two_retries(manager):
    runtime = install_transport(
        manager,
        FakeTransport(
            [
                TransportResponse(524, "<html>cloudflare</html>", {"cf-ray": "x"}),
                TransportResponse(524, "<html>cloudflare</html>", {"cf-ray": "x"}),
                TransportResponse(200, json.dumps(ok_body())),
            ]
        ),
    )
    profile_before = runtime.session.profile
    result = manager.post_with_retries(
        url=URL, headers={}, payload={}, parse=lambda b: "ok",
        label=LABEL, max_retries=3,
    )
    assert result == "ok"
    assert runtime.session.profile != profile_before


# ---------------------------------------------------------------------------
# Manager: stealth and browser-fallback paths
# ---------------------------------------------------------------------------


class FakeSolver:
    def __init__(self, reply):
        self.reply = reply
        self.fetches = []
        self.solves = []

    def solve(self, url, timeout, debug=False):
        self.solves.append(url)
        from utils.cf_bypass.stealth import StealthResult

        return StealthResult(
            user_agent="Mozilla/5.0 ... Firefox/158.0",
            cookies=[{"name": "cf_clearance", "value": "solved", "expires": time.time() + 300}],
            solved=True,
        )

    def browser_fetch(self, url, headers, payload, timeout):
        self.fetches.append((url, payload))
        return self.reply

    def browser_get(self, url, timeout):
        self.fetches.append((url, None))
        return self.reply

    def alive(self):
        return True

    def close(self):
        pass


def test_stealth_mode_routes_posts_through_the_browser(manager):
    manager.configure(
        BypassSettings(enabled=True, mode="stealth", stealth_timeout=30), debug=False
    )
    solver = FakeSolver(TransportResponse(200, json.dumps(ok_body())))
    manager._ensure_stealth = lambda proxy, debug: solver
    result = manager.post_with_retries(
        url=URL, headers={"Authorization": "Bearer k"}, payload={"model": "m"},
        parse=lambda b: b["choices"][0]["message"]["content"],
        label=LABEL, max_retries=1,
    )
    assert result == "hello"
    assert solver.fetches == [(URL, {"model": "m"})]


def test_browser_fetch_fallback_after_failed_solve(manager):
    manager.configure(
        BypassSettings(enabled=True, mode="auto", stealth_timeout=30), debug=False
    )
    runtime = install_transport(
        manager,
        FakeTransport(
            [
                challenge_response(),
                challenge_response(),
                challenge_response(),  # triggers stealth escalation
                challenge_response(),  # solve failed -> browser fetch next
            ]
        ),
    )
    solver = FakeSolver(TransportResponse(200, json.dumps(ok_body())))
    manager._ensure_stealth = lambda proxy, debug: solver
    manager._stealth_solve = lambda *a, **k: False  # solve yields no clearance

    result = manager.post_with_retries(
        url=URL, headers={}, payload={"model": "m"},
        parse=lambda b: "ok", label=LABEL, max_retries=4,
    )
    assert result == "ok"
    assert runtime.use_browser_fetch is True
    assert solver.fetches  # the final attempt went through the browser


def test_curl_cffi_mode_never_escalates_to_a_browser(manager):
    """The curl_cffi mode promises no browser launches, only rotation."""
    runtime = install_transport(
        manager,
        FakeTransport(
            [
                challenge_response(),
                challenge_response(),
                challenge_response(),
                TransportResponse(200, json.dumps(ok_body())),
            ]
        ),
    )
    launches = []
    manager._ensure_stealth = lambda proxy, debug: launches.append(proxy) or None
    manager._stealth_solve = lambda *a, **k: False
    result = manager.post_with_retries(
        url=URL, headers={}, payload={}, parse=lambda b: "ok",
        label=LABEL, max_retries=3,
    )
    assert result == "ok"
    assert launches == []  # _ensure_stealth never even called
    assert runtime.use_browser_fetch is False


def test_get_json_bypasses_for_model_lists(manager):
    install_transport(
        manager,
        FakeTransport(
            [
                challenge_response(),
                challenge_response(),
                TransportResponse(200, json.dumps({"data": [{"id": "gpt-6.2-sol"}]})),
            ]
        ),
    )
    manager._stealth_solve = lambda *a, **k: False
    data = manager.get_json(URL, {}, timeout=5, label="Model list")
    assert data == {"data": [{"id": "gpt-6.2-sol"}]}


def test_get_json_error_is_actionable(manager):
    install_transport(manager, FakeTransport([challenge_response()] * 8))
    manager._stealth_solve = lambda *a, **k: False
    with pytest.raises(RuntimeError, match="Model list.*could not fetch"):
        manager.get_json(URL, {}, timeout=5, label="Model list")


# ---------------------------------------------------------------------------
# Configuration plumbing
# ---------------------------------------------------------------------------


def test_configure_bypass_from_mapping_and_config_objects():
    reset_bypass_manager()
    configure_bypass({"cf_bypass_enabled": True, "cf_bypass_mode": "auto"})
    assert bypass_enabled() is True
    assert get_bypass_manager().settings.mode == "auto"

    from core.config import TranslationConfig

    configure_bypass(
        TranslationConfig(cf_bypass_enabled=False, cf_bypass_mode="stealth")
    )
    assert bypass_enabled() is False
    reset_bypass_manager()


def test_configure_is_idempotent_and_resets_on_change():
    reset_bypass_manager()
    configure_bypass({"cf_bypass_enabled": True})
    manager = get_bypass_manager()
    sessions_sentinel = manager._runtimes
    configure_bypass({"cf_bypass_enabled": True})  # identical -> no-op
    assert manager._runtimes is sessions_sentinel
    configure_bypass({"cf_bypass_enabled": True, "cf_bypass_proxies": "http://p:1"})
    assert manager.settings.proxies == ("http://p:1",)
    reset_bypass_manager()


def test_transport_cookies_sync_into_session(manager):
    transport = FakeTransport([TransportResponse(200, json.dumps(ok_body()))])
    transport.cookies = {"cf_clearance": "from-server", "__cf_bm": "bm1"}
    runtime = install_transport(manager, transport)
    manager.post_with_retries(
        url=URL, headers={}, payload={}, parse=lambda b: "ok", label=LABEL,
    )
    assert runtime.session.cookie_jar()["cf_clearance"] == "from-server"


def test_session_state_survives_manager_restart(tmp_path):
    store = StateStore(tmp_path / "state.json")
    first = CloudflareBypassManager(state_store=store)
    first.configure(BypassSettings(enabled=True), debug=False)
    runtime = first._runtime_for(HOST)
    runtime.session.user_agent = "Mozilla/5.0 ... Firefox/158.0"
    runtime.session.profile = "firefox135"
    first._persist(runtime)
    first.close()

    second = CloudflareBypassManager(state_store=store)
    loaded = second._runtime_for(HOST).session
    assert loaded.user_agent == "Mozilla/5.0 ... Firefox/158.0"
    assert loaded.profile == "firefox135"
    second.close()


def test_http_delegates_to_bypass_when_enabled(monkeypatch, tmp_path):
    """_http.post_with_retries routes through the manager when enabled."""
    reset_bypass_manager()
    manager = CloudflareBypassManager(state_store=StateStore(tmp_path / "s.json"))
    manager.configure(BypassSettings(enabled=True), debug=False)

    class ManagerProxy:
        @staticmethod
        def is_enabled():
            return True

        @staticmethod
        def post_with_retries(**kwargs):
            ManagerProxy.kwargs = kwargs
            return "bypassed"

    monkeypatch.setattr(_http, "get_bypass_manager", lambda: ManagerProxy)
    result = _http.post_with_retries(
        URL, {}, {"model": "m"}, lambda b: b, label=LABEL, max_retries=1,
    )
    assert result == "bypassed"
    assert ManagerProxy.kwargs["label"] == LABEL
    assert ManagerProxy.kwargs["url"] == URL
    manager.close()
    reset_bypass_manager()


def test_cancellation_stops_retry_loop(manager, monkeypatch):
    import utils.cf_bypass.manager as manager_module

    install_transport(manager, FakeTransport([challenge_response()] * 10))

    def cancelled():
        raise CancellationError("cancelled")

    monkeypatch.setattr(manager_module, "raise_if_cancelled", cancelled)
    with pytest.raises(CancellationError):
        manager.post_with_retries(
            url=URL, headers={}, payload={}, parse=lambda b: b,
            label=LABEL, max_retries=5,
        )


def test_jittered_delay_bounds():
    for attempt in range(8):
        for _ in range(10):
            delay = _jittered_delay(1.0, attempt)
            expected = min(1.0 * (2**attempt), 30.0)
            assert 0 < delay <= expected * 1.5


# ---------------------------------------------------------------------------
# Settings persistence (config.json round trip)
# ---------------------------------------------------------------------------


def test_default_settings_include_bypass_keys():
    for key in (
        "cf_bypass_enabled",
        "cf_bypass_mode",
        "cf_bypass_headless",
        "cf_bypass_timeout",
        "cf_bypass_proxies",
    ):
        assert key in settings_manager.DEFAULT_SETTINGS
        assert key in settings_manager.CANONICAL_CONFIG_KEY_ORDER


def test_save_config_round_trips_bypass_settings(tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)
    settings_manager.save_config(
        {
            "provider": "OpenAI-Compatible",
            "openai_compatible_url": "https://global.nofx.one/v1",
            "model_name": "gpt-6.2-sol",
            "cf_bypass_enabled": True,
            "cf_bypass_mode": "stealth",
            "cf_bypass_headless": False,
            "cf_bypass_timeout": 45,
            "cf_bypass_proxies": "http://p:1, socks5://p:2",
        }
    )
    saved = json.loads(config_file.read_text(encoding="utf-8"))
    assert saved["cf_bypass_enabled"] is True
    assert saved["cf_bypass_mode"] == "stealth"
    assert saved["cf_bypass_headless"] is False
    assert saved["cf_bypass_timeout"] == 45
    assert saved["cf_bypass_proxies"] == "http://p:1, socks5://p:2"

    loaded = settings_manager.get_saved_settings()
    assert loaded["cf_bypass_enabled"] is True
    assert loaded["cf_bypass_mode"] == "stealth"
    assert loaded["cf_bypass_timeout"] == 45


def test_saved_settings_fill_bypass_defaults(tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    config_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)
    loaded = settings_manager.get_saved_settings()
    assert loaded["cf_bypass_enabled"] is False
    assert loaded["cf_bypass_mode"] == "auto"


def test_ui_state_maps_bypass_to_backend_config():
    from ui.ui_models import UIConfigState, map_ui_to_backend_config

    state = UIConfigState.from_dict(
        {
            "provider": "OpenAI-Compatible",
            "cf_bypass_enabled": True,
            "cf_bypass_mode": "curl_cffi",
            "cf_bypass_headless": False,
            "cf_bypass_timeout": 60,
            "cf_bypass_proxies": "http://p:1",
        }
    )
    assert state.provider_settings.cf_bypass_enabled is True
    assert state.provider_settings.cf_bypass_mode == "curl_cffi"

    import torch

    config = map_ui_to_backend_config(
        state, fonts_base_dir=tmp_path_for_ui(), target_device=torch.device("cpu")
    )
    assert config.translation.cf_bypass_enabled is True
    assert config.translation.cf_bypass_mode == "curl_cffi"
    assert config.translation.cf_bypass_headless is False
    assert config.translation.cf_bypass_timeout == 60
    assert config.translation.cf_bypass_proxies == "http://p:1"

    saved = state.to_save_dict()
    assert saved["cf_bypass_enabled"] is True
    assert saved["cf_bypass_proxies"] == "http://p:1"


def tmp_path_for_ui():
    import tempfile
    from pathlib import Path

    return Path(tempfile.mkdtemp())


# ---------------------------------------------------------------------------
# V2 hardening: UA ownership, proxy index clamp, domain filtering,
# last-chance solve, browser graft-back, authenticated browser GETs
# ---------------------------------------------------------------------------


def test_strip_session_bound_headers_drops_caller_user_agent():
    """The session identity owns the UA; callers cannot desync it."""
    from utils.cf_bypass.transports import strip_session_bound_headers

    cleaned = strip_session_bound_headers(
        {
            "Authorization": "Bearer k",
            "Content-Type": "application/json",
            "User-Agent": "MangaTranslator",
            "user-agent": "Sneaky/2.0",
        }
    )
    assert "Authorization" in cleaned
    assert "Content-Type" in cleaned
    assert "User-Agent" not in cleaned
    assert "user-agent" not in cleaned
    assert strip_session_bound_headers(None) == {}


def test_requests_transport_keeps_its_session_user_agent():
    """A provider UA (e.g. OpenCode's) must not override the session UA."""
    transport = RequestsTransport(user_agent="SessionUA/1.0")
    captured = {}

    class _Resp:
        status_code = 200
        text = "{}"
        headers: ClassVar[dict] = {}

        def raise_for_status(self):
            pass

    def fake_request(method, url, headers=None, **kwargs):
        captured.update(headers or {})
        return _Resp()

    transport._session.request = fake_request
    transport.post(
        URL,
        {"Authorization": "Bearer k", "User-Agent": "MangaTranslator"},
        {"model": "m"},
        timeout=5,
    )
    assert captured["User-Agent"] == "SessionUA/1.0"
    assert captured["Authorization"] == "Bearer k"


def test_proxy_index_wraps_when_the_list_shrinks(manager):
    """A stale proxy_index (user trimmed the list) rotates, never crashes."""
    from utils.cf_bypass.settings import BypassSettings

    manager.configure(
        BypassSettings(
            enabled=True, mode="curl_cffi", proxies=("http://one:1", "http://two:2")
        ),
        debug=False,
    )
    runtime = manager._runtime_for(HOST)
    runtime.session.proxy_index = 7  # out of range for the new list
    # 7 % 2 == 1: wraps instead of crashing
    assert manager._proxy_for(runtime.session) == "http://two:2"

    manager.configure(
        BypassSettings(enabled=True, mode="curl_cffi", proxies=("http://solo:3",)),
        debug=False,
    )
    assert manager._proxy_for(runtime.session) == "http://solo:3"

    # A raw comma-separated string is coerced, never iterated as characters
    coerced = BypassSettings(enabled=True, proxies="http://a:1, http://b:2")
    assert coerced.proxies == ("http://a:1", "http://b:2")

    manager.configure(
        BypassSettings(enabled=True, mode="curl_cffi"), debug=False
    )
    assert manager._proxy_for(runtime.session) is None


def test_harvest_relevant_filters_cookies_by_domain():
    """Turnstile iframe cookies must not be replayed to the API host."""
    session = HostSession(host="global.nofx.one")
    records = session.harvest_relevant(
        [
            {"name": "cf_clearance", "value": "good", "domain": ".nofx.one"},
            {"name": "cf_clearance", "value": "bad", "domain": "challenges.cloudflare.com"},
            {"name": "__cf_bm", "value": "bm", "domain": "global.nofx.one"},
            {"name": "__cf_bm", "value": "legacy", "domain": ""},
            {"name": "session_token", "value": "not-cf", "domain": ".nofx.one"},
        ]
    )
    names_and_domains = {(r.name, r.value) for r in records}
    assert names_and_domains == {("cf_clearance", "good"), ("__cf_bm", "bm"), ("__cf_bm", "legacy")}


def test_last_chance_stealth_solve_on_final_attempt(manager):
    """With few retries, the browser still gets one solve before the pause."""
    manager.configure(
        BypassSettings(enabled=True, mode="auto", stealth_timeout=30), debug=False
    )
    install_transport(
        manager,
        FakeTransport(
            [
                challenge_response(),  # c=1 -> plain retry
                challenge_response(),  # final attempt -> last-chance solve
                TransportResponse(200, json.dumps(ok_body())),  # bonus attempt
            ]
        ),
    )
    solver = FakeSolver(TransportResponse(200, "{}"))
    manager._ensure_stealth = lambda proxy, debug: solver
    result = manager.post_with_retries(
        url=URL, headers={}, payload={"model": "m"},
        parse=lambda b: "ok", label=LABEL, max_retries=1,
    )
    assert result == "ok"
    assert solver.solves == [URL]
    runtime = manager._runtime_for(HOST)
    assert runtime.session.has_clearance()
    assert runtime.session.profile in ("firefox", "firefox155", "firefox135")


def test_last_chance_solve_failure_still_pauses_the_host(manager):
    manager.configure(
        BypassSettings(enabled=True, mode="auto", stealth_timeout=30), debug=False
    )
    install_transport(
        manager,
        FakeTransport([challenge_response(), challenge_response()]),
    )
    solver = FakeSolver(TransportResponse(200, "{}"))
    solver.solve = lambda url, timeout, debug=False: type(
        "R", (), {"user_agent": "", "cookies": [], "solved": False}
    )()
    manager._ensure_stealth = lambda proxy, debug: solver
    with pytest.raises(TranslationError, match="challenge could not be bypassed"):
        manager.post_with_retries(
            url=URL, headers={}, payload={}, parse=lambda b: "ok",
            label=LABEL, max_retries=1,
        )
    assert manager._runtime_for(HOST).session.blocked_remaining() > 0


def test_successful_browser_fetch_grafts_identity_back(manager):
    """A solved in-browser fetch hands its clearance to the fast transports."""
    manager.configure(
        BypassSettings(enabled=True, mode="auto", stealth_timeout=30), debug=False
    )
    install_transport(
        manager,
        FakeTransport(
            [
                challenge_response(),
                challenge_response(),
                challenge_response(),  # c=3 -> stealth solve fails
            ]
        ),
    )
    browser_reply = TransportResponse(
        200,
        json.dumps(ok_body()),
        {"content-type": "application/json"},
        cookies=[
            {
                "name": "cf_clearance",
                "value": "browser-clearance",
                "domain": ".example.com",
                "expires": time.time() + 300,
            }
        ],
        user_agent="Mozilla/5.0 (Windows NT 10.0) Firefox/158.0",
    )
    solver = FakeSolver(browser_reply)
    manager._ensure_stealth = lambda proxy, debug: solver
    manager._stealth_solve = lambda *a, **k: False  # solve itself fails
    runtime = manager._runtime_for(HOST)

    result = manager.post_with_retries(
        url=URL, headers={}, payload={"model": "m"},
        parse=lambda b: "ok", label=LABEL, max_retries=4,
    )
    assert result == "ok"
    assert runtime.use_browser_fetch is False  # back on the fast path
    assert runtime.session.has_clearance()
    assert runtime.session.user_agent == "Mozilla/5.0 (Windows NT 10.0) Firefox/158.0"
    assert runtime.session.profile in ("firefox", "firefox155", "firefox135")


def test_browser_get_with_headers_uses_fetch_for_authentication(manager):
    """Stealth-mode GETs carrying an API key must send it (fetch, not nav)."""
    manager.configure(
        BypassSettings(enabled=True, mode="stealth", stealth_timeout=30), debug=False
    )
    calls = []

    class GetSolver:
        def browser_fetch(self, url, headers, payload, timeout, method="POST"):
            calls.append({"url": url, "headers": headers, "method": method})
            return TransportResponse(200, json.dumps({"data": [{"id": "m"}]}))

        def browser_get(self, url, timeout):
            calls.append({"url": url, "nav": True})
            return TransportResponse(200, "{}")

        def solve(self, url, timeout, debug=False):
            return type("R", (), {"user_agent": "", "cookies": [], "solved": False})()

        def alive(self):
            return True

        def close(self):
            pass

    manager._ensure_stealth = lambda proxy, debug: GetSolver()
    data = manager.get_json(
        URL, {"Authorization": "Bearer k"}, timeout=5, label="Model list"
    )
    assert data == {"data": [{"id": "m"}]}
    assert calls and calls[0]["method"] == "GET"
    assert calls[0]["headers"] == {"Authorization": "Bearer k"}
    assert "nav" not in calls[0]


def test_settings_timeout_is_clamped_to_ui_bounds():
    assert settings_from_mapping({"cf_bypass_timeout": 9999}).stealth_timeout == 600
    assert settings_from_mapping({"cf_bypass_timeout": 5}).stealth_timeout == 15
    assert settings_from_mapping({"cf_bypass_timeout": 120}).stealth_timeout == 120


def test_playwright_proxy_splits_embedded_credentials():
    from utils.cf_bypass.stealth import _playwright_proxy

    options = _playwright_proxy("http://user:p%40ss@proxy.example.com:8080")
    assert options["server"] == "http://proxy.example.com:8080"
    assert options["username"] == "user"
    assert options["password"] == "p@ss"
    # Plain proxies stay untouched
    assert _playwright_proxy("socks5://127.0.0.1:9050") == {
        "server": "socks5://127.0.0.1:9050"
    }


def test_openrouter_model_metadata_uses_the_bypass_when_enabled(manager, monkeypatch):
    import utils.endpoints.openrouter as openrouter_module

    manager.configure(
        BypassSettings(enabled=True, mode="curl_cffi"), debug=False
    )
    fetched = []

    class FakeManager:
        def get_json(self, url, headers, timeout=20, label=""):
            fetched.append(url)
            return {"data": [{"id": "x/y", "supported_parameters": ["include_reasoning"]}]}

    monkeypatch.setattr(openrouter_module, "bypass_enabled", lambda: True)
    monkeypatch.setattr(openrouter_module, "get_bypass_manager", lambda: FakeManager())
    monkeypatch.setattr(openrouter_module, "_OPENROUTER_MODELS_META", {})

    assert openrouter_module.openrouter_is_reasoning_model("X/Y") is True
    assert fetched == ["https://openrouter.ai/api/v1/models"]


def test_harvest_relevant_matches_hosts_with_nonstandard_ports():
    """Cloudflare also proxies ports like 8443; netloc carries the port,
    cookie domains never do."""
    session = HostSession(host="provider.example.com:8443")
    records = session.harvest_relevant(
        [
            {"name": "cf_clearance", "value": "ok", "domain": ".example.com"},
            {"name": "cf_clearance", "value": "no", "domain": "other.example.net"},
        ]
    )
    assert [r.value for r in records] == ["ok"]


def test_harvest_relevant_still_drops_turnstile_domain_on_plain_host():
    session = HostSession(host="global.nofx.one")
    records = session.harvest_relevant(
        [
            {"name": "cf_clearance", "value": "good", "domain": "global.nofx.one"},
            {"name": "cf_clearance", "value": "iframe", "domain": "challenges.cloudflare.com"},
        ]
    )
    assert [r.value for r in records] == ["good"]
