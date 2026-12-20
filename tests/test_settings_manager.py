import json

import pytest

from ui import settings_manager


@pytest.mark.parametrize("old_mode", ["cache-dit", "taylorseer", "dbcache"])
def test_saved_dit_cache_modes_load_as_step_skip(tmp_path, monkeypatch, old_mode):
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps({"outside_text_flux_sdcpp_cache_mode": old_mode}), encoding="utf-8"
    )
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    settings = settings_manager.get_saved_settings()

    assert settings["outside_text_sdcpp_cache_mode"] == "step-skip"


def test_legacy_config_keys_migrate_on_load_and_new_keys_take_precedence(
    tmp_path, monkeypatch
):
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(
            {
                "auto_threshold": False,
                "xai_api_key": "xai-old-key",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    loaded = settings_manager.get_saved_settings()

    assert loaded["scale_threshold_to_background"] is False
    assert loaded["spacexai_api_key"] == "xai-old-key"

    # Explicit new keys (including False/0) take precedence over legacy keys
    config_file.write_text(
        json.dumps(
            {
                "auto_threshold": True,
                "scale_threshold_to_background": False,
                "xai_api_key": "xai-old-key",
                "spacexai_api_key": "xai-new-key",
            }
        ),
        encoding="utf-8",
    )
    precedence = settings_manager.get_saved_settings()
    assert precedence["scale_threshold_to_background"] is False
    assert precedence["spacexai_api_key"] == "xai-new-key"


def test_reset_to_defaults_preserves_migrated_legacy_keys(tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(
            {
                "xai_api_key": "xai-saved",
                "outside_text_huggingface_token": "hf_saved",
                "outside_text_osb_font_pack": "Comicka",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    reset = settings_manager.reset_to_defaults()
    assert reset["spacexai_api_key"] == "xai-saved"
    assert reset["huggingface_token"] == "hf_saved"
    assert reset["outside_text_sfx_font_pack"] == "Comicka"
    assert reset["outside_text_narration_font_pack"] == "Comicka"


def test_legacy_osb_font_migrates_to_both_sfx_and_narration_with_precedence(
    tmp_path, monkeypatch
):
    config_file = tmp_path / "config.json"
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    config_file.write_text(
        json.dumps({"outside_text_font_pack": "Comicka"}), encoding="utf-8"
    )
    loaded = settings_manager.get_saved_settings()
    assert loaded["outside_text_sfx_font_pack"] == "Comicka"
    assert loaded["outside_text_narration_font_pack"] == "Comicka"

    config_file.write_text(
        json.dumps(
            {
                "outside_text_font_pack": "Comicka",
                "outside_text_sfx_font_pack": "",
                "outside_text_narration_font_pack": "Clementine",
            }
        ),
        encoding="utf-8",
    )
    precedence = settings_manager.get_saved_settings()
    assert precedence["outside_text_sfx_font_pack"] == ""
    assert precedence["outside_text_narration_font_pack"] == "Clementine"

    reset = settings_manager.reset_to_defaults()
    assert reset["outside_text_sfx_font_pack"] == ""
    assert reset["outside_text_narration_font_pack"] == "Clementine"


def test_map_ui_to_backend_config_resolves_sfx_narration_fonts_and_batch_fallback(
    tmp_path,
):
    from ui.ui_models import UIConfigState, map_ui_to_backend_config

    state = UIConfigState.from_dict(
        {
            "font_pack": "MainSingle",
            "batch_font_pack": "MainBatch",
            "outside_text_sfx_font_pack": "SfxPack",
            "outside_text_narration_font_pack": "",
        }
    )
    single_cfg = map_ui_to_backend_config(state, tmp_path, None, is_batch=False)
    batch_cfg = map_ui_to_backend_config(state, tmp_path, None, is_batch=True)

    assert single_cfg.outside_text.sfx_font_dir == str(tmp_path / "SfxPack")
    assert single_cfg.outside_text.narration_font_dir == str(tmp_path / "MainSingle")
    assert batch_cfg.outside_text.sfx_font_dir == str(tmp_path / "SfxPack")
    assert batch_cfg.outside_text.narration_font_dir == str(tmp_path / "MainBatch")


def test_canonical_config_key_order_covers_all_default_keys():
    all_defaults = set(settings_manager.DEFAULT_SETTINGS) | set(
        settings_manager.DEFAULT_BATCH_SETTINGS
    )
    canonical = set(settings_manager.CANONICAL_CONFIG_KEY_ORDER)
    assert all_defaults - canonical == set()


def test_reading_direction_persists_independently_for_single_and_batch(
    tmp_path, monkeypatch
):
    from ui.ui_models import UIConfigState, map_ui_to_backend_config

    config_file = tmp_path / "config.json"
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    state = UIConfigState.from_dict(
        {"reading_direction": "ltr", "batch_reading_direction": "rtl"}
    )
    settings_manager.save_config(state.to_save_dict())
    loaded = settings_manager.get_saved_settings()
    assert loaded["reading_direction"] == "ltr"
    assert loaded["batch_reading_direction"] == "rtl"

    single_backend = map_ui_to_backend_config(
        ui_state=state,
        fonts_base_dir=tmp_path,
        target_device=None,
        is_batch=False,
    )
    batch_backend = map_ui_to_backend_config(
        ui_state=state,
        fonts_base_dir=tmp_path,
        target_device=None,
        is_batch=True,
    )
    assert single_backend.translation.reading_direction == "ltr"
    assert batch_backend.translation.reading_direction == "rtl"


def test_pre_v1_config_resets_detection_confidence_thresholds_on_load(
    tmp_path, monkeypatch
):
    config_file = tmp_path / "config.json"
    raw = {
        "confidence": 0.6,
        "panel_confidence": 0.25,
        "outside_text_osb_confidence": 0.5,
        "conjoined_confidence": 0.4,
        "outside_text_outline_ratio": 0.25,
    }
    config_file.write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    loaded = settings_manager.get_saved_settings()

    assert loaded["confidence"] == 0.40
    assert loaded["conjoined_confidence"] == 0.65
    assert loaded["panel_confidence"] == 0.45
    assert loaded["outside_text_sfx_confidence"] == 0.35
    assert loaded["outside_text_narration_confidence"] == 0.45
    assert loaded["outside_text_outline_ratio"] == 0.25
    # Read-only load does not rewrite the file on disk
    assert json.loads(config_file.read_text(encoding="utf-8")) == raw


def test_migrate_config_resets_thresholds_once_and_preserves_later_edits(
    tmp_path, monkeypatch
):
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(
            {
                "confidence": 0.6,
                "panel_confidence": 0.25,
                "outside_text_osb_confidence": 0.5,
                "conjoined_confidence": 0.4,
                "last_seen_version": "1.29.0",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    logged: list[str] = []
    monkeypatch.setattr(
        settings_manager,
        "log_message",
        lambda msg, **kwargs: logged.append(msg),
    )

    assert settings_manager.migrate_config() is True
    on_disk = json.loads(config_file.read_text(encoding="utf-8"))
    assert on_disk["config_version"] == settings_manager.CURRENT_CONFIG_VERSION
    assert on_disk["confidence"] == 0.40
    assert on_disk["conjoined_confidence"] == 0.65
    assert on_disk["panel_confidence"] == 0.45
    assert on_disk["outside_text_sfx_confidence"] == 0.35
    assert on_disk["outside_text_narration_confidence"] == 0.45
    assert "outside_text_confidence" not in on_disk
    assert "outside_text_osb_confidence" not in on_disk
    assert on_disk["last_seen_version"] == "1.29.0"
    assert len(logged) == 1

    # Subsequent migration call is a no-op
    assert settings_manager.migrate_config() is False
    assert len(logged) == 1

    # User customizes thresholds and saves; config_version stays stamped and values persist
    save_msg = settings_manager.save_config(
        {
            **settings_manager.get_saved_settings(),
            "confidence": 0.6,
            "conjoined_confidence": 0.5,
            "panel_confidence": 0.3,
            "outside_text_sfx_confidence": 0.4,
            "outside_text_narration_confidence": 0.55,
        }
    )
    assert "config_version" not in save_msg
    saved_disk = json.loads(config_file.read_text(encoding="utf-8"))
    assert saved_disk["config_version"] == settings_manager.CURRENT_CONFIG_VERSION

    assert settings_manager.migrate_config() is False
    reloaded = settings_manager.get_saved_settings()
    assert reloaded["confidence"] == 0.6
    assert reloaded["conjoined_confidence"] == 0.5
    assert reloaded["panel_confidence"] == 0.3
    assert reloaded["outside_text_sfx_confidence"] == 0.4
    assert reloaded["outside_text_narration_confidence"] == 0.55


def test_v1_config_migrates_single_osb_confidence_to_v2_split(tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(
            {
                "config_version": 1,
                "confidence": 0.35,
                "conjoined_confidence": 0.65,
                "panel_confidence": 0.45,
                "outside_text_confidence": 0.35,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    assert settings_manager.migrate_config() is True
    on_disk = json.loads(config_file.read_text(encoding="utf-8"))
    assert on_disk["config_version"] == 2
    assert on_disk["confidence"] == 0.40
    assert on_disk["outside_text_sfx_confidence"] == 0.35
    assert on_disk["outside_text_narration_confidence"] == 0.45
    assert "outside_text_confidence" not in on_disk


def test_migrate_config_handles_missing_and_minimal_configs_quietly(
    tmp_path, monkeypatch
):
    config_file = tmp_path / "config.json"
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    logged: list[str] = []
    monkeypatch.setattr(
        settings_manager,
        "log_message",
        lambda msg, **kwargs: logged.append(msg),
    )

    # Fresh install: no config.json yet
    assert settings_manager.migrate_config() is False
    assert not config_file.exists()
    assert logged == []

    # Minimal config created by update_checker before user ever saved settings
    config_file.write_text(
        json.dumps({"last_seen_version": "1.30.0"}), encoding="utf-8"
    )
    assert settings_manager.migrate_config() is True
    on_disk = json.loads(config_file.read_text(encoding="utf-8"))
    assert on_disk == {
        "last_seen_version": "1.30.0",
        "config_version": settings_manager.CURRENT_CONFIG_VERSION,
    }
    assert logged == []


def test_reset_to_defaults_raises_when_existing_config_unreadable(
    tmp_path, monkeypatch
):
    config_file = tmp_path / "config.json"
    config_file.write_text("{corrupt", encoding="utf-8")
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    with pytest.raises(RuntimeError, match="preserve API keys"):
        settings_manager.reset_to_defaults()


def test_get_saved_settings_preserves_custom_model_name_for_static_provider(
    tmp_path, monkeypatch
):
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(
            {
                "config_version": settings_manager.CURRENT_CONFIG_VERSION,
                "provider": "Google",
                "provider_models": {"Google": "gemini-custom-preview"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    loaded = settings_manager.get_saved_settings()
    assert loaded["model_name"] == "gemini-custom-preview"


def test_save_config_preserves_none_and_hidden_settings(tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(
            {
                "config_version": settings_manager.CURRENT_CONFIG_VERSION,
                "effort": "high",
                "verbosity": "high",
                "service_tier": "flex",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    settings_manager.save_config(
        {
            "provider": "OpenRouter",
            "model_name": None,
            "max_tokens": None,
            "effort": None,
            "verbosity": None,
            "service_tier": None,
        }
    )
    on_disk = json.loads(config_file.read_text(encoding="utf-8"))
    assert on_disk["model_name"] is None
    assert on_disk["max_tokens"] is None
    assert on_disk["effort"] == "high"
    assert on_disk["verbosity"] == "high"
    assert on_disk["service_tier"] == "flex"


def test_service_tier_round_trips_through_ui_state_and_backend_config(tmp_path):
    from ui.ui_models import UIConfigState, map_ui_to_backend_config

    state = UIConfigState.from_dict({"provider": "Google", "service_tier": "priority"})
    assert state.general.service_tier == "priority"
    assert state.to_save_dict()["service_tier"] == "priority"
    backend = map_ui_to_backend_config(state, tmp_path, None)
    assert backend.translation.service_tier == "priority"


def test_to_save_dict_preserves_batch_previous_context_image_count():
    from ui.ui_models import UIConfigState

    state = UIConfigState.from_dict(
        {
            "send_full_page_context": False,
            "ocr_method": "manga-ocr",
            "batch_previous_context_image_count": 3,
        }
    )
    assert state.to_save_dict()["batch_previous_context_image_count"] == 3


def test_split_long_strips_lives_in_output_settings_and_maps_to_backend(tmp_path):
    from ui.ui_models import UIConfigState, map_ui_to_backend_config

    default_state = UIConfigState.from_dict({})
    assert default_state.output.split_long_strips is True
    assert not hasattr(default_state.general, "split_long_strips")
    assert default_state.to_save_dict()["split_long_strips"] is True

    stitched_state = UIConfigState.from_dict({"split_long_strips": False})
    assert stitched_state.output.split_long_strips is False
    assert stitched_state.to_save_dict()["split_long_strips"] is False

    backend = map_ui_to_backend_config(stitched_state, tmp_path, None, is_batch=False)
    assert backend.output.split_long_strips is False


def test_batch_continue_context_across_queue_defaults_false_and_round_trips():
    from ui.ui_models import UIConfigState

    default_state = UIConfigState.from_dict({})
    assert default_state.batch_continue_context_across_queue is False
    assert default_state.to_save_dict()["batch_continue_context_across_queue"] is False

    enabled_state = UIConfigState.from_dict(
        {"batch_continue_context_across_queue": True}
    )
    assert enabled_state.batch_continue_context_across_queue is True
    assert enabled_state.to_save_dict()["batch_continue_context_across_queue"] is True
