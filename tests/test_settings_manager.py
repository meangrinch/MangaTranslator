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
                "upscale_method": "lanczos",
                "outside_text_huggingface_token": "hf_legacy_token",
                "outside_text_flux_backend": "sdcpp",
                "outside_text_flux_low_vram": True,
                "outside_text_flux_sdnq_quant": "8bit",
                "outside_text_flux_sdcpp_diffusion_quant": "Q6_K",
                "outside_text_flux_sdcpp_text_encoder_quant": "Q5_K_XL",
                "outside_text_flux_num_inference_steps": 12,
                "outside_text_flux_luminance_correction": False,
                "outside_text_flux_upscale_small_crops": False,
                "outside_text_flux_group_regions": True,
                "outside_text_flux_preserve_art": False,
                "outside_text_flux_residual_diff_threshold": 0.25,
                "outside_text_osb_text_free_only": True,
                "outside_text_osb_recover_missed_text": False,
                "outside_text_page_filter_min_area_ratio": 0.08,
                "outside_text_osb_font_pack": "Komika Hand",
                "outside_text_osb_line_spacing": 1.25,
                "outside_text_osb_follow_tilt": False,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    loaded = settings_manager.get_saved_settings()

    assert loaded["scale_threshold_to_background"] is False
    assert loaded["spacexai_api_key"] == "xai-old-key"
    assert loaded["resize_method"] == "lanczos"
    assert loaded["huggingface_token"] == "hf_legacy_token"
    assert loaded["outside_text_inpainting_backend"] == "sdcpp"
    assert loaded["outside_text_sdnq_low_vram"] is True
    assert loaded["outside_text_sdnq_quant"] == "8bit"
    assert loaded["outside_text_sdcpp_diffusion_quant"] == "Q6_K"
    assert loaded["outside_text_sdcpp_text_encoder_quant"] == "Q5_K_XL"
    assert loaded["outside_text_inpainting_steps"] == 12
    assert loaded["outside_text_luminance_correction"] is False
    assert loaded["outside_text_upscale_small_crops"] is False
    assert loaded["outside_text_group_inpainting_regions"] is True
    assert loaded["outside_text_preserve_art"] is False
    assert loaded["outside_text_kontext_residual_diff_threshold"] == 0.25
    assert loaded["outside_text_caption_boxes_only"] is True
    assert loaded["outside_text_recover_missed_text"] is False
    assert loaded["outside_text_page_filter_max_area_ratio"] == 0.08
    assert loaded["outside_text_font_pack"] == "Komika Hand"
    assert loaded["outside_text_line_spacing_mult"] == 1.25
    assert loaded["outside_text_follow_tilt"] is False

    # Explicit new keys (including False/0) take precedence over legacy keys
    config_file.write_text(
        json.dumps(
            {
                "auto_threshold": True,
                "scale_threshold_to_background": False,
                "xai_api_key": "xai-old-key",
                "spacexai_api_key": "xai-new-key",
                "outside_text_huggingface_token": "hf_old",
                "huggingface_token": "hf_new",
            }
        ),
        encoding="utf-8",
    )
    precedence = settings_manager.get_saved_settings()
    assert precedence["scale_threshold_to_background"] is False
    assert precedence["spacexai_api_key"] == "xai-new-key"
    assert precedence["huggingface_token"] == "hf_new"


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
    assert reset["outside_text_font_pack"] == "Comicka"


def test_canonical_config_key_order_covers_all_default_keys():
    all_defaults = set(settings_manager.DEFAULT_SETTINGS) | set(
        settings_manager.DEFAULT_BATCH_SETTINGS
    )
    canonical = set(settings_manager.CANONICAL_CONFIG_KEY_ORDER)
    assert all_defaults - canonical == set()


def test_auto_font_size_scale_defaults_and_clamps_on_load_and_save(
    tmp_path, monkeypatch
):
    from ui.ui_models import UIConfigState, map_ui_to_backend_config

    config_file = tmp_path / "config.json"
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    assert settings_manager.DEFAULT_SETTINGS["auto_font_size_scale"] == 1.0
    assert UIConfigState.from_dict({}).rendering.auto_font_size_scale == 1.0

    config_file.write_text(json.dumps({"auto_font_size_scale": 2.0}), encoding="utf-8")
    assert settings_manager.get_saved_settings()["auto_font_size_scale"] == 1.5

    config_file.write_text(json.dumps({"auto_font_size_scale": 0.5}), encoding="utf-8")
    assert settings_manager.get_saved_settings()["auto_font_size_scale"] == 1.0

    state = UIConfigState.from_dict({"auto_font_size_scale": 1.25})
    assert state.to_save_dict()["auto_font_size_scale"] == 1.25
    settings_manager.save_config(state.to_save_dict())
    assert settings_manager.get_saved_settings()["auto_font_size_scale"] == 1.25

    backend = map_ui_to_backend_config(
        ui_state=state,
        fonts_base_dir=tmp_path,
        target_device=None,
    )
    assert backend.rendering.auto_font_size_scale == 1.25


def test_reading_direction_persists_independently_for_single_and_batch(
    tmp_path, monkeypatch
):
    from ui.ui_models import UIConfigState, map_ui_to_backend_config

    config_file = tmp_path / "config.json"
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    assert settings_manager.DEFAULT_SETTINGS["reading_direction"] == "rtl"
    assert settings_manager.DEFAULT_BATCH_SETTINGS["batch_reading_direction"] == "rtl"

    default_state = UIConfigState.from_dict({})
    assert default_state.llm_settings.reading_direction == "rtl"
    assert default_state.batch_reading_direction == "rtl"

    state = UIConfigState.from_dict(
        {"reading_direction": "ltr", "batch_reading_direction": "rtl"}
    )
    save_dict = state.to_save_dict()
    assert save_dict["reading_direction"] == "ltr"
    assert save_dict["batch_reading_direction"] == "rtl"

    settings_manager.save_config(save_dict)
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


def test_pre_v1_config_resets_rfdetr_confidence_thresholds_on_load(
    tmp_path, monkeypatch
):
    config_file = tmp_path / "config.json"
    raw = {
        "confidence": 0.6,
        "panel_confidence": 0.25,
        "outside_text_osb_confidence": 0.5,
        "conjoined_confidence": 0.4,
        "outside_text_tilt_confidence_threshold": 0.65,
    }
    config_file.write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    loaded = settings_manager.get_saved_settings()

    assert loaded["confidence"] == 0.45
    assert loaded["panel_confidence"] == 0.45
    assert loaded["outside_text_confidence"] == 0.45
    assert loaded["conjoined_confidence"] == 0.4
    assert loaded["outside_text_tilt_confidence_threshold"] == 0.65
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
    assert on_disk["confidence"] == 0.45
    assert on_disk["panel_confidence"] == 0.45
    assert on_disk["outside_text_confidence"] == 0.45
    assert "outside_text_osb_confidence" not in on_disk
    assert on_disk["conjoined_confidence"] == 0.4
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
            "panel_confidence": 0.3,
            "outside_text_confidence": 0.55,
        }
    )
    assert "config_version" not in save_msg
    saved_disk = json.loads(config_file.read_text(encoding="utf-8"))
    assert saved_disk["config_version"] == settings_manager.CURRENT_CONFIG_VERSION

    assert settings_manager.migrate_config() is False
    reloaded = settings_manager.get_saved_settings()
    assert reloaded["confidence"] == 0.6
    assert reloaded["panel_confidence"] == 0.3
    assert reloaded["outside_text_confidence"] == 0.55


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
