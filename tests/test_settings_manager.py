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

    assert settings["outside_text_flux_sdcpp_cache_mode"] == "step-skip"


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
