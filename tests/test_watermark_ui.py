import json
import time

import pytest
from PIL import Image

from core.image.watermark import WatermarkConfig, encode_logo, preset_dict
from core.pipeline import _finish_page
from ui import settings_manager
from ui.ui_models import UIConfigState, map_ui_to_backend_config
from ui.watermark import control_values, from_controls, preview, refresh_font


def test_refresh_font_keeps_available_selection_and_resets_missing_font(tmp_path):
    font = tmp_path / "Regular.ttf"
    font.touch()
    update = refresh_font(tmp_path, font.name)
    assert (font.name, font.name) in update["choices"]
    assert update["value"] == font.name
    font.unlink()
    assert refresh_font(tmp_path, font.name)["value"] == ""


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("fmt", ["png", "jpeg"])
def test_last_result_preview_matches_saved_pixels(tmp_path, batch, fmt):
    state = UIConfigState.from_dict({})
    state.output.output_format = fmt
    state.output.jpeg_quality = 62
    state.output.last_page = {}
    state.output.watermark = WatermarkConfig(
        enabled=True,
        text="Page",
        color="#ee0077",
        rotation=28,
        position="center",
        font_size=72,
    )
    fonts = tmp_path
    config = map_ui_to_backend_config(state, fonts, None, is_batch=batch)
    mode = "RGB" if fmt == "jpeg" else "RGBA"
    clean = Image.new(mode, (500, 800), "#123456")
    path = tmp_path / f"result.{fmt}"
    _finish_page(clean, config, path, mode, time.time())

    last = state.output.last_page["image"]
    assert state.output.last_page["suffix"] == path.suffix
    assert last.tobytes() == clean.tobytes()
    shown = preview(last, state.output.watermark, fonts, fmt, state.output.jpeg_quality)
    assert shown.tobytes() != clean.tobytes()
    with Image.open(path) as saved:
        assert shown.tobytes() == saved.convert(mode).tobytes()


@pytest.mark.parametrize("fmt", ["png", "webp"])
def test_preview_includes_encoder_changes_under_transparency(tmp_path, fmt):
    state = UIConfigState.from_dict({})
    state.output.output_format = "auto"
    state.output.watermark = WatermarkConfig(enabled=True, text="Test")
    state.output.last_page = {}
    config = map_ui_to_backend_config(state, tmp_path, None, is_batch=False)
    page = Image.new("RGBA", (500, 800), (65, 32, 128, 0))
    path = tmp_path / f"result.{fmt}"
    _finish_page(page, config, path, "RGBA", time.time())
    last = state.output.last_page
    shown = preview(
        last["image"], state.output.watermark, tmp_path, last["suffix"].lstrip(".")
    )
    with Image.open(path) as saved:
        assert shown.tobytes() == saved.convert("RGBA").tobytes()


def test_config_and_controls_restore_logo_without_exporting_credentials(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", tmp_path / "config.json")
    logo = tmp_path / "logo.png"
    Image.new("RGBA", (12, 10), (0, 10, 56, 89)).save(logo)
    mark = WatermarkConfig(
        enabled=True,
        kind="image",
        image_base64=encode_logo(logo),
        opacity=77,
        offset_x=-5,
        offset_y=2,
        offset_unit="%",
        rotation=30,
    )
    state = UIConfigState.from_dict(
        {"google_api_key": "test-only", "watermark": preset_dict(mark)}
    )
    state.output.last_page = {"image": Image.new("RGB", (2, 3))}
    settings_manager.save_config(state.to_save_dict())
    data = settings_manager.get_saved_settings()
    assert data["google_api_key"] == "test-only"
    assert "test-only" not in json.dumps(data["watermark"])
    assert "last_page" not in data
    restored = UIConfigState.from_dict(data).output.watermark
    assert restored == mark
    controls = control_values(restored)
    controls[6].save(logo)
    controls[6] = logo
    assert from_controls(*controls) == restored
