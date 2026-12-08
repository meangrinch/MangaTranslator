import pytest
import torch

from core.config import (
    MangaTranslatorConfig,
    RenderingConfig,
    TranslationConfig,
)
from core.validation import (
    clamp_settings,
    validate_batch_input_path,
    validate_config,
    validate_core_inputs,
    validate_zip_file,
)
from ui.utils import validate_api_key
from utils.exceptions import ValidationError


def _config(**kwargs):
    return MangaTranslatorConfig(device=torch.device("cpu"), **kwargs)


def test_clamp_settings_dict():
    settings = {
        "temperature": 5.0,
        "top_k": 100,
        "jpeg_quality": 0,
        "max_tokens": None,
        "png_compression": True,
        "auto_font_size_scale": 2,
        "unknown": 999,
    }
    clamped = clamp_settings(settings)
    assert clamped == {
        "temperature": 2.0,
        "top_k": 64,
        "jpeg_quality": 1,
        "max_tokens": None,
        "png_compression": True,
        "auto_font_size_scale": 1.5,
        "unknown": 999,
    }
    assert isinstance(clamped["top_k"], int)
    assert settings["temperature"] == 5.0
    assert clamp_settings({"auto_font_size_scale": 0.5})["auto_font_size_scale"] == 1.0


def test_clamp_settings_config_object():
    config = _config(parallel_requests=100)
    config.translation.temperature = 9.0
    config.rendering.max_font_size = 1
    config.rendering.min_font_size = 1
    config.rendering.auto_font_size_scale = 2.0
    config.output.image_upscale_factor = 20.0
    config.preprocessing.upscale_factor = 0.1
    config.outside_text.inpainting_steps = 99
    config.outside_text.min_area_ignore_ratio = 0.5
    config.outside_text.line_spacing_mult = 5.0

    assert clamp_settings(config) is config
    assert config.translation.temperature == 2.0
    assert config.rendering.max_font_size == 5
    assert config.rendering.min_font_size == 4
    assert config.rendering.auto_font_size_scale == 1.5
    assert config.output.image_upscale_factor == 8.0
    assert config.preprocessing.upscale_factor == 1.0
    assert config.outside_text.inpainting_steps == 30
    assert config.outside_text.min_area_ignore_ratio == 0.05
    assert config.outside_text.line_spacing_mult == 2.0
    assert config.parallel_requests == 20


def test_validate_config_inpainting_backend_and_sdnq_quant():
    config = _config()
    config.outside_text.inpainting_method = "flux_klein_4b"
    config.outside_text.inpainting_backend = "nunchaku"
    with pytest.raises(ValidationError):
        validate_config(config)

    config.outside_text.inpainting_method = "flux_kontext"
    validate_config(config)

    config.outside_text.inpainting_method = "flux_klein_4b"
    config.outside_text.inpainting_backend = "sdnq"
    config.outside_text.sdnq_quant = "8bit"
    validate_config(config)

    config.outside_text.sdnq_quant = "bogus"
    with pytest.raises(ValidationError):
        validate_config(config)

    config.outside_text.inpainting_backend = "sdcpp"
    validate_config(config)


def test_validate_config_ignores_backend_for_non_diffusion_methods():
    config = _config()
    config.outside_text.inpainting_method = "lama_manga"
    config.outside_text.inpainting_backend = "nunchaku"
    validate_config(config)


def test_validate_batch_input_path(tmp_path):
    assert validate_batch_input_path(tmp_path) == tmp_path

    path_list = tmp_path / "failed_paths.txt"
    path_list.write_text("")
    assert validate_batch_input_path(path_list) == path_list

    comic = tmp_path / "chapter.CBZ"
    comic.write_bytes(b"")
    assert validate_batch_input_path(comic) == comic
    assert validate_zip_file(comic) == comic

    image = tmp_path / "page.png"
    image.write_bytes(b"")
    with pytest.raises(ValidationError):
        validate_batch_input_path(image)

    with pytest.raises(FileNotFoundError):
        validate_batch_input_path(tmp_path / "missing")


@pytest.fixture
def dirs(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    fonts = tmp_path / "fonts"
    (fonts / "Pack").mkdir(parents=True)
    (fonts / "Pack" / "font.ttf").write_bytes(b"")
    return models, fonts


def test_validate_core_inputs_ok(dirs):
    models, fonts = dirs
    font_dir = validate_core_inputs(
        TranslationConfig(), RenderingConfig(font_dir="Pack"), models, fonts
    )
    assert font_dir == (fonts / "Pack").resolve()


@pytest.mark.parametrize(
    ("translation", "rendering"),
    [
        (TranslationConfig(), RenderingConfig(font_dir="Pack", min_font_size=40)),
        (TranslationConfig(reading_direction="ttb"), RenderingConfig(font_dir="Pack")),
        (TranslationConfig(model_name=""), RenderingConfig(font_dir="Pack")),
    ],
)
def test_validate_core_inputs_rejects_bad_config(dirs, translation, rendering):
    models, fonts = dirs
    with pytest.raises(ValidationError):
        validate_core_inputs(translation, rendering, models, fonts)


def test_validate_core_inputs_rejects_empty_font_pack(dirs):
    models, fonts = dirs
    (fonts / "Empty").mkdir()
    with pytest.raises(ValidationError):
        validate_core_inputs(
            TranslationConfig(), RenderingConfig(font_dir="Empty"), models, fonts
        )


@pytest.mark.parametrize(
    ("api_key", "expected_valid"),
    [
        ("LLM_1607358788850350_nx9examplekeyLJY", True),
        ("LLM|1607358788850350|nx9examplekeyLJY", False),
        ("LLM_short", False),
    ],
)
def test_validate_meta_model_api_key(api_key, expected_valid):
    valid, msg = validate_api_key(api_key, "Meta Model")
    assert valid is expected_valid
    if not expected_valid:
        assert "LLM_" in msg
