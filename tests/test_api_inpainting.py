import base64
import sys
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from core.caching import get_cache
from core.config import MangaTranslatorConfig, OutsideTextConfig
from core.image.inpainting import ApiInpainter, make_flux_inpainter
from core.validation import validate_config
from utils.endpoints.image_edit import (
    call_image_edit_endpoint,
    closest_aspect_ratio,
    supported_aspect_ratios,
)
from utils.exceptions import TranslationError, ValidationError


def _png_b64(color=(12, 34, 56), size=(64, 64)) -> str:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


class _DummyResponse:
    def __init__(self, payload: dict):
        self._payload = payload
        self.status_code = 200
        self.text = ""

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_google_image_edit_payload_and_skips_thought_images(monkeypatch):
    captured = {}
    thought_b64 = _png_b64(color=(255, 0, 0), size=(32, 32))
    final_b64 = _png_b64(color=(0, 200, 100), size=(32, 32))

    def fake_post(url, headers=None, json=None, data=None, files=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return _DummyResponse(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "thought": True,
                                    "inlineData": {
                                        "mimeType": "image/png",
                                        "data": thought_b64,
                                    },
                                },
                                {
                                    "inlineData": {
                                        "mimeType": "image/png",
                                        "data": final_b64,
                                    },
                                },
                            ]
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr("utils.endpoints._http.requests.post", fake_post)
    out = call_image_edit_endpoint(
        provider="Google",
        api_key="test-key",
        model_name="gemini-nano-banana-3",
        image=Image.new("RGB", (64, 64), (10, 10, 10)),
        prompt="Erase text",
        aspect_ratio="1:1",
    )

    assert captured["url"].endswith(
        "/v1beta/models/gemini-nano-banana-3:generateContent"
    )
    assert captured["headers"]["x-goog-api-key"] == "test-key"
    gen_cfg = captured["json"]["generationConfig"]
    assert gen_cfg["responseModalities"] == ["IMAGE"]
    assert gen_cfg["imageConfig"] == {"imageSize": "1K", "aspectRatio": "1:1"}
    assert out.getpixel((0, 0)) == (0, 200, 100)


def test_openai_image_edit_uses_multipart_and_custom_size_for_gpt_image_26(monkeypatch):
    captured = {}
    out_b64 = _png_b64(color=(40, 80, 120), size=(64, 48))

    def fake_post(url, headers=None, json=None, data=None, files=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["data"] = data
        captured["files"] = files
        return _DummyResponse({"data": [{"b64_json": out_b64}]})

    monkeypatch.setattr("utils.endpoints._http.requests.post", fake_post)
    out = call_image_edit_endpoint(
        provider="OpenAI",
        api_key="sk-test",
        model_name="gpt-image-2.6-sunburst",
        image=Image.new("RGB", (400, 200), (255, 255, 255)),
        prompt="Erase text",
    )

    assert captured["url"] == "https://api.openai.com/v1/images/edits"
    assert captured["data"]["model"] == "gpt-image-2.6-sunburst"
    assert captured["data"]["output_format"] == "png"
    w_s, h_s = captured["data"]["size"].split("x")
    assert int(w_s) % 16 == 0 and int(h_s) % 16 == 0
    assert int(w_s) > int(h_s)
    assert captured["files"][0][0] == "image"
    assert out.getpixel((0, 0)) == (40, 80, 120)


def test_openrouter_image_edit_uses_unified_images_endpoint(monkeypatch):
    captured = {}
    out_b64 = _png_b64(color=(15, 25, 35), size=(32, 32))

    def fake_post(url, headers=None, json=None, data=None, files=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        return _DummyResponse({"data": [{"b64_json": out_b64}]})

    monkeypatch.setattr("utils.endpoints._http.requests.post", fake_post)
    out = call_image_edit_endpoint(
        provider="OpenRouter",
        api_key="or-key",
        model_name="x-ai/grok-imagine-image-2.0",
        image=Image.new("RGB", (100, 100), (0, 0, 0)),
        prompt="Erase text",
        aspect_ratio="1:1",
    )

    assert captured["url"] == "https://openrouter.ai/api/v1/images"
    assert captured["json"]["model"] == "x-ai/grok-imagine-image-2.0"
    assert captured["json"]["response_format"] == "b64_json"
    assert captured["json"]["aspect_ratio"] == "1:1"
    refs = captured["json"]["input_references"]
    assert len(refs) == 1
    assert refs[0]["type"] == "image_url"
    assert refs[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert out.getpixel((0, 0)) == (15, 25, 35)


def test_image_edit_validation_and_blocked_errors(monkeypatch):
    img = Image.new("RGB", (32, 32))
    with pytest.raises(ValidationError):
        call_image_edit_endpoint("Google", "", "gemini-nano-banana-3", img, "p")
    with pytest.raises(ValidationError):
        call_image_edit_endpoint("OpenRouter", "key", "", img, "p")

    monkeypatch.setattr(
        "utils.endpoints._http.requests.post",
        lambda *a, **kw: _DummyResponse({"promptFeedback": {"blockReason": "SAFETY"}}),
    )
    with pytest.raises(TranslationError, match="SAFETY"):
        call_image_edit_endpoint("Google", "key", "gemini-nano-banana-3", img, "p")


def test_aspect_ratio_helpers():
    nb3_ratios = supported_aspect_ratios("Google", "gemini-nano-banana-3")
    pro_ratios = supported_aspect_ratios("Google", "gemini-3-pro-image")
    assert "1:4" in nb3_ratios and "1:4" not in pro_ratios
    assert closest_aspect_ratio(200, 800, nb3_ratios) == "1:4"
    assert closest_aspect_ratio(600, 600, pro_ratios) == "1:1"


def test_api_inpainter_aligns_crop_caches_and_composites(monkeypatch):
    get_cache().clear_all()
    calls = []

    def fake_call(
        provider, api_key, model_name, image, prompt, aspect_ratio=None, debug=False
    ):
        calls.append((provider, model_name, image.size, aspect_ratio, prompt))
        return Image.new("RGB", image.size, (10, 220, 30))

    monkeypatch.setattr("core.image.inpainting.call_image_edit_endpoint", fake_call)

    inpainter = make_flux_inpainter(
        "api",
        device=None,
        huggingface_token="",
        num_inference_steps=4,
        backend="sdnq",
        low_vram=False,
        residual_diff_threshold=0.15,
        luminance_correction=False,
        upscale_small_crops=True,
        sdcpp_cache_mode="step-skip",
        sdcpp_diffusion_quant="Q4_K_M",
        sdcpp_text_encoder_quant="Q4_K_XL",
        api_provider="Google",
        api_model="gemini-nano-banana-3",
        api_key="test-key",
    )
    assert isinstance(inpainter, ApiInpainter)

    source = Image.new("RGB", (300, 300), (200, 200, 200))
    mask = np.zeros((300, 300), dtype=bool)
    mask[100:140, 100:160] = True

    res1 = inpainter.inpaint_mask(
        source,
        mask,
        seed=1,
        strict_mask_clipping=True,
    )
    assert len(calls) == 1
    assert res1.getpixel((120, 120)) == (10, 220, 30)
    # Outside mask stays untouched
    assert res1.getpixel((10, 10)) == (200, 200, 200)

    # Identical call with seed=1 hits cache (0 extra API calls)
    res2 = inpainter.inpaint_mask(
        source,
        mask,
        seed=1,
        strict_mask_clipping=True,
    )
    assert len(calls) == 1
    assert res2.getpixel((120, 120)) == (10, 220, 30)


def test_validation_and_cli_api_osb_flags(monkeypatch, tmp_path):
    cfg_bad_provider = MangaTranslatorConfig(
        outside_text=OutsideTextConfig(
            inpainting_method="api", api_provider="BogusProvider"
        )
    )
    with pytest.raises(ValidationError, match="Unsupported OSB API provider"):
        validate_config(cfg_bad_provider)

    cfg_missing_or_model = MangaTranslatorConfig(
        outside_text=OutsideTextConfig(
            inpainting_method="api", api_provider="OpenRouter", api_model=""
        )
    )
    with pytest.raises(ValidationError, match="OpenRouter"):
        validate_config(cfg_missing_or_model)

    import main as cli_main
    from core import pipeline
    from utils import logging as log_mod

    img_path = tmp_path / "page.png"
    Image.new("RGB", (32, 32)).save(img_path)
    captured = []

    def fake_run(input_path, config, output_path, saved_paths_out=None, **_):
        captured.append(config.outside_text)
        return Image.new("RGB", (32, 32))

    monkeypatch.setattr(pipeline, "translate_and_render", fake_run)
    monkeypatch.setattr(log_mod, "log_message", lambda *_, **__: None)
    monkeypatch.setattr(log_mod, "init_file_logging", lambda: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--input",
            str(img_path),
            "--test-mode",
            "--osb-inpainting-method",
            "api",
            "--osb-api-provider",
            "Google",
            "--osb-api-model",
            "gemini-nano-banana-2.1",
        ],
    )
    cli_main.main()
    assert len(captured) == 1
    assert captured[0].inpainting_method == "api"
    assert captured[0].api_provider == "Google"
    assert captured[0].api_model == "gemini-nano-banana-2.1"


def test_openrouter_image_model_filtering_and_provider_model_memory(
    tmp_path, monkeypatch
):
    from ui import settings_manager
    from ui import utils as ui_utils

    config_file = tmp_path / "config.json"
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)
    ui_utils.OPENROUTER_MODEL_CACHE.clear()

    raw_models = [
        {
            "id": "x-ai/grok-imagine-image-2.0",
            "architecture": {
                "input_modalities": ["text", "image"],
                "output_modalities": ["image"],
            },
            "supported_parameters": {
                "input_references": {"type": "range", "min": 0, "max": 5},
            },
        },
        {
            "id": "google/gemini-nano-banana-3",
            "architecture": {
                "input_modalities": ["image", "text"],
                "output_modalities": ["image", "text"],
            },
            "supported_parameters": {
                "input_references": {"type": "range", "min": 0, "max": 14},
            },
        },
        {
            "id": "recraft/recraft-v2",
            "architecture": {
                "input_modalities": ["text"],
                "output_modalities": ["image"],
            },
            "supported_parameters": {},
        },
        {
            "id": "recraft/recraft-v4-vector",
            "architecture": {
                "input_modalities": ["text", "image"],
                "output_modalities": ["image"],
            },
            "supported_parameters": {
                "input_references": {"type": "range", "min": 0, "max": 1},
                "output_format": {"type": "enum", "values": ["svg"]},
            },
        },
        {
            "id": "x-ai/grok-imagine-image-2.0:batch",
            "architecture": {
                "input_modalities": ["text", "image"],
                "output_modalities": ["image"],
            },
            "supported_parameters": {
                "input_references": {"type": "range", "min": 0, "max": 5},
            },
        },
    ]

    fetched_urls = []

    def fake_get(url, *a, **kw):
        fetched_urls.append(url)
        return _DummyResponse({"data": raw_models})

    monkeypatch.setattr("ui.utils.requests.get", fake_get)

    settings_manager.save_config(
        {
            "outside_text_api_provider": "OpenRouter",
            "outside_text_api_model": "x-ai/grok-imagine-image-2.0",
        }
    )
    upd = ui_utils.update_osb_api_provider_ui("OpenRouter")
    assert fetched_urls == ["https://openrouter.ai/api/v1/images/models"]
    assert upd["choices"] == [
        "google/gemini-nano-banana-3",
        "x-ai/grok-imagine-image-2.0",
    ]
    assert upd["value"] == "x-ai/grok-imagine-image-2.0"

    settings_manager.save_config(
        {
            "outside_text_api_provider": "OpenAI",
            "outside_text_api_model": "gpt-image-2.6-flare",
        }
    )
    upd_openai = ui_utils.update_osb_api_provider_ui("OpenAI")
    assert "gpt-image-2.6-sunburst" in upd_openai["choices"]
    assert "gpt-image-2.6-flare" in upd_openai["choices"]
    assert upd_openai["value"] == "gpt-image-2.6-flare"

    upd_or_again = ui_utils.update_osb_api_provider_ui("OpenRouter")
    assert upd_or_again["value"] == "x-ai/grok-imagine-image-2.0"
    assert len(fetched_urls) == 1  # served from cache


def test_openai_custom_size_bounds_and_aspect_ratio_preservation():
    from utils.endpoints.image_edit import _openai_size_param

    for model in ("gpt-image-2.6-sunburst", "gpt-image-2.5-flare", "gpt-image-2"):
        assert supported_aspect_ratios("OpenAI", model) == ()
        for w, h in [
            (256, 800),
            (900, 256),
            (256, 1280),
            (1500, 500),
            (500, 1500),
            (1400, 700),
        ]:
            size = _openai_size_param(model, w, h)
            ow, oh = map(int, size.split("x"))
            assert ow % 16 == 0 and oh % 16 == 0
            assert 512 <= ow <= 2048 and 512 <= oh <= 2048
            assert max(ow / oh, oh / ow) <= 3.0
            expected_ar = max(1.0 / 3.0, min(3.0, w / h))
            actual_ar = ow / oh
            assert max(actual_ar / expected_ar, expected_ar / actual_ar) <= 1.05


def test_api_inpainter_pads_extreme_openai_crop_and_caches_regardless_of_seed(
    monkeypatch,
):
    get_cache().clear_all()
    sent_sizes = []

    def fake_call(
        provider, api_key, model_name, image, prompt, aspect_ratio=None, debug=False
    ):
        sent_sizes.append(image.size)
        return Image.new("RGB", image.size, (50, 150, 200))

    monkeypatch.setattr("core.image.inpainting.call_image_edit_endpoint", fake_call)

    inpainter = ApiInpainter(
        provider="OpenAI",
        model_name="gpt-image-2.6-sunburst",
        api_key="sk-test",
        luminance_correction=False,
    )
    # Narrow tall page where a vertical SFX mask exceeds 1:3 aspect ratio
    source = Image.new("RGB", (260, 1300), (240, 240, 240))
    mask = np.zeros((1300, 260), dtype=bool)
    mask[50:1250, 100:160] = True

    res1 = inpainter.inpaint_mask(source, mask, seed=-1, strict_mask_clipping=True)
    assert len(sent_sizes) == 1
    sw, sh = sent_sizes[0]
    assert max(sw / sh, sh / sw) <= 3.05
    assert res1.getpixel((130, 600)) == (50, 150, 200)

    # Re-running with a different random seed still hits cache (seed is not sent to API)
    res2 = inpainter.inpaint_mask(source, mask, seed=99999, strict_mask_clipping=True)
    assert len(sent_sizes) == 1
    assert res2.getpixel((130, 600)) == (50, 150, 200)


def test_validation_skips_api_osb_when_disabled_or_upscaling_only(
    monkeypatch, tmp_path
):
    cfg_disabled = MangaTranslatorConfig(
        outside_text=OutsideTextConfig(
            enabled=False,
            inpainting_method="api",
            api_provider="OpenRouter",
            api_model="",
        )
    )
    validate_config(cfg_disabled)

    cfg_upscale = MangaTranslatorConfig(
        upscaling_only=True,
        outside_text=OutsideTextConfig(
            enabled=True,
            inpainting_method="api",
            api_provider="OpenRouter",
            api_model="",
        ),
    )
    validate_config(cfg_upscale)

    import main as cli_main
    from core import pipeline
    from utils import logging as log_mod

    img_path = tmp_path / "page.png"
    Image.new("RGB", (32, 32)).save(img_path)
    called = []
    monkeypatch.setattr(
        pipeline,
        "translate_and_render",
        lambda *a, **kw: (called.append(True), Image.new("RGB", (32, 32)))[1],
    )
    monkeypatch.setattr(log_mod, "log_message", lambda *_, **__: None)
    monkeypatch.setattr(log_mod, "init_file_logging", lambda: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--input",
            str(img_path),
            "--test-mode",
            "--no-osb",
            "--osb-inpainting-method",
            "api",
            "--osb-api-provider",
            "OpenRouter",
        ],
    )
    cli_main.main()
    assert called == [True]


def test_openrouter_per_model_aspect_ratios_and_custom_model_preserved(
    tmp_path, monkeypatch
):
    from ui import settings_manager
    from ui import utils as ui_utils

    config_file = tmp_path / "config.json"
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)
    ui_utils.OPENROUTER_MODEL_CACHE.clear()

    raw_models = [
        {
            "id": "openai/gpt-image-1.5",
            "architecture": {
                "input_modalities": ["text", "image"],
                "output_modalities": ["image"],
            },
            "supported_parameters": {
                "input_references": {"type": "range", "min": 0, "max": 4},
                "aspect_ratio": {
                    "type": "enum",
                    "values": ["1:1", "3:2", "2:3", "auto"],
                },
            },
        },
        {
            "id": "custom/no-ar-model",
            "architecture": {
                "input_modalities": ["text", "image"],
                "output_modalities": ["image"],
            },
            "supported_parameters": {
                "input_references": {"type": "range", "min": 0, "max": 1},
            },
        },
    ]

    monkeypatch.setattr(
        "ui.utils.requests.get", lambda *a, **kw: _DummyResponse({"data": raw_models})
    )

    # Save a custom OpenRouter model not in the fetched list
    settings_manager.save_config(
        {
            "outside_text_api_provider": "OpenRouter",
            "outside_text_api_model": "my-org/custom-edit-model",
        }
    )
    upd = ui_utils.fetch_and_update_openrouter_image_models()
    assert upd["value"] == "my-org/custom-edit-model"
    assert "my-org/custom-edit-model" in upd["choices"]

    # Registered per-model aspect ratios should be used (ignoring non-numeric "auto")
    assert supported_aspect_ratios("OpenRouter", "openai/gpt-image-1.5") == (
        "1:1",
        "3:2",
        "2:3",
    )
    assert supported_aspect_ratios("OpenRouter", "custom/no-ar-model") == ()
    assert "21:9" in supported_aspect_ratios("OpenRouter", "unregistered/model")


def test_image_edit_wraps_url_download_and_decode_errors(monkeypatch):
    import requests

    img = Image.new("RGB", (32, 32))

    monkeypatch.setattr(
        "utils.endpoints._http.requests.post",
        lambda *a, **kw: _DummyResponse({"data": [{"b64_json": "!!!not-base64!!!"}]}),
    )
    with pytest.raises(TranslationError, match="decode"):
        call_image_edit_endpoint(
            "OpenAI", "sk-test", "gpt-image-2.6-sunburst", img, "p"
        )

    monkeypatch.setattr(
        "utils.endpoints._http.requests.post",
        lambda *a, **kw: _DummyResponse(
            {"data": [{"url": "https://example.com/missing.png"}]}
        ),
    )

    def fail_get(*a, **kw):
        raise requests.exceptions.ConnectionError("boom")

    monkeypatch.setattr("utils.endpoints.image_edit.requests.get", fail_get)
    with pytest.raises(TranslationError, match="download|decode"):
        call_image_edit_endpoint(
            "OpenAI", "sk-test", "gpt-image-2.6-sunburst", img, "p"
        )


def test_save_config_tracks_osb_api_provider_models_change(tmp_path, monkeypatch):
    from ui import settings_manager

    config_file = tmp_path / "config.json"
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    settings_manager.save_config(
        {
            "outside_text_api_provider": "Google",
            "outside_text_api_model": "gemini-nano-banana-3",
        }
    )
    msg = settings_manager.save_config(
        {
            "outside_text_api_provider": "Google",
            "outside_text_api_model": "gemini-3-pro-image",
        }
    )
    assert "outside_text_api_provider_models" in msg
