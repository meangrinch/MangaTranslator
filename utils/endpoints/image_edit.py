import base64
import binascii
import json
from io import BytesIO
from typing import Any

import requests
from PIL import Image

from utils.exceptions import TranslationError, ValidationError
from utils.logging import log_message

from ._http import COMMON_STATUS_HINTS, api_error, post_with_retries
from .google import _SAFETY_SETTINGS

_GOOGLE_BASE_ASPECT_RATIOS: tuple[str, ...] = (
    "1:1",
    "2:3",
    "3:2",
    "3:4",
    "4:3",
    "4:5",
    "5:4",
    "9:16",
    "16:9",
    "21:9",
)
_GOOGLE_EXTENDED_ASPECT_RATIOS: tuple[str, ...] = (
    *_GOOGLE_BASE_ASPECT_RATIOS,
    "1:4",
    "4:1",
    "1:8",
    "8:1",
)
_OPENAI_LEGACY_SIZES: tuple[tuple[str, float], ...] = (
    ("1024x1024", 1.0),
    ("1536x1024", 1.5),
    ("1024x1536", 1024.0 / 1536.0),
)
_OPENAI_CUSTOM_AR_BOUNDS: tuple[float, float] = (1.0 / 3.0, 3.0)
_OPENROUTER_MODEL_ASPECT_RATIOS: dict[str, tuple[str, ...]] = {}


def _parse_aspect_ratio(ratio_str: str) -> float | None:
    if ":" not in ratio_str:
        return None
    w_s, h_s = ratio_str.split(":", 1)
    try:
        w_val, h_val = float(w_s), float(h_s)
    except ValueError:
        return None
    if w_val <= 0 or h_val <= 0:
        return None
    return w_val / h_val


def _aspect_ratio_value(ratio_str: str) -> float:
    w_s, h_s = ratio_str.split(":", 1)
    return float(w_s) / float(h_s)


def _is_openai_custom_size_model(model_name: str) -> bool:
    return "gpt-image-2" in (model_name or "").lower()


def register_openrouter_image_models(raw_models: list[dict[str, Any]]) -> None:
    """Cache per-model supported aspect ratios from `/api/v1/images/models`."""
    for model in raw_models:
        if not isinstance(model, dict):
            continue
        model_id = str(model.get("id") or "").strip()
        if not model_id:
            continue
        supported_params = model.get("supported_parameters")
        if not isinstance(supported_params, dict):
            continue
        ar_param = supported_params.get("aspect_ratio")
        if isinstance(ar_param, dict):
            raw_vals = ar_param.get("values") or []
            valid = tuple(
                str(v)
                for v in raw_vals
                if isinstance(v, str) and _parse_aspect_ratio(v) is not None
            )
            _OPENROUTER_MODEL_ASPECT_RATIOS[model_id] = valid
        else:
            _OPENROUTER_MODEL_ASPECT_RATIOS[model_id] = ()


def supported_aspect_ratios(provider: str, model_name: str) -> tuple[str, ...]:
    """Discrete aspect ratios a provider/model accepts, or empty if arbitrary/unsupported."""
    if provider == "Google":
        lm = (model_name or "").lower()
        if "gemini-3-pro-image" in lm:
            return _GOOGLE_BASE_ASPECT_RATIOS
        return _GOOGLE_EXTENDED_ASPECT_RATIOS
    if provider == "OpenAI":
        if _is_openai_custom_size_model(model_name):
            return ()
        return ("1:1", "3:2", "2:3")
    if provider == "OpenRouter":
        key = (model_name or "").strip()
        if key in _OPENROUTER_MODEL_ASPECT_RATIOS:
            return _OPENROUTER_MODEL_ASPECT_RATIOS[key]
        return _GOOGLE_BASE_ASPECT_RATIOS
    return ()


def supported_aspect_ratio_bounds(
    provider: str, model_name: str
) -> tuple[float, float] | None:
    """Continuous (min_ar, max_ar) bounds when a model takes arbitrary sizes."""
    if provider == "OpenAI" and _is_openai_custom_size_model(model_name):
        return _OPENAI_CUSTOM_AR_BOUNDS
    return None


def closest_aspect_ratio(
    width: int, height: int, ratios: tuple[str, ...]
) -> str | None:
    """Closest ratio string in `ratios` to width/height (in log-ratio space)."""
    if not ratios or width <= 0 or height <= 0:
        return None
    target = width / height
    return min(
        ratios,
        key=lambda r: (
            abs((_aspect_ratio_value(r) / target) - 1.0)
            if _aspect_ratio_value(r) >= target
            else abs((target / _aspect_ratio_value(r)) - 1.0)
        ),
    )


def _image_to_png_bytes(image: Image.Image) -> bytes:
    if image.mode != "RGB":
        image = image.convert("RGB")
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _decode_base64_image(b64_data: str) -> Image.Image:
    try:
        raw = base64.b64decode(b64_data)
        with Image.open(BytesIO(raw)) as img:
            return img.convert("RGB")
    except (binascii.Error, ValueError, OSError) as e:
        raise TranslationError(f"Failed to decode base64 image from API: {e}") from e


def _decode_image_url_or_data(url: str, timeout: int = 120) -> Image.Image:
    if url.startswith("data:"):
        _, _, b64_part = url.partition(",")
        if not b64_part:
            raise TranslationError("Image API returned malformed data URL")
        return _decode_base64_image(b64_part)
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        with Image.open(BytesIO(resp.content)) as img:
            return img.convert("RGB")
    except (requests.exceptions.RequestException, ValueError, OSError) as e:
        raise TranslationError(
            f"Failed to download/decode image from API URL: {e}"
        ) from e


def _google_image_size(width: int, height: int) -> str:
    return "2K" if max(width, height) > 1280 else "1K"


def _openai_size_param(model_name: str, width: int, height: int) -> str:
    if _is_openai_custom_size_model(model_name):
        # GPT Image 2 / 2.5 / 2.6 accepts custom WxH multiples of 16 up to 3840px, ratio <= 3:1
        min_ar, max_ar = _OPENAI_CUSTOM_AR_BOUNDS
        ar = max(min_ar, min(max_ar, width / max(1, height)))
        target_pixels = 1_048_576 if max(width, height) <= 1280 else 2_097_152
        ideal_w = (target_pixels * ar) ** 0.5
        ideal_h = (target_pixels / ar) ** 0.5
        longest = max(ideal_w, ideal_h)
        if longest > 2048.0:
            scale = 2048.0 / longest
            ideal_w *= scale
            ideal_h *= scale
        out_w = max(512, min(2048, round(ideal_w / 16) * 16))
        out_h = max(512, min(2048, round(ideal_h / 16) * 16))
        if out_w > 3 * out_h:
            out_w = 3 * out_h
        elif out_h > 3 * out_w:
            out_h = 3 * out_w
        return f"{out_w}x{out_h}"
    ar = width / max(1, height)
    best_size, _ = min(
        _OPENAI_LEGACY_SIZES,
        key=lambda item: (
            abs((item[1] / ar) - 1.0) if item[1] >= ar else abs((ar / item[1]) - 1.0)
        ),
    )
    return best_size


def _parse_google_image_response(result: dict[str, Any], debug: bool) -> Image.Image:
    block_reason = (result.get("promptFeedback") or {}).get("blockReason")
    candidates = result.get("candidates")
    if block_reason or not candidates:
        log_message(
            f"Full Google image response: {json.dumps(result, indent=2)[:1500]}",
            verbose=debug,
        )
        raise TranslationError(
            f"Google image edit returned no candidates (block reason: {block_reason or 'unknown'})"
        )

    candidate = candidates[0]
    parts = candidate.get("content", {}).get("parts") or []
    last_image_b64: str | None = None
    text_notes: list[str] = []
    for part in parts:
        if not isinstance(part, dict) or part.get("thought"):
            continue
        inline = part.get("inlineData") or part.get("inline_data")
        if isinstance(inline, dict) and inline.get("data"):
            last_image_b64 = inline["data"]
        elif isinstance(part.get("text"), str) and part["text"].strip():
            text_notes.append(part["text"].strip())

    if not last_image_b64:
        finish_reason = candidate.get("finishReason") or "unknown"
        note = f" ({text_notes[0][:200]})" if text_notes else ""
        raise TranslationError(
            f"Google image edit returned no image (finishReason: {finish_reason}){note}"
        )
    return _decode_base64_image(last_image_b64)


def _call_google_image_edit(
    api_key: str,
    model_name: str,
    image: Image.Image,
    prompt: str,
    *,
    aspect_ratio: str | None,
    debug: bool,
    timeout: int,
    max_retries: int,
    base_delay: float,
) -> Image.Image:
    png_bytes = _image_to_png_bytes(image)
    image_b64 = base64.b64encode(png_bytes).decode("utf-8")

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent"
    )
    headers = {"x-goog-api-key": api_key}

    image_config: dict[str, Any] = {
        "imageSize": _google_image_size(image.width, image.height),
    }
    if aspect_ratio:
        image_config["aspectRatio"] = aspect_ratio

    payload: dict[str, Any] = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inlineData": {"mimeType": "image/png", "data": image_b64}},
                ]
            }
        ],
        "generationConfig": {
            "responseModalities": ["IMAGE"],
            "imageConfig": image_config,
        },
        "safetySettings": _SAFETY_SETTINGS,
    }

    return post_with_retries(
        url,
        headers,
        payload,
        lambda result: _parse_google_image_response(result, debug),
        label="Google Image",
        debug=debug,
        timeout=timeout,
        max_retries=max_retries,
        base_delay=base_delay,
        status_hints=COMMON_STATUS_HINTS,
    )


def _parse_images_edits_response(
    result: dict[str, Any], label: str, timeout: int
) -> Image.Image:
    if result.get("error"):
        raise api_error(result["error"], label)
    items = result.get("data")
    if not isinstance(items, list) or not items:
        raise TranslationError(f"{label} API returned no image data")
    first = items[0]
    if isinstance(first, dict):
        if first.get("b64_json"):
            return _decode_base64_image(first["b64_json"])
        if first.get("url"):
            return _decode_image_url_or_data(first["url"], timeout=timeout)
    raise TranslationError(f"{label} API response did not include b64_json or url")


def _call_openai_image_edit(
    api_key: str,
    model_name: str,
    image: Image.Image,
    prompt: str,
    *,
    debug: bool,
    timeout: int,
    max_retries: int,
    base_delay: float,
) -> Image.Image:
    png_bytes = _image_to_png_bytes(image)
    url = "https://api.openai.com/v1/images/edits"
    headers = {"Authorization": f"Bearer {api_key}"}
    data = {
        "model": model_name,
        "prompt": prompt,
        "size": _openai_size_param(model_name, image.width, image.height),
        "quality": "high",
        "output_format": "png",
    }
    files = [("image", ("crop.png", png_bytes, "image/png"))]

    return post_with_retries(
        url,
        headers,
        None,
        lambda result: _parse_images_edits_response(result, "OpenAI Image", timeout),
        label="OpenAI Image",
        debug=debug,
        timeout=timeout,
        max_retries=max_retries,
        base_delay=base_delay,
        status_hints=COMMON_STATUS_HINTS,
        data=data,
        files=files,
    )


def _call_openrouter_image_edit(
    api_key: str,
    model_name: str,
    image: Image.Image,
    prompt: str,
    *,
    aspect_ratio: str | None,
    debug: bool,
    timeout: int,
    max_retries: int,
    base_delay: float,
) -> Image.Image:
    png_bytes = _image_to_png_bytes(image)
    image_b64 = base64.b64encode(png_bytes).decode("utf-8")
    url = "https://openrouter.ai/api/v1/images"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/meangrinch/MangaTranslator",
        "X-OpenRouter-Title": "MangaTranslator",
        "X-OpenRouter-Categories": "writing-assistant,image-gen",
    }
    payload: dict[str, Any] = {
        "model": model_name,
        "prompt": prompt,
        "input_references": [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{image_b64}"},
            }
        ],
        "response_format": "b64_json",
    }
    if aspect_ratio:
        payload["aspect_ratio"] = aspect_ratio

    return post_with_retries(
        url,
        headers,
        payload,
        lambda result: _parse_images_edits_response(
            result, "OpenRouter Image", timeout
        ),
        label="OpenRouter Image",
        debug=debug,
        timeout=timeout,
        max_retries=max_retries,
        base_delay=base_delay,
        status_hints=COMMON_STATUS_HINTS,
    )


def call_image_edit_endpoint(
    provider: str,
    api_key: str,
    model_name: str,
    image: Image.Image,
    prompt: str,
    *,
    aspect_ratio: str | None = None,
    debug: bool = False,
    timeout: int = 300,
    max_retries: int = 3,
    base_delay: float = 1.0,
) -> Image.Image:
    """Call a remote image-editing API and return the edited RGB PIL image."""
    if not api_key:
        raise ValidationError(f"API key is required for {provider} image editing")
    if not model_name or not model_name.strip():
        raise ValidationError(f"Model name is required for {provider} image editing")
    model_name = model_name.strip()

    if provider == "Google":
        return _call_google_image_edit(
            api_key,
            model_name,
            image,
            prompt,
            aspect_ratio=aspect_ratio,
            debug=debug,
            timeout=timeout,
            max_retries=max_retries,
            base_delay=base_delay,
        )
    if provider == "OpenAI":
        return _call_openai_image_edit(
            api_key,
            model_name,
            image,
            prompt,
            debug=debug,
            timeout=timeout,
            max_retries=max_retries,
            base_delay=base_delay,
        )
    if provider == "OpenRouter":
        return _call_openrouter_image_edit(
            api_key,
            model_name,
            image,
            prompt,
            aspect_ratio=aspect_ratio,
            debug=debug,
            timeout=timeout,
            max_retries=max_retries,
            base_delay=base_delay,
        )
    raise ValidationError(f"Unsupported image-editing API provider: '{provider}'")
