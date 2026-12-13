"""Watermark rendering and portable, self-contained JSON presets."""

import base64
import json
import math
import re
from dataclasses import asdict, dataclass, fields
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from core.scaling import scale_length

POSITIONS = (
    "top-left",
    "top-center",
    "top-right",
    "middle-left",
    "center",
    "middle-right",
    "bottom-left",
    "bottom-center",
    "bottom-right",
)
_MAX_LOGO_BYTES = 8 * 1024 * 1024
_MAX_PIXELS = 16_000_000


@dataclass(frozen=True)
class WatermarkConfig:
    enabled: bool = False
    kind: str = "text"
    text: str = "MangaTranslator"
    font: str = ""
    font_size: float = 32
    color: str = "#FFFFFF"
    image_base64: str = ""
    scale: float = 20
    position: str = "bottom-right"
    offset_x: float = 0
    offset_y: float = 0
    offset_unit: str = "px"
    rotation: float = 0
    opacity: float = 60


def watermark_fonts(fonts_dir: Path) -> list[str]:
    """Only expose local font files, including the styles inside each pack."""
    root = fonts_dir.resolve()
    return sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.suffix.lower() in (".ttf", ".otf", ".ttc")
        and p.is_file()
        and p.resolve().is_relative_to(root)
    )


def _read_logo(source: Path | BytesIO) -> Image.Image:
    try:
        with Image.open(source, formats=("PNG", "JPEG", "WEBP")) as image:
            if image.width * image.height > _MAX_PIXELS:
                raise ValueError("Watermark logo exceeds 16 megapixels.")
            return ImageOps.exif_transpose(image).convert("RGBA")
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid watermark logo. Use PNG, JPEG or WebP.") from exc


def encode_logo(path: str | Path) -> str:
    """Normalize uploads to PNG so presets contain pixels without external paths."""
    image = _read_logo(Path(path))
    image.info.clear()
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    if buffer.tell() > _MAX_LOGO_BYTES:
        raise ValueError("Watermark logo exceeds 8 MiB as PNG.")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def decode_logo(encoded: str) -> Image.Image:
    if len(encoded) > 4 * ((_MAX_LOGO_BYTES + 2) // 3):
        raise ValueError("Watermark logo exceeds 8 MiB.")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        raise ValueError("Invalid base64 watermark logo.") from exc
    if len(raw) > _MAX_LOGO_BYTES:
        raise ValueError("Watermark logo exceeds 8 MiB.")
    return _read_logo(BytesIO(raw))


def validate_watermark(
    settings: WatermarkConfig, fonts_dir: Path = Path("fonts")
) -> Image.Image | None:
    """Validate all fields, including inactive ones, and return any decoded logo."""
    if type(settings.enabled) is not bool or settings.kind not in ("text", "image"):
        raise ValueError("Expected a boolean enabled flag and text or image watermark.")
    if settings.position not in POSITIONS or settings.offset_unit not in ("px", "%"):
        raise ValueError("Invalid watermark position or offset unit.")
    if not isinstance(settings.text, str) or len(settings.text) > 256:
        raise ValueError("Watermark text must be a string of at most 256 characters.")
    if settings.enabled and settings.kind == "text" and not settings.text.strip():
        raise ValueError("Enter watermark text.")
    if not isinstance(settings.color, str) or not re.fullmatch(
        r"#[\da-fA-F]{6}", settings.color, re.ASCII
    ):
        raise ValueError("Watermark color must be #RRGGBB.")
    if not isinstance(settings.font, str) or (
        settings.font and settings.font not in watermark_fonts(fonts_dir)
    ):
        raise ValueError("Choose an available watermark font under fonts/.")
    limit = 100 if settings.offset_unit == "%" else 100_000
    for name, low, high in (
        ("font_size", 1, 512),
        ("scale", 0, 100),
        ("offset_x", -limit, limit),
        ("offset_y", -limit, limit),
        ("rotation", 0, 360),
        ("opacity", 0, 100),
    ):
        value = getattr(settings, name)
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f"Watermark {name} must be between {low} and {high}.")
    if settings.scale == 0:
        raise ValueError("Watermark scale must be positive.")
    if not isinstance(settings.image_base64, str):
        raise ValueError("Watermark logo must be a base64 string.")
    if settings.image_base64:
        return decode_logo(settings.image_base64)
    if settings.enabled and settings.kind == "image":
        raise ValueError("Upload a watermark logo.")
    return None


def preset_dict(settings: WatermarkConfig, fonts_dir: Path = Path("fonts")) -> dict:
    validate_watermark(settings, fonts_dir)
    return {"version": 1, **asdict(settings)}


def parse_preset(data: dict, fonts_dir: Path = Path("fonts")) -> WatermarkConfig:
    if (
        not isinstance(data, dict)
        or type(data.get("version")) is not int
        or data["version"] != 1
        or not {"kind", "enabled"} <= data.keys()
    ):
        raise ValueError("Expected a version 1 watermark preset with kind and enabled.")
    values = {k: v for k, v in data.items() if k != "version"}
    if values.keys() - {f.name for f in fields(WatermarkConfig)}:
        raise ValueError("Unknown field in watermark preset.")
    settings = WatermarkConfig(**values)
    validate_watermark(settings, fonts_dir)
    return settings


def load_preset(path: str | Path, fonts_dir: Path = Path("fonts")) -> WatermarkConfig:
    with Path(path).open("rb") as file:
        raw = file.read(12 * 1024 * 1024 + 1)
    if len(raw) > 12 * 1024 * 1024:
        raise ValueError("Watermark preset exceeds 12 MiB.")
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid watermark JSON.") from exc
    return parse_preset(data, fonts_dir)


def _check_size(size: tuple[int, int], rotation: float) -> None:
    # A narrow logo or long string can expand into a huge square when rotated.
    w, h = size
    angle = math.radians(rotation)
    c, s = abs(math.cos(angle)), abs(math.sin(angle))
    if (w * c + h * s) * (w * s + h * c) > _MAX_PIXELS:
        raise ValueError("Watermark is too large. Reduce its size or rotation.")


def _text_layer(settings: WatermarkConfig, width: int, fonts_dir: Path) -> Image.Image:
    size = scale_length(settings.font_size, width / 1000)
    filename = settings.font or next(iter(watermark_fonts(fonts_dir)), "")
    font = (
        ImageFont.truetype(str(fonts_dir / filename), size)
        if filename
        else ImageFont.load_default(size=size)
    )
    draw = ImageDraw.Draw(Image.new("L", (1, 1)))
    left, top, right, bottom = draw.textbbox((0, 0), settings.text, font=font)
    bounds = max(1, right - left), max(1, bottom - top)
    _check_size(bounds, settings.rotation)
    layer = Image.new("RGBA", bounds)
    ImageDraw.Draw(layer).text(
        (-left, -top), settings.text, font=font, fill=settings.color
    )
    return layer.crop(layer.getbbox())


def render_watermark(
    image: Image.Image, settings: WatermarkConfig, fonts_dir: Path = Path("fonts")
) -> Image.Image:
    """Composite at final resolution. Positive angles are clockwise, offsets right/down."""
    if not settings.enabled or settings.opacity == 0:
        return image
    logo = validate_watermark(settings, fonts_dir)
    if settings.kind == "image":
        width = scale_length(image.width, settings.scale / 100)
        size = width, max(1, round(logo.height * width / logo.width))
        _check_size(size, settings.rotation)
        layer = logo.resize(size, Image.Resampling.LANCZOS)
    else:
        layer = _text_layer(settings, image.width, fonts_dir)
    if settings.rotation % 360:
        layer = layer.rotate(-settings.rotation, Image.Resampling.BICUBIC, expand=True)
    if settings.opacity < 100:
        layer.putalpha(
            layer.getchannel("A").point(lambda a: a * settings.opacity / 100)
        )

    row, column = divmod(POSITIONS.index(settings.position), 3)
    dx, dy = settings.offset_x, settings.offset_y
    if settings.offset_unit == "%":
        dx, dy = dx * image.width / 100, dy * image.height / 100
    x = (image.width - layer.width) * column // 2 + round(dx)
    y = (image.height - layer.height) * row // 2 + round(dy)
    result = image.convert("RGBA")
    result.alpha_composite(layer, dest=(x, y))
    return result.convert("RGB") if image.mode == "RGB" else result
