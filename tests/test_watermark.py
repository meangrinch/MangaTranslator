import json
from dataclasses import replace

import pytest
from PIL import Image

from core.image.watermark import (
    POSITIONS,
    WatermarkConfig,
    decode_logo,
    encode_logo,
    load_preset,
    parse_preset,
    preset_dict,
    render_watermark,
    watermark_fonts,
)


@pytest.fixture
def logo(tmp_path):
    path = tmp_path / "transparent.png"
    mark = Image.new("RGBA", (20, 10), (240, 50, 15, 128))
    mark.putpixel((0, 0), (0, 0, 0, 0))
    mark.save(path)
    return WatermarkConfig(
        enabled=True,
        kind="image",
        image_base64=encode_logo(path),
        scale=20,
        position="top-left",
        opacity=100,
    )


@pytest.mark.parametrize(
    "position,xy",
    [
        ("top-left", (0, 0)),
        ("top-center", (40, 0)),
        ("top-right", (80, 0)),
        ("middle-left", (0, 75)),
        ("center", (40, 75)),
        ("middle-right", (80, 75)),
        ("bottom-left", (0, 150)),
        ("bottom-center", (40, 150)),
        ("bottom-right", (80, 150)),
    ],
)
def test_anchor_positions(logo, position, xy):
    assert position in POSITIONS
    output = render_watermark(
        Image.new("RGBA", (100, 160)), replace(logo, position=position)
    )
    assert output.getbbox() == (*xy, xy[0] + 20, xy[1] + 10)


@pytest.mark.parametrize(
    "unit,factor,expected",
    [
        ("px", 1, (45, 65, 65, 75)),
        ("px", 2, (85, 140, 125, 160)),
        ("%", 1, (45, 59, 65, 69)),
        ("%", 2, (90, 118, 130, 138)),
    ],
)
def test_offsets_and_width_scaling(logo, unit, factor, expected):
    page = Image.new("RGBA", (100 * factor, 160 * factor))
    settings = replace(
        logo, position="center", offset_x=5, offset_y=-10, offset_unit=unit
    )
    assert render_watermark(page, settings).getbbox() == expected


def test_clipping_and_transparency(logo):
    page = Image.new("RGBA", (100, 120))
    assert render_watermark(page, replace(logo, offset_x=-9)).getbbox() == (
        0,
        0,
        11,
        10,
    )
    assert render_watermark(page, replace(logo, offset_x=-150)).getbbox() is None
    result = render_watermark(page, replace(logo, opacity=50))
    assert result.getpixel((0, 0)) == (0, 0, 0, 0)
    assert result.getpixel((1, 1)) == (240, 50, 15, 64)
    assert page.getbbox() is None
    rgb = Image.new("RGB", page.size, "black")
    assert render_watermark(rgb, logo).getpixel((1, 1)) == (120, 25, 8)
    assert render_watermark(page, replace(logo, opacity=0)) is page
    assert render_watermark(rgb, WatermarkConfig()) is rgb


def test_rotation_is_clockwise_before_positioning(logo):
    page = Image.new("RGBA", (100, 120))
    rotated = render_watermark(page, replace(logo, rotation=90))
    assert rotated.getbbox() == (0, 0, 10, 20)
    assert rotated.getpixel((9, 0))[3] == 0
    assert rotated.getpixel((0, 19))[3] == 128
    rotated = render_watermark(page, replace(logo, rotation=37, position="center"))
    left, top, right, bottom = rotated.getbbox()
    assert abs(left + right - page.width) <= 2 and abs(top + bottom - page.height) <= 2
    assert render_watermark(page, replace(logo, rotation=360)) == render_watermark(
        page, logo
    )


def test_font_paths_are_relative_to_the_fonts_directory(tmp_path):
    pack = tmp_path / "Example"
    pack.mkdir()
    (pack / "Regular.otf").touch()
    (pack / "README.md").touch()
    assert watermark_fonts(tmp_path) == ["Example/Regular.otf"]
    settings = WatermarkConfig(enabled=True, font="Example/Regular.otf")
    assert parse_preset(preset_dict(settings, tmp_path), tmp_path) == settings
    with pytest.raises(ValueError, match="font"):
        preset_dict(replace(settings, font="../Regular.otf"), tmp_path)


def test_text_color_and_resolution_without_font_packs(tmp_path):
    settings = WatermarkConfig(
        enabled=True, text="ABC", font_size=46, color="#2255ee", opacity=100
    )
    widths = []
    for width in (500, 1000):
        result = render_watermark(Image.new("RGBA", (width, 200)), settings, tmp_path)
        left, _, right, bottom = result.getbbox()
        assert right == width and bottom == 200
        widths.append(right - left)
        assert (34, 85, 238, 255) in [pixel for _, pixel in result.getcolors(512)]
    assert widths[1] == pytest.approx(2 * widths[0], abs=4)


def test_logo_preset_is_portable_and_json_round_trips(tmp_path, logo):
    data = preset_dict(logo)
    assert "version" in data and "image_base64" in data
    path = tmp_path / "watermark.json"
    path.write_text(json.dumps(data), encoding="utf-8-sig")
    (tmp_path / "transparent.png").unlink()
    restored = load_preset(path)
    assert restored == logo
    assert decode_logo(restored.image_base64).getpixel((0, 0))[3] == 0
    assert parse_preset(
        {"version": 1, "enabled": True, "kind": "text", "text": "Nama"}
    ) == (WatermarkConfig(enabled=True, text="Nama"))


@pytest.mark.parametrize(
    "invalid",
    [
        {"version": True},
        {"version": 2},
        {"enabled": "false"},
        {"kind": "unknown"},
        {"kind": "image"},
        {"text": ""},
        {"text": "x" * 257},
        {"font": "../other.ttf"},
        {"font_size": True},
        {"color": "red"},
        {"scale": 0},
        {"rotation": -1},
        {"opacity": float("nan")},
        {"opacity": 101},
        {"offset_x": float("inf")},
        {"offset_unit": "em"},
        {"offset_unit": "%", "offset_y": 101},
        {"position": "left"},
        {"image_base64": "%%%"},
        {"image_base64": "bm90cG5n"},
        {"google_api_key": "do-not-accept"},
    ],
)
def test_preset_rejects_invalid_and_unrelated_fields(invalid):
    with pytest.raises(ValueError):
        parse_preset({"version": 1, "enabled": True, "kind": "text", **invalid})


@pytest.mark.parametrize(
    "content", [b"bad json", b"\xff", b"[]", b"{}", b'{"version":1}']
)
def test_bad_preset_files_raise_validation_error(tmp_path, content):
    path = tmp_path / "invalid.json"
    path.write_bytes(content)
    with pytest.raises(ValueError):
        load_preset(path)
