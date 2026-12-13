import json
import sys

import pytest
from PIL import Image


def test_cli_watermark_preset_and_overrides(tmp_path, monkeypatch):
    import main
    from core import pipeline
    from core.image.watermark import WatermarkConfig, preset_dict
    from utils import logging

    monkeypatch.chdir(tmp_path)
    font = tmp_path / "fonts" / "Example" / "Regular.ttf"
    font.parent.mkdir(parents=True)
    font.touch()
    captured = []
    monkeypatch.setattr(
        pipeline,
        "translate_and_render",
        lambda _input, config, *a, **k: captured.append(config.output.watermark),
    )
    monkeypatch.setattr(logging, "init_file_logging", lambda: None)
    monkeypatch.setattr(logging, "log_message", lambda *a, **k: None)
    source = tmp_path / "page.png"
    source.touch()
    logo = tmp_path / "logo.png"
    Image.new("RGBA", (8, 8), "red").save(logo)
    preset = tmp_path / "preset.json"
    preset.write_text(
        json.dumps(
            preset_dict(WatermarkConfig(enabled=True, text="Preset", opacity=45))
        ),
        encoding="utf-8",
    )

    base_args = [
        "main.py",
        "--input",
        str(source),
        "--output",
        str(tmp_path / "out.png"),
        "--test-mode",
    ]
    for options in (
        [],
        [
            "--watermark-text",
            "Hello",
            "--watermark-font",
            "Example/Regular.ttf",
        ],
        [
            "--watermark-preset",
            str(preset),
            "--watermark-image",
            str(logo),
            "--watermark-scale",
            "15",
            "--watermark-position",
            "top-left",
            "--watermark-offset-x",
            "2",
            "--watermark-offset-y",
            "-3",
            "--watermark-offset-unit",
            "%",
            "--watermark-rotation",
            "30",
            "--watermark-opacity",
            "70",
        ],
        [
            "--watermark-preset",
            str(preset),
            "--watermark-text",
            "Override",
            "--watermark-font-size",
            "48",
            "--watermark-color",
            "#ABCDEF",
            "--no-watermark",
        ],
    ):
        monkeypatch.setattr(sys, "argv", base_args + options)
        main.main()

    assert not captured[0].enabled
    assert captured[1].enabled and captured[1].text == "Hello"
    assert captured[1].font == "Example/Regular.ttf"
    image = captured[2]
    assert image.enabled and image.kind == "image" and image.image_base64
    assert (
        image.scale,
        image.position,
        image.offset_x,
        image.offset_y,
        image.offset_unit,
        image.rotation,
        image.opacity,
    ) == (15, "top-left", 2, -3, "%", 30, 70)
    text = captured[3]
    assert not text.enabled and text.kind == "text" and text.text == "Override"
    assert (text.font_size, text.color, text.opacity) == (48, "#ABCDEF", 45)


@pytest.mark.parametrize(
    "options",
    [
        ["--watermark-text", "A", "--watermark-image", "logo.png"],
        ["--watermark-text", "A", "--watermark-opacity", "101"],
        ["--watermark-preset", "missing-watermark-preset.json"],
    ],
)
def test_cli_rejects_invalid_watermark_before_processing(options, monkeypatch):
    import main

    monkeypatch.setattr(sys, "argv", ["main.py", "--input", "unused.png", *options])
    with pytest.raises(SystemExit) as error:
        main.main()
    assert error.value.code == 2
