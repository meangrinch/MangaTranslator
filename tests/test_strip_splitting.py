import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from core import pipeline
from core.config import MangaTranslatorConfig
from core.image.strip_splitting import find_cut_rows

WIDTH = 100


def _noise_strip(height, blank_rows=()):
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, (height, WIDTH), dtype=np.uint8)
    for start, end in blank_rows:
        pixels[start:end] = 255
    return Image.fromarray(pixels)


def test_image_at_most_eight_times_its_width_is_not_split():
    assert find_cut_rows(_noise_strip(800, [(390, 410)])) == []


def test_cuts_land_mid_gutter_with_page_sized_sections():
    strip = _noise_strip(1400, [(480, 500), (980, 1000)])

    assert find_cut_rows(strip) == [490, 990]


def test_gaps_shorter_than_the_minimum_are_never_cut():
    line_gaps = [(row, row + 3) for row in range(50, 1400, 50)]

    assert find_cut_rows(_noise_strip(1400, line_gaps)) == []


def test_detector_fallback_cuts_between_reported_boxes():
    def detect_rows(crop):
        return [(0, 150), (250, crop.height)]

    assert find_cut_rows(_noise_strip(1400), detect_rows) == [500, 1000]


def test_no_cut_when_detector_reports_every_row_occupied():
    def detect_rows(crop):
        return [(0, crop.height)]

    assert find_cut_rows(_noise_strip(1400), detect_rows) == []


def test_section_output_paths_zero_pads_for_sorting():
    three = pipeline._section_output_paths(Path("dir/ch1.5_translated.png"), 3)
    assert three == [
        Path("dir/ch1.5_translated_01.png"),
        Path("dir/ch1.5_translated_02.png"),
        Path("dir/ch1.5_translated_03.png"),
    ]

    many = pipeline._section_output_paths(Path("dir/out.jpg"), 105)
    assert len(many) == 105
    assert many[0] == Path("dir/out_001.jpg")
    assert many[-1] == Path("dir/out_105.jpg")


def test_strip_sections_chain_context_share_one_scale_and_save_sections_by_default(
    monkeypatch, tmp_path
):
    strip = _noise_strip(1400).convert("RGB")
    seen = []
    glyph_size_lists = []

    def fake_translate_and_render(
        section_path,
        config,
        previous_context_texts_provider,
        ocr_texts_out,
        strip_glyph_size,
        _allow_strip_split=True,
        **_,
    ):
        glyph_size_lists.append(strip_glyph_size)
        seen.append(
            (
                previous_context_texts_provider(),
                config.processing_scale,
                config.preprocessing.auto_scale,
                _allow_strip_split,
            )
        )
        ocr_texts_out.append(f"text {len(seen)}")
        return Image.open(section_path).copy()

    monkeypatch.setattr(pipeline, "translate_and_render", fake_translate_and_render)
    config = MangaTranslatorConfig(device=torch.device("cpu"))
    assert config.output.split_long_strips is True
    assert not hasattr(config.preprocessing, "split_long_strips")

    output_path = tmp_path / "out.png"
    ocr_texts = []
    saved_paths = []

    stitched = pipeline._translate_strip(
        Path("strip.png"),
        strip,
        [500, 1000],
        config,
        output_path,
        "RGB",
        None,
        [],
        [["previous page"]],
        None,
        ocr_texts,
        saved_paths_out=saved_paths,
    )

    nominal_scale = math.sqrt(5) * WIDTH / 1000
    assert seen == [
        ([["previous page"]], nominal_scale, False, False),
        ([["text 1"]], nominal_scale, False, False),
        ([["text 2"]], nominal_scale, False, False),
    ]
    assert ocr_texts == ["text 1", "text 2", "text 3"]
    assert glyph_size_lists[0] == [] and all(
        shared is glyph_size_lists[0] for shared in glyph_size_lists
    )
    assert np.array_equal(np.asarray(stitched), np.asarray(strip))
    assert not output_path.exists()
    expected_paths = [
        tmp_path / "out_01.png",
        tmp_path / "out_02.png",
        tmp_path / "out_03.png",
    ]
    assert saved_paths == expected_paths
    for path, (top, bottom) in zip(
        expected_paths, [(0, 500), (500, 1000), (1000, 1400)], strict=True
    ):
        saved = Image.open(path).convert("RGB")
        expected_crop = strip.crop((0, top, WIDTH, bottom))
        assert np.array_equal(np.asarray(saved), np.asarray(expected_crop))


def test_strip_stitches_and_saves_single_file_when_split_long_strips_false(
    monkeypatch, tmp_path
):
    strip = _noise_strip(1400).convert("RGB")

    def fake_translate_and_render(section_path, _config, **_):
        return Image.open(section_path).copy()

    monkeypatch.setattr(pipeline, "translate_and_render", fake_translate_and_render)
    config = MangaTranslatorConfig(device=torch.device("cpu"))
    config.output.split_long_strips = False
    output_path = tmp_path / "out.png"
    saved_paths = []

    stitched = pipeline._translate_strip(
        Path("strip.png"),
        strip,
        [500, 1000],
        config,
        output_path,
        "RGB",
        None,
        [],
        [],
        None,
        None,
        saved_paths_out=saved_paths,
    )

    assert np.array_equal(np.asarray(stitched), np.asarray(strip))
    assert saved_paths == [output_path]
    assert output_path.exists()
    assert not (tmp_path / "out_01.png").exists()
    saved = Image.open(output_path).convert("RGB")
    assert np.array_equal(np.asarray(saved), np.asarray(strip))


def test_translate_and_render_always_splits_long_strips_unless_upscaling_only(
    monkeypatch, tmp_path
):
    strip = _noise_strip(1400, [(480, 500), (980, 1000)]).convert("RGB")
    strip_path = tmp_path / "strip.png"
    strip.save(strip_path)

    split_calls = []

    def fake_translate_strip(image_path, page, cut_rows, config, *_args, **_kwargs):
        split_calls.append((cut_rows, config.output.split_long_strips))
        return page

    monkeypatch.setattr(pipeline, "_translate_strip", fake_translate_strip)
    monkeypatch.setattr(pipeline, "validate_config", lambda _cfg: None)

    class _DummyModelManager:
        def set_hf_token(self, _token):
            pass

    monkeypatch.setattr(pipeline, "get_model_manager", lambda: _DummyModelManager())

    # Splits even when output.split_long_strips=False (stitched output mode)
    config_stitch = MangaTranslatorConfig(device=torch.device("cpu"))
    config_stitch.output.split_long_strips = False
    pipeline.translate_and_render(strip_path, config_stitch)

    # Splits when output.split_long_strips=True (sections output mode)
    config_sections = MangaTranslatorConfig(device=torch.device("cpu"))
    config_sections.output.split_long_strips = True
    pipeline.translate_and_render(strip_path, config_sections)

    assert split_calls == [([490, 990], False), ([490, 990], True)]

    # upscaling_only skips strip splitting and records single saved path
    config_upscale = MangaTranslatorConfig(
        device=torch.device("cpu"), upscaling_only=True
    )
    out_path = tmp_path / "upscaled.png"
    saved_paths = []
    pipeline.translate_and_render(
        strip_path, config_upscale, output_path=out_path, saved_paths_out=saved_paths
    )
    assert len(split_calls) == 2
    assert saved_paths == [out_path]
    assert out_path.exists()


def test_cli_wires_split_long_strips_to_output_config_and_logs_sections(
    monkeypatch, tmp_path
):
    import sys

    import main as cli_main

    img_path = tmp_path / "strip.png"
    _noise_strip(200).convert("RGB").save(img_path)
    out_path = tmp_path / "out.png"

    captured = []
    logs = []

    def fake_translate_and_render(
        input_path, config, output_path, saved_paths_out=None, **_
    ):
        captured.append(config.output.split_long_strips)
        if saved_paths_out is not None:
            if config.output.split_long_strips:
                saved_paths_out.extend(
                    [tmp_path / "out_01.png", tmp_path / "out_02.png"]
                )
            else:
                saved_paths_out.append(Path(output_path))
        return Image.new("RGB", (10, 10))

    monkeypatch.setattr(pipeline, "translate_and_render", fake_translate_and_render)
    monkeypatch.setattr(
        cli_main, "log_message", lambda msg, **_: logs.append(msg), raising=False
    )
    import utils.logging as log_mod

    monkeypatch.setattr(log_mod, "log_message", lambda msg, **_: logs.append(msg))
    monkeypatch.setattr(log_mod, "init_file_logging", lambda: None)

    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "--input", str(img_path), "--output", str(out_path), "--test-mode"],
    )
    cli_main.main()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--input",
            str(img_path),
            "--output",
            str(out_path),
            "--test-mode",
            "--no-split-long-strips",
        ],
    )
    cli_main.main()

    assert captured == [True, False]
    assert any("Saved 2 sections" in m for m in logs)
    assert any(f"Result saved to {out_path}" in m for m in logs)
