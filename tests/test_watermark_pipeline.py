import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from core import pipeline
from core.config import MangaTranslatorConfig
from core.image.watermark import WatermarkConfig
from utils.exceptions import ImageProcessingError


@pytest.fixture
def marked_pipeline(monkeypatch):
    calls = []

    def mark(image, settings, fonts_dir):
        calls.append((image.size, settings.enabled, settings.opacity, fonts_dir))
        if not settings.enabled or settings.opacity == 0:
            return image
        result = image.copy()
        result.putpixel(
            (0, 0), (255, 0, 0, 255) if image.mode == "RGBA" else (255, 0, 0)
        )
        return result

    def save(image, path, **_):
        image.save(path)

    monkeypatch.setattr(pipeline, "render_watermark", mark)
    monkeypatch.setattr(pipeline, "save_image_with_compression", save)
    return calls


def config_with_watermark():
    config = MangaTranslatorConfig()
    config.output.watermark = WatermarkConfig(
        enabled=True,
        kind="text",
        text="TEST",
        color="#FF0000",
        font_size=50,
        opacity=100,
    )
    return config


@pytest.mark.parametrize(
    "enabled,opacity,expected",
    [(False, 100, (0, 0, 0)), (True, 0, (0, 0, 0)), (True, 100, (255, 0, 0))],
)
def test_finish_page_marks_saved_and_returned_image_and_reports_clean(
    tmp_path, marked_pipeline, enabled, opacity, expected
):
    config = config_with_watermark()
    config.output.watermark = replace(
        config.output.watermark, enabled=enabled, opacity=opacity
    )
    clean_pages = []
    config.output.on_page_saved = lambda image, path: clean_pages.append(image)
    image = Image.new("RGB", (8, 8))
    output = tmp_path / "page.png"
    saved = []

    result = pipeline._finish_page(image, config, output, "RGB", time.time(), saved)

    assert result.getpixel((0, 0)) == expected
    with Image.open(output) as disk:
        assert disk.getpixel((0, 0)) == expected
    assert saved == [output]
    assert clean_pages[0].getpixel((0, 0)) == (0, 0, 0)
    assert image.getpixel((0, 0)) == (0, 0, 0)
    assert len(marked_pipeline) == 1


def test_finish_page_marks_after_upscale_and_handles_in_memory(
    monkeypatch, marked_pipeline
):
    config = config_with_watermark()
    config.output.upscale_final_image = True
    clean_pages = []
    config.output.on_page_saved = lambda image, path: clean_pages.append(image)
    monkeypatch.setattr(
        pipeline, "upscale_image", lambda image, *args, **kwargs: image.resize((16, 12))
    )

    result = pipeline._finish_page(
        Image.new("RGB", (8, 6)), config, None, "RGB", time.time()
    )

    assert result.size == (16, 12)
    assert result.getpixel((0, 0)) == (255, 0, 0)
    assert marked_pipeline[0][0] == (16, 12)
    assert clean_pages == []


def test_finish_page_converts_in_memory_image_to_target_mode(marked_pipeline):
    result = pipeline._finish_page(
        Image.new("RGB", (8, 8)), config_with_watermark(), None, "RGBA", time.time()
    )
    assert result.mode == "RGBA"
    assert result.getpixel((0, 0)) == (255, 0, 0, 255)


@pytest.mark.parametrize("enabled,opacity", [(False, 100), (True, 0)])
def test_finish_page_preserves_in_memory_mode_without_watermark(
    marked_pipeline, enabled, opacity
):
    config = config_with_watermark()
    config.output.watermark = replace(
        config.output.watermark, enabled=enabled, opacity=opacity
    )
    original = Image.new("RGB", (8, 8))
    result = pipeline._finish_page(original, config, None, "RGBA", time.time())
    assert result is original


def test_finish_page_does_not_report_failed_save(
    tmp_path, monkeypatch, marked_pipeline
):
    config = config_with_watermark()
    clean_pages = []
    config.output.on_page_saved = lambda image, path: clean_pages.append(image)

    def fail(*args, **kwargs):
        raise ImageProcessingError("save failed")

    monkeypatch.setattr(pipeline, "save_image_with_compression", fail)
    with pytest.raises(ImageProcessingError, match="save failed"):
        pipeline._finish_page(
            Image.new("RGB", (8, 8)), config, tmp_path / "fail.png", "RGB", time.time()
        )
    assert clean_pages == []


@pytest.mark.parametrize("mode", ["upscaling", "cleaning", "empty"])
def test_page_processing_modes_produce_watermarked_output(
    tmp_path, monkeypatch, marked_pipeline, mode
):
    config = config_with_watermark()
    config.output.output_format = "jpeg"
    config.upscaling_only = mode == "upscaling"
    config.cleaning_only = mode == "cleaning"
    clean_pages = []
    config.output.on_page_saved = lambda image, path: clean_pages.append(image)
    source = tmp_path / "input.png"
    output = tmp_path / "output.png"
    Image.new("RGB", (8, 8)).save(source)

    monkeypatch.setattr(pipeline, "validate_config", lambda config: None)
    monkeypatch.setattr(
        pipeline,
        "get_model_manager",
        lambda: SimpleNamespace(set_hf_token=lambda token: None),
    )
    monkeypatch.setattr(pipeline, "find_cut_rows", lambda *args: [])
    monkeypatch.setattr(
        pipeline,
        "get_cache",
        lambda: SimpleNamespace(set_current_image=lambda *args: None),
    )
    monkeypatch.setattr(
        pipeline,
        "_detect_page_bubbles",
        lambda *args: ([{}] if mode == "cleaning" else [], []),
    )
    monkeypatch.setattr(pipeline, "_detect_page_panels", lambda *args: ([], []))
    monkeypatch.setattr(pipeline.PageGlyphMap, "for_page", lambda *args: None)
    monkeypatch.setattr(
        pipeline, "_should_overlap_llm_with_inpaint", lambda config: False
    )
    monkeypatch.setattr(
        pipeline, "process_outside_text", lambda page, *args, **kwargs: (page, [])
    )
    monkeypatch.setattr(
        pipeline,
        "_clean_page",
        lambda page, *args: (Image.new("RGB", page.size, (0, 0, 255)), []),
    )
    monkeypatch.setattr(pipeline, "paint_pending_osb_fills", lambda page, *args: page)

    result = pipeline.translate_and_render(source, config, output)

    assert result.getpixel((0, 0)) == (255, 0, 0)
    assert clean_pages[0].getpixel((0, 0)) == (
        (0, 0, 255) if mode == "cleaning" else (0, 0, 0)
    )
    with Image.open(output) as disk:
        assert disk.getpixel((0, 0)) == (255, 0, 0)
    assert len(marked_pipeline) == 1


@pytest.mark.parametrize(
    "split,save", [(True, True), (False, True), (True, False), (False, False)]
)
def test_strip_marks_each_saved_section_or_one_stitched_result(
    tmp_path, monkeypatch, marked_pipeline, split, save
):
    config = config_with_watermark()
    config.output.split_long_strips = split
    clean_pages = []
    config.output.on_page_saved = lambda image, path: clean_pages.append(image)
    section_configs = []

    def process_section(section_path, section_config, **kwargs):
        section_configs.append(section_config.output)
        with Image.open(section_path) as image:
            return image.copy()

    monkeypatch.setattr(pipeline, "translate_and_render", process_section)
    output = tmp_path / "strip.png" if save else None
    saved = []
    result = pipeline._translate_strip(
        Path("source.png"),
        Image.new("RGB", (8, 16)),
        [8],
        config,
        output,
        "RGB",
        None,
        [],
        [],
        None,
        None,
        saved_paths_out=saved,
    )

    assert all(
        not c.watermark.enabled and c.on_page_saved is None for c in section_configs
    )
    assert config.output.watermark.enabled and config.output.on_page_saved is not None
    assert result.getpixel((0, 0)) == (255, 0, 0)
    split_output = save and split
    assert result.getpixel((0, 8)) == ((255, 0, 0) if split_output else (0, 0, 0))
    assert len(marked_pipeline) == (2 if split_output else 1)
    assert len(saved) == (2 if split_output else int(save))
    assert len(clean_pages) == (2 if split_output else int(save))
    assert all(page.getpixel((0, 0)) == (0, 0, 0) for page in clean_pages)
    for path in saved:
        with Image.open(path) as image:
            assert image.getpixel((0, 0)) == (255, 0, 0)


def test_strip_reports_only_successfully_saved_sections(
    tmp_path, monkeypatch, marked_pipeline
):
    config = config_with_watermark()
    clean_pages = []
    config.output.on_page_saved = lambda image, path: clean_pages.append(image)

    def process_section(section_path, section_config, **kwargs):
        with Image.open(section_path) as image:
            return image.copy()

    def save(image, path, **kwargs):
        if path.name.endswith("_02.png"):
            raise ImageProcessingError("second section failed")
        image.save(path)

    monkeypatch.setattr(pipeline, "translate_and_render", process_section)
    monkeypatch.setattr(pipeline, "save_image_with_compression", save)
    with pytest.raises(ImageProcessingError, match="second section failed"):
        pipeline._translate_strip(
            Path("source.png"),
            Image.new("RGB", (8, 16)),
            [8],
            config,
            tmp_path / "out.png",
            "RGB",
            None,
            [],
            [],
            None,
            None,
        )
    assert len(clean_pages) == 1
    assert clean_pages[0].getpixel((0, 0)) == (0, 0, 0)
    assert (tmp_path / "out_01.png").exists()
