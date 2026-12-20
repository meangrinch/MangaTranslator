import re
from pathlib import Path

import gradio as gr
import pytest
import torch

from ui import callbacks, layout

INPAINTING_METHODS = (
    "flux_klein_9b",
    "flux_klein_4b",
    "flux_kontext",
    "flux3_klein",
    "fibo2_edit_turbo",
    "qwen_image_2_1_turbo",
    "lama_manga",
    "api",
    "opencv",
    "none",
)


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    base = tmp_path_factory.mktemp("ui_wiring")
    return layout.create_layout(
        models_dir=base, fonts_base_dir=base, target_device=torch.device("cpu")
    )


def _events_by_name(app) -> dict:
    events = {}
    for dep in app.fns.values():
        fn = getattr(dep.fn, "func", dep.fn)
        events.setdefault(getattr(fn, "__name__", ""), dep)
    return events


def _unpacked_count(fn, *args) -> int:
    """Number of values `fn` unpacks from its positional args, read from the error."""
    with pytest.raises(ValueError, match="expected") as excinfo:
        fn(*args)
    return int(re.search(r"expected (\d+)", str(excinfo.value)).group(1))


def test_positional_ui_wiring_matches_the_callbacks(app, tmp_path):
    events = _events_by_name(app)

    settings_count = _unpacked_count(callbacks._build_ui_state_from_args, (), False)
    assert len(events["handle_translate_click"].inputs) == 1 + settings_count
    assert len(events["handle_batch_click"].inputs) == 3 + settings_count
    assert len(events["handle_save_config_click"].inputs) == _unpacked_count(
        callbacks.handle_save_config_click
    )
    assert len(events["handle_reset_defaults_click"].outputs) == len(
        callbacks.handle_reset_defaults_click(tmp_path)
    )


def test_reset_defaults_sends_choices_with_every_choice_radio_value(app, tmp_path):
    """Gradio validates a Radio against the session's last-sent choices, so a reset
    that sends a value without valid choices fails on the next event that reads it."""
    reset = _events_by_name(app)["handle_reset_defaults_click"]
    updates = callbacks.handle_reset_defaults_click(tmp_path)

    dynamic_radio_ids = {
        "reasoning_effort_dropdown",
        "effort_dropdown",
        "verbosity_dropdown",
        "service_tier_dropdown",
        "image_detail_dropdown",
        "media_resolution_bubbles_dropdown",
        "media_resolution_context_dropdown",
    }
    dynamic_radio_labels = {
        "Backend",
        "SDNQ Quant",
        "Diffusion Model Quant",
        "Text Encoder Model Quant",
    }
    checked_dynamic = set()
    radio_count = 0

    for component, update in zip(reset.outputs, updates, strict=True):
        if not isinstance(component, gr.Radio):
            continue
        radio_count += 1
        is_dict = isinstance(update, dict)
        value = update.get("value") if is_dict else update
        has_choices = is_dict and "choices" in update

        if component.elem_id in dynamic_radio_ids:
            checked_dynamic.add(component.elem_id)
            if value is not None:
                assert has_choices, component.elem_id
        elif component.label in dynamic_radio_labels:
            checked_dynamic.add(component.label)
            assert has_choices, component.label

        if value is None:
            continue
        choices = update["choices"] if has_choices else component.choices
        choice_values = [c[1] if isinstance(c, tuple) else c for c in choices]
        assert value in choice_values, component.elem_id or component.label

    assert radio_count > 0
    assert checked_dynamic == dynamic_radio_ids | dynamic_radio_labels


def test_inpainting_method_change_keeps_radio_values_in_their_choices(app):
    handler = next(
        dep.fn
        for dep in app.fns.values()
        if getattr(dep.fn, "__name__", "") == "_update_inpainting_controls"
    )

    for method in INPAINTING_METHODS:
        # Start from settings another method left behind
        updates = handler(
            method, "nunchaku", "8bit", "INT8-ConvRot", "Q4_K_XL", 4, False, True
        )
        backend, _, sdnq_quant, _, diffusion, text_encoder, steps, *_ = updates
        for radio in (backend, sdnq_quant, diffusion, text_encoder):
            assert radio["value"] in [value for _, value in radio["choices"]], method
        assert steps["value"] <= steps["maximum"], method


def test_a_forced_backend_does_not_replace_the_saved_choice(app):
    """Fibo forces sd.cpp's INT8-ConvRot and non-Kontext forces nunchaku -> sdnq;
    the user's saved backend and quant choices must survive switching methods."""
    dep = next(
        dep
        for dep in app.fns.values()
        if getattr(dep.fn, "__name__", "") == "_update_inpainting_controls"
    )
    assert not any(isinstance(block, gr.State) for block in dep.outputs)

    fibo = dep.fn(
        "fibo2_edit_turbo", "nunchaku", "8bit", "Q6_K", "Q6_K_XL", 4, False, True
    )
    assert fibo[0]["value"] == "sdnq"
    assert fibo[2]["visible"] is True
    assert fibo[2]["value"] == "8bit"
    assert fibo[4]["value"] == "INT8-ConvRot"

    kontext = dep.fn(
        "flux_kontext", "nunchaku", "8bit", "Q6_K", "Q6_K_XL", 4, False, True
    )
    assert kontext[0]["value"] == "nunchaku"
    assert kontext[2]["visible"] is False
    assert kontext[4]["value"] == "Q6_K"


def test_api_inpainting_method_toggles_api_controls(app):
    handler = next(
        dep.fn
        for dep in app.fns.values()
        if getattr(dep.fn, "__name__", "") == "_update_inpainting_controls"
    )
    api_upd = handler(
        "api",
        "sdnq",
        "4bit",
        "Q4_K_M",
        "Q4_K_XL",
        4,
        False,
        True,
        "Google",
        "gemini-nano-banana-3",
    )
    # Last 2 outputs: api_provider, api_model
    assert all(upd["visible"] is True for upd in api_upd[-2:])
    assert api_upd[0]["visible"] is False  # local Flux backend hidden
    assert api_upd[8]["visible"] is False  # local ~1MP crop upscaler hidden for API
    assert api_upd[10]["interactive"] is True  # preserve_art active

    lama = handler(
        "lama_manga",
        "sdnq",
        "4bit",
        "Q4_K_M",
        "Q4_K_XL",
        4,
        False,
        True,
        "Google",
        "gemini-nano-banana-3",
    )
    assert all(upd["visible"] is False for upd in lama[-2:])

    api_provider_block = next(
        block
        for block in app.blocks.values()
        if getattr(block, "label", None) == "API Provider"
    )
    assert isinstance(api_provider_block, gr.Radio)


def test_backend_and_quant_radios_store_only_user_choices(app):
    """Gradio fires .change for programmatic updates too, which would store forced values."""
    radio_ids = {
        block_id
        for block_id, block in app.blocks.items()
        if getattr(block, "label", None)
        in (
            "Backend",
            "SDNQ Quant",
            "Diffusion Model Quant",
            "Text Encoder Model Quant",
        )
    }
    assert len(radio_ids) == 4

    events = [
        event
        for dep in app.fns.values()
        for block_id, event in dep.targets
        if block_id in radio_ids
    ]
    assert events
    assert set(events) == {"input"}


def test_reading_direction_wired_independently_for_translate_and_batch(app):
    events = _events_by_name(app)
    translator_rd = next(
        block
        for block in app.blocks.values()
        if getattr(block, "elem_id", None) == "translator_reading_direction"
    )
    batch_rd = next(
        block
        for block in app.blocks.values()
        if getattr(block, "elem_id", None) == "batch_reading_direction"
    )
    assert translator_rd is not batch_rd
    assert (
        events["handle_translate_click"].inputs[1:]
        == events["handle_batch_click"].inputs[3:]
    )

    overrides = {translator_rd: "ltr", batch_rd: "rtl"}
    shared_args = tuple(
        overrides.get(c, getattr(c, "value", None))
        for c in events["handle_translate_click"].inputs[1:]
    )
    assert (
        callbacks._build_ui_state_from_args(
            shared_args, is_batch=False
        ).llm_settings.reading_direction
        == "ltr"
    )
    assert (
        callbacks._build_ui_state_from_args(
            shared_args, is_batch=True
        ).llm_settings.reading_direction
        == "rtl"
    )


def test_refresh_models_and_fonts_keeps_empty_osb_font_meaning_main_font(
    tmp_path, monkeypatch
):
    from ui import settings_manager
    from ui import utils as ui_utils

    (tmp_path / "Alpha").mkdir()
    (tmp_path / "Alpha" / "a.ttf").write_bytes(b"")
    config_file = tmp_path / "config.json"
    config_file.write_text(
        '{"font_pack": "Alpha", "batch_font_pack": "Alpha", '
        '"outside_text_sfx_font_pack": "", "outside_text_narration_font_pack": "Alpha"}',
        encoding="utf-8",
    )
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    _, _, sfx_update, narration_update = ui_utils.refresh_models_and_fonts(tmp_path)
    assert sfx_update["value"] == ""
    assert narration_update["value"] == "Alpha"


def test_caption_boxes_only_disables_sfx_font_dropdown(app):
    events = _events_by_name(app)
    assert len(events["handle_refresh_resources_click"].outputs) == 4

    caption_only_cb = next(
        block
        for block in app.blocks.values()
        if getattr(block, "label", None) == "Only Target Caption Boxes"
    )
    sfx_dropdown = next(
        block
        for block in app.blocks.values()
        if getattr(block, "label", None) == "SFX Font"
    )
    sfx_slider = next(
        block
        for block in app.blocks.values()
        if getattr(block, "label", None) == "OSB SFX Detection Confidence"
    )
    dep = next(
        dep
        for dep in app.fns.values()
        if any(block_id == caption_only_cb._id for block_id, _ in dep.targets)
        and sfx_dropdown in dep.outputs
        and sfx_slider in dep.outputs
    )
    disabled_updates = dep.fn(True)
    enabled_updates = dep.fn(False)
    assert all(u["interactive"] is False for u in disabled_updates)
    assert all(u["interactive"] is True for u in enabled_updates)


def test_caption_boxes_only_keeps_recover_missed_text_interactive(app):
    caption_only_cb = next(
        block
        for block in app.blocks.values()
        if getattr(block, "label", None) == "Only Target Caption Boxes"
    )
    text_seg_cb = next(
        block
        for block in app.blocks.values()
        if getattr(block, "label", None) == "Use Text Segmentation Model"
    )
    recover_cb = next(
        block
        for block in app.blocks.values()
        if getattr(block, "label", None) == "Recover Missed Text"
    )
    caption_deps = [
        dep
        for dep in app.fns.values()
        if any(block_id == caption_only_cb._id for block_id, _ in dep.targets)
        and recover_cb in dep.outputs
    ]
    assert caption_deps == []

    seg_dep = next(
        dep
        for dep in app.fns.values()
        if any(block_id == text_seg_cb._id for block_id, _ in dep.targets)
        and recover_cb in dep.outputs
    )
    assert seg_dep.fn(True)["interactive"] is True
    assert seg_dep.fn(False)["interactive"] is False


def test_save_config_click_allows_roi_shrink_px_up_to_10(app, tmp_path, monkeypatch):
    from ui import settings_manager

    config_file = tmp_path / "config.json"
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)
    events = _events_by_name(app)
    save_inputs = events["handle_save_config_click"].inputs
    args = [
        10
        if getattr(c, "label", "") == "Shrink Threshold ROI (px)"
        else getattr(c, "value", None)
        for c in save_inputs
    ]
    callbacks.handle_save_config_click(*args)
    saved = settings_manager.get_saved_settings()
    assert saved["roi_shrink_px"] == 10


def _enclosing_group(block):
    cur = block.parent
    while cur is not None and not isinstance(cur, gr.Group):
        cur = cur.parent
    return cur


def test_split_long_strips_checkbox_is_in_output_group(app):
    split_cb = next(
        block
        for block in app.blocks.values()
        if getattr(block, "label", None) == "Split Long Strips"
    )
    output_format_radio = next(
        block
        for block in app.blocks.values()
        if getattr(block, "label", None) == "Image Output Format"
    )
    seg_model_radio = next(
        block
        for block in app.blocks.values()
        if getattr(block, "label", None) == "Segmentation Model"
    )

    assert split_cb.value is True
    assert _enclosing_group(split_cb) is _enclosing_group(output_format_radio)
    assert _enclosing_group(split_cb) is not _enclosing_group(seg_model_radio)


def test_single_translate_toggles_between_image_and_gallery_for_split_sections(
    app, tmp_path, monkeypatch
):
    from PIL import Image

    from ui import logic, utils

    events = _events_by_name(app)
    translate_event = events["handle_translate_click"]
    output_ids = [getattr(c, "elem_id", None) for c in translate_event.outputs]
    assert output_ids == [
        "translator_output_image",
        "translator_output_gallery",
        "translator_status_message",
    ]

    clear_event = next(
        dep
        for dep in app.fns.values()
        if [getattr(c, "elem_id", None) for c in dep.outputs]
        == [
            "translator_input_image",
            "translator_output_image",
            "translator_output_gallery",
            "translator_status_message",
        ]
    )
    _, clear_img, clear_gal, clear_status = clear_event.fn()
    assert clear_img["visible"] is True and clear_img["value"] is None
    assert clear_gal["visible"] is False and clear_gal["value"] is None
    assert clear_status["value"] == ""

    sample_img = Image.new("RGB", (100, 1400))
    input_path = tmp_path / "strip.png"
    sample_img.save(input_path)
    single_out = tmp_path / "strip_translated.png"
    section_outs = [
        tmp_path / "strip_translated_01.png",
        tmp_path / "strip_translated_02.png",
    ]

    shared_args = tuple(getattr(c, "value", None) for c in translate_event.inputs[1:])
    monkeypatch.setattr(utils, "validate_image", lambda _p: (True, ""))
    monkeypatch.setattr(callbacks, "_validate_ui_state", lambda _s: None)

    # Single file output -> image visible, gallery hidden
    monkeypatch.setattr(
        logic,
        "translate_manga_logic",
        lambda **_: (sample_img, [single_out]),
    )
    img_upd, gal_upd, status_upd = callbacks.handle_translate_click(
        str(input_path),
        *shared_args,
        models_dir=tmp_path,
        fonts_base_dir=tmp_path,
        target_device=torch.device("cpu"),
    )
    assert img_upd["visible"] is True
    assert img_upd["value"] is not None
    assert gal_upd["visible"] is False
    assert gal_upd["value"] is None
    assert str(single_out) in status_upd["value"]

    # Multiple section files -> gallery visible, image hidden
    monkeypatch.setattr(
        logic,
        "translate_manga_logic",
        lambda **_: (sample_img, section_outs),
    )
    img_upd, gal_upd, status_upd = callbacks.handle_translate_click(
        str(input_path),
        *shared_args,
        models_dir=tmp_path,
        fonts_base_dir=tmp_path,
        target_device=torch.device("cpu"),
    )
    assert img_upd["visible"] is False
    assert img_upd["value"] is None
    assert gal_upd["visible"] is True
    assert gal_upd["value"] == [str(p) for p in section_outs]
    assert "2 sections" in status_upd["value"]
    assert str(section_outs[0]) in status_upd["value"]
    assert str(section_outs[-1]) in status_upd["value"]

    # Failure resets to empty visible image and hidden gallery
    def _boom(**_):
        raise ValueError("boom")

    monkeypatch.setattr(logic, "translate_manga_logic", _boom)
    img_upd, gal_upd, status_upd = callbacks.handle_translate_click(
        str(input_path),
        *shared_args,
        models_dir=tmp_path,
        fonts_base_dir=tmp_path,
        target_device=torch.device("cpu"),
    )
    assert img_upd["visible"] is True
    assert img_upd["value"] is None
    assert gal_upd["visible"] is False
    assert gal_upd["value"] is None
    assert "boom" in status_upd["value"]


def test_service_tier_radio_visibility_choices_and_fallback(app):
    from ui import utils as ui_utils

    service_tier_radio = next(
        block
        for block in app.blocks.values()
        if getattr(block, "elem_id", None) == "service_tier_dropdown"
    )
    assert isinstance(service_tier_radio, gr.Radio)

    google_upd = callbacks.handle_model_change(
        "Google", "gemini-4-carbon", 0.1, True, "flex"
    )[-1]
    assert google_upd["visible"] is True
    assert google_upd["choices"] == ["standard", "flex", "priority"]
    assert google_upd["value"] == "flex"

    gemma_upd = callbacks.handle_model_change(
        "Google", "gemma-4-31b-it", 0.1, True, "flex"
    )[-1]
    assert gemma_upd["visible"] is False

    gpt61_upd = callbacks.handle_model_change(
        "OpenAI", "gpt-6.1-sol", 0.1, True, "flex"
    )[-1]
    assert gpt61_upd["visible"] is True
    assert gpt61_upd["choices"] == ["standard", "flex", "priority"]
    assert gpt61_upd["value"] == "flex"

    # GPT-6.2+ drops flex, so a prior flex selection falls back to standard
    for model in ("gpt-6.2-sol", "gpt-6.3-astra"):
        upd = callbacks.handle_model_change("OpenAI", model, 0.1, True, "flex")[-1]
        assert upd["visible"] is True
        assert upd["choices"] == ["standard", "priority"]
        assert upd["value"] == "standard"

    anthropic_upd = ui_utils.get_service_tier_config("Anthropic", "claude-opus-5")
    assert anthropic_upd[0] is False


def test_cli_service_tier_flag_wires_into_translation_config(monkeypatch, tmp_path):
    import sys

    from PIL import Image

    import main as cli_main
    from core import pipeline
    from utils import logging as log_mod

    img_path = tmp_path / "page.png"
    Image.new("RGB", (32, 32)).save(img_path)
    out_path = tmp_path / "out.png"
    captured: list[str] = []

    def fake_translate_and_render(
        input_path, config, output_path, saved_paths_out=None, **_
    ):
        captured.append(config.translation.service_tier)
        if saved_paths_out is not None:
            saved_paths_out.append(tmp_path / "out.png")
        return Image.new("RGB", (10, 10))

    monkeypatch.setattr(pipeline, "translate_and_render", fake_translate_and_render)
    monkeypatch.setattr(log_mod, "log_message", lambda *_, **__: None)
    monkeypatch.setattr(log_mod, "init_file_logging", lambda: None)

    for extra_args in ([], ["--service-tier", "flex"], ["--service-tier", "priority"]):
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
                *extra_args,
            ],
        )
        cli_main.main()

    assert captured == ["standard", "flex", "priority"]


def test_batch_queue_add_reorder_remove_clear_and_natural_sort(tmp_path):
    from types import SimpleNamespace
    from zipfile import ZipFile

    ch10 = tmp_path / "Ch10.cbz"
    ch2 = tmp_path / "Ch2.cbz"
    for p in (ch10, ch2):
        with ZipFile(p, "w") as zf:
            zf.writestr("001.png", b"x")

    # Adding multiple archives sorts them naturally and clears uploaders
    (
        queue_state,
        selected_idx,
        group_upd,
        table_upd,
        up_upd,
        down_upd,
        remove_upd,
        clear_upd,
        files_upd,
        zip_upd,
    ) = callbacks.handle_add_to_queue(None, [str(ch10), str(ch2)], [], None)

    assert [item["label"] for item in queue_state] == ["Ch2.cbz", "Ch10.cbz"]
    assert [item["output_name"] for item in queue_state] == ["Ch2", "Ch10"]
    assert selected_idx is None
    assert group_upd["visible"] is True
    assert len(table_upd["value"]) == 2
    assert up_upd["interactive"] is False
    assert down_upd["interactive"] is False
    assert remove_upd["interactive"] is False
    assert clear_upd["interactive"] is True
    assert files_upd is None and zip_upd is None

    # Select row 1 ("Ch10.cbz") and move it up to row 0
    selected_idx, table_upd, up_upd, down_upd, remove_upd = (
        callbacks.handle_queue_select(queue_state, SimpleNamespace(index=(1, 0)))
    )
    assert selected_idx == 1
    assert up_upd["interactive"] is True
    assert down_upd["interactive"] is False
    assert remove_upd["interactive"] is True

    queue_state, selected_idx, table_upd, up_upd, down_upd, remove_upd = (
        callbacks.handle_queue_move(queue_state, selected_idx, -1)
    )
    assert [item["label"] for item in queue_state] == ["Ch10.cbz", "Ch2.cbz"]
    assert selected_idx == 0
    assert up_upd["interactive"] is False
    assert down_upd["interactive"] is True

    # Remove row 0
    (
        queue_state,
        selected_idx,
        group_upd,
        table_upd,
        up_upd,
        down_upd,
        remove_upd,
        clear_upd,
    ) = callbacks.handle_queue_remove(queue_state, selected_idx)
    assert [item["label"] for item in queue_state] == ["Ch2.cbz"]
    assert selected_idx == 0
    assert group_upd["visible"] is True

    # Clear hides queue
    (
        queue_state,
        selected_idx,
        group_upd,
        table_upd,
        up_upd,
        down_upd,
        remove_upd,
        clear_upd,
    ) = callbacks.handle_queue_clear()
    assert queue_state == []
    assert selected_idx is None
    assert group_upd["visible"] is False


def test_batch_queue_runs_sequentially_and_isolates_job_errors(
    app, tmp_path, monkeypatch
):
    from zipfile import ZipFile

    from ui import logic

    ch1 = tmp_path / "Ch1.cbz"
    ch2 = tmp_path / "Ch2.cbz"
    ch3 = tmp_path / "Ch3.cbz"
    for p in (ch1, ch2, ch3):
        with ZipFile(p, "w") as zf:
            zf.writestr("001.png", b"x")

    events = _events_by_name(app)
    shared_args = tuple(
        getattr(c, "value", None) for c in events["handle_batch_click"].inputs[3:]
    )

    queue_state = callbacks.handle_add_to_queue(None, [str(ch1), str(ch2)], [], None)[0]

    monkeypatch.setattr(callbacks, "_validate_ui_state", lambda _s: None)
    monkeypatch.setattr(
        callbacks, "validate_core_inputs", lambda **_: tmp_path, raising=False
    )

    seen: list[str] = []

    def fake_process_batch(input_dir_or_files, **_):
        name = Path(input_dir_or_files).stem
        seen.append(name)
        if name == "Ch2":
            raise logic.LogicError("corrupt archive")
        out_dir = tmp_path / "output" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_img = out_dir / "001.png"
        out_img.write_bytes(b"img")
        return {
            "success_count": 1,
            "error_count": 0,
            "errors": {},
            "output_path": out_dir,
            "processing_time": 1.2,
        }

    monkeypatch.setattr(logic, "process_batch_logic", fake_process_batch)

    # Also pass ch3 as an unstaged upload alongside the 2 queued jobs
    progress_descs: list[str] = []

    def fake_progress(val, desc=""):
        progress_descs.append(desc)

    def fake_process_batch_with_progress(input_dir_or_files, gradio_progress=None, **_):
        if gradio_progress:
            gradio_progress(0.5, desc="Processing image 1/1: page.jpg")
        return fake_process_batch(input_dir_or_files)

    monkeypatch.setattr(logic, "process_batch_logic", fake_process_batch_with_progress)

    updates = list(
        callbacks.handle_batch_click(
            None,
            [str(ch3)],
            queue_state,
            *shared_args,
            models_dir=tmp_path,
            fonts_base_dir=tmp_path,
            target_device=torch.device("cpu"),
            progress=fake_progress,
        )
    )
    assert seen == ["Ch1", "Ch2", "Ch3"]
    assert updates[0][6] is None and updates[0][7] is None
    assert "[Batch 1/3] Processing image 1/1: page.jpg" in progress_descs
    assert [
        getattr(c, "elem_id", None)
        for c in events["handle_batch_click"].show_progress_on
    ] == ["batch_output_gallery"]
    final = updates[-1]
    gallery, status_upd, final_queue, _, group_upd, _, files_upd, zip_upd = final
    assert gallery == [str(tmp_path / "output" / "Ch3" / "001.png")]
    assert [item["state"] for item in final_queue] == ["done", "failed", "done"]
    assert group_upd["visible"] is True
    assert files_upd == gr.update() and zip_upd == gr.update()
    status_text = status_upd["value"]
    assert "Ch1.cbz" in status_text
    assert "Ch2.cbz" in status_text
    assert "corrupt archive" in status_text
    assert "Ch3.cbz" in status_text
    for expected_field in (
        "• Outside Text Detection:",
        "• Provider:",
        "• Model:",
        "• Source Language:",
        "• Target Language:",
        "• Reading Direction:",
        "• Translation Mode:",
        "• Resize Method:",
        "• Font Pack:",
        "• Output Format:",
    ):
        assert expected_field in status_text


def test_batch_queue_cancellation_stops_remaining_jobs(app, tmp_path, monkeypatch):
    from zipfile import ZipFile

    from ui import logic
    from utils.exceptions import CancellationError

    ch1 = tmp_path / "Ch1.cbz"
    ch2 = tmp_path / "Ch2.cbz"
    ch3 = tmp_path / "Ch3.cbz"
    for p in (ch1, ch2, ch3):
        with ZipFile(p, "w") as zf:
            zf.writestr("001.png", b"x")

    events = _events_by_name(app)
    shared_args = tuple(
        getattr(c, "value", None) for c in events["handle_batch_click"].inputs[3:]
    )
    queue_state = callbacks.handle_add_to_queue(
        None, [str(ch1), str(ch2), str(ch3)], [], None
    )[0]

    monkeypatch.setattr(callbacks, "_validate_ui_state", lambda _s: None)

    seen: list[str] = []

    def fake_process_batch(input_dir_or_files, **_):
        name = Path(input_dir_or_files).stem
        seen.append(name)
        if name == "Ch2":
            raise CancellationError("cancelled")
        out_dir = tmp_path / "output" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        return {
            "success_count": 1,
            "error_count": 0,
            "errors": {},
            "output_path": out_dir,
            "processing_time": 0.5,
        }

    monkeypatch.setattr(logic, "process_batch_logic", fake_process_batch)

    updates = list(
        callbacks.handle_batch_click(
            None,
            None,
            queue_state,
            *shared_args,
            models_dir=tmp_path,
            fonts_base_dir=tmp_path,
            target_device=torch.device("cpu"),
            progress=lambda *a, **kw: None,
        )
    )
    assert seen == ["Ch1", "Ch2"]
    final_queue = updates[-1][2]
    assert [item["state"] for item in final_queue] == ["done", "cancelled", "pending"]
    assert "cancelled" in updates[-1][1]["value"].lower()

    # Re-running the queue skips the already-done Ch1 and runs Ch2 + Ch3
    seen.clear()

    def fake_resume(input_dir_or_files, **_):
        name = Path(input_dir_or_files).stem
        seen.append(name)
        out_dir = tmp_path / "output" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        return {
            "success_count": 1,
            "error_count": 0,
            "errors": {},
            "output_path": out_dir,
            "processing_time": 0.5,
        }

    monkeypatch.setattr(logic, "process_batch_logic", fake_resume)
    resumed = list(
        callbacks.handle_batch_click(
            None,
            None,
            final_queue,
            *shared_args,
            models_dir=tmp_path,
            fonts_base_dir=tmp_path,
            target_device=torch.device("cpu"),
            progress=lambda *a, **kw: None,
        )
    )
    assert seen == ["Ch2", "Ch3"]
    assert [item["state"] for item in resumed[-1][2]] == ["done", "done", "done"]


def test_single_direct_batch_keeps_queue_hidden_and_keeps_upload_slot(
    app, tmp_path, monkeypatch
):
    from zipfile import ZipFile

    from ui import logic

    ch1 = tmp_path / "Solo.cbz"
    with ZipFile(ch1, "w") as zf:
        zf.writestr("001.png", b"x")

    events = _events_by_name(app)
    shared_args = tuple(
        getattr(c, "value", None) for c in events["handle_batch_click"].inputs[3:]
    )
    monkeypatch.setattr(callbacks, "_validate_ui_state", lambda _s: None)

    out_dir = tmp_path / "output" / "Solo"
    out_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        logic,
        "process_batch_logic",
        lambda **_: {
            "success_count": 1,
            "error_count": 0,
            "errors": {},
            "output_path": out_dir,
            "processing_time": 0.4,
        },
    )

    updates = list(
        callbacks.handle_batch_click(
            None,
            [str(ch1)],
            [],
            *shared_args,
            models_dir=tmp_path,
            fonts_base_dir=tmp_path,
            target_device=torch.device("cpu"),
            progress=lambda *a, **kw: None,
        )
    )
    assert len(updates) == 1
    _, status_upd, final_queue, _, group_upd, _, files_upd, zip_upd = updates[0]
    assert final_queue == []
    assert group_upd["visible"] is False
    assert files_upd == gr.update() and zip_upd == gr.update()
    assert str(out_dir) in status_upd["value"]


def test_zip_or_failed_paths_upload_keeps_archives_when_rejecting_empty_txt(tmp_path):
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("# header only\n", encoding="utf-8")
    archive = tmp_path / "Ch1.cbz"
    archive.write_bytes(b"PK")

    _, zip_upd = callbacks.handle_zip_or_failed_paths_upload(
        [str(archive), str(empty_txt)]
    )
    assert zip_upd["value"] == [str(archive)]

    _, single_upd = callbacks.handle_zip_or_failed_paths_upload(str(empty_txt))
    assert single_upd["value"] is None


def test_batch_queue_continues_context_and_glossary_when_enabled(
    app, tmp_path, monkeypatch
):
    from zipfile import ZipFile

    from ui import logic
    from utils.exceptions import CancellationError

    ch1 = tmp_path / "Ch1.cbz"
    ch2 = tmp_path / "Ch2.cbz"
    ch3 = tmp_path / "Ch3.cbz"
    for p in (ch1, ch2, ch3):
        with ZipFile(p, "w") as zf:
            zf.writestr("001.png", b"x")

    img = tmp_path / "retry_page.png"
    img.write_bytes(b"img")
    failed_txt = tmp_path / "failed_paths.txt"
    failed_txt.write_text(f"# output_dir: {tmp_path}\n{img}\n", encoding="utf-8")

    events = _events_by_name(app)
    input_components = events["handle_batch_click"].inputs[3:]
    labels = [getattr(c, "label", None) for c in input_components]
    assert "Continue Context Across Queued Batches" in labels
    toggle_idx = labels.index("Continue Context Across Queued Batches")
    default_args = [getattr(c, "value", None) for c in input_components]
    assert default_args[toggle_idx] is False

    queue_state = callbacks.handle_add_to_queue(None, [str(ch1)], [], None)[0]
    queue_state = callbacks.handle_add_to_queue(
        None, [str(failed_txt)], queue_state, None
    )[0]
    queue_state = callbacks.handle_add_to_queue(
        None, [str(ch2), str(ch3)], queue_state, None
    )[0]
    monkeypatch.setattr(callbacks, "_validate_ui_state", lambda _s: None)

    calls: list[dict] = []

    def fake_process_batch(
        input_dir_or_files,
        *,
        glossary_path_override=None,
        initial_previous_context_images=None,
        initial_previous_context_texts=None,
        collect_tail_context=False,
        **_,
    ):
        name = Path(input_dir_or_files).name
        calls.append(
            {
                "name": name,
                "glossary_path_override": glossary_path_override,
                "initial_images": initial_previous_context_images,
                "initial_texts": initial_previous_context_texts,
                "collect_tail_context": collect_tail_context,
            }
        )
        if name == "Ch2.cbz":
            raise logic.LogicError("corrupt")
        out_dir = tmp_path / "output" / Path(name).stem
        out_dir.mkdir(parents=True, exist_ok=True)
        res = {
            "success_count": 1,
            "error_count": 0,
            "errors": {},
            "output_path": out_dir,
            "processing_time": 0.2,
        }
        if name == "Ch1.cbz":
            res["glossary_path"] = str(tmp_path / "series.txt")
            res["tail_context_texts"] = [["c1"]]
            res["tail_context_images"] = [{"mime_type": "image/png", "data": "IMG1"}]
        elif name == "failed_paths.txt":
            res["glossary_path"] = str(tmp_path / "other.txt")
            res["tail_context_texts"] = [["WRONG"]]
            res["tail_context_images"] = [{"mime_type": "image/png", "data": "WRONG"}]
        return res

    monkeypatch.setattr(logic, "process_batch_logic", fake_process_batch)

    # Toggle OFF: nothing is carried or collected.
    list(
        callbacks.handle_batch_click(
            None,
            None,
            queue_state,
            *default_args,
            models_dir=tmp_path,
            fonts_base_dir=tmp_path,
            target_device=torch.device("cpu"),
            progress=lambda *a, **kw: None,
        )
    )
    assert all(not c["collect_tail_context"] for c in calls)
    assert all(c["glossary_path_override"] is None for c in calls)
    assert all(c["initial_texts"] is None for c in calls)
    assert all(c["initial_images"] is None for c in calls)

    # Toggle ON: Ch1 carries to Ch2; failed_paths.txt is isolated; failed Ch2 clears
    # sliding page context before Ch3 while preserving the shared glossary.
    calls.clear()
    enabled_args = list(default_args)
    enabled_args[toggle_idx] = True
    list(
        callbacks.handle_batch_click(
            None,
            None,
            queue_state,
            *enabled_args,
            models_dir=tmp_path,
            fonts_base_dir=tmp_path,
            target_device=torch.device("cpu"),
            progress=lambda *a, **kw: None,
        )
    )
    assert calls == [
        {
            "name": "Ch1.cbz",
            "glossary_path_override": None,
            "initial_images": None,
            "initial_texts": None,
            "collect_tail_context": True,
        },
        {
            "name": "failed_paths.txt",
            "glossary_path_override": None,
            "initial_images": None,
            "initial_texts": None,
            "collect_tail_context": False,
        },
        {
            "name": "Ch2.cbz",
            "glossary_path_override": str(tmp_path / "series.txt"),
            "initial_images": [{"mime_type": "image/png", "data": "IMG1"}],
            "initial_texts": [["c1"]],
            "collect_tail_context": True,
        },
        {
            "name": "Ch3.cbz",
            "glossary_path_override": str(tmp_path / "series.txt"),
            "initial_images": None,
            "initial_texts": None,
            "collect_tail_context": True,
        },
    ]

    # Cancel during Ch2 and resume: Ch2 still receives Ch1's saved glossary & text tail.
    calls.clear()
    resume_queue = callbacks.handle_add_to_queue(None, [str(ch1), str(ch2)], [], None)[
        0
    ]

    def fake_cancel_on_ch2(
        input_dir_or_files,
        *,
        glossary_path_override=None,
        initial_previous_context_images=None,
        initial_previous_context_texts=None,
        collect_tail_context=False,
        **_,
    ):
        name = Path(input_dir_or_files).name
        calls.append(
            {
                "name": name,
                "glossary_path_override": glossary_path_override,
                "initial_texts": initial_previous_context_texts,
                "collect_tail_context": collect_tail_context,
            }
        )
        if name == "Ch2.cbz":
            raise CancellationError("cancelled")
        out_dir = tmp_path / "output" / Path(name).stem
        out_dir.mkdir(parents=True, exist_ok=True)
        return {
            "success_count": 1,
            "error_count": 0,
            "errors": {},
            "output_path": out_dir,
            "processing_time": 0.2,
            "glossary_path": str(tmp_path / "series.txt"),
            "tail_context_texts": [["c1-saved"]],
            "tail_context_images": [{"mime_type": "image/png", "data": "IMG1"}],
        }

    monkeypatch.setattr(logic, "process_batch_logic", fake_cancel_on_ch2)
    cancelled_updates = list(
        callbacks.handle_batch_click(
            None,
            None,
            resume_queue,
            *enabled_args,
            models_dir=tmp_path,
            fonts_base_dir=tmp_path,
            target_device=torch.device("cpu"),
            progress=lambda *a, **kw: None,
        )
    )
    saved_queue = cancelled_updates[-1][2]
    assert "_tail_context_images" not in saved_queue[0]
    assert saved_queue[0]["_tail_glossary_path"] == str(tmp_path / "series.txt")
    assert saved_queue[0]["_tail_context_texts"] == [["c1-saved"]]

    calls.clear()
    monkeypatch.setattr(logic, "process_batch_logic", fake_process_batch)
    list(
        callbacks.handle_batch_click(
            None,
            None,
            saved_queue,
            *enabled_args,
            models_dir=tmp_path,
            fonts_base_dir=tmp_path,
            target_device=torch.device("cpu"),
            progress=lambda *a, **kw: None,
        )
    )
    assert calls == [
        {
            "name": "Ch2.cbz",
            "glossary_path_override": str(tmp_path / "series.txt"),
            "initial_images": None,
            "initial_texts": [["c1-saved"]],
            "collect_tail_context": True,
        }
    ]
