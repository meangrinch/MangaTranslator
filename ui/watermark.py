"""Watermark controls. Only the selected preset crosses the browser boundary."""

import json
from io import BytesIO
from pathlib import Path

import gradio as gr
from PIL import Image

from core.image.image_utils import convert_image_to_target_mode, encode_png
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


def from_controls(
    enabled,
    kind,
    text,
    font,
    font_size,
    color,
    logo,
    scale,
    position,
    offset_x,
    offset_y,
    offset_unit,
    rotation,
    opacity,
) -> WatermarkConfig:
    return WatermarkConfig(
        enabled=enabled,
        kind=kind,
        text=text,
        font=font or "",
        font_size=font_size,
        color=color,
        image_base64=encode_logo(logo) if logo else "",
        scale=scale,
        position=position,
        offset_x=offset_x,
        offset_y=offset_y,
        offset_unit=offset_unit,
        rotation=rotation,
        opacity=opacity,
    )


def control_values(w: WatermarkConfig) -> list:
    return [
        w.enabled,
        w.kind,
        w.text,
        w.font,
        w.font_size,
        w.color,
        decode_logo(w.image_base64) if w.image_base64 else None,
        w.scale,
        w.position,
        w.offset_x,
        w.offset_y,
        w.offset_unit,
        w.rotation,
        w.opacity,
    ]


def preview(
    page: Image.Image,
    settings: WatermarkConfig,
    fonts_dir: Path,
    output_format: str,
    jpeg_quality: int = 95,
    png_compression: int = 2,
) -> Image.Image:
    jpeg = output_format in ("jpg", "jpeg")
    page = convert_image_to_target_mode(page, "RGB" if jpeg else "RGBA")
    marked = render_watermark(page, settings, fonts_dir)
    # Lossless encoders can still change RGB underneath fully transparent pixels.
    if not jpeg and marked.getchannel("A").getextrema()[0] != 0:
        return marked
    buffer = BytesIO()
    if jpeg:
        marked.save(buffer, format="JPEG", quality=int(jpeg_quality))
    elif output_format == "webp":
        marked.save(buffer, format="WEBP", lossless=True)
    else:
        buffer = BytesIO(encode_png(marked, int(png_compression)))
    with Image.open(buffer) as encoded:
        return encoded.convert(marked.mode)


# One key per name prevents saving in one tab from replacing other tabs' presets.
_STORAGE_JS = """(command) => {
    const prefix = "MangaTranslator.watermark.v1.";
    const {name, preset} = command ? JSON.parse(command) : {};
    try {
        if (name) {
            if (preset) localStorage.setItem(prefix + name, JSON.stringify(preset));
            else localStorage.removeItem(prefix + name);
        }
        const names = Object.keys(localStorage).filter(k => k.startsWith(prefix))
            .map(k => k.slice(prefix.length)).sort();
        return [JSON.stringify({names, selected: preset ? name : null})];
    } catch (error) {
        return [JSON.stringify({error: error.name})];
    }
}"""

_LOAD_JS = """(name) => {
    try {
        return [name, localStorage.getItem("MangaTranslator.watermark.v1." + name) || ""];
    } catch {
        return [name, ""];
    }
}"""

_DOWNLOAD_JS = """(json) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([json], {type: "application/json"}));
    a.download = "watermark.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}"""


def _preset_choices(response):
    result = json.loads(response)
    if "error" in result:
        raise gr.Error(
            "Browser storage is unavailable or full. Export a JSON file instead."
        )
    return gr.update(choices=result["names"], value=result.get("selected"))


def _preset_name(name):
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 80:
        raise gr.Error("Enter a preset name of 1 to 80 characters.")
    return name.strip()


def font_choices(fonts_dir: Path) -> list[tuple[str, str]]:
    return [("Automatic", ""), *[(f, f) for f in watermark_fonts(fonts_dir)]]


def refresh_font(fonts_dir: Path, current: str):
    choices = font_choices(fonts_dir)
    return gr.update(
        choices=choices, value=current if (current, current) in choices else ""
    )


def create_panel(
    app,
    saved,
    fonts_dir,
    output_format,
    jpeg_quality,
    png_compression,
    open_panel,
    status,
    batch_status,
):
    """Return the ordered controls for Save Config, Reset, Translate and Batch."""
    try:
        w = parse_preset(saved, fonts_dir)
    except ValueError as exc:
        gr.Markdown(f"Saved watermark disabled. {exc}")
        w = WatermarkConfig()

    gr.Markdown("### Watermark")
    last_page = gr.State({})
    opened = gr.State(False)
    open_panel.click(lambda: True, outputs=opened, queue=False)
    with gr.Row(equal_height=False):
        with gr.Column():
            enabled = gr.Checkbox(value=w.enabled, label="Enable watermark")
            kind = gr.Radio(
                [("Text", "text"), ("Image", "image")], value=w.kind, label="Type"
            )
            with gr.Column(visible=w.kind == "text") as text_group:
                text = gr.Textbox(value=w.text, label="Watermark text", max_lines=4)
                font = gr.Dropdown(
                    font_choices(fonts_dir),
                    value=w.font,
                    label="Watermark font",
                )
                with gr.Row():
                    size = gr.Number(
                        value=w.font_size,
                        minimum=1,
                        maximum=512,
                        label="Size (px at 1,000 px wide)",
                    )
                    color = gr.ColorPicker(value=w.color, label="Text color")
            with gr.Column(visible=w.kind == "image") as image_group:
                logo = gr.Image(
                    value=decode_logo(w.image_base64) if w.image_base64 else None,
                    label="Watermark logo",
                    sources=["upload"],
                    type="filepath",
                    image_mode=None,
                    format="png",
                    height=160,
                    interactive=True,
                )
                scale = gr.Number(value=w.scale, maximum=100, label="Logo width (%)")
            position = gr.Dropdown(list(POSITIONS), value=w.position, label="Position")
            with gr.Row():
                x = gr.Number(value=w.offset_x, label="X (+ right)", min_width=90)
                y = gr.Number(value=w.offset_y, label="Y (+ down)", min_width=90)
                unit = gr.Radio(
                    ["px", "%"], value=w.offset_unit, label="Offsets", min_width=100
                )
            rotation = gr.Slider(
                0, 360, value=w.rotation, step=0.1, label="Rotation (° clockwise)"
            )
            opacity = gr.Slider(0, 100, value=w.opacity, step=0.1, label="Opacity (%)")
        with gr.Column():
            source = gr.Radio(
                ["Last result", "Upload"], value="Last result", label="Preview source"
            )
            upload = gr.Image(
                label="Preview page",
                type="filepath",
                image_mode=None,
                sources=["upload"],
                height=160,
                visible=False,
                interactive=True,
            )
            result = gr.Image(
                label="Live preview",
                type="pil",
                format="png",
                interactive=False,
                buttons=["fullscreen", "download"],
                height=420,
                elem_id="watermark_preview",
                placeholder="Translate a page or choose Upload to preview.",
            )
            warning = gr.Textbox(label="Preview", visible=False, interactive=False)

    controls = [
        enabled,
        kind,
        text,
        font,
        size,
        color,
        logo,
        scale,
        position,
        x,
        y,
        unit,
        rotation,
        opacity,
    ]
    kind.change(
        lambda mode: (
            gr.update(visible=mode == "text"),
            gr.update(visible=mode == "image"),
        ),
        kind,
        [text_group, image_group],
        queue=False,
    )
    source.change(
        lambda s: gr.update(visible=s == "Upload"), source, upload, queue=False
    )

    def update_preview(
        active, choice, uploaded, latest, fmt, quality, compression, *values
    ):
        # Avoid encoding a second full-size page for users who never open the panel.
        if not active:
            return gr.skip(), gr.skip()
        page = uploaded if choice == "Upload" else latest.get("image")
        clear = gr.update(visible=False, value="")
        if page is None:
            return None, clear
        try:
            settings = from_controls(*values) if values[0] else WatermarkConfig()
            if fmt == "auto":
                suffix = (
                    Path(uploaded).suffix if choice == "Upload" else latest["suffix"]
                )
                fmt = suffix.lower().lstrip(".")
            if choice == "Upload":
                # Open the original file like the pipeline, without Gradio's EXIF rotation.
                with Image.open(uploaded) as image:
                    image.load()
                    return preview(
                        image, settings, fonts_dir, fmt, quality, compression
                    ), clear
            return preview(page, settings, fonts_dir, fmt, quality, compression), clear
        except (ValueError, OSError) as exc:
            return None, gr.update(visible=True, value=str(exc))

    gr.on(
        triggers=[
            c.change
            for c in [
                opened,
                source,
                upload,
                output_format,
                jpeg_quality,
                png_compression,
                status,
                batch_status,
                *controls,
            ]
        ],
        fn=update_preview,
        inputs=[
            opened,
            source,
            upload,
            last_page,
            output_format,
            jpeg_quality,
            png_compression,
            *controls,
        ],
        outputs=[result, warning],
        trigger_mode="always_last",
        show_progress="hidden",
    )

    gr.Markdown("### Browser presets")
    with gr.Row():
        name = gr.Textbox(label="Preset name", placeholder="New or existing name")
        saved_names = gr.Dropdown(
            choices=[], label="Saved on this browser", interactive=True
        )
    with gr.Row():
        save = gr.Button("Save preset", variant="primary")
        load = gr.Button("Load preset")
        delete = gr.Button("Delete preset")
        import_file = gr.UploadButton("Import JSON", file_types=[".json"])
        export = gr.Button("Export JSON")
    command = gr.Textbox(visible=False)
    payload = gr.Textbox(visible=False)

    def validated(*values):
        try:
            return preset_dict(from_controls(*values), fonts_dir)
        except (ValueError, OSError) as exc:
            raise gr.Error(str(exc)) from exc

    def load_named(selected, raw):
        if not selected or not raw:
            raise gr.Error("Choose a saved preset.")
        try:
            settings = parse_preset(json.loads(raw), fonts_dir)
        except (ValueError, RecursionError) as exc:
            raise gr.Error("Invalid saved watermark preset.") from exc
        return [selected, *control_values(settings)]

    def import_preset(path):
        try:
            settings = load_preset(path, fonts_dir)
        except (ValueError, OSError) as exc:
            raise gr.Error(str(exc)) from exc
        return [Path(path).stem, *control_values(settings)]

    app.load(_preset_choices, command, saved_names, js=_STORAGE_JS, queue=False)
    save.click(
        lambda key, *values: json.dumps(
            {"name": _preset_name(key), "preset": validated(*values)}
        ),
        [name, *controls],
        command,
    ).success(_preset_choices, command, saved_names, js=_STORAGE_JS, queue=False)
    delete.click(
        lambda key: json.dumps({"name": _preset_name(key)}), saved_names, command
    ).success(_preset_choices, command, saved_names, js=_STORAGE_JS, queue=False)
    load.click(load_named, [saved_names, payload], [name, *controls], js=_LOAD_JS)
    import_file.upload(import_preset, import_file, [name, *controls])
    export.click(
        lambda *values: json.dumps(validated(*values), indent=2),
        controls,
        payload,
    ).success(fn=None, inputs=payload, js=_DOWNLOAD_JS, queue=False)
    return controls, last_page, font
