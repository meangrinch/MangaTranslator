# CLI

Run `python main.py` for batch processing, scripts, and headless translation.

## Examples

```bash
# Single image, Japanese -> English, Google provider, OSB text pipeline, custom OSB text font
python main.py --input <image_path> \
  --font-dir "fonts/Komika Hand" --provider Google --google-api-key <...> \
  --osb-sfx-font-dir "fonts/Comicka" --osb-narration-font-dir "fonts/Comicka" --hf-token <...>

# Batch folder, Korean -> Chinese (Simplified), OpenAI-Compatible provider (llama.cpp), OSB text pipeline, custom OSB text fonts
python main.py --input <folder_path> --batch --font-dir "fonts/Noto Sans SC" \
  --input-language "Korean" --output-language "Chinese (Simplified)" \
  --provider OpenAI-Compatible --openai-compatible-url http://localhost:8080/v1 \
  --output ./output --osb-sfx-font-dir "fonts/Noto Sans SC" --osb-narration-font-dir "fonts/Noto Sans SC" --hf-token <...>

# Cleaning-only mode (no translation)
python main.py --input <image_path> --cleaning-only

# Upscaling-only mode (no translation)
python main.py --input <image_path> --upscaling-only --image-upscale-mode final --image-upscale-factor 2.0

# Add a text watermark to each output page
python main.py --input <image_path> --watermark-text "Example" \
  --watermark-font "Komika Hand/KOMIKA-HAND.ttf" --watermark-font-size 32 \
  --watermark-color '#FFFFFF' --watermark-position bottom-right --watermark-opacity 60

# Load a watermark preset and override its logo and position
python main.py --input <image_path> --watermark-preset watermark.json \
  --watermark-image logo.png --watermark-scale 20 --watermark-position top-left

# Full options
python main.py --help
```

## Watermarks

Watermarks are off by default. Pass `--watermark-text` or `--watermark-image` to
enable one. If you load a preset, explicit CLI options override the saved values.
Use `--watermark` or `--no-watermark` to switch it on or off for one run.

- `--watermark-font` takes a file path relative to `./fonts`. Omit it to select a
  font automatically. Font size is in pixels at a page width of 1,000 pixels.
- `--watermark-scale` sets the logo width as a percentage of the page width.
- `--watermark-position` accepts `top-left`, `top-center`, `top-right`, `middle-left`,
  `center`, `middle-right`, `bottom-left`, `bottom-center`, or `bottom-right`.
- `--watermark-offset-x` and `--watermark-offset-y` move the mark right and down
  for positive values. Set `--watermark-offset-unit` to `px` or `%`. Percentages
  use the page width for X and height for Y.
- `--watermark-rotation` is in clockwise degrees. `--watermark-opacity` is a percentage.

Save this example as `watermark.json` and pass `--watermark-preset watermark.json`.
Omitted settings use their defaults.

```json
{"version": 1, "enabled": true, "kind": "text", "text": "Example"}
```

For a logo preset, use **Config → Watermark → Export JSON** to embed the logo as
`image_base64`. See [Watermark settings](CONFIGURATION.md#watermark) for limits
and font requirements.
