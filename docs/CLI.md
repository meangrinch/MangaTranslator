# CLI

Run `python main.py` for batch processing, scripts, and headless translation.

## Examples

```bash
# Single image, Japanese -> English, Google provider, LaMa Manga OSB inpainting, custom OSB text fonts
python main.py --input <image_path> \
  --font-dir "fonts/Komika Hand" --provider Google --google-api-key <...> \
  --osb-inpainting-method lama_manga \
  --osb-sfx-font-dir "fonts/Comicka" --osb-narration-font-dir "fonts/Comicka"

# Single image, API OSB inpainting
python main.py --input <image_path> \
  --font-dir "fonts/Komika Hand" --provider Google --google-api-key <...> \
  --osb-inpainting-method api --osb-api-provider Google \
  --osb-api-model gemini-nano-banana-3

# Batch folder, Korean -> Chinese (Simplified), OpenAI-Compatible provider (llama.cpp), OSB text pipeline, custom OSB text fonts
python main.py --input <folder_path> --batch --font-dir "fonts/Noto Sans SC" \
  --input-language "Korean" --output-language "Chinese (Simplified)" \
  --provider OpenAI-Compatible --openai-compatible-url http://localhost:8080/v1 \
  --output ./output --osb-sfx-font-dir "fonts/Noto Sans SC" --osb-narration-font-dir "fonts/Noto Sans SC" --hf-token <...>

# Cleaning-only mode (no translation)
python main.py --input <image_path> --cleaning-only

# Upscaling-only mode (no translation)
python main.py --input <image_path> --upscaling-only --image-upscale-mode final --image-upscale-factor 2.0

# Full options
python main.py --help
```
