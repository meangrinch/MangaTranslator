# Configuration

## Models

All required models are downloaded automatically on first use.

By default they are saved to `models/`. Launch with `--hf-cache` (e.g., `python app.py --hf-cache`) to use the default Hugging Face cache instead (`~/.cache/huggingface/hub`, or `HF_HOME` if set). The sd.cpp server binary goes in `models/runtime/sdcpp/`, and older builds are automatically cleaned up.

---

## LLM Setup

- **Providers:** Google, OpenAI, Anthropic, SpaceXAI, Meta Model, DeepSeek, Z.ai, Moonshot AI, Xiaomi MiMo, QwenCloud, OpenCode, OpenRouter, OpenAI-Compatible
- **Web UI:** Configure provider, model, and API key in the Config tab (stored locally)
- **CLI:** Pass keys/URLs as flags or via environment variables
- **OpenAI-Compatible:** Supports local endpoints (e.g., `http://localhost:8080/v1`) and Azure OpenAI endpoints (e.g., `https://<resource>.openai.azure.com`)

### Environment Variables

| Provider | Variable |
| :--- | :--- |
| Google | `GOOGLE_API_KEY` / `GEMINI_API_KEY` |
| OpenAI | `OPENAI_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| DeepSeek | `DEEPSEEK_API_KEY` |
| SpaceXAI | `SPACEXAI_API_KEY` / `XAI_API_KEY` |
| Meta Model | `META_MODEL_API_KEY` / `META_API_KEY` |
| Z.ai | `ZAI_API_KEY` |
| Moonshot AI | `MOONSHOT_API_KEY` |
| Xiaomi MiMo | `MIMO_API_KEY` |
| QwenCloud | `QWENCLOUD_API_KEY` / `QWEN_API_KEY` |
| OpenCode | `OPENCODE_API_KEY` / `OPENCODE_ZEN_API_KEY` / `OPENCODE_GO_API_KEY` |
| OpenRouter | `OPENROUTER_API_KEY` |
| OpenAI-Compatible | `OPENAI_COMPATIBLE_API_KEY` |

### Text-Only Models & Glossaries

The following models are automatically detected when used via the OpenAI-Compatible provider and receive optimized prompting. They are text-only and require two-step translation + local OCR. Glossary entries go in the `special_instructions` field (one entry per line, e.g., `term -> translation`):

- **YanoljaNEXT-Rosetta** (e.g., `yanolja/YanoljaNEXT-Rosetta-4B-2511-GGUF`), which uses its own JSON prompt format with `special_instructions` mapped to its glossary field
- **Hy-MT2** (e.g., `tencent/Hy-MT2-7B`), which uses a compact system prompt and has its recommended sampling parameters pre-filled in the web UI

---

## Hugging Face Token (Optional)

Only needed if you use gated models (FLUX.1 Kontext via Nunchaku or SAM 3). Create a Hugging Face token with read access to gated repositories:

1. Sign in to [Hugging Face](https://huggingface.co/)
2. Accept the terms on:
   - [FLUX.1 Kontext (dev)](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) (if using FLUX.1 Kontext via Nunchaku backend)
   - [SAM 3](https://huggingface.co/facebook/sam3) (if using SAM 3)
3. In Hugging Face Settings, create an access token with "Read access to contents of public gated repos"
4. Add the token to MangaTranslator:
   - Web UI: Set `huggingface_token` (HuggingFace Token) in Config and click Save Config
   - CLI: Pass `--hf-token <...>`
   - Env var: Set `HF_TOKEN`

---

## Fonts

Put font packs as subfolders in `fonts/` with `.otf` or `.ttf` files. Prefer filenames that include `italic`, `bold`, or `bolditalic` so variants are detected.

```text
fonts/
├─ CC Wild Words/
│  ├─ CCWildWords-Regular.otf
│  ├─ CCWildWords-Italic.otf
│  ├─ CCWildWords-Bold.otf
│  └─ CCWildWords-BoldItalic.otf
└─ Komika Hand/
   ├─ KOMIKA-HAND.ttf
   └─ KOMIKA-HANDBOLD.ttf
```

For font suggestions, see [Fonts](FONTS.md).

## Watermark

Open **Config → Watermark** and select **Enable watermark**. The default is off. Each single page, batch page, or extracted ZIP/CBZ page gets one watermark after rendering and final upscaling, just before saving. This also works in cleaning-only and upscaling-only modes. A split strip gets one watermark per saved section. A joined strip gets one across the entire image.

| Control | Effect |
| --- | --- |
| Text | Enter up to 256 characters, choose a font file under `fonts/`, and choose a color. A size of 32 gives a 32 px font on a 1,000 px wide page and 64 px on a 2,000 px wide page. |
| Image | Upload a PNG, JPEG or WebP logo. A transparent PNG retains its alpha. A width of 15% uses 150 px on a 1,000 px wide page, before rotation. |
| Position | Choose one of nine anchors. The rotated layer lines up with the selected edges or center. |
| X and Y | Positive values move right and down. Pixels are literal. Percentages use final width for X and final height for Y. At bottom-right, use −2% on both axes to inset the mark. Parts beyond the page are clipped. |
| Rotation and opacity | Rotation is clockwise from 0° to 360°. Opacity ranges from 0% to 100% and multiplies the logo's own alpha. |

### Preview

**Upload** previews a page at its supplied resolution. Use a finished page for this comparison. **Last result** uses the last successfully saved page or section in this session, after processing and before watermarking. Changing settings draws on those clean pixels each time. The preview also reflects JPEG quality. Changes affect future outputs and leave previously saved files alone.

### Presets and config

- Enter a name and click **Save preset**. The browser stores that name, the settings and the embedded logo in localStorage. Saving the same name replaces it. Select a saved name to **Load preset** or **Delete preset**.
- **Export JSON** downloads the watermark settings and any logo. Use it to move a preset between browsers or servers, or when browser storage is full. **Import JSON** validates the file before updating the controls. Click **Save preset** to keep it in this browser.
- The JSON file is limited to 12 MiB. Logos are limited to 16 megapixels and 8 MiB after PNG conversion. A selected font must exist at the same relative path under `fonts/` on the destination.
- **Save Config** stores the current watermark in the server's `config.json` under `watermark`. For manual configuration, use the [version 1 preset object](CLI.md#watermarks) as that field's value. Keep the rest of the config private because it can include credentials.
