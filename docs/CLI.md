# CLI

Run `python main.py` for batch processing, scripts, and headless translation.

## Examples

```bash
# Single image, Japanese -> English, Google provider, OSB text pipeline, custom OSB text font
python main.py --input <image_path> \
  --font-dir "fonts/Komika Hand" --provider Google --google-api-key <...> \
  --osb-enable --osb-font-dir "fonts/Comicka" --osb-hf-token <...>

# Batch folder, Korean -> Chinese (Simplified), OpenAI-Compatible provider (llama.cpp), OSB text pipeline, custom OSB text font
python main.py --input <folder_path> --batch --font-dir "fonts/Noto Sans SC" \
  --input-language "Korean" --output-language "Chinese (Simplified)" \
  --provider OpenAI-Compatible --openai-compatible-url http://localhost:8080/v1 \
  --output ./output --osb-enable --osb-font-dir "fonts/Noto Sans SC" --osb-hf-token <...>

# Cleaning-only mode (no translation)
python main.py --input <image_path> --cleaning-only

# Upscaling-only mode (no translation)
python main.py --input <image_path> --upscaling-only --image-upscale-mode final --image-upscale-factor 2.0

# OpenAI-Compatible provider behind Cloudflare, with the bypass layer on
python main.py --input <image_path> \
  --provider OpenAI-Compatible --openai-compatible-url https://example.com/v1 \
  --openai-compatible-api-key <...> \
  --cf-bypass --cf-bypass-mode auto --cf-bypass-timeout 90

# Same, but every request runs inside the stealth browser, fully rendered
python main.py --input <image_path> \
  --provider OpenAI-Compatible --openai-compatible-url https://example.com/v1 \
  --cf-bypass --cf-bypass-mode stealth --no-cf-bypass-headless

# Full options
python main.py --help
```

## Cloudflare bypass flags

| Flag | Default | Description |
| --- | --- | --- |
| `--cf-bypass` | off | Route LLM requests through the Cloudflare bypass layer (TLS fingerprint impersonation, persistent `cf_clearance` cookies, session/IP rotation, stealth-browser fallback). Off = plain requests, zero overhead. |
| `--cf-bypass-mode` | `auto` | `auto` (layered escalation, recommended), `curl_cffi` (TLS impersonation only, never launches a browser), `stealth` (every request through the live Camoufox browser). |
| `--cf-bypass-headless` / `--no-cf-bypass-headless` | on | Stealth browser headless. `--no-...` renders fully (virtual display on Linux, visible window on desktops) for GPU-heavy checks and manual CAPTCHA solving. |
| `--cf-bypass-timeout` | `90` | Seconds the stealth browser waits for a challenge to clear per solve attempt (15-600). |
| `--cf-bypass-proxies` | empty | Comma-separated proxy URLs (`http://`, `https://`, `socks5://`; credentials allowed) rotated across sessions when an endpoint blocks an IP. |

See [CONFIGURATION.md](CONFIGURATION.md#cloudflare-bypass) for details.
