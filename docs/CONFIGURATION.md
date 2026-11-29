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

### Cloudflare Bypass

Many third-party OpenAI-Compatible providers and reverse proxies put Cloudflare (WAF, Turnstile, CAPTCHA) in front of their endpoint. Plain HTTP clients are then detected as bots and blocked (HTTP 403/503 challenge pages, 522/524 errors). The optional **Cloudflare Bypass** layer routes every LLM request through browser-impersonating transports instead:

- **On/Off toggle:** enable or disable at any time in *Config → Translation → Cloudflare Bypass* (web UI), with `--cf-bypass` (CLI), or via the `cf_bypass_enabled` key in `config.json`. When off, requests use the standard HTTP client with zero added overhead.
- **Multi-layer strategy:**
  - *TLS fingerprint impersonation* via [curl_cffi](https://github.com/lexiforest/curl_cffi) - the client replays a real Chrome/Firefox TLS fingerprint (JA3/JA4) with a matching User-Agent. The bypass layer owns the User-Agent: per-request UA headers (e.g. a provider asking clients to identify themselves) are dropped so the UA, fingerprint and clearance cookie stay bound to one identity.
  - *Cookie & header management* - `cf_clearance` / `__cf_bm` cookies are captured (host-domain matched, so Turnstile iframe cookies are never replayed to the API host), stored on disk (`~/MangaTranslator/cf_bypass_state.json`) and reused across runs; the User-Agent stays consistent within a session.
  - *WAF/CAPTCHA/IP-block handling* - randomized backoff, session rotation (new fingerprint + next proxy from `cf_bypass_proxies`; a trimmed proxy list wraps instead of erroring), a one-shot last-chance stealth solve on the final retry, and escalating cooldowns when an endpoint stays blocked (no request spamming).
- **Stealth mode (Camoufox):** in `auto` mode, challenges that survive the cheap layers are solved with a [Camoufox](https://github.com/daijro/camoufox) stealth browser (`humanize=True`, consistent OS/browser fingerprint, one profile per session). The harvested clearance cookie is grafted back onto the fast transport; proxy credentials embedded in the URL are passed correctly. As a last resort the request itself runs inside the live browser page via `fetch()` (authenticated GETs included), and a successful in-browser fetch grafts its clearance back so later requests return to the fast transports. Install it with:

  ```bash
  pip install ".[stealth]"
  python -m camoufox fetch
  ```

  With `--no-cf-bypass-headless` the browser renders fully (virtual display on Linux, visible window on desktops), which some challenges - and manual CAPTCHA solving - require.

**Bypass modes:** `auto` (layered escalation, recommended) · `curl_cffi` (TLS impersonation only, never launches a browser) · `stealth` (every request runs inside the stealth browser; slowest but toughest).

**Config keys** (`config.json`, all under the flat root): `cf_bypass_enabled`, `cf_bypass_mode`, `cf_bypass_headless`, `cf_bypass_timeout`, `cf_bypass_proxies`. The layer applies to all providers' endpoints, not just OpenAI-Compatible.

**CLI example:**

```bash
manga-translator --provider "OpenAI-Compatible" \
  --openai-compatible-url "https://example.com/v1" \
  --openai-compatible-api-key "sk-..." \
  --cf-bypass --cf-bypass-mode auto
```

### SSE Streaming (HTTP 524 fix)

Cloudflare-fronted OpenAI-Compatible providers (and similar reverse proxies) close the connection with **HTTP 524 "A timeout occurred"** when the origin stays silent longer than the proxy's idle window (~100 seconds). A whole-page manga translation easily generates for that long, so a non-streaming request gets cut mid-generation and the tokens are billed but never returned.

SSE streaming is the fix Cloudflare itself recommends, and it is **on by default** for the OpenAI-Compatible provider:

- Requests are sent with `"stream": true`; tokens flow back as they are generated, so bytes keep moving through the proxy and the idle timeout is never hit (a multi-minute generation streams through untouched).
- The stream is reassembled transparently into a normal `chat.completion` body (`utils/sse_stream.py`), so parsing, retries and the Cloudflare bypass layer all work unchanged on both streaming and non-streaming replies.
- Transient failures are retried with backoff: **408** (request timeout) and the Cloudflare origin range **520/521/522/523/524/525/526** join the retryable statuses in both HTTP paths (`utils/endpoints/_http.py` and `utils/cf_bypass/detector.py`).
- Endpoints that ignore `stream` (answering buffered JSON) are supported as-is, and endpoints that reject it with a 400 are retried once without streaming automatically.

**Config keys:** `openai_compatible_streaming` (`true` by default) in `config.json`, or `--openai-compatible-streaming / --no-openai-compatible-streaming` on the CLI. Other providers are untouched.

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

## OSB Text Setup (Optional)

To use the OSB (outside speech bubble) text pipeline, create a Hugging Face token with read access to gated repositories:

1. Sign in to [Hugging Face](https://huggingface.co/)
2. Accept the terms on:
   - [AnimeText_yolo](https://huggingface.co/deepghs/AnimeText_yolo)
   - [FLUX.1 Kontext (dev)](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) (optional, if using FLUX.1 Kontext via Nunchaku backend)
   - [SAM 3](https://huggingface.co/facebook/sam3) (optional, if using SAM 3)
3. In Hugging Face Settings, create an access token with "Read access to contents of public gated repos"
4. Add the token to MangaTranslator:
   - Web UI: Set `hf_token` in Config and click Save Config
   - CLI: Pass `--osb-hf-token <...>`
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
