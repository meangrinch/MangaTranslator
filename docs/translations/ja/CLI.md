# CLI

一括バッチ処理、スクリプト実行、ヘッドレス翻訳を行うには `python main.py` を実行します。

## 使用例

```bash
# 単一画像、日本語 -> 英語、Googleプロバイダー、LaMa Manga吹き出し外インペインティング、カスタム吹き出し外フォント
python main.py --input <image_path> \
  --font-dir "fonts/Komika Hand" --provider Google --google-api-key <...> \
  --osb-inpainting-method lama_manga \
  --osb-sfx-font-dir "fonts/Comicka" --osb-narration-font-dir "fonts/Comicka"

# 単一画像、API吹き出し外インペインティング
python main.py --input <image_path> \
  --font-dir "fonts/Komika Hand" --provider Google --google-api-key <...> \
  --osb-inpainting-method api --osb-api-provider Google \
  --osb-api-model gemini-nano-banana-3

# フォルダ一括バッチ処理、韓国語 -> 簡体字中国語、OpenAI互換プロバイダー (llama.cpp)、吹き出し外テキストパイプライン、カスタム吹き出し外フォント
python main.py --input <folder_path> --batch --font-dir "fonts/Noto Sans SC" \
  --input-language "Korean" --output-language "Chinese (Simplified)" \
  --provider OpenAI-Compatible --openai-compatible-url http://localhost:8080/v1 \
  --output ./output --osb-sfx-font-dir "fonts/Noto Sans SC" --osb-narration-font-dir "fonts/Noto Sans SC" --hf-token <...>

# 消去専用モード（翻訳なし）
python main.py --input <image_path> --cleaning-only

# アップスケーリング専用モード（翻訳なし）
python main.py --input <image_path> --upscaling-only --image-upscale-mode final --image-upscale-factor 2.0

# すべてのオプションを表示
python main.py --help
```
