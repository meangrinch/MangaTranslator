<p align="center">
  <a href="../../../README.md">English</a> |
  <a href="../zh/README.md">简体中文</a> |
  <a href="../ko/README.md">한국어</a> |
  <a href="README.md">日本語</a>
</p>

<h1 align="center">
  <img src="../../../assets/icon.png" width="128" alt="MangaTranslator Logo" /><br/>
  MangaTranslator
</h1>

<p align="center">
  <img src="https://img.shields.io/github/v/release/meangrinch/MangaTranslator?label=Release&labelColor=181717&color=0877d2" />
  <img src="https://img.shields.io/github/downloads/meangrinch/MangaTranslator/total?label=Downloads&labelColor=181717&color=0877d2" />
  <img src="https://img.shields.io/github/license/meangrinch/MangaTranslator?labelColor=181717&color=2ea44f" />
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white&labelColor=181717" />
</p>

<div align="center">
MLモデルを活用してマンガ、Webtoon（Manhwa）、中国漫画（Manhua）、アメコミなどをワンクリックで翻訳するアプリです。吹き出し内外の両方のテキストを対象とし、拡散モデルによるインペインティングで背景の作画を復元、LLMとカスタムフォントを用いて60以上の言語へ組版・翻訳します。
</div>

<br/>

<p align="center">
  <img src="../../images/example_original.jpg" width="400" alt="オリジナル" />
  <img src="../../images/example_translation.jpg" width="400" alt="翻訳後（ワンクリック）" />
  <br/>
  <sub>オリジナル → 翻訳後（ワンクリック）</sub>
</p>

---

## クイックスタート

### 1. ダウンロード

- **ポータブルパッケージ（推奨）：** [Releases](https://github.com/meangrinch/MangaTranslator/releases/tag/portable) からポータブルビルドをダウンロードします。
  - Windows：事前準備は不要です。
  - Linux / macOS：Python 3.11以上およびGitが必要です。
- **ソースからインストール：**
  ```bash
  git clone https://github.com/meangrinch/MangaTranslator.git
  cd MangaTranslator
  python -m venv venv
  .\venv\Scripts\activate # または source venv/bin/activate (Linux/macOS)
  pip install torch==2.14.1+cu130 torchvision==0.29.1+cu130 --extra-index-url https://download.pytorch.org/whl/cu130 # または pip install torch==2.14.1 torchvision==0.29.1 (macOS)
  pip install -r requirements.txt
  ```

*詳細については [インストール](INSTALLATION.md) を参照してください。*

### 2. 設定

- **プロバイダー：** Web UIの Config → Translation 画面でLLMプロバイダー（Google、OpenAI、Anthropic、DeepSeekなど）を選択してAPIキーを入力するか、ローカルのOpenAI互換エンドポイント（llama.cppなど）を使用します。「Save Config」をクリックするとAPIキーや設定がセッションを越えて保持されます。
- **吹き出し外テキスト（任意）：** Config → OSB Text 画面で [deepghs/AnimeText_yolo](https://huggingface.co/deepghs/AnimeText_yolo) へのアクセス権を持つHugging Faceトークンを設定します。
- **環境変数：** Web UIとCLIの両方で利用できるよう、環境変数（`GEMINI_API_KEY`、`HF_TOKEN` など）に認証情報を設定することも可能です。

*詳細については [設定](CONFIGURATION.md) を参照してください。*

### 3. 翻訳

- **Web UI：** Translator/Batchタブに画像をアップロードし、「Translate」をクリックします。
- **CLI：**
  ```bash
  python main.py --input "path/to/page.jpg" --input-language "Japanese" --output-language "English" --font-dir "fonts/Komika Hand" --provider Google --google-api-key <...> --osb-enable --osb-font-dir "fonts/Comicka" --osb-hf-token <...>
  ```

*その他の使用例については [CLI](CLI.md) を参照してください。*

> [!TIP]
> Web UIの Config → Other 画面で `Cleaning-only Mode` を有効にするか、CLIで `--cleaning-only` を指定することで、翻訳を行わずにテキストの消去のみを行うことができます（手動写植・編集用など）。

---

## 主な機能

- **自動化**：ワンクリック翻訳、手動操作は不要
- **インターフェース**：Web UI (Gradio) および CLI
- **処理**：フォルダ構造を保持した単一画像、フォルダ、ZIP/CBZアーカイブのバッチ処理
- **検出**：吹き出しおよび吹き出し外テキストの検出（YOLO、SAM 2.1/3）
- **消去**：吹き出し内および背景テキストのインペインティング消去（Fibo 2.0、FLUX.3 Image Klein、Qwen-Image 2.1、FLUX.2 Klein、FLUX.1 Kontext、LaMa、またはOpenCV）
- **翻訳**：60以上の言語に対応したOCRと翻訳（クラウドAPIまたはローカルLLM）
- **描画**：文字揃え、自動改行、カスタムフォントパックに対応したカスタムテキストレンダリング
- **アップスケーリング**：テキスト領域およびページ全体のイラストの高解像度化（2x-AnimeSharpV4）
- **設定**：多様なページレイアウトに対応し、出力品質を微調整できる柔軟な設定項目

---

## ドキュメント

- [ハードウェア要件](HARDWARE_REQUIREMENTS.md)
- [インストール](INSTALLATION.md)
- [設定](CONFIGURATION.md)
- [CLI](CLI.md)
- [フォント](FONTS.md)
- [トラブルシューティング](TROUBLESHOOTING.md)

---

## プロジェクトの支援

MangaTranslatorはオープンソースで無料です。作業時間の短縮や読書体験の向上に役立ちましたら、ぜひ開発の支援をご検討ください！

<p align="center">
  <a href="https://ko-fi.com/grinnch" target="_blank">
    <img src="https://storage.ko-fi.com/cdn/kofi2.png?v=3" alt="Support on Ko-fi" height="38"/>
  </a>
</p>

---

## ライセンスとクレジット

- ライセンス：Apache-2.0（[LICENSE](../../../LICENSE) を参照）
- 作者：[grinnch](https://github.com/meangrinch)

<details>
<summary><b>MLモデルと関連ライブラリ</b></summary>

- YOLOv8m Speech Bubble Detector: [kitsumed](https://huggingface.co/kitsumed/yolov8m_seg-speech-bubble)
- Manga109 Speech Bubble Detector: [huyvux3005](https://huggingface.co/huyvux3005/manga109-segmentation-bubble)
- Manga109 YOLO: [deepghs](https://huggingface.co/deepghs/manga109_yolo)
- AnimeText YOLO: [deepghs](https://huggingface.co/deepghs/AnimeText_yolo)
- Comic Text and Bubble Detector RT-DETR-v2: [ogkalu](https://huggingface.co/ogkalu/comic-text-and-bubble-detector)
- SAM 2.1: [Meta AI](https://huggingface.co/facebook/sam2.1-hiera-large)
- SAM 3: [Meta AI](https://huggingface.co/facebook/sam3)
- Baberu OCR: [genshiai-daichi](https://huggingface.co/genshiai-daichi/baberu-ocr)
- Hayai OCR v2.5 Nova: [JustANormalTinkerer](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.5-nova)
- Manga OCR: [kha-white](https://github.com/kha-white/manga-ocr)
- PaddleOCR-VL-1.6: [PaddlePaddle](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6)
- Koharu Text SAM-TS-L: [mayocream](https://huggingface.co/mayocream/koharu-text-sam-ts-l)
- LaMa Manga: [mayocream](https://huggingface.co/mayocream/lama-manga)
- FLUX.1 Kontext: [Black Forest Labs](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev)
- FLUX.2 Klein 4B: [Black Forest Labs](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
- FLUX.2 Klein 9B: [Black Forest Labs](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B)
- FLUX.3 Image Klein: [Black Forest Labs](https://huggingface.co/black-forest-labs/flux-3-image-klein)
- Fibo 2.0 Edit Turbo: [Bria AI](https://huggingface.co/briaai/Fibo-2.0-edit-turbo)
- Qwen-Image-2.1-Turbo: [Qwen](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo)
- Qwen-Image-2.1 Texture-Fix VAE: [madebyollin](https://huggingface.co/madebyollin/texture-fix-vae-for-qwen-image-2.1)
- 2x-AnimeSharpV4: [Kim2091](https://huggingface.co/Kim2091/2x-AnimeSharpV4)
- Nunchaku: [Nunchaku AI](https://github.com/nunchaku-ai/nunchaku)
- SDNQ Quants: [Disty0](https://huggingface.co/Disty0), [OzzyGT](https://huggingface.co/OzzyGT), [SamuelTallet](https://huggingface.co/SamuelTallet)
- stable-diffusion.cpp: [leejet](https://github.com/leejet/stable-diffusion.cpp)
- Unsloth Quants: [Unsloth](https://huggingface.co/unsloth)
- INT8 ConvRot Weights: [Comfy-Org](https://huggingface.co/Comfy-Org), [ml-resources](https://huggingface.co/ml-resources)

</details>
