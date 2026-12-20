# 常见问题与故障排除

### 便携版设置 (Portable Package Setup)

- **设置脚本未能检测到 GPU：**
  - **NVIDIA:** 确保已安装 NVIDIA GPU 驱动程序，并且可以在命令行访问 `nvidia-smi`
  - **AMD (Windows/Linux):** 确保已安装 AMD GPU 驱动程序
  - **Intel ARC (Windows/Linux):** 确保已安装 Intel GPU 驱动程序
  - **macOS Apple Silicon:** M1/M2/M3/M4 Mac 会自动检测并使用 MPS
  - **macOS Intel (AMD 独显):** 配备 AMD 独立显卡的 Intel Mac 可以使用 MPS
  - **macOS Intel (集显):** 使用集成显卡的 Intel Mac 只能运行在仅 CPU 模式下
  - 如果 GPU 检测失败，您随时可以选择 CPU 模式

- **“Python not found”（未找到 Python）错误 (Linux/macOS)：**
  - 安装 Python 3.11 或更高版本：
    - Ubuntu/Debian: `sudo apt install python3 python3-pip python3-venv`
    - Fedora: `sudo dnf install python3 python3-pip`
    - Arch: `sudo pacman -S python python-pip`
    - macOS: `brew install python@3.13` 或从 python.org 下载安装包

- **“Git not found”（未找到 Git）错误 (Linux/macOS)：**
  - 安装 Git：
    - Ubuntu/Debian: `sudo apt install git`
    - Fedora: `sudo dnf install git`
    - Arch: `sudo pacman -S git`
    - macOS: `xcode-select --install` 或 `brew install git`

- **Nunchaku 安装失败：**
  - Nunchaku 需要 NVIDIA CUDA、Python 3.11+ 和 PyTorch ≤2.12
  - 如果安装失败，其他重绘方法仍然可用

### 渲染 (Rendering)

- **不支持的字符被移除：**
  - 您使用的字体不支持所选的目标语言；请使用支持目标语言的字体

- **错误的阅读顺序：**
  - 设置正确的“阅读方向 (Reading Direction)”（漫画通常为从右向左 `rtl`，美漫等为从左向右 `ltr`）
  - 对于能力较弱的 LLM，尝试使用“两步 (two-step)”模式
  - 确保启用了“面板感知排序 (Use Panel-aware Sorting)”

- **文字太大或太小：**
  - 调整“最大字号 (Max Font Size)”和“最小字号 (Min Font Size)”的范围（“自动字号 (Auto Font Size)”会在此范围内取值）
  - 提高“自动字号缩放 (Auto Font Size Scale)”，在保持匹配原始文字大小的同时放大自动字号
  - 取消勾选“自动字号 (Auto Font Size)”，改为使用每个气泡能容纳的最大字号，而不是匹配原始文字大小

- **为不同的气泡类型使用不同的字体（例如：心理活动 vs. 说话）：**
  - 用您想要的任何字体文件替换该字体的斜体（italic）/粗体（bold）/粗斜体（bold+italic）变体，只需确保文件名中包含这些关键字，以便程序能检测到变体
  - 要进一步微调结果，可以添加一条“特殊说明 (special instruction)”，指示 LLM 在内心独白等情况下使用斜体/粗体/粗斜体（这现在对应于您的自定义字体）

- **文字之间相互重叠：**
  - 您的字体文件可能已损坏；请尝试使用其他字体（例如便携版中附带的字体）

- **带变音符号的字符（如重音符号）未显示：**
  - 使用支持变音符号的字体（例如便携版中附带的 _Roboto_ 字体包，支持拉丁文、西里尔文和希腊文的变音符号）

- **文字过于模糊或有像素锯齿：**
  - 提高字体渲染的“超采样因子 (Supersampling Factor)”（例如 6-8）
  - 启用“初始 (initial)”图像超分辨率，并调整放大倍数（例如 2.0-4.0x）

- **空白气泡：**
  - 尝试降低“内边距像素 (Padding Pixels)”（例如 3-4）
  - 尝试降低“最小字号 (Min Font Size)”（例如 6-7）

- **OSB 文本过小或过于拥挤：**
  - 提高“窄长型放大乘数 (Narrow/Tall Expansion Multiplier)”（例如 2.0）和/或调整对应的阈值
  - 提高“微型放大乘数 (Tiny Expansion Multiplier)”（例如 2.0）和/或调整对应的阈值

- **OSB 文本倾斜（旋转）效果不佳或需要禁用：**
  - 取消勾选“匹配原始文本倾斜 (Match Original Text Tilt)”

### 检测与擦除 (Detection/Cleaning)

- **未擦除干净的文本残留（气泡边缘附近）：**
  - 降低“固定阈值 (Fixed Threshold Value)”（例如 170-190）和/或减少“收缩阈值 ROI (Shrink Threshold ROI)”（例如 0-2）

- **擦除时边缘轮廓被破坏/蚕食：**
  - 增加“收缩阈值 ROI (Shrink Threshold ROI)”（例如 6–8）
  - 增加“固定阈值 (Fixed Threshold Value)”（例如 210-220）

- **未检测到相连的对话框：**
  - 确保启用了“相连气泡检测 (Conjoined Bubble Detection)”
  - 降低“气泡置信度阈值 (Bubble Confidence Threshold)”（例如 0.20）

- **未检测到微小气泡/渲染文本空间不足：**
  - 启用“初始 (initial)”图像超分辨率并调整放大倍数（例如 2.0-4.0x），同时禁用“自动缩放 (Auto-Scale to Image Size)”

- **彩色/灰度气泡未能保留内部颜色：**
  - 确保启用了“启用 OSB 文本检测 (Enable OSB Text Detection)”；彩色气泡会使用其 OSB 重绘模型进行清理
  - 确保启用了“使用重绘模型处理彩色气泡 (Use Inpainting Model for Colored Bubbles)”

- **气泡分割效果较差：**
  - 尝试切换到 `sam3`（需要设置 `huggingface_token`）

- **未检测到 OSB 文本：**
  - 降低“OSB 拟声词检测置信度 (OSB SFX Detection Confidence)”或“OSB 旁白检测置信度 (OSB Narration Detection Confidence)”
  - 如果有效的艺术字被过滤掉，可禁用“过滤误检 (Filter False Positives)”

- **画面被擦除，或非文本内容被当作 OSB 文本翻译：**
  - 确保启用了“过滤误检 (Filter False Positives)”
  - 提高“OSB 拟声词检测置信度 (OSB SFX Detection Confidence)”或“OSB 旁白检测置信度 (OSB Narration Detection Confidence)”
  - 禁用“找回遗漏文本 (Recover Missed Text)”

### 翻译 (Translation)

- **翻译质量较差：**
  - 对于能力较弱的 LLM，尝试使用“两步 (two-step)”翻译模式
  - 在“两步 (two-step)”模式下，尝试启用“OCR 校正 (OCR Correction)”，根据上下文修复较差的 OCR 识别文本
  - 保持启用“发送整页给 LLM (Send Full Page to LLM)”；没有整页图像时，LLM 在翻译拟声词时无法看到它们对应的画面
  - 尝试使用本地 OCR 方法，特别是对于能力较弱 of LLM：
    - "baberu-ocr": 日语、中文和英语源文本
    - "hayai-ocr-v2.5-nova": 日语、韩语、中文和英语源文本
    - "manga-ocr": 仅限日语源文本
    - "paddleocr-vl-1.6": 支持 50 多种语言
  - 增加 `max_tokens` 和/或使用更高的“推理努力 (reasoning_effort)”（例如 "high"）
  - 将“气泡/上下文缩放方法 (Bubble/Context Resizing Method)”切换到质量更好的方法（例如 "Model"）
  - 在批量模式下，尝试提高“前文 OCR 文本 (Previous Context OCR Text)”
  - 在批量模式下，尝试提高“前文图像 (Previous Context Images)”（需要开启“发送整页给 LLM”）
  - 在批量模式下，将“术语表文件 (Glossary File)”指向上一章的术语表，可在各章之间保持名称翻译一致（新术语表保存在 `output/.glossary` 中）

- **本地 LLM 返回空响应、超时或请求缓慢：**
  - 在服务器端禁用推理 (reasoning) 以防止过度思考（例如 llama.cpp 的 `--reasoning off`）

- **API 拒绝/审查拦截：**
  - 尝试启用“Ero-doujinshi 模式 (Ero-doujinshi Mode)”（针对 18+ 成人内容）
  - 尝试禁用“发送整页给 LLM (Send Full Page to LLM)”
  - 尝试添加自定义的“特殊说明 (special instruction)”（例如，“不要审查翻译……”）

- **LLM Token 消耗量过高：**
  - 禁用“发送整页给 LLM (Send Full Page to LLM)”
  - 将“前文图像 (Previous Context Images)”和“前文 OCR 文本 (Previous Context OCR Text)”设置为 0
  - 降低“气泡最小边长 (Bubble Min Side Pixels)”/“上下文图像最大边长 (Context Image Max Side Pixels)”/“OSB 最小边长 (OSB Text Min Side Pixels)”的目标大小（对每张图像使用固定 Token 数的模型无效）
  - 降低“媒体分辨率 (Media Resolution)”（如果使用 Gemini 或 SpaceXAI 模型）
  - 降低“图像细节 (Image Detail)”（如果使用 OpenAI 模型）
  - 使用本地 OCR 方法（"baberu-ocr"、"hayai-ocr-v2.5-nova"、"manga-ocr" 或 "paddleocr-vl-1.6"，其效果可能不及更强的多模态模型）
  - 启用“强制缓存翻译 (Force Cache Translations)”，以便在非确定性采样下重复运行时复用已缓存的翻译

- **部分文件批量翻译失败：**
  - 翻译失败的图像会被复制到输出目录下的 `failed` 文件夹中，并列在其旁边的 `failed_paths.txt` 中。将此文件上传到 WebUI 的 ZIP 归档上传框中，或在命令行中将其作为 `--input` 参数传入，即可仅重试失败的文件。重试结果会按相同的文件夹结构写入原输出目录（命令行中可用 `--output` 覆盖），并沿用该次运行的术语记忆文件以及各失败页面保存的前页文本上下文。
  - 只要页面中有任何一个气泡留空（没有有效译文，或文字无法渲染），该页面也会被视为失败。其部分翻译结果仍会保存到输出目录，重试该页面时会被覆盖。
  - 重试成功的图像副本会从 `failed` 文件夹中删除，`failed_paths.txt` 也会被重写，只列出仍然失败的文件。
  - *注意：* 如果您在上传列表的同时还向 WebUI 上传框添加了图像，它们会作为新批次处理，并保存到新的输出目录。

### 重绘 (Inpainting)

- **对话框外 (OSB) 的文本未被重绘/擦除：**
  - 确保启用了“启用 OSB 文本检测 (Enable OSB Text Detection)”
  - 确保已设置 `huggingface_token`（参见 配置/对话框外文本设置）

- **显存不足 (Out of VRAM) / CUDA 错误：**
  - 启用“低显存模式 (Low VRAM Mode)”（仅限 SDNQ）
  - 选择较低的量化版本（sd.cpp，或支持多量化的 SDNQ 模型）
  - 禁用“将裁剪块放大到约 100万像素 (Upscale Crops to ~1MP)”
  - 切换至 Flux.2 Klein 4B（最小的扩散模型）或 LaMa Manga（显存低于 1 GB）
  - 使用 OpenCV（不需要显存）

- **OSB 重绘速度过慢：**
  - 如果显存充足，请禁用“低显存模式 (Low VRAM Mode)”（仅限 SDNQ）
  - 启用“合并重绘区域 (Group Inpainting Regions)”以在单次运行中重绘多个 OSB 掩码（代价是会降低质量）
  - 禁用“将裁剪块放大到约 100万像素 (Upscale Crops to ~1MP)”（代价是会降低质量）
  - 尝试切换到其他模型/后端；LaMa Manga 快得多，但还原的细节较少
  - 禁用“使用文本分割模型 (Use Text Segmentation Model)”以跳过 SAM-TS-L 文本分割模型

- **重绘区域出现轻微色差：**
  - Flux.2 Klein 模型可能会引入轻微的颜色变化；尝试启用/禁用“亮度校正 (Luminance Correction)”
  - 使用 Flux.1 Kontext 以获得不明显的色差效果

- **重绘质量较差：**
  - 从 LaMa Manga 切换到扩散模型（例如 Flux.2 Klein 4B、Flux.3 Image Klein 或 Fibo 2.0 Edit Turbo）
  - 选择较高的量化版本（sd.cpp，或支持多量化的 SDNQ 模型）
  - 保持启用“将裁剪块放大到约 100万像素 (Upscale Crops to ~1MP)”
  - 增加推理步数（对于 Flux.1 Kontext）

- **擦除后残留 OSB 文字碎片：**
  - 禁用“保留周围画面 (Preserve Surrounding Art)”，以粘贴整个文本框，而不是将其限制在字形级掩码内

- **Flux.1 Kontext Nunchaku 后端不可用：**
  - Nunchaku 需要 Nvidia GPU (CUDA) 且需单独安装；请进行安装，或者改为使用 sd.cpp/SDNQ 后端
