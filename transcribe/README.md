# 音视频转写 CLI（`qwen-transcribe`）

基于 `mlx-qwen3-asr` 的轻量本地转写入口，默认只输出单个干净的 Markdown 文件（`.md`），按需支持带时间轴的字幕与 JSON、说话人分离、MOSS 后端以及按字数动态分批 + 差量校订（默认 Antigravity `agy` / Codex / Claude Code / OpenAI 兼容 API）。

## 快速使用

通过根目录 `./install.sh transcribe` 安装后，直接使用 `qwen-transcribe` 命令（也可直接运行 `python3 transcribe/qwen_transcribe.py`）。

默认使用 `moona3k/mlx-qwen3-asr-1.7b-8bit`（与语音输入 App 共用同一 8-bit 轻量模型，可通过 `--model` 覆盖），并自动共用 `~/.config/qwen-dictation/` 下的全局热词表与替换规则：

```bash
# 默认只生成单个干净的 Markdown 文件（<文件名>.md，顶部含 # <标题>，无多余副产品；默认输出到素材旁的 transcripts/）
qwen-transcribe ~/Downloads/recording.mp3 \
  --language Chinese --context "术语1 术语2"

# 需要字幕与时间轴时，显式加上 --timestamps，同时生成 TXT / SRT / VTT / TSV / JSON
qwen-transcribe ~/Downloads/recording.mp3 --timestamps

# 忽略全局热词表 / 跳过全局替换规则（保留原始模型文本）
qwen-transcribe ~/Downloads/recording.mp3 --no-global-hotwords --no-replacements

# 关闭 Silero VAD 人声切分，改用 mlx-qwen3-asr 默认切分做对比
qwen-transcribe ~/Downloads/recording.mp3 --no-vad

# 强制本地独立加载模型运行，跳过正在运行的语音输入共享服务
qwen-transcribe ~/Downloads/recording.mp3 --local
```

- **默认单文件 `.md` 输出**：未传入 `--timestamps` 且未使用 `--backend moss` 时，输出目录中仅生成 1 个 `<stem>.md`（不生成 `.txt` / `.json` / `.srt` / `.vtt` / `.tsv` 等多余文件，也不包含时间戳），顶部自动写入 `# <标题>`，正文忠实保留原转写文字，便于直接归档到 Obsidian / Notion 或直接喂给大模型。
- **复用语音输入已加载模型**：当 `QwenDictation.app` 正在运行时，它会在本机回环地址 `127.0.0.1`（默认端口 `18321`，并在 `~/.cache/qwen-dictation/server.json` 记录当前端口）开放轻量 HTTP 转写接口。`qwen-transcribe` 默认会自动探测该服务并直接复用已加载的 1.7B 8-bit 权重，不重复占用第二份内存；若语音输入未启动、模型不一致、需要本地说话人分离或切换为 `--backend moss`，会自动无缝回退到本地独立运行。传入 `--local` 可显式强制本地独立运行，传入 `--server-url` 可指定本地服务地址。

- **Silero VAD 人声切分与跨段上下文**：默认启用本地 CPU 版 Silero VAD（轻量 ONNX Runtime，首次运行自动缓存约 2 MB 的官方 `silero_vad.onnx` 到 `~/.cache/qwen-dictation/`），先跳过纯静音与非人声背景音，在自然停顿处把人声聚合成约 20–35 秒的片段，并把上一段末尾的 1–2 句作为滚动前文附到热词表后传入下一段，减少切分边界错字和静音幻觉；JSON / SRT / VTT / TSV 时间戳全部自动对齐回原始媒体时间轴。若本机未装 `onnxruntime` 或离线无法首次获取模型，会自动打印警告并回退到默认切分；传入 `--no-vad` 可显式关闭。
- **热词合并**：每次转写会自动读取 `hotwords.txt`，并与命令行 `--context` 去重合并后同时传入语音识别和校订流程；传入 `--no-global-hotwords` 可忽略全局热词表。
- **自动替换（保护标题）**：转写及校订完成后会自动对正文和字幕（`.md` 正文 / `.txt` / `.srt` / `.vtt` / `.tsv`）套用 `replacements.txt` 中的替换规则，自动保护 `.md` 顶部 `# <标题>` 不被误改，`.json` 保持模型原始数据不动；传入 `--no-replacements` 可跳过替换。
- 已有原始结果会自动跳过；需要重新转写时加 `--force`。首次使用时间轴功能会自动下载 `Qwen3-ForcedAligner` 模型。

## 直接转写网页链接（YouTube 等）

安装可选依赖 `yt-dlp`（`brew install yt-dlp` 或 `uv tool install yt-dlp`）后，可直接向 `qwen-transcribe` 传入 YouTube、B 站等网页链接，也支持与本地文件路径混传：

```bash
# 后台静默仅拉取纯音轨，默认跳过时间轴对齐并只保留单个 .md 到 ~/Downloads/transcripts/，转写完成后自动删除临时音频
qwen-transcribe "https://www.youtube.com/watch?v=..." --polish api

# 如需同时生成字幕（SRT / VTT / JSON / TSV）、保留纯音频或自定义输出目录
qwen-transcribe "https://www.youtube.com/watch?v=..." --timestamps --keep-audio --output-dir ~/Notes/transcripts

# 如遇需要登录或平台限流的视频，可静默借用本机浏览器已有的登录态
qwen-transcribe "https://www.youtube.com/watch?v=..." --cookies-from-browser chrome
```

- **静默且只拉纯音轨**：底层以 `--no-playlist -f bestaudio/best` 调用 `yt-dlp`，直接获取视频平台独立存储的纯音频流，不打开浏览器、不播放声音，且避免误下载整张播放列表。
- **默认只留 `.md` 且更省时**：与本地文件一致，转写网页链接默认只生成单个干净的 Markdown 文件 `.md`（跳过时间轴对齐）；如需完整字幕与 JSON，传入 `--timestamps` 即可。
- **默认清理与命名**：输出文件以 `视频标题 [视频ID].md` 命名（自动控制字节长度防止 macOS 文件名超长，文件顶部自动写入 `# 视频标题`）；默认下载到临时目录并在转写后自动清理，传入 `--keep-audio` 则将纯音频一并保存在输出目录。
- **复用已有转写**：重复传入同一 YouTube 链接且未加 `--force` / `--keep-audio` 时，若输出目录已有对应 `.md`（或 `--timestamps` 模式下已有 `.txt` + `.srt`），会直接跳过下载并沿用原稿（方便后续补跑校订）。
- **与语音输入共存**：默认自动复用正在运行的 `QwenDictation.app` 共享模型，且后台切片优先级低于实时语音输入，按 `Fn` 说话可随时插队；如需彻底独立加载模型，可加 `--local`。

## 说话人分离

```bash
qwen-transcribe ~/Downloads/recording.mp3 \
  --diarize --num-speakers 2
```

该选项调用 `mlx-qwen3-asr` 的 pyannote 路径，需要另装 `mlx-qwen3-asr[diarize]` 并配置 Hugging Face 访问令牌；可运行 `mlx-qwen3-asr --doctor` 检查环境。

## 转录校订（默认本机 Antigravity `agy` / 支持转写后弹窗选择 / 可选 Codex、Claude Code 或 API）

默认校订后端为本机 Antigravity CLI（`agy`，默认模型 `gemini-4-neon-medium`，支持 `--agy-model` 或环境变量 `QWEN_TRANSCRIBE_AGY_MODEL` 覆盖）。未显式传入 `--polish` / `--no-polish` 且处于本机 macOS 桌面交互环境时，每次转写落盘后会弹出 15 秒超时原生选项框（「Antigravity（默认）」「Codex」「保留原稿」），超时自动执行 Antigravity；若所选工具额度不足、未登录或运行失败，跳过无效重试并弹窗询问是否切换到另一可用后端（15 秒超时默认保留原稿）。显式传参或处于 SSH / CI / 非交互环境时自动跳过弹窗静默执行；任何失败或取消均完整保留原始转写稿：

```bash
# 方式 1：默认模式（macOS 桌面环境弹窗选择，15 秒默认走 Antigravity；非交互环境直接走 agy）
qwen-transcribe ~/Downloads/recording.mp3 --language Chinese

# 显式指定 Antigravity (agy) 及自定义模型，跳过弹窗静默执行
qwen-transcribe ~/Downloads/recording.mp3 --polish agy --agy-model gemini-4-neon-medium

# 方式 2：显式使用本机 Codex 或 Claude Code，或关闭校订
qwen-transcribe ~/Downloads/recording.mp3 --polish codex
qwen-transcribe ~/Downloads/recording.mp3 --polish claude
qwen-transcribe ~/Downloads/recording.mp3 --no-polish

# 方式 3：直连 OpenAI 兼容 API（支持 Gemini AI Studio / DeepSeek / OpenAI / 本地模型）
qwen-transcribe ~/Downloads/recording.mp3 \
  --language Chinese --polish api \
  --api-base-url "https://generativelanguage.googleapis.com/v1beta/openai" \
  --api-key "$LLM_API_KEY" \
  --api-model "gemini-2.5-flash-lite"

# 自定义每批字符数预算与跨批只读前文条数（默认 8000 字 / 3 条；也兼容 --polish-batch-size 按条数分批）
qwen-transcribe ~/Downloads/recording.mp3 --polish-max-chars 6000 --polish-overlap 3

# 带时间轴模式同样支持校订（直接输出校订后的 .srt / .txt）
qwen-transcribe ~/Downloads/recording.mp3 --timestamps --polish api
```

API 配置按 **命令行参数 > 环境变量 > 共享配置文件** 的优先级读取：
- 环境变量：`LLM_API_BASE_URL`（兼容 `OPENAI_BASE_URL`）、`LLM_API_KEY`（兼容 `OPENAI_API_KEY`）、`LLM_MODEL`（兼容 `OPENAI_MODEL`）、`LLM_TIMEOUT`
- 配置文件：`~/.config/qwen-dictation/llm.json`（模板见 `config/llm.example.json`）

校订特性说明：
- **按字数动态分批（默认 8000 字）**：`codex` / `claude` / `api` 三种模式统一按字符数预算动态打包（`--polish-max-chars`，默认 `8000`；单条超预算时单独成批不截断），显著减少长音频反复冷启动会话开销；显式传入 `--polish-batch-size` 仍保持兼容生效；
- **差量校订省 token**：模型仅需在 `corrections` 数组中返回实际被修改的条目（无需修改时允许返回 `{"corrections": []}`），未修改条目由程序原样保留；程序侧严格校验编号范围、去重、非空与 MOSS 说话人标签，拦截异常响应并自动重试；
- **并发与跨批一致**：API 模式默认 4 路并发（`--polish-workers` 可调），每批自动附带上一批末尾 3 条只读前文（`--polish-overlap` 可调）以保持人名与术语跨批一致；
- **断点续传与重试**：每完成一批立即写入 `.polish-cache.json`（指纹纳入分批参数），遇到限流或网络抖动自动重试；若中途失败，再次运行会直接从失败批次继续，全部完成后自动清理缓存，确保输出目录不残留临时文件；
- **多行字幕与单文件整洁**：带 `--timestamps` 时保留 SRT 多行换行结构且不改动编号与时间戳；默认单文件模式直接写回同一个 `.md` 并保护顶部 `# <标题>`。

## 可选 MOSS 后端

如需对比 MOSS 与 Qwen 的识别与说话人分离效果，可另装 [mlx-MOSS-Transcribe-Diarize](https://github.com/vanch007/mlx-MOSS-Transcribe-Diarize)（提供 `mtd-subtitle` 命令），并通过 `--backend moss` 调用（默认 8-bit 模型，输出到 `transcripts/<文件名>.moss/`）：

```bash
qwen-transcribe ~/Downloads/recording.mp3 \
  --backend moss --context "术语1 术语2"
```
