# Transcribe_Diction_2_in_1

面向 Apple Silicon (macOS) 的本地语音工具集，基于 **Qwen3-ASR (MLX)**，在一个仓库里提供两个可**按需单独安装**的组件：

1. **音视频转写 CLI（`qwen-transcribe`）**：把本地音频/视频转成纯文本、JSON、SRT/VTT 字幕，默认启用本地 CPU **Silero VAD** 人声切分与跨段上下文接力，支持 Forced Aligner 词级时间轴、可选说话人分离、可选 MOSS 8-bit 后端以及可选大模型校订（Codex 或 OpenAI 兼容 API 并发校订）。
2. **系统级语音输入 App（`QwenDictation.app`）**：常驻 macOS 菜单栏，按 `Fn` 一键录音、再按结束并自动粘贴到当前光标处；支持闲置 30 分钟自动释放模型、可选系统级回声消除+降噪、`Fn+Shift` 划词加热词、自动从修改中学习纠错。

---

## 环境要求

- macOS 14+（Apple Silicon，M 系列芯片）
- [uv](https://docs.astral.sh/uv/)（`brew install uv`）
- `ffmpeg`（转写 mp3/mp4/m4a 等音视频需要：`brew install ffmpeg`）
- `yt-dlp`（可选；直接转写 YouTube 等网页链接需要：`brew install yt-dlp` 或 `uv tool install yt-dlp`）
- 安装语音输入 App 需 Xcode Command Line Tools（`xcode-select --install`，用于编译原生启动器）

---

## 安装（支持按需只装一个）

```bash
git clone https://github.com/Jamiedz999/Transcribe_Diction_2_in_1.git
cd Transcribe_Diction_2_in_1
./install.sh
```

运行后会弹出交互选项：
- `1`：只装**音视频转写**（安装 `qwen-transcribe` 命令，不创建 `.app`，不申请麦克风/辅助功能权限）
- `2`：只装**语音输入**（`~/Applications/QwenDictation.app`）
- `3`：两个都装

也可以直接传参数跳过提问：

```bash
./install.sh transcribe   # 只装音视频转写
./install.sh dictation    # 只装语音输入
./install.sh all          # 两个都装
```

---

## 日常使用

### 1. 语音输入（`QwenDictation.app`）

打开 `~/Applications/QwenDictation.app`（首次使用按系统提示开启「麦克风」「输入监控」「辅助功能」权限）：

- **录音 / 结束**：按一下 `Fn` 开始录音，再按一下结束并自动粘贴到输入框（如果当前不在输入框，则自动复制到剪贴板）。
- **划词加热词**：选中任意词语后按 `Fn + Shift`，直接加入热词表。
- **自动释放内存**：闲置 30 分钟自动卸载模型，下次按 `Fn` 或收到本地转写请求时自动重新加载。
- **本机共享识别服务（`127.0.0.1`）**：App 运行期间会自动开放一个仅限本机访问的轻量 HTTP 接口（默认端口 `18321`，可用 `QWEN_ASR_SERVER_PORT` 调整，或设置 `QWEN_ASR_SERVER_DISABLE=1` 关闭），让 `qwen-transcribe` 直接复用内存里已经加载好的模型，避免同时占两份显存；所有任务单线程串行排队，且实时语音输入优先于文件转写切片，互不干扰。
- **菜单栏开关**：可切换系统级「回声消除+降噪」与可选联网「大模型校对」、打开热词表与替换规则、复制上一次识别结果、查看日志。
- **可选大模型校对**：开启后（配置同音视频转写，读取 `~/.config/qwen-dictation/llm.json` 或 `LLM_API_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`），较长语音会结合全局热词表与当前前台应用名快速修正同音字、中英混排术语和口语重复；极短词句自动跳过，断网、缺密钥或超时（默认 5 秒，可用 `dictation_timeout` 或 `LLM_DICTATION_TIMEOUT` 调整）立即回退本地清理结果。

默认使用 `moona3k/mlx-qwen3-asr-1.7b-8bit`，可通过环境变量 `QWEN_DICTATION_MODEL` 覆盖。

### 2. 音视频转写（`qwen-transcribe`）

默认使用 `moona3k/mlx-qwen3-asr-1.7b-8bit`（与语音输入共用同一 8-bit 轻量模型，可用 `--model` 覆盖），自动读取全局热词表（`~/.config/qwen-dictation/hotwords.txt`）与替换规则（`~/.config/qwen-dictation/replacements.txt`），输出到素材旁的 `transcripts/`（默认只生成纯文字稿 `TXT`；加上 `--timestamps` 时同时生成 `SRT / VTT / TSV / JSON`）：

```bash
# 直接粘贴 YouTube 等网页链接（后台静默只拉取纯音轨，默认只生成纯文字稿 TXT 到 ~/Downloads/transcripts/，转写后自动删除临时音频）
qwen-transcribe "https://www.youtube.com/watch?v=..." --polish api

# 如需同时保留纯音频、带时间轴字幕，或静默借用本机浏览器登录态应对限流/需登录视频
qwen-transcribe "https://www.youtube.com/watch?v=..." --timestamps --keep-audio --cookies-from-browser chrome

# 默认只生成纯文字稿 TXT（不跑时间轴对齐，速度更快，直接喂给大模型总结最清爽）
qwen-transcribe ~/Downloads/meeting.mp4 --language Chinese --context "术语1 术语2"

# 需要字幕或按时间点定位时，加上 --timestamps 生成 TXT / SRT / VTT / TSV / JSON
qwen-transcribe ~/Downloads/recording.m4a --timestamps

# 关闭 Silero VAD 人声切分与跨段上下文，改用默认切分对比效果
qwen-transcribe ~/Downloads/meeting.mp4 --no-vad

# 当语音输入 App 正在运行时，默认自动探测并复用其已加载模型；如需强制本地独立加载，可加 --local
qwen-transcribe ~/Downloads/meeting.mp4 --local

# 如需忽略全局热词或跳过替换规则以保留原始模型文本
qwen-transcribe ~/Downloads/recording.m4a --no-global-hotwords --no-replacements

# 使用 OpenAI 兼容 API（如 Gemini / DeepSeek / OpenAI）并发校订纯文本，保留原稿并输出 .reviewed.txt / .reviewed.changes.json
qwen-transcribe ~/Downloads/meeting.mp4 --language Chinese --polish api \
  --api-base-url "https://generativelanguage.googleapis.com/v1beta/openai" \
  --api-key "$LLM_API_KEY" --api-model "gemini-2.5-flash-lite"

# 带时间轴校订（单独生成 .reviewed.srt / .reviewed.txt / .reviewed.changes.json）
qwen-transcribe ~/Downloads/recording.m4a --timestamps --polish api

# 使用 Codex 校订（不改原文，单独生成 .reviewed.txt / .reviewed.changes.json，带 --timestamps 时同步生成 .reviewed.srt）
qwen-transcribe ~/Downloads/meeting.mp4 --language Chinese --polish codex

# 切换 MOSS 后端（需另装 mlx-MOSS-Transcribe-Diarize / mtd-subtitle）
qwen-transcribe ~/Downloads/meeting.mp4 --backend moss --context "术语1 术语2"
```

更多转写参数见 [transcribe/README.md](transcribe/README.md)。

---

## 目录结构

```text
Transcribe_Diction_2_in_1/
├── install.sh                    # 交互式 / 参数化安装脚本
├── core/
│   ├── textproc.py               # 公共文本后处理（去语气词、替换规则、纠错提取）
│   ├── llm_proofread.py          # 公共大模型校订模块（OpenAI 兼容 API、并发、重叠、断点续传）
│   ├── vad_transcribe.py         # 本地 CPU Silero VAD 人声切分与跨段滚动上下文转写
│   └── asr_server.py             # 仅限本机 127.0.0.1 的共享 ASR HTTP 服务、串行调度器与客户端
├── dictation/
│   ├── app.py                    # 菜单栏语音输入主程序
│   ├── postprocess.py            # 语音输入设置持久化与可选大模型后处理流水线
│   ├── recorder.py               # 原始录音与系统回声消除混合录音
│   ├── requirements.txt          # 语音输入 Python 依赖
│   └── macos/
│       ├── launcher.c            # QwenDictation.app 原生启动器
│       └── Info.plist            # App 元数据
├── transcribe/
│   ├── qwen_transcribe.py        # 音视频转写 CLI（时间轴 / 说话人 / MOSS / API & Codex 校订）
│   └── README.md                 # 转写模块说明
└── config/
    ├── hotwords.example.txt      # 热词表模板（安装到 ~/.config/qwen-dictation/hotwords.txt）
    ├── replacements.example.txt  # 替换规则模板（安装到 ~/.config/qwen-dictation/replacements.txt）
    └── llm.example.json          # 可选 LLM API 配置模板（按需复制到 ~/.config/qwen-dictation/llm.json）
```
