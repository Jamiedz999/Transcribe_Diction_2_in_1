# Transcribe_Diction_2_in_1

面向 Apple Silicon (macOS) 的本地语音工具集，基于 **Qwen3-ASR (MLX)**，在一个仓库里提供两个可**按需单独安装**的组件：

1. **音视频转写 CLI（`qwen-transcribe`）**：把本地音频/视频或网页链接默认转成单个干净的 Markdown 文件（`.md`，适合直接归档笔记或喂给大模型），按需输出 JSON、SRT/VTT 字幕；默认启用本地 CPU **Silero VAD** 人声切分与跨段上下文接力，支持 Forced Aligner 词级时间轴、可选说话人分离、可选 MOSS 8-bit 后端，以及按字数动态分批与差量校订（默认本机 Antigravity `agy` + `gemini-4-neon-medium`，在 macOS 桌面环境转写后支持原生弹窗 15 秒一键选择 Antigravity / Codex / 保留原稿，也支持 Claude Code 或 OpenAI 兼容 API）。
2. **系统级语音输入 App（`QwenDictation.app`）**：常驻 macOS 菜单栏，按 `Fn` 一键录音、再按结束并自动粘贴到当前光标处；默认采用纯整段识别（超 35 秒自动按本地 Silero VAD 切分为 20~35 秒大段并带跨段上下文接力），支持本地 Silero VAD 裁白与物理防幻觉拦截、抗混叠重采样与远场轻声温和响度拉升、录音时自动静音外放（与系统级回声消除+降噪互斥）、`Fn+Shift` 划词加热词、自动从修改中学习纠错，以及默认启用的单窗口「看屏取词」与可选大胆清晰风格云端润色。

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
- **菜单栏一键切换识别模型（1.7B 8-bit / 0.6B）**：顶部菜单栏「切换识别模型」子菜单支持在 `1.7B 8-bit`（`moona3k/mlx-qwen3-asr-1.7b-8bit`，默认准度优先）与 `0.6B`（`Qwen/Qwen3-ASR-0.6B`，轻量省内存）之间无重启热切换，自动释放旧显存、同步更新 `127.0.0.1` 共享服务标识并将选择持久化到 `settings.json`；录音进行中自动拦截提示，目标模型未缓存时首次自动临时联网拉取、失败则安全回滚至原模型。若设置了 `QWEN_DICTATION_MODEL` 环境变量，则按环境变量生效并在菜单标题明确提示。
- **菜单栏开关**：可切换「录音时自动静音外放」（默认开启，录音期间零延迟静音扬声器并在结束/退出时恢复原状，与「回声消除+降噪」互斥）、「流式实时识别（边说边出字）」（默认关闭，改用纯整段识别以获得更高准确度）、可选联网「大模型校对」及模型方案切换、默认开启的单窗口「看屏取词」（仅抓当前前台窗口并在识别完立即释放图像，未授「屏幕录制」权限时平滑降级并给出引导，自动跳过密码框与敏感应用）、打开热词表与替换规则、复制上一次识别结果或润色前原文、查看日志。
- **本地防幻觉、超长句保护与音质预处理**：录音结束后先经本地 Silero VAD 切掉首尾静音并拦截纯环境噪声，配合 80–400 Hz 声带基频周期检验与热词连续复读熔断避免误识别；35 秒以内一律单次整段识别，有效片段超过 35 秒自动复用 Silero VAD 按自然停顿切分为 20~35 秒大段并带跨段滚动上下文接力；重采样统一采用抗混叠多相 FIR，远场轻声仅在高于静音底噪阈值时温和拉升且峰值严格限幅。
- **可选大模型校对**：开启后（配置同音视频转写，读取 `~/.config/qwen-dictation/llm.json` 或 `LLM_API_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`），结合全局热词表、当前前台应用名、有界光标上下文（自动跳过密码框与安全输入模式）及「看屏取词」屏幕摘录做大胆清晰风格的忠实润色，纠偏同音错字与中英专有名词、深度清理口语赘词与显性/隐性口误改口；有效字数少于 6 字（且无改口词）自动跳过，断网、缺密钥或超时（默认 5 秒，可用 `dictation_timeout` 或 `LLM_DICTATION_TIMEOUT` 调整）立即回退本地清理结果。

### 2. 音视频转写（`qwen-transcribe`）

默认使用 `moona3k/mlx-qwen3-asr-1.7b-8bit`（与语音输入共用同一 8-bit 轻量模型，可用 `--model` 覆盖），自动读取全局热词表（`~/.config/qwen-dictation/hotwords.txt`）与替换规则（`~/.config/qwen-dictation/replacements.txt`），输出到素材旁的 `transcripts/`（默认只生成单个干净的 Markdown 文件 `<文件名>.md`，顶部自动写入 `# <标题>` 且无时间戳噪音；加上 `--timestamps` 时同时生成 `TXT / SRT / VTT / TSV / JSON`）：

```bash
# 直接粘贴 YouTube 等网页链接（后台静默只拉取纯音轨，默认只生成单个 .md 到 ~/Downloads/transcripts/，转写后自动删除临时音频）
qwen-transcribe "https://www.youtube.com/watch?v=..." --polish api

# 如需同时保留纯音频、带时间轴字幕，或静默借用本机浏览器登录态应对限流/需登录视频
qwen-transcribe "https://www.youtube.com/watch?v=..." --timestamps --keep-audio --cookies-from-browser chrome

# 默认只生成单个干净的 .md（在 macOS 桌面环境转写完成后弹出 15 秒超时选项框：Antigravity（默认）/ Codex / 保留原稿；非交互或显式传参时静默执行）
qwen-transcribe ~/Downloads/meeting.mp4 --language Chinese --context "术语1 术语2"

# 需要字幕或按时间点定位时，加上 --timestamps 生成 TXT / SRT / VTT / TSV / JSON
qwen-transcribe ~/Downloads/recording.m4a --timestamps

# 关闭 Silero VAD 人声切分与跨段上下文，改用默认切分对比效果
qwen-transcribe ~/Downloads/meeting.mp4 --no-vad

# 当语音输入 App 正在运行时，默认自动探测并复用其已加载模型；如需强制本地独立加载，可加 --local
qwen-transcribe ~/Downloads/meeting.mp4 --local

# 如需忽略全局热词或跳过替换规则以保留原始模型文本
qwen-transcribe ~/Downloads/recording.m4a --no-global-hotwords --no-replacements

# 使用 OpenAI 兼容 API（如 Gemini / DeepSeek / OpenAI）并发差量校订，直接写回最终版 .md
qwen-transcribe ~/Downloads/meeting.mp4 --language Chinese --polish api \
  --api-base-url "https://generativelanguage.googleapis.com/v1beta/openai" \
  --api-key "$LLM_API_KEY" --api-model "gemini-2.5-flash-lite"

# 按字符数预算调整每批大小（默认 8000 字；也兼容旧的 --polish-batch-size 按条数分批）
qwen-transcribe ~/Downloads/meeting.mp4 --polish-max-chars 6000 --polish-overlap 3

# 带时间轴校订（直接输出校订后的 .srt / .txt）
qwen-transcribe ~/Downloads/recording.m4a --timestamps --polish api

# 默认校订后端为本机 Antigravity (agy，默认模型 gemini-4-neon-medium，可用 --agy-model 或 QWEN_TRANSCRIBE_AGY_MODEL 覆盖)；也可显式指定 codex / claude / api 或关闭校订
qwen-transcribe ~/Downloads/meeting.mp4 --language Chinese --polish agy
qwen-transcribe ~/Downloads/meeting.mp4 --language Chinese --polish codex
qwen-transcribe ~/Downloads/meeting.mp4 --polish claude
qwen-transcribe ~/Downloads/meeting.mp4 --no-polish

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
│   ├── asr_model.py              # 本地识别模型（1.7B / 0.6B）持久化、离线兜底与无重启热切换控制
│   ├── audio_prep.py             # 纯 NumPy 抗混叠连续/整段重采样与远场轻声响度温和归一化
│   ├── ax_context.py             # macOS 辅助功能光标上下文采集与密码框隐私硬拦截
│   ├── edit_tracker.py           # 粘贴后多时间点轻扫追踪与防重复计数状态机
│   ├── output_mute.py            # CoreAudio 录音自动静音外放守卫与退出信号恢复
│   ├── postprocess.py            # 语音输入设置持久化与可选大模型后处理流水线
│   ├── recent_memory.py          # 纯内存、按「软件 + 窗口标题」严格隔离的短期对话记忆
│   ├── recorder.py               # 原始录音与系统回声消除混合录音
│   ├── screen_ocr.py             # 可选单窗口 Apple Vision「看屏取词」、隐私拦截与双轨提炼
│   ├── streaming.py              # 流式实时语音识别会话与悬浮窗文案控制
│   ├── vad_guard.py              # 本地 Silero VAD 裁白、轻声救回、基频防幻觉与热词复读熔断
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
