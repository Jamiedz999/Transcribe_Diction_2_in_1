# 音视频转写 CLI（`qwen-transcribe`）

基于 `mlx-qwen3-asr` 的轻量本地转写入口，支持纯文本、带时间轴的字幕与 JSON、说话人分离、MOSS 后端以及可选 Codex 校订。

## 快速使用

通过根目录 `./install.sh transcribe` 安装后，直接使用 `qwen-transcribe` 命令（也可直接运行 `python3 transcribe/qwen_transcribe.py`）。

默认使用 `moona3k/mlx-qwen3-asr-1.7b-8bit`（与语音输入 App 共用同一 8-bit 轻量模型，可通过 `--model` 覆盖），并自动共用 `~/.config/qwen-dictation/` 下的全局热词表与替换规则：

```bash
# 自动加载全局热词与替换规则，生成 TXT / JSON / SRT / VTT / TSV（默认输出到素材旁的 transcripts/）
qwen-transcribe ~/Downloads/recording.mp3 \
  --language Chinese --context "术语1 术语2"

# 只生成纯文本与 JSON（不跑时间轴对齐）
qwen-transcribe ~/Downloads/recording.mp3 --no-timestamps

# 忽略全局热词表 / 跳过全局替换规则（保留原始模型文本）
qwen-transcribe ~/Downloads/recording.mp3 --no-global-hotwords --no-replacements
```

- **热词合并**：每次转写会自动读取 `hotwords.txt`，并与命令行 `--context` 去重合并后同时传入语音识别和 `--polish codex` 校订；传入 `--no-global-hotwords` 可忽略全局热词表。
- **自动替换**：转写完成后会自动对文本和字幕（`.txt` / `.srt` / `.vtt` / `.tsv` 及校订结果）套用 `replacements.txt` 中的替换规则，`.json` 保持模型原始数据不动；传入 `--no-replacements` 可跳过替换。
- 已有原始结果会自动跳过；需要重新转写时加 `--force`。首次使用时间轴功能会自动下载 `Qwen3-ForcedAligner` 模型。

## 说话人分离

```bash
qwen-transcribe ~/Downloads/recording.mp3 \
  --diarize --num-speakers 2
```

该选项调用 `mlx-qwen3-asr` 的 pyannote 路径，需要另装 `mlx-qwen3-asr[diarize]` 并配置 Hugging Face 访问令牌；可运行 `mlx-qwen3-asr --doctor` 检查环境。

## 可选大模型校订（API 并发 / Codex）

默认不开启校订；显式添加 `--polish api` 或 `--polish codex` 后启用：

```bash
# 方式 1：直连 OpenAI 兼容 API（支持 Gemini AI Studio / DeepSeek / OpenAI / 本地模型）
qwen-transcribe ~/Downloads/recording.mp3 \
  --language Chinese --polish api \
  --api-base-url "https://generativelanguage.googleapis.com/v1beta/openai" \
  --api-key "$LLM_API_KEY" \
  --api-model "gemini-2.5-flash-lite"

# 纯文本模式（不跑时间轴）同样支持校订
qwen-transcribe ~/Downloads/recording.mp3 --no-timestamps --polish api

# 方式 2：保留原有 Codex 校订
qwen-transcribe ~/Downloads/recording.mp3 --language Chinese --polish codex
```

API 配置按 **命令行参数 > 环境变量 > 共享配置文件** 的优先级读取：
- 环境变量：`LLM_API_BASE_URL`（兼容 `OPENAI_BASE_URL`）、`LLM_API_KEY`（兼容 `OPENAI_API_KEY`）、`LLM_MODEL`（兼容 `OPENAI_MODEL`）、`LLM_TIMEOUT`
- 配置文件：`~/.config/qwen-dictation/llm.json`（模板见 `config/llm.example.json`）

校订特性说明：
- **并发与跨批一致**：API 模式默认 4 路并发（`--polish-workers` 可调），每批自动附带上一批末尾 3 条只读前文（`--polish-overlap` 可调）以保持人名与术语跨批一致；
- **断点续传与重试**：每完成一批立即写入 `.polish-cache.json`，遇到限流或网络抖动自动重试；若中途失败，再次运行会直接从失败批次继续，全部完成后自动清理缓存；
- **多行字幕安全**：正常保留 SRT 中的多行字幕换行结构，不改动编号与时间戳；
- **不覆盖原稿**：原始 `.txt` / `.srt` / `.json` 保持不变，校订结果单独输出为 `.reviewed.txt`、`.reviewed.srt`（带时间轴时）和 `.reviewed.changes.json`。

## 可选 MOSS 后端

如需对比 MOSS 与 Qwen 的识别与说话人分离效果，可另装 [mlx-MOSS-Transcribe-Diarize](https://github.com/vanch007/mlx-MOSS-Transcribe-Diarize)（提供 `mtd-subtitle` 命令），并通过 `--backend moss` 调用（默认 8-bit 模型，输出到 `transcripts/<文件名>.moss/`）：

```bash
qwen-transcribe ~/Downloads/recording.mp3 \
  --backend moss --context "术语1 术语2"
```
