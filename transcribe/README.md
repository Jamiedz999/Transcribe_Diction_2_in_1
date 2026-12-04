# 音视频转写 CLI

基于 `mlx-qwen3-asr` 的轻量本地转写入口，支持纯文本、带时间轴的字幕与 JSON、说话人分离、MOSS 后端以及可选 Codex 校订。

## 快速使用

通过根目录 `./install.sh transcribe` 安装后，可直接使用 `qwen-transcribe` 和 `qwen-transcribe-plus`（也可直接运行 `python3 transcribe/qwen_transcribe_plus.py`）。

```bash
# 基础转写（同目录生成同名 .txt）
qwen-transcribe ~/Downloads/recording.mp3

# 增强转写（输出到素材旁的 transcripts/：TXT / JSON / SRT / VTT / TSV）
qwen-transcribe-plus ~/Downloads/recording.mp3 \
  --language Chinese --context "术语1 术语2"
```

已有原始结果会自动跳过；需要重新转写时加 `--force`。首次使用时间轴功能会自动下载 `Qwen3-ForcedAligner` 模型。

## 说话人分离

```bash
qwen-transcribe-plus ~/Downloads/recording.mp3 \
  --diarize --num-speakers 2
```

该选项调用 `mlx-qwen3-asr` 的 pyannote 路径，需要另装 `mlx-qwen3-asr[diarize]` 并配置 Hugging Face 访问令牌；可运行 `mlx-qwen3-asr --doctor` 检查环境。

## 可选 Codex 字幕校订

显式添加 `--polish codex` 后，脚本会把 SRT 字幕分批交给 Codex 校订：

```bash
qwen-transcribe-plus ~/Downloads/recording.mp3 \
  --language Chinese --polish codex
```

- 原始转写文件不会被修改；
- 校订结果单独输出为 `.reviewed.txt`、`.reviewed.srt` 和 `.reviewed.changes.json`；
- 仅修改文字，不改动编号与时间戳。默认不开启。

## 可选 MOSS 后端

如需对比 MOSS 与 Qwen 的识别与说话人分离效果，可另装 [mlx-MOSS-Transcribe-Diarize](https://github.com/vanch007/mlx-MOSS-Transcribe-Diarize)（提供 `mtd-subtitle` 命令），并通过 `--backend moss` 调用（默认 8-bit 模型，输出到 `transcripts/<文件名>.moss/`）：

```bash
qwen-transcribe-plus ~/Downloads/recording.mp3 \
  --backend moss --context "术语1 术语2"
```
