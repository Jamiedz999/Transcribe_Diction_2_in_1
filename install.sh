#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
BIN_DIR="${HOME}/.local/bin"
CONFIG_DIR="${HOME}/.config/qwen-dictation"
DICTATION_DIR="${HOME}/.local/share/qwen-dictation"
APP_DIR="${HOME}/Applications/QwenDictation.app"

usage() {
  cat <<'EOF'
用法:
  ./install.sh              交互式选择要安装的组件
  ./install.sh transcribe   只安装音视频转写 CLI（qwen-transcribe）
  ./install.sh dictation    只安装 macOS 语音输入（QwenDictation.app）
  ./install.sh all          安装全部组件
EOF
}

require_cmd() {
  local name="$1"
  local hint="$2"
  if ! command -v "$name" >/dev/null 2>&1; then
    echo "错误: 未找到 $name。请先安装：$hint" >&2
    exit 1
  fi
}

init_config() {
  mkdir -p "$CONFIG_DIR"
  if [[ ! -f "$CONFIG_DIR/hotwords.txt" ]]; then
    cp "$REPO_DIR/config/hotwords.example.txt" "$CONFIG_DIR/hotwords.txt"
    echo "已初始化热词表: $CONFIG_DIR/hotwords.txt"
  else
    echo "保留已有热词表: $CONFIG_DIR/hotwords.txt"
  fi
  if [[ ! -f "$CONFIG_DIR/replacements.txt" ]]; then
    cp "$REPO_DIR/config/replacements.example.txt" "$CONFIG_DIR/replacements.txt"
    echo "已初始化替换规则: $CONFIG_DIR/replacements.txt"
  else
    echo "保留已有替换规则: $CONFIG_DIR/replacements.txt"
  fi
}

install_transcribe() {
  echo "==> 安装音视频转写 CLI (qwen-transcribe)..."
  require_cmd uv "brew install uv"
  if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "提示: 未检测到 ffmpeg，转写 mp3/mp4/m4a 等格式需要它（brew install ffmpeg）"
  fi
  if ! command -v mlx-qwen3-asr >/dev/null 2>&1; then
    echo "正在通过 uv 安装 mlx-qwen3-asr（含轻量 CPU onnxruntime 用于 Silero VAD）..."
    uv tool install --python 3.12 --with onnxruntime mlx-qwen3-asr
  else
    local mlx_shebang mlx_py
    mlx_shebang="$(head -n 1 "$(command -v mlx-qwen3-asr)" | sed 's/^#![[:space:]]*//')"
    if [[ "$mlx_shebang" == *"/env "* ]]; then
      mlx_py="$(command -v "${mlx_shebang##* }" 2>/dev/null || true)"
    else
      mlx_py="$mlx_shebang"
    fi
    if [[ -n "$mlx_py" && -x "$mlx_py" ]] && ! "$mlx_py" -c "import onnxruntime" >/dev/null 2>&1; then
      echo "正在为 mlx-qwen3-asr 补充轻量 CPU onnxruntime（用于 Silero VAD，不改动已有扩展）..."
      uv pip install --python "$mlx_py" onnxruntime
    fi
  fi
  mkdir -p "$BIN_DIR" "$DICTATION_DIR"
  cp "$REPO_DIR/core/textproc.py" "$DICTATION_DIR/textproc.py"
  cp "$REPO_DIR/core/llm_proofread.py" "$DICTATION_DIR/llm_proofread.py"
  cp "$REPO_DIR/core/vad_transcribe.py" "$DICTATION_DIR/vad_transcribe.py"
  cp "$REPO_DIR/core/asr_server.py" "$DICTATION_DIR/asr_server.py"
  install -m 755 "$REPO_DIR/transcribe/qwen_transcribe.py" "$BIN_DIR/qwen-transcribe"
  init_config
  echo "音视频转写已安装到: $BIN_DIR/qwen-transcribe"
  if [[ ":$PATH:" != *":$BIN_DIR:"* ]]; then
    echo "提示: 请确保 $BIN_DIR 已加入你的 PATH。"
  fi
}

install_dictation() {
  if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "错误: 语音输入 App (QwenDictation.app) 目前仅支持 macOS (Apple Silicon)。" >&2
    exit 1
  fi
  echo "==> 安装 macOS 语音输入 (QwenDictation.app)..."
  require_cmd uv "brew install uv"
  require_cmd clang "xcode-select --install"

  mkdir -p "$DICTATION_DIR/build"
  cp "$REPO_DIR/dictation/app.py" "$DICTATION_DIR/app.py"
  cp "$REPO_DIR/dictation/postprocess.py" "$DICTATION_DIR/postprocess.py"
  cp "$REPO_DIR/dictation/recorder.py" "$DICTATION_DIR/recorder.py"
  cp "$REPO_DIR/core/textproc.py" "$DICTATION_DIR/textproc.py"
  cp "$REPO_DIR/core/llm_proofread.py" "$DICTATION_DIR/llm_proofread.py"
  cp "$REPO_DIR/core/vad_transcribe.py" "$DICTATION_DIR/vad_transcribe.py"
  cp "$REPO_DIR/core/asr_server.py" "$DICTATION_DIR/asr_server.py"
  cp "$REPO_DIR/dictation/macos/launcher.c" "$DICTATION_DIR/build/launcher.c"

  if [[ ! -d "$DICTATION_DIR/.venv" ]]; then
    uv venv --python 3.12 "$DICTATION_DIR/.venv"
  fi
  uv pip install --python "$DICTATION_DIR/.venv/bin/python" -r "$REPO_DIR/dictation/requirements.txt"

  mkdir -p "$APP_DIR/Contents/MacOS"
  cp "$REPO_DIR/dictation/macos/Info.plist" "$APP_DIR/Contents/Info.plist"
  clang -O2 -Wall "$DICTATION_DIR/build/launcher.c" -o "$APP_DIR/Contents/MacOS/QwenDictation"
  codesign --force --deep --sign - "$APP_DIR" >/dev/null 2>&1 || true

  init_config
  echo "语音输入 App 已安装到: $APP_DIR"
  echo "首次打开请运行: open \"$APP_DIR\""
  echo "并在「系统设置 -> 隐私与安全性」中授予麦克风、输入监控与辅助功能权限。"
}

MODE="${1:-}"
if [[ "$MODE" == "-h" || "$MODE" == "--help" ]]; then
  usage
  exit 0
fi

if [[ -z "$MODE" ]]; then
  echo "请选择要安装的组件："
  echo "  1) 只装「音视频转写」（qwen-transcribe）"
  echo "  2) 只装「语音输入」（QwenDictation.app，仅 macOS Apple Silicon）"
  echo "  3) 两个都装（推荐，共用热词表与替换规则）"
  read -r -p "请输入 [1/2/3]: " choice
  case "$choice" in
    1) MODE="transcribe" ;;
    2) MODE="dictation" ;;
    3) MODE="all" ;;
    *)
      echo "已取消。"
      exit 1
      ;;
  esac
fi

case "$MODE" in
  transcribe) install_transcribe ;;
  dictation) install_dictation ;;
  all)
    install_transcribe
    echo
    install_dictation
    ;;
  *)
    usage
    exit 1
    ;;
esac

echo
echo "安装完成。"
