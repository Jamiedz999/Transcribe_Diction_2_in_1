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

copy_file() {
  local src="$1"
  local dst="$2"
  local mode="${3:-}"

  if [[ -L "$dst" ]]; then
    # 目标是软链接（可能指向源文件或已失效）：先删除链接本身，不影响源文件
    rm -f "$dst"
  elif [[ -e "$dst" && "$src" -ef "$dst" ]]; then
    local src_real_dir dst_real_dir
    src_real_dir="$(cd "$(dirname "$src")" && pwd -P)"
    dst_real_dir="$(cd "$(dirname "$dst")" && pwd -P)"
    if [[ "$src_real_dir/$(basename "$src")" == "$dst_real_dir/$(basename "$dst")" ]] || [[ -L "$src" ]]; then
      echo "提示: 源与目标指向同一物理路径，跳过复制: $dst"
      return 0
    fi
    # 目标是指向源文件的硬链接：仅解除目标路径的链接
    rm -f "$dst"
  fi

  if [[ -n "$mode" ]]; then
    install -m "$mode" "$src" "$dst"
  else
    cp "$src" "$dst"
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
  if ! command -v yt-dlp >/dev/null 2>&1; then
    echo "提示: 未检测到 yt-dlp，如需直接转写 YouTube 等网页链接请安装（brew install yt-dlp 或 uv tool install yt-dlp）"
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
  copy_file "$REPO_DIR/core/textproc.py" "$DICTATION_DIR/textproc.py"
  copy_file "$REPO_DIR/core/llm_proofread.py" "$DICTATION_DIR/llm_proofread.py"
  copy_file "$REPO_DIR/core/vad_transcribe.py" "$DICTATION_DIR/vad_transcribe.py"
  copy_file "$REPO_DIR/core/asr_server.py" "$DICTATION_DIR/asr_server.py"
  copy_file "$REPO_DIR/transcribe/qwen_transcribe.py" "$BIN_DIR/qwen-transcribe" 755
  init_config
  echo "音视频转写已安装到: $BIN_DIR/qwen-transcribe"
  if [[ ":$PATH:" != *":$BIN_DIR:"* ]]; then
    echo "提示: 请确保 $BIN_DIR 已加入你的 PATH。"
  fi
}

install_app_bundle() {
  local need_app_rebuild=1
  if [[ -x "$APP_DIR/Contents/MacOS/QwenDictation" ]] \
    && [[ -f "$APP_DIR/Contents/Info.plist" ]] \
    && [[ -f "$DICTATION_DIR/build/launcher.c" ]] \
    && cmp -s "$REPO_DIR/dictation/macos/Info.plist" "$APP_DIR/Contents/Info.plist" \
    && cmp -s "$REPO_DIR/dictation/macos/launcher.c" "$DICTATION_DIR/build/launcher.c" \
    && codesign --verify --strict "$APP_DIR" >/dev/null 2>&1; then
    need_app_rebuild=0
  fi

  if [[ "$need_app_rebuild" -eq 1 ]]; then
    require_cmd clang "xcode-select --install"
    mkdir -p "$DICTATION_DIR/build" "$APP_DIR/Contents/MacOS"
    copy_file "$REPO_DIR/dictation/macos/launcher.c" "$DICTATION_DIR/build/launcher.c"
    copy_file "$REPO_DIR/dictation/macos/Info.plist" "$APP_DIR/Contents/Info.plist"
    clang -O2 -Wall "$DICTATION_DIR/build/launcher.c" -o "$APP_DIR/Contents/MacOS/QwenDictation"
    codesign --force --deep --sign - "$APP_DIR" >/dev/null 2>&1 || true
    echo "语音输入 App 已安装到: $APP_DIR"
    if pgrep -x QwenDictation >/dev/null 2>&1; then
      echo "提示: 已重新构建并签名 QwenDictation.app；请先彻底退出正在运行的旧进程再重新打开，若系统提示请重新授予辅助功能/输入监控权限。"
    else
      echo "首次打开请运行: open \"$APP_DIR\""
      echo "并在「系统设置 -> 隐私与安全性」中授予麦克风、输入监控与辅助功能权限。"
    fi
  else
    echo "保留已有语音输入 App 外壳与签名（启动器与 Info.plist 未变化）: $APP_DIR"
    if pgrep -x QwenDictation >/dev/null 2>&1; then
      echo "提示: 已更新后台脚本；请在菜单栏点击「重启 Qwen 语音输入」以生效（无需重新授权权限）。"
    fi
  fi
}

install_dictation() {
  if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "错误: 语音输入 App (QwenDictation.app) 目前仅支持 macOS (Apple Silicon)。" >&2
    exit 1
  fi
  echo "==> 安装 macOS 语音输入 (QwenDictation.app)..."
  require_cmd uv "brew install uv"

  mkdir -p "$DICTATION_DIR/build"
  copy_file "$REPO_DIR/dictation/app.py" "$DICTATION_DIR/app.py"
  copy_file "$REPO_DIR/dictation/asr_model.py" "$DICTATION_DIR/asr_model.py"
  copy_file "$REPO_DIR/dictation/audio_prep.py" "$DICTATION_DIR/audio_prep.py"
  copy_file "$REPO_DIR/dictation/ax_context.py" "$DICTATION_DIR/ax_context.py"
  copy_file "$REPO_DIR/dictation/edit_tracker.py" "$DICTATION_DIR/edit_tracker.py"
  copy_file "$REPO_DIR/dictation/output_mute.py" "$DICTATION_DIR/output_mute.py"
  copy_file "$REPO_DIR/dictation/postprocess.py" "$DICTATION_DIR/postprocess.py"
  copy_file "$REPO_DIR/dictation/recent_memory.py" "$DICTATION_DIR/recent_memory.py"
  copy_file "$REPO_DIR/dictation/recorder.py" "$DICTATION_DIR/recorder.py"
  copy_file "$REPO_DIR/dictation/screen_ocr.py" "$DICTATION_DIR/screen_ocr.py"
  copy_file "$REPO_DIR/dictation/streaming.py" "$DICTATION_DIR/streaming.py"
  copy_file "$REPO_DIR/dictation/vad_guard.py" "$DICTATION_DIR/vad_guard.py"
  copy_file "$REPO_DIR/core/textproc.py" "$DICTATION_DIR/textproc.py"
  copy_file "$REPO_DIR/core/llm_proofread.py" "$DICTATION_DIR/llm_proofread.py"
  copy_file "$REPO_DIR/core/vad_transcribe.py" "$DICTATION_DIR/vad_transcribe.py"
  copy_file "$REPO_DIR/core/asr_server.py" "$DICTATION_DIR/asr_server.py"

  if [[ ! -d "$DICTATION_DIR/.venv" ]]; then
    uv venv --python 3.12 "$DICTATION_DIR/.venv"
  fi
  uv pip install --python "$DICTATION_DIR/.venv/bin/python" -r "$REPO_DIR/dictation/requirements.txt"

  install_app_bundle
  init_config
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
