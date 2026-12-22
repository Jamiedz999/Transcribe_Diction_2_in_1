"""Qwen 语音输入：按一下 Fn 开始录音，再按一下结束，识别结果粘贴到光标处。

- 本地运行 Qwen3-ASR (MLX)，闲置 30 分钟自动释放模型，下次按 Fn 时自动加载。
- 识别后自动去掉“嗯/呃/um/uh”等语气词，并套用替换规则；可选开启大模型后处理校对（结合热词与应用上下文，异常自动回退）。
- 自动学习：粘贴后读回输入框，发现读音相近的修改就记为纠错；同一纠错出现 2 次即加入热词和替换规则。
- 选中文字后按 Fn+Shift，直接加入热词。

由 QwenDictation.app 启动，以便系统权限归属到该 App。
"""
from __future__ import annotations

import atexit
from dataclasses import dataclass
import gc
import importlib.util
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # 模型已在本地缓存，不联网
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ApplicationServices as AX
import numpy as np
import Quartz
from AppKit import (
    NSApplication,
    NSApplicationActivationPolicyAccessory,
    NSBackingStoreBuffered,
    NSColor,
    NSEvent,
    NSFont,
    NSFontWeightMedium,
    NSImage,
    NSMakeRect,
    NSMenu,
    NSMenuItem,
    NSMouseInRect,
    NSPanel,
    NSPasteboard,
    NSPasteboardItem,
    NSPasteboardTypeString,
    NSScreen,
    NSStatusBar,
    NSStatusWindowLevel,
    NSTextField,
    NSVariableStatusItemLength,
    NSView,
    NSWindowCollectionBehaviorCanJoinAllSpaces,
    NSWindowCollectionBehaviorFullScreenAuxiliary,
    NSWindowCollectionBehaviorStationary,
    NSWindowStyleMaskBorderless,
    NSWindowStyleMaskNonactivatingPanel,
    NSWorkspace,
)
from Foundation import NSObject
from PyObjCTools import AppHelper

from recorder import HybridRecorder, RawRecorder, release_warm_vp
try:
    import core.textproc as _textproc
except ImportError:
    import textproc as _textproc
try:
    import dictation.ax_context as _ax_context
except ImportError:
    import ax_context as _ax_context
try:
    import dictation.output_mute as _output_mute
except ImportError:
    import output_mute as _output_mute
try:
    import dictation.postprocess as _postprocess
except ImportError:
    import postprocess as _postprocess
try:
    import dictation.asr_model as _asr_model
except ImportError:
    import asr_model as _asr_model
try:
    import dictation.screen_ocr as _screen_ocr
except ImportError:
    import screen_ocr as _screen_ocr
try:
    import dictation.audio_prep as _audio_prep
except ImportError:
    import audio_prep as _audio_prep
try:
    import dictation.streaming as _streaming
except ImportError:
    import streaming as _streaming
try:
    import dictation.vad_guard as _vad_guard
except ImportError:
    import vad_guard as _vad_guard
try:
    import dictation.recent_memory as _recent_memory
except ImportError:
    import recent_memory as _recent_memory
try:
    import dictation.edit_tracker as _edit_tracker
except ImportError:
    import edit_tracker as _edit_tracker
try:
    import core.asr_server as _asr_server
except ImportError:
    import asr_server as _asr_server
try:
    import core.vad_transcribe as _vad_transcribe
except ImportError:
    try:
        import vad_transcribe as _vad_transcribe
    except ImportError:
        _vad_transcribe = None

AUTO_SECTION = _textproc.AUTO_SECTION
DEFAULT_AUTO_HOTWORD_IDLE_DAYS = _textproc.DEFAULT_AUTO_HOTWORD_IDLE_DAYS
DEFAULT_MAX_ASR_HOTWORDS = _textproc.DEFAULT_MAX_ASR_HOTWORDS
DEFAULT_QWEN_MODEL = _textproc.DEFAULT_QWEN_MODEL
Learner = _textproc.Learner
add_hotword_to_file = _textproc.add_hotword_to_file
add_replacement_to_file = _textproc.add_replacement_to_file
cap_asr_hotwords = _textproc.cap_asr_hotwords
default_config_dir = _textproc.default_config_dir
extract_corrections = _textproc.extract_corrections
load_hotwords_file = _textproc.load_hotwords_file
load_replacements_file = _textproc.load_replacements_file
sanitize_hotword = _textproc.sanitize_hotword

CursorContext = _ax_context.CursorContext
capture_cursor_context = _ax_context.capture_cursor_context
extract_ax_range = _ax_context.extract_ax_range
is_secure_event_input_enabled = _ax_context.is_secure_event_input_enabled
is_secure_focused_element = _ax_context.is_secure_focused_element
should_skip_auto_learning = _ax_context.should_skip_auto_learning

OutputMuteGuard = _output_mute.OutputMuteGuard
install_shutdown_handlers = _output_mute.install_shutdown_handlers

_load_settings_file = _postprocess.load_settings
_toggle_setting = _postprocess.toggle_setting
build_profile_menu_entries = _postprocess.build_profile_menu_entries
close_dictation_llm_client = _postprocess.close_dictation_llm_client
deliver_text = _postprocess.deliver_text
ensure_llm_config_file = _postprocess.ensure_llm_config_file
postprocess_utterance = _postprocess.postprocess_utterance
set_active_llm_profile = _postprocess.set_active_llm_profile

ASRModelSwitcher = _asr_model.ASRModelSwitcher
ModelSwitchOutcome = _asr_model.ModelSwitchOutcome
SwitchStatus = _asr_model.SwitchStatus
build_asr_model_menu_entries = _asr_model.build_asr_model_menu_entries
format_asr_model_short_label = _asr_model.format_asr_model_short_label
persist_asr_model = _asr_model.persist_asr_model
resolve_asr_model = _asr_model.resolve_asr_model

DEFAULT_OCR_COLLECT_WAIT_SEC = _screen_ocr.DEFAULT_COLLECT_WAIT_SEC
SCREEN_OCR_AUTH_MENU_TITLE = _screen_ocr.SCREEN_OCR_AUTH_MENU_TITLE
SCREEN_RECORDING_HUD_HINT = _screen_ocr.SCREEN_RECORDING_HUD_HINT
SCREEN_RECORDING_SETTINGS_URL = _screen_ocr.SCREEN_RECORDING_SETTINGS_URL
ScreenOcrJob = _screen_ocr.ScreenOcrJob
format_screen_ocr_menu_title = _screen_ocr.format_screen_ocr_menu_title
has_screen_capture_permission = _screen_ocr.has_screen_capture_permission
is_sensitive_screen_target = _screen_ocr.is_sensitive_screen_target
merge_static_and_dynamic_hotwords = _screen_ocr.merge_static_and_dynamic_hotwords
request_screen_capture_permission = _screen_ocr.request_screen_capture_permission
start_screen_ocr_async = _screen_ocr.start_screen_ocr_async

DEFAULT_STREAM_POLL_SEC = _streaming.DEFAULT_STREAM_POLL_SEC
StreamingDictationSession = _streaming.StreamingDictationSession
StreamingRuntime = _streaming.StreamingRuntime
compute_hud_width = _streaming.compute_hud_width
format_hud_caption = _streaming.format_hud_caption
load_mlx_streaming_runtime = _streaming.load_mlx_streaming_runtime
should_start_streaming = _streaming.should_start_streaming

DictationVadGuard = _vad_guard.DictationVadGuard
INTERCEPT_SKIP_REASONS = _vad_guard.INTERCEPT_SKIP_REASONS
NO_SPEECH_HUD_HINT = _vad_guard.NO_SPEECH_HUD_HINT

MemoryContext = _recent_memory.MemoryContext
RecentConversationMemory = _recent_memory.RecentConversationMemory
is_sensitive_memory_context = _recent_memory.is_sensitive_memory_context

DEFAULT_LEARN_CHECK_DELAYS = _edit_tracker.DEFAULT_LEARN_CHECK_DELAYS
PasteCheckStatus = _edit_tracker.PasteCheckStatus
PasteEditTracker = _edit_tracker.PasteEditTracker

ASRJobCoordinator = _asr_server.ASRJobCoordinator
DEFAULT_SERVER_PORT = _asr_server.DEFAULT_SERVER_PORT
LocalASRServer = _asr_server.LocalASRServer
PRIORITY_DICTATION = _asr_server.PRIORITY_DICTATION
PRIORITY_EXTERNAL = _asr_server.PRIORITY_EXTERNAL
TranscribeRequest = _asr_server.TranscribeRequest
default_discovery_path = _asr_server.default_discovery_path

# ---------------------------------------------------------------- 配置
CONFIG_DIR = default_config_dir()
HOTWORDS_FILE = CONFIG_DIR / "hotwords.txt"
REPLACEMENTS_FILE = CONFIG_DIR / "replacements.txt"
LEARNED_FILE = CONFIG_DIR / "learned.json"
SETTINGS_FILE = CONFIG_DIR / "settings.json"
LLM_CONFIG_FILE = CONFIG_DIR / "llm.json"
LOG_FILE = Path.home() / "Library" / "Logs" / "QwenDictation.log"
APP_BUNDLE = Path.home() / "Applications" / "QwenDictation.app"
FN_KEYCODE = 63
SHIFT_KEYCODES = (56, 60)
MIN_RECORD_SEC = 0.3
MAX_RECORD_SEC = 600  # 忘记停止时 10 分钟自动结束
CLIPBOARD_RESTORE_DELAY = 1.0
IDLE_UNLOAD_SEC = 30 * 60  # 闲置多久释放模型
LEARN_CHECK_DELAYS = DEFAULT_LEARN_CHECK_DELAYS  # 粘贴后多时间点轻扫（3s / 10s / 30s / 120s）与下次按 Fn
LEARN_CHECK_DELAY = int(LEARN_CHECK_DELAYS[-1])
AUTO_HOTWORD_PRUNE_INTERVAL_SEC = 24 * 3600  # 自动学习热词每日定期瘦身检查
PROMOTE_AT = 2  # 普通中文词与硬替换规则转正门槛（英文/专有词热词 1 次直通）
MAX_MANUAL_HOTWORD_LEN = 30
READY_STATUS = "就绪（Fn 录音，选中词后 Fn+Shift 加热词）"
SERVER_ENABLED = os.environ.get("QWEN_ASR_SERVER_DISABLE", "").strip().lower() not in {"1", "true", "yes"}
try:
    SERVER_PORT = int(os.environ.get("QWEN_ASR_SERVER_PORT", str(DEFAULT_SERVER_PORT)))
except ValueError:
    SERVER_PORT = DEFAULT_SERVER_PORT

# 从 .app 启动时 PATH 只有 /usr/bin:/bin…，找不到 Homebrew 的 ffmpeg（mlx_qwen3_asr 重采样要用）
for _p in ("/opt/homebrew/bin", "/usr/local/bin"):
    if _p not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = _p + os.pathsep + os.environ.get("PATH", "")

# ---------------------------------------------------------------- 日志
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    filename=str(LOG_FILE),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("qwen-dictation")
_log_fh = open(LOG_FILE, "a", buffering=1)
sys.stdout = _log_fh
sys.stderr = _log_fh


# ---------------------------------------------------------------- 配置文件
def load_settings() -> dict:
    return _load_settings_file(SETTINGS_FILE)


def ensure_config_files() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    if not HOTWORDS_FILE.exists():
        HOTWORDS_FILE.write_text(
            "# 热词表：每行一个词，用来帮助识别人名、产品名、专业术语。\n"
            "# 以 # 开头的行会被忽略。保存后下一次识别立即生效。\n",
            encoding="utf-8",
        )
    if not REPLACEMENTS_FILE.exists():
        REPLACEMENTS_FILE.write_text(
            "# 替换规则：识别结果里出现左边的内容，就自动换成右边。每行一条，格式：错误 => 正确\n"
            "# 自动学习会往这里追加规则；觉得哪条不对，直接删掉那一行即可。\n",
            encoding="utf-8",
        )


def load_replacements() -> list[tuple[str, str]]:
    return load_replacements_file(REPLACEMENTS_FILE)


def add_hotword(term: str) -> bool:
    """把清理后的词加到热词表的“自动学习”段落末尾。无效或已存在（忽略大小写）则返回 False。"""
    cleaned = sanitize_hotword(term)
    if not cleaned:
        return False
    added = add_hotword_to_file(HOTWORDS_FILE, cleaned, auto_section=AUTO_SECTION)
    if added:
        log.info("加入热词：%s", cleaned)
    return added


def add_replacement(wrong: str, right: str) -> bool:
    added = add_replacement_to_file(REPLACEMENTS_FILE, wrong, right)
    if added:
        log.info("加入替换规则：%s => %s", wrong.strip(), right.strip())
    return added


# ---------------------------------------------------------------- 辅助功能接口（读输入框）
def _ax_get(el, attr):
    try:
        err, val = AX.AXUIElementCopyAttributeValue(el, attr, None)
    except Exception:  # noqa: BLE001
        return None
    return val if err == 0 else None


# 终端类应用没有普通输入框，读到的是整屏内容，不参与自动学习
NO_LEARN_APPS = {
    "com.mitchellh.ghostty",
    "com.apple.Terminal",
    "com.googlecode.iterm2",
    "dev.warp.Warp-Stable",
    "net.kovidgoyal.kitty",
    "org.alacritty",
    "com.github.wez.wezterm",
}
AX_TIMEOUT_SEC = 0.3


def frontmost_bundle_id() -> str:
    try:
        return str(NSWorkspace.sharedWorkspace().frontmostApplication().bundleIdentifier() or "")
    except Exception:  # noqa: BLE001
        return ""


def frontmost_app_name() -> str:
    try:
        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        if app is None:
            return ""
        name = str(app.localizedName() or "").strip()
        bundle = str(app.bundleIdentifier() or "").strip()
        if name and bundle:
            return f"{name} ({bundle})"
        return name or bundle
    except Exception:  # noqa: BLE001
        return ""


def ax_focused_element():
    system = AX.AXUIElementCreateSystemWide()
    try:
        AX.AXUIElementSetMessagingTimeout(system, AX_TIMEOUT_SEC)
    except Exception:  # noqa: BLE001
        pass
    el = _ax_get(system, AX.kAXFocusedUIElementAttribute)
    if el is not None:
        try:
            AX.AXUIElementSetMessagingTimeout(el, AX_TIMEOUT_SEC)
        except Exception:  # noqa: BLE001
            pass
    return el


def ax_text(el) -> str | None:
    if el is None:
        return None
    v = _ax_get(el, AX.kAXValueAttribute)
    return str(v) if isinstance(v, str) else None


def ax_selected_range(el) -> tuple[int, int] | None:
    if el is None:
        return None
    v = _ax_get(el, AX.kAXSelectedTextRangeAttribute)
    if v is None:
        return None
    return extract_ax_range(v, ax_module=AX)


def ax_selected_text(el) -> str | None:
    if el is None:
        return None
    v = _ax_get(el, AX.kAXSelectedTextAttribute)
    return str(v) if isinstance(v, str) else None


TEXT_ROLES = {"AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"}


def _ax_settable(el, attr) -> bool:
    try:
        err, ok = AX.AXUIElementIsAttributeSettable(el, attr, None)
    except Exception:  # noqa: BLE001
        return False
    return err == 0 and bool(ok)


def input_target() -> tuple[bool, str]:
    """判断当前焦点是不是能输入文字的地方。返回 (是否粘贴, 说明)。

    判断不了时偏向“复制到剪贴板”：最坏情况只是多按一次 ⌘V，文字不会丢。
    """
    bundle = frontmost_bundle_id()
    if bundle in NO_LEARN_APPS:
        return True, f"{bundle}（终端）"
    ax_enable_for_frontmost_app()
    el = ax_focused_element()
    if el is None:
        return False, f"{bundle}：没有获得焦点的元素"
    role = _ax_get(el, AX.kAXRoleAttribute)
    subrole = _ax_get(el, AX.kAXSubroleAttribute)
    desc = f"{bundle}：{role}/{subrole}"
    if role in TEXT_ROLES or subrole in TEXT_ROLES:
        return True, desc
    if _ax_settable(el, AX.kAXValueAttribute) or _ax_settable(el, AX.kAXSelectedTextRangeAttribute):
        return True, desc + "（可编辑）"
    if _ax_get(el, "AXEditableAncestor") is not None:  # 网页里的富文本编辑区
        return True, desc + "（网页编辑区）"
    return False, desc + "（不是输入框）"


_ax_enabled_pids: set[int] = set()


def ax_enable_for_frontmost_app() -> None:
    """让 Electron 类应用（如飞书、Slack、VS Code）开放输入框内容给辅助功能接口。"""
    try:
        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        pid = int(app.processIdentifier())
    except Exception:  # noqa: BLE001
        return
    if pid in _ax_enabled_pids:
        return
    _ax_enabled_pids.add(pid)
    try:
        AX.AXUIElementSetAttributeValue(AX.AXUIElementCreateApplication(pid), "AXManualAccessibility", True)
    except Exception:  # noqa: BLE001
        pass


def _utf16_slice(s: str, start: int, end: int | None = None) -> str:
    b = s.encode("utf-16-le")
    return b[2 * start : (None if end is None else 2 * end)].decode("utf-16-le", errors="ignore")


# ---------------------------------------------------------------- 悬浮提示
class HUD:
    W, H = 220, 44

    def __init__(self) -> None:
        w, h = self.W, self.H
        panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, w, h),
            NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel,
            NSBackingStoreBuffered,
            False,
        )
        panel.setLevel_(NSStatusWindowLevel)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(NSColor.clearColor())
        panel.setHasShadow_(True)
        panel.setIgnoresMouseEvents_(True)
        panel.setHidesOnDeactivate_(False)
        panel.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorFullScreenAuxiliary
            | NSWindowCollectionBehaviorStationary
        )

        bg = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, w, h))
        bg.setWantsLayer_(True)
        bg.layer().setBackgroundColor_(NSColor.colorWithCalibratedWhite_alpha_(0.1, 0.88).CGColor())
        bg.layer().setCornerRadius_(h / 2)

        self.dot = NSView.alloc().initWithFrame_(NSMakeRect(18, (h - 14) / 2, 14, 14))
        self.dot.setWantsLayer_(True)
        self.dot.layer().setCornerRadius_(7)

        self.label = NSTextField.labelWithString_("")
        self.label.setFont_(NSFont.systemFontOfSize_weight_(14, NSFontWeightMedium))
        self.label.setTextColor_(NSColor.whiteColor())
        self.label.setFrame_(NSMakeRect(42, (h - 18) / 2, w - 52, 18))
        self.label.cell().setLineBreakMode_(4)  # 过长时末尾省略

        bg.addSubview_(self.dot)
        bg.addSubview_(self.label)
        panel.setContentView_(bg)
        self.panel = panel
        self.bg = bg
        self._token = 0
        self._live_width: int | None = None

    def _fit_width(self, *, monotonic: bool = False) -> bool:
        """按文字长度调整提示框宽度；返回宽度是否发生变化。"""
        tw = float(self.label.attributedStringValue().size().width)
        w = compute_hud_width(
            tw,
            prev_width=self._live_width if monotonic else None,
            min_width=140,
            max_width=520,
            padding=66,
            monotonic=monotonic,
        )
        self._live_width = w if monotonic else None
        changed = w != self.W
        if changed:
            self.W = w
            self.panel.setContentSize_((w, self.H))
            self.bg.setFrame_(NSMakeRect(0, 0, w, self.H))
            self.label.setFrame_(NSMakeRect(42, (self.H - 18) / 2, w - 52, 18))
        return changed

    def _place(self) -> None:
        mouse = NSEvent.mouseLocation()
        screen = NSScreen.mainScreen()
        for s in NSScreen.screens():
            if NSMouseInRect(mouse, s.frame(), False):
                screen = s
                break
        vf = screen.visibleFrame()
        x = vf.origin.x + (vf.size.width - self.W) / 2
        y = vf.origin.y + 90
        self.panel.setFrameOrigin_((x, y))

    def show(self, mode: str, text: str) -> int:
        self._token += 1
        self._live_width = None
        colors = {
            "rec": NSColor.systemRedColor(),
            "busy": NSColor.systemOrangeColor(),
            "info": NSColor.systemGrayColor(),
            "ok": NSColor.systemGreenColor(),
        }
        layer = self.dot.layer()
        layer.removeAllAnimations()
        layer.setBackgroundColor_(colors[mode].CGColor())
        if mode in ("rec", "busy"):
            anim = Quartz.CABasicAnimation.animationWithKeyPath_("opacity")
            anim.setFromValue_(1.0)
            anim.setToValue_(0.25)
            anim.setDuration_(0.6 if mode == "rec" else 0.35)
            anim.setAutoreverses_(True)
            anim.setRepeatCount_(1e9)
            layer.addAnimation_forKey_(anim, "pulse")
        self.label.setStringValue_(text)
        self._fit_width(monotonic=(mode == "rec"))
        self._place()
        self.panel.orderFrontRegardless()
        return self._token

    def update_live_text(self, text: str) -> None:
        """平滑更新录音期间的实时字幕：保持红点脉动不重启，单调扩容避免左右抖动。"""
        caption = format_hud_caption(text)
        self.label.setStringValue_(caption)
        if self._fit_width(monotonic=True):
            self._place()

    def hide(self) -> None:
        self._token += 1
        self._live_width = None
        self.dot.layer().removeAllAnimations()
        self.panel.orderOut_(None)

    def flash(self, text: str, seconds: float = 1.8, mode: str = "info") -> None:
        token = self.show(mode, text)

        def _done() -> None:
            if self._token == token:
                self.hide()

        AppHelper.callLater(seconds, _done)


# ---------------------------------------------------------------- 主控制
@dataclass(frozen=True)
class _ASRJob:
    audio: object
    sr: int
    app_name: str
    llm_enabled: bool
    bundle_id: str = ""
    is_secure: bool = False
    streaming_session: StreamingDictationSession | None = None
    streaming_tail_16k: object = None
    cursor_context: CursorContext | None = None
    screen_ocr_job: ScreenOcrJob | None = None


class Dictation:
    def __init__(self) -> None:
        self.hud = HUD()
        self.learner = Learner(
            LEARNED_FILE,
            on_promote_hotword=add_hotword,
            on_promote_replacement=add_replacement,
            promote_at=PROMOTE_AT,
            hotwords_file=HOTWORDS_FILE,
        )
        self.recent_memory = RecentConversationMemory()
        self.edit_tracker = PasteEditTracker()
        self._last_auto_hotword_prune = 0.0
        self.settings = load_settings()
        resolved_model = resolve_asr_model(self.settings, env=os.environ)
        self.coordinator = ASRJobCoordinator(
            load_model=self._load_model,
            unload_model=self._unload_model,
            idle_unload_sec=IDLE_UNLOAD_SEC,
            preload_on_start=True,
        )
        self.server: LocalASRServer | None = None
        self.recording = False
        self.pending = 0  # 正在排队/识别的任务数
        self.starting = False  # 录音引擎启动中（回声消除需要约 0.8 秒）
        self.menu_controller = None
        self.model_switcher = ASRModelSwitcher(
            initial_model=resolved_model.model_id,
            env_override=resolved_model.env_override,
            coordinator=self.coordinator,
            load_model_fn=self._load_model_weights,
            settings_path=SETTINGS_FILE,
            settings=self.settings,
            is_recording_fn=lambda: bool(self.recording or self.starting),
            # 持久化在主线程回调 _on_asr_model_switch_complete 中完成，避免与菜单开关并发读写 self.settings。
            persist_fn=lambda _mid: None,
            on_model_activated=self._on_asr_model_activated,
            on_status=lambda text: AppHelper.callAfter(self._on_asr_model_status, text),
            on_complete=lambda outcome: AppHelper.callAfter(self._on_asr_model_switch_complete, outcome),
            logger=log,
        )
        self.output_mute = OutputMuteGuard(logger=log)
        self.vad_guard = DictationVadGuard(
            normalizer=getattr(_audio_prep, "normalize_speech_loudness", None),
            logger=log,
        )
        self.recorder = None
        self.stream_session: StreamingDictationSession | None = None
        self._stream_cursor = 0
        self._stream_runtime_lock = threading.Lock()
        self._stream_runtime: StreamingRuntime | None = None
        self._stream_runtime_loaded = False
        self.cancel_start = False
        self.rec_id = 0
        self._start_bundle_id = ""
        self._cursor_context: CursorContext | None = None
        self._screen_ocr_job: ScreenOcrJob | None = None
        self._screen_ocr_perm_hint_shown = False  # 仅在 AppKit 主线程读写
        self.last_text = ""  # 最近一次识别结果，供菜单“复制上一次识别结果”使用
        self.last_pre_polish_text = ""  # 最近一次润色前原文，供菜单“复制上一次润色前原文”使用
        # Fn 键状态
        self.fn_down = False
        self.fn_combo = False
        self.tap = None
        self.status_menu_item = None
        self._prune_auto_hotwords_safely(force=True)

    @property
    def ready(self) -> bool:
        return self.coordinator.model_loaded

    @property
    def current_model(self) -> str:
        return self.model_switcher.current_model

    # ---- 录音
    def toggle(self) -> None:
        if self.starting:
            self.cancel_start = True  # 准备中又按了一次 Fn：取消这次录音
            return
        if self.recording:
            self.stop_recording()
        else:
            if self.model_switcher.is_switching:
                self.hud.flash("正在切换识别模型，请稍候…", 2.2, mode="info")
                return
            self._check_safely(final=True)
            self.start_recording()

    def start_recording(self) -> None:
        # 回声消除用“即时启动”方式：先用原始录音，语音处理在后台准备好后自动切换
        use_vp = bool(self.settings.get("echo_cancel"))
        self.starting = True
        self.cancel_start = False
        self._do_start(use_vp)

    def _do_start(self, use_vp: bool) -> None:
        auto_mute = bool(self.settings.get("auto_mute_output")) and not use_vp
        started = False
        try:
            if auto_mute:
                self.output_mute.mute_for_recording()
            rec = None
            if use_vp:
                try:
                    rec = HybridRecorder()
                    rec.start()
                except Exception:  # noqa: BLE001
                    log.exception("回声消除启动失败，改用原始录音")
                    rec = None
            if rec is None:
                try:
                    rec = RawRecorder()
                    rec.start()
                except Exception:  # noqa: BLE001
                    log.exception("打开麦克风失败")
                    self.starting = False
                    self.hud.flash("麦克风打开失败")
                    return
            self.starting = False
            if self.cancel_start:
                rec.stop()
                self.hud.hide()
                log.info("录音在准备阶段被取消")
                return
            self.recorder = rec
            self.recording = True
            started = True
        finally:
            if not started:
                self.output_mute.restore()
        self.rec_id += 1
        rid = self.rec_id
        self.hud.show("rec", "录音中")
        log.info("开始录音（%s）sr=%s", rec.name, rec.sr)
        self._start_bundle_id = frontmost_bundle_id()
        self._cursor_context = None
        self._screen_ocr_job = None
        llm_enabled = bool(self.settings.get("llm_polish"))
        screen_ocr_enabled = bool(self.settings.get("screen_ocr"))
        if llm_enabled or screen_ocr_enabled:
            self._cursor_context = self._capture_cursor_context_safely()
        if screen_ocr_enabled:
            self._screen_ocr_job = self._start_screen_ocr_safely(self._cursor_context)
        if not self.ready:
            self.coordinator.warmup()  # 边录音边加载模型

        self._stream_cursor = 0
        self.stream_session = None
        streaming_enabled = bool(self.settings.get("streaming_dictation", False))
        if should_start_streaming(streaming_enabled, rec):
            static_hotwords = load_hotwords_file(HOTWORDS_FILE)
            hotwords_ctx = " ".join(cap_asr_hotwords(static_hotwords, max_total=DEFAULT_MAX_ASR_HOTWORDS))
            ocr_job = self._screen_ocr_job
            context_provider = None
            if ocr_job is not None:
                def _stream_context_provider(
                    _base: list[str] = static_hotwords,
                    _base_ctx: str = hotwords_ctx,
                    _job: ScreenOcrJob = ocr_job,
                ) -> str:
                    res = _job.peek()
                    if res is None or not res.dynamic_hotwords:
                        return _base_ctx
                    return " ".join(
                        merge_static_and_dynamic_hotwords(
                            _base,
                            res.dynamic_hotwords,
                            max_total=DEFAULT_MAX_ASR_HOTWORDS,
                        )
                    )

                context_provider = _stream_context_provider
            with self._stream_runtime_lock:
                runtime_loaded = self._stream_runtime_loaded
                runtime = self._stream_runtime
            session = StreamingDictationSession(
                coordinator=self.coordinator,
                model_id=self.current_model,
                context=hotwords_ctx,
                context_provider=context_provider,
                runtime=runtime,
                runtime_provider=None if runtime_loaded else self._resolve_streaming_runtime_on_worker,
                on_partial=lambda text, _rid=rid: AppHelper.callAfter(self._on_streaming_partial, _rid, text),
                priority=PRIORITY_DICTATION,
                logger=log,
            )
            self.stream_session = session
            if session.active:
                AppHelper.callLater(DEFAULT_STREAM_POLL_SEC, lambda: self._poll_streaming(rid))
        elif streaming_enabled:
            log.info("回声消除冷启动拼接中，本次使用整段识别以保留回声消除效果")

        def _auto_stop() -> None:
            if self.recording and self.rec_id == rid:
                log.info("达到最长录音时间，自动结束")
                self.stop_recording()

        AppHelper.callLater(MAX_RECORD_SEC, _auto_stop)

    def _poll_streaming(self, rid: int) -> None:
        if not self.recording or self.rec_id != rid:
            return
        rec = self.recorder
        session = self.stream_session
        if rec is None or session is None or not session.active:
            return
        try:
            chunk, sr, next_cursor = rec.read_new(self._stream_cursor)
            self._stream_cursor = next_cursor
            session.push_audio(chunk, sr)
        except Exception:  # noqa: BLE001
            log.exception("流式录音轮询出错，将自动回退到整段识别")
            session.abort()
            self.stream_session = None
            return
        if self.recording and self.rec_id == rid and session.active:
            AppHelper.callLater(DEFAULT_STREAM_POLL_SEC, lambda: self._poll_streaming(rid))

    def _on_streaming_partial(self, rid: int, text: str) -> None:
        if self.recording and self.rec_id == rid:
            self.hud.update_live_text(text)

    def _capture_cursor_context_safely(self) -> CursorContext:
        try:
            if is_secure_event_input_enabled():
                log.info("光标上下文跳过：系统处于安全输入模式")
                return CursorContext(is_secure_field=True, skipped_reason="secure_event_input")
            ax_enable_for_frontmost_app()
            ctx = capture_cursor_context(logger=log)
            if not ctx.is_secure_field and not ctx.is_empty:
                log.info(
                    "已采集光标上下文（用时 %.1fms，标题=%d字，前文=%d字，选中=%d字，后文=%d字）",
                    ctx.elapsed_ms,
                    len(ctx.window_title),
                    len(ctx.before_cursor),
                    len(ctx.selected_text),
                    len(ctx.after_cursor),
                )
            return ctx
        except Exception:  # noqa: BLE001
            log.exception("采集光标上下文失败，已静默降级")
            return CursorContext(skipped_reason="ax_error")

    def _start_screen_ocr_safely(self, cursor_ctx: CursorContext | None) -> ScreenOcrJob | None:
        try:
            if cursor_ctx is not None:
                is_secure = bool(cursor_ctx.is_secure_field) or is_secure_event_input_enabled()
                if not is_secure and cursor_ctx.skipped_reason in ("not_trusted", "ax_error"):
                    is_secure = is_secure_focused_element()
                window_title = cursor_ctx.window_title
                selected_text = cursor_ctx.selected_text
            else:
                ax_enable_for_frontmost_app()
                is_secure = is_secure_focused_element()
                window_title = ""
                selected_text = ""
            return start_screen_ocr_async(
                bundle_id=frontmost_bundle_id(),
                window_title=window_title,
                selected_text=selected_text,
                is_secure_field=is_secure,
                own_pid=os.getpid(),
                secure_input_check=is_secure_event_input_enabled,
                logger=log,
            )
        except Exception:  # noqa: BLE001
            log.exception("启动后台看屏取词失败，已静默降级")
            return None

    def stop_recording(self) -> None:
        self.recording = False
        rec, self.recorder = self.recorder, None
        session, self.stream_session = self.stream_session, None
        start_bundle_id, self._start_bundle_id = self._start_bundle_id, ""
        captured_ctx, self._cursor_context = self._cursor_context, None
        screen_ocr_job, self._screen_ocr_job = self._screen_ocr_job, None
        tail_audio = np.zeros(0, dtype=np.float32)
        tail_sr = 16000
        try:
            if rec is not None and session is not None and session.active:
                try:
                    tail_audio, tail_sr, self._stream_cursor = rec.read_new(self._stream_cursor)
                except Exception:  # noqa: BLE001
                    log.exception("读取流式尾部音频出错，将回退到整段识别")
                    session.abort()
                    session = None
            audio, sr = rec.stop() if rec is not None else (np.zeros(0, dtype=np.float32), 16000)
        finally:
            self.output_mute.restore()
        dur = len(audio) / sr if sr else 0
        log.info("结束录音 %.2fs", dur)
        if dur < MIN_RECORD_SEC:
            if session is not None:
                session.abort()
            self.hud.hide()
            return
        if float(np.max(np.abs(audio))) < 1e-4:
            if session is not None:
                session.abort()
            self.hud.flash("没录到声音，请检查麦克风权限", 2.5)
            return
        tail_16k = session.prepare_finalize(tail_audio, tail_sr) if session is not None else None
        self.pending += 1
        bundle_id = frontmost_bundle_id()
        app_name = frontmost_app_name()
        # 若录音期间切换了前台应用，放弃开始录音时采集的旧窗口上下文，避免 bundle_id 与 window_title 错配。
        if start_bundle_id and bundle_id and bundle_id != start_bundle_id:
            captured_ctx = None
        llm_enabled = bool(self.settings.get("llm_polish"))
        cursor_ctx: CursorContext | None = None
        if llm_enabled or screen_ocr_job is not None:
            ax_enable_for_frontmost_app()
            secure_on_stop = is_secure_focused_element()
        else:
            secure_on_stop = is_secure_event_input_enabled()
        if secure_on_stop:
            if screen_ocr_job is not None:
                log.info("结束录音时焦点为密码框/安全输入框，放弃本次看屏上下文")
                screen_ocr_job = None
            if llm_enabled:
                log.info("结束录音时焦点为密码框/安全输入框，不发送光标上下文")
                cursor_ctx = CursorContext(is_secure_field=True, skipped_reason="secure_focus_on_stop")
        elif llm_enabled:
            if captured_ctx is not None:
                cursor_ctx = captured_ctx
            else:
                cursor_ctx = self._capture_cursor_context_safely()
            if cursor_ctx is not None and cursor_ctx.is_secure_field:
                screen_ocr_job = None
        elif captured_ctx is not None and captured_ctx.is_secure_field:
            screen_ocr_job = None
        if screen_ocr_job is not None and is_sensitive_screen_target(bundle_id=bundle_id):
            log.info("结束录音时前台为敏感应用，放弃本次看屏上下文")
            screen_ocr_job = None
        is_secure_job = bool(
            secure_on_stop
            or (cursor_ctx is not None and cursor_ctx.is_secure_field)
            or (captured_ctx is not None and captured_ctx.is_secure_field)
        )
        self.hud.show("busy", "识别中…" if self.ready else "加载模型并识别…")
        job = _ASRJob(
            audio=audio,
            sr=sr,
            app_name=app_name,
            llm_enabled=llm_enabled,
            bundle_id=bundle_id,
            is_secure=is_secure_job,
            streaming_session=session,
            streaming_tail_16k=tail_16k,
            cursor_context=cursor_ctx,
            screen_ocr_job=screen_ocr_job,
        )
        fut = self.coordinator.submit(
            lambda model_obj, _job=job: self._run_dictation_job(model_obj, _job),
            priority=PRIORITY_DICTATION,
        )

        def _on_done(done_fut, _job=job) -> None:
            text = ""
            pre_polish = ""
            empty_hint = "没有识别到内容"
            screen_ocr_no_perm = False
            resolved_window_title = ""
            try:
                outcome = done_fut.result()
                if outcome is not None:
                    text = outcome.final_text
                    pre_polish = outcome.cleaned_text or outcome.raw_text
                    if not text and getattr(outcome, "skipped_reason", None) in INTERCEPT_SKIP_REASONS:
                        empty_hint = NO_SPEECH_HUD_HINT
                peeked = None
                job_secure = self._is_job_secure(_job)
                if _job.screen_ocr_job is not None and not job_secure:
                    peeked = _job.screen_ocr_job.peek()
                    screen_ocr_no_perm = bool(peeked is not None and peeked.skipped_reason == "no_permission")
                resolved_window_title = self._resolve_job_window_title(_job, peeked)
            except Exception:  # noqa: BLE001
                log.exception("识别失败")
                empty_hint = "识别失败"
            memory_ctx = MemoryContext(
                bundle_id=_job.bundle_id,
                app_name=_job.app_name,
                window_title=resolved_window_title,
                is_secure=self._is_job_secure(_job),
            )
            AppHelper.callAfter(
                self.on_result,
                text,
                pre_polish,
                empty_hint,
                screen_ocr_no_perm,
                memory_ctx,
            )

        fut.add_done_callback(_on_done)

    # ---- 识别（单独线程，串行执行，并与本地 HTTP 转写服务共享同一份模型权重）
    def _resolve_streaming_runtime_on_worker(self) -> StreamingRuntime | None:
        """在 asr-worker 线程上懒加载 MLX 流式运行时，避免在 AppKit 主线程导入 MLX。"""
        with self._stream_runtime_lock:
            if self._stream_runtime_loaded:
                return self._stream_runtime
        rt = load_mlx_streaming_runtime()
        with self._stream_runtime_lock:
            self._stream_runtime = rt
            self._stream_runtime_loaded = True
        return rt

    def _load_model_weights(self, model_id: str):
        import mlx.core as mx
        from mlx_qwen3_asr import transcribe
        from mlx_qwen3_asr.load_models import _ModelHolder

        t0 = time.time()
        model_obj, _ = _ModelHolder.get(model_id, dtype=mx.float16)
        transcribe((np.zeros(16000, dtype=np.float32), 16000), model=model_obj)
        self._resolve_streaming_runtime_on_worker()
        log.info("模型 %s 加载完成，用时 %.1fs", model_id, time.time() - t0)
        return model_obj

    def _load_model(self):
        target_model = self.current_model
        AppHelper.callAfter(
            self.set_status,
            f"模型加载中（{format_asr_model_short_label(target_model)}）…",
        )
        try:
            model_obj, _ = self.model_switcher.load_with_offline_fallback(target_model)
            self._resolve_streaming_runtime_on_worker()
        except Exception:  # noqa: BLE001
            log.exception("模型加载失败：%s", target_model)
            AppHelper.callAfter(self.set_status, "模型加载失败，见日志")
            raise
        AppHelper.callAfter(self.set_status, READY_STATUS)
        return model_obj

    def _unload_model(self) -> None:
        import mlx.core as mx
        from mlx_qwen3_asr.load_models import _ModelHolder

        _ModelHolder.clear()
        gc.collect()
        clear = getattr(mx, "clear_cache", None) or getattr(mx.metal, "clear_cache", None)
        if callable(clear):
            clear()
        if self.model_switcher.is_switching:
            log.info("切换识别模型，已释放旧模型显存")
        else:
            log.info("闲置 %d 分钟，已释放模型", IDLE_UNLOAD_SEC // 60)
            AppHelper.callAfter(self.set_status, "空闲，模型已释放（按 Fn 自动加载）")

    def _on_asr_model_status(self, text: str) -> None:
        self.set_status(text)
        if self.model_switcher.is_switching and not self.recording and self.pending == 0:
            self.hud.show("busy", text)

    def _on_asr_model_activated(self, model_id: str) -> None:
        server = self.server
        if server is not None:
            server.set_model(model_id)
            log.info("本地共享 ASR 服务模型标识已同步更新：%s", model_id)

    def request_switch_asr_model(self, target_model: str) -> None:
        outcome, _ = self.model_switcher.request_switch(target_model)
        if outcome.status == SwitchStatus.STARTED:
            log.info("开始切换识别模型：%s -> %s", outcome.active_model, outcome.target_model)
            self.hud.show("busy", outcome.message)
            if self.menu_controller is not None:
                self.menu_controller._refresh_asr_model_menu()
            return
        if outcome.status in (
            SwitchStatus.BLOCKED_RECORDING,
            SwitchStatus.BLOCKED_ENV,
            SwitchStatus.BLOCKED_BUSY,
        ):
            log.info("拦截识别模型切换（%s）：%s", outcome.status.value, outcome.message)
            self.hud.flash(outcome.message, 2.8, mode="info")
            return
        if outcome.status == SwitchStatus.NOOP:
            self.hud.flash(outcome.message, 1.8, mode="info")

    def _on_asr_model_switch_complete(self, outcome: ModelSwitchOutcome) -> None:
        if outcome.status == SwitchStatus.SWITCHED:
            try:
                persist_asr_model(SETTINGS_FILE, self.settings, outcome.active_model)
            except OSError:
                log.exception("保存识别模型选择到 settings.json 失败")
        if self.menu_controller is not None:
            try:
                self.menu_controller._refresh_asr_model_menu()
            except Exception:  # noqa: BLE001
                log.exception("刷新识别模型菜单失败")
        if self.ready:
            self.set_status(READY_STATUS)
        else:
            self.set_status("模型加载失败，见日志")
        if outcome.status == SwitchStatus.SWITCHED:
            log.info("识别模型切换成功：%s（联网下载=%s）", outcome.active_model, outcome.downloaded)
            if not self.recording and self.pending == 0:
                self.hud.flash(outcome.message, 2.4, mode="ok")
        else:
            log.error(
                "识别模型切换失败：%s（回滚=%s，原因：%s）",
                outcome.target_model,
                outcome.rolled_back,
                outcome.error or "未知",
            )
            if not self.recording and self.pending == 0:
                self.hud.flash(outcome.message, 3.5, mode="info")

    @staticmethod
    def _is_job_secure(job: _ASRJob) -> bool:
        return bool(
            job.is_secure
            or (job.cursor_context is not None and job.cursor_context.is_secure_field)
        )

    @classmethod
    def _resolve_job_window_title(cls, job: _ASRJob, screen_res: object | None = None) -> str:
        if cls._is_job_secure(job):
            return ""
        if job.cursor_context is not None and job.cursor_context.window_title:
            return job.cursor_context.window_title
        if screen_res is not None:
            screen_title = getattr(screen_res, "window_title", "")
            if isinstance(screen_title, str) and screen_title:
                return screen_title
        return ""

    def _run_dictation_job(self, model_obj, job: _ASRJob) -> _postprocess.PostprocessResult:
        from mlx_qwen3_asr import transcribe

        static_hotwords = load_hotwords_file(HOTWORDS_FILE)
        is_secure_job = self._is_job_secure(job)
        screen_res = None
        if job.screen_ocr_job is not None and not is_secure_job:
            try:
                screen_res = job.screen_ocr_job.collect(timeout_sec=DEFAULT_OCR_COLLECT_WAIT_SEC)
            except Exception:  # noqa: BLE001
                log.exception("获取看屏取词结果失败，已忽略")
                screen_res = None
        dynamic_hotwords = screen_res.dynamic_hotwords if screen_res is not None else ()
        asr_hotwords_list = merge_static_and_dynamic_hotwords(
            static_hotwords,
            dynamic_hotwords,
            max_total=DEFAULT_MAX_ASR_HOTWORDS,
        )
        llm_hotwords_list = merge_static_and_dynamic_hotwords(static_hotwords, dynamic_hotwords)
        context_str = " ".join(asr_hotwords_list)
        screen_text = screen_res.screen_text if (screen_res is not None and screen_res.screen_text) else None

        prepared_16k = _audio_prep.prepare_batch_audio(job.audio, job.sr, normalize_loudness=False)

        def _batch_transcribe(audio_arr, audio_sr: int, ctx: str) -> str:
            if audio_sr != _audio_prep.TARGET_SAMPLE_RATE:
                audio_arr = _audio_prep.resample_to_16k(audio_arr, audio_sr)
                audio_sr = _audio_prep.TARGET_SAMPLE_RATE
            result = transcribe((audio_arr, audio_sr), model=model_obj, context=ctx)
            return (result.text or "").strip()

        guarded = self.vad_guard.transcribe_with_guards(
            prepared_16k.audio,
            prepared_16k.sample_rate,
            batch_transcribe=_batch_transcribe,
            hotwords=asr_hotwords_list,
            context_str=context_str,
            streaming_session=job.streaming_session,
            streaming_tail_16k=job.streaming_tail_16k,
            model_obj=model_obj,
        )
        if guarded.intercepted:
            return _postprocess.PostprocessResult(
                raw_text="",
                cleaned_text="",
                final_text="",
                used_llm=False,
                skipped_reason=guarded.intercept_reason or "no_speech",
            )

        eff_window_title = self._resolve_job_window_title(job, screen_res)
        secure_input_now = is_secure_event_input_enabled()

        recent_history: list[str] = []
        recent_memory = getattr(self, "recent_memory", None)
        if job.llm_enabled and not is_secure_job and not secure_input_now and recent_memory is not None:
            recent_history = recent_memory.get_recent(
                bundle_id=job.bundle_id,
                app_name=job.app_name,
                window_title=eff_window_title,
                is_secure_field=is_secure_job,
                is_secure_input=secure_input_now,
            )

        correction_hints: list[tuple[str, str]] = []
        learner = getattr(self, "learner", None)
        if job.llm_enabled and not is_secure_job and not secure_input_now and learner is not None:
            try:
                correction_hints = learner.get_soft_correction_hints()
            except Exception:  # noqa: BLE001
                log.exception("读取未转正纠错软参考失败，已忽略")

        outcome = postprocess_utterance(
            guarded.raw_text,
            hotwords=llm_hotwords_list,
            replacements=load_replacements(),
            correction_hints=correction_hints,
            recent_history=recent_history,
            llm_enabled=job.llm_enabled,
            app_name=job.app_name,
            bundle_id=job.bundle_id,
            window_title=eff_window_title or None,
            cursor_context=job.cursor_context,
            is_secure_input=secure_input_now,
            screen_text=screen_text,
            logger=log,
        )
        return outcome

    def _handle_server_transcribe(self, req: TranscribeRequest, coord: ASRJobCoordinator) -> dict:
        t0 = time.time()
        vad_fallback_reason: str | None = None
        if req.use_vad and _vad_transcribe is not None:
            try:
                payload = _vad_transcribe.run_mlx_vad_with_shared_model(
                    req.audio_path,
                    model=self.current_model,
                    language=req.language,
                    hotwords_context=req.context,
                    return_timestamps=req.return_timestamps,
                    diarize=req.diarize,
                    num_speakers=req.num_speakers,
                    replacement_rules=req.replacement_rules,
                    run_on_worker=lambda fn: coord.submit(fn, priority=PRIORITY_EXTERNAL).result(),
                )
                log.info("本地服务 VAD 转写 %s 完成，用时 %.2fs", req.audio_path.name, time.time() - t0)
                return payload
            except _vad_transcribe.VadUnavailableError as exc:
                vad_fallback_reason = str(exc)
                log.warning("本地服务 Silero VAD 不可用（%s），自动回退到默认切分", vad_fallback_reason)
        elif req.use_vad:
            vad_fallback_reason = "本地语音输入 App 未安装 vad_transcribe 模块"

        def _direct_transcribe(model_obj) -> dict:
            import mlx.core as mx
            from mlx_qwen3_asr import transcribe
            from mlx_qwen3_asr.writers import write_json, write_srt, write_tsv, write_txt, write_vtt

            res = transcribe(
                str(req.audio_path),
                model=model_obj,
                context=req.context,
                language=req.language,
                return_timestamps=req.return_timestamps,
                diarize=req.diarize,
                diarization_num_speakers=req.num_speakers,
                return_chunks=True,
            )
            writers_rt = {
                "write_json": write_json,
                "write_txt": write_txt,
                "write_srt": write_srt,
                "write_vtt": write_vtt,
                "write_tsv": write_tsv,
            }
            if _vad_transcribe is not None:
                formats = _vad_transcribe.render_vad_formats(
                    writers_rt, res, return_timestamps=req.return_timestamps
                )
            else:
                formats = {}
                with tempfile.TemporaryDirectory(prefix="qwen-asr-formats-") as tmp_dir:
                    out = Path(tmp_dir)
                    write_json(res, str(out / "output.json"))
                    formats["json"] = (out / "output.json").read_text(encoding="utf-8")
                    if req.return_timestamps:
                        write_txt(res, str(out / "output.txt"))
                        formats["txt"] = (out / "output.txt").read_text(encoding="utf-8")
                        if res.segments:
                            write_srt(res, str(out / "output.srt"))
                            write_vtt(res, str(out / "output.vtt"))
                            write_tsv(res, str(out / "output.tsv"))
                            formats["srt"] = (out / "output.srt").read_text(encoding="utf-8")
                            formats["vtt"] = (out / "output.vtt").read_text(encoding="utf-8")
                            formats["tsv"] = (out / "output.tsv").read_text(encoding="utf-8")
                        else:
                            formats["srt"] = ""
                            formats["vtt"] = "WEBVTT\n\n"
                            formats["tsv"] = "start\tend\ttext\n"
            gc.collect()
            clear = getattr(mx, "clear_cache", None) or getattr(mx.metal, "clear_cache", None)
            if callable(clear):
                clear()
            return {
                "text": res.text,
                "language": res.language,
                "segments": res.segments,
                "chunks": res.chunks,
                "speaker_segments": res.speaker_segments,
                "finish_reason": res.finish_reason,
                "truncated": bool(res.truncated),
                "used_vad": False,
                "vad_fallback_reason": vad_fallback_reason,
                "formats": formats,
            }

        payload = coord.submit(_direct_transcribe, priority=PRIORITY_EXTERNAL).result()
        log.info("本地服务转写 %s 完成，用时 %.2fs", req.audio_path.name, time.time() - t0)
        return payload

    @staticmethod
    def _has_module(name: str) -> bool:
        try:
            return importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            return False

    def start_services(self) -> None:
        self.coordinator.start()
        if not SERVER_ENABLED:
            log.info("本地 ASR HTTP 服务已通过环境变量禁用")
            return
        vad_ok = _vad_transcribe is not None and self._has_module("onnxruntime")
        diarize_ok = self._has_module("pyannote.audio")
        try:
            server = LocalASRServer(
                model=self.current_model,
                coordinator=self.coordinator,
                transcribe_handler=self._handle_server_transcribe,
                port=SERVER_PORT,
                fallback_ephemeral=True,
                discovery_path=default_discovery_path(),
                vad_available=vad_ok,
                diarize_available=diarize_ok,
            )
            server.start()
            self.server = server
            log.info("本地共享 ASR 服务已启动：%s（VAD=%s, diarize=%s）", server.base_url, vad_ok, diarize_ok)
        except Exception:  # noqa: BLE001
            log.exception("启动本地共享 ASR 服务失败（不影响语音输入）")

    def stop_services(self) -> None:
        try:
            self.output_mute.restore()
        except Exception:  # noqa: BLE001
            log.exception("恢复系统输出静音状态出错")
        session, self.stream_session = self.stream_session, None
        self._screen_ocr_job = None
        if session is not None:
            session.abort()
        server, self.server = self.server, None
        if server is not None:
            try:
                server.stop(timeout=2.0)
            except Exception:  # noqa: BLE001
                log.exception("停止本地共享 ASR 服务出错")
        try:
            self.coordinator.stop(timeout=2.0)
        except Exception:  # noqa: BLE001
            log.exception("停止 ASR 工作线程出错")
        try:
            close_dictation_llm_client()
        except Exception:  # noqa: BLE001
            log.exception("关闭大模型校对连接出错")
        recent_memory = getattr(self, "recent_memory", None)
        if recent_memory is not None:
            recent_memory.clear()
        edit_tracker = getattr(self, "edit_tracker", None)
        if edit_tracker is not None:
            edit_tracker.clear()

    def _prune_auto_hotwords_safely(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_auto_hotword_prune) < AUTO_HOTWORD_PRUNE_INTERVAL_SEC:
            return
        self._last_auto_hotword_prune = now
        try:
            self.learner.prune_stale_auto_hotwords(
                hotwords_file=HOTWORDS_FILE,
                max_idle_days=DEFAULT_AUTO_HOTWORD_IDLE_DAYS,
            )
        except Exception:  # noqa: BLE001
            log.exception("自动学习热词定期瘦身失败（不影响使用）")

    def mark_screen_ocr_perm_hint_shown(self) -> None:
        """在主线程标记本轮运行已提示过「屏幕录制」权限引导。"""
        self._screen_ocr_perm_hint_shown = True

    def on_result(
        self,
        text: str,
        raw_before_polish: str = "",
        empty_hint: str = "没有识别到内容",
        screen_ocr_no_permission: bool = False,
        memory_ctx: MemoryContext | None = None,
    ) -> None:
        self.pending -= 1
        if not self.recording and self.pending == 0:
            self.hud.hide()
        if not text:
            if not self.recording and empty_hint:
                self.hud.flash(empty_hint)
            return
        self.last_text = text
        self.last_pre_polish_text = raw_before_polish or text
        # 粘贴永远放在学习之前，学习相关的任何问题都不能影响粘贴；
        # 缺少辅助功能权限或粘贴异常时，保留文字在剪贴板中以便手动 ⌘V。
        delivery = deliver_text(
            text,
            detect_target=input_target,
            can_post_event=can_post_paste_event,
            paste_fn=paste_text,
            copy_fn=copy_text,
            logger=log,
        )
        # 短期对话记忆（纯内存）与自动学习热词命中统计：严格遵守密码框/安全输入/敏感应用隐私边界
        ctx = memory_ctx if memory_ctx is not None else MemoryContext(
            bundle_id=frontmost_bundle_id(),
            app_name=frontmost_app_name(),
            window_title="",
            is_secure=False,
        )
        secure_now = bool(ctx.is_secure) or is_secure_event_input_enabled() or is_secure_focused_element()
        is_sensitive_now = is_sensitive_memory_context(
            bundle_id=ctx.bundle_id,
            app_name=ctx.app_name,
            window_title=ctx.window_title,
            is_secure_field=secure_now,
            is_secure_input=secure_now,
        )
        if not is_sensitive_now:
            try:
                recent_memory = getattr(self, "recent_memory", None)
                if recent_memory is not None:
                    recent_memory.record(
                        text,
                        bundle_id=ctx.bundle_id,
                        app_name=ctx.app_name,
                        window_title=ctx.window_title,
                        is_secure_field=secure_now,
                        is_secure_input=secure_now,
                    )
            except Exception:  # noqa: BLE001
                log.exception("写入短期对话记忆失败（不影响使用）")
            try:
                hit_sample = (
                    f"{raw_before_polish}\n{text}"
                    if raw_before_polish and raw_before_polish != text
                    else text
                )
                self.learner.record_hotword_hits(hit_sample, hotwords_file=HOTWORDS_FILE)
                self._prune_auto_hotwords_safely(force=False)
            except Exception:  # noqa: BLE001
                log.exception("更新自动热词命中记录失败（不影响使用）")

        if delivery.method != "pasted":
            if not self.recording and delivery.flash_text:
                self.hud.flash(delivery.flash_text, delivery.flash_seconds, mode=delivery.flash_mode)
            return
        if (
            screen_ocr_no_permission
            and self.settings.get("screen_ocr", True)
            and not self._screen_ocr_perm_hint_shown
            and not self.recording
            and self.pending == 0
        ):
            self.mark_screen_ocr_perm_hint_shown()
            self.hud.flash(SCREEN_RECORDING_HUD_HINT, 4.0, mode="info")
        AppHelper.callLater(0.4, lambda: self._track_safely(text))

    # ---- 粘贴后读回输入框，记录位置，用于之后对比用户的修改
    def _track_safely(self, text: str) -> None:
        try:
            self.track_paste(text)
        except Exception:  # noqa: BLE001
            log.exception("记录粘贴位置失败（不影响使用）")

    def track_paste(self, text: str) -> None:
        self.edit_tracker.clear()
        bundle = frontmost_bundle_id()
        if bundle in NO_LEARN_APPS:
            return
        if is_secure_event_input_enabled():
            log.info("系统处于安全输入模式，跳过自动学习回读")
            return
        ax_enable_for_frontmost_app()
        el = ax_focused_element()
        skip, reason = should_skip_auto_learning(
            bundle_id=bundle,
            no_learn_apps=NO_LEARN_APPS,
            element=el,
        )
        if skip:
            log.info("当前焦点为密码框/受保护输入（%s），跳过自动学习回读", reason)
            return
        after = ax_text(el)
        if after is None or len(after) > 200_000:
            log.info("%s 的输入框不支持读取内容，本次不参与自动学习", bundle)
            return
        seq = self.edit_tracker.start(el, text, after, bundle_id=bundle)
        if seq is None:
            log.info("%s 读回的内容里找不到刚粘贴的文字，本次不参与自动学习", bundle)
            return
        last_idx = len(LEARN_CHECK_DELAYS) - 1
        for idx, delay in enumerate(LEARN_CHECK_DELAYS):
            is_final = idx == last_idx
            AppHelper.callLater(
                delay,
                lambda _seq=seq, _final=is_final: self._check_safely(_seq, final=_final),
            )

    def _check_safely(self, only_id: int | None = None, *, final: bool = False) -> None:
        try:
            self.check_pending_edit(only_id, final=final)
        except Exception:  # noqa: BLE001
            log.exception("检查修改失败（不影响使用）")

    def check_pending_edit(self, only_id: int | None = None, *, final: bool = False) -> None:
        res = self.edit_tracker.check(
            only_id,
            is_secure=lambda el: is_secure_focused_element(el),
            read_text=lambda el: ax_text(el),
            extract_fn=extract_corrections,
            final=final,
        )
        if res.status == PasteCheckStatus.SECURE_SKIPPED:
            log.info("输入框当前处于安全输入状态，跳过自动学习回读")
            return
        if res.status == PasteCheckStatus.OUTSIDE_CHANGED:
            log.info("输入框里粘贴区域以外的内容也变了，跳过本次学习")
            return
        if res.status == PasteCheckStatus.CLEARED:
            log.info("输入框内容已清空（可能已发送），结束本次自动学习追踪")
            return
        if res.status != PasteCheckStatus.CAPTURED:
            return
        log.info("检测到修改：%r → %r；纠错候选：%s", res.pasted, res.edited, list(res.corrections))
        learned: list[str] = []
        for wrong, right in res.corrections:
            if self.learner.observe(wrong, right):
                term = sanitize_hotword(right)
                if term and term not in learned:
                    learned.append(term)
        if learned and not self.recording and self.pending == 0:
            self.hud.flash("已学会：" + "、".join(learned), 2.5, mode="ok")

    # ---- Fn+Shift：选中文字加入热词
    def add_selected_hotword(self) -> None:
        if is_secure_event_input_enabled():
            log.info("系统处于安全输入模式，跳过选中加入热词")
            return
        try:
            el = ax_focused_element()
            if el is not None and is_secure_focused_element(el):
                log.info("当前焦点为密码框，跳过选中加入热词")
                return
            sel = ax_selected_text(el)
        except Exception:  # noqa: BLE001
            log.exception("读取选中文字失败，改用复制")
            sel = None
        if sel and sel.strip():
            self._finish_add_hotword(sel)
        else:
            copy_selection(self._finish_add_hotword)

    def _finish_add_hotword(self, text: str | None) -> None:
        term = sanitize_hotword(text or "")
        if not term or len(term) > MAX_MANUAL_HOTWORD_LEN:
            self.hud.flash(f"请先选中一个词（{MAX_MANUAL_HOTWORD_LEN} 字以内）", 2.2)
            return
        if add_hotword(term):
            try:
                self.learner.record_auto_hotword_added(term, source="manual_hotkey")
            except Exception:  # noqa: BLE001
                log.exception("记录手动加入自动区热词时间失败")
            self.hud.flash(f"已加入热词：{term}", 2.0, mode="ok")
        else:
            self.hud.flash(f"热词已存在：{term}", 2.0)

    # ---- Fn 键监听
    def install_tap(self) -> None:
        if self.tap is not None:
            return
        mask = Quartz.CGEventMaskBit(Quartz.kCGEventFlagsChanged) | Quartz.CGEventMaskBit(
            Quartz.kCGEventKeyDown
        )
        tap = Quartz.CGEventTapCreate(
            Quartz.kCGSessionEventTap,
            Quartz.kCGHeadInsertEventTap,
            Quartz.kCGEventTapOptionListenOnly,
            mask,
            _tap_callback,
            None,
        )
        if tap is None:
            log.warning("无法监听键盘，等待“输入监控”权限…")
            self.set_status("需要“输入监控”权限")
            AppHelper.callLater(3.0, self.install_tap)
            return
        src = Quartz.CFMachPortCreateRunLoopSource(None, tap, 0)
        Quartz.CFRunLoopAddSource(Quartz.CFRunLoopGetCurrent(), src, Quartz.kCFRunLoopCommonModes)
        Quartz.CGEventTapEnable(tap, True)
        self.tap = tap
        log.info("Fn 键监听已启动")

    def handle_event(self, etype, event) -> None:
        if etype in (Quartz.kCGEventTapDisabledByTimeout, Quartz.kCGEventTapDisabledByUserInput):
            if self.tap is not None:
                Quartz.CGEventTapEnable(self.tap, True)
            return
        if etype == Quartz.kCGEventKeyDown:
            if self.fn_down:
                self.fn_combo = True
            return
        if etype != Quartz.kCGEventFlagsChanged:
            return
        keycode = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
        flags = Quartz.CGEventGetFlags(event)
        fn = bool(flags & Quartz.kCGEventFlagMaskSecondaryFn)
        shift = bool(flags & Quartz.kCGEventFlagMaskShift)
        if keycode == FN_KEYCODE:
            if fn and not self.fn_down:
                self.fn_down = True
                self.fn_combo = False
                if shift:  # 先按住 Shift 再按 Fn
                    self.fn_combo = True
                    AppHelper.callAfter(self.add_selected_hotword)
            elif not fn and self.fn_down:
                self.fn_down = False
                if not self.fn_combo:
                    AppHelper.callAfter(self.toggle)
        elif self.fn_down:
            if not self.fn_combo and shift and keycode in SHIFT_KEYCODES:  # 先按住 Fn 再按 Shift
                AppHelper.callAfter(self.add_selected_hotword)
            self.fn_combo = True

    # ---- 菜单栏
    def set_status(self, text: str) -> None:
        if self.status_menu_item is not None:
            self.status_menu_item.setTitle_(f"Qwen 语音输入：{text}")


def can_post_paste_event() -> bool:
    """检查当前进程是否有辅助功能（PostEvent）权限发送模拟按键。"""
    try:
        return bool(Quartz.CGPreflightPostEventAccess())
    except Exception:  # noqa: BLE001
        return False


def _post_cmd_key(keycode: int) -> None:
    src = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)
    for down in (True, False):
        ev = Quartz.CGEventCreateKeyboardEvent(src, keycode, down)
        Quartz.CGEventSetFlags(ev, Quartz.kCGEventFlagMaskCommand)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def _save_clipboard(pb) -> list[dict]:
    saved = []
    for item in pb.pasteboardItems() or []:
        d = {}
        for t in item.types() or []:
            data = item.dataForType_(t)
            if data is not None:
                d[t] = data
        if d:
            saved.append(d)
    return saved


def _restore_clipboard(pb, saved: list[dict]) -> None:
    pb.clearContents()
    items = []
    for d in saved:
        it = NSPasteboardItem.alloc().init()
        for t, data in d.items():
            it.setData_forType_(data, t)
        items.append(it)
    if items:
        pb.writeObjects_(items)


def paste_text(text: str) -> None:
    pb = NSPasteboard.generalPasteboard()
    saved = _save_clipboard(pb)
    pb.clearContents()
    pb.setString_forType_(text, NSPasteboardTypeString)
    change = pb.changeCount()
    _post_cmd_key(9)  # Cmd+V

    def restore() -> None:
        if pb.changeCount() == change and saved:
            _restore_clipboard(pb, saved)

    AppHelper.callLater(CLIPBOARD_RESTORE_DELAY, restore)


def copy_text(text: str) -> None:
    """放进剪贴板，不恢复原内容（用户要自己粘贴）。"""
    pb = NSPasteboard.generalPasteboard()
    pb.clearContents()
    pb.setString_forType_(text, NSPasteboardTypeString)


def copy_selection(callback) -> None:
    """读不到选中文字时的备用方案：模拟 Cmd+C，读剪贴板后恢复原内容。"""
    pb = NSPasteboard.generalPasteboard()
    saved = _save_clipboard(pb)
    before = pb.changeCount()
    _post_cmd_key(8)  # Cmd+C

    def finish() -> None:
        text = pb.stringForType_(NSPasteboardTypeString) if pb.changeCount() != before else None
        if pb.changeCount() != before and saved:
            _restore_clipboard(pb, saved)
        callback(str(text) if text else None)

    AppHelper.callLater(0.25, finish)


def open_screen_recording_settings() -> None:
    """打开 macOS「系统设置 → 隐私与安全性 → 屏幕录制」页面（异常静默忽略）。"""
    try:
        subprocess.Popen(
            ["/usr/bin/open", SCREEN_RECORDING_SETTINGS_URL],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        log.exception("无法打开系统屏幕录制权限设置页")


class MenuController(NSObject):
    def _refresh_asr_model_menu(self) -> None:
        menu_item = getattr(self, "asr_model_menu_item", None)
        submenu = getattr(self, "asr_model_submenu", None)
        if menu_item is None or submenu is None or DICT is None:
            return
        submenu_title, entries = build_asr_model_menu_entries(
            DICT.current_model,
            env_override=DICT.model_switcher.env_override,
            switching_to=DICT.model_switcher.switching_to,
        )
        menu_item.setTitle_(submenu_title)
        submenu.removeAllItems()
        for entry in entries:
            if entry.enabled and entry.model_id is not None:
                mi = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                    entry.title, "selectASRModel:", ""
                )
                mi.setTarget_(self)
                mi.setRepresentedObject_(entry.model_id)
                mi.setState_(1 if entry.checked else 0)
                mi.setEnabled_(True)
            else:
                mi = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                    entry.title, None, ""
                )
                mi.setState_(1 if entry.checked else 0)
                mi.setEnabled_(False)
            submenu.addItem_(mi)

    def _refresh_profile_menu(self) -> None:
        menu_item = getattr(self, "profile_menu_item", None)
        submenu = getattr(self, "profile_submenu", None)
        if menu_item is None or submenu is None:
            return
        submenu_title, entries = build_profile_menu_entries(LLM_CONFIG_FILE)
        menu_item.setTitle_(submenu_title)
        submenu.removeAllItems()
        for entry in entries:
            if entry.enabled and entry.profile_name is not None:
                mi = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                    entry.title, "selectLLMProfile:", ""
                )
                mi.setTarget_(self)
                mi.setRepresentedObject_(entry.profile_name)
                mi.setState_(1 if entry.checked else 0)
                mi.setEnabled_(True)
            else:
                mi = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                    entry.title, None, ""
                )
                mi.setEnabled_(False)
            submenu.addItem_(mi)

    def _refresh_screen_ocr_menu(self) -> None:
        item = getattr(self, "screen_ocr_item", None)
        auth_item = getattr(self, "screen_ocr_auth_item", None)
        if DICT is None:
            return
        enabled = bool(DICT.settings.get("screen_ocr", True))
        permitted = has_screen_capture_permission()
        if item is not None:
            item.setState_(1 if enabled else 0)
            item.setTitle_(format_screen_ocr_menu_title(enabled, permitted))
        if auth_item is not None:
            auth_item.setHidden_(not (enabled and not permitted))

    def menuWillOpen_(self, menu) -> None:
        try:
            self._refresh_asr_model_menu()
        except Exception:  # noqa: BLE001
            log.exception("刷新识别模型菜单失败")
        try:
            self._refresh_profile_menu()
        except Exception:  # noqa: BLE001
            log.exception("刷新大模型方案菜单失败")
        try:
            self._refresh_screen_ocr_menu()
        except Exception:  # noqa: BLE001
            log.exception("刷新看屏取词菜单失败")

    def selectASRModel_(self, sender) -> None:
        model_id = str(sender.representedObject() or "").strip()
        if DICT is not None and model_id:
            DICT.request_switch_asr_model(model_id)

    def selectLLMProfile_(self, sender) -> None:
        profile_name = str(sender.representedObject() or "").strip()
        try:
            info = set_active_llm_profile(profile_name, config_path=LLM_CONFIG_FILE)
        except Exception as exc:  # noqa: BLE001
            log.exception("切换大模型校对方案失败：%s", profile_name)
            DICT.hud.flash(f"切换模型失败：{exc}", 2.8)
            self._refresh_profile_menu()
            return
        self._refresh_profile_menu()
        log.info("切换大模型校对方案：%s（%s）", info.name, info.model or "未填写模型")
        if info.has_api_key:
            label = f"{info.name}（{info.model}）" if info.model else info.name
            DICT.hud.flash(f"已切换校对模型：{label}", 2.2, mode="ok")
        else:
            DICT.hud.flash(f"已切换到 {info.name}（尚未填写 api_key）", 2.8, mode="info")

    def openHotwords_(self, sender) -> None:
        NSWorkspace.sharedWorkspace().openFile_withApplication_(str(HOTWORDS_FILE), "TextEdit")

    def openReplacements_(self, sender) -> None:
        NSWorkspace.sharedWorkspace().openFile_withApplication_(str(REPLACEMENTS_FILE), "TextEdit")

    def openLLMConfig_(self, sender) -> None:
        try:
            path = ensure_llm_config_file(LLM_CONFIG_FILE)
        except OSError:
            log.exception("初始化大模型配置文件失败")
            DICT.hud.flash("无法创建大模型配置文件，见日志", 2.5)
            return
        NSWorkspace.sharedWorkspace().openFile_withApplication_(str(path), "TextEdit")

    def _sync_audio_mode_menu_states(self) -> None:
        auto_mute_item = getattr(self, "auto_mute_item", None)
        if auto_mute_item is not None:
            auto_mute_item.setState_(1 if DICT.settings.get("auto_mute_output") else 0)
        echo_cancel_item = getattr(self, "echo_cancel_item", None)
        if echo_cancel_item is not None:
            echo_cancel_item.setState_(1 if DICT.settings.get("echo_cancel") else 0)

    def toggleAutoMuteOutput_(self, sender) -> None:
        was_echo_cancel = bool(DICT.settings.get("echo_cancel"))
        on = _toggle_setting(SETTINGS_FILE, DICT.settings, "auto_mute_output")
        sender.setState_(1 if on else 0)
        self._sync_audio_mode_menu_states()
        if on and was_echo_cancel:
            release_warm_vp()
        if not on:
            DICT.output_mute.restore()
        log.info(
            "录音时自动静音外放：%s（回声消除+降噪：%s）",
            "开" if on else "关",
            "开" if DICT.settings.get("echo_cancel") else "关",
        )

    def toggleEchoCancel_(self, sender) -> None:
        on = _toggle_setting(SETTINGS_FILE, DICT.settings, "echo_cancel")
        sender.setState_(1 if on else 0)
        self._sync_audio_mode_menu_states()
        if on:
            DICT.output_mute.restore()
        else:
            release_warm_vp()
        log.info(
            "回声消除+降噪：%s（录音时自动静音外放：%s）",
            "开" if on else "关",
            "开" if DICT.settings.get("auto_mute_output") else "关",
        )

    def toggleLLMPolish_(self, sender) -> None:
        on = _toggle_setting(SETTINGS_FILE, DICT.settings, "llm_polish")
        sender.setState_(1 if on else 0)
        if not on:
            close_dictation_llm_client()
        log.info("大模型校对：%s", "开" if on else "关")

    def toggleStreamingDictation_(self, sender) -> None:
        on = _toggle_setting(SETTINGS_FILE, DICT.settings, "streaming_dictation")
        sender.setState_(1 if on else 0)
        log.info("流式实时识别：%s", "开" if on else "关")

    def toggleScreenOcr_(self, sender) -> None:
        on = _toggle_setting(SETTINGS_FILE, DICT.settings, "screen_ocr")
        sender.setState_(1 if on else 0)
        log.info("看屏取词：%s", "开" if on else "关")
        if on:
            permitted = has_screen_capture_permission()
            if not permitted:
                log.info("已开启看屏取词，但缺少「屏幕录制」权限，发起一次系统授权请求并提示用户")
                request_screen_capture_permission()
                DICT.mark_screen_ocr_perm_hint_shown()
                DICT.hud.flash(SCREEN_RECORDING_HUD_HINT, 4.0, mode="info")
            sender.setTitle_(format_screen_ocr_menu_title(True, permitted))
        else:
            sender.setTitle_(format_screen_ocr_menu_title(False, True))
        self._refresh_screen_ocr_menu()

    def requestScreenOcrPermission_(self, sender) -> None:
        log.info("用户从菜单触发「屏幕录制」权限授权引导")
        granted = request_screen_capture_permission()
        DICT.mark_screen_ocr_perm_hint_shown()
        if not granted:
            open_screen_recording_settings()
            DICT.hud.flash("请在系统设置勾选 QwenDictation 后重启语音输入", 4.5, mode="info")
        else:
            DICT.hud.flash("「屏幕录制」权限已就绪", 2.2, mode="ok")
        self._refresh_screen_ocr_menu()

    def _copy_and_flash(self, text: str, label: str) -> None:
        if text:
            copy_text(text)
            DICT.hud.flash(f"已复制{label}，按 ⌘V 粘贴", 2.5, mode="ok")
        else:
            DICT.hud.flash("还没有识别结果", 1.8)

    def copyLast_(self, sender) -> None:
        self._copy_and_flash(DICT.last_text, "上一次识别结果")

    def copyLastRaw_(self, sender) -> None:
        self._copy_and_flash(DICT.last_pre_polish_text, "上一次润色前原文")

    def openLog_(self, sender) -> None:
        NSWorkspace.sharedWorkspace().openFile_withApplication_(str(LOG_FILE), "Console")

    def restart_(self, sender) -> None:
        _restart_app("通过菜单重启")

    def quit_(self, sender) -> None:
        log.info("退出")
        if DICT is not None:
            DICT.stop_services()
        NSApplication.sharedApplication().terminate_(None)


class AppDelegate(NSObject):
    def applicationWillTerminate_(self, notification) -> None:
        log.info("收到系统退出通知（applicationWillTerminate）")
        if DICT is not None:
            DICT.stop_services()


DICT: Dictation | None = None
_KEEP = None


def _tap_callback(proxy, etype, event, refcon):
    try:
        DICT.handle_event(etype, event)
    except Exception:  # noqa: BLE001
        log.exception("键盘事件处理出错")
    return event


def _restart_app(reason: str) -> None:
    try:
        if not APP_BUNDLE.is_dir():
            raise FileNotFoundError(APP_BUNDLE)
        subprocess.Popen(
            [
                "/bin/sh", "-c",
                'while kill -0 "$1" 2>/dev/null; do /bin/sleep 0.1; done; '
                'exec /usr/bin/open -n -a "$2"',
                "qwen-dictation-restart", str(os.getpid()), str(APP_BUNDLE),
            ],
            stdin=subprocess.DEVNULL,
            stdout=_log_fh,
            stderr=_log_fh,
            start_new_session=True,
        )
    except OSError:
        log.exception("无法重启 Qwen 语音输入")
        DICT.hud.flash("重启失败，请查看日志", 2.5)
        return
    log.info("%s", reason)
    if DICT is not None:
        DICT.stop_services()
    # 录音驱动可能卡在关闭流程。退出进程，让系统释放麦克风。
    os._exit(0)


def _wait_permissions_then_restart() -> None:
    """权限授予后键盘监听需要重启进程才生效：检测到全部授予就自动重启。"""
    if Quartz.CGPreflightListenEventAccess() and Quartz.CGPreflightPostEventAccess():
        _restart_app("权限已授予，自动重启")
        return
    AppHelper.callLater(2.0, _wait_permissions_then_restart)


def main() -> None:
    global DICT, _KEEP
    ensure_config_files()

    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)

    DICT = Dictation()
    log.info("启动，模型 %s（环境变量覆写=%s）", DICT.current_model, DICT.model_switcher.env_override)
    app_delegate = AppDelegate.alloc().init()
    app.setDelegate_(app_delegate)

    # 菜单栏图标
    status_item = NSStatusBar.systemStatusBar().statusItemWithLength_(NSVariableStatusItemLength)
    img = NSImage.imageWithSystemSymbolName_accessibilityDescription_("mic", "Qwen 语音输入")
    if img is not None:
        img.setTemplate_(True)
        status_item.button().setImage_(img)
    else:
        status_item.button().setTitle_("🎙")
    controller = MenuController.alloc().init()
    DICT.menu_controller = controller
    menu = NSMenu.alloc().init()
    menu.setDelegate_(controller)
    DICT.status_menu_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
        "Qwen 语音输入：模型加载中…", None, ""
    )
    DICT.status_menu_item.setEnabled_(False)
    menu.addItem_(DICT.status_menu_item)
    menu.addItem_(NSMenuItem.separatorItem())
    asr_model_menu_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
        "切换识别模型", None, ""
    )
    asr_model_submenu = NSMenu.alloc().init()
    asr_model_submenu.setAutoenablesItems_(False)
    asr_model_submenu.setDelegate_(controller)
    asr_model_menu_item.setSubmenu_(asr_model_submenu)
    controller.asr_model_menu_item = asr_model_menu_item
    controller.asr_model_submenu = asr_model_submenu
    controller._refresh_asr_model_menu()
    menu.addItem_(asr_model_menu_item)
    auto_mute_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
        "录音时自动静音外放", "toggleAutoMuteOutput:", ""
    )
    auto_mute_item.setTarget_(controller)
    auto_mute_item.setState_(1 if DICT.settings.get("auto_mute_output") else 0)
    controller.auto_mute_item = auto_mute_item
    menu.addItem_(auto_mute_item)
    ec = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
        "回声消除+降噪", "toggleEchoCancel:", ""
    )
    ec.setTarget_(controller)
    ec.setState_(1 if DICT.settings.get("echo_cancel") else 0)
    controller.echo_cancel_item = ec
    menu.addItem_(ec)
    llm_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
        "大模型校对（可选联网）", "toggleLLMPolish:", ""
    )
    llm_item.setTarget_(controller)
    llm_item.setState_(1 if DICT.settings.get("llm_polish") else 0)
    menu.addItem_(llm_item)
    profile_menu_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
        "切换校对模型", None, ""
    )
    profile_submenu = NSMenu.alloc().init()
    profile_submenu.setAutoenablesItems_(False)
    profile_submenu.setDelegate_(controller)
    profile_menu_item.setSubmenu_(profile_submenu)
    controller.profile_menu_item = profile_menu_item
    controller.profile_submenu = profile_submenu
    controller._refresh_profile_menu()
    menu.addItem_(profile_menu_item)
    stream_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
        "流式实时识别（边说边出字）", "toggleStreamingDictation:", ""
    )
    stream_item.setTarget_(controller)
    stream_item.setState_(1 if DICT.settings.get("streaming_dictation", False) else 0)
    menu.addItem_(stream_item)
    screen_ocr_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
        "看屏取词", "toggleScreenOcr:", ""
    )
    screen_ocr_item.setTarget_(controller)
    controller.screen_ocr_item = screen_ocr_item
    menu.addItem_(screen_ocr_item)
    screen_ocr_auth_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
        SCREEN_OCR_AUTH_MENU_TITLE, "requestScreenOcrPermission:", ""
    )
    screen_ocr_auth_item.setTarget_(controller)
    controller.screen_ocr_auth_item = screen_ocr_auth_item
    controller._refresh_screen_ocr_menu()
    menu.addItem_(screen_ocr_auth_item)
    menu.addItem_(NSMenuItem.separatorItem())
    for title, action in (
        ("复制上一次识别结果", "copyLast:"),
        ("复制上一次润色前原文", "copyLastRaw:"),
        ("编辑热词…", "openHotwords:"),
        ("编辑替换规则…", "openReplacements:"),
        ("编辑大模型配置…", "openLLMConfig:"),
        ("查看日志", "openLog:"),
    ):
        mi = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, action, "")
        mi.setTarget_(controller)
        menu.addItem_(mi)
    menu.addItem_(NSMenuItem.separatorItem())
    for title, action in (("重启 Qwen 语音输入", "restart:"), ("退出", "quit:")):
        mi = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, action, "")
        mi.setTarget_(controller)
        menu.addItem_(mi)
    status_item.setMenu_(menu)
    _KEEP = (status_item, controller, menu, asr_model_submenu, profile_submenu, app_delegate)  # 防止被回收

    # 权限：输入监控（监听 Fn）、辅助功能（模拟粘贴、读输入框）
    if not Quartz.CGPreflightListenEventAccess():
        Quartz.CGRequestListenEventAccess()
    if not Quartz.CGPreflightPostEventAccess():
        Quartz.CGRequestPostEventAccess()
    screen_perm = has_screen_capture_permission()
    log.info(
        "权限：输入监控=%s 辅助功能=%s 读输入框=%s 屏幕录制=%s",
        Quartz.CGPreflightListenEventAccess(),
        Quartz.CGPreflightPostEventAccess(),
        bool(AX.AXIsProcessTrusted()),
        screen_perm,
    )
    if DICT.settings.get("screen_ocr", True) and not screen_perm:
        log.info(
            "「看屏取词」已默认开启，但尚未授予 macOS「屏幕录制」权限，当前将平滑降级跳过截屏；"
            "请在「系统设置 → 隐私与安全性 → 屏幕录制」中勾选 QwenDictation 后重启以启用。"
        )

    DICT.install_tap()
    DICT.start_services()
    atexit.register(DICT.stop_services)
    install_shutdown_handlers(DICT.stop_services, logger=log)
    if not (Quartz.CGPreflightListenEventAccess() and Quartz.CGPreflightPostEventAccess()):
        DICT.set_status("请在系统设置里授予权限")
        AppHelper.callLater(2.0, _wait_permissions_then_restart)
    AppHelper.runEventLoop()


if __name__ == "__main__":
    main()
