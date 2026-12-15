"""Optional macOS single-window Screen OCR ("看屏取词") capture, privacy guards, and dual-track distillation.

Pure-Python testable through injectable system boundaries so unit tests run headlessly
without Screen Recording permissions or macOS GUI focus. Supports both package imports
(``dictation.screen_ocr``) and flat installed imports (``screen_ocr``).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import dataclass
import logging
import os
import re
import sys
import threading
import time
from typing import Any, Protocol
import unicodedata

try:
    import core.textproc as _textproc
except ImportError:
    try:
        import textproc as _textproc  # type: ignore[no-redef]
    except ImportError:
        _textproc = None  # type: ignore[assignment]

DEFAULT_MAX_EN_HOTWORDS = 10
DEFAULT_MAX_ZH_HOTWORDS = 6
DEFAULT_MAX_SCREEN_TEXT_CHARS = 1200
DEFAULT_COLLECT_WAIT_SEC = 0.05
VN_RECOGNITION_LEVEL_ACCURATE = 0
VN_RECOGNITION_LEVEL_FAST = 1
DEFAULT_OCR_LANGUAGES: tuple[str, ...] = ("zh-Hans", "zh-Hant", "en-US")
SCREEN_RECORDING_HUD_HINT = "开启看屏取词需在系统设置授予「屏幕录制」权限"

_SENSITIVE_BUNDLE_EXACT = frozenset(
    {
        "com.1password.1password",
        "com.agilebits.onepassword7",
        "com.agilebits.onepassword-osx",
        "com.agilebits.onepassword4",
        "com.apple.keychainaccess",
        "com.apple.passwords",
        "com.bitwarden.desktop",
        "org.keepassxc.keepassxc",
        "com.lastpass.lastpass",
        "com.dashlane.dashlane",
        "in.sinew.enpass-desktop",
        "in.sinew.enpass",
        "com.apple.securityagent",
        "com.apple.authdialogs",
        "com.apple.localauthentication.uiagent",
        "com.apple.coreautha",
    }
)

_SENSITIVE_BUNDLE_PREFIXES: tuple[str, ...] = (
    "com.1password.",
    "com.agilebits.onepassword",
    "com.bitwarden.",
    "org.keepassxc.",
    "org.keepassx.",
    "com.lastpass.",
    "com.dashlane.",
    "in.sinew.enpass",
    "com.nordpass.",
    "me.proton.pass",
    "com.apple.securityagent",
    "com.apple.authdialogs",
    "com.apple.localauthentication",
    "com.apple.authenticationservices",
)

_SENSITIVE_TITLE_SUBSTRINGS: tuple[str, ...] = (
    "1password",
    "keychain access",
    "钥匙串访问",
    "bitwarden",
    "keepassxc",
    "keepass",
    "lastpass",
    "dashlane",
    "enpass",
    "nordpass",
    "proton pass",
    "securityagent",
    "authdialogs",
    "authentication required",
    "enter your password",
    "touch id",
    "触控 id",
    "需要认证",
    "验证身份",
)

_SENSITIVE_TITLE_EXACT_RE = re.compile(
    r"^(?:passwords|密码|钥匙串|keychain)(?:\s*[-—–|:：].*)?$",
    re.IGNORECASE,
)


def check_sensitive_screen_target(
    bundle_id: str = "",
    window_title: str = "",
    is_secure_field: bool = False,
) -> tuple[bool, str | None]:
    """Return ``(True, reason)`` if Screen OCR must skip the active field/app/window."""
    if is_secure_field:
        return True, "secure_field"

    bundle = (bundle_id or "").strip().lower()
    if bundle:
        if bundle in _SENSITIVE_BUNDLE_EXACT or any(bundle.startswith(p) for p in _SENSITIVE_BUNDLE_PREFIXES):
            return True, "sensitive_app"

    title = (window_title or "").strip()
    if title:
        title_lower = title.lower()
        if _SENSITIVE_TITLE_EXACT_RE.match(title) or any(kw in title_lower for kw in _SENSITIVE_TITLE_SUBSTRINGS):
            return True, "sensitive_window"

    return False, None


def is_sensitive_screen_target(
    bundle_id: str = "",
    window_title: str = "",
    is_secure_field: bool = False,
) -> bool:
    """Return True when Screen OCR must be skipped for privacy/security."""
    sensitive, _ = check_sensitive_screen_target(
        bundle_id=bundle_id,
        window_title=window_title,
        is_secure_field=is_secure_field,
    )
    return sensitive


def _load_quartz(quartz_module: Any | None) -> Any | None:
    if quartz_module is not None:
        return quartz_module
    if sys.platform != "darwin":
        return None
    try:
        import Quartz as _quartz  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        return None
    return _quartz


def has_screen_capture_permission(*, quartz_module: Any | None = None) -> bool:
    """Check macOS Screen Recording permission without triggering any OS prompt."""
    quartz = _load_quartz(quartz_module)
    if quartz is None:
        return False
    fn = getattr(quartz, "CGPreflightScreenCaptureAccess", None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:  # noqa: BLE001
        return False


def request_screen_capture_permission(*, quartz_module: Any | None = None) -> bool:
    """Request macOS Screen Recording permission (call ONLY when user toggles Screen OCR ON)."""
    quartz = _load_quartz(quartz_module)
    if quartz is None:
        return False
    fn = getattr(quartz, "CGRequestScreenCaptureAccess", None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:  # noqa: BLE001
        return False


@dataclass(frozen=True)
class WindowTarget:
    """Metadata for the single frontmost on-screen window chosen for OCR."""

    window_id: int
    owner_pid: int
    owner_name: str = ""
    window_title: str = ""
    bounds: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


def _extract_bounds(raw_bounds: object) -> tuple[float, float, float, float]:
    if not isinstance(raw_bounds, Mapping):
        return (0.0, 0.0, 0.0, 0.0)
    try:
        x = float(raw_bounds.get("X", 0.0))
        y = float(raw_bounds.get("Y", 0.0))
        w = float(raw_bounds.get("Width", 0.0))
        h = float(raw_bounds.get("Height", 0.0))
    except (TypeError, ValueError):
        return (0.0, 0.0, 0.0, 0.0)
    return (x, y, w, h)


def select_frontmost_window(
    windows: Sequence[Mapping[str, Any]],
    *,
    frontmost_pid: int,
    own_pid: int | None = None,
) -> WindowTarget | None:
    """Pick the frontmost standard layer-0 window of ``frontmost_pid``, ignoring our own app/HUD."""
    if frontmost_pid <= 0:
        return None
    if own_pid is not None and frontmost_pid == own_pid:
        return None

    fallback: WindowTarget | None = None
    for info in windows:
        if not isinstance(info, Mapping):
            continue
        try:
            pid = int(info.get("kCGWindowOwnerPID", -1))
            layer = int(info.get("kCGWindowLayer", -1))
            wid = int(info.get("kCGWindowNumber", 0))
            alpha = float(info.get("kCGWindowAlpha", 1.0))
        except (TypeError, ValueError):
            continue
        if pid != frontmost_pid or layer != 0 or wid <= 0 or alpha <= 0.0:
            continue
        if not bool(info.get("kCGWindowIsOnscreen", True)):
            continue
        bounds = _extract_bounds(info.get("kCGWindowBounds"))
        _, _, width, height = bounds
        if width < 32.0 or height < 32.0:
            continue
        candidate = WindowTarget(
            window_id=wid,
            owner_pid=pid,
            owner_name=str(info.get("kCGWindowOwnerName") or "").strip(),
            window_title=str(info.get("kCGWindowName") or "").strip(),
            bounds=bounds,
        )
        if width >= 80.0 and height >= 60.0:
            return candidate
        if fallback is None:
            fallback = candidate
    return fallback


@dataclass(frozen=True)
class OcrLine:
    """Single recognized text line from Apple Vision OCR."""

    text: str
    confidence: float = 1.0
    bbox: tuple[float, float, float, float] | None = None


_EXTRA_EDGE_STRIP = frozenset("`~<>|\u200b\u200c\u200d\ufeff")


def _sanitize_term(term: str) -> str:
    if _textproc is not None and callable(getattr(_textproc, "sanitize_hotword", None)):
        return str(_textproc.sanitize_hotword(term))
    if not term:
        return ""
    start = 0
    end = len(term)
    while start < end and (
        term[start].isspace()
        or term[start] in _EXTRA_EDGE_STRIP
        or unicodedata.category(term[start]).startswith("P")
    ):
        start += 1
    while end > start and (
        term[end - 1].isspace()
        or term[end - 1] in _EXTRA_EDGE_STRIP
        or unicodedata.category(term[end - 1]).startswith("P")
    ):
        end -= 1
    cleaned = term[start:end]
    if not cleaned or "\n" in cleaned or "\r" in cleaned:
        return ""
    return cleaned


_EN_UI_STOPWORDS = frozenset(
    {
        # Menus, window chrome, common controls
        "file", "edit", "view", "insert", "format", "tools", "window", "help",
        "history", "bookmarks", "profiles", "tabs", "tab", "go", "selection",
        "terminal", "run", "debug", "shell", "settings", "preferences", "options",
        "about", "quit", "exit", "close", "hide", "minimize", "zoom", "fullscreen",
        "ok", "cancel", "save", "open", "new", "delete", "remove", "copy", "paste",
        "cut", "undo", "redo", "find", "search", "replace", "select", "send",
        "reply", "forward", "share", "download", "downloads", "upload", "refresh",
        "reload", "back", "next", "prev", "previous", "continue", "done", "finish",
        "confirm", "apply", "reset", "clear", "submit", "login", "logout", "sign",
        "signin", "signup", "register", "home", "inbox", "drafts", "sent", "trash",
        "archive", "spam", "more", "less", "all", "none", "yes", "no", "true",
        "false", "null", "undefined", "loading", "error", "warning", "info",
        "status", "online", "offline", "active", "idle", "mute", "unmute", "play",
        "pause", "stop", "record", "start", "end", "add", "create", "update",
        "filter", "sort", "export", "import", "print", "preview", "details",
        "overview", "summary", "comments", "files", "commits", "checks", "issues",
        "actions", "projects", "security", "insights", "code", "wiki", "unread",
        "pinned", "starred", "recent", "today", "yesterday", "tomorrow", "now",
        "ago", "am", "pm", "utc", "gmt",
        # Days & months
        "mon", "tue", "wed", "thu", "fri", "sat", "sun",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
        "january", "february", "march", "april", "june", "july", "august",
        "september", "october", "november", "december",
        # Common English UI labels & generic sentence words
        "the", "this", "that", "these", "those", "with", "from", "into", "onto",
        "for", "and", "but", "not", "you", "your", "our", "their", "they", "them",
        "please", "check", "hello", "thanks", "thank", "message", "messages",
        "chat", "channel", "group", "type", "write", "read", "click", "press",
        "enter", "esc", "shift", "ctrl", "cmd", "alt", "menu", "button", "page",
        "document", "documents", "folder", "desktop", "applications", "users",
        "system", "general", "display", "sound", "network", "battery", "wifi",
        "bluetooth", "date", "time", "version", "note", "notes", "title", "name",
        "list", "item", "items", "text", "line", "lines", "output", "input",
        "result", "results", "data", "value", "default", "custom", "auto",
        "manual", "enable", "enabled", "disable", "disabled", "show", "hidden",
        "public", "private", "local", "remote", "main", "master", "branch",
        "merge", "pull", "push", "request", "review", "approved", "pending",
        "failed", "passed", "success", "ready", "waiting", "running", "stopped",
        # Units & generic short abbreviations
        "id", "ui", "ux", "pc", "tv", "kb", "mb", "gb", "tb", "px", "ms", "hz",
        "http", "https", "www", "com", "org", "net", "html", "htm",
    }
)

_ZH_UI_STOPWORDS = frozenset(
    {
        # macOS / app menus & chrome
        "文件", "编辑", "显示", "视图", "插入", "格式", "工具", "窗口", "帮助",
        "历史", "历史记录", "书签", "标签", "标签页", "终端", "运行", "调试",
        "设置", "偏好设置", "系统设置", "通用", "外观", "通知", "隐私", "安全",
        "关于", "退出", "关闭", "隐藏", "最小化", "缩放", "全屏",
        "确定", "取消", "保存", "打开", "新建", "删除", "移除", "复制", "粘贴",
        "剪切", "撤销", "重做", "查找", "搜索", "替换", "全选", "发送", "回复",
        "转发", "分享", "下载", "上传", "刷新", "重新加载", "返回", "上一页",
        "下一页", "继续", "完成", "确认", "应用", "重置", "清空", "清除", "提交",
        "登录", "退出登录", "注册", "首页", "主页", "消息", "聊天", "联系人",
        "通讯录", "群聊", "频道", "收藏", "草稿", "回收站", "归档", "更多",
        "收起", "展开", "全部", "未读", "已读", "置顶", "静音", "在线", "离线",
        "忙碌", "离开", "加载中", "正在输入", "对方正在输入", "语音", "视频",
        "图片", "文件传输", "截图", "表情", "点赞", "评论", "关注", "订阅",
        "收藏夹", "下载内容", "最近使用", "详情", "概览", "摘要", "目录",
        "正文", "标题", "备注", "筛选", "排序", "导出", "导入", "打印", "预览",
        "新建标签页", "无痕浏览", "刷新页面", "复制链接", "新消息",
        "输入消息", "请输入", "按回车发送", "语音输入", "实时语音输入",
        "录音中", "识别中", "看屏取词",
        # Time & calendar chrome
        "今日", "今天", "昨天", "前天", "明天", "刚刚", "分钟前", "小时前", "天前",
        "上午", "下午", "晚上", "凌晨",
        "星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日", "星期天",
        "周一", "周二", "周三", "周四", "周五", "周六", "周日", "周天",
        # Generic app names / chrome titles
        "微信", "飞书", "钉钉", "企业微信", "访达", "浏览器", "备忘录", "邮件",
        "日历", "信息", "音乐", "照片", "提醒事项", "控制中心", "桌面",
        # Common generic non-proper-noun words
        "问题", "方案", "需求", "文档", "说明", "测试", "代码", "版本", "更新",
        "修改", "修复", "优化", "功能", "页面", "接口", "数据", "服务", "系统",
        "项目", "任务", "计划", "会议", "讨论", "记录", "报告", "总结", "清单",
        "列表", "内容", "信息", "结果", "状态", "时间", "日期", "数量", "金额",
        "地址", "电话", "邮箱", "密码", "账号", "用户名", "验证码", "权限",
        "提示", "警告", "错误", "成功", "失败", "注意", "原因", "结论", "目标",
        "步骤", "方法", "建议", "背景", "作者", "来源", "类型", "名称", "编号",
        "链接", "路径", "示例", "输出", "输入", "默认", "当前", "总计", "合计",
    }
)

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_CLIPPED_EN_RE = re.compile(
    r"[A-Za-z0-9_.-]*(?:\.\.\.|…)[A-Za-z0-9_.-]*|(?<![A-Za-z0-9])-[A-Za-z0-9_-]+|[A-Za-z0-9_-]+-(?![A-Za-z0-9])"
)
_TIMESTAMP_OR_DATE_RE = re.compile(
    r"\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b|\b\d{1,2}:\d{2}(?::\d{2})?\b"
)
_UNIT_NUMBER_RE = re.compile(
    r"\b\d+(?:\.\d+)?(?:%|px|em|rem|pt|vh|vw|ms|sec|min|hr|kb|mb|gb|tb|hz|khz|mhz|ghz|db)\b",
    re.IGNORECASE,
)
_EN_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9]*(?:[._-][A-Za-z0-9]+)*)(?![A-Za-z0-9_])")
_HEX_HASH_RE = re.compile(r"^[0-9a-f]{7,}$")
_GENERIC_FILE_EXT_RE = re.compile(
    r"\.(?:html?|css|txt|md|log|png|jpe?g|gif|svg|pdf|zip|tar|gz|json|xml|ya?ml|toml|lock|dmg|pkg)$",
    re.IGNORECASE,
)
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_ZH_BRACKET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"《([^》]{2,14})》"),
    re.compile(r"「([^」]{2,12})」"),
    re.compile(r"『([^』]{2,12})』"),
    re.compile(r"【([^】]{2,12})】"),
    re.compile(r"\[([^\[\]]{2,12})\]"),
    re.compile(r"“([^”]{2,12})”"),
)
_ZH_MENTION_RE = re.compile(r"@([\u4e00-\u9fff]{2,6})(?![\u4e00-\u9fff])")
_ZH_SPEAKER_RE = re.compile(r"^\s*([\u4e00-\u9fff]{2,4})\s*[:：]")
_ZH_TITLE_SPLIT_RE = re.compile(r"\s+[-—–|·/]\s+|[—–|·:：()（）【】\[\]《》「」『』,，、;；]+")
_ZH_SELECT_SPLIT_RE = re.compile(r"[\s,，、;；/|:：—–-]+")
_ZH_SENTENCE_PUNCT_RE = re.compile(r"[，。！？；,?!;\n\r…]|\.\.\.")
_ZH_NOISE_SPAN_RE = re.compile(r"^(?:\d+[年月日时分秒天条个项页章]?|第[\d一二三四五六七八九十百千]+[章节条页步]|共\d+.*)$")


def _has_cjk(text: str) -> bool:
    return bool(_CJK_CHAR_RE.search(text))


def _normalize_ocr_lines(
    ocr_lines: Sequence[OcrLine | str],
    *,
    min_confidence: float = 0.35,
) -> list[OcrLine]:
    normalized: list[OcrLine] = []
    for item in ocr_lines:
        if isinstance(item, OcrLine):
            if item.confidence < min_confidence:
                continue
            cleaned = " ".join((item.text or "").split())
            if cleaned:
                normalized.append(OcrLine(text=cleaned, confidence=item.confidence, bbox=item.bbox))
        elif isinstance(item, str):
            cleaned = " ".join(item.split())
            if cleaned:
                normalized.append(OcrLine(text=cleaned, confidence=1.0, bbox=None))
    return normalized


def _is_high_signal_en_token(tok: str) -> tuple[bool, float]:
    """Return ``(accepted, shape_score)`` for an English/alphanumeric hotword candidate."""
    if len(tok) < 2 or len(tok) > 36:
        return False, 0.0
    if sum(1 for ch in tok if ch.isascii() and ch.isalpha()) < 2:
        return False, 0.0
    low = tok.lower()
    if low in _EN_UI_STOPWORDS:
        return False, 0.0
    if _HEX_HASH_RE.match(tok) and any(ch.isdigit() for ch in tok):
        return False, 0.0
    if _GENERIC_FILE_EXT_RE.search(tok):
        return False, 0.0

    # snake_case identifier (e.g. mlx_qwen3_asr, screen_ocr)
    if "_" in tok:
        parts = [p.lower() for p in tok.split("_") if p]
        if len(parts) >= 2 and not all(p in _EN_UI_STOPWORDS for p in parts):
            return True, 3.4
        return False, 0.0

    # kebab-case / versioned product identifier (e.g. Qwen3-ASR, gpt-4o)
    if "-" in tok:
        parts = [p for p in tok.split("-") if p]
        if len(parts) >= 2 and not all(p.lower() in _EN_UI_STOPWORDS for p in parts):
            has_signal = any(ch.isupper() or ch.isdigit() for ch in tok)
            return True, 3.4 if has_signal else 2.2
        return False, 0.0

    # Dotted technical name (e.g. Node.js, Vue.js, FastAPI.app)
    if "." in tok:
        parts = [p for p in tok.split(".") if p]
        if len(parts) == 2 and parts[0].lower() not in _EN_UI_STOPWORDS and any(ch.isupper() for ch in parts[0]):
            return True, 2.8
        return False, 0.0

    has_upper = any(ch.isupper() for ch in tok)
    has_lower = any(ch.islower() for ch in tok)
    has_digit = any(ch.isdigit() for ch in tok)

    # camelCase / PascalCase with internal uppercase (PyTorch, FastAPI, macOS, CoreAudioMonitor)
    if has_upper and has_lower and any(ch.isupper() for ch in tok[1:]):
        return True, 3.6

    # ALL-CAPS acronym (ASR, VAD, OCR, MLX, API, K8S)
    if tok.isupper() and 2 <= len(tok) <= 8:
        return True, 3.0

    # Alphanumeric model/product name (Qwen3, Llama3, GPT4o)
    if has_digit and has_upper:
        return True, 3.1

    # Capitalized proper noun (Kubernetes, Anthropic, Cerebras, Terraform)
    if tok[0].isupper() and tok[1:].islower() and len(tok) >= 3:
        return True, 1.8

    return False, 0.0


def _prefer_en_casing(old: str, new: str) -> str:
    old_mixed = any(c.isupper() for c in old[1:])
    new_mixed = any(c.isupper() for c in new[1:])
    if new_mixed and not old_mixed:
        return new
    if any(c.isupper() for c in new) and not any(c.isupper() for c in old):
        return new
    return old


def _clean_en_scan_text(text: str) -> str:
    cleaned = _URL_RE.sub(" ", text)
    cleaned = _CLIPPED_EN_RE.sub(" ", cleaned)
    cleaned = _TIMESTAMP_OR_DATE_RE.sub(" ", cleaned)
    cleaned = _UNIT_NUMBER_RE.sub(" ", cleaned)
    return cleaned


def _validate_zh_hotword(raw: str) -> str:
    if not raw or _ZH_SENTENCE_PUNCT_RE.search(raw):
        return ""
    cleaned = _sanitize_term(raw)
    if not cleaned or not _has_cjk(cleaned):
        return ""
    if len(cleaned) < 2 or len(cleaned) > 10:
        return ""
    if cleaned in _ZH_UI_STOPWORDS or _ZH_NOISE_SPAN_RE.match(cleaned):
        return ""
    return cleaned


def _extract_en_and_zh_hotwords(
    lines: Sequence[OcrLine],
    *,
    window_title: str = "",
    selected_text: str = "",
    max_en: int = DEFAULT_MAX_EN_HOTWORDS,
    max_zh: int = DEFAULT_MAX_ZH_HOTWORDS,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    en_stats: dict[str, list[Any]] = {}  # key -> [best_form, best_score, count, first_idx]
    en_order = 0

    def _record_en(text: str, source_bonus: float, confidence: float = 1.0) -> None:
        nonlocal en_order
        if not text:
            return
        scan = _clean_en_scan_text(text)
        for m in _EN_TOKEN_RE.finditer(scan):
            tok = m.group(1)
            ok, shape_score = _is_high_signal_en_token(tok)
            if not ok:
                continue
            key = tok.casefold()
            score = shape_score + source_bonus + min(0.5, max(0.0, confidence) * 0.5)
            entry = en_stats.get(key)
            if entry is None:
                en_stats[key] = [tok, score, 1, en_order]
                en_order += 1
            else:
                entry[0] = _prefer_en_casing(entry[0], tok)
                entry[1] = max(entry[1], score)
                entry[2] += 1

    zh_stats: dict[str, list[Any]] = {}  # key -> [term, best_score, count, first_idx]
    zh_order = 0

    def _record_zh(raw_term: str, score: float) -> None:
        nonlocal zh_order
        cleaned = _validate_zh_hotword(raw_term)
        if not cleaned:
            return
        key = cleaned.casefold()
        entry = zh_stats.get(key)
        if entry is None:
            zh_stats[key] = [cleaned, score, 1, zh_order]
            zh_order += 1
        else:
            entry[1] = max(entry[1], score)
            entry[2] += 1

    # 1. Selected text (highest priority)
    if selected_text and selected_text.strip():
        _record_en(selected_text, source_bonus=5.0)
        for pat in _ZH_BRACKET_PATTERNS:
            for m in pat.finditer(selected_text):
                _record_zh(m.group(1), 10.5)
        for seg in _ZH_SELECT_SPLIT_RE.split(selected_text.strip()):
            _record_zh(seg, 10.0)

    # 2. Window title (second highest priority)
    if window_title and window_title.strip():
        _record_en(window_title, source_bonus=3.5)
        for pat in _ZH_BRACKET_PATTERNS:
            for m in pat.finditer(window_title):
                _record_zh(m.group(1), 8.0)
        for seg in _ZH_TITLE_SPLIT_RE.split(window_title.strip()):
            _record_zh(seg, 7.5)

    # 3. OCR body lines
    for line in lines:
        _record_en(line.text, source_bonus=0.0, confidence=line.confidence)
        for pat in _ZH_BRACKET_PATTERNS:
            for m in pat.finditer(line.text):
                _record_zh(m.group(1), 5.5 + min(0.5, line.confidence * 0.5))
        for m in _ZH_MENTION_RE.finditer(line.text):
            _record_zh(m.group(1), 4.0)
        speaker_m = _ZH_SPEAKER_RE.match(line.text)
        if speaker_m is not None:
            _record_zh(speaker_m.group(1), 3.5)

    en_ranked = sorted(
        en_stats.values(),
        key=lambda item: (-(item[1] + min(item[2] - 1, 3) * 0.6), item[3]),
    )
    zh_ranked = sorted(
        zh_stats.values(),
        key=lambda item: (-(item[1] + min(item[2] - 1, 3) * 0.4), item[3]),
    )

    en_limit = max(0, int(max_en))
    zh_limit = max(0, int(max_zh))
    en_terms = tuple(item[0] for item in en_ranked[:en_limit])
    zh_terms = tuple(item[0] for item in zh_ranked[:zh_limit])
    return en_terms, zh_terms


def extract_dynamic_hotwords(
    ocr_lines: Sequence[OcrLine | str],
    *,
    window_title: str = "",
    selected_text: str = "",
    max_en: int = DEFAULT_MAX_EN_HOTWORDS,
    max_zh: int = DEFAULT_MAX_ZH_HOTWORDS,
    min_confidence: float = 0.35,
) -> list[str]:
    """Extract noise-filtered dynamic ASR hotwords under split EN/ZH quotas."""
    lines = _normalize_ocr_lines(ocr_lines, min_confidence=min_confidence)
    en_terms, zh_terms = _extract_en_and_zh_hotwords(
        lines,
        window_title=window_title,
        selected_text=selected_text,
        max_en=max_en,
        max_zh=max_zh,
    )
    return list(en_terms) + list(zh_terms)


def merge_static_and_dynamic_hotwords(
    static_hotwords: Sequence[str],
    dynamic_hotwords: Sequence[str],
) -> list[str]:
    """Merge static hotwords with dynamic OCR hotwords, preserving order and deduping case-insensitively."""
    merged: list[str] = []
    seen: set[str] = set()
    for seq in (static_hotwords, dynamic_hotwords):
        for raw in seq:
            cleaned = _sanitize_term(str(raw or ""))
            if not cleaned:
                continue
            key = cleaned.casefold()
            if key in seen:
                continue
            seen.add(key)
            merged.append(cleaned)
    return merged


def _order_ocr_lines(lines: list[OcrLine]) -> list[OcrLine]:
    """Order Vision OCR lines top-to-bottom, left-to-right when bounding boxes are present."""
    if len(lines) <= 1 or any(ln.bbox is None for ln in lines):
        return lines

    def _center_y(ln: OcrLine) -> float:
        assert ln.bbox is not None
        return ln.bbox[1] + ln.bbox[3] * 0.5

    def _left_x(ln: OcrLine) -> float:
        assert ln.bbox is not None
        return ln.bbox[0]

    def _height(ln: OcrLine) -> float:
        assert ln.bbox is not None
        return max(0.0, ln.bbox[3])

    by_y = sorted(lines, key=lambda ln: (-_center_y(ln), _left_x(ln)))
    rows: list[list[OcrLine]] = []
    row_y: list[float] = []
    row_h: list[float] = []
    for ln in by_y:
        cy = _center_y(ln)
        h = _height(ln)
        if rows and abs(cy - row_y[-1]) <= max(0.008, 0.55 * min(h, row_h[-1])):
            rows[-1].append(ln)
        else:
            rows.append([ln])
            row_y.append(cy)
            row_h.append(h)

    ordered: list[OcrLine] = []
    for row in rows:
        row.sort(key=_left_x)
        ordered.extend(row)
    return ordered


def truncate_screen_text_head_tail(
    text: str,
    *,
    max_chars: int = DEFAULT_MAX_SCREEN_TEXT_CHARS,
    separator: str = "\n...\n",
) -> str:
    """Truncate screen text to ``max_chars`` by keeping head half + separator + tail half."""
    cleaned = (text or "").strip()
    limit = int(max_chars)
    if not cleaned or limit <= 0:
        return ""
    if len(cleaned) <= limit:
        return cleaned
    if limit <= len(separator) + 2:
        return cleaned[:limit]

    content_budget = limit - len(separator)
    head_budget = content_budget // 2
    tail_budget = content_budget - head_budget

    head = cleaned[:head_budget].rstrip()
    tail = cleaned[-tail_budget:].lstrip()
    if not head:
        head = cleaned[:head_budget]
    if not tail:
        tail = cleaned[-tail_budget:]

    combined = f"{head}{separator}{tail}"
    if len(combined) > limit:
        return combined[:limit]
    return combined


@dataclass(frozen=True)
class ScreenDistillation:
    """Dual-track distilled screen OCR output for local ASR hotwords and cloud faithful polish."""

    en_hotwords: tuple[str, ...] = ()
    zh_hotwords: tuple[str, ...] = ()
    dynamic_hotwords: tuple[str, ...] = ()
    screen_text: str = ""
    raw_line_count: int = 0
    raw_char_count: int = 0
    truncated: bool = False


def distill_screen_context(
    ocr_lines: Sequence[OcrLine | str],
    *,
    window_title: str = "",
    selected_text: str = "",
    max_en: int = DEFAULT_MAX_EN_HOTWORDS,
    max_zh: int = DEFAULT_MAX_ZH_HOTWORDS,
    max_screen_chars: int = DEFAULT_MAX_SCREEN_TEXT_CHARS,
    min_confidence: float = 0.35,
) -> ScreenDistillation:
    """Produce Track 1 (split EN/ZH dynamic hotwords) and Track 2 (head+tail truncated screen text)."""
    lines = _order_ocr_lines(_normalize_ocr_lines(ocr_lines, min_confidence=min_confidence))
    en_terms, zh_terms = _extract_en_and_zh_hotwords(
        lines,
        window_title=window_title,
        selected_text=selected_text,
        max_en=max_en,
        max_zh=max_zh,
    )
    joined = "\n".join(ln.text for ln in lines)
    screen_text = truncate_screen_text_head_tail(joined, max_chars=max_screen_chars)
    return ScreenDistillation(
        en_hotwords=en_terms,
        zh_hotwords=zh_terms,
        dynamic_hotwords=en_terms + zh_terms,
        screen_text=screen_text,
        raw_line_count=len(lines),
        raw_char_count=len(joined),
        truncated=len(joined) > len(screen_text) and bool(joined),
    )


class ScreenCaptureBackend(Protocol):
    """System-boundary interface for macOS single-window capture and Apple Vision OCR."""

    def has_permission(self) -> bool: ...

    def request_permission(self) -> bool: ...

    def get_frontmost_app(self) -> tuple[int | None, str, str]: ...

    def find_frontmost_window(self, pid: int, own_pid: int) -> WindowTarget | None: ...

    def capture_window_image(self, window_id: int) -> Any | None: ...

    def recognize_text(self, image: Any) -> Sequence[OcrLine | str]: ...

    def release_image(self, image: Any) -> None: ...


@dataclass(frozen=True)
class ScreenOcrResult:
    """Structured outcome of a single-shot Screen OCR capture & dual-track distillation."""

    en_hotwords: tuple[str, ...] = ()
    zh_hotwords: tuple[str, ...] = ()
    dynamic_hotwords: tuple[str, ...] = ()
    screen_text: str = ""
    window_title: str = ""
    bundle_id: str = ""
    raw_line_count: int = 0
    raw_char_count: int = 0
    truncated: bool = False
    elapsed_ms: float = 0.0
    skipped_reason: str | None = None

    @property
    def ok(self) -> bool:
        return self.skipped_reason is None and bool(self.dynamic_hotwords or self.screen_text)


class ScreenOcrJob:
    """Handle for a single-shot background Screen OCR job with non-blocking peek and bounded collect."""

    def __init__(
        self,
        *,
        started_at: float,
        immediate_result: ScreenOcrResult | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._started_at = started_at
        self._logger = logger if logger is not None else logging.getLogger("qwen-dictation")
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._result: ScreenOcrResult | None = immediate_result
        self._logged = False
        if immediate_result is not None:
            self._done.set()

    def _finish(self, result: ScreenOcrResult) -> None:
        with self._lock:
            self._result = result
        self._done.set()

    @property
    def done(self) -> bool:
        return self._done.is_set()

    def peek(self) -> ScreenOcrResult | None:
        """Non-blocking read: return completed ScreenOcrResult or None if still running."""
        if not self._done.is_set():
            return None
        with self._lock:
            return self._result

    def wait_background(self, timeout_sec: float = 2.0) -> bool:
        """Wait for the background worker to finish and release resources (primarily for tests/shutdown)."""
        return self._done.wait(max(0.0, float(timeout_sec)))

    def _log_once(self, res: ScreenOcrResult) -> None:
        with self._lock:
            if self._logged:
                return
            self._logged = True
        if res.skipped_reason == "timeout":
            self._logger.info("看屏取词超时跳过（已耗时 %.1fms，不拖慢出字）", res.elapsed_ms)
        elif res.skipped_reason == "no_permission":
            self._logger.info("看屏取词跳过：缺少「屏幕录制权限」")
        elif res.skipped_reason == "secure_field":
            self._logger.info("看屏取词跳过：当前处于密码框/安全输入模式")
        elif res.skipped_reason in ("sensitive_app", "sensitive_window"):
            self._logger.info("看屏取词跳过：敏感隐私窗口（%s）", res.skipped_reason)
        elif res.skipped_reason == "ocr_error":
            self._logger.warning("看屏取词失败，已降级跳过（用时 %.1fms）", res.elapsed_ms)
        elif res.skipped_reason is not None:
            self._logger.info("看屏取词跳过（原因=%s，用时 %.1fms）", res.skipped_reason, res.elapsed_ms)
        else:
            self._logger.info(
                "看屏取词完成（用时 %.1fms，动态热词=%d[EN:%d/ZH:%d]，屏幕正文=%d字%s）",
                res.elapsed_ms,
                len(res.dynamic_hotwords),
                len(res.en_hotwords),
                len(res.zh_hotwords),
                len(res.screen_text),
                "·已头尾截断" if res.truncated else "",
            )

    def collect(self, timeout_sec: float = DEFAULT_COLLECT_WAIT_SEC) -> ScreenOcrResult:
        """Return finished ScreenOcrResult within ``timeout_sec``, or degrade immediately with ``timeout``."""
        wait = max(0.0, float(timeout_sec))
        if self._done.wait(wait):
            with self._lock:
                res = self._result or ScreenOcrResult(skipped_reason="empty_ocr")
            self._log_once(res)
            return res
        elapsed_ms = max(0.0, (time.monotonic() - self._started_at) * 1000.0)
        timeout_res = ScreenOcrResult(skipped_reason="timeout", elapsed_ms=elapsed_ms)
        self._log_once(timeout_res)
        return timeout_res


def _safe_release_image(backend: ScreenCaptureBackend, image: Any) -> None:
    if image is None:
        return
    try:
        backend.release_image(image)
    except Exception:  # noqa: BLE001
        pass


def start_screen_ocr_async(
    *,
    backend: ScreenCaptureBackend | None = None,
    bundle_id: str = "",
    window_title: str = "",
    selected_text: str = "",
    is_secure_field: bool = False,
    own_pid: int | None = None,
    secure_input_check: Callable[[], bool] | None = None,
    max_en: int = DEFAULT_MAX_EN_HOTWORDS,
    max_zh: int = DEFAULT_MAX_ZH_HOTWORDS,
    max_screen_chars: int = DEFAULT_MAX_SCREEN_TEXT_CHARS,
    min_confidence: float = 0.35,
    logger: logging.Logger | None = None,
) -> ScreenOcrJob:
    """Trigger a single-shot background Screen OCR capture of the frontmost window without blocking."""
    active_logger = logger if logger is not None else logging.getLogger("qwen-dictation")
    t0 = time.monotonic()

    def _elapsed_ms() -> float:
        return max(0.0, (time.monotonic() - t0) * 1000.0)

    def _is_secure_now() -> bool:
        if is_secure_field:
            return True
        if secure_input_check is not None:
            try:
                if secure_input_check():
                    return True
            except Exception:  # noqa: BLE001
                pass
        return False

    # Fast synchronous privacy & permission gates before spawning any thread.
    if _is_secure_now():
        job = ScreenOcrJob(
            started_at=t0,
            immediate_result=ScreenOcrResult(
                bundle_id=bundle_id,
                skipped_reason="secure_field",
                elapsed_ms=_elapsed_ms(),
            ),
            logger=active_logger,
        )
        return job

    sensitive, sens_reason = check_sensitive_screen_target(
        bundle_id=bundle_id,
        window_title=window_title,
        is_secure_field=False,
    )
    if sensitive:
        return ScreenOcrJob(
            started_at=t0,
            immediate_result=ScreenOcrResult(
                bundle_id=bundle_id,
                skipped_reason=sens_reason or "sensitive_app",
                elapsed_ms=_elapsed_ms(),
            ),
            logger=active_logger,
        )

    active_backend = backend if backend is not None else _get_default_backend()
    try:
        permitted = bool(active_backend.has_permission())
    except Exception:  # noqa: BLE001
        permitted = False
    if not permitted:
        return ScreenOcrJob(
            started_at=t0,
            immediate_result=ScreenOcrResult(
                bundle_id=bundle_id,
                skipped_reason="no_permission",
                elapsed_ms=_elapsed_ms(),
            ),
            logger=active_logger,
        )

    effective_own_pid = os.getpid() if own_pid is None else int(own_pid)
    job = ScreenOcrJob(started_at=t0, logger=active_logger)

    def _worker() -> None:
        eff_bundle = bundle_id
        eff_title = window_title
        try:
            if _is_secure_now():
                job._finish(
                    ScreenOcrResult(
                        bundle_id=eff_bundle,
                        skipped_reason="secure_field",
                        elapsed_ms=_elapsed_ms(),
                    )
                )
                return

            pid, detected_bundle, _app_name = active_backend.get_frontmost_app()
            if not eff_bundle and detected_bundle:
                eff_bundle = detected_bundle
            sens, reason = check_sensitive_screen_target(
                bundle_id=eff_bundle,
                window_title=eff_title,
                is_secure_field=_is_secure_now(),
            )
            if sens:
                job._finish(
                    ScreenOcrResult(
                        bundle_id=eff_bundle,
                        skipped_reason=reason or "sensitive_app",
                        elapsed_ms=_elapsed_ms(),
                    )
                )
                return

            if pid is None or pid <= 0 or pid == effective_own_pid:
                job._finish(
                    ScreenOcrResult(
                        bundle_id=eff_bundle,
                        skipped_reason="no_window",
                        elapsed_ms=_elapsed_ms(),
                    )
                )
                return

            target = active_backend.find_frontmost_window(pid, effective_own_pid)
            if target is None:
                job._finish(
                    ScreenOcrResult(
                        bundle_id=eff_bundle,
                        skipped_reason="no_window",
                        elapsed_ms=_elapsed_ms(),
                    )
                )
                return

            if not eff_title and target.window_title:
                eff_title = target.window_title
            sens_win, win_reason = check_sensitive_screen_target(
                bundle_id=eff_bundle,
                window_title=target.window_title or eff_title,
                is_secure_field=_is_secure_now(),
            )
            if sens_win:
                job._finish(
                    ScreenOcrResult(
                        bundle_id=eff_bundle,
                        skipped_reason=win_reason or "sensitive_window",
                        elapsed_ms=_elapsed_ms(),
                    )
                )
                return

            image = active_backend.capture_window_image(target.window_id)
            if image is None:
                job._finish(
                    ScreenOcrResult(
                        bundle_id=eff_bundle,
                        window_title=eff_title,
                        skipped_reason="capture_failed",
                        elapsed_ms=_elapsed_ms(),
                    )
                )
                return

            try:
                raw_lines = active_backend.recognize_text(image)
            finally:
                # Immediately drop the screenshot image right after OCR finishes (or errors),
                # before text distillation, so resident screenshot memory stays ~0.
                _safe_release_image(active_backend, image)
                image = None

            distilled = distill_screen_context(
                raw_lines,
                window_title=eff_title,
                selected_text=selected_text,
                max_en=max_en,
                max_zh=max_zh,
                max_screen_chars=max_screen_chars,
                min_confidence=min_confidence,
            )
            if not distilled.dynamic_hotwords and not distilled.screen_text:
                job._finish(
                    ScreenOcrResult(
                        bundle_id=eff_bundle,
                        window_title=eff_title,
                        skipped_reason="empty_ocr",
                        elapsed_ms=_elapsed_ms(),
                    )
                )
                return

            job._finish(
                ScreenOcrResult(
                    en_hotwords=distilled.en_hotwords,
                    zh_hotwords=distilled.zh_hotwords,
                    dynamic_hotwords=distilled.dynamic_hotwords,
                    screen_text=distilled.screen_text,
                    window_title=eff_title,
                    bundle_id=eff_bundle,
                    raw_line_count=distilled.raw_line_count,
                    raw_char_count=distilled.raw_char_count,
                    truncated=distilled.truncated,
                    elapsed_ms=_elapsed_ms(),
                    skipped_reason=None,
                )
            )
        except Exception as exc:  # noqa: BLE001
            active_logger.warning("看屏取词后台任务异常：%s", exc)
            job._finish(
                ScreenOcrResult(
                    bundle_id=eff_bundle,
                    window_title=eff_title,
                    skipped_reason="ocr_error",
                    elapsed_ms=_elapsed_ms(),
                )
            )

    thread = threading.Thread(target=_worker, name="screen-ocr-once", daemon=True)
    thread.start()
    return job


_VISION_LOCK = threading.Lock()
_VISION_CLASSES: tuple[Any, Any] | None = None
_VISION_LOAD_ERROR: Exception | None = None


def _load_vision_classes() -> tuple[Any, Any]:
    """Load Apple Vision classes once via ``objc.loadBundle`` (no pyobjc-framework-Vision needed)."""
    global _VISION_CLASSES, _VISION_LOAD_ERROR
    if _VISION_CLASSES is not None:
        return _VISION_CLASSES
    with _VISION_LOCK:
        if _VISION_CLASSES is not None:
            return _VISION_CLASSES
        if _VISION_LOAD_ERROR is not None:
            raise RuntimeError(f"Vision framework unavailable: {_VISION_LOAD_ERROR}") from _VISION_LOAD_ERROR
        try:
            import objc  # type: ignore[import-not-found]

            vision_ns: dict[str, Any] = {}
            objc.loadBundle(
                "Vision",
                bundle_path="/System/Library/Frameworks/Vision.framework",
                module_globals=vision_ns,
            )
            req_cls = vision_ns["VNRecognizeTextRequest"]
            handler_cls = vision_ns["VNImageRequestHandler"]
            _VISION_CLASSES = (req_cls, handler_cls)
            return _VISION_CLASSES
        except Exception as exc:  # noqa: BLE001
            _VISION_LOAD_ERROR = exc
            raise RuntimeError(f"Vision framework unavailable: {exc}") from exc


def _autorelease_context() -> contextlib.AbstractContextManager[Any]:
    if sys.platform != "darwin":
        return contextlib.nullcontext()
    try:
        import objc  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        return contextlib.nullcontext()
    pool_fn = getattr(objc, "autorelease_pool", None)
    if callable(pool_fn):
        return pool_fn()
    return contextlib.nullcontext()


def _extract_bbox(obs: Any) -> tuple[float, float, float, float] | None:
    box_fn = getattr(obs, "boundingBox", None)
    if not callable(box_fn):
        return None
    try:
        box = box_fn()
        return (
            float(box.origin.x),
            float(box.origin.y),
            float(box.size.width),
            float(box.size.height),
        )
    except Exception:  # noqa: BLE001
        return None


def recognize_cgimage_with_vision(
    cg_image: Any,
    *,
    languages: Sequence[str] = DEFAULT_OCR_LANGUAGES,
    recognition_level: int = VN_RECOGNITION_LEVEL_ACCURATE,
    uses_language_correction: bool = True,
    vision_classes: tuple[Any, Any] | None = None,
) -> list[OcrLine]:
    """Run Apple Vision OCR (Accurate mode by default for Chinese+English) on an in-memory CGImage."""
    if cg_image is None:
        return []
    req_cls, handler_cls = vision_classes if vision_classes is not None else _load_vision_classes()
    lines: list[OcrLine] = []
    with _autorelease_context():
        req = req_cls.alloc().init()
        req.setRecognitionLevel_(int(recognition_level))
        req.setRecognitionLanguages_(list(languages))
        req.setUsesLanguageCorrection_(bool(uses_language_correction))

        handler = handler_cls.alloc().initWithCGImage_options_(cg_image, {})
        ret = handler.performRequests_error_([req], None)
        if isinstance(ret, tuple):
            ok = bool(ret[0])
            err = ret[1] if len(ret) > 1 else None
        else:
            ok = bool(ret)
            err = None
        if not ok:
            raise RuntimeError(f"Vision OCR performRequests failed: {err}")

        for obs in req.results() or ():
            cands = obs.topCandidates_(1) or ()
            if not cands:
                continue
            top = cands[0]
            text = str(top.string() or "").strip()
            if not text:
                continue
            try:
                conf = float(top.confidence())
            except Exception:  # noqa: BLE001
                conf = 1.0
            lines.append(OcrLine(text=text, confidence=conf, bbox=_extract_bbox(obs)))
    return lines


class MacOSScreenOcrBackend:
    """Default macOS single-window Quartz capture + Apple Vision OCR backend."""

    def __init__(
        self,
        *,
        quartz_module: Any | None = None,
        languages: Sequence[str] = DEFAULT_OCR_LANGUAGES,
    ) -> None:
        self._quartz_module = quartz_module
        self._languages = tuple(languages)

    def _quartz(self) -> Any | None:
        return _load_quartz(self._quartz_module)

    def has_permission(self) -> bool:
        return has_screen_capture_permission(quartz_module=self._quartz())

    def request_permission(self) -> bool:
        return request_screen_capture_permission(quartz_module=self._quartz())

    def get_frontmost_app(self) -> tuple[int | None, str, str]:
        if sys.platform != "darwin":
            return None, "", ""
        try:
            from AppKit import NSWorkspace  # type: ignore[import-not-found]

            app = NSWorkspace.sharedWorkspace().frontmostApplication()
            if app is None:
                return None, "", ""
            pid = int(app.processIdentifier())
            bundle = str(app.bundleIdentifier() or "").strip()
            name = str(app.localizedName() or "").strip()
            return pid, bundle, name
        except Exception:  # noqa: BLE001
            return None, "", ""

    def find_frontmost_window(self, pid: int, own_pid: int) -> WindowTarget | None:
        quartz = self._quartz()
        if quartz is None:
            return None
        try:
            opts = int(quartz.kCGWindowListOptionOnScreenOnly) | int(quartz.kCGWindowListExcludeDesktopElements)
            windows = quartz.CGWindowListCopyWindowInfo(opts, quartz.kCGNullWindowID)
        except Exception:  # noqa: BLE001
            return None
        if not windows:
            return None
        return select_frontmost_window(windows, frontmost_pid=pid, own_pid=own_pid)

    def capture_window_image(self, window_id: int) -> Any | None:
        quartz = self._quartz()
        if quartz is None or window_id <= 0:
            return None
        try:
            return quartz.CGWindowListCreateImage(
                quartz.CGRectNull,
                quartz.kCGWindowListOptionIncludingWindow,
                int(window_id),
                quartz.kCGWindowImageBoundsIgnoreFraming,
            )
        except Exception:  # noqa: BLE001
            return None

    def recognize_text(self, image: Any) -> Sequence[OcrLine]:
        return recognize_cgimage_with_vision(image, languages=self._languages)

    def release_image(self, image: Any) -> None:
        # PyObjC CGImageRef objects are owned with already_cfretained=True and automatically
        # CFReleased when Python drops the reference; never call raw CFRelease on them.
        release_fn = getattr(image, "release", None)
        if callable(release_fn) and not type(image).__module__.startswith(("Quartz", "CoreGraphics", "objc")):
            try:
                release_fn()
            except Exception:  # noqa: BLE001
                pass


_DEFAULT_BACKEND: MacOSScreenOcrBackend | None = None


def _get_default_backend() -> ScreenCaptureBackend:
    global _DEFAULT_BACKEND
    if _DEFAULT_BACKEND is None:
        _DEFAULT_BACKEND = MacOSScreenOcrBackend()
    return _DEFAULT_BACKEND





