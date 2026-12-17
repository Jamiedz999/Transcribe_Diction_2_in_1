"""macOS Accessibility cursor context capture and password-field privacy guards.

Pure-Python testable through an injectable ``AXReader`` boundary so unit tests
run headlessly without macOS Accessibility permissions or UI focus.
"""
from __future__ import annotations

from collections.abc import Callable, Collection
import ctypes
from dataclasses import dataclass
import logging
import sys
import threading
import time
from typing import Any, Protocol

MAX_BEFORE_CURSOR_CHARS = 500
MAX_AFTER_CURSOR_CHARS = 300
MAX_SELECTED_TEXT_CHARS = 500
MAX_WINDOW_TITLE_CHARS = 200
MAX_FALLBACK_DOC_CHARS = 200_000
DEFAULT_AX_TIMEOUT_SEC = 0.15

SECURE_FIELD_ROLES = frozenset({"AXSecureTextField"})

_CARBON_LOCK = threading.Lock()
_CARBON_SECURE_FN: Callable[[], int] | None = None
_CARBON_LOAD_ATTEMPTED = False


def is_secure_event_input_enabled() -> bool:
    """Query macOS Carbon ``IsSecureEventInputEnabled()`` safely (zero-latency, no permissions)."""
    global _CARBON_SECURE_FN, _CARBON_LOAD_ATTEMPTED
    if sys.platform != "darwin":
        return False
    fn = _CARBON_SECURE_FN
    if fn is None:
        with _CARBON_LOCK:
            if not _CARBON_LOAD_ATTEMPTED:
                loaded_fn: Callable[[], int] | None = None
                try:
                    carbon = ctypes.CDLL("/System/Library/Frameworks/Carbon.framework/Carbon")
                    secure_fn = carbon.IsSecureEventInputEnabled
                    secure_fn.argtypes = []
                    secure_fn.restype = ctypes.c_uint8
                    loaded_fn = secure_fn
                except Exception:  # noqa: BLE001
                    loaded_fn = None
                _CARBON_SECURE_FN = loaded_fn
                _CARBON_LOAD_ATTEMPTED = True
            fn = _CARBON_SECURE_FN
    if fn is None:
        return False
    try:
        return bool(fn())
    except Exception:  # noqa: BLE001
        return False


class AXReader(Protocol):
    """System-boundary interface for macOS Accessibility & Carbon secure input."""

    def is_secure_input_enabled(self) -> bool: ...

    def is_process_trusted(self) -> bool: ...

    def get_focused_element(self, timeout_sec: float) -> Any | None: ...

    def get_focused_window_title(self, timeout_sec: float) -> str | None: ...

    def get_role(self, element: Any) -> str | None: ...

    def get_subrole(self, element: Any) -> str | None: ...

    def get_selected_range(self, element: Any) -> tuple[int, int] | None: ...

    def get_selected_text(self, element: Any) -> str | None: ...

    def get_number_of_characters(self, element: Any) -> int | None: ...

    def get_string_for_range(self, element: Any, location: int, length: int) -> str | None: ...

    def get_value(self, element: Any) -> str | None: ...


@dataclass(frozen=True)
class CursorContext:
    """Bounded local cursor context captured from the active macOS input field."""

    window_title: str = ""
    before_cursor: str = ""
    after_cursor: str = ""
    selected_text: str = ""
    is_secure_field: bool = False
    skipped_reason: str | None = None
    elapsed_ms: float = 0.0

    @property
    def is_empty(self) -> bool:
        return not (
            self.window_title
            or self.before_cursor
            or self.after_cursor
            or self.selected_text
        )


def unpack_cf_range(raw: object) -> tuple[int, int] | None:
    """Safely unpack a PyObjC CFRange (either tuple ``(loc, len)`` or object with ``.location``/``.length``)."""
    if raw is None or isinstance(raw, (str, bytes, bool)):
        return None
    if hasattr(raw, "location") and hasattr(raw, "length"):
        loc_raw = getattr(raw, "location")
        len_raw = getattr(raw, "length")
    elif isinstance(raw, (tuple, list)) and len(raw) == 2:
        loc_raw, len_raw = raw[0], raw[1]
    else:
        return None
    if isinstance(loc_raw, bool) or isinstance(len_raw, bool):
        return None
    try:
        loc = int(loc_raw)
        length = int(len_raw)
    except (TypeError, ValueError):
        return None
    if loc < 0 or length < 0:
        return None
    return loc, length


def extract_ax_range(ax_value: object, *, ax_module: Any | None = None) -> tuple[int, int] | None:
    """Extract ``(location, length)`` from an ``AXValueRef`` containing a ``CFRange``."""
    if ax_value is None:
        return None
    mod = ax_module
    if mod is None:
        try:
            import ApplicationServices as _ax  # type: ignore[import-not-found]
        except Exception:  # noqa: BLE001
            return None
        mod = _ax
    try:
        ok, rng = mod.AXValueGetValue(ax_value, mod.kAXValueCFRangeType, None)
    except Exception:  # noqa: BLE001
        return None
    if not ok:
        return None
    return unpack_cf_range(rng)


def _truncate_head(text: str | None, limit: int) -> str:
    if not text or limit <= 0:
        return ""
    return text[:limit]


def _truncate_tail(text: str | None, limit: int) -> str:
    if not text or limit <= 0:
        return ""
    return text[-limit:]


def _utf16_slice(text: str, start: int, end: int | None = None) -> str:
    """Slice a Python string using macOS AX UTF-16 code-unit indices."""
    encoded = text.encode("utf-16-le")
    lo = max(0, start) * 2
    hi = None if end is None else max(0, end) * 2
    return encoded[lo:hi].decode("utf-16-le", errors="ignore")


def _is_secure_role_or_subrole(element: Any, reader: AXReader) -> bool:
    try:
        role = reader.get_role(element)
    except Exception:  # noqa: BLE001
        role = None
    if role in SECURE_FIELD_ROLES:
        return True
    try:
        subrole = reader.get_subrole(element)
    except Exception:  # noqa: BLE001
        subrole = None
    return subrole in SECURE_FIELD_ROLES


class MacOSAXReader:
    """Default macOS Accessibility & Carbon secure-input reader."""

    def __init__(
        self,
        *,
        ax_module: Any | None = None,
        secure_input_fn: Callable[[], bool] | None = None,
    ) -> None:
        self._ax_module = ax_module
        self._ax_loaded = ax_module is not None
        self._ax_lock = threading.Lock()
        self._secure_input_fn = secure_input_fn or is_secure_event_input_enabled

    def _ax(self) -> Any | None:
        mod = self._ax_module
        if mod is not None:
            return mod
        with self._ax_lock:
            if not self._ax_loaded:
                loaded: Any | None = None
                try:
                    import ApplicationServices as _ax  # type: ignore[import-not-found]
                except Exception:  # noqa: BLE001
                    loaded = None
                else:
                    loaded = _ax
                self._ax_module = loaded
                self._ax_loaded = True
            return self._ax_module

    def _set_timeout(self, ax: Any, element: Any, timeout_sec: float) -> None:
        if element is None or timeout_sec <= 0:
            return
        try:
            ax.AXUIElementSetMessagingTimeout(element, float(timeout_sec))
        except Exception:  # noqa: BLE001
            pass

    def _copy_attr(self, ax: Any, element: Any, attr: Any) -> Any | None:
        if element is None:
            return None
        try:
            err, val = ax.AXUIElementCopyAttributeValue(element, attr, None)
        except Exception:  # noqa: BLE001
            return None
        return val if err == 0 else None

    def is_secure_input_enabled(self) -> bool:
        try:
            return bool(self._secure_input_fn())
        except Exception:  # noqa: BLE001
            return False

    def is_process_trusted(self) -> bool:
        ax = self._ax()
        if ax is None:
            return False
        try:
            return bool(ax.AXIsProcessTrusted())
        except Exception:  # noqa: BLE001
            return False

    def get_focused_element(self, timeout_sec: float) -> Any | None:
        ax = self._ax()
        if ax is None:
            return None
        system = ax.AXUIElementCreateSystemWide()
        self._set_timeout(ax, system, timeout_sec)
        el = self._copy_attr(ax, system, ax.kAXFocusedUIElementAttribute)
        if el is not None:
            self._set_timeout(ax, el, timeout_sec)
        return el

    def get_focused_window_title(self, timeout_sec: float) -> str | None:
        ax = self._ax()
        if ax is None:
            return None
        system = ax.AXUIElementCreateSystemWide()
        self._set_timeout(ax, system, timeout_sec)
        app_el = self._copy_attr(ax, system, ax.kAXFocusedApplicationAttribute)
        if app_el is not None:
            self._set_timeout(ax, app_el, timeout_sec)
            win_el = self._copy_attr(ax, app_el, ax.kAXFocusedWindowAttribute)
            if win_el is not None:
                self._set_timeout(ax, win_el, timeout_sec)
                title = self._copy_attr(ax, win_el, ax.kAXTitleAttribute)
                if isinstance(title, str) and title.strip():
                    return str(title)
        focused = self._copy_attr(ax, system, ax.kAXFocusedUIElementAttribute)
        if focused is not None:
            self._set_timeout(ax, focused, timeout_sec)
            win_el = self._copy_attr(ax, focused, ax.kAXWindowAttribute)
            if win_el is not None:
                self._set_timeout(ax, win_el, timeout_sec)
                title = self._copy_attr(ax, win_el, ax.kAXTitleAttribute)
                if isinstance(title, str) and title.strip():
                    return str(title)
        return None

    def get_role(self, element: Any) -> str | None:
        ax = self._ax()
        if ax is None or element is None:
            return None
        val = self._copy_attr(ax, element, ax.kAXRoleAttribute)
        return str(val) if isinstance(val, str) else None

    def get_subrole(self, element: Any) -> str | None:
        ax = self._ax()
        if ax is None or element is None:
            return None
        val = self._copy_attr(ax, element, ax.kAXSubroleAttribute)
        return str(val) if isinstance(val, str) else None

    def get_selected_range(self, element: Any) -> tuple[int, int] | None:
        ax = self._ax()
        if ax is None or element is None:
            return None
        val = self._copy_attr(ax, element, ax.kAXSelectedTextRangeAttribute)
        return extract_ax_range(val, ax_module=ax)

    def get_selected_text(self, element: Any) -> str | None:
        ax = self._ax()
        if ax is None or element is None:
            return None
        val = self._copy_attr(ax, element, ax.kAXSelectedTextAttribute)
        return str(val) if isinstance(val, str) else None

    def get_number_of_characters(self, element: Any) -> int | None:
        ax = self._ax()
        if ax is None or element is None:
            return None
        val = self._copy_attr(ax, element, ax.kAXNumberOfCharactersAttribute)
        if val is None or isinstance(val, bool):
            return None
        try:
            count = int(val)
        except (TypeError, ValueError):
            return None
        return count if count >= 0 else None

    def get_string_for_range(self, element: Any, location: int, length: int) -> str | None:
        ax = self._ax()
        if ax is None or element is None or location < 0 or length < 0:
            return None
        cf_range_cls = getattr(ax, "CFRange", None)
        range_arg: Any = cf_range_cls(location, length) if callable(cf_range_cls) else (location, length)
        try:
            ax_range = ax.AXValueCreate(ax.kAXValueCFRangeType, range_arg)
        except Exception:  # noqa: BLE001
            try:
                ax_range = ax.AXValueCreate(ax.kAXValueCFRangeType, (location, length))
            except Exception:  # noqa: BLE001
                return None
        if ax_range is None:
            return None
        try:
            err, val = ax.AXUIElementCopyParameterizedAttributeValue(
                element,
                ax.kAXStringForRangeParameterizedAttribute,
                ax_range,
                None,
            )
        except Exception:  # noqa: BLE001
            return None
        return str(val) if err == 0 and isinstance(val, str) else None

    def get_value(self, element: Any) -> str | None:
        ax = self._ax()
        if ax is None or element is None:
            return None
        val = self._copy_attr(ax, element, ax.kAXValueAttribute)
        return str(val) if isinstance(val, str) else None


_DEFAULT_READER_LOCK = threading.Lock()
_DEFAULT_READER: MacOSAXReader | None = None


def _get_default_reader() -> MacOSAXReader:
    global _DEFAULT_READER
    reader = _DEFAULT_READER
    if reader is not None:
        return reader
    with _DEFAULT_READER_LOCK:
        if _DEFAULT_READER is None:
            _DEFAULT_READER = MacOSAXReader()
        return _DEFAULT_READER


def is_secure_focused_element(
    element: Any | None = None,
    *,
    reader: AXReader | None = None,
    timeout_sec: float = DEFAULT_AX_TIMEOUT_SEC,
) -> bool:
    """Return True if macOS Secure Event Input is active or focused element is a password field."""
    active_reader = reader if reader is not None else _get_default_reader()
    try:
        if active_reader.is_secure_input_enabled():
            return True
    except Exception:  # noqa: BLE001
        pass
    target = element
    if target is None:
        try:
            target = active_reader.get_focused_element(timeout_sec)
        except Exception:  # noqa: BLE001
            return False
    if target is None:
        return False
    return _is_secure_role_or_subrole(target, active_reader)


def should_skip_auto_learning(
    *,
    bundle_id: str = "",
    no_learn_apps: Collection[str] = (),
    element: Any | None = None,
    reader: AXReader | None = None,
    timeout_sec: float = DEFAULT_AX_TIMEOUT_SEC,
) -> tuple[bool, str | None]:
    """Decide whether post-paste auto-learning readback must be skipped."""
    if bundle_id and bundle_id in no_learn_apps:
        return True, "no_learn_app"
    active_reader = reader if reader is not None else _get_default_reader()
    try:
        if active_reader.is_secure_input_enabled():
            return True, "secure_event_input"
    except Exception:  # noqa: BLE001
        pass
    target = element
    if target is None:
        try:
            target = active_reader.get_focused_element(timeout_sec)
        except Exception:  # noqa: BLE001
            target = None
    if target is not None and _is_secure_role_or_subrole(target, active_reader):
        return True, "secure_text_field"
    return False, None


def capture_cursor_context(
    *,
    reader: AXReader | None = None,
    max_before: int = MAX_BEFORE_CURSOR_CHARS,
    max_after: int = MAX_AFTER_CURSOR_CHARS,
    max_selected: int = MAX_SELECTED_TEXT_CHARS,
    max_window_title: int = MAX_WINDOW_TITLE_CHARS,
    max_fallback_doc_chars: int = MAX_FALLBACK_DOC_CHARS,
    timeout_sec: float = DEFAULT_AX_TIMEOUT_SEC,
    deadline_sec: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    logger: logging.Logger | None = None,
) -> CursorContext:
    """Capture bounded cursor context using parameterized AX reads first."""
    active_reader = reader if reader is not None else _get_default_reader()
    active_logger = logger if logger is not None else logging.getLogger("qwen-dictation")
    t0 = clock()
    effective_deadline = deadline_sec if deadline_sec is not None else max(timeout_sec * 2.0, 0.25)

    def _elapsed_ms() -> float:
        return max(0.0, (clock() - t0) * 1000.0)

    def _timed_out() -> bool:
        return effective_deadline > 0 and (clock() - t0) >= effective_deadline

    window_title = ""
    before_cursor = ""
    after_cursor = ""
    selected_text = ""

    try:
        # Hard privacy boundary #1: system-wide Secure Event Input (password / sudo / 1Password)
        if active_reader.is_secure_input_enabled():
            active_logger.info("光标上下文跳过：系统处于安全输入模式")
            return CursorContext(
                is_secure_field=True,
                skipped_reason="secure_event_input",
                elapsed_ms=_elapsed_ms(),
            )

        if not active_reader.is_process_trusted():
            active_logger.info("光标上下文跳过：缺少辅助功能权限")
            return CursorContext(
                skipped_reason="not_trusted",
                elapsed_ms=_elapsed_ms(),
            )

        el = active_reader.get_focused_element(timeout_sec)
        if el is None:
            return CursorContext(skipped_reason="no_focused_element", elapsed_ms=_elapsed_ms())

        # Hard privacy boundary #2: password text field role/subrole BEFORE reading any text or title
        if _is_secure_role_or_subrole(el, active_reader):
            active_logger.info("光标上下文跳过：当前焦点为密码框")
            return CursorContext(
                is_secure_field=True,
                skipped_reason="secure_text_field",
                elapsed_ms=_elapsed_ms(),
            )

        if _timed_out():
            active_logger.warning("光标上下文读取超时（用时 %.1fms）", _elapsed_ms())
            return CursorContext(skipped_reason="timeout", elapsed_ms=_elapsed_ms())

        try:
            raw_title = active_reader.get_focused_window_title(timeout_sec)
            window_title = _truncate_head((raw_title or "").strip(), max_window_title)
        except Exception as exc:  # noqa: BLE001
            active_logger.warning("读取窗口标题失败（忽略并继续）：%s", exc)

        if _timed_out():
            active_logger.warning("光标上下文读取超时（用时 %.1fms）", _elapsed_ms())
            return CursorContext(
                window_title=window_title,
                skipped_reason="timeout",
                elapsed_ms=_elapsed_ms(),
            )

        sel_range = active_reader.get_selected_range(el)
        if sel_range is None:
            if not _timed_out():
                selected_text = _truncate_head(active_reader.get_selected_text(el), max_selected)
            return CursorContext(
                window_title=window_title,
                selected_text=selected_text,
                skipped_reason="no_selected_range",
                elapsed_ms=_elapsed_ms(),
            )

        loc, sel_len = sel_range
        if loc < 0 or sel_len < 0:
            return CursorContext(
                window_title=window_title,
                skipped_reason="invalid_selected_range",
                elapsed_ms=_elapsed_ms(),
            )

        if _timed_out():
            active_logger.warning("光标上下文读取超时（用时 %.1fms）", _elapsed_ms())
            return CursorContext(
                window_title=window_title,
                skipped_reason="timeout",
                elapsed_ms=_elapsed_ms(),
            )

        num_chars = active_reader.get_number_of_characters(el)
        if num_chars is not None and num_chars < 0:
            num_chars = None

        before_raw: str | None = None
        need_before = loc > 0 and max_before > 0
        if need_before and not _timed_out():
            before_start = max(0, loc - max_before)
            before_req = loc - before_start
            before_raw = active_reader.get_string_for_range(el, before_start, before_req)

        after_raw: str | None = None
        after_start = loc + sel_len
        if max_after > 0:
            if num_chars is not None:
                after_req = min(max_after, max(0, num_chars - after_start))
            else:
                after_req = max_after
        else:
            after_req = 0
        need_after = after_req > 0
        if need_after and not _timed_out():
            after_raw = active_reader.get_string_for_range(el, after_start, after_req)

        if sel_len > 0 and max_selected > 0 and not _timed_out():
            sel_raw = active_reader.get_string_for_range(el, loc, min(sel_len, max_selected))
            if sel_raw is None and sel_len <= max_fallback_doc_chars and not _timed_out():
                sel_raw = active_reader.get_selected_text(el)
            selected_text = _truncate_head(sel_raw, max_selected)

        before_cursor = _truncate_tail(before_raw, max_before)
        after_cursor = _truncate_head(after_raw, max_after)
        skipped_reason: str | None = None

        if _timed_out():
            active_logger.warning("光标上下文读取超时（用时 %.1fms）", _elapsed_ms())
            return CursorContext(
                window_title=window_title,
                before_cursor=before_cursor,
                after_cursor=after_cursor,
                selected_text=selected_text,
                skipped_reason="timeout",
                elapsed_ms=_elapsed_ms(),
            )

        # Fall back to AXValue ONLY when parameterized range reads failed completely
        # AND the document is within the safe size cap.
        range_attempted = need_before or need_after
        range_succeeded = (before_raw is not None) or (after_raw is not None)
        if range_attempted and not range_succeeded:
            est_doc_chars = num_chars if num_chars is not None else after_start
            if est_doc_chars > max_fallback_doc_chars:
                active_logger.info(
                    "光标上下文跳过 AXValue 回退：文档过大（至少 %d 字符 > %d）",
                    est_doc_chars,
                    max_fallback_doc_chars,
                )
                skipped_reason = "doc_too_large"
            else:
                full_text = active_reader.get_value(el)
                if isinstance(full_text, str):
                    if need_before:
                        before_slice = _utf16_slice(full_text, max(0, loc - max_before * 2), loc)
                        before_cursor = _truncate_tail(before_slice, max_before)
                    if need_after:
                        after_slice = _utf16_slice(full_text, after_start, after_start + max_after * 2)
                        after_cursor = _truncate_head(after_slice, max_after)
                    if sel_len > 0 and not selected_text and max_selected > 0:
                        sel_slice = _utf16_slice(full_text, loc, loc + min(sel_len, max_selected * 2))
                        selected_text = _truncate_head(sel_slice, max_selected)
                else:
                    skipped_reason = "ax_value_unavailable"

        return CursorContext(
            window_title=window_title,
            before_cursor=before_cursor,
            after_cursor=after_cursor,
            selected_text=selected_text,
            skipped_reason=skipped_reason,
            elapsed_ms=_elapsed_ms(),
        )
    except Exception as exc:  # noqa: BLE001
        active_logger.warning("读取光标上下文失败，静默降级：%s", exc)
        return CursorContext(
            window_title=window_title,
            before_cursor=before_cursor,
            after_cursor=after_cursor,
            selected_text=selected_text,
            skipped_reason="ax_error",
            elapsed_ms=_elapsed_ms(),
        )
