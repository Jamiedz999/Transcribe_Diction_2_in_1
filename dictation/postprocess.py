"""Pure-Python dictation settings persistence and optional LLM post-correction pipeline."""
from __future__ import annotations

import atexit
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
import unicodedata

try:
    import core.llm_proofread as _llm
except ImportError:
    import llm_proofread as _llm  # type: ignore[no-redef]

try:
    import core.textproc as _textproc
except ImportError:
    import textproc as _textproc  # type: ignore[no-redef]

try:
    import dictation.recent_memory as _recent_memory
except ImportError:
    try:
        import recent_memory as _recent_memory  # type: ignore[no-redef]
    except ImportError:
        _recent_memory = None  # type: ignore[assignment]

LLMConfig = _llm.LLMConfig
LLMProfileInfo = _llm.LLMProfileInfo
LLMProfilesState = _llm.LLMProfilesState
OpenAICompatibleClient = _llm.OpenAICompatibleClient
DEFAULT_DICTATION_TIMEOUT = _llm.DEFAULT_DICTATION_TIMEOUT_SECONDS
ensure_llm_config_file = _llm.ensure_llm_config_file
list_llm_profiles = _llm.list_llm_profiles
load_dictation_llm_config = _llm.load_dictation_llm_config
proofread_dictation = _llm.proofread_dictation
_set_active_llm_profile_file = _llm.set_active_llm_profile

apply_replacements = _textproc.apply_replacements
clean_fillers = _textproc.clean_fillers
normalize_chinese_numbers = _textproc.normalize_chinese_numbers

DEFAULT_SETTINGS: dict[str, bool] = {
    "echo_cancel": False,
    "auto_mute_output": True,
    "llm_polish": False,
    "streaming_dictation": False,
    "screen_ocr": True,
}
MUTUALLY_EXCLUSIVE_SETTINGS: dict[str, tuple[str, ...]] = {
    "auto_mute_output": ("echo_cancel",),
    "echo_cancel": ("auto_mute_output",),
}
DEFAULT_LLM_MIN_CHARS = 6
_SELF_CORRECTION_CUE_RE = re.compile(
    r"(?:"
    r"不对|不是|说错了|错了|重说|改成|换成|改|准确来说|确切地说|或者说"
    r"|(?:^|[，,。、；;\s])不(?:[，,。、；;\s]|$)"
    r"|\b(?:i\s+mean|wait\s+no|actually|sorry)\b"
    r"|(?:^|[\s,，。、])no(?:\s*[,，]|\s+)"
    r")",
    re.IGNORECASE,
)


def _has_self_correction_cue(text: str) -> bool:
    return bool(_SELF_CORRECTION_CUE_RE.search(text))

_CLIENT_CACHE_LOCK = threading.Lock()
_cached_client_key: tuple[LLMConfig, object] | None = None
_cached_client: OpenAICompatibleClient | None = None


def _close_client_quietly(client: object | None) -> None:
    if client is None:
        return
    close_fn = getattr(client, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:  # noqa: BLE001
            pass


def close_dictation_llm_client() -> None:
    """Close and clear the cached dictation LLM client and its persistent connections."""
    global _cached_client_key, _cached_client
    with _CLIENT_CACHE_LOCK:
        old_client = _cached_client
        _cached_client = None
        _cached_client_key = None
    _close_client_quietly(old_client)


def set_active_llm_profile(profile: str, config_path: Path | None = None) -> LLMProfileInfo:
    """Switch the active LLM profile in llm.json and close any cached Keep-Alive client."""
    info = _set_active_llm_profile_file(profile, config_path=config_path)
    close_dictation_llm_client()
    return info


def _get_or_create_dictation_client(
    cfg: LLMConfig,
    client_factory: Callable[[LLMConfig], OpenAICompatibleClient] | None,
) -> OpenAICompatibleClient:
    global _cached_client_key, _cached_client
    effective_factory = client_factory or OpenAICompatibleClient
    with _CLIENT_CACHE_LOCK:
        if (
            _cached_client is not None
            and _cached_client_key is not None
            and _cached_client_key[0] == cfg
            and _cached_client_key[1] is effective_factory
        ):
            return _cached_client

    new_client = effective_factory(cfg)
    old_client: OpenAICompatibleClient | None = None
    with _CLIENT_CACHE_LOCK:
        if (
            _cached_client is not None
            and _cached_client_key is not None
            and _cached_client_key[0] == cfg
            and _cached_client_key[1] is effective_factory
        ):
            # Another thread initialized the exact same client concurrently.
            old_client = new_client
            result = _cached_client
        else:
            old_client = _cached_client
            _cached_client = new_client
            _cached_client_key = (cfg, effective_factory)
            result = new_client
    _close_client_quietly(old_client)
    return result


atexit.register(close_dictation_llm_client)


@dataclass(frozen=True)
class PostprocessResult:
    """Structured dictation post-processing output for pasting and diagnostics."""

    raw_text: str
    cleaned_text: str
    final_text: str
    used_llm: bool
    skipped_reason: str | None = None
    fallback_reason: str | None = None
    elapsed_llm_sec: float | None = None


def load_settings(path: Path) -> dict[str, object]:
    """Load dictation settings from JSON, falling back to safe defaults on missing/corrupt data."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = {}
    if not isinstance(raw, dict):
        raw = {}
    merged: dict[str, object] = {**DEFAULT_SETTINGS, **raw}
    for key in DEFAULT_SETTINGS:
        merged[key] = bool(merged.get(key))
    # Enforce mutual exclusion deterministically: legacy or conflicting configs with
    # echo_cancel=True keep echo_cancel so existing users aren't unexpectedly muted.
    if merged.get("echo_cancel") and merged.get("auto_mute_output"):
        merged["auto_mute_output"] = False
    return merged


def save_settings(path: Path, settings: Mapping[str, object]) -> None:
    """Persist dictation settings atomically as UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp_path.write_text(json.dumps(dict(settings), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def toggle_setting(path: Path, settings: dict[str, object], key: str) -> bool:
    """Flip a boolean setting in place, enforce mutual exclusion, save atomically, and return the new state."""
    new_value = not bool(settings.get(key))
    settings[key] = new_value
    if new_value:
        for other_key in MUTUALLY_EXCLUSIVE_SETTINGS.get(key, ()):
            settings[other_key] = False
    save_settings(path, settings)
    return new_value


def _effective_char_count(text: str) -> int:
    return sum(
        1
        for ch in text
        if not ch.isspace() and not unicodedata.category(ch).startswith("P")
    )


def postprocess_utterance(
    raw_text: str,
    *,
    hotwords: Sequence[str] = (),
    replacements: Sequence[tuple[str, str]] = (),
    correction_hints: Sequence[tuple[str, str]] = (),
    recent_history: Sequence[str] = (),
    llm_enabled: bool = False,
    app_name: str | None = None,
    bundle_id: str | None = None,
    window_title: str | None = None,
    before_cursor: str | None = None,
    after_cursor: str | None = None,
    selected_text: str | None = None,
    screen_text: str | None = None,
    cursor_context: object | None = None,
    is_secure_input: bool = False,
    config_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    client_factory: Callable[[LLMConfig], OpenAICompatibleClient] | None = None,
    logger: logging.Logger | None = None,
) -> PostprocessResult:
    """Clean ASR output locally and optionally apply fast LLM post-correction with safe fallback.

    Local cleanup runs in a deterministic order:
    ``clean_fillers`` -> ``normalize_chinese_numbers`` -> ``apply_replacements``
    so explicit user replacement rules always take final precedence.
    """
    active_logger = logger if logger is not None else logging.getLogger("qwen-dictation")
    raw = (raw_text or "").strip()
    cleaned = apply_replacements(normalize_chinese_numbers(clean_fillers(raw)), list(replacements))

    if raw:
        active_logger.info("原始识别: %s", raw)
    if cleaned != raw:
        active_logger.info("本地整理: %s", cleaned)

    if not cleaned:
        return PostprocessResult(
            raw_text=raw,
            cleaned_text="",
            final_text="",
            used_llm=False,
            skipped_reason="empty",
        )

    if not llm_enabled:
        return PostprocessResult(
            raw_text=raw,
            cleaned_text=cleaned,
            final_text=cleaned,
            used_llm=False,
            skipped_reason="disabled",
        )

    effective_len = _effective_char_count(cleaned)
    if effective_len < DEFAULT_LLM_MIN_CHARS and not _has_self_correction_cue(cleaned):
        active_logger.info("大模型校对跳过（短句 %d 字 < %d）", effective_len, DEFAULT_LLM_MIN_CHARS)
        return PostprocessResult(
            raw_text=raw,
            cleaned_text=cleaned,
            final_text=cleaned,
            used_llm=False,
            skipped_reason="too_short",
        )

    is_secure_field = bool(getattr(cursor_context, "is_secure_field", False)) if cursor_context is not None else False
    raw_window_title = (
        window_title
        if window_title is not None
        else (getattr(cursor_context, "window_title", None) if cursor_context is not None else None)
    )
    sensitive_check = (
        getattr(_recent_memory, "is_sensitive_memory_context", None)
        if _recent_memory is not None
        else None
    )
    is_sensitive_context = (
        bool(
            sensitive_check(
                bundle_id=bundle_id or "",
                app_name=app_name or "",
                window_title=raw_window_title or "",
                is_secure_field=is_secure_field,
                is_secure_input=is_secure_input,
            )
        )
        if callable(sensitive_check)
        else (is_secure_field or is_secure_input)
    )

    if is_secure_field or is_secure_input or is_sensitive_context:
        if is_secure_field or is_secure_input:
            active_logger.info("密码框/安全输入保护：本次云端润色不附带光标、屏幕上下文、短期对话记忆或纠错参考")
        else:
            active_logger.info("敏感应用/窗口安全保护：本次云端润色不附带光标、屏幕上下文、短期对话记忆或纠错参考")
        eff_window_title = None
        eff_before = None
        eff_after = None
        eff_selected = None
        eff_screen = None
        eff_history: Sequence[str] = ()
        eff_hints: Sequence[tuple[str, str]] = ()
    else:
        eff_window_title = raw_window_title
        eff_before = (
            before_cursor
            if before_cursor is not None
            else (getattr(cursor_context, "before_cursor", None) if cursor_context is not None else None)
        )
        eff_after = (
            after_cursor
            if after_cursor is not None
            else (getattr(cursor_context, "after_cursor", None) if cursor_context is not None else None)
        )
        eff_selected = (
            selected_text
            if selected_text is not None
            else (getattr(cursor_context, "selected_text", None) if cursor_context is not None else None)
        )
        eff_screen = screen_text
        eff_history = recent_history
        eff_hints = correction_hints

    t0 = time.monotonic()
    try:
        try:
            cfg = load_dictation_llm_config(config_path=config_path, env=env)
        except Exception:
            close_dictation_llm_client()
            raise
        client = _get_or_create_dictation_client(cfg, client_factory)
        corrected = proofread_dictation(
            cleaned,
            client,
            hotwords=hotwords,
            correction_hints=eff_hints,
            recent_history=eff_history,
            app_name=app_name,
            window_title=eff_window_title,
            before_cursor=eff_before,
            after_cursor=eff_after,
            selected_text=eff_selected,
            screen_text=eff_screen,
        )
    except Exception as exc:  # noqa: BLE001
        elapsed = time.monotonic() - t0
        reason = str(exc) or exc.__class__.__name__
        active_logger.warning("大模型校对回退到本地结果（用时 %.2fs，原因：%s）", elapsed, reason)
        return PostprocessResult(
            raw_text=raw,
            cleaned_text=cleaned,
            final_text=cleaned,
            used_llm=False,
            fallback_reason=reason,
            elapsed_llm_sec=elapsed,
        )

    elapsed = time.monotonic() - t0
    app_label = (app_name or "").strip() or "未知"
    if corrected != cleaned:
        active_logger.info("大模型校对（用时 %.2fs，应用=%s）: %s", elapsed, app_label, corrected)
    else:
        active_logger.info("大模型校对无修改（用时 %.2fs，应用=%s）", elapsed, app_label)

    return PostprocessResult(
        raw_text=raw,
        cleaned_text=cleaned,
        final_text=corrected,
        used_llm=True,
        elapsed_llm_sec=elapsed,
    )


@dataclass(frozen=True)
class DeliveryResult:
    """Outcome of attempting to deliver recognized dictation text to the active app."""

    method: str  # "pasted" | "copied"
    reason: str
    flash_text: str | None = None
    flash_seconds: float = 3.0
    flash_mode: str = "ok"


def deliver_text(
    text: str,
    *,
    detect_target: Callable[[], tuple[bool, str]],
    can_post_event: Callable[[], bool],
    paste_fn: Callable[[str], None],
    copy_fn: Callable[[str], None],
    logger: logging.Logger | None = None,
) -> DeliveryResult:
    """Paste recognized text when possible, otherwise keep it on the clipboard for manual Cmd+V."""
    active_logger = logger if logger is not None else logging.getLogger("qwen-dictation")
    can_paste, why = True, "检测出错，默认粘贴"
    try:
        can_paste, why = detect_target()
    except Exception:  # noqa: BLE001
        active_logger.exception("检测输入框出错")
    active_logger.info("输入目标：%s", why)

    if not can_paste:
        copy_fn(text)
        active_logger.info("没有输入框，已复制到剪贴板")
        return DeliveryResult(
            method="copied",
            reason="no_input_target",
            flash_text="没找到输入框，已复制，按 ⌘V 粘贴",
            flash_seconds=3.0,
            flash_mode="ok",
        )

    try:
        post_allowed = bool(can_post_event())
    except Exception:  # noqa: BLE001
        active_logger.exception("检查辅助功能权限出错，回退为复制到剪贴板")
        post_allowed = False

    if not post_allowed:
        copy_fn(text)
        active_logger.warning("缺少“辅助功能”权限（无法发送 ⌘V），已复制到剪贴板")
        return DeliveryResult(
            method="copied",
            reason="no_post_event_permission",
            flash_text="缺少辅助功能权限，已复制，按 ⌘V 粘贴",
            flash_seconds=3.5,
            flash_mode="info",
        )

    try:
        paste_fn(text)
        active_logger.info("已粘贴")
        return DeliveryResult(method="pasted", reason="ok")
    except Exception:  # noqa: BLE001
        active_logger.exception("粘贴失败，回退为复制到剪贴板")
        copy_fn(text)
        return DeliveryResult(
            method="copied",
            reason="paste_error",
            flash_text="自动粘贴失败，已复制，按 ⌘V 粘贴",
            flash_seconds=3.5,
            flash_mode="info",
        )


@dataclass(frozen=True)
class ProfileMenuEntry:
    """Menu item descriptor for the macOS LLM profile switcher submenu."""

    title: str
    profile_name: str | None
    checked: bool = False
    enabled: bool = False


def build_profile_menu_entries(config_path: Path | None = None) -> tuple[str, list[ProfileMenuEntry]]:
    """Build submenu title and entries reflecting current llm.json state without crashing."""
    state = list_llm_profiles(config_path)
    if state.error:
        return (
            "切换校对模型（配置有误）",
            [ProfileMenuEntry(title=f"配置解析失败：{state.error}", profile_name=None, enabled=False)],
        )
    if not state.exists:
        return (
            "切换校对模型",
            [
                ProfileMenuEntry(
                    title="尚未创建 llm.json（点击“编辑大模型配置…”初始化）",
                    profile_name=None,
                    enabled=False,
                )
            ],
        )
    if not state.is_multi_profile:
        model_label = state.legacy_model or "未填写 model"
        submenu_title = (
            f"切换校对模型（单模型：{state.legacy_model}）"
            if state.legacy_model
            else "切换校对模型（单模型配置）"
        )
        return (
            submenu_title,
            [
                ProfileMenuEntry(title=f"当前使用单模型配置：{model_label}", profile_name=None, enabled=False),
                ProfileMenuEntry(
                    title="在 llm.json 中添加 profiles 字段即可一键切换",
                    profile_name=None,
                    enabled=False,
                ),
            ],
        )

    entries: list[ProfileMenuEntry] = []
    if state.active and not state.active_valid:
        submenu_title = "切换校对模型（当前方案无效）"
        entries.append(
            ProfileMenuEntry(
                title=f"当前 active「{state.active}」无效，请重新选择",
                profile_name=None,
                enabled=False,
            )
        )
    elif state.active_valid and state.active:
        submenu_title = f"切换校对模型（当前：{state.active}）"
    else:
        submenu_title = "切换校对模型（未选择方案）"

    if not state.profiles:
        entries.append(
            ProfileMenuEntry(
                title="llm.json 中尚未配置任何模型方案",
                profile_name=None,
                enabled=False,
            )
        )
        return submenu_title, entries

    for info in state.profiles:
        label = f"{info.name}（{info.model}）" if info.model else info.name
        if not info.has_api_key:
            label += " · 未填密钥"
        entries.append(
            ProfileMenuEntry(
                title=label,
                profile_name=info.name,
                checked=info.active,
                enabled=True,
            )
        )
    return submenu_title, entries
