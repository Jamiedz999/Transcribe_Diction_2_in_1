"""Pure-Python dictation settings persistence and optional LLM post-correction pipeline."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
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

LLMConfig = _llm.LLMConfig
OpenAICompatibleClient = _llm.OpenAICompatibleClient
DEFAULT_DICTATION_TIMEOUT = _llm.DEFAULT_DICTATION_TIMEOUT_SECONDS
load_dictation_llm_config = _llm.load_dictation_llm_config
proofread_dictation = _llm.proofread_dictation

apply_replacements = _textproc.apply_replacements
clean_fillers = _textproc.clean_fillers

DEFAULT_SETTINGS: dict[str, bool] = {
    "echo_cancel": False,
    "llm_polish": False,
}
DEFAULT_LLM_MIN_CHARS = 6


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
    return merged


def save_settings(path: Path, settings: Mapping[str, object]) -> None:
    """Persist dictation settings atomically as UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp_path.write_text(json.dumps(dict(settings), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def toggle_setting(path: Path, settings: dict[str, object], key: str) -> bool:
    """Flip a boolean setting in place, save it to disk, and return the new state."""
    new_value = not bool(settings.get(key))
    settings[key] = new_value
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
    llm_enabled: bool = False,
    app_name: str | None = None,
    config_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    client_factory: Callable[[LLMConfig], OpenAICompatibleClient] | None = None,
    logger: logging.Logger | None = None,
) -> PostprocessResult:
    """Clean ASR output locally and optionally apply fast LLM post-correction with safe fallback."""
    active_logger = logger if logger is not None else logging.getLogger("qwen-dictation")
    raw = (raw_text or "").strip()
    cleaned = apply_replacements(clean_fillers(raw), list(replacements))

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
    if effective_len < DEFAULT_LLM_MIN_CHARS:
        active_logger.info("大模型校对跳过（短句 %d 字 < %d）", effective_len, DEFAULT_LLM_MIN_CHARS)
        return PostprocessResult(
            raw_text=raw,
            cleaned_text=cleaned,
            final_text=cleaned,
            used_llm=False,
            skipped_reason="too_short",
        )

    t0 = time.monotonic()
    try:
        cfg = load_dictation_llm_config(config_path=config_path, env=env)
        client = (client_factory or OpenAICompatibleClient)(cfg)
        corrected = proofread_dictation(
            cleaned,
            client,
            hotwords=hotwords,
            app_name=app_name,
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
