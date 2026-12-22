"""In-memory window-isolated short-term conversation memory for real-time voice dictation.

Pure Python (stdlib only), strictly in RAM (never persisted to disk), and thread-safe.
Supports both package imports (``dictation.recent_memory``) and flat installed imports
(``recent_memory``).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import threading
import time

try:
    import dictation.screen_ocr as _screen_ocr
except ImportError:
    try:
        import screen_ocr as _screen_ocr  # type: ignore[no-redef]
    except ImportError:
        _screen_ocr = None  # type: ignore[assignment]

DEFAULT_TTL_SEC = 180.0
DEFAULT_MAX_ITEMS = 4
DEFAULT_MAX_TOTAL_CHARS = 400


@dataclass(frozen=True)
class SessionKey:
    """Strict isolation key combining foreground application identity and window title."""

    app_id: str
    window_title: str


@dataclass(frozen=True)
class MemoryContext:
    """Foreground app/window identity and security state bundled for memory & hit-tracking guards."""

    bundle_id: str = ""
    app_name: str = ""
    window_title: str = ""
    is_secure: bool = False


@dataclass(frozen=True)
class MemoryEntry:
    """Single finalized dictation utterance retained in volatile memory."""

    text: str
    timestamp: float


def is_sensitive_memory_context(
    *,
    bundle_id: str = "",
    app_name: str = "",
    window_title: str = "",
    is_secure_field: bool = False,
    is_secure_input: bool = False,
) -> bool:
    """Return True when privacy boundaries forbid recording or reading short-term memory."""
    if is_secure_field or is_secure_input:
        return True
    checker = getattr(_screen_ocr, "check_sensitive_screen_target", None) if _screen_ocr is not None else None
    if callable(checker):
        sensitive, _ = checker(
            bundle_id=bundle_id,
            window_title=window_title,
            is_secure_field=False,
        )
        if sensitive:
            return True
        if app_name and app_name.strip():
            sensitive_app, _ = checker(
                bundle_id="",
                window_title=app_name,
                is_secure_field=False,
            )
            if sensitive_app:
                return True
    return False


class RecentConversationMemory:
    """Volatile sliding-window memory isolated by (application, window title).

    Keeps at most ``max_items`` finalized utterances within ``ttl_sec`` seconds and
    ``max_total_chars`` total characters per window session. Never writes to disk.
    """

    def __init__(
        self,
        *,
        ttl_sec: float = DEFAULT_TTL_SEC,
        max_items: int = DEFAULT_MAX_ITEMS,
        max_total_chars: int = DEFAULT_MAX_TOTAL_CHARS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_sec <= 0:
            raise ValueError("ttl_sec 必须大于 0")
        if max_items <= 0:
            raise ValueError("max_items 必须大于 0")
        if max_total_chars <= 0:
            raise ValueError("max_total_chars 必须大于 0")
        self._ttl_sec = float(ttl_sec)
        self._max_items = int(max_items)
        self._max_total_chars = int(max_total_chars)
        self._clock = clock
        self._lock = threading.Lock()
        self._sessions: dict[SessionKey, list[MemoryEntry]] = {}

    @staticmethod
    def _build_key(
        *,
        bundle_id: str = "",
        app_name: str = "",
        window_title: str = "",
    ) -> SessionKey | None:
        app_id = (bundle_id or "").strip().casefold() or (app_name or "").strip().casefold()
        if not app_id:
            return None
        title = (window_title or "").strip()
        return SessionKey(app_id=app_id, window_title=title)

    def _prune_expired_locked(self, now: float) -> None:
        cutoff = now - self._ttl_sec
        empty_keys: list[SessionKey] = []
        for key, entries in self._sessions.items():
            kept = [entry for entry in entries if entry.timestamp >= cutoff]
            if kept:
                self._sessions[key] = kept
            else:
                empty_keys.append(key)
        for key in empty_keys:
            self._sessions.pop(key, None)

    def _trim_budget_locked(self, entries: list[MemoryEntry]) -> list[MemoryEntry]:
        if len(entries) > self._max_items:
            entries = entries[-self._max_items :]
        total_chars = sum(len(entry.text) for entry in entries)
        while len(entries) > 1 and total_chars > self._max_total_chars:
            removed = entries.pop(0)
            total_chars -= len(removed.text)
        if entries and len(entries[0].text) > self._max_total_chars:
            # Single newest utterance exceeds total budget: retain its trailing window.
            tail = entries[-1].text[-self._max_total_chars :]
            entries = [MemoryEntry(text=tail, timestamp=entries[-1].timestamp)]
        return entries

    def record(
        self,
        text: str,
        *,
        bundle_id: str = "",
        app_name: str = "",
        window_title: str = "",
        is_secure_field: bool = False,
        is_secure_input: bool = False,
    ) -> bool:
        """Store a finalized utterance for the current window session if privacy rules allow."""
        cleaned = (text or "").strip()
        if not cleaned:
            return False
        if is_sensitive_memory_context(
            bundle_id=bundle_id,
            app_name=app_name,
            window_title=window_title,
            is_secure_field=is_secure_field,
            is_secure_input=is_secure_input,
        ):
            return False
        key = self._build_key(
            bundle_id=bundle_id,
            app_name=app_name,
            window_title=window_title,
        )
        if key is None:
            return False

        now = float(self._clock())
        with self._lock:
            self._prune_expired_locked(now)
            entries = list(self._sessions.get(key, ()))
            entries.append(MemoryEntry(text=cleaned, timestamp=now))
            self._sessions[key] = self._trim_budget_locked(entries)
        return True

    def get_recent(
        self,
        *,
        bundle_id: str = "",
        app_name: str = "",
        window_title: str = "",
        is_secure_field: bool = False,
        is_secure_input: bool = False,
    ) -> list[str]:
        """Return unexpired recent utterances (oldest -> newest) for this exact window session."""
        if is_sensitive_memory_context(
            bundle_id=bundle_id,
            app_name=app_name,
            window_title=window_title,
            is_secure_field=is_secure_field,
            is_secure_input=is_secure_input,
        ):
            return []
        key = self._build_key(
            bundle_id=bundle_id,
            app_name=app_name,
            window_title=window_title,
        )
        if key is None:
            return []

        now = float(self._clock())
        with self._lock:
            self._prune_expired_locked(now)
            entries = self._sessions.get(key)
            if not entries:
                return []
            return [entry.text for entry in entries]

    def clear(self) -> None:
        """Immediately erase all in-memory conversation history."""
        with self._lock:
            self._sessions.clear()
