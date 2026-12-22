"""Multi-checkpoint post-paste edit tracker for fast chat-app auto-learning.

Pure Python (stdlib only), testable without macOS Accessibility or AppKit timers.
Supports both package imports (``dictation.edit_tracker``) and flat installed imports
(``edit_tracker``).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

DEFAULT_LEARN_CHECK_DELAYS: tuple[float, ...] = (3.0, 10.0, 30.0, 120.0)


@dataclass(frozen=True)
class PasteCheckResult:
    """Outcome of a single post-paste readback checkpoint."""

    status: str  # inactive | secure_skipped | unavailable | cleared | outside_changed | unchanged | pending_edit | captured
    corrections: tuple[tuple[str, str], ...] = ()
    ended: bool = False
    pasted: str = ""
    edited: str = ""


@dataclass(frozen=True)
class _TrackedPaste:
    seq: int
    element: Any
    prefix: str
    suffix: str
    pasted: str
    bundle_id: str = ""


class PasteEditTracker:
    """Tracks one pasted dictation span across early & final readback checkpoints without double-counting."""

    def __init__(self) -> None:
        self._seq = 0
        self._active: _TrackedPaste | None = None

    @property
    def active_seq(self) -> int | None:
        return self._active.seq if self._active is not None else None

    def clear(self) -> None:
        self._active = None

    def start(
        self,
        element: Any,
        pasted_text: str,
        full_text: str,
        *,
        bundle_id: str = "",
    ) -> int | None:
        """Begin tracking ``pasted_text`` inside ``full_text``; returns sequence ID or None if not found."""
        self._active = None
        if not pasted_text or not isinstance(full_text, str):
            return None
        idx = full_text.rfind(pasted_text)
        if idx < 0:
            return None
        self._seq += 1
        self._active = _TrackedPaste(
            seq=self._seq,
            element=element,
            prefix=full_text[:idx],
            suffix=full_text[idx + len(pasted_text) :],
            pasted=pasted_text,
            bundle_id=bundle_id,
        )
        return self._seq

    def check(
        self,
        only_seq: int | None = None,
        *,
        read_text: Callable[[Any], str | None],
        is_secure: Callable[[Any], bool],
        extract_fn: Callable[[str, str], list[tuple[str, str]]],
        final: bool = False,
    ) -> PasteCheckResult:
        """Inspect the tracked input field at a checkpoint and end tracking once resolved or cleared."""
        rec = self._active
        if rec is None or (only_seq is not None and rec.seq != only_seq):
            return PasteCheckResult(status="inactive", ended=False)

        if is_secure(rec.element):
            self._active = None
            return PasteCheckResult(status="secure_skipped", ended=True, pasted=rec.pasted)

        now = read_text(rec.element)
        if now is None:
            self._active = None
            return PasteCheckResult(status="unavailable", ended=True, pasted=rec.pasted)

        if not now:
            self._active = None
            return PasteCheckResult(status="cleared", ended=True, pasted=rec.pasted, edited="")

        p, s = rec.prefix, rec.suffix
        if not (now.startswith(p) and now.endswith(s) and len(now) >= len(p) + len(s)):
            self._active = None
            return PasteCheckResult(status="outside_changed", ended=True, pasted=rec.pasted)

        edited = now[len(p) : len(now) - len(s)]
        if edited == rec.pasted:
            if final:
                self._active = None
                return PasteCheckResult(
                    status="unchanged",
                    ended=True,
                    pasted=rec.pasted,
                    edited=edited,
                )
            return PasteCheckResult(
                status="unchanged",
                ended=False,
                pasted=rec.pasted,
                edited=edited,
            )

        if not edited.strip():
            self._active = None
            return PasteCheckResult(status="cleared", ended=True, pasted=rec.pasted, edited=edited)

        corrections = tuple(extract_fn(rec.pasted, edited))
        if corrections:
            self._active = None
            return PasteCheckResult(
                status="captured",
                corrections=corrections,
                ended=True,
                pasted=rec.pasted,
                edited=edited,
            )

        if final:
            self._active = None
            return PasteCheckResult(
                status="pending_edit",
                ended=True,
                pasted=rec.pasted,
                edited=edited,
            )

        return PasteCheckResult(
            status="pending_edit",
            ended=False,
            pasted=rec.pasted,
            edited=edited,
        )
