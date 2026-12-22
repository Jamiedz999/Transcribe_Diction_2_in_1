"""Multi-checkpoint post-paste edit tracker for fast chat-app auto-learning.

Pure Python (stdlib only), testable without macOS Accessibility or AppKit timers.
Supports both package imports (``dictation.edit_tracker``) and flat installed imports
(``edit_tracker``).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

DEFAULT_LEARN_CHECK_DELAYS: tuple[float, ...] = (3.0, 10.0, 30.0, 120.0)


class PasteCheckStatus(str, Enum):
    """Structured outcome state for a single post-paste readback checkpoint."""

    INACTIVE = "inactive"
    SECURE_SKIPPED = "secure_skipped"
    UNAVAILABLE = "unavailable"
    CLEARED = "cleared"
    OUTSIDE_CHANGED = "outside_changed"
    UNCHANGED = "unchanged"
    PENDING_EDIT = "pending_edit"
    CAPTURED = "captured"


@dataclass(frozen=True)
class PasteCheckResult:
    """Outcome of a single post-paste readback checkpoint."""

    status: PasteCheckStatus
    corrections: tuple[tuple[str, str], ...] = ()
    ended: bool = False
    pasted: str = ""
    edited: str = ""


@dataclass
class _TrackedPaste:
    seq: int
    element: Any
    prefix: str
    suffix: str
    pasted: str
    bundle_id: str = ""
    pending_edited: str | None = None
    pending_corrections: tuple[tuple[str, str], ...] = ()


class PasteEditTracker:
    """Tracks one pasted dictation span across early & final readback checkpoints without double-counting.

    To avoid capturing half-typed words at early checkpoints (e.g., 3s while the user is
    mid-keystroke), non-final checkpoints buffer candidate corrections until either:
    - the next checkpoint confirms the edited text stabilized (unchanged since previous check),
    - the input box clears (e.g., user hit Enter in a chat app right after finishing the edit), or
    - a final checkpoint (120s or next Fn press) commits the latest candidate.
    """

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

    def _flush_pending(self, rec: _TrackedPaste) -> PasteCheckResult | None:
        if not rec.pending_corrections:
            return None
        return PasteCheckResult(
            status=PasteCheckStatus.CAPTURED,
            corrections=rec.pending_corrections,
            ended=True,
            pasted=rec.pasted,
            edited=rec.pending_edited or "",
        )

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
            return PasteCheckResult(status=PasteCheckStatus.INACTIVE, ended=False)

        if is_secure(rec.element):
            self._active = None
            return PasteCheckResult(status=PasteCheckStatus.SECURE_SKIPPED, ended=True, pasted=rec.pasted)

        now = read_text(rec.element)
        if now is None:
            self._active = None
            flushed = self._flush_pending(rec)
            if flushed is not None:
                return flushed
            return PasteCheckResult(status=PasteCheckStatus.UNAVAILABLE, ended=True, pasted=rec.pasted)

        if not now:
            self._active = None
            flushed = self._flush_pending(rec)
            if flushed is not None:
                return flushed
            return PasteCheckResult(status=PasteCheckStatus.CLEARED, ended=True, pasted=rec.pasted, edited="")

        p, s = rec.prefix, rec.suffix
        if not (now.startswith(p) and now.endswith(s) and len(now) >= len(p) + len(s)):
            self._active = None
            flushed = self._flush_pending(rec)
            if flushed is not None:
                return flushed
            return PasteCheckResult(status=PasteCheckStatus.OUTSIDE_CHANGED, ended=True, pasted=rec.pasted)

        edited = now[len(p) : len(now) - len(s)]
        if edited == rec.pasted:
            rec.pending_edited = None
            rec.pending_corrections = ()
            if final:
                self._active = None
                return PasteCheckResult(
                    status=PasteCheckStatus.UNCHANGED,
                    ended=True,
                    pasted=rec.pasted,
                    edited=edited,
                )
            return PasteCheckResult(
                status=PasteCheckStatus.UNCHANGED,
                ended=False,
                pasted=rec.pasted,
                edited=edited,
            )

        if not edited.strip():
            self._active = None
            flushed = self._flush_pending(rec)
            if flushed is not None:
                return flushed
            return PasteCheckResult(status=PasteCheckStatus.CLEARED, ended=True, pasted=rec.pasted, edited=edited)

        # If the edited text stayed identical to the previous buffered checkpoint, the user
        # finished typing -> commit the confirmed correction once and end tracking.
        if rec.pending_corrections and edited == rec.pending_edited:
            self._active = None
            return PasteCheckResult(
                status=PasteCheckStatus.CAPTURED,
                corrections=rec.pending_corrections,
                ended=True,
                pasted=rec.pasted,
                edited=edited,
            )

        corrections = tuple(extract_fn(rec.pasted, edited))
        if corrections:
            if final:
                self._active = None
                return PasteCheckResult(
                    status=PasteCheckStatus.CAPTURED,
                    corrections=corrections,
                    ended=True,
                    pasted=rec.pasted,
                    edited=edited,
                )
            # Buffer until confirmed stable at the next checkpoint, cleared on send, or finalized on next Fn.
            rec.pending_edited = edited
            rec.pending_corrections = corrections
            return PasteCheckResult(
                status=PasteCheckStatus.PENDING_EDIT,
                ended=False,
                pasted=rec.pasted,
                edited=edited,
            )

        # Edited text currently produces no sound-similar correction (e.g. user deleted a word mid-edit).
        rec.pending_edited = None
        rec.pending_corrections = ()
        if final:
            self._active = None
            return PasteCheckResult(
                status=PasteCheckStatus.PENDING_EDIT,
                ended=True,
                pasted=rec.pasted,
                edited=edited,
            )

        return PasteCheckResult(
            status=PasteCheckStatus.PENDING_EDIT,
            ended=False,
            pasted=rec.pasted,
            edited=edited,
        )
