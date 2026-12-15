"""Pure-Python streaming voice dictation state machine, 16kHz resampling, and live HUD caption helpers.

Designed with zero AppKit/Quartz/MLX top-level imports so the core state machine and HUD
windowing logic can be tested cleanly on any Python 3.9+ environment and copied flat into
`~/.local/share/qwen-dictation/` for the standalone `.app` bundle.
"""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
import importlib
import logging
import math
import threading
import time
from typing import Any
import unicodedata

try:
    import dictation.audio_prep as _audio_prep
except ImportError:
    try:
        import audio_prep as _audio_prep  # type: ignore[no-redef]
    except ImportError:
        _audio_prep = None  # type: ignore[assignment]

STREAMING_SAMPLE_RATE = 16000
DEFAULT_STREAM_CHUNK_SEC = 1.2
DEFAULT_STREAM_MAX_CONTEXT_SEC = 30.0
DEFAULT_STREAM_POLL_SEC = 0.25

DEFAULT_HUD_MAX_DISPLAY_UNITS = 56
DEFAULT_HUD_PLACEHOLDER = "录音中"
DEFAULT_HUD_MIN_WIDTH = 140
DEFAULT_HUD_MAX_WIDTH = 520
DEFAULT_HUD_PADDING = 66
DEFAULT_HUD_WIDTH_STEP = 24
_ELLIPSIS = "…"
_ELLIPSIS_UNITS = 2


def _char_display_units(ch: str) -> int:
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def _text_display_units(text: str) -> int:
    return sum(_char_display_units(ch) for ch in text)


def format_hud_caption(
    text: str,
    *,
    max_display_units: int = DEFAULT_HUD_MAX_DISPLAY_UNITS,
    placeholder: str = DEFAULT_HUD_PLACEHOLDER,
) -> str:
    """Format partial ASR text for the floating HUD, keeping only the trailing window if long."""
    normalized = " ".join((text or "").split())
    if not normalized:
        return placeholder

    budget = max(_ELLIPSIS_UNITS + 2, int(max_display_units))
    if _text_display_units(normalized) <= budget:
        return normalized

    tail_budget = budget - _ELLIPSIS_UNITS
    used = 0
    start_idx = len(normalized)
    for idx in range(len(normalized) - 1, -1, -1):
        units = _char_display_units(normalized[idx])
        if used + units > tail_budget:
            break
        used += units
        start_idx = idx

    # Avoid starting mid-word on ASCII/Latin text when a clean space boundary is available.
    if start_idx > 0 and start_idx < len(normalized):
        prev_ch = normalized[start_idx - 1]
        first_ch = normalized[start_idx]
        if prev_ch.isascii() and prev_ch.isalnum() and first_ch.isascii() and first_ch.isalnum():
            next_space = normalized.find(" ", start_idx)
            if next_space != -1 and next_space + 1 < len(normalized):
                start_idx = next_space + 1

    tail = normalized[start_idx:].lstrip()
    if not tail:
        tail = normalized[start_idx:]
    return _ELLIPSIS + tail


def compute_hud_width(
    measured_text_width: float,
    *,
    prev_width: int | None = None,
    min_width: int = DEFAULT_HUD_MIN_WIDTH,
    max_width: int = DEFAULT_HUD_MAX_WIDTH,
    padding: int = DEFAULT_HUD_PADDING,
    monotonic: bool = False,
    step: int = DEFAULT_HUD_WIDTH_STEP,
) -> int:
    """Compute bounded HUD width, optionally quantized and monotonically non-shrinking while live."""
    raw_width = int(math.ceil(max(0.0, float(measured_text_width)) + padding))
    clamped = max(min_width, min(max_width, raw_width))
    if not monotonic:
        return clamped

    if step > 1 and clamped > min_width and clamped < max_width:
        offset = clamped - min_width
        quantized = min_width + int(math.ceil(offset / step)) * step
        clamped = min(max_width, quantized)

    if prev_width is not None:
        return max(min(prev_width, max_width), clamped)
    return clamped


def _empty_pcm() -> Any:
    try:
        import numpy as np

        return np.zeros(0, dtype=np.float32)
    except ImportError:
        return []


def _concat_pcm(chunks: list[Any]) -> Any:
    if not chunks:
        return _empty_pcm()
    if len(chunks) == 1:
        return chunks[0]
    try:
        import numpy as np

        return np.concatenate([np.asarray(c, dtype=np.float32) for c in chunks])
    except ImportError:
        out: list[float] = []
        for c in chunks:
            out.extend(c)
        return out


def resample_to_16k(audio: Any, sample_rate: int) -> Any:
    """Resample mono PCM audio to 16kHz float32 strictly in memory (no ffmpeg subprocess)."""
    sr_from = int(sample_rate)
    if sr_from <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")

    if _audio_prep is not None:
        return _audio_prep.resample_to_16k(audio, sr_from)

    try:
        import numpy as np
    except ImportError:
        seq = [float(x) for x in audio]
        if sr_from == STREAMING_SAMPLE_RATE or not seq:
            return seq
        n_out = int(round(len(seq) * STREAMING_SAMPLE_RATE / sr_from))
        if n_out <= 0:
            return []
        if len(seq) == 1:
            return [seq[0]] * n_out
        scale = (len(seq) - 1) / max(1, n_out - 1)
        out: list[float] = []
        for i in range(n_out):
            pos = i * scale
            lo = int(pos)
            hi = min(len(seq) - 1, lo + 1)
            frac = pos - lo
            out.append(seq[lo] * (1.0 - frac) + seq[hi] * frac)
        return out

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    if arr.size == 0 or sr_from == STREAMING_SAMPLE_RATE:
        return arr

    # Exact integer downsampling (e.g., macOS 48kHz -> 16kHz = 3:1) uses block averaging
    # as a fast, zero-overhead anti-aliasing filter.
    if sr_from > STREAMING_SAMPLE_RATE and sr_from % STREAMING_SAMPLE_RATE == 0:
        factor = sr_from // STREAMING_SAMPLE_RATE
        n_blocks = arr.size // factor
        if n_blocks > 0 and n_blocks * factor == arr.size:
            return arr.reshape(n_blocks, factor).mean(axis=1, dtype=np.float32)

    n_out = int(round(arr.size * STREAMING_SAMPLE_RATE / sr_from))
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    if arr.size == 1:
        return np.full(n_out, float(arr[0]), dtype=np.float32)

    src_x = np.arange(arr.size, dtype=np.float64)
    dst_x = np.linspace(0.0, float(arr.size - 1), n_out, dtype=np.float64)
    return np.interp(dst_x, src_x, arr).astype(np.float32)


@dataclass(frozen=True)
class StreamingRuntime:
    """Resolved streaming ASR functions from `mlx_qwen3_asr.streaming` (or a test double)."""

    init_streaming: Callable[..., Any]
    feed_audio: Callable[..., Any]
    finish_streaming: Callable[..., Any]
    dtype: Any = None


@dataclass(frozen=True)
class StreamingFinalizeResult:
    """Structured outcome of finalizing a dictation utterance via streaming or batch fallback."""

    raw_text: str
    used_streaming: bool
    finalize_sec: float
    chunks_processed: int = 0
    fallback_reason: str | None = None


def should_start_streaming(streaming_enabled: bool, recorder: Any) -> bool:
    """Return True only when user enabled streaming and the active recorder supports it."""
    return bool(streaming_enabled) and bool(getattr(recorder, "streaming_supported", True))


def load_mlx_streaming_runtime(
    *,
    import_fn: Callable[[str], Any] | None = None,
) -> StreamingRuntime | None:
    """Return `StreamingRuntime` if `mlx_qwen3_asr.streaming` exposes the full streaming API."""
    loader = importlib.import_module if import_fn is None else import_fn
    try:
        streaming_mod = loader("mlx_qwen3_asr.streaming")
    except Exception:  # noqa: BLE001
        return None
    if streaming_mod is None:
        return None

    init_fn = getattr(streaming_mod, "init_streaming", None)
    feed_fn = getattr(streaming_mod, "feed_audio", None)
    finish_fn = getattr(streaming_mod, "finish_streaming", None)
    if not (callable(init_fn) and callable(feed_fn) and callable(finish_fn)):
        return None

    dtype: Any = None
    try:
        mx = loader("mlx.core")
        dtype = getattr(mx, "float16", None)
    except Exception:  # noqa: BLE001
        dtype = None

    return StreamingRuntime(
        init_streaming=init_fn,
        feed_audio=feed_fn,
        finish_streaming=finish_fn,
        dtype=dtype,
    )


class StreamingDictationSession:
    """Manages incremental 16kHz chunk feeding, live partial updates, and safe batch fallback.

    All mutations to the underlying MLX `StreamingState` occur strictly on `coordinator`'s
    serialized worker thread, while audio accumulation and finalization handoff happen safely
    from the recording poll loop and stop handler.
    """

    def __init__(
        self,
        *,
        coordinator: Any,
        model_id: str,
        context: str = "",
        context_provider: Callable[[], str] | None = None,
        runtime: StreamingRuntime | None = None,
        runtime_provider: Callable[[], StreamingRuntime | None] | None = None,
        chunk_size_sec: float = DEFAULT_STREAM_CHUNK_SEC,
        max_context_sec: float = DEFAULT_STREAM_MAX_CONTEXT_SEC,
        on_partial: Callable[[str], None] | None = None,
        priority: int = 0,
        logger: logging.Logger | None = None,
    ) -> None:
        self._coordinator = coordinator
        self._model_id = model_id
        self._context = context or ""
        self._context_provider = context_provider
        self._runtime = runtime
        self._runtime_provider = runtime_provider
        self._chunk_size_sec = float(chunk_size_sec)
        self._max_context_sec = float(max_context_sec)
        self._chunk_samples = max(1, int(round(self._chunk_size_sec * STREAMING_SAMPLE_RATE)))
        self._on_partial = on_partial
        self._priority = priority
        self._logger = logger if logger is not None else logging.getLogger("qwen-dictation")

        self._resample_lock = threading.Lock()
        self._resampler: Any = None
        self._resampler_sr: int | None = None
        self._resampler_closed = False
        self._resampler_pending_out = 0

        self._lock = threading.Lock()
        self._pending_chunks: list[Any] = []
        self._pending_samples = 0
        self._chunk_in_flight = False
        self._ever_submitted = False
        self._finalizing = False
        self._aborted = False
        self._fallback_reason: str | None = None
        self._state: Any = None
        self._chunks_processed = 0

        if self._runtime is None and self._runtime_provider is None:
            self._fallback_reason = "streaming_runtime_unavailable"
            self._logger.info("当前 ASR 运行时不支持流式识别，自动回退为整段识别")
        elif bool(getattr(self._coordinator, "busy", False)):
            self._fallback_reason = "worker_busy"
            self._logger.info("本地 ASR 工作线程正忙，本次自动回退为整段识别")

    @property
    def active(self) -> bool:
        with self._lock:
            return not self._aborted and self._fallback_reason is None

    @property
    def fallback_reason(self) -> str | None:
        with self._lock:
            return self._fallback_reason

    def _mark_fallback_locked(self, reason: str) -> None:
        if self._fallback_reason is None:
            self._fallback_reason = reason
        self._pending_chunks.clear()
        self._pending_samples = 0

    def _resolve_runtime_on_worker(self) -> StreamingRuntime | None:
        with self._lock:
            runtime = self._runtime
            provider = self._runtime_provider
        if runtime is not None or provider is None:
            return runtime
        try:
            resolved = provider()
        except Exception:  # noqa: BLE001
            resolved = None
        with self._lock:
            self._runtime = resolved
            self._runtime_provider = None
        return resolved

    def _init_state_on_worker(self, runtime: StreamingRuntime) -> Any:
        effective_context = self._context
        if self._context_provider is not None:
            try:
                provided = self._context_provider()
                if isinstance(provided, str):
                    effective_context = provided
            except Exception as exc:  # noqa: BLE001
                self._logger.warning("获取动态流式热词上下文失败，沿用静态热词上下文（%s）", exc)
        kwargs: dict[str, Any] = {
            "model": self._model_id,
            "context": effective_context,
            "chunk_size_sec": self._chunk_size_sec,
            "max_context_sec": self._max_context_sec,
            "sample_rate": STREAMING_SAMPLE_RATE,
            "reuse_window_prefix": True,
            "commit_at_silence": True,
        }
        if runtime.dtype is not None:
            kwargs["dtype"] = runtime.dtype
        return runtime.init_streaming(**kwargs)

    def _resample_locked(self, audio: Any, sample_rate: int, *, flush: bool) -> tuple[Any, int]:
        """Resample an audio chunk using the per-session ContinuousResampler. Caller holds `_resample_lock`."""
        has_audio = len(audio) > 0
        if _audio_prep is None:
            pcm16 = resample_to_16k(audio, sample_rate) if has_audio else _empty_pcm()
            return pcm16, 0

        pieces: list[Any] = []
        if has_audio:
            sr_in = int(sample_rate)
            if self._resampler is not None and self._resampler_sr != sr_in:
                flushed_prev = self._resampler.flush()
                if len(flushed_prev) > 0:
                    pieces.append(flushed_prev)
                self._resampler = None
                self._resampler_sr = None
            if self._resampler is None:
                self._resampler = _audio_prep.ContinuousResampler(sr_in, STREAMING_SAMPLE_RATE)
                self._resampler_sr = sr_in
            pushed = self._resampler.push(audio)
            if len(pushed) > 0:
                pieces.append(pushed)

        if flush:
            if self._resampler is not None:
                tail = self._resampler.flush()
                if len(tail) > 0:
                    pieces.append(tail)
                self._resampler = None
                self._resampler_sr = None
            return _concat_pcm(pieces), 0

        pending_out = self._resampler.pending_output_samples if self._resampler is not None else 0
        return _concat_pcm(pieces), pending_out

    def push_audio(self, audio: Any, sample_rate: int) -> Future[str | None] | None:
        """Append newly captured audio and dispatch at most one streaming decode chunk when ready."""
        chunk_to_feed: Any = None
        with self._resample_lock:
            if self._resampler_closed:
                return None
            with self._lock:
                if self._aborted or self._finalizing or self._fallback_reason is not None:
                    return None

            pcm16, pending_out = self._resample_locked(audio, sample_rate, flush=False)

            with self._lock:
                if self._aborted or self._finalizing or self._fallback_reason is not None:
                    return None
                self._resampler_pending_out = pending_out
                if len(pcm16) > 0:
                    self._pending_chunks.append(pcm16)
                    self._pending_samples += len(pcm16)

                effective_pending = self._pending_samples + (
                    self._resampler_pending_out if not self._ever_submitted else 0
                )
                if (
                    self._chunk_in_flight
                    or self._pending_samples <= 0
                    or effective_pending < self._chunk_samples
                ):
                    return None

                if not bool(getattr(self._coordinator, "model_loaded", True)):
                    # Model is still warming up; keep buffering so we don't block or drop audio.
                    return None

                if bool(getattr(self._coordinator, "busy", False)):
                    if not self._ever_submitted:
                        self._mark_fallback_locked("worker_busy")
                        self._logger.info("本地 ASR 工作线程正忙，本次自动回退为整段识别")
                    return None

                chunk_to_feed = _concat_pcm(self._pending_chunks)
                self._pending_chunks.clear()
                self._pending_samples = 0
                self._chunk_in_flight = True
                self._ever_submitted = True

        fut: Future[str | None] = self._coordinator.submit(
            lambda model_obj, _pcm=chunk_to_feed: self._feed_on_worker(model_obj, _pcm),
            priority=self._priority,
        )
        fut.add_done_callback(self._on_chunk_done)
        return fut

    def _feed_on_worker(self, model_obj: Any, chunk_pcm: Any) -> str | None:
        with self._lock:
            if self._aborted or self._fallback_reason is not None:
                self._state = None
                return None
        runtime = self._resolve_runtime_on_worker()
        if runtime is None:
            self._state = None
            with self._lock:
                self._mark_fallback_locked("streaming_runtime_unavailable")
            self._logger.info("当前 ASR 运行时不支持流式识别，自动回退为整段识别")
            return None

        try:
            if self._state is None:
                self._state = self._init_state_on_worker(runtime)
            self._state = runtime.feed_audio(chunk_pcm, self._state, model=model_obj)
            text = (getattr(self._state, "text", "") or "").strip()
            self._chunks_processed = int(getattr(self._state, "chunk_id", self._chunks_processed + 1))
            return text
        except Exception as exc:  # noqa: BLE001
            reason = f"streaming_error: {exc}"
            self._logger.warning("流式增量识别出错，自动回退到整段识别（原因：%s）", exc)
            self._state = None
            with self._lock:
                self._mark_fallback_locked(reason)
            return None

    def _on_chunk_done(self, done_fut: Future[str | None]) -> None:
        text: str | None = None
        try:
            text = done_fut.result()
        except Exception as exc:  # noqa: BLE001
            self._logger.warning("流式识别任务异常，自动回退到整段识别（原因：%s）", exc)
            with self._lock:
                self._mark_fallback_locked(f"streaming_error: {exc}")
        finally:
            with self._lock:
                self._chunk_in_flight = False
                should_notify = (
                    bool(text)
                    and not self._aborted
                    and not self._finalizing
                    and self._fallback_reason is None
                )
        if should_notify and self._on_partial is not None and text:
            self._on_partial(text)

    def prepare_finalize(self, tail_audio: Any, tail_sr: int) -> Any:
        """Stop live updates and drain any buffered 16kHz audio plus final tail for finalize_on_worker."""
        with self._resample_lock:
            self._resampler_closed = True
            with self._lock:
                skip = self._aborted or self._fallback_reason is not None
            if skip:
                self._resampler = None
                self._resampler_sr = None
                pcm16 = _empty_pcm()
            else:
                pcm16, _ = self._resample_locked(tail_audio, tail_sr, flush=True)
            with self._lock:
                self._finalizing = True
                self._resampler_pending_out = 0
                if self._aborted or self._fallback_reason is not None:
                    self._pending_chunks.clear()
                    self._pending_samples = 0
                    return _empty_pcm()
                if len(pcm16) > 0:
                    self._pending_chunks.append(pcm16)
                    self._pending_samples += len(pcm16)
                remaining = _concat_pcm(self._pending_chunks)
                self._pending_chunks.clear()
                self._pending_samples = 0
                return remaining

    def finalize_on_worker(
        self,
        model_obj: Any,
        remaining_16k: Any,
        *,
        batch_transcribe: Callable[[Any], str],
        audio_duration_sec: float | None = None,
    ) -> StreamingFinalizeResult:
        """Finalize only the remaining audio tail on the ASR worker, falling back to batch on any issue."""
        with self._lock:
            aborted = self._aborted
            fallback_reason = self._fallback_reason

        if aborted:
            self._state = None
            return StreamingFinalizeResult(
                raw_text="",
                used_streaming=False,
                finalize_sec=0.0,
                chunks_processed=0,
                fallback_reason="aborted",
            )

        runtime = self._resolve_runtime_on_worker() if fallback_reason is None else None
        if fallback_reason is None and runtime is None:
            fallback_reason = "streaming_runtime_unavailable"
            with self._lock:
                self._mark_fallback_locked(fallback_reason)
            self._logger.info("当前 ASR 运行时不支持流式识别，自动回退为整段识别")

        if fallback_reason is None and runtime is not None:
            if self._state is None and len(remaining_16k) == 0:
                fallback_reason = "no_stream_audio"
            else:
                t0 = time.monotonic()
                try:
                    if self._state is None:
                        self._state = self._init_state_on_worker(runtime)
                    if len(remaining_16k) > 0:
                        self._state = runtime.feed_audio(remaining_16k, self._state, model=model_obj)
                    self._state = runtime.finish_streaming(self._state, model=model_obj)
                    raw_text = (getattr(self._state, "text", "") or "").strip()
                    chunks_processed = int(getattr(self._state, "chunk_id", self._chunks_processed))
                    elapsed = time.monotonic() - t0
                    self._state = None
                    if audio_duration_sec is not None:
                        self._logger.info(
                            "流式收尾用时 %.2fs（音频 %.2fs，流式块 %d）",
                            elapsed,
                            audio_duration_sec,
                            chunks_processed,
                        )
                    else:
                        self._logger.info(
                            "流式收尾用时 %.2fs（流式块 %d）",
                            elapsed,
                            chunks_processed,
                        )
                    return StreamingFinalizeResult(
                        raw_text=raw_text,
                        used_streaming=True,
                        finalize_sec=elapsed,
                        chunks_processed=chunks_processed,
                    )
                except Exception as exc:  # noqa: BLE001
                    self._state = None
                    fallback_reason = f"finalize_error: {exc}"
                    with self._lock:
                        self._mark_fallback_locked(fallback_reason)
                    self._logger.warning("流式收尾失败，自动回退到整段识别（原因：%s）", exc)

        reason = fallback_reason or "streaming_unavailable"
        self._state = None
        self._logger.info("流式识别回退到整段识别（原因：%s）", reason)
        t0 = time.monotonic()
        raw_text = (batch_transcribe(model_obj) or "").strip()
        elapsed = time.monotonic() - t0
        if audio_duration_sec is not None:
            self._logger.info("识别 %.2fs 音频用时 %.2fs", audio_duration_sec, elapsed)
        return StreamingFinalizeResult(
            raw_text=raw_text,
            used_streaming=False,
            finalize_sec=elapsed,
            chunks_processed=0,
            fallback_reason=reason,
        )

    def abort(self) -> None:
        """Cancel the session (e.g. short clip, silence, or cancelled start) and drop buffers."""
        with self._resample_lock:
            self._resampler_closed = True
            self._resampler = None
            self._resampler_sr = None
            with self._lock:
                self._aborted = True
                self._finalizing = True
                self._resampler_pending_out = 0
                self._pending_chunks.clear()
                self._pending_samples = 0
                if not self._chunk_in_flight:
                    self._state = None
