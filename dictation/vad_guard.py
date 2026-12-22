"""Local Silero VAD gate, head/tail silence trim, soft-speech rescue, and physical hallucination guards.

Pure-Python + NumPy (+ optional ONNX Runtime via core/vad_transcribe.py).
Designed to work both from the repo package layout (`dictation.vad_guard`) and
the flat installed directory (`vad_guard`).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import inspect
import logging
import math
import re
import threading
import time
from typing import Any
import unicodedata

import numpy as np

try:
    import core.vad_transcribe as _vad_transcribe
except ImportError:
    try:
        import vad_transcribe as _vad_transcribe  # type: ignore[no-redef]
    except ImportError:
        _vad_transcribe = None  # type: ignore[assignment]

try:
    import dictation.audio_prep as _audio_prep
except ImportError:
    try:
        import audio_prep as _audio_prep  # type: ignore[no-redef]
    except ImportError:
        _audio_prep = None  # type: ignore[assignment]

try:
    import dictation.streaming as _streaming
except ImportError:
    try:
        import streaming as _streaming  # type: ignore[no-redef]
    except ImportError:
        _streaming = None  # type: ignore[assignment]

SAMPLE_RATE = 16000
NO_SPEECH_HUD_HINT = "未录到有效人声"
INTERCEPT_SKIP_REASONS = frozenset({"no_speech", "hallucination"})

_SPEECH_UNIT_RE = re.compile(
    r"[\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]|[A-Za-z0-9]+(?:'[A-Za-z]+)?"
)


@dataclass(frozen=True)
class VadGuardConfig:
    """Configuration for dictation Silero VAD gate, soft-speech rescue, and hallucination guards."""

    # Silero VAD parameters
    vad_threshold: float = 0.5
    vad_neg_threshold: float = 0.35
    vad_min_speech_ms: int = 180
    vad_min_silence_ms: int = 400
    edge_pad_ms: int = 450

    # Soft-speech boost & re-check parameters (aligned with dictation/audio_prep.py #28)
    min_boost_recheck_sec: float = 0.5
    target_rms_dbfs: float = -20.0
    silence_floor_dbfs: float = -54.0
    max_gain_db: float = 20.0
    peak_limit: float = 0.89
    min_boost_db: float = 3.0

    # Hallucination guard (speech rate + 80-400 Hz F0 vocal periodicity)
    hallucination_max_clip_sec: float = 30.0
    hallucination_min_units: int = 8
    hallucination_max_units_per_sec: float = 15.0
    f0_min_hz: float = 80.0
    f0_max_hz: float = 400.0
    yin_threshold: float = 0.30
    min_voiced_frames: int = 6
    min_voiced_ratio: float = 0.12

    # Hotword sequential dump circuit breaker
    hotword_dump_min_run: int = 3
    hotword_dump_max_index_gap: int = 2
    hotword_dump_max_between_chars: int = 3
    hotword_dump_min_coverage: float = 0.55

    # Long-utterance (>35s) Silero VAD 20-35s chunking + rolling context relay
    long_utterance_max_sec: float = 35.0
    long_utterance_target_min_sec: float = 20.0
    long_utterance_target_max_sec: float = 35.0
    long_utterance_speech_pad_ms: int = 150
    long_utterance_max_internal_silence_sec: float = 2.0
    long_utterance_rolling_context_chars: int = 120
    long_utterance_rolling_context_sentences: int = 2


@dataclass(frozen=True)
class BoostResult:
    """Outcome of gentle soft-speech loudness normalization with peak protection."""

    audio: np.ndarray
    applied: bool
    gain_db: float
    active_rms_dbfs: float
    rms_before: float = 0.0
    rms_after: float = 0.0
    peak_limited: bool = False
    reason: str = ""


@dataclass(frozen=True)
class VocalPeriodicityResult:
    """Result of 80-400 Hz vocal-fold periodicity (F0) inspection via YIN CMNDF."""

    has_vocal_periodicity: bool
    voiced_frames: int
    active_frames: int
    voiced_ratio: float
    voiced_sec: float
    median_f0_hz: float | None = None


@dataclass(frozen=True)
class HallucinationCheckResult:
    """Result of physical speech-rate + vocal-periodicity hallucination verification."""

    is_hallucination: bool
    reason: str | None
    unit_count: int
    effective_speech_sec: float
    rate_per_sec: float
    periodicity: VocalPeriodicityResult | None = None


@dataclass(frozen=True)
class HotwordDumpResult:
    """Result of checking whether ASR sequentially dumped injected hotwords in order."""

    is_dump: bool
    matched_hotwords: tuple[str, ...] = ()
    matched_indices: tuple[int, ...] = ()
    coverage_ratio: float = 0.0
    reason: str | None = None


@dataclass(frozen=True)
class VadAnalysisResult:
    """Structured output of Silero VAD speech gate, soft-speech boost rescue, and head/tail trimming."""

    has_speech: bool
    trimmed_audio: np.ndarray
    trimmed_sr: int
    trimmed_16k: np.ndarray
    raw_spans: tuple[Any, ...]
    effective_speech_sec: float
    trim_start_sec: float
    trim_end_sec: float
    original_duration_sec: float
    boost_rescued: bool = False
    boost_gain_db: float = 0.0
    normalized_in_vad: bool = False
    f0_rescued: bool = False
    periodicity: VocalPeriodicityResult | None = None
    degraded: bool = False
    degraded_reason: str | None = None
    frame_probs: tuple[float, ...] = ()


@dataclass(frozen=True)
class GuardedTranscriptionResult:
    """End-to-end outcome of VAD gate, streaming/batch ASR, hotword dump retry, and hallucination check."""

    raw_text: str
    intercepted: bool
    intercept_reason: str | None
    hud_hint: str | None
    used_streaming: bool
    used_batch_fallback: bool
    hotword_dump_retried: bool
    vad_analysis: VadAnalysisResult
    hotword_dump: HotwordDumpResult | None = None
    hallucination_check: HallucinationCheckResult | None = None
    long_utterance_chunks: int = 1


def _compute_active_rms(arr: np.ndarray, sample_rate: int) -> float:
    if arr.size == 0:
        return 0.0
    frame_len = max(1, int(round(max(1, sample_rate) * 0.02)))
    n_frames = arr.size // frame_len
    if n_frames < 2:
        return float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    framed = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(np.square(framed, dtype=np.float64), axis=1))
    return float(np.percentile(frame_rms, 90))


def _soft_limit(audio: np.ndarray, peak_limit: float) -> tuple[np.ndarray, bool]:
    ceiling = max(0.1, min(1.0, float(peak_limit)))
    knee = ceiling * 0.70
    abs_x = np.abs(audio)
    if audio.size == 0 or float(np.max(abs_x)) <= knee:
        return audio.astype(np.float32, copy=False), False
    headroom = max(1e-6, ceiling - knee)
    out = audio.astype(np.float64, copy=True)
    over = abs_x > knee
    excess = (abs_x[over] - knee) / headroom
    compressed = knee + headroom * np.tanh(excess)
    out[over] = np.sign(out[over]) * compressed
    np.clip(out, -ceiling, ceiling, out=out)
    return out.astype(np.float32), True


def boost_soft_speech(
    audio: Any,
    *,
    sample_rate: int = SAMPLE_RATE,
    target_rms_dbfs: float = -20.0,
    silence_floor_dbfs: float = -54.0,
    max_gain_db: float = 20.0,
    peak_limit: float = 0.89,
    min_boost_db: float = 3.0,
) -> BoostResult:
    """Gently lift quiet speech toward target RMS with a silence floor, max gain cap, and soft limiter.

    Delegates to ``audio_prep.normalize_speech_loudness`` when installed so VAD rescue and batch
    preparation share a single source of truth; keeps an aligned pure-NumPy fallback otherwise.
    """
    if _audio_prep is not None and callable(getattr(_audio_prep, "normalize_speech_loudness", None)):
        res = _audio_prep.normalize_speech_loudness(
            audio,
            sample_rate=sample_rate,
            target_dbfs=target_rms_dbfs,
            silence_floor_dbfs=silence_floor_dbfs,
            max_gain_db=max_gain_db,
            peak_ceiling=peak_limit,
            min_boost_db=min_boost_db,
        )
        active_dbfs = 20.0 * math.log10(max(res.rms_before, 1e-12)) if res.rms_before > 0.0 else -120.0
        return BoostResult(
            audio=res.audio,
            applied=bool(res.applied),
            gain_db=float(res.gain_db),
            active_rms_dbfs=active_dbfs,
            rms_before=float(res.rms_before),
            rms_after=float(res.rms_after),
            peak_limited=bool(res.peak_limited),
            reason=str(res.reason),
        )

    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return BoostResult(
            audio=arr,
            applied=False,
            gain_db=0.0,
            active_rms_dbfs=-120.0,
            rms_before=0.0,
            rms_after=0.0,
            peak_limited=False,
            reason="empty",
        )

    active_rms = _compute_active_rms(arr, sample_rate)
    active_rms_dbfs = 20.0 * math.log10(max(active_rms, 1e-12))

    if active_rms_dbfs < silence_floor_dbfs:
        return BoostResult(
            audio=arr.copy(),
            applied=False,
            gain_db=0.0,
            active_rms_dbfs=active_rms_dbfs,
            rms_before=active_rms,
            rms_after=active_rms,
            peak_limited=False,
            reason="below_silence_floor",
        )

    desired_gain_db = target_rms_dbfs - active_rms_dbfs
    if desired_gain_db < min_boost_db:
        return BoostResult(
            audio=arr.copy(),
            applied=False,
            gain_db=0.0,
            active_rms_dbfs=active_rms_dbfs,
            rms_before=active_rms,
            rms_after=active_rms,
            peak_limited=False,
            reason="already_loud_enough",
        )

    capped = desired_gain_db > max_gain_db
    gain_db = min(float(max_gain_db), float(desired_gain_db))
    if gain_db <= 0.0:
        return BoostResult(
            audio=arr.copy(),
            applied=False,
            gain_db=0.0,
            active_rms_dbfs=active_rms_dbfs,
            rms_before=active_rms,
            rms_after=active_rms,
            peak_limited=False,
            reason="already_loud_enough",
        )

    linear_gain = 10.0 ** (gain_db / 20.0)
    boosted = arr.astype(np.float64) * linear_gain
    limited, peak_limited = _soft_limit(boosted, peak_limit=peak_limit)
    after_rms = _compute_active_rms(limited, sample_rate)
    return BoostResult(
        audio=limited,
        applied=True,
        gain_db=gain_db,
        active_rms_dbfs=active_rms_dbfs,
        rms_before=active_rms,
        rms_after=after_rms,
        peak_limited=peak_limited,
        reason="boosted_gain_capped" if capped else "boosted",
    )


def count_speech_units(text: str) -> int:
    """Count spoken units in mixed CJK/Latin text (each CJK character = 1, each alphanumeric word = 1)."""
    if not text:
        return 0
    return len(_SPEECH_UNIT_RE.findall(text))


def _highpass_fft(audio: np.ndarray, sample_rate: int, *, low_cut_hz: float = 55.0, pass_hz: float = 75.0) -> np.ndarray:
    """Zero-phase FFT high-pass filter removing DC, handling rumble, and 50/60 Hz hum while preserving >=80 Hz F0."""
    n = audio.size
    if n < 32:
        return audio.astype(np.float64, copy=True)
    spec = np.fft.rfft(audio.astype(np.float64))
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))
    gain = np.ones_like(freqs)
    gain[freqs <= low_cut_hz] = 0.0
    trans = (freqs > low_cut_hz) & (freqs < pass_hz)
    if np.any(trans):
        gain[trans] = 0.5 * (1.0 - np.cos(np.pi * (freqs[trans] - low_cut_hz) / (pass_hz - low_cut_hz)))
    return np.fft.irfft(spec * gain, n=n)


def analyze_vocal_periodicity(
    audio_16k: Any,
    *,
    sample_rate: int = SAMPLE_RATE,
    config: VadGuardConfig = VadGuardConfig(),
) -> VocalPeriodicityResult:
    """Detect vocal-fold periodicity (80-400 Hz F0) using pure-NumPy vectorized YIN CMNDF."""
    arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    sr = max(1, int(sample_rate))
    frame_len = max(64, int(round(sr * 0.04)))  # 40ms frames (640 samples @ 16kHz)
    hop_len = max(16, int(round(sr * 0.01)))  # 10ms hop (160 samples @ 16kHz)
    tau_min = max(2, int(math.floor(sr / max(1.0, config.f0_max_hz))))
    tau_max = max(tau_min + 2, int(math.ceil(sr / max(1.0, config.f0_min_hz))))
    tau_search_max = tau_max + 1

    if arr.size < tau_search_max + 32:
        return VocalPeriodicityResult(
            has_vocal_periodicity=False,
            voiced_frames=0,
            active_frames=0,
            voiced_ratio=0.0,
            voiced_sec=0.0,
            median_f0_hz=None,
        )

    if frame_len <= tau_search_max + 32:
        frame_len = tau_search_max + 64

    filtered = _highpass_fft(arr, sr)
    if filtered.size < frame_len:
        padded = np.zeros(frame_len, dtype=np.float64)
        padded[: filtered.size] = filtered
        filtered = padded

    n_frames = 1 + (filtered.size - frame_len) // hop_len
    starts = np.arange(n_frames) * hop_len
    idx = starts[:, None] + np.arange(frame_len)[None, :]
    frames = filtered[idx]
    frames = frames - np.mean(frames, axis=1, keepdims=True)

    frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak_rms = float(np.max(frame_rms)) if frame_rms.size else 0.0
    if peak_rms < 1e-4:
        return VocalPeriodicityResult(
            has_vocal_periodicity=False,
            voiced_frames=0,
            active_frames=0,
            voiced_ratio=0.0,
            voiced_sec=0.0,
            median_f0_hz=None,
        )

    energy_thresh = max(2e-4, 0.1 * peak_rms)
    active_frames_arr = frames[frame_rms >= energy_thresh]
    active_count = int(active_frames_arr.shape[0])
    if active_count == 0:
        return VocalPeriodicityResult(
            has_vocal_periodicity=False,
            voiced_frames=0,
            active_frames=0,
            voiced_ratio=0.0,
            voiced_sec=0.0,
            median_f0_hz=None,
        )

    w = frame_len - tau_search_max
    x0 = active_frames_arr[:, :w]
    e0 = np.sum(x0 * x0, axis=1, keepdims=True)

    sq = active_frames_arr * active_frames_arr
    cs = np.concatenate([np.zeros((active_count, 1), dtype=np.float64), np.cumsum(sq, axis=1)], axis=1)
    e_lag = cs[:, w : w + tau_search_max + 1] - cs[:, : tau_search_max + 1]

    n_fft = 1 << (frame_len + w - 1).bit_length()
    spec_a = np.fft.rfft(x0, n=n_fft, axis=1)
    spec_b = np.fft.rfft(active_frames_arr, n=n_fft, axis=1)
    corr = np.fft.irfft(np.conj(spec_a) * spec_b, n=n_fft, axis=1)[:, : tau_search_max + 1]

    diff = np.maximum(0.0, e0 + e_lag - 2.0 * corr)
    d_pos = diff[:, 1:]  # lags 1..tau_search_max
    cum_d = np.cumsum(d_pos, axis=1)
    lags = np.arange(1, tau_search_max + 1, dtype=np.float64)[None, :]
    cmndf = np.where(cum_d > 1e-12, d_pos * lags / np.where(cum_d > 1e-12, cum_d, 1.0), 1.0)

    lo = tau_min - 1  # index for tau_min in d_pos (which starts at lag 1)
    hi = tau_max  # exclusive end index (last included is tau_max - 1 => lag tau_max)
    mid = cmndf[:, lo:hi]
    left = cmndf[:, lo - 1 : hi - 1]
    right = cmndf[:, lo + 1 : hi + 1]
    local_min = (mid <= left) & (mid <= right) & (mid <= config.yin_threshold)

    has_dip = np.any(local_min, axis=1)
    voiced_count = int(np.sum(has_dip))
    f0_values: list[float] = []
    if voiced_count > 0:
        first_idx = np.argmax(local_min[has_dip], axis=1)
        best_taus = tau_min + first_idx
        f0_values = [float(sr) / float(tau) for tau in best_taus]

    voiced_ratio = voiced_count / float(active_count)
    voiced_sec = voiced_count * (hop_len / float(sr))
    has_periodicity = (voiced_count >= config.min_voiced_frames) and (voiced_ratio >= config.min_voiced_ratio)
    median_f0 = float(np.median(f0_values)) if f0_values else None
    return VocalPeriodicityResult(
        has_vocal_periodicity=has_periodicity,
        voiced_frames=voiced_count,
        active_frames=active_count,
        voiced_ratio=voiced_ratio,
        voiced_sec=voiced_sec,
        median_f0_hz=median_f0,
    )


def check_hallucination(
    text: str,
    *,
    audio_16k: Any,
    effective_speech_sec: float,
    clip_duration_sec: float,
    sample_rate: int = SAMPLE_RATE,
    config: VadGuardConfig = VadGuardConfig(),
) -> HallucinationCheckResult:
    """Intercept physically impossible speech rate (>15 units/s) when audio lacks 80-400 Hz vocal periodicity."""
    unit_count = count_speech_units(text)
    denom = max(0.05, float(effective_speech_sec))
    rate = unit_count / denom if unit_count > 0 else 0.0

    if (
        unit_count < config.hallucination_min_units
        or clip_duration_sec > config.hallucination_max_clip_sec
        or rate <= config.hallucination_max_units_per_sec
    ):
        return HallucinationCheckResult(
            is_hallucination=False,
            reason=None,
            unit_count=unit_count,
            effective_speech_sec=float(effective_speech_sec),
            rate_per_sec=rate,
            periodicity=None,
        )

    periodicity = analyze_vocal_periodicity(audio_16k, sample_rate=sample_rate, config=config)
    if periodicity.has_vocal_periodicity:
        return HallucinationCheckResult(
            is_hallucination=False,
            reason=None,
            unit_count=unit_count,
            effective_speech_sec=float(effective_speech_sec),
            rate_per_sec=rate,
            periodicity=periodicity,
        )

    reason = (
        f"语速异常（{unit_count} 字/词 / {float(effective_speech_sec):.2f}s = {rate:.1f}/s > "
        f"{config.hallucination_max_units_per_sec:.0f}/s）且缺少 80–400 Hz 人声基频周期振动"
        f"（voiced={periodicity.voiced_frames}/{periodicity.active_frames}, ratio={periodicity.voiced_ratio:.2f}）"
    )
    return HallucinationCheckResult(
        is_hallucination=True,
        reason=reason,
        unit_count=unit_count,
        effective_speech_sec=float(effective_speech_sec),
        rate_per_sec=rate,
        periodicity=periodicity,
    )


def _effective_char_count(text: str) -> int:
    return sum(
        1
        for ch in text
        if not ch.isspace() and not unicodedata.category(ch).startswith("P")
    )


def _compile_hotword_pattern(hw: str) -> re.Pattern[str]:
    parts = [re.escape(tok) for tok in hw.split()]
    body = r"\s+".join(parts)
    prefix = r"(?<![A-Za-z0-9])" if (hw[0].isascii() and hw[0].isalnum()) else ""
    suffix = r"(?![A-Za-z0-9])" if (hw[-1].isascii() and hw[-1].isalnum()) else ""
    return re.compile(f"{prefix}{body}{suffix}", re.IGNORECASE)


def detect_hotword_dump(
    text: str,
    hotwords: Sequence[str],
    *,
    config: VadGuardConfig = VadGuardConfig(),
) -> HotwordDumpResult:
    """Detect whether ASR output sequentially dumps multiple injected hotwords in list order."""
    raw = (text or "").strip()
    total_eff = _effective_char_count(raw)
    if not raw or total_eff == 0:
        return HotwordDumpResult(is_dump=False)

    dedup_hotwords: list[str] = []
    seen: set[str] = set()
    for item in hotwords:
        cleaned = (item or "").strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        dedup_hotwords.append(cleaned)

    min_run = max(2, int(config.hotword_dump_min_run))
    if len(dedup_hotwords) < min_run:
        return HotwordDumpResult(is_dump=False)

    # Gather all candidate matches in text: (start, end, hw_idx, hw_label)
    candidates: list[tuple[int, int, int, str]] = []
    for hw_idx, hw in enumerate(dedup_hotwords):
        pat = _compile_hotword_pattern(hw)
        for m in pat.finditer(raw):
            candidates.append((m.start(), m.end(), hw_idx, hw))

    if len(candidates) < min_run:
        return HotwordDumpResult(is_dump=False)

    # Resolve overlaps greedily: earlier start first, then longer match, then earlier hotword index.
    candidates.sort(key=lambda item: (item[0], -(item[1] - item[0]), item[2]))
    matches: list[tuple[int, int, int, str]] = []
    cursor = 0
    for start, end, hw_idx, hw in candidates:
        if start < cursor:
            continue
        matches.append((start, end, hw_idx, hw))
        cursor = end

    if len(matches) < min_run:
        return HotwordDumpResult(is_dump=False)

    # Dynamic programming for longest sequential hotword dump chain
    n = len(matches)
    match_eff = [_effective_char_count(raw[s:e]) for s, e, _, _ in matches]
    dp_len = [1] * n
    dp_cov = list(match_eff)
    dp_prev = [-1] * n

    max_gap = max(1, int(config.hotword_dump_max_index_gap))
    max_between = max(0, int(config.hotword_dump_max_between_chars))

    for i in range(n):
        s_i, _, idx_i, _ = matches[i]
        for j in range(i):
            _, e_j, idx_j, _ = matches[j]
            gap = idx_i - idx_j
            if gap < 1 or gap > max_gap:
                continue
            if _effective_char_count(raw[e_j:s_i]) > max_between:
                continue
            cand_len = dp_len[j] + 1
            cand_cov = dp_cov[j] + match_eff[i]
            if cand_len > dp_len[i] or (cand_len == dp_len[i] and cand_cov > dp_cov[i]):
                dp_len[i] = cand_len
                dp_cov[i] = cand_cov
                dp_prev[i] = j

    best_end = max(range(n), key=lambda i: (dp_len[i], dp_cov[i]))
    best_len = dp_len[best_end]
    best_cov = dp_cov[best_end]
    coverage_ratio = best_cov / float(total_eff)

    chain: list[tuple[int, int, int, str]] = []
    cur = best_end
    while cur != -1:
        chain.append(matches[cur])
        cur = dp_prev[cur]
    chain.reverse()

    strong_run = best_len >= max(4, min_run + 1)
    is_dump = best_len >= min_run and (coverage_ratio >= config.hotword_dump_min_coverage or strong_run)
    matched_words = tuple(item[3] for item in chain)
    matched_indices = tuple(item[2] for item in chain)
    reason = (
        f"命中热词表连续按序复读（{best_len} 个热词：{' -> '.join(matched_words)}，"
        f"占比 {coverage_ratio:.0%}）"
        if is_dump
        else None
    )
    return HotwordDumpResult(
        is_dump=is_dump,
        matched_hotwords=matched_words if is_dump else (),
        matched_indices=matched_indices if is_dump else (),
        coverage_ratio=coverage_ratio,
        reason=reason,
    )


def _resample_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    sr = int(sample_rate)
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0 or sr == SAMPLE_RATE:
        return arr

    # Prefer upgraded anti-aliased resampler from audio_prep (#28) if installed, else streaming.resample_to_16k.
    for mod in (_audio_prep, _streaming):
        fn = getattr(mod, "resample_to_16k", None) if mod is not None else None
        if callable(fn):
            try:
                return np.asarray(fn(arr, sr), dtype=np.float32).reshape(-1)
            except Exception:  # noqa: BLE001
                pass

    if sr > SAMPLE_RATE and sr % SAMPLE_RATE == 0:
        factor = sr // SAMPLE_RATE
        n_blocks = arr.size // factor
        if n_blocks > 0:
            return arr[: n_blocks * factor].reshape(n_blocks, factor).mean(axis=1, dtype=np.float32)

    n_out = int(round(arr.size * SAMPLE_RATE / float(sr)))
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    if arr.size == 1:
        return np.full(n_out, float(arr[0]), dtype=np.float32)
    src_x = np.arange(arr.size, dtype=np.float64)
    dst_x = np.linspace(0.0, float(arr.size - 1), n_out, dtype=np.float64)
    return np.interp(dst_x, src_x, arr).astype(np.float32)


def _call_normalizer(normalizer: Callable[..., Any], audio: np.ndarray, sample_rate: int) -> Any:
    try:
        sig = inspect.signature(normalizer)
    except (TypeError, ValueError):
        return normalizer(audio, sample_rate=sample_rate)

    params = sig.parameters
    if "sample_rate" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return normalizer(audio, sample_rate=sample_rate)

    positional = [
        p
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 2 or any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params.values()):
        return normalizer(audio, sample_rate)
    return normalizer(audio)


def _apply_normalizer(
    audio: np.ndarray,
    sample_rate: int,
    *,
    normalizer: Callable[..., Any] | None,
    config: VadGuardConfig,
) -> BoostResult:
    if normalizer is None:
        return boost_soft_speech(
            audio,
            sample_rate=sample_rate,
            target_rms_dbfs=config.target_rms_dbfs,
            silence_floor_dbfs=config.silence_floor_dbfs,
            max_gain_db=config.max_gain_db,
            peak_limit=config.peak_limit,
            min_boost_db=config.min_boost_db,
        )

    out = _call_normalizer(normalizer, audio, sample_rate)

    if isinstance(out, BoostResult):
        return out
    if hasattr(out, "audio") and hasattr(out, "applied") and hasattr(out, "gain_db"):
        boosted_arr = np.asarray(getattr(out, "audio"), dtype=np.float32).reshape(-1)
        rms_before = float(getattr(out, "rms_before", 0.0))
        rms_after = float(getattr(out, "rms_after", rms_before))
        active_dbfs = 20.0 * math.log10(max(rms_before, 1e-12)) if rms_before > 0.0 else -120.0
        return BoostResult(
            audio=boosted_arr,
            applied=bool(getattr(out, "applied")),
            gain_db=float(getattr(out, "gain_db")),
            active_rms_dbfs=active_dbfs,
            rms_before=rms_before,
            rms_after=rms_after,
            peak_limited=bool(getattr(out, "peak_limited", False)),
            reason=str(getattr(out, "reason", "")),
        )

    before_rms = _compute_active_rms(audio, sample_rate)
    before_dbfs = 20.0 * math.log10(max(before_rms, 1e-12))
    if hasattr(out, "audio"):
        boosted_arr = np.asarray(getattr(out, "audio"), dtype=np.float32).reshape(-1)
    elif isinstance(out, tuple) and out:
        boosted_arr = np.asarray(out[0], dtype=np.float32).reshape(-1)
    else:
        boosted_arr = np.asarray(out, dtype=np.float32).reshape(-1)

    after_rms = _compute_active_rms(boosted_arr, sample_rate)
    if before_rms > 1e-12 and after_rms > before_rms * 1.05:
        gain_db = 20.0 * math.log10(after_rms / before_rms)
        applied = True
    else:
        gain_db = 0.0
        applied = bool(boosted_arr.shape == audio.shape and not np.allclose(boosted_arr, audio))
    return BoostResult(
        audio=boosted_arr,
        applied=applied,
        gain_db=gain_db,
        active_rms_dbfs=before_dbfs,
        rms_before=before_rms,
        rms_after=after_rms,
    )


def _join_chunk_texts(parts: Sequence[str]) -> str:
    """Join multi-chunk ASR texts cleanly without inserting spurious spaces between CJK chars."""
    out = ""
    for raw in parts:
        piece = (raw or "").strip()
        if not piece:
            continue
        if not out:
            out = piece
            continue
        prev_ch = out[-1]
        next_ch = piece[0]
        need_space = (
            prev_ch.isascii()
            and next_ch.isascii()
            and (prev_ch.isalnum() or prev_ch in ",.;:!?)]}")
            and (next_ch.isalnum() or next_ch in "([{\"'")
        )
        out = f"{out} {piece}" if need_space else f"{out}{piece}"
    return out


def _pad_spans_for_grouping(
    spans: Sequence[Any],
    *,
    min_sample: int,
    max_sample: int,
    sample_rate: int,
    speech_pad_ms: int,
) -> list[Any]:
    """Pad raw unpadded speech spans slightly for chunking while resolving overlaps at midpoints."""
    if not spans or _vad_transcribe is None:
        return []
    pad_samples = max(0, int(round(sample_rate * speech_pad_ms / 1000.0)))
    raw_bounds = [(int(s.start_sample), int(s.end_sample)) for s in spans]
    padded = [
        [max(min_sample, start - pad_samples), min(max_sample, end + pad_samples)]
        for start, end in raw_bounds
    ]
    for i in range(len(padded) - 1):
        if padded[i][1] > padded[i + 1][0]:
            mid = (raw_bounds[i][1] + raw_bounds[i + 1][0]) // 2
            mid = max(min_sample, min(max_sample, mid))
            padded[i][1] = mid
            padded[i + 1][0] = mid
    return [
        _vad_transcribe.SpeechSegment(start_sample=s, end_sample=e, sample_rate=sample_rate)
        for s, e in padded
        if e > s
    ]


def _balanced_window_slices(
    total_samples: int,
    *,
    sample_rate: int,
    min_sec: float,
    max_sec: float,
) -> list[tuple[int, int]]:
    """Fallback balanced 20-35s window slicing when VAD spans are unavailable (degraded/F0 rescue)."""
    if total_samples <= 0:
        return []
    min_s = max(1, int(round(min_sec * sample_rate)))
    max_s = max(min_s, int(round(max_sec * sample_rate)))
    mid_s = max(min_s, (min_s + max_s) // 2)
    slices: list[tuple[int, int]] = []
    cur = 0
    while cur < total_samples:
        rem = total_samples - cur
        if rem <= max_s:
            slices.append((cur, total_samples))
            break
        if rem <= 2 * max_s and rem >= 2 * min_s:
            cut = cur + rem // 2
        else:
            cut = cur + mid_s
        if cut <= cur:
            cut = min(total_samples, cur + max(1, max_s))
        slices.append((cur, cut))
        cur = cut
    return slices


def _plan_long_utterance_slices(
    vad_res: VadAnalysisResult,
    batch_audio_len: int,
    sample_rate: int,
    config: VadGuardConfig,
) -> list[tuple[int, int]]:
    """Return [(start, end)] slices inside `batch_audio`; single slice when utterance <= 35s."""
    if batch_audio_len <= 0 or sample_rate <= 0:
        return []

    if vad_res.raw_spans:
        span_sec = max(
            0.0,
            (int(vad_res.raw_spans[-1].end_sample) - int(vad_res.raw_spans[0].start_sample)) / float(SAMPLE_RATE),
        )
    else:
        span_sec = float(batch_audio_len) / float(sample_rate)

    if span_sec <= config.long_utterance_max_sec:
        return [(0, int(batch_audio_len))]

    if vad_res.raw_spans and _vad_transcribe is not None:
        trim_start_16k = max(0, int(round(vad_res.trim_start_sec * SAMPLE_RATE)))
        trim_end_16k = max(trim_start_16k, int(round(vad_res.trim_end_sec * SAMPLE_RATE)))
        total_16k = max(
            trim_end_16k,
            int(round(vad_res.original_duration_sec * SAMPLE_RATE)),
            int(vad_res.raw_spans[-1].end_sample),
        )
        padded_spans = _pad_spans_for_grouping(
            vad_res.raw_spans,
            min_sample=trim_start_16k,
            max_sample=trim_end_16k,
            sample_rate=SAMPLE_RATE,
            speech_pad_ms=config.long_utterance_speech_pad_ms,
        )
        if padded_spans:
            group_cfg = _vad_transcribe.VadConfig(
                threshold=config.vad_threshold,
                neg_threshold=config.vad_neg_threshold,
                min_speech_ms=config.vad_min_speech_ms,
                min_silence_ms=config.vad_min_silence_ms,
                speech_pad_ms=config.long_utterance_speech_pad_ms,
                target_min_sec=config.long_utterance_target_min_sec,
                target_max_sec=config.long_utterance_target_max_sec,
                max_internal_silence_sec=config.long_utterance_max_internal_silence_sec,
                rolling_context_chars=config.long_utterance_rolling_context_chars,
                rolling_context_sentences=config.long_utterance_rolling_context_sentences,
            )
            grouped = _vad_transcribe.group_speech_segments(
                padded_spans,
                total_samples=total_16k,
                sample_rate=SAMPLE_RATE,
                frame_probs=vad_res.frame_probs if vad_res.frame_probs else None,
                config=group_cfg,
            )
            slices: list[tuple[int, int]] = []
            for seg in grouped:
                rel_start_sec = max(0.0, seg.start_sec - vad_res.trim_start_sec)
                rel_end_sec = max(rel_start_sec, seg.end_sec - vad_res.trim_start_sec)
                s_idx = max(0, min(batch_audio_len, int(round(rel_start_sec * sample_rate))))
                e_idx = max(s_idx, min(batch_audio_len, int(round(rel_end_sec * sample_rate))))
                if e_idx > s_idx:
                    slices.append((s_idx, e_idx))
            if slices:
                return slices

    return _balanced_window_slices(
        int(batch_audio_len),
        sample_rate=sample_rate,
        min_sec=config.long_utterance_target_min_sec,
        max_sec=config.long_utterance_target_max_sec,
    )


def _build_chunk_rolling_context(
    base_context: str,
    previous_text: str,
    config: VadGuardConfig,
) -> str:
    """Combine base hotwords context with bounded trailing text from previous chunk(s)."""
    if _vad_transcribe is not None:
        return _vad_transcribe.build_rolling_context(
            base_context,
            previous_text,
            max_chars=config.long_utterance_rolling_context_chars,
            max_sentences=config.long_utterance_rolling_context_sentences,
        )
    hotwords = (base_context or "").strip()
    prev = " ".join((previous_text or "").split())
    trailing = prev[-config.long_utterance_rolling_context_chars :] if prev else ""
    if hotwords and trailing:
        return f"{hotwords}\n{trailing}"
    return hotwords or trailing


class DictationVadGuard:
    """Cached local Silero VAD gate + soft-speech rescue + physical hallucination & hotword guards."""

    def __init__(
        self,
        *,
        config: VadGuardConfig = VadGuardConfig(),
        vad_factory: Callable[[], Any] | None = None,
        normalizer: Callable[..., Any] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self._vad_factory = vad_factory
        self._normalizer = normalizer
        self._logger = logger if logger is not None else logging.getLogger("qwen-dictation")
        self._lock = threading.Lock()
        self._vad: Any | None = None
        self._vad_unavailable_reason: str | None = None
        self._logged_unavailable = False

    def _get_vad(self) -> tuple[Any | None, str | None]:
        with self._lock:
            if self._vad is not None:
                return self._vad, None
            if self._vad_unavailable_reason is not None:
                return None, self._vad_unavailable_reason

        try:
            if self._vad_factory is not None:
                vad = self._vad_factory()
            else:
                if _vad_transcribe is None:
                    raise RuntimeError("未找到 vad_transcribe 模块")
                vad = _vad_transcribe.SileroOnnxVad()
        except Exception as exc:  # noqa: BLE001
            reason = str(exc) or exc.__class__.__name__
            with self._lock:
                self._vad_unavailable_reason = reason
                first_log = not self._logged_unavailable
                self._logged_unavailable = True
            if first_log:
                self._logger.warning("本地 Silero VAD 不可用，已平滑降级为原始流程（原因：%s）", reason)
            return None, reason

        with self._lock:
            if self._vad is None:
                self._vad = vad
            return self._vad, None

    def _degraded_result(
        self,
        orig_audio: np.ndarray,
        sr: int,
        audio_16k: np.ndarray,
        orig_dur: float,
        reason: str,
    ) -> VadAnalysisResult:
        return VadAnalysisResult(
            has_speech=True,
            trimmed_audio=orig_audio,
            trimmed_sr=sr,
            trimmed_16k=audio_16k,
            raw_spans=(),
            effective_speech_sec=orig_dur,
            trim_start_sec=0.0,
            trim_end_sec=orig_dur,
            original_duration_sec=orig_dur,
            boost_rescued=False,
            boost_gain_db=0.0,
            degraded=True,
            degraded_reason=reason,
        )

    def _extract_raw_spans_with_probs(self, vad: Any, audio_16k: np.ndarray) -> tuple[list[Any], list[float]]:
        if _vad_transcribe is None:
            raise RuntimeError("未找到 vad_transcribe 模块")
        probs = vad.predict_probabilities(audio_16k, sample_rate=SAMPLE_RATE)
        vad_cfg = _vad_transcribe.VadConfig(
            threshold=self.config.vad_threshold,
            neg_threshold=self.config.vad_neg_threshold,
            min_speech_ms=self.config.vad_min_speech_ms,
            min_silence_ms=self.config.vad_min_silence_ms,
            speech_pad_ms=0,
        )
        spans = _vad_transcribe.extract_speech_spans(
            probs,
            total_samples=int(audio_16k.shape[0]),
            sample_rate=SAMPLE_RATE,
            config=vad_cfg,
        )
        return spans, list(probs)

    def _extract_raw_spans(self, vad: Any, audio_16k: np.ndarray) -> list[Any]:
        spans, _ = self._extract_raw_spans_with_probs(vad, audio_16k)
        return spans

    def analyze_audio(self, audio: Any, sample_rate: int) -> VadAnalysisResult:
        """Run Silero VAD gate, soft-speech boost re-check, and 450ms-padded head/tail trim."""
        sr = int(sample_rate)
        if sr <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        orig_audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        orig_dur = float(orig_audio.size) / float(sr) if orig_audio.size else 0.0
        audio_16k = _resample_16k(orig_audio, sr)

        if orig_audio.size == 0 or audio_16k.size == 0:
            return VadAnalysisResult(
                has_speech=False,
                trimmed_audio=np.zeros(0, dtype=np.float32),
                trimmed_sr=sr,
                trimmed_16k=np.zeros(0, dtype=np.float32),
                raw_spans=(),
                effective_speech_sec=0.0,
                trim_start_sec=0.0,
                trim_end_sec=0.0,
                original_duration_sec=orig_dur,
            )

        vad, unavail_reason = self._get_vad()
        if vad is None:
            return self._degraded_result(orig_audio, sr, audio_16k, orig_dur, unavail_reason or "vad_unavailable")

        t0 = time.monotonic()
        work_orig = orig_audio
        work_16k = audio_16k
        boost_rescued = False
        boost_gain_db = 0.0
        f0_candidate_orig: np.ndarray | None = None
        f0_candidate_16k: np.ndarray | None = None
        f0_boost_applied = False
        f0_boost_gain = 0.0

        frame_probs: list[float] = []
        try:
            raw_spans, frame_probs = self._extract_raw_spans_with_probs(vad, audio_16k)
            if not raw_spans and orig_dur >= self.config.min_boost_recheck_sec:
                boosted = _apply_normalizer(
                    orig_audio,
                    sr,
                    normalizer=self._normalizer,
                    config=self.config,
                )
                if boosted.applied:
                    boosted_16k = boosted.audio if sr == SAMPLE_RATE else _resample_16k(boosted.audio, sr)
                    recheck_spans, recheck_probs = self._extract_raw_spans_with_probs(vad, boosted_16k)
                    if recheck_spans:
                        raw_spans = recheck_spans
                        frame_probs = recheck_probs
                        work_orig = boosted.audio
                        work_16k = boosted_16k
                        boost_rescued = True
                        boost_gain_db = boosted.gain_db
                    else:
                        f0_candidate_orig = boosted.audio
                        f0_candidate_16k = boosted_16k
                        f0_boost_applied = True
                        f0_boost_gain = boosted.gain_db
                else:
                    is_below_floor = (
                        boosted.reason in ("below_silence_floor", "empty")
                        or boosted.active_rms_dbfs < self.config.silence_floor_dbfs
                    )
                    if not is_below_floor:
                        f0_candidate_orig = orig_audio
                        f0_candidate_16k = audio_16k
        except Exception as exc:  # noqa: BLE001
            reason = str(exc) or exc.__class__.__name__
            self._logger.warning("Silero VAD 运行异常，已平滑降级为原始流程（原因：%s）", reason)
            return self._degraded_result(orig_audio, sr, audio_16k, orig_dur, reason)

        if not raw_spans:
            if f0_candidate_16k is not None and f0_candidate_orig is not None:
                periodicity = analyze_vocal_periodicity(
                    f0_candidate_16k,
                    sample_rate=SAMPLE_RATE,
                    config=self.config,
                )
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                if periodicity.has_vocal_periodicity:
                    f0_desc = f"{periodicity.median_f0_hz:.0f}Hz" if periodicity.median_f0_hz is not None else "n/a"
                    boost_desc = f"放大 +%.1fdB 后" % f0_boost_gain if f0_boost_applied else ""
                    self._logger.info(
                        "VAD %s未检出人声，但 80–400 Hz 基频周期检验救回（F0≈%s, voiced=%d/%d, ratio=%.2f，用时 %.1fms）",
                        boost_desc,
                        f0_desc,
                        periodicity.voiced_frames,
                        periodicity.active_frames,
                        periodicity.voiced_ratio,
                        elapsed_ms,
                    )
                    return VadAnalysisResult(
                        has_speech=True,
                        trimmed_audio=f0_candidate_orig,
                        trimmed_sr=sr,
                        trimmed_16k=f0_candidate_16k,
                        raw_spans=(),
                        effective_speech_sec=max(periodicity.voiced_sec, 0.05),
                        trim_start_sec=0.0,
                        trim_end_sec=orig_dur,
                        original_duration_sec=orig_dur,
                        boost_rescued=f0_boost_applied,
                        boost_gain_db=f0_boost_gain,
                        normalized_in_vad=True,
                        f0_rescued=True,
                        periodicity=periodicity,
                        degraded=False,
                        degraded_reason=None,
                    )
                self._logger.info(
                    "VAD 拦截：%.2fs 音频%s未检测到有效人声，且缺少 80–400 Hz 人声基频周期振动"
                    "（voiced=%d/%d, ratio=%.2f，用时 %.1fms）",
                    orig_dur,
                    "放大后仍" if f0_boost_applied else "",
                    periodicity.voiced_frames,
                    periodicity.active_frames,
                    periodicity.voiced_ratio,
                    elapsed_ms,
                )
                return VadAnalysisResult(
                    has_speech=False,
                    trimmed_audio=np.zeros(0, dtype=np.float32),
                    trimmed_sr=sr,
                    trimmed_16k=np.zeros(0, dtype=np.float32),
                    raw_spans=(),
                    effective_speech_sec=0.0,
                    trim_start_sec=0.0,
                    trim_end_sec=0.0,
                    original_duration_sec=orig_dur,
                    periodicity=periodicity,
                )

            elapsed_ms = (time.monotonic() - t0) * 1000.0
            self._logger.info("VAD 拦截：%.2fs 音频未检测到有效人声（用时 %.1fms）", orig_dur, elapsed_ms)
            return VadAnalysisResult(
                has_speech=False,
                trimmed_audio=np.zeros(0, dtype=np.float32),
                trimmed_sr=sr,
                trimmed_16k=np.zeros(0, dtype=np.float32),
                raw_spans=(),
                effective_speech_sec=0.0,
                trim_start_sec=0.0,
                trim_end_sec=0.0,
                original_duration_sec=orig_dur,
            )

        elapsed_ms = (time.monotonic() - t0) * 1000.0

        effective_speech_sec = float(sum(seg.duration_sec for seg in raw_spans))
        pad_16k = int(round(SAMPLE_RATE * self.config.edge_pad_ms / 1000.0))
        trim_start_16k = max(0, int(raw_spans[0].start_sample) - pad_16k)
        trim_end_16k = min(int(work_16k.shape[0]), int(raw_spans[-1].end_sample) + pad_16k)
        trim_start_sec = trim_start_16k / float(SAMPLE_RATE)
        trim_end_sec = trim_end_16k / float(SAMPLE_RATE)

        start_orig = max(0, int(round(trim_start_sec * sr)))
        end_orig = min(int(work_orig.shape[0]), int(round(trim_end_sec * sr)))
        trimmed_orig = work_orig[start_orig:end_orig]
        trimmed_16k = work_16k[trim_start_16k:trim_end_16k]

        if boost_rescued:
            self._logger.info(
                "VAD 轻声救回（+%.1fdB）：%.2fs -> %.2fs（有效人声 %.2fs，用时 %.1fms）",
                boost_gain_db,
                orig_dur,
                trim_end_sec - trim_start_sec,
                effective_speech_sec,
                elapsed_ms,
            )
        else:
            self._logger.info(
                "VAD 裁白：%.2fs -> %.2fs [%.2fs..%.2fs]（有效人声 %.2fs，用时 %.1fms）",
                orig_dur,
                trim_end_sec - trim_start_sec,
                trim_start_sec,
                trim_end_sec,
                effective_speech_sec,
                elapsed_ms,
            )

        return VadAnalysisResult(
            has_speech=True,
            trimmed_audio=trimmed_orig,
            trimmed_sr=sr,
            trimmed_16k=trimmed_16k,
            raw_spans=tuple(raw_spans),
            effective_speech_sec=effective_speech_sec,
            trim_start_sec=trim_start_sec,
            trim_end_sec=trim_end_sec,
            original_duration_sec=orig_dur,
            boost_rescued=boost_rescued,
            boost_gain_db=boost_gain_db,
            normalized_in_vad=boost_rescued,
            degraded=False,
            degraded_reason=None,
            frame_probs=tuple(frame_probs),
        )

    def _prepare_batch_audio(self, vad_res: VadAnalysisResult) -> np.ndarray:
        """Return trimmed audio gently normalized ONCE if quiet (no-op when already loud or normalized)."""
        if vad_res.normalized_in_vad or vad_res.boost_rescued or vad_res.trimmed_audio.size == 0:
            return vad_res.trimmed_audio
        boosted = _apply_normalizer(
            vad_res.trimmed_audio,
            vad_res.trimmed_sr,
            normalizer=self._normalizer,
            config=self.config,
        )
        if boosted.applied:
            self._logger.info(
                "远场响度温和拉升 +%.1fdB（RMS %.4f -> %.4f%s）",
                boosted.gain_db,
                boosted.rms_before,
                boosted.rms_after,
                "，已峰值限幅" if boosted.peak_limited else "",
            )
            return boosted.audio
        return vad_res.trimmed_audio

    def transcribe_with_guards(
        self,
        audio: Any,
        sample_rate: int,
        *,
        batch_transcribe: Callable[[np.ndarray, int, str], str],
        hotwords: Sequence[str] = (),
        context_str: str = "",
        streaming_session: Any | None = None,
        streaming_tail_16k: Any = None,
        model_obj: Any = None,
    ) -> GuardedTranscriptionResult:
        """Run VAD gate, streaming/batch ASR, hotword dump unbiased retry, and hallucination guard."""
        vad_res = self.analyze_audio(audio, sample_rate)
        if not vad_res.has_speech:
            if streaming_session is not None:
                streaming_session.abort()
            return GuardedTranscriptionResult(
                raw_text="",
                intercepted=True,
                intercept_reason="no_speech",
                hud_hint=NO_SPEECH_HUD_HINT,
                used_streaming=False,
                used_batch_fallback=False,
                hotword_dump_retried=False,
                vad_analysis=vad_res,
                long_utterance_chunks=0,
            )

        trimmed_sr = vad_res.trimmed_sr
        trimmed_dur = float(vad_res.trimmed_audio.size) / float(trimmed_sr) if trimmed_sr else 0.0
        batch_audio_cache: np.ndarray | None = None
        last_chunk_count = 1

        def _get_batch_audio() -> np.ndarray:
            nonlocal batch_audio_cache
            if batch_audio_cache is None:
                batch_audio_cache = self._prepare_batch_audio(vad_res)
            return batch_audio_cache

        def _run_batch_utterance(base_context: str) -> str:
            nonlocal last_chunk_count
            batch_audio = _get_batch_audio()
            chunk_slices = _plan_long_utterance_slices(
                vad_res,
                int(batch_audio.size),
                trimmed_sr,
                self.config,
            )
            if not chunk_slices:
                last_chunk_count = 0
                return ""
            if len(chunk_slices) == 1 and chunk_slices[0] == (0, int(batch_audio.size)):
                last_chunk_count = 1
                return (batch_transcribe(batch_audio, trimmed_sr, base_context) or "").strip()

            last_chunk_count = len(chunk_slices)
            span_desc = (
                (int(vad_res.raw_spans[-1].end_sample) - int(vad_res.raw_spans[0].start_sample)) / float(SAMPLE_RATE)
                if vad_res.raw_spans
                else trimmed_dur
            )
            self._logger.info(
                "超长语音保护：有效片段 %.2fs > %.0fs，按 Silero VAD 切分为 %d 个大段并带跨段上下文接力识别",
                span_desc,
                self.config.long_utterance_max_sec,
                len(chunk_slices),
            )
            pieces: list[str] = []
            prev_text = ""
            for s_idx, e_idx in chunk_slices:
                chunk_audio = batch_audio[s_idx:e_idx]
                if chunk_audio.size == 0:
                    continue
                chunk_ctx = _build_chunk_rolling_context(base_context, prev_text, self.config)
                piece = (batch_transcribe(chunk_audio, trimmed_sr, chunk_ctx) or "").strip()
                if piece:
                    pieces.append(piece)
                    prev_text = _join_chunk_texts(pieces)
            return _join_chunk_texts(pieces)

        used_streaming = False
        used_batch_fallback = False

        if vad_res.boost_rescued or vad_res.f0_rescued:
            if streaming_session is not None:
                streaming_session.abort()
                used_batch_fallback = True
            t0 = time.monotonic()
            raw_text = _run_batch_utterance(context_str)
            rescue_label = "基频检验救回" if vad_res.f0_rescued else "轻声救回"
            self._logger.info("%s整段识别 %.2fs 音频用时 %.2fs", rescue_label, trimmed_dur, time.monotonic() - t0)
        elif streaming_session is not None:
            fin = streaming_session.finalize_on_worker(
                model_obj,
                streaming_tail_16k,
                batch_transcribe=lambda _m: _run_batch_utterance(context_str),
                audio_duration_sec=trimmed_dur,
            )
            raw_text = (fin.raw_text or "").strip()
            used_streaming = bool(fin.used_streaming)
            used_batch_fallback = not used_streaming
            if used_streaming and not raw_text and not vad_res.degraded:
                self._logger.info("流式识别结果为空但 VAD 检测到有效人声，自动改用整段识别兜底")
                t0 = time.monotonic()
                raw_text = _run_batch_utterance(context_str)
                used_batch_fallback = True
                self._logger.info("整段兜底识别 %.2fs 音频用时 %.2fs", trimmed_dur, time.monotonic() - t0)
        else:
            t0 = time.monotonic()
            raw_text = _run_batch_utterance(context_str)
            self._logger.info("识别 %.2fs 音频用时 %.2fs", trimmed_dur, time.monotonic() - t0)

        # Gate 3: Hotword sequential dump circuit breaker -> single unbiased batch retry (context="")
        hotword_dump_retried = False
        dump_res: HotwordDumpResult | None = None
        if raw_text and hotwords:
            dump_res = detect_hotword_dump(raw_text, hotwords, config=self.config)
            if dump_res.is_dump:
                self._logger.warning(
                    "热词复读熔断触发（%s），清空热词上下文重跑整段识别（原输出：%s）",
                    dump_res.reason,
                    raw_text,
                )
                t_retry = time.monotonic()
                retry_raw = _run_batch_utterance("")
                hotword_dump_retried = True
                self._logger.info(
                    "热词熔断无偏置重试完成（用时 %.2fs）：%s",
                    time.monotonic() - t_retry,
                    retry_raw if retry_raw else "<空>",
                )
                raw_text = retry_raw

        # Gate 2: Physical hallucination guard (>15 units/s + missing 80-400 Hz F0 vocal periodicity)
        hall_res: HallucinationCheckResult | None = None
        if raw_text:
            hall_res = check_hallucination(
                raw_text,
                audio_16k=vad_res.trimmed_16k,
                effective_speech_sec=vad_res.effective_speech_sec,
                clip_duration_sec=vad_res.original_duration_sec,
                sample_rate=SAMPLE_RATE,
                config=self.config,
            )
            if hall_res.is_hallucination:
                self._logger.warning("物理防幻觉拦截：%s（已丢弃输出：%s）", hall_res.reason, raw_text)
                return GuardedTranscriptionResult(
                    raw_text="",
                    intercepted=True,
                    intercept_reason="hallucination",
                    hud_hint=NO_SPEECH_HUD_HINT,
                    used_streaming=used_streaming,
                    used_batch_fallback=used_batch_fallback,
                    hotword_dump_retried=hotword_dump_retried,
                    vad_analysis=vad_res,
                    hotword_dump=dump_res,
                    hallucination_check=hall_res,
                    long_utterance_chunks=0,
                )

        return GuardedTranscriptionResult(
            raw_text=raw_text,
            intercepted=False,
            intercept_reason=None,
            hud_hint=None,
            used_streaming=used_streaming,
            used_batch_fallback=used_batch_fallback,
            hotword_dump_retried=hotword_dump_retried,
            vad_analysis=vad_res,
            hotword_dump=dump_res,
            hallucination_check=hall_res,
            long_utterance_chunks=last_chunk_count,
        )
