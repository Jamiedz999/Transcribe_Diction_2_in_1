"""Pure-Python + NumPy anti-aliasing audio resampling and gentle speech loudness normalization.

Zero SciPy, AppKit, Quartz, or MLX dependencies so the module can be tested headlessly and
copied flat into `~/.local/share/qwen-dictation/` for the standalone `.app` bundle.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any

import numpy as np

TARGET_SAMPLE_RATE = 16000

DEFAULT_TARGET_DBFS = -20.0
DEFAULT_SILENCE_FLOOR_DBFS = -54.0
DEFAULT_MAX_GAIN_DB = 20.0
DEFAULT_PEAK_CEILING = 0.89
DEFAULT_MIN_BOOST_DB = 3.0
_LOUDNESS_FRAME_SEC = 0.04
_LOUDNESS_HOP_SEC = 0.02
_RELATIVE_GATE_DB = -10.0
_LIMITER_KNEE_RATIO = 0.70

_DEFAULT_HALF_CYCLES = 16
_DEFAULT_KAISER_BETA = 6.5
_DEFAULT_CUTOFF_SCALE = 0.90
_MAX_POLYPHASE_UP = 1024
_BLOCK_OUT_SAMPLES = 4096


@lru_cache(maxsize=32)
def _design_polyphase_bank(
    up: int,
    down: int,
    half_cycles: int = _DEFAULT_HALF_CYCLES,
    beta: float = _DEFAULT_KAISER_BETA,
    cutoff_scale: float = _DEFAULT_CUTOFF_SCALE,
) -> tuple[int, np.ndarray]:
    """Design a zero-phase Kaiser-windowed-sinc polyphase FIR bank for ratio `up / down`.

    Returns `(half_len, kernels)` where `kernels` has shape `(up, taps)` in `float32`,
    already reversed along the tap axis for direct dot products with ascending input windows.
    Each polyphase branch is individually DC-normalized to 1.0 to eliminate constant-offset ripple.
    """
    max_rate = max(up, down)
    half_len = half_cycles * max_rate
    fc = cutoff_scale / (2.0 * max_rate)

    idx = np.arange(-half_len, half_len + 1, dtype=np.float64)
    proto = 2.0 * fc * np.sinc(2.0 * fc * idx) * np.kaiser(idx.size, beta)
    proto_sum = float(np.sum(proto))
    if proto_sum != 0.0:
        proto *= float(up) / proto_sum

    taps = (2 * half_len) // up + 1
    poly = np.zeros((up, taps), dtype=np.float64)
    for phase in range(up):
        branch = proto[phase::up]
        poly[phase, : branch.size] = branch
        branch_sum = float(np.sum(branch))
        if branch_sum != 0.0:
            poly[phase] /= branch_sum

    return half_len, np.ascontiguousarray(poly[:, ::-1], dtype=np.float32)


def _as_mono_float32(audio: Any) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    return arr


class ContinuousResampler:
    """Stateful anti-aliasing FIR resampler preserving phase continuity across arbitrary chunks."""

    def __init__(
        self,
        sr_from: int,
        sr_to: int = TARGET_SAMPLE_RATE,
        *,
        half_cycles: int = _DEFAULT_HALF_CYCLES,
        beta: float = _DEFAULT_KAISER_BETA,
        cutoff_scale: float = _DEFAULT_CUTOFF_SCALE,
    ) -> None:
        self.sr_from = int(sr_from)
        self.sr_to = int(sr_to)
        if self.sr_from <= 0:
            raise ValueError(f"sr_from must be positive, got {sr_from}")
        if self.sr_to <= 0:
            raise ValueError(f"sr_to must be positive, got {sr_to}")

        self._half_cycles = int(half_cycles)
        self._beta = float(beta)
        self._cutoff_scale = float(cutoff_scale)

        g = math.gcd(self.sr_from, self.sr_to)
        self._up = self.sr_to // g
        self._down = self.sr_from // g
        self._identity = self._up == self._down
        self._use_polyphase = (not self._identity) and (self._up <= _MAX_POLYPHASE_UP)

        if self._use_polyphase:
            self._half_len, self._kernels = _design_polyphase_bank(
                self._up,
                self._down,
                self._half_cycles,
                self._beta,
                self._cutoff_scale,
            )
            self._taps = int(self._kernels.shape[1])
            self._init_offset = (self._half_len // self._up) - (self._taps - 1)
        elif not self._identity:
            ratio = min(1.0, self.sr_to / self.sr_from)
            self._direct_fc = 0.5 * self._cutoff_scale * ratio
            self._direct_radius = float(self._half_cycles) / ratio
            self._direct_half_in = int(math.ceil(self._direct_radius))
            self._taps = 2 * self._direct_half_in + 1
            self._init_offset = -self._direct_half_in
            self._half_len = 0
            self._kernels = np.zeros((0, 0), dtype=np.float32)
        else:
            self._half_len = 0
            self._kernels = np.zeros((0, 0), dtype=np.float32)
            self._taps = 1
            self._init_offset = 0

        self.reset()

    def reset(self) -> None:
        """Reset streaming state so the resampler can process a fresh utterance."""
        self._total_in = 0
        self._m_next = 0
        self._flushed = False
        if self._identity:
            self._buf = np.zeros(0, dtype=np.float32)
            self._buf_offset = 0
        else:
            lead_zeros = max(0, -self._init_offset)
            self._buf = np.zeros(lead_zeros, dtype=np.float32)
            self._buf_offset = self._init_offset

    @property
    def total_input_samples(self) -> int:
        return self._total_in

    @property
    def total_output_samples(self) -> int:
        return self._m_next

    @property
    def pending_output_samples(self) -> int:
        """Number of output samples currently held in the FIR lookahead tail."""
        if self._flushed or self._total_in <= 0:
            return 0
        expected = self._expected_total_out(self._total_in)
        return max(0, expected - self._m_next)

    def _expected_total_out(self, total_in: int) -> int:
        if total_in <= 0:
            return 0
        if self._identity:
            return total_in
        return (total_in * self._up + self._down - 1) // self._down

    def _compute_polyphase_range(self, m_start: int, m_end: int) -> np.ndarray:
        count = m_end - m_start
        if count <= 0:
            return np.zeros(0, dtype=np.float32)
        win_view = np.lib.stride_tricks.sliding_window_view(self._buf, self._taps)
        out = np.empty(count, dtype=np.float32)
        up = self._up
        down = self._down
        half_len = self._half_len
        taps_minus_1 = self._taps - 1
        buf_offset = self._buf_offset
        kernels = self._kernels

        for offset in range(0, count, _BLOCK_OUT_SAMPLES):
            end = min(count, offset + _BLOCK_OUT_SAMPLES)
            ms = np.arange(m_start + offset, m_start + end, dtype=np.int64)
            s = ms * down + half_len
            n_max = s // up
            phases = s - n_max * up
            starts = n_max - taps_minus_1 - buf_offset
            out[offset:end] = np.einsum("ij,ij->i", win_view[starts], kernels[phases])
        return out

    def _compute_direct_range(self, m_start: int, m_end: int) -> np.ndarray:
        count = m_end - m_start
        if count <= 0:
            return np.zeros(0, dtype=np.float32)
        out = np.empty(count, dtype=np.float32)
        half_in = self._direct_half_in
        radius = self._direct_radius
        fc = self._direct_fc
        beta = self._beta
        i0_beta = float(np.i0(beta))
        buf = self._buf
        buf_offset = self._buf_offset
        rel = np.arange(-half_in, half_in + 1, dtype=np.float64)
        step = self.sr_from / self.sr_to
        win_view = np.lib.stride_tricks.sliding_window_view(buf, self._taps)

        for offset in range(0, count, _BLOCK_OUT_SAMPLES):
            end = min(count, offset + _BLOCK_OUT_SAMPLES)
            ms = np.arange(m_start + offset, m_start + end, dtype=np.int64)
            t_in = ms.astype(np.float64) * step
            centers = np.floor(t_in + 0.5).astype(np.int64)
            frac = t_in - centers  # in [-0.5, 0.5]
            dist = frac[:, None] - rel[None, :]  # t_in - n
            u = dist / radius
            inside = np.abs(u) <= 1.0
            kaiser_arg = np.where(inside, beta * np.sqrt(np.maximum(0.0, 1.0 - u * u)), 0.0)
            weights = np.where(
                inside,
                2.0 * fc * np.sinc(2.0 * fc * dist) * (np.i0(kaiser_arg) / i0_beta),
                0.0,
            )
            w_sum = np.sum(weights, axis=1, keepdims=True)
            weights = np.where(w_sum != 0.0, weights / w_sum, weights)
            starts = centers - half_in - buf_offset
            out[offset:end] = np.einsum("ij,ij->i", win_view[starts], weights.astype(np.float32))
        return out

    def _trim_buffer_for_next(self) -> None:
        if self._use_polyphase:
            next_start = ((self._m_next * self._down + self._half_len) // self._up) - (self._taps - 1)
        else:
            next_center = int(math.floor(self._m_next * (self.sr_from / self.sr_to) + 0.5))
            next_start = next_center - self._direct_half_in
        drop = next_start - self._buf_offset
        if drop > 0:
            drop = min(drop, self._buf.size)
            self._buf = self._buf[drop:]
            self._buf_offset += drop

    def push(self, audio: Any) -> np.ndarray:
        """Push the next mono audio chunk and return all newly available output samples."""
        if self._flushed:
            raise RuntimeError("ContinuousResampler has already been flushed; call reset() first")
        chunk = _as_mono_float32(audio)
        if chunk.size == 0:
            return np.zeros(0, dtype=np.float32)

        if self._identity:
            self._total_in += chunk.size
            self._m_next += chunk.size
            return chunk.copy()

        self._buf = np.concatenate((self._buf, chunk))
        self._total_in += chunk.size

        if self._use_polyphase:
            rhs = self._total_in * self._up - 1 - self._half_len
            if rhs < 0:
                return np.zeros(0, dtype=np.float32)
            m_end = (rhs // self._down) + 1
            if m_end <= self._m_next:
                return np.zeros(0, dtype=np.float32)
            out = self._compute_polyphase_range(self._m_next, m_end)
        else:
            # Output m needs index <= floor(t_m + 0.5) + half_in < total_in
            max_center = self._total_in - 1 - self._direct_half_in
            if max_center < 0:
                return np.zeros(0, dtype=np.float32)
            # floor(m * sr_from / sr_to + 0.5) <= max_center
            m_est = int(math.floor(((max_center + 0.5) * self.sr_to) / self.sr_from))
            while m_est >= 0 and int(math.floor(m_est * (self.sr_from / self.sr_to) + 0.5)) > max_center:
                m_est -= 1
            while int(math.floor((m_est + 1) * (self.sr_from / self.sr_to) + 0.5)) <= max_center:
                m_est += 1
            m_end = m_est + 1
            if m_end <= self._m_next:
                return np.zeros(0, dtype=np.float32)
            out = self._compute_direct_range(self._m_next, m_end)

        self._m_next = m_end
        self._trim_buffer_for_next()
        return out

    def flush(self) -> np.ndarray:
        """Flush the FIR lookahead tail at end of stream (idempotent)."""
        if self._flushed:
            return np.zeros(0, dtype=np.float32)
        self._flushed = True
        if self._identity or self._total_in <= 0:
            self._buf = np.zeros(0, dtype=np.float32)
            return np.zeros(0, dtype=np.float32)

        m_total = self._expected_total_out(self._total_in)
        if self._m_next >= m_total:
            self._buf = np.zeros(0, dtype=np.float32)
            return np.zeros(0, dtype=np.float32)

        if self._use_polyphase:
            last_needed = ((m_total - 1) * self._down + self._half_len) // self._up
            pad_right = max(0, last_needed - (self._buf_offset + self._buf.size - 1))
            if pad_right > 0:
                self._buf = np.concatenate((self._buf, np.zeros(pad_right, dtype=np.float32)))
            out = self._compute_polyphase_range(self._m_next, m_total)
        else:
            last_center = int(math.floor((m_total - 1) * (self.sr_from / self.sr_to) + 0.5))
            last_needed = last_center + self._direct_half_in
            pad_right = max(0, last_needed - (self._buf_offset + self._buf.size - 1))
            if pad_right > 0:
                self._buf = np.concatenate((self._buf, np.zeros(pad_right, dtype=np.float32)))
            out = self._compute_direct_range(self._m_next, m_total)

        self._m_next = m_total
        self._buf = np.zeros(0, dtype=np.float32)
        return out


def resample_audio(audio: Any, sr_from: int, sr_to: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """One-shot anti-aliasing resampling of mono PCM audio from `sr_from` to `sr_to`."""
    resampler = ContinuousResampler(sr_from, sr_to)
    head = resampler.push(audio)
    tail = resampler.flush()
    if head.size == 0:
        return tail
    if tail.size == 0:
        return head
    return np.concatenate((head, tail))


def resample_to_16k(audio: Any, sample_rate: int) -> np.ndarray:
    """One-shot anti-aliasing resampling of mono PCM audio to 16 kHz float32."""
    return resample_audio(audio, sample_rate, TARGET_SAMPLE_RATE)


@dataclass(frozen=True)
class LoudnessNormalizationResult:
    """Structured outcome of gentle broadcast-style speech loudness normalization."""

    audio: np.ndarray
    applied: bool
    gain_db: float
    rms_before: float
    rms_after: float
    peak_limited: bool
    reason: str


def _db_to_linear(db: float) -> float:
    return float(10.0 ** (float(db) / 20.0))


def _measure_active_speech_rms(
    audio: np.ndarray,
    *,
    sample_rate: int,
    silence_floor_rms: float,
) -> tuple[float, float]:
    """Return `(active_rms, overall_rms)` using EBU R128-style two-stage gated frame loudness."""
    if audio.size == 0:
        return 0.0, 0.0

    raw64 = audio.astype(np.float64, copy=False)
    x64 = raw64 - float(np.mean(raw64))
    overall_rms = float(np.sqrt(np.mean(x64 * x64)))

    frame_len = max(1, int(round(sample_rate * _LOUDNESS_FRAME_SEC)))
    hop_len = max(1, int(round(sample_rate * _LOUDNESS_HOP_SEC)))

    if x64.size < frame_len:
        frame_energies = np.array([float(np.mean(x64 * x64))], dtype=np.float64)
    else:
        windows = np.lib.stride_tricks.sliding_window_view(x64, frame_len)[::hop_len]
        frame_energies = np.mean(windows * windows, axis=1)
        # Include trailing remainder if the last hop missed a meaningful tail.
        last_end = (windows.shape[0] - 1) * hop_len + frame_len
        if x64.size - last_end >= hop_len // 2:
            tail = x64[-frame_len:]
            frame_energies = np.append(frame_energies, float(np.mean(tail * tail)))

    floor_energy = silence_floor_rms * silence_floor_rms
    above_abs = frame_energies[frame_energies >= floor_energy]
    if above_abs.size == 0:
        return overall_rms, overall_rms

    stage1_energy = float(np.mean(above_abs))
    rel_scale = _db_to_linear(_RELATIVE_GATE_DB) ** 2
    rel_gate_energy = max(floor_energy, stage1_energy * rel_scale)
    active_frames = above_abs[above_abs >= rel_gate_energy]
    if active_frames.size == 0:
        active_rms = float(math.sqrt(stage1_energy))
    else:
        active_rms = float(math.sqrt(float(np.mean(active_frames))))
    return active_rms, overall_rms


def _apply_soft_peak_limiter(audio: np.ndarray, ceiling: float) -> tuple[np.ndarray, bool]:
    """Apply a C2-smooth soft-knee tanh peak limiter strictly bounding output within ±ceiling."""
    if audio.size == 0:
        return audio, False
    knee = ceiling * _LIMITER_KNEE_RATIO
    headroom = ceiling - knee
    peak = float(np.max(np.abs(audio)))
    if peak <= knee or headroom <= 0.0:
        return audio, False

    x64 = audio.astype(np.float64, copy=False)
    mag = np.abs(x64)
    excess = np.maximum(0.0, mag - knee)
    limited_mag = np.where(
        mag > knee,
        knee + headroom * np.tanh(excess / headroom),
        mag,
    )
    limited = np.copysign(limited_mag, x64).astype(np.float32)
    # Guard float32 rounding at the extreme asymptote so peak <= ceiling strictly holds.
    np.clip(limited, -ceiling, ceiling, out=limited)
    return limited, True


def normalize_speech_loudness(
    audio: Any,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    target_dbfs: float = DEFAULT_TARGET_DBFS,
    silence_floor_dbfs: float = DEFAULT_SILENCE_FLOOR_DBFS,
    max_gain_db: float = DEFAULT_MAX_GAIN_DB,
    peak_ceiling: float = DEFAULT_PEAK_CEILING,
    min_boost_db: float = DEFAULT_MIN_BOOST_DB,
) -> LoudnessNormalizationResult:
    """Gently boost quiet far-field speech toward an ASR-healthy loudness without denoising.

    Safety valves:
    1. Silence floor (`silence_floor_dbfs`): near-silent or ambient-noise-only audio is never boosted.
    2. Max gain cap (`max_gain_db`) + smooth soft-knee peak limiter (`peak_ceiling` <= 0.89):
       prevents over-amplification and guarantees output never clips above ±1.0.
    Already-clear near-field speech is returned untouched to preserve original speech quality.
    """
    if int(sample_rate) <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if peak_ceiling <= 0.0 or peak_ceiling > 1.0:
        raise ValueError(f"peak_ceiling must be in (0, 1], got {peak_ceiling}")

    arr = _as_mono_float32(audio)
    if arr.size == 0:
        return LoudnessNormalizationResult(
            audio=arr,
            applied=False,
            gain_db=0.0,
            rms_before=0.0,
            rms_after=0.0,
            peak_limited=False,
            reason="empty",
        )

    silence_floor_rms = _db_to_linear(silence_floor_dbfs)
    target_rms = _db_to_linear(target_dbfs)

    active_rms, _ = _measure_active_speech_rms(
        arr,
        sample_rate=int(sample_rate),
        silence_floor_rms=silence_floor_rms,
    )

    if not math.isfinite(active_rms) or active_rms < silence_floor_rms:
        safe_rms = active_rms if math.isfinite(active_rms) else 0.0
        return LoudnessNormalizationResult(
            audio=arr,
            applied=False,
            gain_db=0.0,
            rms_before=safe_rms,
            rms_after=safe_rms,
            peak_limited=False,
            reason="below_silence_floor",
        )

    needed_gain_db = 20.0 * math.log10(target_rms / active_rms)
    if needed_gain_db < min_boost_db:
        return LoudnessNormalizationResult(
            audio=arr,
            applied=False,
            gain_db=0.0,
            rms_before=active_rms,
            rms_after=active_rms,
            peak_limited=False,
            reason="already_loud_enough",
        )

    capped = needed_gain_db > max_gain_db
    gain_db = min(needed_gain_db, max_gain_db)
    linear_gain = _db_to_linear(gain_db)
    boosted = (arr.astype(np.float64) * linear_gain).astype(np.float32)
    out_audio, peak_limited = _apply_soft_peak_limiter(boosted, float(peak_ceiling))

    rms_after, _ = _measure_active_speech_rms(
        out_audio,
        sample_rate=int(sample_rate),
        silence_floor_rms=silence_floor_rms,
    )
    reason = "boosted_gain_capped" if capped else "boosted"
    return LoudnessNormalizationResult(
        audio=out_audio,
        applied=True,
        gain_db=float(gain_db),
        rms_before=active_rms,
        rms_after=rms_after,
        peak_limited=peak_limited,
        reason=reason,
    )


@dataclass(frozen=True)
class PreparedAudio:
    """Batch-ready mono audio resampled to `sample_rate` with optional loudness normalization."""

    audio: np.ndarray
    sample_rate: int
    loudness: LoudnessNormalizationResult | None = None


def prepare_batch_audio(
    audio: Any,
    sample_rate: int,
    *,
    target_sr: int = TARGET_SAMPLE_RATE,
    normalize_loudness: bool = True,
) -> PreparedAudio:
    """Anti-alias resample audio to `target_sr` and optionally apply gentle speech loudness boost."""
    resampled = resample_audio(audio, int(sample_rate), int(target_sr))
    if not normalize_loudness:
        return PreparedAudio(audio=resampled, sample_rate=int(target_sr), loudness=None)
    norm = normalize_speech_loudness(resampled, sample_rate=int(target_sr))
    return PreparedAudio(audio=norm.audio, sample_rate=int(target_sr), loudness=norm)


