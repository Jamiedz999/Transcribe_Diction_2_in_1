"""Unit and integration tests for dictation/vad_guard.py (GitHub Issue #26)."""
from __future__ import annotations

import contextlib
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

import numpy as np

from core.asr_server import ASRJobCoordinator, PRIORITY_DICTATION
from core.vad_transcribe import VadUnavailableError
from dictation.streaming import StreamingDictationSession, StreamingFinalizeResult, StreamingRuntime
from dictation.vad_guard import (
    BoostResult,
    DictationVadGuard,
    GuardedTranscriptionResult,
    HallucinationCheckResult,
    HotwordDumpResult,
    NO_SPEECH_HUD_HINT,
    VadAnalysisResult,
    VadGuardConfig,
    VocalPeriodicityResult,
    analyze_vocal_periodicity,
    boost_soft_speech,
    check_hallucination,
    count_speech_units,
    detect_hotword_dump,
)


def _make_voiced_speech(duration_sec: float, f0_hz: float = 160.0, *, sr: int = 16000, rms: float = 0.10) -> np.ndarray:
    """Synthesize a speech-like modulated harmonic vocal waveform with pitch in 80-400 Hz."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / sr
    f0 = f0_hz * (1.0 + 0.08 * np.sin(2.0 * np.pi * 2.5 * t))
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    wave = np.zeros(n, dtype=np.float64)
    for k in range(1, 10):
        wave += (1.0 / k) * np.sin(k * phase)
    # Syllabic amplitude envelope (~4 Hz modulation, realistic speech cadence)
    env = np.clip(0.55 + 0.45 * np.sin(2.0 * np.pi * 4.0 * t), 0.15, 1.0)
    wave *= env
    cur_rms = float(np.sqrt(np.mean(wave**2))) or 1.0
    return (wave / cur_rms * rms).astype(np.float32)


def _make_fan_rumble(duration_sec: float, *, sr: int = 16000, rms: float = 0.06, seed: int = 7) -> np.ndarray:
    """Synthesize broadband aerodynamic AC/fan noise + 60 Hz hum without 80-400 Hz vocal periodicity."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * sr))
    white = rng.normal(0.0, 1.0, n)
    # Low-pass moving average for fan rumble + slight 60 Hz hum
    rumble = np.convolve(white, np.ones(32) / 32.0, mode="same")
    t = np.arange(n, dtype=np.float64) / sr
    hum60 = 0.25 * np.sin(2.0 * np.pi * 60.0 * t)
    sig = rumble + 0.35 * white + hum60
    cur_rms = float(np.sqrt(np.mean(sig**2))) or 1.0
    return (sig / cur_rms * rms).astype(np.float32)


def _make_keyboard_clicks(duration_sec: float, *, sr: int = 16000, seed: int = 11) -> np.ndarray:
    """Synthesize sharp short keyboard-click impulses on quiet room floor."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * sr))
    sig = rng.normal(0.0, 0.001, n)
    click_len = int(round(0.015 * sr))
    t = np.arange(click_len, dtype=np.float64) / sr
    for offset_sec in (0.2, 0.55, 0.9, 1.25):
        idx = int(round(offset_sec * sr))
        if idx + click_len <= n:
            sig[idx : idx + click_len] += 0.35 * np.exp(-t / 0.0025) * rng.normal(0.0, 1.0, click_len)
    return sig.astype(np.float32)


class TestBoostSoftSpeech(unittest.TestCase):
    def test_boosts_quiet_speech_toward_target_with_gain_cap_and_limiter(self) -> None:
        sr = 16000
        t = np.arange(sr * 2, dtype=np.float32) / sr
        # 1.0s silence + 1.0s very quiet speech-like harmonic wave (~ -50 dBFS active RMS)
        wave = np.zeros(sr * 2, dtype=np.float32)
        seg = np.sin(2.0 * np.pi * 180.0 * t[:sr]) + 0.5 * np.sin(2.0 * np.pi * 360.0 * t[:sr])
        seg = seg / np.sqrt(np.mean(seg**2)) * 0.0032  # ~ -50 dBFS
        wave[sr:] = seg.astype(np.float32)

        res = boost_soft_speech(
            wave,
            sample_rate=sr,
            target_rms_dbfs=-20.0,
            silence_floor_dbfs=-68.0,
            max_gain_db=28.0,
            peak_limit=0.95,
        )

        self.assertIsInstance(res, BoostResult)
        self.assertTrue(res.applied)
        self.assertGreater(res.gain_db, 20.0)
        self.assertLessEqual(res.gain_db, 28.0 + 1e-6)
        boosted_active_rms = float(np.sqrt(np.mean(res.audio[sr:] ** 2)))
        self.assertGreater(boosted_active_rms, 0.05)
        self.assertLessEqual(float(np.max(np.abs(res.audio))), 0.95 + 1e-6)

    def test_does_not_amplify_silence_below_floor(self) -> None:
        sr = 16000
        silence = np.full(sr, 1e-5, dtype=np.float32)  # -100 dBFS, far below floor

        res = boost_soft_speech(silence, sample_rate=sr)

        self.assertFalse(res.applied)
        self.assertEqual(res.gain_db, 0.0)
        np.testing.assert_allclose(res.audio, silence)

    def test_leaves_normal_loudness_speech_untouched(self) -> None:
        sr = 16000
        t = np.arange(sr, dtype=np.float32) / sr
        normal = (np.sin(2.0 * np.pi * 200.0 * t) * 0.20).astype(np.float32)  # ~ -17 dBFS

        res = boost_soft_speech(normal, sample_rate=sr, target_rms_dbfs=-20.0)

        self.assertFalse(res.applied)
        self.assertEqual(res.gain_db, 0.0)
        np.testing.assert_allclose(res.audio, normal)

    def test_soft_limiter_prevents_clipping_on_transient_spike(self) -> None:
        sr = 16000
        t = np.arange(sr, dtype=np.float32) / sr
        quiet = (np.sin(2.0 * np.pi * 160.0 * t) * 0.01).astype(np.float32)
        quiet[sr // 2] = 0.25  # sharp spike that would exceed 1.0 after +20 dB gain

        res = boost_soft_speech(quiet, sample_rate=sr, target_rms_dbfs=-20.0, peak_limit=0.95)

        self.assertTrue(res.applied)
        self.assertLessEqual(float(np.max(np.abs(res.audio))), 0.95 + 1e-6)
        self.assertGreater(float(np.max(np.abs(res.audio))), 0.85)


class TestHallucinationGuard(unittest.TestCase):
    def test_count_speech_units_handles_chinese_english_and_mixed_text(self) -> None:
        self.assertEqual(count_speech_units("今天天气真不错！"), 7)
        self.assertEqual(count_speech_units("Hello world, don't forget v2!"), 5)
        # 8 CJK chars + 2 EN words ("Kubernetes", "pod") = 10
        self.assertEqual(count_speech_units("帮我查一下 Kubernetes 的 pod 状态"), 10)
        self.assertEqual(count_speech_units("   ，。！？  "), 0)

    def test_vocal_periodicity_distinguishes_human_f0_from_noise_hum_and_clicks(self) -> None:
        male = _make_voiced_speech(1.5, f0_hz=125.0)
        female = _make_voiced_speech(1.5, f0_hz=260.0)
        white = np.random.default_rng(1).normal(0.0, 0.08, 16000 * 2).astype(np.float32)
        fan = _make_fan_rumble(1.5)
        clicks = _make_keyboard_clicks(1.5)

        res_male = analyze_vocal_periodicity(male)
        res_female = analyze_vocal_periodicity(female)
        res_white = analyze_vocal_periodicity(white)
        res_fan = analyze_vocal_periodicity(fan)
        res_clicks = analyze_vocal_periodicity(clicks)

        self.assertIsInstance(res_male, VocalPeriodicityResult)
        self.assertTrue(res_male.has_vocal_periodicity)
        self.assertIsNotNone(res_male.median_f0_hz)
        self.assertAlmostEqual(res_male.median_f0_hz, 125.0, delta=25.0)

        self.assertTrue(res_female.has_vocal_periodicity)
        self.assertIsNotNone(res_female.median_f0_hz)
        self.assertAlmostEqual(res_female.median_f0_hz, 260.0, delta=35.0)

        self.assertFalse(res_white.has_vocal_periodicity)
        self.assertFalse(res_fan.has_vocal_periodicity)
        self.assertFalse(res_clicks.has_vocal_periodicity)

    def test_intercepts_impossible_speech_rate_without_vocal_periodicity(self) -> None:
        fan = _make_fan_rumble(1.5)
        # 16 CJK chars over 0.4s effective speech => 40 chars/s (> 15/s) + no F0
        hallucinated = "谢谢大家观看本期视频记得点赞订阅评论"

        res = check_hallucination(
            hallucinated,
            audio_16k=fan,
            effective_speech_sec=0.4,
            clip_duration_sec=1.5,
        )

        self.assertIsInstance(res, HallucinationCheckResult)
        self.assertTrue(res.is_hallucination)
        self.assertGreater(res.rate_per_sec, 15.0)
        self.assertIsNotNone(res.periodicity)
        self.assertFalse(res.periodicity.has_vocal_periodicity)
        self.assertTrue(bool(res.reason))

    def test_allows_fast_real_speech_with_valid_vocal_periodicity(self) -> None:
        fast_voice = _make_voiced_speech(1.2, f0_hz=185.0)
        # 16 chars in 0.9s => 17.8 chars/s (> 15/s), BUT genuine 185 Hz vocal F0 is present
        fast_text = "请帮我把今天会议纪要里的待办事项整理出来"

        res = check_hallucination(
            fast_text,
            audio_16k=fast_voice,
            effective_speech_sec=0.9,
            clip_duration_sec=1.2,
        )

        self.assertFalse(res.is_hallucination)
        self.assertIsNotNone(res.periodicity)
        self.assertTrue(res.periodicity.has_vocal_periodicity)

    def test_respects_min_units_max_duration_and_rate_thresholds(self) -> None:
        fan = _make_fan_rumble(2.0)
        # < 8 units (only 6 units) -> never triggers even at 30 units/s
        short_res = check_hallucination("你好世界欢迎", audio_16k=fan, effective_speech_sec=0.2, clip_duration_sec=2.0)
        self.assertFalse(short_res.is_hallucination)

        # > 30s clip -> out of hallucination guard window
        long_clip_res = check_hallucination(
            "谢谢大家观看本期视频记得点赞订阅评论",
            audio_16k=fan,
            effective_speech_sec=0.5,
            clip_duration_sec=35.0,
        )
        self.assertFalse(long_clip_res.is_hallucination)

        # Rate <= 15 units/s (12 units / 1.0s = 12/s) -> passes without triggering
        normal_rate_res = check_hallucination(
            "今天下午两点开会讨论新方案",
            audio_16k=fan,
            effective_speech_sec=1.0,
            clip_duration_sec=2.0,
        )
        self.assertFalse(normal_rate_res.is_hallucination)


class TestHotwordDumpDetector(unittest.TestCase):
    def test_detects_sequential_english_and_punctuated_hotword_dump(self) -> None:
        hotwords = ["Qwen3-ASR", "PyTorch", "Kubernetes", "Silero", "FastAPI", "Anthropic"]
        res1 = detect_hotword_dump("Qwen3-ASR PyTorch Kubernetes Silero", hotwords)
        self.assertIsInstance(res1, HotwordDumpResult)
        self.assertTrue(res1.is_dump)
        self.assertEqual(res1.matched_hotwords, ("Qwen3-ASR", "PyTorch", "Kubernetes", "Silero"))

        res2 = detect_hotword_dump("嗯，pytorch、kubernetes，silero，fastapi", hotwords)
        self.assertTrue(res2.is_dump)
        self.assertEqual(len(res2.matched_hotwords), 4)

    def test_detects_chinese_concatenated_hotword_dump_and_middle_slice_with_skip(self) -> None:
        zh_hotwords = ["千问", "通义", "声纹", "端点检测", "忠实润色", "热词表"]
        res_zh = detect_hotword_dump("千问通义声纹端点检测", zh_hotwords)
        self.assertTrue(res_zh.is_dump)
        self.assertEqual(res_zh.matched_hotwords, ("千问", "通义", "声纹", "端点检测"))

        # Middle slice skipping one entry ("忠实润色" skipped: indices 2, 3, 5)
        res_skip = detect_hotword_dump("声纹，端点检测，热词表", zh_hotwords)
        self.assertTrue(res_skip.is_dump)
        self.assertEqual(res_skip.matched_indices, (2, 3, 5))

    def test_handles_special_regex_chars_and_ascii_word_boundaries(self) -> None:
        hotwords = ["AI", "Go", "C++", "Node.js", "Qwen3-ASR"]
        # "AI" inside "wait"/"email", "Go" inside "Google" must NOT match
        normal = detect_hotword_dump("Please wait and send an email to Google today", hotwords)
        self.assertFalse(normal.is_dump)

        # Special regex characters in hotwords must still trigger cleanly when dumped in order
        dumped = detect_hotword_dump("C++ Node.js Qwen3-ASR", hotwords)
        self.assertTrue(dumped.is_dump)
        self.assertEqual(dumped.matched_hotwords, ("C++", "Node.js", "Qwen3-ASR"))

    def test_does_not_false_trigger_on_normal_sentences_using_hotwords(self) -> None:
        hotwords = ["Qwen3-ASR", "PyTorch", "Kubernetes", "Silero", "FastAPI"]
        # Only 2 hotwords mentioned
        res_two = detect_hotword_dump("PyTorch 和 Kubernetes", hotwords)
        self.assertFalse(res_two.is_dump)

        # 3 hotwords in order, but embedded naturally inside substantive spoken sentence
        res_sentence = detect_hotword_dump(
            "我想把 PyTorch 的推理服务部署到 Kubernetes 集群里，顺便加上 Silero 来做前置语音过滤。",
            hotwords,
        )
        self.assertFalse(res_sentence.is_dump)

        # Out-of-order natural mention
        res_reverse = detect_hotword_dump("FastAPI Silero Kubernetes PyTorch", hotwords)
        self.assertFalse(res_reverse.is_dump)

        # Empty / short hotwords list
        self.assertFalse(detect_hotword_dump("PyTorch Kubernetes", ["PyTorch", "Kubernetes"]).is_dump)
        self.assertFalse(detect_hotword_dump("", hotwords).is_dump)


class _EnergyFakeVad:
    """Deterministic fake Silero VAD returning high prob when frame RMS exceeds threshold."""

    def __init__(self, rms_threshold: float = 0.02) -> None:
        self.rms_threshold = rms_threshold
        self.calls: int = 0

    def predict_probabilities(self, waveform: np.ndarray, *, sample_rate: int = 16000) -> list[float]:
        self.calls += 1
        arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
        probs: list[float] = []
        win = 512
        for off in range(0, len(arr), win):
            chunk = arr[off : off + win]
            rms = float(np.sqrt(np.mean(chunk**2))) if chunk.size else 0.0
            probs.append(0.92 if rms >= self.rms_threshold else 0.02)
        return probs


class TestDictationVadGuardAnalyze(unittest.TestCase):
    def test_trims_head_and_tail_with_450ms_pad_and_preserves_internal_pause(self) -> None:
        sr = 48000
        # 6.0s recording @ 48 kHz:
        # [0.0, 1.8) silence, [1.8, 2.8) speech1, [2.8, 3.6) internal pause, [3.6, 4.4) speech2, [4.4, 6.0) silence
        audio = np.zeros(sr * 6, dtype=np.float32)
        audio[int(1.8 * sr) : int(2.8 * sr)] = _make_voiced_speech(1.0, f0_hz=150.0, sr=sr, rms=0.12)
        audio[int(3.6 * sr) : int(4.4 * sr)] = _make_voiced_speech(0.8, f0_hz=180.0, sr=sr, rms=0.12)

        fake_vad = _EnergyFakeVad(rms_threshold=0.02)
        guard = DictationVadGuard(vad_factory=lambda: fake_vad)
        res = guard.analyze_audio(audio, sr)

        self.assertIsInstance(res, VadAnalysisResult)
        self.assertTrue(res.has_speech)
        self.assertFalse(res.boost_rescued)
        self.assertFalse(res.degraded)
        self.assertEqual(res.trimmed_sr, sr)
        # Expected trim bounds: 1.8 - 0.45 = 1.35s, 4.4 + 0.45 = 4.85s
        self.assertAlmostEqual(res.trim_start_sec, 1.35, delta=0.08)
        self.assertAlmostEqual(res.trim_end_sec, 4.85, delta=0.08)
        trimmed_dur = len(res.trimmed_audio) / float(res.trimmed_sr)
        self.assertAlmostEqual(trimmed_dur, 3.50, delta=0.12)
        # Internal 0.8s pause [2.8, 3.6] lies at [1.45, 2.25] inside trimmed audio and stays silent (preserved)
        pause_slice = res.trimmed_audio[int(1.55 * sr) : int(2.15 * sr)]
        self.assertLess(float(np.max(np.abs(pause_slice))), 1e-4)
        # Effective speech duration sums raw unpadded spans (~1.0 + 0.8 = 1.8s), NOT padded 3.5s
        self.assertAlmostEqual(res.effective_speech_sec, 1.80, delta=0.15)
        self.assertEqual(fake_vad.calls, 1)

    def test_soft_speech_boost_rescues_quiet_speech_and_skips_ultra_short_clips(self) -> None:
        sr = 16000
        # 2.5s recording with quiet speech (-46 dBFS, RMS=0.005) at [0.8, 1.8)
        quiet_clip = np.zeros(int(2.5 * sr), dtype=np.float32)
        quiet_clip[int(0.8 * sr) : int(1.8 * sr)] = _make_voiced_speech(1.0, f0_hz=190.0, sr=sr, rms=0.005)

        fake_vad = _EnergyFakeVad(rms_threshold=0.03)
        guard = DictationVadGuard(vad_factory=lambda: fake_vad)
        res = guard.analyze_audio(quiet_clip, sr)

        self.assertTrue(res.has_speech)
        self.assertTrue(res.boost_rescued)
        self.assertGreater(res.boost_gain_db, 10.0)
        self.assertEqual(fake_vad.calls, 2)
        # Trimmed audio returned for batch ASR must carry the boosted signal
        self.assertGreater(float(np.max(np.abs(res.trimmed_audio))), 0.05)

        # Ultra-short clip (0.35s < 0.5s) skips boost re-check
        short_clip = _make_voiced_speech(0.35, f0_hz=190.0, sr=sr, rms=0.005)
        fake_vad2 = _EnergyFakeVad(rms_threshold=0.03)
        guard2 = DictationVadGuard(vad_factory=lambda: fake_vad2)
        res_short = guard2.analyze_audio(short_clip, sr)

        self.assertFalse(res_short.has_speech)
        self.assertFalse(res_short.boost_rescued)
        self.assertEqual(fake_vad2.calls, 1)

    def test_supports_custom_normalizer_injection_and_caches_vad_instance(self) -> None:
        sr = 16000
        quiet_clip = np.zeros(int(2.0 * sr), dtype=np.float32)
        quiet_clip[int(0.5 * sr) : int(1.5 * sr)] = _make_voiced_speech(1.0, f0_hz=170.0, sr=sr, rms=0.004)

        factory_calls = 0
        fake_vad = _EnergyFakeVad(rms_threshold=0.03)

        def factory() -> _EnergyFakeVad:
            nonlocal factory_calls
            factory_calls += 1
            return fake_vad

        norm_calls = 0

        def custom_normalizer(audio: np.ndarray) -> np.ndarray:
            nonlocal norm_calls
            norm_calls += 1
            return np.clip(audio * 20.0, -0.95, 0.95).astype(np.float32)

        guard = DictationVadGuard(vad_factory=factory, normalizer=custom_normalizer)
        res1 = guard.analyze_audio(quiet_clip, sr)
        res2 = guard.analyze_audio(quiet_clip, sr)

        self.assertTrue(res1.has_speech)
        self.assertTrue(res1.boost_rescued)
        self.assertTrue(res2.has_speech)
        self.assertEqual(factory_calls, 1)  # SileroOnnxVad cached across utterances
        self.assertEqual(norm_calls, 2)

    def test_degrades_gracefully_on_vad_unavailable_or_runtime_error(self) -> None:
        sr = 16000
        audio = _make_voiced_speech(1.5, f0_hz=160.0, sr=sr, rms=0.10)

        # Case 1: VadUnavailableError on init
        def broken_factory():
            raise VadUnavailableError("onnxruntime missing")

        guard1 = DictationVadGuard(vad_factory=broken_factory)
        with self.assertLogs("qwen-dictation", level="WARNING") as cm1:
            res1 = guard1.analyze_audio(audio, sr)
        self.assertTrue(res1.has_speech)
        self.assertTrue(res1.degraded)
        self.assertIn("onnxruntime missing", res1.degraded_reason or "")
        np.testing.assert_allclose(res1.trimmed_audio, audio)
        self.assertTrue(any("降级" in line or "不可用" in line for line in cm1.output))

        # Case 2: Unexpected runtime exception during inference
        class _ExplodingVad:
            def predict_probabilities(self, waveform, *, sample_rate=16000):
                raise RuntimeError("corrupt onnx tensor")

        guard2 = DictationVadGuard(vad_factory=lambda: _ExplodingVad())
        with self.assertLogs("qwen-dictation", level="WARNING") as cm2:
            res2 = guard2.analyze_audio(audio, sr)
        self.assertTrue(res2.has_speech)
        self.assertTrue(res2.degraded)
        self.assertIn("corrupt onnx tensor", res2.degraded_reason or "")
        np.testing.assert_allclose(res2.trimmed_audio, audio)
        self.assertTrue(any("异常" in line or "降级" in line for line in cm2.output))

    def test_real_silero_vad_rejects_noise_clicks_and_rescues_soft_speech(self) -> None:
        """Smoke-check real cached SileroOnnxVad when onnxruntime + weights exist locally."""
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime not installed")
        model_file = Path.home() / ".cache" / "qwen-dictation" / "silero_vad.onnx"
        if not model_file.is_file():
            self.skipTest("silero_vad.onnx not cached locally")

        sr = 16000
        guard = DictationVadGuard()

        # Fan/AC rumble and keyboard clicks must be intercepted (even after boost re-check)
        res_fan = guard.analyze_audio(_make_fan_rumble(2.0, sr=sr, rms=0.05), sr)
        self.assertFalse(res_fan.has_speech)
        self.assertFalse(res_fan.degraded)

        res_clicks = guard.analyze_audio(_make_keyboard_clicks(2.0, sr=sr), sr)
        self.assertFalse(res_clicks.has_speech)

        # Quiet far-field speech (-36 dBFS, above -54 dBFS silence floor) missed by un-boosted Silero gets rescued
        quiet_far_field = _make_voiced_speech(2.0, f0_hz=280.0, sr=sr, rms=0.0158)
        res_soft = guard.analyze_audio(quiet_far_field, sr)
        self.assertTrue(res_soft.has_speech)
        self.assertTrue(res_soft.boost_rescued)
        self.assertLessEqual(res_soft.boost_gain_db, 20.0 + 1e-6)
        self.assertLessEqual(float(np.max(np.abs(res_soft.trimmed_audio))), 0.89 + 1e-6)

        # Ultra-faint audio below -54 dBFS silence floor (-60 dBFS) must NOT be boosted even by soft-speech retry
        below_floor = _make_voiced_speech(2.0, f0_hz=150.0, sr=sr, rms=0.0009)
        res_below = guard.analyze_audio(below_floor, sr)
        self.assertFalse(res_below.has_speech)
        self.assertFalse(res_below.boost_rescued)

    def test_post_boost_zero_vad_checks_f0_and_intercepts_fan_noise_and_clicks_with_log(self) -> None:
        sr = 16000
        # VAD misses even after boost (e.g. threshold 0.99); fan noise & clicks are above -54 dBFS
        for label, noise in (
            ("quiet_fan_rumble", _make_fan_rumble(2.0, sr=sr, rms=0.012)),
            ("loud_fan_rumble", _make_fan_rumble(2.0, sr=sr, rms=0.12)),
            ("keyboard_clicks", _make_keyboard_clicks(2.0, sr=sr)),
        ):
            with self.subTest(case=label):
                fake_vad = _EnergyFakeVad(rms_threshold=0.99)
                guard = DictationVadGuard(vad_factory=lambda fv=fake_vad: fv)
                with self.assertLogs("qwen-dictation", level="INFO") as cm:
                    res = guard.analyze_audio(noise, sr)

                self.assertFalse(res.has_speech)
                self.assertFalse(res.f0_rescued)
                self.assertIsNotNone(res.periodicity)
                assert res.periodicity is not None
                self.assertFalse(res.periodicity.has_vocal_periodicity)
                logs = "\n".join(cm.output)
                self.assertIn("80–400 Hz", logs)
                self.assertIn("voiced=", logs)

                # End-to-end transcribe_with_guards aborts streaming, skips ASR, and returns NO_SPEECH_HUD_HINT.
                session = _FakeStreamingSession("噪音产生的幻觉")
                batch_called = False

                def _batch(_a, _sr, _ctx):
                    nonlocal batch_called
                    batch_called = True
                    return "should not run"

                g_res = guard.transcribe_with_guards(
                    noise,
                    sr,
                    batch_transcribe=_batch,
                    streaming_session=session,
                )
                self.assertTrue(g_res.intercepted)
                self.assertEqual(g_res.intercept_reason, "no_speech")
                self.assertEqual(g_res.hud_hint, NO_SPEECH_HUD_HINT)
                self.assertTrue(session.aborted)
                self.assertFalse(batch_called)

    def test_post_boost_zero_vad_rescues_real_voiced_150hz_speech_via_f0_and_keeps_post_asr_guards(self) -> None:
        sr = 16000
        # Quiet far-field 150 Hz voiced speech (-36 dBFS, above -54 dBFS) missed by VAD even after boost
        voiced_quiet = _make_voiced_speech(2.0, f0_hz=150.0, sr=sr, rms=0.0158)
        fake_vad = _EnergyFakeVad(rms_threshold=0.99)
        norm_calls = 0

        from dictation.audio_prep import normalize_speech_loudness

        def _counting_norm(audio: np.ndarray, *, sample_rate: int = 16000):
            nonlocal norm_calls
            norm_calls += 1
            return normalize_speech_loudness(audio, sample_rate=sample_rate)

        guard = DictationVadGuard(vad_factory=lambda: fake_vad, normalizer=_counting_norm)
        with self.assertLogs("qwen-dictation", level="INFO") as cm:
            res = guard.analyze_audio(voiced_quiet, sr)

        self.assertTrue(res.has_speech)
        self.assertTrue(res.f0_rescued)
        self.assertTrue(res.boost_rescued)
        self.assertTrue(res.normalized_in_vad)
        self.assertIsNotNone(res.periodicity)
        assert res.periodicity is not None
        self.assertTrue(res.periodicity.has_vocal_periodicity)
        self.assertAlmostEqual(res.periodicity.median_f0_hz or 0.0, 150.0, delta=25.0)
        self.assertLessEqual(float(np.max(np.abs(res.trimmed_audio))), 0.89 + 1e-6)
        self.assertGreater(float(np.sqrt(np.mean(res.trimmed_audio**2))), 0.06)
        self.assertTrue(any("80–400 Hz" in line and "救回" in line for line in cm.output), cm.output)

        # Through transcribe_with_guards: aborts streaming, proceeds to batch ASR with boosted audio
        # (normalized strictly ONCE), AND post-ASR hotword-dump circuit breaker still applies!
        norm_calls = 0
        session = _FakeStreamingSession("")
        hotwords = ["Qwen3-ASR", "PyTorch", "Kubernetes", "Silero"]
        seen_batch: list[tuple[np.ndarray, int, str]] = []

        def _batch_fn(audio, audio_sr, ctx):
            seen_batch.append((audio.copy(), audio_sr, ctx))
            if ctx:
                return "Qwen3-ASR PyTorch Kubernetes Silero"
            return "被基频检验救回的真实轻声语音"

        g_res = guard.transcribe_with_guards(
            voiced_quiet,
            sr,
            batch_transcribe=_batch_fn,
            hotwords=hotwords,
            context_str=" ".join(hotwords),
            streaming_session=session,
        )
        self.assertFalse(g_res.intercepted)
        self.assertTrue(g_res.vad_analysis.f0_rescued)
        self.assertTrue(g_res.used_batch_fallback)
        self.assertTrue(g_res.hotword_dump_retried)
        self.assertTrue(session.aborted)
        self.assertEqual(norm_calls, 1, "F0-rescued boosted audio must not be double-normalized")
        self.assertEqual(len(seen_batch), 2)
        self.assertEqual(seen_batch[1][2], "")
        self.assertEqual(g_res.raw_text, "被基频检验救回的真实轻声语音")

        # Also verify loud (-18 dBFS) voiced 150 Hz speech missed by VAD is rescued via F0 without altering gain.
        voiced_loud = _make_voiced_speech(1.5, f0_hz=150.0, sr=sr, rms=0.12)
        norm_calls = 0
        res_loud = guard.analyze_audio(voiced_loud, sr)
        self.assertTrue(res_loud.has_speech)
        self.assertTrue(res_loud.f0_rescued)
        self.assertFalse(res_loud.boost_rescued)
        self.assertTrue(res_loud.normalized_in_vad)
        np.testing.assert_array_equal(res_loud.trimmed_audio, voiced_loud)


class _FakeStreamingSession:
    """Minimal seam-compatible StreamingDictationSession test double."""

    def __init__(self, raw_text: str, *, used_streaming: bool = True) -> None:
        self._raw_text = raw_text
        self._used_streaming = used_streaming
        self.aborted = False
        self.finalized = False

    def abort(self) -> None:
        self.aborted = True

    def finalize_on_worker(
        self,
        model_obj,
        remaining_16k,
        *,
        batch_transcribe,
        audio_duration_sec=None,
    ) -> StreamingFinalizeResult:
        self.finalized = True
        if not self._used_streaming:
            text = batch_transcribe(model_obj)
            return StreamingFinalizeResult(
                raw_text=text,
                used_streaming=False,
                finalize_sec=0.01,
                fallback_reason="simulated_fallback",
            )
        return StreamingFinalizeResult(
            raw_text=self._raw_text,
            used_streaming=True,
            finalize_sec=0.01,
            chunks_processed=2,
        )


class TestGuardedTranscriptionPipeline(unittest.TestCase):
    def test_streaming_pure_noise_aborts_session_skips_asr_and_returns_hint(self) -> None:
        sr = 16000
        noise = _make_fan_rumble(2.0, sr=sr, rms=0.01)
        fake_vad = _EnergyFakeVad(rms_threshold=0.50)  # never detects speech even after boost
        session = _FakeStreamingSession("凭空胡编的句子")
        batch_calls: list[tuple[int, str]] = []

        def batch_fn(audio, audio_sr, ctx):
            batch_calls.append((len(audio), ctx))
            return "should not be called"

        guard = DictationVadGuard(vad_factory=lambda: fake_vad)
        res = guard.transcribe_with_guards(
            noise,
            sr,
            batch_transcribe=batch_fn,
            hotwords=["PyTorch", "Kubernetes", "Silero"],
            context_str="PyTorch Kubernetes Silero",
            streaming_session=session,
        )

        self.assertIsInstance(res, GuardedTranscriptionResult)
        self.assertTrue(res.intercepted)
        self.assertEqual(res.intercept_reason, "no_speech")
        self.assertEqual(res.hud_hint, NO_SPEECH_HUD_HINT)
        self.assertEqual(res.raw_text, "")
        self.assertTrue(session.aborted)
        self.assertFalse(session.finalized)
        self.assertEqual(batch_calls, [])

    def test_streaming_soft_speech_rescue_aborts_streaming_and_runs_batch_on_boosted_trimmed_audio(self) -> None:
        sr = 16000
        clip = np.zeros(int(3.0 * sr), dtype=np.float32)
        clip[int(1.0 * sr) : int(2.0 * sr)] = _make_voiced_speech(1.0, f0_hz=175.0, sr=sr, rms=0.004)
        fake_vad = _EnergyFakeVad(rms_threshold=0.03)
        session = _FakeStreamingSession("")
        received: list[tuple[np.ndarray, int, str]] = []

        def batch_fn(audio, audio_sr, ctx):
            received.append((audio, audio_sr, ctx))
            return "深夜轻声测试通过"

        guard = DictationVadGuard(vad_factory=lambda: fake_vad)
        res = guard.transcribe_with_guards(
            clip,
            sr,
            batch_transcribe=batch_fn,
            hotwords=["PyTorch"],
            context_str="PyTorch",
            streaming_session=session,
        )

        self.assertFalse(res.intercepted)
        self.assertEqual(res.raw_text, "深夜轻声测试通过")
        self.assertTrue(session.aborted)
        self.assertFalse(session.finalized)
        self.assertTrue(res.used_batch_fallback)
        self.assertEqual(len(received), 1)
        # Trimmed from 3.0s down to ~1.9s (1.0s speech + 0.45s*2 pad) and boosted
        self.assertLess(len(received[0][0]) / sr, 2.2)
        self.assertGreater(float(np.max(np.abs(received[0][0]))), 0.05)

    def test_streaming_empty_output_with_vad_speech_falls_back_to_batch_asr(self) -> None:
        sr = 16000
        clip = _make_voiced_speech(1.5, f0_hz=170.0, sr=sr, rms=0.08)
        fake_vad = _EnergyFakeVad(rms_threshold=0.02)
        session = _FakeStreamingSession("", used_streaming=True)
        batch_calls = 0

        def batch_fn(audio, audio_sr, ctx):
            nonlocal batch_calls
            batch_calls += 1
            return "流式漏识别后由整段救回"

        guard = DictationVadGuard(vad_factory=lambda: fake_vad)
        res = guard.transcribe_with_guards(
            clip,
            sr,
            batch_transcribe=batch_fn,
            streaming_session=session,
        )

        self.assertFalse(res.intercepted)
        self.assertEqual(res.raw_text, "流式漏识别后由整段救回")
        self.assertTrue(session.finalized)
        self.assertTrue(res.used_batch_fallback)
        self.assertEqual(batch_calls, 1)

    def test_hotword_dump_triggers_single_empty_context_batch_retry_and_logs(self) -> None:
        sr = 16000
        clip = _make_voiced_speech(1.6, f0_hz=165.0, sr=sr, rms=0.10)
        fake_vad = _EnergyFakeVad(rms_threshold=0.02)
        hotwords = ["Qwen3-ASR", "PyTorch", "Kubernetes", "Silero", "FastAPI"]
        ctx_str = " ".join(hotwords)
        session = _FakeStreamingSession("Qwen3-ASR PyTorch Kubernetes Silero")
        retry_contexts: list[str] = []

        def batch_fn(audio, audio_sr, ctx):
            retry_contexts.append(ctx)
            return "今天把接口重构一下" if ctx == "" else "Qwen3-ASR PyTorch Kubernetes Silero"

        guard = DictationVadGuard(vad_factory=lambda: fake_vad)
        with self.assertLogs("qwen-dictation", level="INFO") as cm:
            res = guard.transcribe_with_guards(
                clip,
                sr,
                batch_transcribe=batch_fn,
                hotwords=hotwords,
                context_str=ctx_str,
                streaming_session=session,
            )

        self.assertFalse(res.intercepted)
        self.assertTrue(res.hotword_dump_retried)
        self.assertEqual(retry_contexts, [""])  # strictly one unbiased retry with empty context
        self.assertEqual(res.raw_text, "今天把接口重构一下")
        self.assertTrue(any("热词" in line and "熔断" in line for line in cm.output))
        self.assertTrue(any("重试" in line for line in cm.output))

    def test_hallucination_guard_intercepts_streaming_overspeed_without_f0_and_logs(self) -> None:
        sr = 16000
        # 2.0s clip where 0.35s has loud fan noise triggering a false VAD span, rest quiet
        clip = np.zeros(int(2.0 * sr), dtype=np.float32)
        clip[int(0.8 * sr) : int(1.15 * sr)] = _make_fan_rumble(0.35, sr=sr, rms=0.10)
        fake_vad = _EnergyFakeVad(rms_threshold=0.02)
        session = _FakeStreamingSession("谢谢大家观看本期视频请点赞关注评论转发")

        guard = DictationVadGuard(vad_factory=lambda: fake_vad)
        with self.assertLogs("qwen-dictation", level="WARNING") as cm:
            res = guard.transcribe_with_guards(
                clip,
                sr,
                batch_transcribe=lambda _a, _sr, _ctx: "",
                streaming_session=session,
            )

        self.assertTrue(res.intercepted)
        self.assertEqual(res.intercept_reason, "hallucination")
        self.assertEqual(res.hud_hint, NO_SPEECH_HUD_HINT)
        self.assertEqual(res.raw_text, "")
        self.assertIsNotNone(res.hallucination_check)
        self.assertTrue(res.hallucination_check.is_hallucination)
        self.assertTrue(any("幻觉" in line or "语速异常" in line for line in cm.output))

    def test_batch_mode_runs_on_trimmed_audio_and_allows_fast_voiced_speech(self) -> None:
        sr = 16000
        clip = np.zeros(int(4.0 * sr), dtype=np.float32)
        clip[int(1.5 * sr) : int(2.4 * sr)] = _make_voiced_speech(0.9, f0_hz=190.0, sr=sr, rms=0.12)
        fake_vad = _EnergyFakeVad(rms_threshold=0.02)
        batch_lengths: list[int] = []

        def batch_fn(audio, audio_sr, ctx):
            batch_lengths.append(len(audio))
            # 16 chars over 0.9s = 17.8/s (> 15/s), but audio HAS genuine 190 Hz vocal periodicity
            return "请帮我把今天的会议纪要待办整理一下"

        guard = DictationVadGuard(vad_factory=lambda: fake_vad)
        res = guard.transcribe_with_guards(
            clip,
            sr,
            batch_transcribe=batch_fn,
            streaming_session=None,
        )

        self.assertFalse(res.intercepted)
        self.assertEqual(res.raw_text, "请帮我把今天的会议纪要待办整理一下")
        self.assertEqual(len(batch_lengths), 1)
        # Trimmed from 4.0s (64000 samples) down to ~1.8s (0.9s + 0.45s*2)
        self.assertLess(batch_lengths[0], int(2.2 * sr))

    def test_degraded_vad_falls_back_smoothly_to_existing_pipeline(self) -> None:
        sr = 16000
        clip = _make_voiced_speech(1.5, f0_hz=160.0, sr=sr, rms=0.10)

        def broken_factory():
            raise VadUnavailableError("no silero model")

        guard = DictationVadGuard(vad_factory=broken_factory)
        session = _FakeStreamingSession("降级模式下依然可以正常识别")
        res = guard.transcribe_with_guards(
            clip,
            sr,
            batch_transcribe=lambda _a, _sr, _ctx: "batch",
            streaming_session=session,
        )

        self.assertFalse(res.intercepted)
        self.assertTrue(res.vad_analysis.degraded)
        self.assertTrue(res.used_streaming)
        self.assertEqual(res.raw_text, "降级模式下依然可以正常识别")

    def test_standalone_flat_directory_imports_vad_guard_and_install_script_copies_it(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        install_sh = (repo_root / "install.sh").read_text(encoding="utf-8")
        self.assertIn('copy_file "$REPO_DIR/dictation/vad_guard.py" "$DICTATION_DIR/vad_guard.py"', install_sh)

        with tempfile.TemporaryDirectory() as tmp:
            flat_dir = Path(tmp) / "standalone"
            flat_dir.mkdir()
            for src in (
                repo_root / "dictation" / "vad_guard.py",
                repo_root / "dictation" / "streaming.py",
                repo_root / "core" / "vad_transcribe.py",
                repo_root / "core" / "textproc.py",
            ):
                shutil.copy2(src, flat_dir / src.name)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    (
                        f"import sys; sys.path.insert(0, {str(flat_dir)!r}); "
                        "import vad_guard; "
                        "assert vad_guard.count_speech_units('你好 world') == 3; "
                        "assert vad_guard.detect_hotword_dump('A B C', ['A', 'B', 'C']).is_dump"
                    ),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_real_streaming_session_aborts_on_noise_and_finalizes_on_speech(self) -> None:
        coord = ASRJobCoordinator(
            load_model=lambda: object(),
            unload_model=lambda: None,
            idle_unload_sec=60.0,
            preload_on_start=False,
        )
        coord.start()
        self.addCleanup(lambda: coord.stop(timeout=2.0))

        calls = {"feed": 0, "finish": 0}

        class _State:
            def __init__(self, text: str = "") -> None:
                self.text = text
                self.chunk_id = 0

        def _init_streaming(*_args, **_kwargs):
            return _State()

        def _feed_audio(pcm, state, **_kwargs):
            calls["feed"] += 1
            state.chunk_id += 1
            state.text = "实时流式正常识别"
            return state

        def _finish_streaming(state, **_kwargs):
            calls["finish"] += 1
            return state

        runtime = StreamingRuntime(
            init_streaming=_init_streaming,
            feed_audio=_feed_audio,
            finish_streaming=_finish_streaming,
        )

        # Case 1: Pure noise -> real StreamingDictationSession must be aborted, finish_streaming never called
        sr = 16000
        noise_clip = _make_fan_rumble(1.6, sr=sr, rms=0.01)
        sess_noise = StreamingDictationSession(
            coordinator=coord,
            model_id="fake-model",
            context="PyTorch Kubernetes Silero",
            runtime=runtime,
            priority=PRIORITY_DICTATION,
        )
        tail_noise = sess_noise.prepare_finalize(noise_clip, sr)
        guard_noise = DictationVadGuard(vad_factory=lambda: _EnergyFakeVad(rms_threshold=0.50))
        res_noise = coord.submit(
            lambda m: guard_noise.transcribe_with_guards(
                noise_clip,
                sr,
                batch_transcribe=lambda _a, _sr, _c: "should_not_run",
                streaming_session=sess_noise,
                streaming_tail_16k=tail_noise,
                model_obj=m,
            ),
            priority=PRIORITY_DICTATION,
        ).result(timeout=5.0)
        self.assertTrue(res_noise.intercepted)
        self.assertEqual(res_noise.hud_hint, NO_SPEECH_HUD_HINT)
        self.assertEqual(calls["finish"], 0)

        # Case 2: Real speech -> live streaming finalizes cleanly
        speech_clip = _make_voiced_speech(1.6, f0_hz=170.0, sr=sr, rms=0.10)
        sess_speech = StreamingDictationSession(
            coordinator=coord,
            model_id="fake-model",
            context="",
            runtime=runtime,
            priority=PRIORITY_DICTATION,
        )
        tail_speech = sess_speech.prepare_finalize(speech_clip, sr)
        guard_speech = DictationVadGuard(vad_factory=lambda: _EnergyFakeVad(rms_threshold=0.02))
        res_speech = coord.submit(
            lambda m: guard_speech.transcribe_with_guards(
                speech_clip,
                sr,
                batch_transcribe=lambda _a, _sr, _c: "batch_should_not_run",
                streaming_session=sess_speech,
                streaming_tail_16k=tail_speech,
                model_obj=m,
            ),
            priority=PRIORITY_DICTATION,
        ).result(timeout=5.0)
        self.assertFalse(res_speech.intercepted)
        self.assertTrue(res_speech.used_streaming)
        self.assertEqual(res_speech.raw_text, "实时流式正常识别")
        self.assertEqual(calls["finish"], 1)

    def test_hotword_dump_retry_on_noise_returns_empty_without_looping(self) -> None:
        sr = 16000
        clip = _make_voiced_speech(1.2, f0_hz=160.0, sr=sr, rms=0.08)
        hotwords = ["Alpha", "Beta", "Gamma", "Delta"]
        session = _FakeStreamingSession("Alpha Beta Gamma Delta")
        retry_calls = 0

        def batch_fn(audio, audio_sr, ctx):
            nonlocal retry_calls
            retry_calls += 1
            self.assertEqual(ctx, "")
            return ""

        guard = DictationVadGuard(vad_factory=lambda: _EnergyFakeVad(rms_threshold=0.02))
        res = guard.transcribe_with_guards(
            clip,
            sr,
            batch_transcribe=batch_fn,
            hotwords=hotwords,
            context_str=" ".join(hotwords),
            streaming_session=session,
        )
        self.assertTrue(res.hotword_dump_retried)
        self.assertEqual(retry_calls, 1)
        self.assertEqual(res.raw_text, "")
        self.assertFalse(res.intercepted)

    def test_hotword_dump_retry_hallucination_still_intercepted_by_f0_guard(self) -> None:
        sr = 16000
        # Short 0.35s fan-noise burst inside 2.0s clip -> triggers fake VAD, dumps hotwords,
        # unbiased retry STILL hallucinates fast nonsense without vocal F0 -> Gate 2 intercepts!
        clip = np.zeros(int(2.0 * sr), dtype=np.float32)
        clip[int(0.8 * sr) : int(1.15 * sr)] = _make_fan_rumble(0.35, sr=sr, rms=0.10)
        hotwords = ["Qwen3-ASR", "PyTorch", "Kubernetes", "Silero"]
        session = _FakeStreamingSession("Qwen3-ASR PyTorch Kubernetes Silero")

        def batch_fn(audio, audio_sr, ctx):
            self.assertEqual(ctx, "")
            return "谢谢大家观看本期视频请点赞关注评论转发"

        guard = DictationVadGuard(vad_factory=lambda: _EnergyFakeVad(rms_threshold=0.02))
        res = guard.transcribe_with_guards(
            clip,
            sr,
            batch_transcribe=batch_fn,
            hotwords=hotwords,
            context_str=" ".join(hotwords),
            streaming_session=session,
        )
        self.assertTrue(res.hotword_dump_retried)
        self.assertTrue(res.intercepted)
        self.assertEqual(res.intercept_reason, "hallucination")
        self.assertEqual(res.hud_hint, NO_SPEECH_HUD_HINT)
        self.assertEqual(res.raw_text, "")

    def test_normalizer_accepts_keyword_only_sample_rate_signature(self) -> None:
        sr = 48000
        clip = np.zeros(int(2.0 * sr), dtype=np.float32)
        clip[int(0.5 * sr) : int(1.5 * sr)] = _make_voiced_speech(1.0, f0_hz=170.0, sr=sr, rms=0.004)
        seen_srs: list[int] = []

        def kw_normalizer(audio: np.ndarray, *, sample_rate: int = 16000) -> np.ndarray:
            seen_srs.append(sample_rate)
            return np.clip(audio * 20.0, -0.95, 0.95).astype(np.float32)

        guard = DictationVadGuard(vad_factory=lambda: _EnergyFakeVad(rms_threshold=0.03), normalizer=kw_normalizer)
        res = guard.analyze_audio(clip, sr)
        self.assertTrue(res.has_speech)
        self.assertTrue(res.boost_rescued)
        self.assertEqual(seen_srs, [48000])

    def test_dictation_app_wires_vad_guard_cleanly(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        app_src = (repo_root / "dictation" / "app.py").read_text(encoding="utf-8")
        compile(app_src, str(repo_root / "dictation" / "app.py"), "exec")
        self.assertIn("import dictation.vad_guard as _vad_guard", app_src)
        self.assertIn("import vad_guard as _vad_guard", app_src)
        self.assertIn("DictationVadGuard", app_src)
        self.assertIn("transcribe_with_guards", app_src)
        self.assertIn("NO_SPEECH_HUD_HINT", app_src)

    def test_default_vad_guard_aligns_with_audio_prep_silence_floor_gain_cap_peak_ceiling_and_near_field_passthrough(
        self,
    ) -> None:
        import dictation.vad_guard as vg

        cfg = VadGuardConfig()
        self.assertEqual(cfg.silence_floor_dbfs, -54.0)
        self.assertEqual(cfg.max_gain_db, 20.0)
        self.assertEqual(cfg.peak_limit, 0.89)
        self.assertEqual(cfg.min_boost_db, 3.0)

        sr = 16000
        # 1. Audio below -54 dBFS silence floor (-60 dBFS, rms=0.001) must NEVER be boosted.
        below_floor = _make_voiced_speech(1.5, f0_hz=150.0, sr=sr, rms=0.001)
        # 2. Normal clear near-field speech (-22 dBFS, rms=0.0794) must pass through untouched.
        near_field = _make_voiced_speech(1.5, f0_hz=175.0, sr=sr, rms=0.0794)
        # 3. Very quiet whisper just above silence floor (-49 dBFS, rms=0.0035) + spike -> max +20 dB & peak <= 0.89.
        whisper = _make_voiced_speech(1.5, f0_hz=180.0, sr=sr, rms=0.0035)
        whisper[sr // 2] = 0.25

        for label, use_audio_prep in (("unified_audio_prep", True), ("standalone_fallback", False)):
            with self.subTest(mode=label):
                ctx = contextlib.nullcontext() if use_audio_prep else mock.patch.object(vg, "_audio_prep", None)
                with ctx:
                    res_floor = boost_soft_speech(below_floor, sample_rate=sr)
                    self.assertFalse(res_floor.applied)
                    self.assertEqual(res_floor.gain_db, 0.0)
                    np.testing.assert_array_equal(res_floor.audio, below_floor)

                    res_near = boost_soft_speech(near_field, sample_rate=sr)
                    self.assertFalse(res_near.applied)
                    self.assertEqual(res_near.gain_db, 0.0)
                    np.testing.assert_array_equal(res_near.audio, near_field)

                    res_whisper = boost_soft_speech(whisper, sample_rate=sr)
                    self.assertTrue(res_whisper.applied)
                    self.assertLessEqual(res_whisper.gain_db, 20.0 + 1e-6)
                    self.assertLessEqual(float(np.max(np.abs(res_whisper.audio))), 0.89 + 1e-6)

        # VAD soft-speech retry must NOT boost audio below -54 dBFS silence floor.
        fake_vad = _EnergyFakeVad(rms_threshold=0.03)
        guard = DictationVadGuard(vad_factory=lambda: fake_vad)
        res_vad_floor = guard.analyze_audio(below_floor, sr)
        self.assertFalse(res_vad_floor.has_speech)
        self.assertFalse(res_vad_floor.boost_rescued)
        self.assertEqual(fake_vad.calls, 1)

    def test_app_run_dictation_job_resamples_once_and_normalizes_at_most_once_without_double_boost(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            harness = textwrap.dedent(
                f"""
                import os, sys, types
                from pathlib import Path
                repo_root = Path({str(repo_root)!r})
                sys.path.insert(0, str(repo_root))

                class _DummyObj:
                    def __getattr__(self, _name):
                        return lambda *a, **kw: self
                    def __call__(self, *a, **kw):
                        return self

                appkit = types.ModuleType("AppKit")
                for attr in (
                    "NSApplication", "NSApplicationActivationPolicyAccessory",
                    "NSBackingStoreBuffered", "NSColor", "NSEvent", "NSFont",
                    "NSFontWeightMedium", "NSImage", "NSMakeRect", "NSMenu",
                    "NSMenuItem", "NSMouseInRect", "NSPanel", "NSPasteboard",
                    "NSPasteboardItem", "NSPasteboardTypeString", "NSScreen",
                    "NSStatusBar", "NSStatusWindowLevel", "NSTextField",
                    "NSVariableStatusItemLength", "NSView",
                    "NSWindowCollectionBehaviorCanJoinAllSpaces",
                    "NSWindowCollectionBehaviorFullScreenAuxiliary",
                    "NSWindowCollectionBehaviorStationary",
                    "NSWindowStyleMaskBorderless",
                    "NSWindowStyleMaskNonactivatingPanel",
                    "NSWorkspace",
                ):
                    setattr(appkit, attr, _DummyObj())
                sys.modules["AppKit"] = appkit

                foundation = types.ModuleType("Foundation")
                class _NSObject:
                    @classmethod
                    def alloc(cls):
                        return cls()
                    def init(self):
                        return self
                foundation.NSObject = _NSObject
                sys.modules["Foundation"] = foundation

                quartz = types.ModuleType("Quartz")
                quartz.CABasicAnimation = _DummyObj()
                sys.modules["Quartz"] = quartz
                sys.modules["ApplicationServices"] = types.ModuleType("ApplicationServices")

                pyobjc_tools = types.ModuleType("PyObjCTools")
                app_helper = types.ModuleType("PyObjCTools.AppHelper")
                app_helper.callLater = lambda *a, **kw: None
                app_helper.callAfter = lambda *a, **kw: None
                app_helper.runEventLoop = lambda *a, **kw: None
                pyobjc_tools.AppHelper = app_helper
                sys.modules["PyObjCTools"] = pyobjc_tools
                sys.modules["PyObjCTools.AppHelper"] = app_helper

                rec_mod = types.ModuleType("recorder")
                rec_mod.RawRecorder = _DummyObj
                rec_mod.HybridRecorder = _DummyObj
                rec_mod.release_warm_vp = lambda: None
                sys.modules["recorder"] = rec_mod

                import numpy as np
                _orig_stdout, _orig_stderr = sys.stdout, sys.stderr
                import dictation.app as app_mod
                sys.stdout, sys.stderr = _orig_stdout, _orig_stderr
                from dictation import audio_prep as ap

                app_mod.HUD = lambda: _DummyObj()
                app_mod.HOTWORDS_FILE.parent.mkdir(parents=True, exist_ok=True)
                app_mod.HOTWORDS_FILE.write_text("Alpha\\nBeta\\nGamma\\nDelta\\n", encoding="utf-8")

                # Instrument audio_prep resample_audio and normalize_speech_loudness counts.
                counts = {{"resample_non_identity": 0, "normalize": 0}}
                orig_resample = ap.resample_audio
                orig_normalize = ap.normalize_speech_loudness

                def _counting_resample(audio, sr_from, sr_to=ap.TARGET_SAMPLE_RATE):
                    if int(sr_from) != int(sr_to):
                        counts["resample_non_identity"] += 1
                    return orig_resample(audio, sr_from, sr_to)

                def _counting_normalize(audio, **kw):
                    counts["normalize"] += 1
                    return orig_normalize(audio, **kw)

                ap.resample_audio = _counting_resample
                ap.normalize_speech_loudness = _counting_normalize

                d = app_mod.Dictation()
                assert d.vad_guard._normalizer is _counting_normalize, (
                    f"app.Dictation must inject audio_prep.normalize_speech_loudness, got {{d.vad_guard._normalizer!r}}"
                )

                class _ThresholdVad:
                    def __init__(self, thresh):
                        self.thresh = thresh
                    def predict_probabilities(self, waveform, *, sample_rate=16000):
                        arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
                        out = []
                        for off in range(0, len(arr), 512):
                            c = arr[off:off+512]
                            rms = float(np.sqrt(np.mean(c**2))) if c.size else 0.0
                            out.append(0.92 if rms >= self.thresh else 0.02)
                        return out

                transcribed_inputs = []
                fake_mlx = types.ModuleType("mlx_qwen3_asr")
                def _fake_transcribe(inp, model=None, context=""):
                    arr, sr = inp
                    transcribed_inputs.append((np.asarray(arr, dtype=np.float32).copy(), sr, context))
                    if context and "Alpha" in context and len(transcribed_inputs) == 1:
                        return types.SimpleNamespace(text="Alpha Beta Gamma Delta")
                    return types.SimpleNamespace(text="正常识别结果")
                fake_mlx.transcribe = _fake_transcribe
                sys.modules["mlx_qwen3_asr"] = fake_mlx

                def _make_voice(dur, sr, rms, f0=170.0):
                    t = np.arange(int(dur * sr), dtype=np.float64) / sr
                    w = np.sin(2.0 * np.pi * f0 * t) + 0.4 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
                    w = w / np.sqrt(np.mean(w**2)) * rms
                    return w.astype(np.float32)

                # Case A: 48 kHz quiet far-field (-36 dBFS, rms=0.0158) + transient spike -> rescued by VAD boost!
                # Must resample ONCE, normalize ONCE, peak <= 0.89, boosted toward -20 dBFS (~0.10).
                d.vad_guard._vad = _ThresholdVad(0.04)
                counts["resample_non_identity"] = 0
                counts["normalize"] = 0
                transcribed_inputs.clear()
                clip_a = np.zeros(48000 * 2, dtype=np.float32)
                clip_a[24000:72000] = _make_voice(1.0, 48000, rms=0.0158)
                clip_a[48000] = 0.30  # spike
                res_a = d._run_dictation_job(
                    object(),
                    app_mod._ASRJob(audio=clip_a, sr=48000, app_name="Notes", llm_enabled=False),
                )
                assert res_a.final_text == "正常识别结果", res_a
                assert counts["resample_non_identity"] == 1, f"expected 1 resample, got {{counts}}"
                assert counts["normalize"] == 1, f"expected 1 normalize (no double boost), got {{counts}}"
                asr_audio_a, asr_sr_a, _ = transcribed_inputs[-1]
                assert asr_sr_a == 16000
                assert float(np.max(np.abs(asr_audio_a))) <= 0.89 + 1e-6, float(np.max(np.abs(asr_audio_a)))
                rms_a = float(np.sqrt(np.mean(asr_audio_a**2)))
                assert 0.05 < rms_a < 0.16, rms_a

                # Case B: 48 kHz quiet far-field (-36 dBFS) caught on 1st VAD pass + hotword-dump retry ->
                # still resamples ONCE and normalizes ONCE!
                d.vad_guard._vad = _ThresholdVad(0.01)
                counts["resample_non_identity"] = 0
                counts["normalize"] = 0
                transcribed_inputs.clear()
                clip_b = _make_voice(1.5, 48000, rms=0.0158)
                res_b = d._run_dictation_job(
                    object(),
                    app_mod._ASRJob(audio=clip_b, sr=48000, app_name="Notes", llm_enabled=False),
                )
                assert res_b.final_text == "正常识别结果", res_b
                assert len(transcribed_inputs) == 2, f"expected hotword dump retry, got {{len(transcribed_inputs)}}"
                assert counts["resample_non_identity"] == 1, f"expected 1 resample, got {{counts}}"
                assert counts["normalize"] == 1, f"expected 1 normalize across retry, got {{counts}}"

                # Case C: 48 kHz clear near-field (-22 dBFS, rms=0.0794) -> resamples ONCE, untouched gain!
                counts["resample_non_identity"] = 0
                counts["normalize"] = 0
                transcribed_inputs.clear()
                clip_c = _make_voice(1.5, 48000, rms=0.0794)
                res_c = d._run_dictation_job(
                    object(),
                    app_mod._ASRJob(audio=clip_c, sr=48000, app_name="Notes", llm_enabled=False),
                )
                assert counts["resample_non_identity"] == 1, counts
                assert counts["normalize"] == 1, counts
                asr_audio_c, asr_sr_c, _ = transcribed_inputs[-1]
                rms_c = float(np.sqrt(np.mean(asr_audio_c[64:-64]**2)))
                assert abs(rms_c - 0.0794) < 0.005, f"near-field -22 dBFS was altered: rms={{rms_c}}"

                # Case D: 48 kHz faint audio below -54 dBFS (-60 dBFS, rms=0.001) -> NEVER boosted, intercepted!
                d.vad_guard._vad = _ThresholdVad(0.03)
                counts["resample_non_identity"] = 0
                counts["normalize"] = 0
                transcribed_inputs.clear()
                clip_d = _make_voice(1.5, 48000, rms=0.001)
                res_d = d._run_dictation_job(
                    object(),
                    app_mod._ASRJob(audio=clip_d, sr=48000, app_name="Notes", llm_enabled=False),
                )
                assert res_d.final_text == "" and res_d.skipped_reason == "no_speech", res_d
                assert counts["resample_non_identity"] == 1, counts
                assert counts["normalize"] == 1, counts
                assert transcribed_inputs == [], "must intercept below -54 dBFS without calling ASR"

                print("UNIFIED_AUDIO_PIPELINE_OK")
                """
            )
            env = dict(os.environ)
            env["HOME"] = str(tmp_path)
            env["QWEN_ASR_SERVER_DISABLE"] = "1"
            proc = subprocess.run(
                [sys.executable, "-c", harness],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertIn("UNIFIED_AUDIO_PIPELINE_OK", proc.stdout)


class TestLongUtteranceVadChunkingRelay(unittest.TestCase):
    def test_utterances_within_35s_run_as_single_whole_utterance_even_with_edge_padding(self) -> None:
        sr = 16000
        # 36.0s clip: 0.8s lead silence + 34.4s voiced speech (<= 35s) + 0.8s tail silence.
        # Even though 34.4s + 0.45s*2 edge padding = 35.3s, unpadded speech span is <= 35s -> SINGLE batch call!
        clip = np.zeros(int(36.0 * sr), dtype=np.float32)
        clip[int(0.8 * sr) : int(35.2 * sr)] = _make_voiced_speech(34.4, f0_hz=170.0, sr=sr, rms=0.10)

        guard = DictationVadGuard(vad_factory=lambda: _EnergyFakeVad(rms_threshold=0.02))
        calls: list[tuple[float, str]] = []

        def batch_fn(audio, audio_sr, ctx):
            calls.append((len(audio) / float(audio_sr), ctx))
            return "这是一段三十四秒左右的完整单次整段识别结果。"

        res = guard.transcribe_with_guards(
            clip,
            sr,
            batch_transcribe=batch_fn,
            hotwords=["Typeless"],
            context_str="Typeless",
            streaming_session=None,
        )
        self.assertFalse(res.intercepted)
        self.assertEqual(res.long_utterance_chunks, 1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], "Typeless")
        self.assertEqual(res.raw_text, "这是一段三十四秒左右的完整单次整段识别结果。")

    def test_over_35s_utterance_splits_at_vad_pauses_into_20_to_35s_chunks_with_rolling_context(self) -> None:
        sr = 16000
        # 52.0s recording:
        # [0.0, 1.0) silence, [1.0, 24.0) speech1 (23s), [24.0, 25.2) natural pause (1.2s),
        # [25.2, 50.2) speech2 (25s), [50.2, 52.0) silence.
        clip = np.zeros(int(52.0 * sr), dtype=np.float32)
        clip[int(1.0 * sr) : int(24.0 * sr)] = _make_voiced_speech(23.0, f0_hz=165.0, sr=sr, rms=0.10)
        clip[int(25.2 * sr) : int(50.2 * sr)] = _make_voiced_speech(25.0, f0_hz=175.0, sr=sr, rms=0.10)

        guard = DictationVadGuard(vad_factory=lambda: _EnergyFakeVad(rms_threshold=0.02))
        chunk_calls: list[tuple[float, str]] = []
        outputs = ["第一段讲完了核心架构设计。", "第二段继续补充部署细节。"]

        def batch_fn(audio, audio_sr, ctx):
            idx = len(chunk_calls)
            chunk_calls.append((len(audio) / float(audio_sr), ctx))
            return outputs[idx] if idx < len(outputs) else ""

        with self.assertLogs("qwen-dictation", level="INFO") as cm:
            res = guard.transcribe_with_guards(
                clip,
                sr,
                batch_transcribe=batch_fn,
                hotwords=["Qwen3-ASR", "Typeless"],
                context_str="Qwen3-ASR Typeless",
                streaming_session=None,
            )

        self.assertFalse(res.intercepted)
        self.assertEqual(res.long_utterance_chunks, 2)
        self.assertEqual(len(chunk_calls), 2)
        # Both chunks must lie cleanly inside 20~35s!
        for dur_sec, _ in chunk_calls:
            self.assertGreaterEqual(dur_sec, 20.0)
            self.assertLessEqual(dur_sec, 35.0)
        # Chunk 1 gets hotwords only; Chunk 2 gets hotwords + trailing rolling context from Chunk 1.
        self.assertEqual(chunk_calls[0][1], "Qwen3-ASR Typeless")
        self.assertIn("Qwen3-ASR Typeless", chunk_calls[1][1])
        self.assertIn("第一段讲完了核心架构设计。", chunk_calls[1][1])
        self.assertEqual(res.raw_text, "第一段讲完了核心架构设计。第二段继续补充部署细节。")
        self.assertTrue(any("超长语音保护" in line for line in cm.output), cm.output)

    def test_over_35s_continuous_speech_without_long_pause_splits_at_lowest_prob_dip(self) -> None:
        sr = 16000
        # 46.0s continuous speech without a >=400ms silence gap, with a brief low-prob dip at 26.0s.
        clip = _make_voiced_speech(46.0, f0_hz=170.0, sr=sr, rms=0.10)

        class _DipVad:
            def predict_probabilities(self, waveform, *, sample_rate=16000):
                n_frames = (len(waveform) + 511) // 512
                probs = [0.92] * n_frames
                dip_frame = int(round(26.0 * sample_rate / 512))
                if 0 <= dip_frame < n_frames:
                    probs[dip_frame] = 0.42  # still >= neg_threshold (0.35), so single continuous span
                return probs

        guard = DictationVadGuard(vad_factory=lambda: _DipVad())
        chunk_durs: list[float] = []
        chunk_ctxs: list[str] = []

        def batch_fn(audio, audio_sr, ctx):
            chunk_durs.append(len(audio) / float(audio_sr))
            chunk_ctxs.append(ctx)
            return f"Part{len(chunk_durs)}."

        res = guard.transcribe_with_guards(
            clip,
            sr,
            batch_transcribe=batch_fn,
            context_str="FastAPI",
            streaming_session=None,
        )
        self.assertFalse(res.intercepted)
        self.assertEqual(res.long_utterance_chunks, 2)
        self.assertEqual(len(chunk_durs), 2)
        self.assertAlmostEqual(chunk_durs[0], 26.0, delta=0.5)
        self.assertAlmostEqual(chunk_durs[1], 20.0, delta=0.5)
        self.assertAlmostEqual(sum(chunk_durs), 46.0, delta=0.2)
        self.assertEqual(chunk_ctxs[0], "FastAPI")
        self.assertIn("Part1.", chunk_ctxs[1])
        self.assertEqual(res.raw_text, "Part1. Part2.")

    def test_over_35s_degraded_vad_falls_back_to_balanced_20_to_35s_slices_with_rolling_context(self) -> None:
        sr = 16000
        clip = _make_voiced_speech(50.0, f0_hz=160.0, sr=sr, rms=0.10)

        def broken_factory():
            raise VadUnavailableError("no silero onnx")

        guard = DictationVadGuard(vad_factory=broken_factory)
        chunk_durs: list[float] = []
        chunk_ctxs: list[str] = []

        def batch_fn(audio, audio_sr, ctx):
            chunk_durs.append(len(audio) / float(audio_sr))
            chunk_ctxs.append(ctx)
            return "前半段内容。" if len(chunk_durs) == 1 else "后半段内容。"

        with self.assertLogs("qwen-dictation", level="INFO") as cm:
            res = guard.transcribe_with_guards(
                clip,
                sr,
                batch_transcribe=batch_fn,
                context_str="PyTorch",
                streaming_session=None,
            )
        self.assertFalse(res.intercepted)
        self.assertTrue(res.vad_analysis.degraded)
        self.assertEqual(res.long_utterance_chunks, 2)
        self.assertAlmostEqual(chunk_durs[0], 25.0, delta=0.5)
        self.assertAlmostEqual(chunk_durs[1], 25.0, delta=0.5)
        self.assertIn("前半段内容。", chunk_ctxs[1])
        self.assertEqual(res.raw_text, "前半段内容。后半段内容。")
        self.assertTrue(any("VAD 降级回退为均衡切分" in line for line in cm.output), cm.output)
        self.assertFalse(any("按 Silero VAD 停顿切分为" in line for line in cm.output), cm.output)

    def test_over_35s_hotword_dump_retry_keeps_chunking_with_empty_base_context(self) -> None:
        sr = 16000
        clip = np.zeros(int(50.0 * sr), dtype=np.float32)
        clip[int(0.5 * sr) : int(23.5 * sr)] = _make_voiced_speech(23.0, f0_hz=170.0, sr=sr, rms=0.10)
        clip[int(24.8 * sr) : int(49.5 * sr)] = _make_voiced_speech(24.7, f0_hz=175.0, sr=sr, rms=0.10)

        guard = DictationVadGuard(vad_factory=lambda: _EnergyFakeVad(rms_threshold=0.02))
        hotwords = ["Alpha", "Beta", "Gamma", "Delta"]
        seen_calls: list[tuple[float, str]] = []

        def batch_fn(audio, audio_sr, ctx):
            seen_calls.append((len(audio) / float(audio_sr), ctx))
            if "Alpha" in ctx:
                return "Alpha Beta" if len(seen_calls) == 1 else "Gamma Delta"
            return "真实第一段。" if len(seen_calls) == 3 else "真实第二段。"

        res = guard.transcribe_with_guards(
            clip,
            sr,
            batch_transcribe=batch_fn,
            hotwords=hotwords,
            context_str=" ".join(hotwords),
            streaming_session=None,
        )
        self.assertFalse(res.intercepted)
        self.assertTrue(res.hotword_dump_retried)
        self.assertEqual(res.long_utterance_chunks, 2)
        # 2 initial chunks + 2 unbiased retry chunks (all <= 35s!)
        self.assertEqual(len(seen_calls), 4)
        for dur_sec, _ in seen_calls:
            self.assertLessEqual(dur_sec, 35.0)
        self.assertEqual(seen_calls[2][1], "")
        self.assertEqual(seen_calls[3][1], "真实第一段。")
        self.assertEqual(res.raw_text, "真实第一段。真实第二段。")


if __name__ == "__main__":
    unittest.main()
