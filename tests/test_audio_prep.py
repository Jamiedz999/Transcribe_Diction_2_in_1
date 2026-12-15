"""Tests for pure-numpy anti-aliasing resampling and gentle speech loudness normalization (#28)."""
from __future__ import annotations

import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover - system python3 without numpy
    np = None  # type: ignore[assignment]


@unittest.skipUnless(np is not None, "numpy not installed in this interpreter")
class TestAudioPrepResampling(unittest.TestCase):
    def test_oneshot_resampling_handles_passthrough_empty_invalid_and_standard_rates(self) -> None:
        assert np is not None
        from dictation.audio_prep import resample_audio, resample_to_16k

        # Invalid sample rates raise ValueError.
        with self.assertRaises(ValueError):
            resample_to_16k(np.zeros(10, dtype=np.float32), 0)
        with self.assertRaises(ValueError):
            resample_audio(np.zeros(10, dtype=np.float32), 48000, -16000)

        # Empty array returns empty float32 array.
        empty = resample_to_16k(np.zeros(0, dtype=np.float32), 48000)
        self.assertEqual(empty.dtype, np.float32)
        self.assertEqual(len(empty), 0)

        # 16 kHz -> 16 kHz passthrough preserves exact waveform.
        sig16 = np.array([0.1, -0.25, 0.5, -0.75], dtype=np.float32)
        same = resample_to_16k(sig16, 16000)
        self.assertEqual(same.dtype, np.float32)
        self.assertTrue(np.array_equal(same, sig16))

        # 48 kHz -> 16 kHz 0.5s 440 Hz sine wave: exact length 8000, zero phase shift (corr > 0.999).
        t48 = np.arange(24000, dtype=np.float64) / 48000.0
        sig48 = np.sin(2.0 * np.pi * 440.0 * t48).astype(np.float32)
        out48 = resample_to_16k(sig48, 48000)
        self.assertEqual(out48.dtype, np.float32)
        self.assertEqual(len(out48), 8000)
        t16 = np.arange(8000, dtype=np.float64) / 16000.0
        ref16 = np.sin(2.0 * np.pi * 440.0 * t16).astype(np.float32)
        corr48 = float(np.dot(out48[64:-64], ref16[64:-64]) / (np.linalg.norm(out48[64:-64]) * np.linalg.norm(ref16[64:-64])))
        self.assertGreater(corr48, 0.999)

        # 44.1 kHz -> 16 kHz 1.0s 1 kHz sine wave + DC preservation.
        t44 = np.arange(44100, dtype=np.float64) / 44100.0
        sig44 = np.sin(2.0 * np.pi * 1000.0 * t44).astype(np.float32)
        out44 = resample_to_16k(sig44, 44100)
        self.assertEqual(out44.dtype, np.float32)
        self.assertEqual(len(out44), 16000)
        t16_1s = np.arange(16000, dtype=np.float64) / 16000.0
        ref16_1k = np.sin(2.0 * np.pi * 1000.0 * t16_1s).astype(np.float32)
        corr44 = float(np.dot(out44[64:-64], ref16_1k[64:-64]) / (np.linalg.norm(out44[64:-64]) * np.linalg.norm(ref16_1k[64:-64])))
        self.assertGreater(corr44, 0.999)

        dc44 = np.full(44100, 0.25, dtype=np.float32)
        out_dc = resample_to_16k(dc44, 44100)
        self.assertEqual(len(out_dc), 16000)
        self.assertAlmostEqual(float(np.mean(out_dc)), 0.25, places=4)
        self.assertTrue(np.allclose(out_dc[64:-64], 0.25, atol=1e-5))

    def test_streaming_chunked_resampling_matches_oneshot_across_arbitrary_chunks_and_rates(self) -> None:
        assert np is not None
        from dictation.audio_prep import ContinuousResampler, resample_audio

        rng = np.random.default_rng(20260418)
        cases = [
            # 48 kHz -> 16 kHz with non-multiple-of-3 total length and odd/prime chunk sizes
            (48000, 16000, 31237, [1, 2, 7, 13, 100, 511, 1024, 3333, 4097, 777]),
            # 44.1 kHz -> 16 kHz with irregular polling chunk sizes
            (44100, 16000, 29413, [3, 17, 128, 735, 2048, 4411, 1111]),
            # 24 kHz -> 16 kHz (up=2, down=3)
            (24000, 16000, 12005, [5, 19, 301, 1500]),
            # Upsampling 16 kHz -> 48 kHz (used by recorder stitch if needed)
            (16000, 48000, 4003, [1, 11, 257, 999]),
            # Non-standard prime rate hitting direct windowed-sinc path (up > 1024)
            (44101, 16000, 8821, [11, 137, 1009, 2503]),
            # Identity passthrough 16 kHz -> 16 kHz
            (16000, 16000, 5003, [7, 256, 1001]),
        ]

        for sr_from, sr_to, n_samples, chunk_pattern in cases:
            with self.subTest(sr_from=sr_from, sr_to=sr_to):
                t = np.arange(n_samples, dtype=np.float64) / sr_from
                # Multi-tone speech-band signal + gentle modulation
                sig = (
                    0.5 * np.sin(2.0 * np.pi * 310.0 * t)
                    + 0.3 * np.sin(2.0 * np.pi * 1450.0 * t + 0.7)
                    + 0.1 * rng.standard_normal(n_samples)
                ).astype(np.float32)

                oneshot = resample_audio(sig, sr_from, sr_to)
                resampler = ContinuousResampler(sr_from, sr_to)

                pieces: list[np.ndarray] = []
                boundary_indices: list[int] = []
                pos = 0
                pat_idx = 0
                while pos < n_samples:
                    sz = chunk_pattern[pat_idx % len(chunk_pattern)]
                    pat_idx += 1
                    chunk = sig[pos : pos + sz]
                    pos += len(chunk)
                    out_chunk = resampler.push(chunk)
                    self.assertEqual(out_chunk.dtype, np.float32)
                    if len(out_chunk) > 0:
                        pieces.append(out_chunk)
                        boundary_indices.append(sum(len(p) for p in pieces))
                    # Empty push in between must be a safe no-op.
                    self.assertEqual(len(resampler.push(np.zeros(0, dtype=np.float32))), 0)

                pending_before_flush = resampler.pending_output_samples
                flushed = resampler.flush()
                self.assertEqual(len(flushed), pending_before_flush)
                self.assertEqual(resampler.pending_output_samples, 0)
                # Second flush is idempotent.
                self.assertEqual(len(resampler.flush()), 0)
                # Pushing after flush raises RuntimeError until reset().
                with self.assertRaises(RuntimeError):
                    resampler.push(np.zeros(4, dtype=np.float32))

                if len(flushed) > 0:
                    pieces.append(flushed)
                streamed = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)

                self.assertEqual(len(streamed), len(oneshot))
                max_diff = float(np.max(np.abs(streamed - oneshot))) if len(oneshot) else 0.0
                self.assertLess(max_diff, 1e-5, msg=f"chunked vs oneshot max_diff={max_diff}")

                # Verify phase continuity right across every chunk boundary on a pure 500 Hz sine wave.
                if sr_to >= 16000:
                    resampler.reset()
                    pure = np.sin(2.0 * np.pi * 500.0 * t).astype(np.float32)
                    pure_pieces: list[np.ndarray] = []
                    pos = 0
                    pat_idx = 0
                    while pos < n_samples:
                        sz = chunk_pattern[pat_idx % len(chunk_pattern)]
                        pat_idx += 1
                        c = resampler.push(pure[pos : pos + sz])
                        pos += sz
                        if len(c) > 0:
                            pure_pieces.append(c)
                    f_tail = resampler.flush()
                    if len(f_tail) > 0:
                        pure_pieces.append(f_tail)
                    pure_out = np.concatenate(pure_pieces)
                    t_out = np.arange(len(pure_out), dtype=np.float64) / sr_to
                    ref = np.sin(2.0 * np.pi * 500.0 * t_out).astype(np.float32)
                    # Check steady-state region (skip 64 boundary filter transient samples)
                    interior_err = float(np.max(np.abs(pure_out[64:-64] - ref[64:-64])))
                    self.assertLess(interior_err, 5e-3, msg=f"boundary phase error={interior_err}")

    def test_high_frequency_aliasing_is_strongly_suppressed_while_speech_band_is_preserved(self) -> None:
        assert np is not None
        from dictation.audio_prep import ContinuousResampler, resample_to_16k

        for sr_in in (48000, 44100):
            n = sr_in  # 1.0 second
            t = np.arange(n, dtype=np.float64) / sr_in

            # Above 16 kHz Nyquist (8 kHz): must be attenuated by > 60 dB (RMS ratio < 1e-3).
            for alias_freq in (9500.0, 12000.0, 15000.0, 20000.0):
                with self.subTest(sr_in=sr_in, alias_freq=alias_freq):
                    tone = np.sin(2.0 * np.pi * alias_freq * t).astype(np.float32)
                    out_oneshot = resample_to_16k(tone, sr_in)
                    rms_in = float(np.sqrt(np.mean(tone[256:-256].astype(np.float64) ** 2)))
                    rms_out = float(np.sqrt(np.mean(out_oneshot[64:-64].astype(np.float64) ** 2)))
                    atten_db = 20.0 * np.log10(max(rms_out / rms_in, 1e-12))
                    self.assertLess(atten_db, -60.0, msg=f"insufficient aliasing suppression: {atten_db:.1f} dB")

            # Speech band (300 Hz .. 6000 Hz): passband must remain flat within +-0.5 dB.
            for pass_freq in (300.0, 1000.0, 4000.0, 6000.0):
                with self.subTest(sr_in=sr_in, pass_freq=pass_freq):
                    tone = np.sin(2.0 * np.pi * pass_freq * t).astype(np.float32)
                    out = resample_to_16k(tone, sr_in)
                    rms_in = float(np.sqrt(np.mean(tone[256:-256].astype(np.float64) ** 2)))
                    rms_out = float(np.sqrt(np.mean(out[64:-64].astype(np.float64) ** 2)))
                    gain_db = 20.0 * np.log10(max(rms_out / rms_in, 1e-12))
                    self.assertLess(abs(gain_db), 0.5, msg=f"passband droop at {pass_freq} Hz: {gain_db:+.2f} dB")

            # Composite signal (1 kHz voice + strong 15 kHz out-of-band interference) streamed in odd chunks.
            voice = (0.4 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
            interference = (0.5 * np.sin(2.0 * np.pi * 15000.0 * t)).astype(np.float32)
            composite = voice + interference
            resampler = ContinuousResampler(sr_in, 16000)
            parts: list[np.ndarray] = []
            for start in range(0, n, 1007):
                parts.append(resampler.push(composite[start : start + 1007]))
            parts.append(resampler.flush())
            recovered = np.concatenate(parts)
            t16 = np.arange(len(recovered), dtype=np.float64) / 16000.0
            expected_voice = (0.4 * np.sin(2.0 * np.pi * 1000.0 * t16)).astype(np.float32)
            # Residual error after removing voice must be tiny (interference rejected, not folded into 1 kHz).
            err_rms = float(np.sqrt(np.mean((recovered[64:-64] - expected_voice[64:-64]) ** 2)))
            voice_rms = float(np.sqrt(np.mean(expected_voice[64:-64] ** 2)))
            snr_db = 20.0 * np.log10(voice_rms / max(err_rms, 1e-12))
            self.assertGreater(snr_db, 55.0, msg=f"composite SNR too low: {snr_db:.1f} dB")


@unittest.skipUnless(np is not None, "numpy not installed in this interpreter")
class TestSpeechLoudnessNormalization(unittest.TestCase):
    def test_low_volume_far_field_speech_is_gently_boosted_without_pause_bias_or_denoise(self) -> None:
        assert np is not None
        from dictation.audio_prep import LoudnessNormalizationResult, normalize_speech_loudness

        sr = 16000
        # Build a 1.0s synthetic far-field speech segment with vowel formants + delicate high-freq
        # consonant fricative (5.5 kHz burst) at quiet active RMS ~0.015 (-36.5 dBFS).
        t = np.arange(sr, dtype=np.float64) / sr
        raw_speech = (
            0.7 * np.sin(2.0 * np.pi * 220.0 * t)
            + 0.4 * np.sin(2.0 * np.pi * 850.0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 5500.0 * t) * (np.sin(2.0 * np.pi * 3.0 * t) > 0.5)
        )
        raw_speech = (raw_speech / np.sqrt(np.mean(raw_speech ** 2)) * 0.015).astype(np.float32)

        # Surround the 1.0s speech with 2.0s leading silence + 2.0s trailing silence (5.0s total).
        silence = np.zeros(2 * sr, dtype=np.float32)
        padded = np.concatenate([silence, raw_speech, silence])

        res = normalize_speech_loudness(padded, sample_rate=sr)
        self.assertIsInstance(res, LoudnessNormalizationResult)
        self.assertTrue(res.applied)
        self.assertEqual(res.audio.dtype, np.float32)
        self.assertEqual(len(res.audio), len(padded))
        self.assertAlmostEqual(res.rms_before, 0.015, delta=0.002)
        # Boosted toward healthy ASR target (~0.10 / -20 dBFS), NOT over-boosted because of the 4s of pauses!
        self.assertGreater(res.rms_after, 0.08)
        self.assertLess(res.rms_after, 0.14)
        self.assertGreater(res.gain_db, 14.0)
        self.assertLessEqual(res.gain_db, 20.0)
        self.assertFalse(res.peak_limited)

        # Measure boosted speech segment directly: pauses stayed silent and high-freq consonant detail
        # is linearly preserved (no denoise filter smearing!).
        boosted_speech = res.audio[2 * sr : 3 * sr]
        self.assertEqual(float(np.max(np.abs(res.audio[: 2 * sr]))), 0.0)
        corr = float(
            np.dot(boosted_speech, raw_speech)
            / (np.linalg.norm(boosted_speech) * np.linalg.norm(raw_speech))
        )
        self.assertGreater(corr, 0.9999, msg="expected pure linear gain without denoise distortion")

    def test_silence_floor_never_amplifies_empty_digital_silence_or_ambient_noise(self) -> None:
        assert np is not None
        from dictation.audio_prep import normalize_speech_loudness

        sr = 16000
        rng = np.random.default_rng(7)

        # Empty input
        res_empty = normalize_speech_loudness(np.zeros(0, dtype=np.float32), sample_rate=sr)
        self.assertFalse(res_empty.applied)
        self.assertEqual(res_empty.gain_db, 0.0)
        self.assertEqual(res_empty.reason, "empty")
        self.assertEqual(len(res_empty.audio), 0)

        # Pure digital zeros
        zeros = np.zeros(sr, dtype=np.float32)
        res_zero = normalize_speech_loudness(zeros, sample_rate=sr)
        self.assertFalse(res_zero.applied)
        self.assertEqual(res_zero.gain_db, 0.0)
        self.assertEqual(res_zero.reason, "below_silence_floor")
        self.assertTrue(np.array_equal(res_zero.audio, zeros))

        # Very faint ambient room noise (~-66 dBFS / RMS 0.0005 and ~-58 dBFS / RMS 0.0012)
        for rms_level in (0.0002, 0.0005, 0.0012):
            with self.subTest(rms_level=rms_level):
                noise = rng.standard_normal(2 * sr).astype(np.float64)
                noise = (noise / np.sqrt(np.mean(noise ** 2)) * rms_level).astype(np.float32)
                res = normalize_speech_loudness(noise, sample_rate=sr)
                self.assertFalse(res.applied)
                self.assertEqual(res.gain_db, 0.0)
                self.assertFalse(res.peak_limited)
                self.assertEqual(res.reason, "below_silence_floor")
                self.assertTrue(np.array_equal(res.audio, noise))

        # Subtle hardware DC bias with no speech AC energy must NOT be boosted either.
        dc_bias = np.full(sr, 0.005, dtype=np.float32)
        res_dc = normalize_speech_loudness(dc_bias, sample_rate=sr)
        self.assertFalse(res_dc.applied)
        self.assertEqual(res_dc.reason, "below_silence_floor")
        self.assertTrue(np.array_equal(res_dc.audio, dc_bias))

    def test_max_gain_cap_and_smooth_peak_limiter_prevent_clipping_and_over_amplification(self) -> None:
        assert np is not None
        from dictation.audio_prep import DEFAULT_MAX_GAIN_DB, DEFAULT_PEAK_CEILING, normalize_speech_loudness

        sr = 16000
        t = np.arange(sr, dtype=np.float64) / sr

        # Case 1: Very quiet whisper just above silence floor (RMS ~0.0035, -49 dBFS) -> capped at max_gain_db.
        whisper = (np.sin(2.0 * np.pi * 300.0 * t) * (0.0035 * np.sqrt(2.0))).astype(np.float32)
        res_whisper = normalize_speech_loudness(whisper, sample_rate=sr)
        self.assertTrue(res_whisper.applied)
        self.assertAlmostEqual(res_whisper.gain_db, DEFAULT_MAX_GAIN_DB, places=3)
        self.assertEqual(res_whisper.reason, "boosted_gain_capped")
        self.assertLessEqual(float(np.max(np.abs(res_whisper.audio))), DEFAULT_PEAK_CEILING)

        # Case 2: Quiet far-field speech (RMS 0.012) with a sudden loud plosive / desk knock (peak 0.35).
        # Linear +18 dB boost would push peak to ~2.9 (> 1.0); smooth peak limiter must keep it <= 0.89!
        speech = (np.sin(2.0 * np.pi * 320.0 * t) * (0.012 * np.sqrt(2.0))).astype(np.float32)
        spike_t = np.arange(80, dtype=np.float64) / sr
        spike = (0.35 * np.sin(2.0 * np.pi * 250.0 * spike_t) * np.hanning(80)).astype(np.float32)
        speech[4000:4080] += spike
        res_spike = normalize_speech_loudness(speech, sample_rate=sr)
        self.assertTrue(res_spike.applied)
        self.assertTrue(res_spike.peak_limited)
        peak_out = float(np.max(np.abs(res_spike.audio)))
        self.assertLessEqual(peak_out, DEFAULT_PEAK_CEILING)
        self.assertLess(peak_out, 1.0)
        # Speech body away from the spike still reached healthy ASR loudness (~0.08–0.12).
        body_rms = float(np.sqrt(np.mean(res_spike.audio[8000:].astype(np.float64) ** 2)))
        self.assertGreater(body_rms, 0.07)
        # Soft limiter preserves monotonicity across distinct high input peaks (no flat hard-clip plateau).
        high_samples = np.sort(np.abs(res_spike.audio[4000:4080]))[-5:]
        self.assertLess(float(high_samples[-1]), DEFAULT_PEAK_CEILING + 1e-6)
        self.assertGreater(float(high_samples[-1] - high_samples[0]), 0.0)

    def test_normal_near_field_speech_passes_through_untouched_and_prepare_batch_audio_combines_pipeline(self) -> None:
        assert np is not None
        from dictation.audio_prep import PreparedAudio, normalize_speech_loudness, prepare_batch_audio

        sr16 = 16000
        t16 = np.arange(sr16, dtype=np.float64) / sr16
        # Near-field clear speech at RMS 0.12 (-18.4 dBFS) with leading/trailing pauses.
        clear = (np.sin(2.0 * np.pi * 400.0 * t16) * (0.12 * np.sqrt(2.0))).astype(np.float32)
        clear_padded = np.concatenate([np.zeros(sr16, dtype=np.float32), clear, np.zeros(sr16, dtype=np.float32)])

        res = normalize_speech_loudness(clear_padded, sample_rate=sr16)
        self.assertFalse(res.applied)
        self.assertEqual(res.gain_db, 0.0)
        self.assertFalse(res.peak_limited)
        self.assertEqual(res.reason, "already_loud_enough")
        self.assertTrue(np.array_equal(res.audio, clear_padded))

        # prepare_batch_audio: 48 kHz quiet speech + 15 kHz out-of-band interference ->
        # anti-aliased 16 kHz + gentle loudness boost, cleanly rejecting 15 kHz BEFORE measuring loudness!
        t48 = np.arange(48000, dtype=np.float64) / 48000.0
        quiet_voice_48 = (np.sin(2.0 * np.pi * 500.0 * t48) * (0.015 * np.sqrt(2.0))).astype(np.float32)
        ultrasonic_48 = (np.sin(2.0 * np.pi * 15000.0 * t48) * 0.25).astype(np.float32)
        prepared = prepare_batch_audio(quiet_voice_48 + ultrasonic_48, 48000)
        self.assertIsInstance(prepared, PreparedAudio)
        self.assertEqual(prepared.sample_rate, 16000)
        self.assertEqual(len(prepared.audio), 16000)
        self.assertIsNotNone(prepared.loudness)
        assert prepared.loudness is not None
        # Because anti-aliasing ran FIRST, the 0.25 ultrasonic interference did NOT fool loudness detection!
        self.assertTrue(prepared.loudness.applied)
        self.assertAlmostEqual(prepared.loudness.rms_before, 0.015, delta=0.002)
        self.assertGreater(prepared.loudness.rms_after, 0.08)
        self.assertLessEqual(float(np.max(np.abs(prepared.audio))), 0.89)

        # prepare_batch_audio with normalize_loudness=False preserves original level.
        prepared_raw = prepare_batch_audio(quiet_voice_48, 48000, normalize_loudness=False)
        self.assertIsNone(prepared_raw.loudness)
        self.assertAlmostEqual(
            float(np.sqrt(np.mean(prepared_raw.audio[64:-64].astype(np.float64) ** 2))),
            0.015,
            delta=0.001,
        )


@unittest.skipUnless(np is not None, "numpy not installed in this interpreter")
class TestStreamingAndRecorderIntegration(unittest.TestCase):
    def test_streaming_session_uses_continuous_anti_aliased_resampler_and_preserves_live_gain(self) -> None:
        assert np is not None
        from core.asr_server import ASRJobCoordinator, PRIORITY_DICTATION
        from dictation.audio_prep import resample_to_16k as prep_resample_to_16k
        from dictation.streaming import (
            StreamingDictationSession,
            StreamingRuntime,
            resample_to_16k as streaming_resample_to_16k,
        )

        coord = ASRJobCoordinator(
            load_model=lambda: object(),
            unload_model=lambda: None,
            idle_unload_sec=60.0,
            preload_on_start=True,
        )
        coord.start()
        self.addCleanup(coord.stop)
        self.assertTrue(coord.wait_until_loaded(timeout=5.0))

        for sr_in, chunk_sizes in (
            (48000, [1007, 4001, 13007, 19999, 25003, 17000]),
            (44100, [1009, 3511, 12007, 18013, 21011, 15000]),
        ):
            with self.subTest(sr_in=sr_in):
                total_samples = sum(chunk_sizes) + 3333  # include final tail
                t = np.arange(total_samples, dtype=np.float64) / sr_in
                # Quiet 600 Hz speech (RMS ~0.015) + strong 15 kHz out-of-band interference.
                quiet_voice = (np.sin(2.0 * np.pi * 600.0 * t) * (0.015 * np.sqrt(2.0))).astype(np.float32)
                interference = (0.3 * np.sin(2.0 * np.pi * 15000.0 * t)).astype(np.float32)
                full_audio = quiet_voice + interference

                # streaming.resample_to_16k delegates to anti-aliased audio_prep.
                oneshot_streaming = streaming_resample_to_16k(full_audio, sr_in)
                oneshot_prep = prep_resample_to_16k(full_audio, sr_in)
                self.assertEqual(len(oneshot_streaming), len(oneshot_prep))
                self.assertLess(float(np.max(np.abs(oneshot_streaming - oneshot_prep))), 1e-6)

                received_chunks: list[np.ndarray] = []

                class _CaptureState:
                    text = "ok"
                    chunk_id = 0

                def init_streaming(**_kwargs: object) -> _CaptureState:
                    return _CaptureState()

                def feed_audio(pcm: object, state: _CaptureState, model: object = None) -> _CaptureState:
                    assert model is not None
                    received_chunks.append(np.asarray(pcm, dtype=np.float32).copy())
                    state.chunk_id += 1
                    return state

                def finish_streaming(state: _CaptureState, model: object = None) -> _CaptureState:
                    assert model is not None
                    return state

                rt = StreamingRuntime(
                    init_streaming=init_streaming,
                    feed_audio=feed_audio,
                    finish_streaming=finish_streaming,
                )
                session = StreamingDictationSession(
                    coordinator=coord,
                    model_id="m",
                    runtime=rt,
                    chunk_size_sec=0.5,
                    priority=PRIORITY_DICTATION,
                )

                pos = 0
                for sz in chunk_sizes:
                    fut = session.push_audio(full_audio[pos : pos + sz], sr_in)
                    pos += sz
                    if fut is not None:
                        fut.result(timeout=5.0)

                tail_16k = session.prepare_finalize(full_audio[pos:], sr_in)
                res = coord.submit(
                    lambda m: session.finalize_on_worker(m, tail_16k, batch_transcribe=lambda _m: "batch"),
                    priority=PRIORITY_DICTATION,
                ).result(timeout=5.0)
                self.assertTrue(res.used_streaming)

                streamed_all = np.concatenate(received_chunks)
                self.assertEqual(len(streamed_all), len(oneshot_prep))
                max_diff = float(np.max(np.abs(streamed_all - oneshot_prep)))
                self.assertLess(max_diff, 1e-5, msg=f"streaming session waveform drift: {max_diff}")

                # Streaming keeps original gain (no live gain pumping on quiet 0.015 RMS speech).
                streamed_rms = float(np.sqrt(np.mean(streamed_all[64:-64].astype(np.float64) ** 2)))
                self.assertAlmostEqual(streamed_rms, 0.015, delta=0.002)

    def test_recorder_resample_uses_anti_aliased_audio_prep(self) -> None:
        assert np is not None
        from dictation import recorder

        t48 = np.arange(48000, dtype=np.float64) / 48000.0
        tone_15k = np.sin(2.0 * np.pi * 15000.0 * t48).astype(np.float32)
        out = recorder._resample(tone_15k, 48000, 16000)
        self.assertEqual(len(out), 16000)
        rms_in = float(np.sqrt(np.mean(tone_15k[256:-256].astype(np.float64) ** 2)))
        rms_out = float(np.sqrt(np.mean(out[64:-64].astype(np.float64) ** 2)))
        atten_db = 20.0 * np.log10(max(rms_out / rms_in, 1e-12))
        self.assertLess(atten_db, -60.0, msg=f"recorder._resample failed anti-aliasing: {atten_db:.1f} dB")

    def test_flat_directory_deployment_install_sh_and_app_batch_wiring(self) -> None:
        assert np is not None
        import ast
        from pathlib import Path
        import shutil
        import subprocess
        import sys
        import tempfile

        repo_root = Path(__file__).resolve().parent.parent

        # 1. install.sh copies dictation/audio_prep.py flat into $DICTATION_DIR.
        install_sh = (repo_root / "install.sh").read_text(encoding="utf-8")
        self.assertIn(
            'copy_file "$REPO_DIR/dictation/audio_prep.py" "$DICTATION_DIR/audio_prep.py"',
            install_sh,
        )

        # 2. Flat-copied audio_prep.py + streaming.py import and interoperate cleanly without package paths or scipy.
        with tempfile.TemporaryDirectory() as tmp:
            flat_dir = Path(tmp) / "flat"
            flat_dir.mkdir()
            shutil.copy2(repo_root / "dictation" / "audio_prep.py", flat_dir / "audio_prep.py")
            shutil.copy2(repo_root / "dictation" / "streaming.py", flat_dir / "streaming.py")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    (
                        f"import sys; sys.modules['scipy'] = None; sys.path.insert(0, {str(flat_dir)!r}); "
                        "import numpy as np, audio_prep, streaming; "
                        "assert streaming._audio_prep is audio_prep; "
                        "r = audio_prep.ContinuousResampler(48000, 16000); "
                        "x = np.zeros(4801, dtype=np.float32); "
                        "out = np.concatenate([r.push(x[:1]), r.push(x[1:1007]), r.push(x[1007:]), r.flush()]); "
                        "assert len(out) == 1601; "
                        "res = audio_prep.normalize_speech_loudness(out, sample_rate=16000); "
                        "assert not res.applied"
                    ),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

        # 3. dictation/app.py imports audio_prep (dual-import safe) and invokes prepare_batch_audio in _run_dictation_job.
        app_src = (repo_root / "dictation" / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(app_src)
        self.assertIn("audio_prep", app_src)
        calls_in_job: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == "Dictation":
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "_run_dictation_job":
                        for sub in ast.walk(item):
                            if isinstance(sub, ast.Call):
                                if isinstance(sub.func, ast.Name):
                                    calls_in_job.add(sub.func.id)
                                elif isinstance(sub.func, ast.Attribute):
                                    calls_in_job.add(sub.func.attr)
        self.assertIn("prepare_batch_audio", calls_in_job)







if __name__ == "__main__":
    unittest.main()
