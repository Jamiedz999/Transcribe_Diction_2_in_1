"""Tests for streaming voice dictation, HUD live caption windowing, and fallback behavior."""
from __future__ import annotations

from dataclasses import dataclass, field
import io
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest

from core.asr_server import ASRJobCoordinator, PRIORITY_DICTATION, PRIORITY_EXTERNAL
from core.llm_proofread import LLMConfig, OpenAICompatibleClient
from dictation.postprocess import postprocess_utterance
from dictation.streaming import (
    StreamingDictationSession,
    StreamingFinalizeResult,
    StreamingRuntime,
    compute_hud_width,
    format_hud_caption,
    load_mlx_streaming_runtime,
    resample_to_16k,
)

try:
    import numpy as np
except ImportError:  # pragma: no cover - system python3 without numpy
    np = None  # type: ignore[assignment]


class TestHudCaptionWindowing(unittest.TestCase):
    def test_empty_or_whitespace_returns_placeholder_and_short_text_is_preserved(self) -> None:
        self.assertEqual(format_hud_caption(""), "录音中")
        self.assertEqual(format_hud_caption("   \n\t  "), "录音中")
        self.assertEqual(format_hud_caption("你好，世界"), "你好，世界")
        self.assertEqual(format_hud_caption("hello\n  world"), "hello world")

    def test_long_cjk_caption_shows_trailing_portion_with_leading_ellipsis_within_cap(self) -> None:
        long_zh = "这是一段非常非常长的实时语音输入测试内容用来验证悬浮字幕窗口只显示尾部文字而不会遮挡屏幕"
        caption = format_hud_caption(long_zh, max_display_units=24)
        self.assertTrue(caption.startswith("…"), msg=f"expected leading ellipsis: {caption!r}")
        self.assertTrue(long_zh.endswith(caption[1:]), msg=f"expected trailing suffix: {caption!r}")
        # Each CJK char is 2 units; ellipsis is 2 units -> max 11 CJK chars + ellipsis <= 24 units.
        self.assertLessEqual(len(caption[1:]) * 2 + 2, 24)
        self.assertGreaterEqual(len(caption[1:]), 10)

    def test_long_english_caption_trims_to_clean_word_boundary_with_ellipsis(self) -> None:
        long_en = "please help me review the streaming dictation implementation and verify fallback behavior"
        caption = format_hud_caption(long_en, max_display_units=36)
        self.assertTrue(caption.startswith("…"))
        body = caption[1:]
        self.assertTrue(long_en.endswith(body), msg=f"expected suffix, got {caption!r}")
        # Must not start mid-word (character immediately before body in long_en should be space).
        prefix = long_en[: len(long_en) - len(body)]
        self.assertTrue(prefix.endswith(" "), msg=f"cut mid-word: prefix={prefix!r}, body={body!r}")
        self.assertLessEqual(len(caption), 36)

    def test_monotonic_width_expands_smoothly_without_shrinking_or_exceeding_cap(self) -> None:
        w1 = compute_hud_width(60.0, prev_width=None, min_width=140, max_width=520, monotonic=True, step=24)
        self.assertEqual(w1, 140)

        # Grows cleanly in quantized steps.
        w2 = compute_hud_width(180.0, prev_width=w1, min_width=140, max_width=520, monotonic=True, step=24)
        self.assertGreater(w2, w1)
        self.assertLessEqual(w2, 520)

        # Slightly shorter partial rewrite must NOT shrink the HUD (prevents horizontal jitter).
        w3 = compute_hud_width(155.0, prev_width=w2, min_width=140, max_width=520, monotonic=True, step=24)
        self.assertEqual(w3, w2)

        # Very long text caps at max_width.
        w4 = compute_hud_width(900.0, prev_width=w3, min_width=140, max_width=520, monotonic=True, step=24)
        self.assertEqual(w4, 520)

        # Non-monotonic mode (status flash) can shrink back down normally.
        w5 = compute_hud_width(50.0, prev_width=w4, min_width=140, max_width=520, monotonic=False)
        self.assertEqual(w5, 140)


@unittest.skipUnless(np is not None, "numpy not installed in this interpreter")
class TestResamplingAndRecorderIncrementalRead(unittest.TestCase):
    def test_resample_to_16k_handles_48k_44k_16k_and_empty_in_memory(self) -> None:
        assert np is not None
        # 48kHz 0.5s 440Hz sine wave -> 16kHz 8000 samples
        t48 = np.arange(24000, dtype=np.float32) / 48000.0
        sig48 = np.sin(2.0 * np.pi * 440.0 * t48).astype(np.float32)
        out16 = resample_to_16k(sig48, 48000)
        self.assertEqual(out16.dtype, np.float32)
        self.assertEqual(len(out16), 8000)
        # Check waveform correlation against reference 16kHz sine wave
        t16 = np.arange(8000, dtype=np.float32) / 16000.0
        ref16 = np.sin(2.0 * np.pi * 440.0 * t16).astype(np.float32)
        corr = float(np.dot(out16, ref16) / (np.linalg.norm(out16) * np.linalg.norm(ref16)))
        self.assertGreater(corr, 0.99)

        # 44.1kHz 1.0s -> 16000 samples
        sig44 = np.ones(44100, dtype=np.float32) * 0.25
        out44 = resample_to_16k(sig44, 44100)
        self.assertEqual(out44.dtype, np.float32)
        self.assertEqual(len(out44), 16000)
        self.assertAlmostEqual(float(np.mean(out44)), 0.25, places=4)

        # 16kHz passthrough
        sig16 = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        same = resample_to_16k(sig16, 16000)
        self.assertEqual(same.dtype, np.float32)
        self.assertTrue(np.allclose(same, sig16))

        # Empty array
        empty = resample_to_16k(np.zeros(0, dtype=np.float32), 48000)
        self.assertEqual(len(empty), 0)
        self.assertEqual(empty.dtype, np.float32)

    def test_chunks_and_recorders_read_incrementally_without_losing_full_buffer_on_take(self) -> None:
        assert np is not None
        from dictation.recorder import HybridRecorder, RawRecorder, VoiceProcessingRecorder, _Chunks

        chunks = _Chunks()
        a = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        b = np.array([0.4, 0.5], dtype=np.float32)
        c = np.array([0.6, 0.7, 0.8, 0.9], dtype=np.float32)

        chunks.add(a, 48000)
        part1, sr1, cur1 = chunks.read_from(0)
        self.assertEqual(sr1, 48000)
        self.assertEqual(cur1, 1)
        self.assertTrue(np.allclose(part1, a))

        # Reading again with same cursor returns empty until new frames arrive.
        empty, sr_empty, cur_same = chunks.read_from(cur1)
        self.assertEqual(len(empty), 0)
        self.assertEqual(sr_empty, 48000)
        self.assertEqual(cur_same, cur1)

        chunks.add(b, 48000)
        chunks.add(c, 48000)
        part2, sr2, cur2 = chunks.read_from(cur1)
        self.assertEqual(sr2, 48000)
        self.assertEqual(cur2, 3)
        self.assertTrue(np.allclose(part2, np.concatenate([b, c])))

        # Full take() must STILL contain all three frames a + b + c for fallback!
        full, t0 = chunks.take()
        self.assertIsNotNone(t0)
        self.assertTrue(np.allclose(full, np.concatenate([a, b, c])))

        # RawRecorder.read_new delegates cleanly.
        raw = RawRecorder()
        raw.sr = 48000
        raw.chunks.add(a, 48000)
        r_audio, r_sr, r_cur = raw.read_new(0)
        self.assertEqual(r_sr, 48000)
        self.assertEqual(r_cur, 1)
        self.assertTrue(np.allclose(r_audio, a))

        # HybridRecorder reads from raw when cold, and from vp when warm.
        cold_hybrid = HybridRecorder()
        cold_hybrid.raw.sr = 48000
        cold_hybrid.raw.chunks.add(b, 48000)
        h_audio, h_sr, h_cur = cold_hybrid.read_new(0)
        self.assertEqual(h_sr, 48000)
        self.assertEqual(h_cur, 1)
        self.assertTrue(np.allclose(h_audio, b))

        warm_hybrid = HybridRecorder()
        vp = VoiceProcessingRecorder()
        vp.sr = 48000
        vp.chunks.add(c, 48000)
        warm_hybrid.vp = vp
        warm_hybrid.warm = True
        warm_hybrid.sr = 48000
        w_audio, w_sr, w_cur = warm_hybrid.read_new(0)
        self.assertEqual(w_sr, 48000)
        self.assertEqual(w_cur, 1)
        self.assertTrue(np.allclose(w_audio, c))

    def test_chunks_read_from_matches_take_cumulative_timeline_without_drift(self) -> None:
        assert np is not None
        from dictation.recorder import _Chunks

        sr = 1000  # 1 sample = 1ms for exact deterministic timeline math
        chunks = _Chunks()
        chunks.sr = sr

        # Each frame is 100ms (100 samples), separated by 20ms (< GAP_FILL_MIN_SEC=30ms) jitter.
        # Frame 0: [1.000, 1.100) arrival=1.100 -> t0=1.000, pos=100
        # Frame 1: [1.120, 1.220) arrival=1.220 -> gap=0.020 (<= 0.030, no fill yet), pos=200
        # Frame 2: [1.240, 1.340) arrival=1.340 -> cumulative gap=1.240 - 1.200 = 0.040 (> 0.030 -> fill 40 samples!)
        # Frame 3: [1.340, 1.440) arrival=1.440 -> gap=0.000, pos=440
        f0 = np.full(100, 0.1, dtype=np.float32)
        f1 = np.full(100, 0.2, dtype=np.float32)
        f2 = np.full(100, 0.3, dtype=np.float32)
        f3 = np.full(100, 0.4, dtype=np.float32)

        incremental_parts: list[np.ndarray] = []
        cursor = 0
        for arrival, frame in ((1.100, f0), (1.220, f1), (1.340, f2), (1.440, f3)):
            chunks.frames.append((arrival, frame))
            part, out_sr, cursor = chunks.read_from(cursor)
            self.assertEqual(out_sr, sr)
            incremental_parts.append(part)

        streamed = np.concatenate(incremental_parts)
        taken, t0 = chunks.take()
        self.assertAlmostEqual(t0 or 0.0, 1.0, places=6)
        self.assertEqual(len(taken), 440)
        self.assertEqual(len(streamed), len(taken))
        self.assertTrue(np.array_equal(streamed, taken))

    def test_recorder_streaming_supported_disables_streaming_for_cold_hybrid_only(self) -> None:
        from dictation.recorder import HybridRecorder, RawRecorder, VoiceProcessingRecorder
        from dictation.streaming import should_start_streaming

        raw = RawRecorder()
        vp = VoiceProcessingRecorder()
        cold_hybrid = HybridRecorder()
        warm_hybrid = HybridRecorder()
        warm_hybrid.vp = vp
        warm_hybrid.warm = True

        self.assertTrue(raw.streaming_supported)
        self.assertTrue(vp.streaming_supported)
        self.assertFalse(cold_hybrid.streaming_supported)
        self.assertTrue(warm_hybrid.streaming_supported)

        self.assertTrue(should_start_streaming(True, raw))
        self.assertTrue(should_start_streaming(True, vp))
        self.assertFalse(should_start_streaming(True, cold_hybrid))
        self.assertTrue(should_start_streaming(True, warm_hybrid))
        self.assertFalse(should_start_streaming(False, warm_hybrid))
        self.assertFalse(should_start_streaming(False, raw))


@dataclass
class _FakeStreamState:
    context: str
    chunk_size_samples: int
    sample_rate: int
    reuse_window_prefix: bool
    commit_at_silence: bool
    buffer: list[float] = field(default_factory=list)
    decoded_samples: int = 0
    chunk_id: int = 0
    text: str = ""
    stable_text: str = ""


def _make_fake_runtime(
    *,
    fail_on_feed_call: int | None = None,
    fail_on_finish: bool = False,
    feed_delay_sec: float = 0.0,
) -> tuple[StreamingRuntime, dict[str, object]]:
    """Build a deterministic fake streaming runtime mimicking mlx_qwen3_asr.streaming."""
    calls: dict[str, object] = {
        "init_kwargs": [],
        "feed_lengths": [],
        "finish_buffer_lengths": [],
        "feed_count": 0,
    }

    def _to_list(pcm: object) -> list[float]:
        if hasattr(pcm, "tolist"):
            return list(pcm.tolist())  # type: ignore[union-attr]
        return list(pcm)  # type: ignore[arg-type]

    def init_streaming(**kwargs: object) -> _FakeStreamState:
        calls["init_kwargs"].append(dict(kwargs))  # type: ignore[union-attr]
        sr = int(kwargs.get("sample_rate", 16000))  # type: ignore[arg-type]
        chunk_sec = float(kwargs.get("chunk_size_sec", 1.2))  # type: ignore[arg-type]
        return _FakeStreamState(
            context=str(kwargs.get("context", "")),
            chunk_size_samples=int(round(chunk_sec * sr)),
            sample_rate=sr,
            reuse_window_prefix=bool(kwargs.get("reuse_window_prefix", False)),
            commit_at_silence=bool(kwargs.get("commit_at_silence", False)),
        )

    def feed_audio(pcm: object, state: _FakeStreamState, model: object = None) -> _FakeStreamState:
        assert model is not None
        calls["feed_count"] = int(calls["feed_count"]) + 1  # type: ignore[arg-type]
        if feed_delay_sec > 0:
            time.sleep(feed_delay_sec)
        if fail_on_feed_call is not None and calls["feed_count"] == fail_on_feed_call:
            raise RuntimeError("simulated streaming feed failure")
        samples = _to_list(pcm)
        calls["feed_lengths"].append(len(samples))  # type: ignore[union-attr]
        state.buffer.extend(samples)
        while len(state.buffer) >= state.chunk_size_samples:
            state.buffer = state.buffer[state.chunk_size_samples :]
            state.decoded_samples += state.chunk_size_samples
            state.chunk_id += 1
            state.text = f"嗯，第{state.chunk_id}段实时语音内容"
            state.stable_text = state.text
        return state

    def finish_streaming(state: _FakeStreamState, model: object = None) -> _FakeStreamState:
        assert model is not None
        if fail_on_finish:
            raise RuntimeError("simulated streaming finish failure")
        tail_len = len(state.buffer)
        calls["finish_buffer_lengths"].append(tail_len)  # type: ignore[union-attr]
        state.decoded_samples += tail_len
        state.buffer = []
        state.chunk_id += 1
        if state.text:
            state.text = state.text + "收尾完成"
        else:
            state.text = "短句收尾完成"
        state.stable_text = state.text
        return state

    rt = StreamingRuntime(
        init_streaming=init_streaming,
        feed_audio=feed_audio,
        finish_streaming=finish_streaming,
        dtype="float16",
    )
    return rt, calls


def _make_audio(num_samples: int, value: float = 0.1) -> object:
    if np is not None:
        return np.full(num_samples, value, dtype=np.float32)
    return [value] * num_samples


class TestStreamingDictationSession(unittest.TestCase):
    def _make_coordinator(self) -> ASRJobCoordinator:
        coord = ASRJobCoordinator(
            load_model=lambda: object(),
            unload_model=lambda: None,
            idle_unload_sec=60.0,
            preload_on_start=True,
        )
        coord.start()
        self.addCleanup(coord.stop)
        self.assertTrue(coord.wait_until_loaded(timeout=5.0))
        return coord

    def test_streaming_session_feeds_chunks_incrementally_emits_partials_and_logs_separate_timings(self) -> None:
        coord = self._make_coordinator()
        rt, calls = _make_fake_runtime()
        partials: list[str] = []
        partial_evt = threading.Event()

        def on_partial(text: str) -> None:
            partials.append(text)
            if len(partials) >= 2:
                partial_evt.set()

        log_buf = io.StringIO()
        logger = logging.getLogger("test.streaming.timings")
        logger.handlers.clear()
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.addHandler(logging.StreamHandler(log_buf))

        session = StreamingDictationSession(
            coordinator=coord,
            model_id="moona3k/mlx-qwen3-asr-1.7b-8bit",
            context="Qwen Claude",
            runtime=rt,
            chunk_size_sec=1.0,
            on_partial=on_partial,
            priority=PRIORITY_DICTATION,
            logger=logger,
        )

        # Feed 48kHz audio incrementally: 0.5s (buffered), +0.6s (triggers chunk 1), +1.0s (triggers chunk 2).
        fut0 = session.push_audio(_make_audio(24000), 48000)
        self.assertIsNone(fut0)  # Below 1.0s chunk threshold (8000 < 16000)

        fut1 = session.push_audio(_make_audio(28800), 48000)
        self.assertIsNotNone(fut1)
        assert fut1 is not None
        fut1.result(timeout=5.0)

        fut2 = session.push_audio(_make_audio(48000), 48000)
        self.assertIsNotNone(fut2)
        assert fut2 is not None
        fut2.result(timeout=5.0)
        self.assertTrue(partial_evt.wait(timeout=2.0))
        self.assertGreaterEqual(len(partials), 2)
        self.assertEqual(partials[0], "嗯，第1段实时语音内容")
        self.assertEqual(partials[1], "嗯，第2段实时语音内容")

        # Verify init_streaming was called at 16kHz with prefix reuse and silence commit enabled.
        init_kwargs = calls["init_kwargs"][0]  # type: ignore[index]
        self.assertEqual(init_kwargs["sample_rate"], 16000)
        self.assertTrue(init_kwargs["reuse_window_prefix"])
        self.assertTrue(init_kwargs["commit_at_silence"])
        self.assertEqual(init_kwargs["context"], "Qwen Claude")

        # Stop with a short 0.4s tail at 48kHz (6400 samples at 16kHz).
        batch_called = False

        def batch_transcribe(_model: object) -> str:
            nonlocal batch_called
            batch_called = True
            return "batch-should-not-run"

        tail_16k = session.prepare_finalize(_make_audio(19200), 48000)
        fin_fut = coord.submit(
            lambda m: session.finalize_on_worker(
                m, tail_16k, batch_transcribe=batch_transcribe, audio_duration_sec=2.5
            ),
            priority=PRIORITY_DICTATION,
        )
        res: StreamingFinalizeResult = fin_fut.result(timeout=5.0)
        self.assertTrue(res.used_streaming)
        self.assertFalse(batch_called)
        self.assertIsNone(res.fallback_reason)
        self.assertEqual(res.raw_text, "嗯，第2段实时语音内容收尾完成")
        self.assertGreaterEqual(res.chunks_processed, 3)
        self.assertGreaterEqual(res.finalize_sec, 0.0)
        # Remaining tail fed to finish_streaming was strictly smaller than full audio (2.5s = 40000 samples).
        self.assertLess(calls["finish_buffer_lengths"][0], 16000)  # type: ignore[index]

        # Hand finalized transcript to existing local cleanup + optional LLM proofreading pipeline.
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "llm.json"
            cfg_file.write_text(
                json.dumps({"base_url": "https://api.example.com/v1", "api_key": "k", "model": "m"}),
                encoding="utf-8",
            )

            def make_client(cfg: LLMConfig) -> OpenAICompatibleClient:
                return OpenAICompatibleClient(
                    cfg,
                    http_post=lambda _u, _h, _b, _t: {
                        "choices": [{"message": {"content": '{"text": "第2段实时语音内容，收尾完成。"}'}}]
                    },
                )

            post = postprocess_utterance(
                res.raw_text,
                hotwords=["Qwen"],
                llm_enabled=True,
                app_name="Notes",
                config_path=cfg_file,
                env={},
                client_factory=make_client,
                logger=logger,
            )
            self.assertEqual(post.final_text, "第2段实时语音内容，收尾完成。")
            self.assertTrue(post.used_llm)

        logs = log_buf.getvalue()
        self.assertIn("流式收尾用时", logs)
        self.assertIn("大模型校对（用时", logs)

    def test_busy_coordinator_falls_back_to_batch_without_dropping_speech(self) -> None:
        coord = self._make_coordinator()
        rt, calls = _make_fake_runtime()

        cli_started = threading.Event()
        cli_release = threading.Event()

        def cli_job(_model: object) -> str:
            cli_started.set()
            cli_release.wait(timeout=5.0)
            return "cli-done"

        cli_fut = coord.submit(cli_job, priority=PRIORITY_EXTERNAL)
        self.assertTrue(cli_started.wait(timeout=5.0))
        self.assertTrue(coord.busy)

        session = StreamingDictationSession(
            coordinator=coord,
            model_id="moona3k/mlx-qwen3-asr-1.7b-8bit",
            runtime=rt,
            chunk_size_sec=1.0,
            priority=PRIORITY_DICTATION,
        )
        self.assertFalse(session.active)
        self.assertEqual(session.fallback_reason, "worker_busy")
        self.assertIsNone(session.push_audio(_make_audio(48000), 48000))
        self.assertEqual(calls["init_kwargs"], [])

        # Release CLI job; finalize runs whole-utterance batch fallback without losing speech.
        tail = session.prepare_finalize(_make_audio(16000), 48000)
        cli_release.set()
        self.assertEqual(cli_fut.result(timeout=5.0), "cli-done")

        fin_res = coord.submit(
            lambda m: session.finalize_on_worker(
                m, tail, batch_transcribe=lambda _m: "整段回退识别结果"
            ),
            priority=PRIORITY_DICTATION,
        ).result(timeout=5.0)
        self.assertFalse(fin_res.used_streaming)
        self.assertEqual(fin_res.fallback_reason, "worker_busy")
        self.assertEqual(fin_res.raw_text, "整段回退识别结果")

    def test_missing_or_incomplete_streaming_runtime_falls_back_to_batch(self) -> None:
        # Missing module
        self.assertIsNone(load_mlx_streaming_runtime(import_fn=lambda _name: (_ for _ in ()).throw(ImportError("no mlx"))))
        # Incomplete module lacking finish_streaming
        incomplete = types.SimpleNamespace(init_streaming=lambda: None, feed_audio=lambda: None)
        self.assertIsNone(load_mlx_streaming_runtime(import_fn=lambda name: incomplete if "streaming" in name else None))

        coord = self._make_coordinator()
        session = StreamingDictationSession(
            coordinator=coord,
            model_id="moona3k/mlx-qwen3-asr-1.7b-8bit",
            runtime=None,
            chunk_size_sec=1.0,
        )
        self.assertFalse(session.active)
        self.assertEqual(session.fallback_reason, "streaming_runtime_unavailable")
        tail = session.prepare_finalize(_make_audio(16000), 48000)
        res = coord.submit(
            lambda m: session.finalize_on_worker(
                m, tail, batch_transcribe=lambda _m: "无流式支持回退结果"
            ),
            priority=PRIORITY_DICTATION,
        ).result(timeout=5.0)
        self.assertFalse(res.used_streaming)
        self.assertEqual(res.fallback_reason, "streaming_runtime_unavailable")
        self.assertEqual(res.raw_text, "无流式支持回退结果")

    def test_mid_stream_and_finalize_errors_fall_back_and_abort_suppresses_partials(self) -> None:
        coord = self._make_coordinator()

        # Case A: mid-stream feed_audio failure falls back cleanly to batch transcription.
        rt_fail_feed, _ = _make_fake_runtime(fail_on_feed_call=1)
        s1 = StreamingDictationSession(
            coordinator=coord,
            model_id="m",
            runtime=rt_fail_feed,
            chunk_size_sec=1.0,
        )
        f1 = s1.push_audio(_make_audio(48000), 48000)
        assert f1 is not None
        self.assertIsNone(f1.result(timeout=5.0))
        self.assertFalse(s1.active)
        self.assertIn("streaming_error", s1.fallback_reason or "")
        tail1 = s1.prepare_finalize(_make_audio(16000), 48000)
        res1 = coord.submit(
            lambda m: s1.finalize_on_worker(m, tail1, batch_transcribe=lambda _m: "流式报错后整段回退"),
            priority=PRIORITY_DICTATION,
        ).result(timeout=5.0)
        self.assertFalse(res1.used_streaming)
        self.assertEqual(res1.raw_text, "流式报错后整段回退")

        # Case B: finish_streaming failure falls back on the same worker turn.
        rt_fail_fin, _ = _make_fake_runtime(fail_on_finish=True)
        s2 = StreamingDictationSession(
            coordinator=coord,
            model_id="m",
            runtime=rt_fail_fin,
            chunk_size_sec=1.0,
        )
        f2 = s2.push_audio(_make_audio(48000), 48000)
        assert f2 is not None
        f2.result(timeout=5.0)
        tail2 = s2.prepare_finalize(_make_audio(16000), 48000)
        res2 = coord.submit(
            lambda m: s2.finalize_on_worker(m, tail2, batch_transcribe=lambda _m: "收尾报错后整段回退"),
            priority=PRIORITY_DICTATION,
        ).result(timeout=5.0)
        self.assertFalse(res2.used_streaming)
        self.assertIn("finalize_error", res2.fallback_reason or "")
        self.assertEqual(res2.raw_text, "收尾报错后整段回退")

        # Case C: abort() suppresses late partial callbacks from in-flight chunks.
        late_partials: list[str] = []
        rt_slow, _ = _make_fake_runtime(feed_delay_sec=0.15)
        s3 = StreamingDictationSession(
            coordinator=coord,
            model_id="m",
            runtime=rt_slow,
            chunk_size_sec=1.0,
            on_partial=late_partials.append,
        )
        f3 = s3.push_audio(_make_audio(48000), 48000)
        assert f3 is not None
        s3.abort()
        f3.result(timeout=5.0)
        self.assertEqual(late_partials, [])

    def test_cold_model_buffers_until_loaded_and_finalizes_without_dropping_audio(self) -> None:
        release_load = threading.Event()
        coord = ASRJobCoordinator(
            load_model=lambda: (release_load.wait(timeout=5.0), object())[1],
            unload_model=lambda: None,
            idle_unload_sec=60.0,
            preload_on_start=False,
        )
        coord.start()
        self.addCleanup(coord.stop)

        rt, calls = _make_fake_runtime()
        session = StreamingDictationSession(
            coordinator=coord,
            model_id="m",
            runtime=rt,
            chunk_size_sec=1.0,
        )
        # While model is unloaded, push_audio buffers 16kHz audio without submitting yet.
        self.assertFalse(coord.model_loaded)
        self.assertIsNone(session.push_audio(_make_audio(48000), 48000))
        self.assertEqual(calls["feed_count"], 0)

        # User finishes speaking before preload finishes: finalize decodes full buffered + tail audio once loaded.
        tail = session.prepare_finalize(_make_audio(24000), 48000)
        self.assertEqual(len(tail), 24000)  # 16000 buffered + 8000 tail at 16kHz
        release_load.set()
        res = coord.submit(
            lambda m: session.finalize_on_worker(m, tail, batch_transcribe=lambda _m: "batch"),
            priority=PRIORITY_DICTATION,
        ).result(timeout=5.0)
        self.assertTrue(res.used_streaming)
        self.assertEqual(res.raw_text, "嗯，第1段实时语音内容收尾完成")

    def test_real_mlx_streaming_runtime_detected_when_installed(self) -> None:
        try:
            import mlx_qwen3_asr.streaming  # noqa: F401
        except ImportError:
            self.skipTest("mlx_qwen3_asr not installed in this interpreter")
        rt = load_mlx_streaming_runtime()
        self.assertIsNotNone(rt)
        assert rt is not None
        self.assertTrue(callable(rt.init_streaming))
        self.assertTrue(callable(rt.feed_audio))
        self.assertTrue(callable(rt.finish_streaming))

    def test_standalone_flat_directory_imports_streaming_cleanly(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            flat_dir = Path(tmp) / "standalone"
            flat_dir.mkdir()
            shutil.copy2(repo_root / "dictation" / "streaming.py", flat_dir / "streaming.py")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    (
                        f"import sys; sys.path.insert(0, {str(flat_dir)!r}); "
                        "import streaming; "
                        "assert streaming.format_hud_caption('') == '录音中'; "
                        "assert streaming.compute_hud_width(100, monotonic=True) >= 140"
                    ),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_install_script_copies_streaming_module_for_dictation(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        install_sh = (repo_root / "install.sh").read_text(encoding="utf-8")
        self.assertIn('copy_file "$REPO_DIR/dictation/streaming.py" "$DICTATION_DIR/streaming.py"', install_sh)

    def test_lazy_runtime_provider_resolves_only_on_worker_thread_and_handles_unavailable(self) -> None:
        coord = self._make_coordinator()
        rt, calls = _make_fake_runtime()
        caller_tid = threading.get_ident()
        provider_tids: list[int] = []

        def provider() -> StreamingRuntime | None:
            provider_tids.append(threading.get_ident())
            return rt

        session = StreamingDictationSession(
            coordinator=coord,
            model_id="m",
            runtime=None,
            runtime_provider=provider,
            chunk_size_sec=1.0,
        )
        # Must NOT resolve MLX streaming runtime on the caller/main thread!
        self.assertEqual(provider_tids, [])
        self.assertTrue(session.active)

        fut = session.push_audio(_make_audio(48000), 48000)
        self.assertIsNotNone(fut)
        assert fut is not None
        fut.result(timeout=5.0)
        self.assertEqual(len(provider_tids), 1)
        self.assertNotEqual(provider_tids[0], caller_tid)
        self.assertEqual(calls["feed_count"], 1)

        tail = session.prepare_finalize(_make_audio(16000), 48000)
        res = coord.submit(
            lambda m: session.finalize_on_worker(m, tail, batch_transcribe=lambda _m: "batch"),
            priority=PRIORITY_DICTATION,
        ).result(timeout=5.0)
        self.assertTrue(res.used_streaming)
        self.assertEqual(res.raw_text, "嗯，第1段实时语音内容收尾完成")

        # Provider returning None on worker thread falls back cleanly to batch transcription.
        unavailable_calls: list[int] = []

        def missing_provider() -> StreamingRuntime | None:
            unavailable_calls.append(threading.get_ident())
            return None

        session2 = StreamingDictationSession(
            coordinator=coord,
            model_id="m",
            runtime=None,
            runtime_provider=missing_provider,
            chunk_size_sec=1.0,
        )
        self.assertEqual(unavailable_calls, [])
        tail2 = session2.prepare_finalize(_make_audio(16000), 48000)
        res2 = coord.submit(
            lambda m: session2.finalize_on_worker(m, tail2, batch_transcribe=lambda _m: "懒加载回退结果"),
            priority=PRIORITY_DICTATION,
        ).result(timeout=5.0)
        self.assertEqual(len(unavailable_calls), 1)
        self.assertNotEqual(unavailable_calls[0], caller_tid)
        self.assertFalse(res2.used_streaming)
        self.assertEqual(res2.fallback_reason, "streaming_runtime_unavailable")
        self.assertEqual(res2.raw_text, "懒加载回退结果")

    def test_dictation_app_defers_mlx_streaming_runtime_to_worker_gates_cold_hybrid_and_deduplicates_close(self) -> None:
        import ast

        repo_root = Path(__file__).resolve().parent.parent
        source = (repo_root / "dictation" / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(source)

        def _method_calls(class_name: str, method_name: str) -> set[str]:
            names: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef) and node.name == class_name:
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef) and item.name == method_name:
                            for sub in ast.walk(item):
                                if isinstance(sub, ast.Call):
                                    if isinstance(sub.func, ast.Name):
                                        names.add(sub.func.id)
                                    elif isinstance(sub.func, ast.Attribute):
                                        names.add(sub.func.attr)
            return names

        # 1. Dictation.__init__ must never import MLX on the AppKit main thread.
        init_calls = _method_calls("Dictation", "__init__")
        self.assertNotIn("load_mlx_streaming_runtime", init_calls)

        # 2. Dictation._load_model resolves streaming runtime on the asr-worker thread.
        load_calls = _method_calls("Dictation", "_load_model")
        self.assertTrue(
            "load_mlx_streaming_runtime" in load_calls
            or "_resolve_streaming_runtime_on_worker" in load_calls,
            msg=f"Expected _load_model to resolve streaming runtime, saw calls: {sorted(load_calls)}",
        )

        # 3. Dictation._do_start gates streaming on recorder support (e.g. cold HybridRecorder).
        start_calls = _method_calls("Dictation", "_do_start")
        self.assertIn("should_start_streaming", start_calls)

        # 4. MenuController.selectLLMProfile_ must not call close_dictation_llm_client() redundantly.
        select_calls = _method_calls("MenuController", "selectLLMProfile_")
        self.assertIn("set_active_llm_profile", select_calls)
        self.assertNotIn("close_dictation_llm_client", select_calls)

    def test_context_provider_resolves_dynamic_hotwords_on_worker_without_blocking_init(self) -> None:
        coord = self._make_coordinator()
        rt, calls = _make_fake_runtime()
        provider_calls: list[int] = []
        dynamic_ready = {"value": False}

        def provider() -> str:
            provider_calls.append(threading.get_ident())
            return "PyTorch Qwen3-ASR ProjectOrion" if dynamic_ready["value"] else "PyTorch"

        session = StreamingDictationSession(
            coordinator=coord,
            model_id="m",
            context="PyTorch",
            context_provider=provider,
            runtime=rt,
            chunk_size_sec=1.0,
        )
        # Must NOT call context_provider during __init__ (before OCR finishes).
        self.assertEqual(provider_calls, [])

        # Dynamic OCR finishes before first 1s chunk is initialized on worker.
        dynamic_ready["value"] = True
        fut = session.push_audio(_make_audio(48000), 48000)
        self.assertIsNotNone(fut)
        assert fut is not None
        fut.result(timeout=5.0)
        self.assertEqual(len(provider_calls), 1)
        self.assertEqual(calls["init_kwargs"][0]["context"], "PyTorch Qwen3-ASR ProjectOrion")

        # Provider raising an exception degrades safely to static context.
        rt2, calls2 = _make_fake_runtime()
        session2 = StreamingDictationSession(
            coordinator=coord,
            model_id="m",
            context="StaticOnly",
            context_provider=lambda: (_ for _ in ()).throw(RuntimeError("ocr ctx error")),
            runtime=rt2,
            chunk_size_sec=1.0,
        )
        fut2 = session2.push_audio(_make_audio(48000), 48000)
        self.assertIsNotNone(fut2)
        assert fut2 is not None
        fut2.result(timeout=5.0)
        self.assertEqual(calls2["init_kwargs"][0]["context"], "StaticOnly")


if __name__ == "__main__":
    unittest.main()
