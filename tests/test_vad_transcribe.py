"""Tests for Silero VAD speech segmentation, rolling context, and timeline alignment."""
from __future__ import annotations

from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from core.asr_server import ASRJobCoordinator, PRIORITY_DICTATION, PRIORITY_EXTERNAL
from core.vad_transcribe import (
    ChunkTranscription,
    SileroOnnxVad,
    SpeechSegment,
    VadConfig,
    VadUnavailableError,
    build_rolling_context,
    ensure_silero_vad_model,
    extract_speech_spans,
    extract_trailing_context,
    group_speech_segments,
    run_mlx_vad_with_shared_model,
    transcribe_vad_segments,
)


class TestExtractSpeechSpans(unittest.TestCase):
    def test_discards_silence_and_micro_blips_and_pads_real_speech_without_overlap(self) -> None:
        # 16 kHz, 512 samples/frame => 32 ms per frame.
        # Build 130 frames (~4.16 s total):
        # - frames 0..9   (0.00-0.32s): silence (0.05)
        # - frames 10..12 (0.32-0.416s, 96ms): short noise blip > 0.5 -> below min_speech_ms (250ms), must be dropped
        # - frames 13..29 (0.416-0.96s, 544ms): silence (> min_silence_ms 400ms)
        # - frames 30..54 (0.96-1.76s, 800ms): real speech 1 (0.85, with one brief dip to 0.40 above neg_threshold 0.35)
        # - frames 55..74 (1.76-2.40s, 640ms): silence (> min_silence_ms 400ms)
        # - frames 75..104 (2.40-3.36s, 960ms): real speech 2 (0.90)
        # - frames 105..129 (3.36-4.16s): trailing silence
        probs = [0.05] * 130
        for i in range(10, 13):
            probs[i] = 0.80
        for i in range(30, 55):
            probs[i] = 0.85
        probs[40] = 0.40  # hysteresis dip: still above neg_threshold=0.35, must NOT split speech 1
        for i in range(75, 105):
            probs[i] = 0.90

        total_samples = 130 * 512
        cfg = VadConfig(
            threshold=0.5,
            neg_threshold=0.35,
            min_speech_ms=250,
            min_silence_ms=400,
            speech_pad_ms=150,
        )
        spans = extract_speech_spans(probs, total_samples=total_samples, sample_rate=16000, config=cfg)

        self.assertEqual(len(spans), 2)
        # First span starts around 0.96s - 0.15s = 0.81s and ends around 1.76s + 0.15s = 1.91s
        self.assertAlmostEqual(spans[0].start_sec, 0.81, delta=0.05)
        self.assertAlmostEqual(spans[0].end_sec, 1.91, delta=0.05)
        # Second span starts around 2.40s - 0.15s = 2.25s and ends around 3.36s + 0.15s = 3.51s
        self.assertAlmostEqual(spans[1].start_sec, 2.25, delta=0.05)
        self.assertAlmostEqual(spans[1].end_sec, 3.51, delta=0.05)
        # Padding never overlaps adjacent spans or exceeds bounds
        self.assertLessEqual(spans[0].end_sample, spans[1].start_sample)
        self.assertGreaterEqual(spans[0].start_sample, 0)
        self.assertLessEqual(spans[-1].end_sample, total_samples)

    def test_pure_silence_returns_no_spans(self) -> None:
        probs = [0.02] * 100
        spans = extract_speech_spans(probs, total_samples=100 * 512, sample_rate=16000)
        self.assertEqual(spans, [])


class TestGroupSpeechSegments(unittest.TestCase):
    @staticmethod
    def _seg(start_sec: float, end_sec: float, sr: int = 16000) -> SpeechSegment:
        return SpeechSegment(int(round(start_sec * sr)), int(round(end_sec * sr)), sr)

    def test_groups_into_20_to_35s_chunks_cutting_at_widest_natural_pause(self) -> None:
        # Continuous conversation with short pauses (0.3s-1.1s):
        # [0, 8], gap 0.4s, [8.4, 15], gap 0.3s, [15.3, 22.0], gap 1.1s (WIDEST inside [20, 35]!),
        # [23.1, 29.0], gap 0.3s, [29.3, 36.5], gap 0.5s, [37.0, 50.0]
        spans = [
            self._seg(0.0, 8.0),
            self._seg(8.4, 15.0),
            self._seg(15.3, 22.0),
            self._seg(23.1, 29.0),
            self._seg(29.3, 36.5),
            self._seg(37.0, 50.0),
        ]
        grouped = group_speech_segments(spans, total_samples=60 * 16000)

        self.assertEqual(len(grouped), 2)
        # First chunk ends at 22.0s (widest pause 1.1s inside 20-35s window)
        self.assertAlmostEqual(grouped[0].start_sec, 0.0, places=3)
        self.assertAlmostEqual(grouped[0].end_sec, 22.0, places=3)
        self.assertGreaterEqual(grouped[0].duration_sec, 20.0)
        self.assertLessEqual(grouped[0].duration_sec, 35.0)
        # Second chunk starts after that pause at 23.1s and ends at 50.0s (26.9s)
        self.assertAlmostEqual(grouped[1].start_sec, 23.1, places=3)
        self.assertAlmostEqual(grouped[1].end_sec, 50.0, places=3)
        self.assertGreaterEqual(grouped[1].duration_sec, 20.0)
        self.assertLessEqual(grouped[1].duration_sec, 35.0)

    def test_skips_long_silence_or_background_noise_spans_between_chunks(self) -> None:
        # 12s speech, then 18s pure silence/music, then 24s speech, then 10s silence, then 8s speech
        spans = [
            self._seg(2.0, 14.0),
            self._seg(32.0, 56.0),
            self._seg(66.0, 74.0),
        ]
        grouped = group_speech_segments(spans, total_samples=80 * 16000)

        self.assertEqual(len(grouped), 3)
        self.assertAlmostEqual(grouped[0].start_sec, 2.0, places=3)
        self.assertAlmostEqual(grouped[0].end_sec, 14.0, places=3)
        self.assertAlmostEqual(grouped[1].start_sec, 32.0, places=3)
        self.assertAlmostEqual(grouped[1].end_sec, 56.0, places=3)
        self.assertAlmostEqual(grouped[2].start_sec, 66.0, places=3)
        self.assertAlmostEqual(grouped[2].end_sec, 74.0, places=3)

    def test_splits_overlong_unbroken_speech_at_lowest_probability_dip_in_20_to_35s_window(self) -> None:
        # Single unbroken 50-second speech span with a low-probability dip at 26.0s
        sr = 16000
        window = 512
        total_sec = 50.0
        total_samples = int(total_sec * sr)
        n_frames = (total_samples + window - 1) // window
        probs = [0.92] * n_frames
        dip_frame = int(round(26.0 * sr / window))
        probs[dip_frame] = 0.20

        spans = [self._seg(0.0, total_sec, sr)]
        grouped = group_speech_segments(
            spans,
            total_samples=total_samples,
            sample_rate=sr,
            frame_probs=probs,
            window_size_samples=window,
        )

        self.assertEqual(len(grouped), 2)
        self.assertAlmostEqual(grouped[0].start_sec, 0.0, places=3)
        self.assertAlmostEqual(grouped[0].end_sec, 26.0, delta=0.1)
        self.assertAlmostEqual(grouped[1].start_sec, grouped[0].end_sec, places=3)
        self.assertAlmostEqual(grouped[1].end_sec, 50.0, places=3)
        for seg in grouped:
            self.assertLessEqual(seg.duration_sec, 35.0)


class TestRollingContext(unittest.TestCase):
    def test_extracts_bounded_trailing_sentences_for_chinese_and_english(self) -> None:
        zh = "第一句开场白。第二句聊到 Silero VAD 的作用。第三句说明如何保持时间轴对齐！"
        snippet_zh = extract_trailing_context(zh, max_chars=40, max_sentences=2)
        self.assertEqual(snippet_zh, "第二句聊到 Silero VAD 的作用。第三句说明如何保持时间轴对齐！")
        self.assertLessEqual(len(snippet_zh), 40)

        en = "First intro sentence. Second sentence mentions Qwen3-ASR. Third sentence explains ONNX."
        snippet_en = extract_trailing_context(en, max_chars=70, max_sentences=2)
        self.assertEqual(snippet_en, "Second sentence mentions Qwen3-ASR. Third sentence explains ONNX.")
        self.assertLessEqual(len(snippet_en), 70)

    def test_truncates_long_unpunctuated_text_without_splitting_english_word(self) -> None:
        long_en = "this is a very long continuous speech transcript discussing transformer quantization and synchronization"
        snippet = extract_trailing_context(long_en, max_chars=45, max_sentences=2)
        self.assertLessEqual(len(snippet), 45)
        self.assertTrue(snippet.endswith("synchronization"))
        self.assertFalse(snippet.startswith("sformer"))  # never cuts mid-word

    def test_build_rolling_context_combines_hotwords_and_trailing_snippet(self) -> None:
        self.assertEqual(
            build_rolling_context("Claude Code, Qwen", "前面说完。最后介绍 Agentic RAG。"),
            "Claude Code, Qwen\n前面说完。最后介绍 Agentic RAG。",
        )
        self.assertEqual(build_rolling_context("Claude Code, Qwen", ""), "Claude Code, Qwen")
        self.assertEqual(build_rolling_context("", "前面说完。最后介绍 Agentic RAG。"), "前面说完。最后介绍 Agentic RAG。")


class TestTranscribeVadSegments(unittest.TestCase):
    def test_passes_rolling_context_and_aligns_timestamps_across_skipped_silence(self) -> None:
        sr = 16000
        # Represent a 70-second waveform as a simple list/sequence of zeros (no numpy needed in unit test)
        audio = [0.0] * (70 * sr)
        segments = [
            SpeechSegment(5 * sr, 27 * sr, sr),   # 5.0s..27.0s (skips 0-5s leading silence)
            SpeechSegment(42 * sr, 65 * sr, sr),  # 42.0s..65.0s (skips 27-42s internal silence)
        ]

        seen_contexts: list[str] = []
        seen_lengths: list[int] = []

        def fake_transcribe_chunk(
            chunk_audio: object,
            *,
            context: str,
            language: str | None,
            return_timestamps: bool,
        ) -> ChunkTranscription:
            seen_contexts.append(context)
            seen_lengths.append(len(chunk_audio))  # type: ignore[arg-type]
            if len(seen_contexts) == 1:
                return ChunkTranscription(
                    text="开场先聊。接着我们测试克劳德的新功能。",
                    language=language or "Chinese",
                    segments=[
                        {"text": "开", "start": 0.2, "end": 0.4},
                        {"text": "功", "start": 21.0, "end": 21.5},
                    ],
                )
            return ChunkTranscription(
                text="然后总结效果。",
                language=language or "Chinese",
                segments=[
                    {"text": "然", "start": 0.5, "end": 0.8},
                    {"text": "果", "start": 22.0, "end": 22.4},
                ],
            )

        result = transcribe_vad_segments(
            audio,
            segments,
            transcribe_chunk=fake_transcribe_chunk,
            hotwords_context="Claude, Qwen",
            language="Chinese",
            return_timestamps=True,
            replacement_rules=[("克劳德", "Claude")],
        )

        # Segment slices match exact durations
        self.assertEqual(seen_lengths, [22 * sr, 23 * sr])
        # Chunk 1 gets shared hotwords only; Chunk 2 gets hotwords + replacement-normalized trailing snippet
        self.assertEqual(seen_contexts[0], "Claude, Qwen")
        self.assertEqual(seen_contexts[1], "Claude, Qwen\n开场先聊。接着我们测试Claude的新功能。")

        # Raw combined text preserves original ASR output (replacements stay out of raw JSON)
        self.assertEqual(result["text"], "开场先聊。接着我们测试克劳德的新功能。然后总结效果。")
        self.assertEqual(result["language"], "Chinese")

        # Word timestamps align accurately to original media timeline (offset +5s and +42s)
        self.assertEqual(
            result["segments"],
            [
                {"text": "开", "start": 5.2, "end": 5.4},
                {"text": "功", "start": 26.0, "end": 26.5},
                {"text": "然", "start": 42.5, "end": 42.8},
                {"text": "果", "start": 64.0, "end": 64.4},
            ],
        )
        # Chunk metadata records exact original timeline boundaries
        self.assertEqual(len(result["chunks"]), 2)
        self.assertEqual(result["chunks"][0]["start"], 5.0)
        self.assertEqual(result["chunks"][0]["end"], 27.0)
        self.assertEqual(result["chunks"][1]["start"], 42.0)
        self.assertEqual(result["chunks"][1]["end"], 65.0)

    def test_empty_segments_skips_asr_and_returns_empty_result(self) -> None:
        called = False

        def should_not_run(*_args: object, **_kwargs: object) -> ChunkTranscription:
            nonlocal called
            called = True
            return ChunkTranscription(text="hallucination", language="Chinese")

        result = transcribe_vad_segments(
            [0.0] * 16000,
            [],
            transcribe_chunk=should_not_run,
            language="Chinese",
            return_timestamps=True,
        )
        self.assertFalse(called)
        self.assertEqual(result["text"], "")
        self.assertEqual(result["segments"], [])
        self.assertEqual(result["chunks"], [])


class TestSileroModelCacheAndOnnxWrapper(unittest.TestCase):
    def test_ensure_silero_vad_model_downloads_once_and_reuses_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            download_calls = 0

            class _FakeResp(io.BytesIO):
                def __enter__(self) -> "_FakeResp":
                    return self

                def __exit__(self, *_args: object) -> None:
                    return None

            def fake_urlopen(_req: object, timeout: float = 30.0) -> _FakeResp:
                nonlocal download_calls
                download_calls += 1
                return _FakeResp(b"fake-onnx-model-bytes")

            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("SILERO_VAD_ONNX_PATH", None)
                with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                    first = ensure_silero_vad_model(cache_dir=cache_dir)
                    second = ensure_silero_vad_model(cache_dir=cache_dir)

            self.assertEqual(first, second)
            self.assertEqual(first.read_bytes(), b"fake-onnx-model-bytes")
            self.assertEqual(download_calls, 1)

    def test_ensure_silero_vad_model_raises_vad_unavailable_on_download_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            with mock.patch("urllib.request.urlopen", side_effect=OSError("offline")):
                with self.assertRaises(VadUnavailableError):
                    ensure_silero_vad_model(cache_dir=cache_dir)

    def test_silero_onnx_vad_feeds_v5_context_and_carries_state_across_frames(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed in this interpreter")

        recorded_inputs: list[tuple[tuple[int, ...], float, float]] = []

        class _FakeSession:
            def run(self, _outputs: object, feed: dict[str, object]) -> list[object]:
                inp = feed["input"]
                state = feed["state"]
                sr = feed["sr"]
                assert inp.shape == (1, 576)  # 64 context + 512 frame
                assert state.shape == (2, 1, 128)
                assert int(sr) == 16000
                # Record shape, first context sample, and first state scalar to verify carryover
                recorded_inputs.append((inp.shape, float(inp[0, 0]), float(state[0, 0, 0])))
                next_state = state + 1.0
                prob = np.array([[0.75]], dtype=np.float32)
                return [prob, next_state]

        vad = SileroOnnxVad(session=_FakeSession())
        # Two full frames (1024) + partial tail (100) => 3 inference steps
        waveform = np.arange(1124, dtype=np.float32)
        probs = vad.predict_probabilities(waveform, sample_rate=16000)

        self.assertEqual(len(probs), 3)
        self.assertEqual(probs, [0.75, 0.75, 0.75])
        # Frame 0: zero context, zero state
        self.assertEqual(recorded_inputs[0], ((1, 576), 0.0, 0.0))
        # Frame 1: context starts at sample 512 - 64 = 448; state carried from frame 0 (+1.0)
        self.assertEqual(recorded_inputs[1], ((1, 576), 448.0, 1.0))
        # Frame 2: context starts at sample 1024 - 64 = 960; state carried from frame 1 (+2.0)
        self.assertEqual(recorded_inputs[2], ((1, 576), 960.0, 2.0))

    def test_shifted_vad_segments_render_aligned_json_srt_vtt_and_tsv(self) -> None:
        try:
            from mlx_qwen3_asr.transcribe import TranscriptionResult
            from mlx_qwen3_asr.writers import write_json, write_srt, write_tsv, write_vtt
        except ImportError:
            self.skipTest("mlx_qwen3_asr not installed in this interpreter")

        sr = 16000
        audio = [0.0] * (120 * sr)
        segments = [
            SpeechSegment(8 * sr, 30 * sr, sr),
            SpeechSegment(59 * sr, 85 * sr, sr),
        ]

        def fake_chunk(
            _chunk_audio: object,
            *,
            context: str,
            language: str | None,
            return_timestamps: bool,
        ) -> ChunkTranscription:
            if "你好。" not in context:
                return ChunkTranscription(
                    text="你好。",
                    language=language or "Chinese",
                    segments=[
                        {"text": "你", "start": 0.1, "end": 0.4},
                        {"text": "好", "start": 0.4, "end": 0.8},
                    ],
                )
            return ChunkTranscription(
                text="再见。",
                language=language or "Chinese",
                segments=[
                    {"text": "再", "start": 0.2, "end": 0.5},
                    {"text": "见", "start": 0.5, "end": 0.9},
                ],
            )

        merged = transcribe_vad_segments(
            audio,
            segments,
            transcribe_chunk=fake_chunk,
            hotwords_context="Qwen",
            language="Chinese",
            return_timestamps=True,
        )
        result = TranscriptionResult(
            text=merged["text"],
            language=merged["language"],
            segments=merged["segments"],
            chunks=merged["chunks"],
        )

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_json(result, str(out / "demo.json"))
            write_srt(result, str(out / "demo.srt"))
            write_vtt(result, str(out / "demo.vtt"))
            write_tsv(result, str(out / "demo.tsv"))

            srt = (out / "demo.srt").read_text(encoding="utf-8")
            self.assertIn("00:00:08,100 --> 00:00:08,800\n你好。", srt)
            self.assertIn("00:00:59,200 --> 00:00:59,900\n再见。", srt)

            vtt = (out / "demo.vtt").read_text(encoding="utf-8")
            self.assertIn("00:00:08.100 --> 00:00:08.800\n你好。", vtt)
            self.assertIn("00:00:59.200 --> 00:00:59.900\n再见。", vtt)

            tsv = (out / "demo.tsv").read_text(encoding="utf-8")
            self.assertIn("8100\t8400\t你", tsv)
            self.assertIn("59200\t59500\t再", tsv)


class TestSharedModelVadTranscription(unittest.TestCase):
    def test_reuses_preloaded_model_object_and_serializes_each_chunk_on_coordinator(self) -> None:
        shared_weights = object()
        load_calls = 0
        session_args: list[object] = []
        chunk_calls = 0
        dictation_interleaved = False
        coordinator_ref: list[ASRJobCoordinator] = []

        class _FakeAudio:
            def __init__(self, n: int) -> None:
                self._n = n
                self.shape = (n,)

            def __len__(self) -> int:
                return self._n

            def __getitem__(self, item: slice) -> "_FakeAudio":
                start, stop, _ = item.indices(self._n)
                return _FakeAudio(max(0, stop - start))

        class _FakeFeature:
            shape = (1, 4, 16)

            def astype(self, _dtype: object) -> "_FakeFeature":
                return self

        class _FakeModel:
            def __init__(self, token: object) -> None:
                self.token = token

            def audio_tower(self, mel: _FakeFeature, _lens: object) -> tuple[_FakeFeature, None]:
                return mel, None

        class _FakeTokenizer:
            def build_prompt_tokens(self, *, n_audio_tokens: int, language: str | None, context: str) -> list[int]:
                return [1, 2, n_audio_tokens]

            def decode(self, tokens: list[int]) -> str:
                return f"tok:{tokens[0]}"

        class _FakeSession:
            def __init__(self, model_obj: object) -> None:
                session_args.append(model_obj)
                if isinstance(model_obj, str):
                    raise AssertionError("Must pass preloaded model object, not model ID string")
                self.model = model_obj
                self.dtype = "float16"
                self.tokenizer = _FakeTokenizer()

        class _FakeMx:
            class _Arr:
                def __init__(self, shape: tuple[int, ...]) -> None:
                    self.shape = shape

                def __getitem__(self, _idx: object) -> "_FakeMx._Arr":
                    return self

            def array(self, data: list[list[int]]) -> "_FakeMx._Arr":
                return self._Arr((len(data), len(data[0])))

            def arange(self, n: int) -> "_FakeMx._Arr":
                return self._Arr((n,))

            def stack(self, items: list[object], axis: int = 0) -> "_FakeMx._Arr":
                return self._Arr((1, len(items)))

            def clear_cache(self) -> None:
                pass

        @dataclass
        class _FakeGen:
            tokens: list[int]
            finish_reason: str = "stop"
            truncated: bool = False

        @dataclass
        class _FakeResult:
            text: str
            language: str
            segments: list[dict[str, object]] | None = None
            chunks: list[dict[str, object]] | None = None
            speaker_segments: list[dict[str, object]] | None = None
            finish_reason: str | None = None
            truncated: bool = False

        def _fake_generate(**_kwargs: object) -> _FakeGen:
            nonlocal chunk_calls, dictation_interleaved
            chunk_calls += 1
            if chunk_calls == 1:
                # Queue a higher-priority dictation job mid-file to verify it runs before chunk 2.
                fut = coordinator_ref[0].submit(lambda m: m is fake_model_obj, priority=PRIORITY_DICTATION)
                # It will run after chunk 1 finishes and before chunk 2 starts.
                dictation_futures.append(fut)
            return _FakeGen(tokens=[chunk_calls])

        def _fake_parse(raw: str, user_language: str | None = None) -> tuple[str, str]:
            idx = int(raw.split(":")[1])
            return (user_language or "Chinese", "第一段。" if idx == 1 else "第二段。")

        def _write_json(res: _FakeResult, path: str) -> None:
            Path(path).write_text(json.dumps({"text": res.text, "language": res.language}, ensure_ascii=False), encoding="utf-8")

        def _write_txt(res: _FakeResult, path: str) -> None:
            Path(path).write_text(res.text + "\n", encoding="utf-8")

        fake_model_obj = _FakeModel(shared_weights)
        dictation_futures: list[object] = []

        def _load_model() -> _FakeModel:
            nonlocal load_calls
            load_calls += 1
            return fake_model_obj

        class _FakeVad:
            def predict_probabilities(self, _audio: object, *, sample_rate: int = 16000) -> list[float]:
                # 16kHz, 512 samples/frame = 32ms/frame -> 200 frames = 6.4s
                # Speech 1: frames 10..40 (~0.32s..1.28s), silence > 2s (frames 41..120), Speech 2: frames 121..160
                probs = [0.05] * 200
                for i in range(10, 41):
                    probs[i] = 0.9
                for i in range(121, 161):
                    probs[i] = 0.9
                return probs

        fake_runtime = {
            "mx": _FakeMx(),
            "compute_features": lambda _audio: (_FakeFeature(), [4]),
            "load_audio_np": lambda _src, sr=16000: _FakeAudio(200 * 512),
            "build_speaker_segments_from_turns": lambda **_kw: [],
            "diarize_chunk_items": lambda *_a, **_kw: [],
            "diarize_word_segments": lambda *_a, **_kw: [],
            "infer_speaker_turns": lambda *_a, **_kw: [],
            "validate_diarization_config": lambda **_kw: None,
            "ForcedAligner": lambda: None,
            "GenerationConfig": lambda **kw: kw,
            "coerce_generation_result": lambda out, _cfg: out,
            "generate_with_info": _fake_generate,
            "resolve_max_new_tokens": lambda *_a, **_kw: 128,
            "Session": _FakeSession,
            "canonicalize_language": lambda lang: lang,
            "parse_asr_output": _fake_parse,
            "TranscriptionResult": _FakeResult,
            "write_json": _write_json,
            "write_srt": lambda res, path: Path(path).write_text("1\n00:00:00,000 --> 00:00:01,000\n" + res.text + "\n\n", encoding="utf-8"),
            "write_tsv": lambda res, path: Path(path).write_text("start\tend\ttext\n", encoding="utf-8"),
            "write_txt": _write_txt,
            "write_vtt": lambda res, path: Path(path).write_text("WEBVTT\n\n", encoding="utf-8"),
        }

        coordinator = ASRJobCoordinator(
            load_model=_load_model,
            unload_model=lambda: None,
            idle_unload_sec=60.0,
            preload_on_start=True,
        )
        coordinator_ref.append(coordinator)
        coordinator.start()
        try:
            self.assertTrue(coordinator.wait_until_loaded(timeout=2.0))
            payload = run_mlx_vad_with_shared_model(
                Path("/tmp/fake.mp3"),
                model="moona3k/mlx-qwen3-asr-1.7b-8bit",
                language="Chinese",
                hotwords_context="Qwen",
                return_timestamps=False,
                run_on_worker=lambda fn: coordinator.submit(fn, priority=PRIORITY_EXTERNAL).result(),
                runtime=fake_runtime,
                vad=_FakeVad(),
            )
            self.assertEqual(load_calls, 1)
            self.assertEqual(session_args, [fake_model_obj])
            self.assertEqual(payload["text"], "第一段。第二段。")
            self.assertTrue(payload["used_vad"])
            self.assertIn("json", payload["formats"])
            self.assertEqual(len(dictation_futures), 1)
            self.assertTrue(dictation_futures[0].result(timeout=2.0))
        finally:
            coordinator.stop()


if __name__ == "__main__":
    unittest.main()
