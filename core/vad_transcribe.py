"""Local CPU Silero VAD speech segmentation and rolling cross-chunk context for Qwen3-ASR."""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import gc
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any
import urllib.error
import urllib.request

_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent
for _candidate in (_PARENT_DIR, _THIS_DIR):
    if (_candidate / "core" / "textproc.py").is_file() or (_candidate / "textproc.py").is_file():
        _candidate_str = str(_candidate)
        if _candidate_str not in sys.path:
            sys.path.insert(0, _candidate_str)
        break

try:
    from core.textproc import DEFAULT_QWEN_MODEL, apply_replacements
except ImportError:
    from textproc import DEFAULT_QWEN_MODEL, apply_replacements  # type: ignore[no-redef]

SAMPLE_RATE = 16000
SILERO_WINDOW_SAMPLES = 512
SILERO_CONTEXT_SAMPLES = 64
EXIT_VAD_UNAVAILABLE = 75
DEFAULT_SILERO_VAD_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/v5.1.2/src/silero_vad/data/silero_vad.onnx"
)
DEFAULT_SILERO_VAD_FILENAME = "silero_vad.onnx"


class VadUnavailableError(RuntimeError):
    """Raised when local Silero VAD runtime or model weights are unavailable."""


@dataclass(frozen=True)
class SpeechSegment:
    """A contiguous slice of the original audio waveform containing speech."""

    start_sample: int
    end_sample: int
    sample_rate: int = SAMPLE_RATE

    @property
    def start_sec(self) -> float:
        return self.start_sample / self.sample_rate

    @property
    def end_sec(self) -> float:
        return self.end_sample / self.sample_rate

    @property
    def duration_sec(self) -> float:
        return max(0.0, (self.end_sample - self.start_sample) / self.sample_rate)


@dataclass(frozen=True)
class VadConfig:
    """Configuration for Silero VAD speech detection, 20-35s grouping, and rolling context."""

    threshold: float = 0.5
    neg_threshold: float = 0.35
    min_speech_ms: int = 250
    min_silence_ms: int = 400
    speech_pad_ms: int = 150
    target_min_sec: float = 20.0
    target_max_sec: float = 35.0
    max_internal_silence_sec: float = 2.0
    rolling_context_chars: int = 120
    rolling_context_sentences: int = 2


def extract_speech_spans(
    frame_probs: Sequence[float],
    total_samples: int,
    *,
    sample_rate: int = SAMPLE_RATE,
    window_size_samples: int = SILERO_WINDOW_SAMPLES,
    config: VadConfig = VadConfig(),
) -> list[SpeechSegment]:
    """Convert per-frame Silero VAD speech probabilities into non-overlapping padded speech spans."""
    if total_samples <= 0 or not frame_probs:
        return []

    min_speech_samples = int(round(sample_rate * config.min_speech_ms / 1000.0))
    min_silence_samples = int(round(sample_rate * config.min_silence_ms / 1000.0))
    speech_pad_samples = int(round(sample_rate * config.speech_pad_ms / 1000.0))

    raw_spans: list[tuple[int, int]] = []
    triggered = False
    speech_start = 0
    temp_end = 0

    for idx, prob in enumerate(frame_probs):
        pos = idx * window_size_samples
        if prob >= config.threshold and temp_end:
            temp_end = 0
        if prob >= config.threshold and not triggered:
            triggered = True
            speech_start = pos
            continue
        if prob < config.neg_threshold and triggered:
            if not temp_end:
                temp_end = pos
            if (pos + window_size_samples) - temp_end >= min_silence_samples:
                if temp_end - speech_start >= min_speech_samples:
                    raw_spans.append((speech_start, min(temp_end, total_samples)))
                triggered = False
                temp_end = 0

    if triggered:
        end_pos = min(temp_end if temp_end else total_samples, total_samples)
        if end_pos - speech_start >= min_speech_samples:
            raw_spans.append((speech_start, end_pos))

    if not raw_spans:
        return []

    padded: list[list[int]] = [
        [max(0, start - speech_pad_samples), min(total_samples, end + speech_pad_samples)]
        for start, end in raw_spans
    ]
    for i in range(len(padded) - 1):
        if padded[i][1] > padded[i + 1][0]:
            mid = (raw_spans[i][1] + raw_spans[i + 1][0]) // 2
            padded[i][1] = mid
            padded[i + 1][0] = mid

    return [
        SpeechSegment(start_sample=s, end_sample=e, sample_rate=sample_rate)
        for s, e in padded
        if e > s
    ]


def _split_overlong_span(
    seg: SpeechSegment,
    *,
    frame_probs: Sequence[float] | None,
    window_size_samples: int,
    min_samples: int,
    max_samples: int,
) -> list[SpeechSegment]:
    if seg.end_sample - seg.start_sample <= max_samples:
        return [seg]

    pieces: list[SpeechSegment] = []
    cur_start = seg.start_sample
    target_mid = (min_samples + max_samples) // 2

    while seg.end_sample - cur_start > max_samples:
        lo = cur_start + min_samples
        hi = min(seg.end_sample - 1, cur_start + max_samples)
        if lo >= hi:
            cut = min(seg.end_sample - 1, cur_start + max_samples)
        elif frame_probs:
            lo_frame = max(0, lo // window_size_samples)
            hi_frame = min(len(frame_probs) - 1, hi // window_size_samples)
            if lo_frame <= hi_frame:
                best_frame = min(range(lo_frame, hi_frame + 1), key=lambda f: frame_probs[f])
                cut = best_frame * window_size_samples + window_size_samples // 2
                cut = max(lo, min(hi, cut))
            else:
                cut = min(hi, cur_start + target_mid)
        else:
            cut = min(hi, cur_start + target_mid)

        if cut <= cur_start:
            cut = min(seg.end_sample, cur_start + max(1, max_samples // 2))
        pieces.append(SpeechSegment(cur_start, cut, seg.sample_rate))
        cur_start = cut

    if seg.end_sample > cur_start:
        pieces.append(SpeechSegment(cur_start, seg.end_sample, seg.sample_rate))
    return pieces


def group_speech_segments(
    spans: Sequence[SpeechSegment],
    *,
    total_samples: int,
    sample_rate: int = SAMPLE_RATE,
    frame_probs: Sequence[float] | None = None,
    window_size_samples: int = SILERO_WINDOW_SAMPLES,
    config: VadConfig = VadConfig(),
) -> list[SpeechSegment]:
    """Group detected speech spans into 20-35s chunks at natural pauses while skipping long silences."""
    if not spans or total_samples <= 0:
        return []

    min_samples = max(1, int(round(config.target_min_sec * sample_rate)))
    max_samples = max(min_samples, int(round(config.target_max_sec * sample_rate)))
    max_gap_samples = max(0, int(round(config.max_internal_silence_sec * sample_rate)))

    normalized: list[SpeechSegment] = []
    for raw in spans:
        clamped = SpeechSegment(
            start_sample=max(0, min(raw.start_sample, total_samples)),
            end_sample=max(0, min(raw.end_sample, total_samples)),
            sample_rate=sample_rate,
        )
        if clamped.end_sample <= clamped.start_sample:
            continue
        normalized.extend(
            _split_overlong_span(
                clamped,
                frame_probs=frame_probs,
                window_size_samples=window_size_samples,
                min_samples=min_samples,
                max_samples=max_samples,
            )
        )

    if not normalized:
        return []

    grouped: list[SpeechSegment] = []
    n = len(normalized)
    i = 0
    while i < n:
        j = i
        stopped_by_silence = False
        while j + 1 < n:
            gap = normalized[j + 1].start_sample - normalized[j].end_sample
            if gap >= max_gap_samples:
                stopped_by_silence = True
                break
            if normalized[j + 1].end_sample - normalized[i].start_sample > max_samples:
                break
            j += 1

        if j + 1 == n or stopped_by_silence:
            cut_idx = j
        else:
            candidates = [
                k
                for k in range(i, j + 1)
                if normalized[k].end_sample - normalized[i].start_sample >= min_samples
            ]
            if candidates:
                cut_idx = max(
                    candidates,
                    key=lambda k: (normalized[k + 1].start_sample - normalized[k].end_sample, k),
                )
            else:
                cut_idx = j

        grouped.append(
            SpeechSegment(
                start_sample=normalized[i].start_sample,
                end_sample=normalized[cut_idx].end_sample,
                sample_rate=sample_rate,
            )
        )
        i = cut_idx + 1

    return grouped


_SENTENCE_END = re.compile(
    r"(?:[。！？…]+[”’」』）)】》〉\"'\]]*|[.!?]+[\"'”’\])}]*(?=\s|$))"
)
_CLAUSE_BOUNDARY = re.compile(r"[，,；;：:、\s]+")


def _split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        part = text[start : match.end()].strip()
        if part:
            sentences.append(part)
        start = match.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _truncate_tail_cleanly(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    raw_tail = text[-max_chars:]
    # Avoid slicing mid-word if the cut fell inside an ASCII word.
    prev_char = text[-max_chars - 1]
    if prev_char.isalnum() and prev_char.isascii() and raw_tail[:1].isalnum() and raw_tail[:1].isascii():
        match = _CLAUSE_BOUNDARY.search(raw_tail)
        if match and match.end() < len(raw_tail):
            raw_tail = raw_tail[match.end() :]
    return raw_tail.lstrip("，,；;：:、 \t")


def extract_trailing_context(
    text: str,
    *,
    max_chars: int = 120,
    max_sentences: int = 2,
) -> str:
    """Return a bounded trailing snippet (1-2 sentences) from previous segment text."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned or max_chars <= 0 or max_sentences <= 0:
        return ""

    sentences = _split_sentences(cleaned)
    if not sentences:
        return ""

    result = ""
    count = 0
    for sentence in reversed(sentences):
        if count >= max_sentences:
            break
        if not result:
            result = _truncate_tail_cleanly(sentence, max_chars)
            count = 1
            continue
        sep = "" if sentence[-1] in "。！？…，；：、”’」』）)】》〉" else " "
        candidate = sentence + sep + result
        if len(candidate) <= max_chars:
            result = candidate
            count += 1
        else:
            break

    return result


def build_rolling_context(
    hotwords_context: str,
    previous_text: str,
    *,
    max_chars: int = 120,
    max_sentences: int = 2,
) -> str:
    """Combine the shared hotword glossary with a bounded trailing snippet from the previous segment."""
    hotwords = (hotwords_context or "").strip()
    trailing = extract_trailing_context(
        previous_text,
        max_chars=max_chars,
        max_sentences=max_sentences,
    )
    if hotwords and trailing:
        return f"{hotwords}\n{trailing}"
    return hotwords or trailing


_NO_SPACE_LANGUAGES = frozenset(
    {"chinese", "zh", "zh-cn", "zh-tw", "cantonese", "yue", "japanese", "ja", "jp"}
)


def _join_language_parts(parts: Sequence[str], language: str | None) -> str:
    key = str(language or "").strip().casefold().replace("_", "-")
    joiner = "" if key in _NO_SPACE_LANGUAGES else " "
    return joiner.join(p for p in (part.strip() for part in parts) if p)


@dataclass(frozen=True)
class ChunkTranscription:
    """Output returned by transcribing a single VAD speech segment."""

    text: str
    language: str = "unknown"
    segments: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    truncated: bool = False


def transcribe_vad_segments(
    audio: Any,
    segments: Sequence[SpeechSegment],
    *,
    transcribe_chunk: Callable[..., ChunkTranscription],
    hotwords_context: str = "",
    language: str | None = None,
    return_timestamps: bool = False,
    replacement_rules: Sequence[tuple[str, str]] = (),
    config: VadConfig = VadConfig(),
) -> dict[str, Any]:
    """Transcribe VAD speech segments sequentially with rolling context and exact timeline offsets."""
    detected_language = language or "unknown"
    if not segments:
        return {
            "text": "",
            "language": detected_language,
            "segments": [] if return_timestamps else None,
            "chunks": [],
            "finish_reason": None,
            "truncated": False,
        }

    all_texts: list[str] = []
    all_segments: list[dict[str, Any]] = []
    all_chunks: list[dict[str, Any]] = []
    finish_reasons: list[str] = []
    any_truncated = False
    previous_text = ""
    rules_list = list(replacement_rules)

    for idx, seg in enumerate(segments):
        context_for_chunk = build_rolling_context(
            hotwords_context,
            previous_text,
            max_chars=config.rolling_context_chars,
            max_sentences=config.rolling_context_sentences,
        )
        chunk_audio = audio[seg.start_sample : seg.end_sample]
        chunk_result = transcribe_chunk(
            chunk_audio,
            context=context_for_chunk,
            language=language,
            return_timestamps=return_timestamps,
        )
        chunk_lang = chunk_result.language or detected_language
        if detected_language == "unknown" and chunk_lang and chunk_lang != "unknown":
            detected_language = chunk_lang

        raw_text = (chunk_result.text or "").strip()
        if raw_text:
            all_texts.append(raw_text)
            previous_text = apply_replacements(raw_text, rules_list) if rules_list else raw_text

        if chunk_result.finish_reason:
            finish_reasons.append(chunk_result.finish_reason)
        if chunk_result.truncated:
            any_truncated = True

        all_chunks.append(
            {
                "text": raw_text,
                "start": round(seg.start_sec, 3),
                "end": round(seg.end_sec, 3),
                "chunk_index": idx,
                "language": chunk_lang,
            }
        )

        if return_timestamps and chunk_result.segments:
            offset = seg.start_sec
            for word in chunk_result.segments:
                shifted = dict(word)
                shifted["start"] = round(float(word["start"]) + offset, 3)
                shifted["end"] = round(float(word["end"]) + offset, 3)
                all_segments.append(shifted)

    aggregate_reason: str | None = None
    if finish_reasons:
        if "length" in finish_reasons:
            aggregate_reason = "length"
        elif len(set(finish_reasons)) == 1:
            aggregate_reason = finish_reasons[0]
        else:
            aggregate_reason = "mixed"

    return {
        "text": _join_language_parts(all_texts, detected_language),
        "language": detected_language,
        "segments": all_segments if return_timestamps else None,
        "chunks": all_chunks,
        "finish_reason": aggregate_reason,
        "truncated": any_truncated,
    }


def default_vad_cache_dir() -> Path:
    return Path.home() / ".cache" / "qwen-dictation"


def ensure_silero_vad_model(
    *,
    cache_dir: Path | None = None,
    url: str = DEFAULT_SILERO_VAD_URL,
    timeout: float = 30.0,
) -> Path:
    """Return path to cached Silero VAD v5 ONNX weights, downloading once if missing."""
    env_override = os.environ.get("SILERO_VAD_ONNX_PATH", "").strip()
    if env_override:
        override_path = Path(env_override).expanduser()
        if override_path.is_file() and override_path.stat().st_size > 0:
            return override_path
        raise VadUnavailableError(f"SILERO_VAD_ONNX_PATH 指定的模型文件不存在：{override_path}")

    target_dir = Path(cache_dir) if cache_dir is not None else default_vad_cache_dir()
    target_path = target_dir / DEFAULT_SILERO_VAD_FILENAME
    if target_path.is_file() and target_path.stat().st_size > 0:
        return target_path

    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "qwen-transcribe/silero-vad"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        if not data:
            raise VadUnavailableError("下载到的 Silero VAD 模型为空")
        tmp_path = target_dir / f".{DEFAULT_SILERO_VAD_FILENAME}.{os.getpid()}.tmp"
        tmp_path.write_bytes(data)
        tmp_path.replace(target_path)
    except VadUnavailableError:
        raise
    except (OSError, urllib.error.URLError, ValueError) as exc:
        raise VadUnavailableError(
            f"无法获取 Silero VAD 模型文件（{exc}）。可稍后联网重试，或通过 SILERO_VAD_ONNX_PATH 指定本地 silero_vad.onnx。"
        ) from exc

    return target_path


class SileroOnnxVad:
    """Lightweight CPU-only ONNX Runtime wrapper for Silero VAD v5 (16 kHz)."""

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        session: Any | None = None,
    ) -> None:
        if session is not None:
            self._session = session
            return

        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise VadUnavailableError(
                "未安装 onnxruntime（运行 Silero VAD 所需的轻量 CPU 推理库）。"
                '请运行 `uv tool install --force --python 3.12 --with onnxruntime mlx-qwen3-asr` 或重新执行 `./install.sh transcribe`。'
            ) from exc

        resolved_path = Path(model_path) if model_path is not None else ensure_silero_vad_model()
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(resolved_path),
                providers=["CPUExecutionProvider"],
                sess_options=opts,
            )
        except Exception as exc:
            raise VadUnavailableError(f"无法加载 Silero VAD ONNX 模型（{resolved_path}）：{exc}") from exc

    def predict_probabilities(
        self,
        waveform: Any,
        *,
        sample_rate: int = SAMPLE_RATE,
    ) -> list[float]:
        """Run streaming Silero VAD v5 over 16 kHz mono float32 audio and return per-frame probabilities."""
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"SileroOnnxVad expects {SAMPLE_RATE} Hz audio, got {sample_rate}")
        try:
            import numpy as np
        except ImportError as exc:
            raise VadUnavailableError("缺少 numpy，无法运行 Silero VAD") from exc

        audio = np.asarray(waveform, dtype=np.float32).reshape(-1)
        total = int(audio.shape[0])
        if total == 0:
            return []

        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, SILERO_CONTEXT_SAMPLES), dtype=np.float32)
        sr_tensor = np.array(sample_rate, dtype=np.int64)
        probs: list[float] = []

        for offset in range(0, total, SILERO_WINDOW_SAMPLES):
            chunk = audio[offset : offset + SILERO_WINDOW_SAMPLES]
            if chunk.shape[0] < SILERO_WINDOW_SAMPLES:
                padded = np.zeros(SILERO_WINDOW_SAMPLES, dtype=np.float32)
                padded[: chunk.shape[0]] = chunk
                chunk = padded
            frame = chunk.reshape(1, SILERO_WINDOW_SAMPLES)
            model_input = np.concatenate([context, frame], axis=1)
            out, state = self._session.run(
                None,
                {"input": model_input, "state": state, "sr": sr_tensor},
            )
            probs.append(float(np.asarray(out).reshape(-1)[0]))
            context = frame[:, -SILERO_CONTEXT_SAMPLES:]

        return probs


def _clear_mlx_cache(mx_module: Any) -> None:
    clear_cache = getattr(mx_module, "clear_cache", None)
    if callable(clear_cache):
        clear_cache()
        return
    metal = getattr(mx_module, "metal", None)
    metal_clear = getattr(metal, "clear_cache", None)
    if callable(metal_clear):
        metal_clear()


def _import_mlx_runtime() -> dict[str, Any]:
    """Lazily import mlx_qwen3_asr internals; convert API/module mismatches to VadUnavailableError."""
    if importlib.util.find_spec("mlx_qwen3_asr") is None:
        raise VadUnavailableError("当前 Python 环境未安装 mlx-qwen3-asr，无法运行内置 VAD 转写流程。")
    try:
        import mlx.core as mx  # type: ignore[import-not-found]
    except ImportError as exc:
        if "Metal" in str(exc) or "metal" in str(exc):
            raise
        raise VadUnavailableError(f"当前 Python 环境无法导入 mlx（{exc}）。") from exc

    try:
        from mlx_qwen3_asr.audio import compute_features, load_audio_np  # type: ignore[import-not-found]
        from mlx_qwen3_asr.diarization import (  # type: ignore[import-not-found]
            build_speaker_segments_from_turns,
            diarize_chunk_items,
            diarize_word_segments,
            infer_speaker_turns,
            validate_diarization_config,
        )
        from mlx_qwen3_asr.forced_aligner import ForcedAligner  # type: ignore[import-not-found]
        from mlx_qwen3_asr.generate import (  # type: ignore[import-not-found]
            GenerationConfig,
            coerce_generation_result,
            generate_with_info,
            resolve_max_new_tokens,
        )
        from mlx_qwen3_asr.session import Session  # type: ignore[import-not-found]
        from mlx_qwen3_asr.tokenizer import canonicalize_language, parse_asr_output  # type: ignore[import-not-found]
        from mlx_qwen3_asr.transcribe import TranscriptionResult  # type: ignore[import-not-found]
        from mlx_qwen3_asr.writers import (  # type: ignore[import-not-found]
            write_json,
            write_srt,
            write_tsv,
            write_txt,
            write_vtt,
        )
    except ImportError as exc:
        raise VadUnavailableError(
            f"已安装的 mlx-qwen3-asr 版本接口不兼容（{exc}），无法运行内置 VAD 流程。"
        ) from exc

    return {
        "mx": mx,
        "compute_features": compute_features,
        "load_audio_np": load_audio_np,
        "build_speaker_segments_from_turns": build_speaker_segments_from_turns,
        "diarize_chunk_items": diarize_chunk_items,
        "diarize_word_segments": diarize_word_segments,
        "infer_speaker_turns": infer_speaker_turns,
        "validate_diarization_config": validate_diarization_config,
        "ForcedAligner": ForcedAligner,
        "GenerationConfig": GenerationConfig,
        "coerce_generation_result": coerce_generation_result,
        "generate_with_info": generate_with_info,
        "resolve_max_new_tokens": resolve_max_new_tokens,
        "Session": Session,
        "canonicalize_language": canonicalize_language,
        "parse_asr_output": parse_asr_output,
        "TranscriptionResult": TranscriptionResult,
        "write_json": write_json,
        "write_srt": write_srt,
        "write_tsv": write_tsv,
        "write_txt": write_txt,
        "write_vtt": write_vtt,
    }


def _make_mlx_chunk_transcriber(
    rt: dict[str, Any],
    *,
    session: Any,
    aligner: Any | None,
) -> Callable[..., ChunkTranscription]:
    mx = rt["mx"]
    compute_features = rt["compute_features"]
    GenerationConfig = rt["GenerationConfig"]
    coerce_generation_result = rt["coerce_generation_result"]
    generate_with_info = rt["generate_with_info"]
    resolve_max_new_tokens = rt["resolve_max_new_tokens"]
    canonicalize_language = rt["canonicalize_language"]
    parse_asr_output = rt["parse_asr_output"]

    def _transcribe_single_chunk(
        chunk_audio: Any,
        *,
        context: str,
        language: str | None,
        return_timestamps: bool,
    ) -> ChunkTranscription:
        chunk_duration_sec = float(len(chunk_audio) / SAMPLE_RATE)
        max_tokens = resolve_max_new_tokens(None, audio_duration_sec=chunk_duration_sec)
        gen_config = GenerationConfig(max_new_tokens=max_tokens, temperature=0.0)

        mel, feature_lens = compute_features(chunk_audio)
        audio_features, _ = session.model.audio_tower(mel.astype(session.dtype), feature_lens)
        n_audio_tokens = int(audio_features.shape[1])

        chunk_forced_lang = canonicalize_language(language)
        prompt_tokens = session.tokenizer.build_prompt_tokens(
            n_audio_tokens=n_audio_tokens,
            language=chunk_forced_lang,
            context=context,
        )
        input_ids = mx.array([prompt_tokens])
        seq_len = int(input_ids.shape[1])
        positions = mx.arange(seq_len)[None, :]
        position_ids = mx.stack([positions, positions, positions], axis=1)

        generation_output = generate_with_info(
            model=session.model,
            input_ids=input_ids,
            audio_features=audio_features,
            position_ids=position_ids,
            config=gen_config,
        )
        generation = coerce_generation_result(generation_output, gen_config)
        raw_text = session.tokenizer.decode(generation.tokens)
        lang, text = parse_asr_output(raw_text, user_language=chunk_forced_lang)
        lang = canonicalize_language(lang) or lang

        word_segments: list[dict[str, Any]] = []
        if return_timestamps and aligner is not None and text.strip():
            align_lang = chunk_forced_lang or lang
            if align_lang and align_lang != "unknown":
                aligned = aligner.align(chunk_audio, text, align_lang)
                for item in aligned:
                    word_segments.append(
                        {
                            "text": item.text,
                            "start": float(item.start_time),
                            "end": float(item.end_time),
                        }
                    )

        del mel, feature_lens, audio_features, input_ids, positions, position_ids
        del generation_output
        _clear_mlx_cache(mx)

        return ChunkTranscription(
            text=text,
            language=lang,
            segments=word_segments,
            finish_reason=generation.finish_reason,
            truncated=generation.truncated,
        )

    return _transcribe_single_chunk


def _write_vad_outputs(
    rt: dict[str, Any],
    result: Any,
    output_dir: Path,
    stem: str,
    *,
    return_timestamps: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rt["write_json"](result, str(output_dir / f"{stem}.json"))
    if not return_timestamps:
        return
    rt["write_txt"](result, str(output_dir / f"{stem}.txt"))
    if result.segments:
        rt["write_srt"](result, str(output_dir / f"{stem}.srt"))
        rt["write_vtt"](result, str(output_dir / f"{stem}.vtt"))
        rt["write_tsv"](result, str(output_dir / f"{stem}.tsv"))
    else:
        (output_dir / f"{stem}.srt").write_text("", encoding="utf-8")
        (output_dir / f"{stem}.vtt").write_text("WEBVTT\n\n", encoding="utf-8")
        (output_dir / f"{stem}.tsv").write_text("start\tend\ttext\n", encoding="utf-8")


def render_vad_formats(
    rt: dict[str, Any],
    result: Any,
    *,
    return_timestamps: bool,
) -> dict[str, str]:
    """Render MLX output formats in an isolated temp directory and return their UTF-8 contents."""
    with tempfile.TemporaryDirectory(prefix="qwen-asr-formats-") as tmp_dir:
        out = Path(tmp_dir)
        _write_vad_outputs(rt, result, out, "output", return_timestamps=return_timestamps)
        exts = ("json", "txt", "srt", "vtt", "tsv") if return_timestamps else ("json",)
        rendered: dict[str, str] = {}
        for ext in exts:
            path = out / f"output.{ext}"
            if path.is_file():
                rendered[ext] = path.read_text(encoding="utf-8")
        return rendered


def _run_mlx_vad_core(
    source: Path,
    *,
    model: str = DEFAULT_QWEN_MODEL,
    language: str | None = None,
    hotwords_context: str = "",
    return_timestamps: bool = True,
    diarize: bool = False,
    num_speakers: int | None = None,
    replacement_rules: Sequence[tuple[str, str]] = (),
    config: VadConfig = VadConfig(),
    run_on_worker: Callable[[Callable[[Any], Any]], Any] | None = None,
    runtime: dict[str, Any] | None = None,
    vad: Any | None = None,
    print_summary: bool = False,
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    """Shared CPU Silero VAD + MLX Qwen3-ASR execution pipeline."""
    rt = runtime if runtime is not None else _import_mlx_runtime()
    active_vad = vad if vad is not None else SileroOnnxVad()

    audio_np = rt["load_audio_np"](source, sr=SAMPLE_RATE)
    total_samples = int(audio_np.shape[0])
    total_sec = total_samples / SAMPLE_RATE if total_samples > 0 else 0.0

    frame_probs = active_vad.predict_probabilities(audio_np, sample_rate=SAMPLE_RATE)
    raw_spans = extract_speech_spans(
        frame_probs,
        total_samples=total_samples,
        sample_rate=SAMPLE_RATE,
        config=config,
    )
    grouped = group_speech_segments(
        raw_spans,
        total_samples=total_samples,
        sample_rate=SAMPLE_RATE,
        frame_probs=frame_probs,
        config=config,
    )
    if print_summary:
        speech_sec = sum(seg.duration_sec for seg in grouped)
        print(
            f"Silero VAD：检测到 {len(grouped)} 段人声（共 {speech_sec:.1f}s / 原音频 {total_sec:.1f}s）",
            flush=True,
        )

    canonicalize_language = rt["canonicalize_language"]
    forced_language = canonicalize_language(language)
    needs_alignment = bool(return_timestamps or diarize)

    diarization_config = None
    if diarize:
        diarization_config = rt["validate_diarization_config"](
            num_speakers=num_speakers,
            min_speakers=1,
            max_speakers=8,
        )

    state: dict[str, Any] = {"model_obj": None, "session": None, "aligner": None}

    def _run_serialized(fn: Callable[[Any], Any]) -> Any:
        if run_on_worker is not None:
            return run_on_worker(fn)
        if state["session"] is None:
            session = rt["Session"](model)
            state["session"] = session
            state["model_obj"] = session.model
        return fn(state["model_obj"])

    def _transcribe_chunk(
        chunk_audio: Any,
        *,
        context: str,
        language: str | None,
        return_timestamps: bool,
    ) -> ChunkTranscription:
        def _on_worker(loaded_model: Any) -> ChunkTranscription:
            if state["session"] is None or state["model_obj"] is not loaded_model:
                state["model_obj"] = loaded_model
                state["session"] = rt["Session"](loaded_model)
            if needs_alignment and state["aligner"] is None:
                state["aligner"] = rt["ForcedAligner"]()
            runner = _make_mlx_chunk_transcriber(
                rt,
                session=state["session"],
                aligner=state["aligner"],
            )
            return runner(
                chunk_audio,
                context=context,
                language=language,
                return_timestamps=return_timestamps,
            )

        return _run_serialized(_on_worker)

    try:
        merged = transcribe_vad_segments(
            audio_np,
            grouped,
            transcribe_chunk=_transcribe_chunk if grouped else (lambda *_a, **_kw: ChunkTranscription(text="")),
            hotwords_context=hotwords_context,
            language=forced_language,
            return_timestamps=needs_alignment,
            replacement_rules=replacement_rules,
            config=config,
        )
    finally:
        if state["aligner"] is not None:
            def _release_aligner(_loaded_model: Any) -> None:
                state["aligner"] = None
                state["session"] = None
                state["model_obj"] = None
                gc.collect()
                _clear_mlx_cache(rt["mx"])

            try:
                _run_serialized(_release_aligner)
            except Exception:  # noqa: BLE001
                state["aligner"] = None
                state["session"] = None
                state["model_obj"] = None
        else:
            state["session"] = None
            state["model_obj"] = None

    final_language = canonicalize_language(merged["language"]) or merged["language"]
    all_segments: list[dict[str, Any]] = list(merged["segments"] or [])
    out_segments: list[dict[str, Any]] | None = all_segments if return_timestamps else None
    speaker_segments: list[dict[str, Any]] | None = None

    if diarization_config is not None and total_samples > 0 and (all_segments or merged["chunks"]):
        speaker_turns = _run_serialized(
            lambda _loaded_model: rt["infer_speaker_turns"](
                audio_np, sr=SAMPLE_RATE, config=diarization_config
            )
        )
        labeled_segments = rt["diarize_word_segments"](all_segments, speaker_turns=speaker_turns)
        speaker_segments = rt["build_speaker_segments_from_turns"](
            speaker_turns=speaker_turns,
            word_segments=labeled_segments or all_segments,
            language=final_language,
        )
        if return_timestamps:
            out_segments = labeled_segments
        if not speaker_segments and merged["chunks"]:
            speaker_segments = rt["diarize_chunk_items"](
                merged["chunks"],
                speaker_turns=speaker_turns,
                language=final_language,
            )

    result = rt["TranscriptionResult"](
        text=merged["text"],
        language=final_language,
        segments=out_segments,
        chunks=merged["chunks"],
        speaker_segments=speaker_segments,
        finish_reason=merged["finish_reason"],
        truncated=bool(merged["truncated"]),
    )
    return rt, result, merged


def run_mlx_vad_with_shared_model(
    source: Path,
    *,
    model: str = DEFAULT_QWEN_MODEL,
    language: str | None = None,
    hotwords_context: str = "",
    return_timestamps: bool = True,
    diarize: bool = False,
    num_speakers: int | None = None,
    replacement_rules: Sequence[tuple[str, str]] = (),
    config: VadConfig = VadConfig(),
    run_on_worker: Callable[[Callable[[Any], Any]], Any] | None = None,
    runtime: dict[str, Any] | None = None,
    vad: Any | None = None,
) -> dict[str, Any]:
    """Run CPU Silero VAD + per-chunk serialized MLX inference reusing a preloaded model object.

    Silero VAD executes on CPU outside `run_on_worker` so it never blocks live dictation.
    Each speech chunk then runs inside `run_on_worker(lambda loaded_model: ...)` with
    `Session(loaded_model)`, guaranteeing zero duplicate weight loading and allowing
    higher-priority dictation jobs to interleave cleanly between chunks.
    """
    rt, result, _merged = _run_mlx_vad_core(
        source,
        model=model,
        language=language,
        hotwords_context=hotwords_context,
        return_timestamps=return_timestamps,
        diarize=diarize,
        num_speakers=num_speakers,
        replacement_rules=replacement_rules,
        config=config,
        run_on_worker=run_on_worker,
        runtime=runtime,
        vad=vad,
        print_summary=False,
    )
    formats = render_vad_formats(rt, result, return_timestamps=return_timestamps)
    return {
        "text": result.text,
        "language": result.language,
        "segments": result.segments,
        "chunks": result.chunks,
        "speaker_segments": result.speaker_segments,
        "finish_reason": result.finish_reason,
        "truncated": bool(result.truncated),
        "used_vad": True,
        "formats": formats,
    }


def run_mlx_vad_transcription(
    source: Path,
    output_dir: Path,
    *,
    model: str = DEFAULT_QWEN_MODEL,
    language: str | None = None,
    hotwords_context: str = "",
    return_timestamps: bool = True,
    diarize: bool = False,
    num_speakers: int | None = None,
    replacement_rules: Sequence[tuple[str, str]] = (),
    config: VadConfig = VadConfig(),
) -> dict[str, Any]:
    """Run CPU Silero VAD segmentation + single-load MLX Qwen3-ASR with rolling context."""
    rt, result, merged = _run_mlx_vad_core(
        source,
        model=model,
        language=language,
        hotwords_context=hotwords_context,
        return_timestamps=return_timestamps,
        diarize=diarize,
        num_speakers=num_speakers,
        replacement_rules=replacement_rules,
        config=config,
        print_summary=True,
    )
    _write_vad_outputs(rt, result, output_dir, source.stem, return_timestamps=return_timestamps)
    return merged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Silero VAD + Qwen3-ASR 滚动上下文转写工作进程")
    parser.add_argument("source", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_QWEN_MODEL)
    parser.add_argument("--language")
    parser.add_argument("--context", default="")
    parser.add_argument("--timestamps", action="store_true")
    parser.add_argument("--diarize", action="store_true")
    parser.add_argument("--num-speakers", type=int)
    parser.add_argument("--replacements-file", type=Path)
    parser.add_argument("--unavailable-reason-file", type=Path)
    args = parser.parse_args(argv)

    rules: list[tuple[str, str]] = []
    if args.replacements_file and args.replacements_file.is_file():
        raw_rules = json.loads(args.replacements_file.read_text(encoding="utf-8"))
        rules = [(str(w), str(r)) for w, r in raw_rules]

    try:
        run_mlx_vad_transcription(
            args.source,
            args.output_dir,
            model=args.model,
            language=args.language,
            hotwords_context=args.context,
            return_timestamps=args.timestamps,
            diarize=args.diarize,
            num_speakers=args.num_speakers,
            replacement_rules=rules,
        )
    except VadUnavailableError as exc:
        if args.unavailable_reason_file is not None:
            try:
                args.unavailable_reason_file.write_text(str(exc), encoding="utf-8")
            except OSError:
                print(str(exc), file=sys.stderr)
        else:
            print(str(exc), file=sys.stderr)
        return EXIT_VAD_UNAVAILABLE
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
