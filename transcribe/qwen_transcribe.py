#!/usr/bin/env python3
"""Add timed output and optional transcript review to the existing MLX Qwen CLI."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SHARED_DIR = Path.home() / ".local" / "share" / "qwen-dictation"
for _candidate, _marker in (
    (_REPO_ROOT, "core/textproc.py"),
    (_SHARED_DIR, "textproc.py"),
):
    try:
        _found = (_candidate / _marker).is_file()
    except OSError:
        _found = False
    if _found:
        _candidate_str = str(_candidate)
        if _candidate_str not in sys.path:
            sys.path.insert(0, _candidate_str)
        break

try:
    import core.textproc as _textproc
except ImportError:
    import textproc as _textproc

try:
    import core.llm_proofread as _llm_proofread
except ImportError:
    import llm_proofread as _llm_proofread

try:
    import core.asr_server as _asr_server
except ImportError:
    try:
        import asr_server as _asr_server
    except ImportError:
        _asr_server = None  # type: ignore[assignment]

DEFAULT_QWEN_MODEL = _textproc.DEFAULT_QWEN_MODEL
apply_replacements = _textproc.apply_replacements
format_hotwords = _textproc.format_hotwords
load_hotwords_file = _textproc.load_hotwords_file
load_replacements_file = _textproc.load_replacements_file
merge_hotwords = _textproc.merge_hotwords

DEFAULT_BATCH_MAX_CHARS = _llm_proofread.DEFAULT_BATCH_MAX_CHARS
LLMConfig = _llm_proofread.LLMConfig
OpenAICompatibleClient = _llm_proofread.OpenAICompatibleClient
PermanentProofreadError = _llm_proofread.PermanentProofreadError
PlainTextDocument = _llm_proofread.PlainTextDocument
ProofreadError = _llm_proofread.ProofreadError
ProofreadItem = _llm_proofread.ProofreadItem
TransientProofreadError = _llm_proofread.TransientProofreadError
build_proofread_prompt = _llm_proofread.build_proofread_prompt
load_llm_config = _llm_proofread.load_llm_config
proofread_batches = _llm_proofread.proofread_batches
proofread_with_api = _llm_proofread.proofread_with_api
split_plain_text = _llm_proofread.split_plain_text

DEFAULT_POLISH_MODE = "agy"
DEFAULT_AGY_MODEL = "gemini-4-neon-medium"
AGY_MODEL_ENV_VAR = "QWEN_TRANSCRIBE_AGY_MODEL"
POLISH_DIALOG_TIMEOUT_SEC = 15
_POLISH_TOOL_LABELS: dict[str, str] = {
    "agy": "Antigravity",
    "codex": "Codex",
    "claude": "Claude",
    "api": "API",
}
_SSH_ENV_VARS = ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY")
_NON_INTERACTIVE_ENV_VARS = (
    "CI",
    "GITHUB_ACTIONS",
    "BUILDKITE",
    "JENKINS_URL",
    "QWEN_TRANSCRIBE_NO_DIALOG",
)
_QUOTA_ERROR_RE = re.compile(
    r"(?:quota|credit|credits|rate\s*limit|limit\s*exceeded|usage\s*limit|"
    r"resource_exhausted|insufficient|exhausted|billing|too\s+many\s+requests|"
    r"\b429\b|额度|配额|余额|超限)",
    re.IGNORECASE,
)
_AUTH_ERROR_RE = re.compile(
    r"(?:not\s+logged\s+in|please\s+log\s*in|login\s+required|unauthenticated|"
    r"unauthorized|authentication|auth\s+failed|invalid\s+api\s+key|token\s+expired|"
    r"expired\s+token|sign\s+in|\b401\b|\b403\b|未登录|请先登录|认证失败|鉴权失败)",
    re.IGNORECASE,
)
_TRANSIENT_CLI_ERROR_RE = re.compile(
    r"(?:timed\s*out|timeout|connection\s+reset|temporarily\s+unavailable|"
    r"econnreset|econnrefused|service\s+unavailable|\b502\b|\b503\b|\b504\b)",
    re.IGNORECASE,
)
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)

LocalASRServerError = _asr_server.LocalASRServerError if _asr_server is not None else RuntimeError
ServerHealth = _asr_server.ServerHealth if _asr_server is not None else object
probe_local_server = _asr_server.probe_local_server if _asr_server is not None else None
transcribe_via_server = _asr_server.transcribe_via_server if _asr_server is not None else None


SCHEMA = {
    "type": "object",
    "properties": {
        "corrections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["id", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["corrections"],
    "additionalProperties": False,
}
TIMING = re.compile(r"^\d\d:\d\d:\d\d,\d{3} --> \d\d:\d\d:\d\d,\d{3}$")
VTT_TIMING = re.compile(r"^(?:\d{2}:)?\d{2}:\d{2}\.\d{3} --> (?:\d{2}:)?\d{2}:\d{2}\.\d{3}")
MOSS_SPEAKER = re.compile(r"^(S\d+:\s*)")
YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_URL_ID_SUFFIX_RE = re.compile(r"\s+\[[A-Za-z0-9_-]{11}\]$")
DEFAULT_URL_AUDIO_FORMAT = "bestaudio/best"
DEFAULT_URL_FILENAME_TEMPLATE = "%(title).120B [%(id)s].%(ext)s"


def is_url(value: str) -> bool:
    """Return True if *value* is an http(s) URL with a non-empty network host."""
    parsed = urlsplit(value.strip())
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def default_url_output_dir() -> Path:
    """Default transcript output directory when transcribing web URLs."""
    return (Path.home() / "Downloads" / "transcripts").expanduser().resolve()


def extract_youtube_video_id(url: str) -> str | None:
    """Extract the 11-character YouTube video ID from common YouTube URL formats."""
    parsed = urlsplit(url.strip())
    if parsed.scheme.lower() not in {"http", "https"}:
        return None
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]

    candidate: str | None = None
    segments = [seg for seg in parsed.path.split("/") if seg]
    if host == "youtu.be":
        if segments:
            candidate = segments[0]
    elif host in {"youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com"}:
        if parsed.path == "/watch":
            values = parse_qs(parsed.query).get("v")
            if values:
                candidate = values[0]
        elif len(segments) >= 2 and segments[0] in {"shorts", "live", "embed", "v"}:
            candidate = segments[1]

    if candidate and YOUTUBE_ID_RE.fullmatch(candidate):
        return candidate
    return None


def _find_existing_url_transcript_stem(
    out: Path,
    url: str,
    *,
    backend: str,
    timestamps: bool,
) -> str | None:
    """Find a unique already-transcribed stem for a known video ID in *out*."""
    video_id = extract_youtube_video_id(url)
    if not video_id or not out.is_dir():
        return None
    marker = f"[{video_id}]"
    matches: list[str] = []
    if backend == "moss":
        for entry in out.iterdir():
            if not entry.is_dir() or not entry.name.endswith(".moss"):
                continue
            stem = entry.name[: -len(".moss")]
            if stem.endswith(marker) and (entry / "subtitle.srt").is_file():
                matches.append(stem)
    else:
        expected_ext = ".txt" if timestamps else ".md"
        for entry in out.iterdir():
            if not entry.is_file() or entry.suffix != expected_ext:
                continue
            if entry.name.endswith(f".reviewed{expected_ext}"):
                continue
            stem = entry.stem
            if not stem.endswith(marker):
                continue
            if timestamps and not (out / f"{stem}.srt").is_file():
                continue
            matches.append(stem)
    return matches[0] if len(matches) == 1 else None


def _resolve_url_output_and_cache(
    url: str,
    *,
    output_dir: Path | None,
    backend: str,
    timestamps: bool,
    force: bool,
    keep_audio: bool,
) -> tuple[Path, str | None]:
    out = (output_dir or default_url_output_dir()).expanduser().resolve()
    cached = (
        None
        if (force or keep_audio)
        else _find_existing_url_transcript_stem(out, url, backend=backend, timestamps=timestamps)
    )
    return out, cached


def build_yt_dlp_command(
    yt_dlp: str,
    url: str,
    download_dir: Path,
    manifest_path: Path,
    *,
    cookies_from_browser: str | None = None,
) -> list[str]:
    """Build the headless audio-only yt-dlp invocation."""
    cmd = [
        yt_dlp,
        "--no-playlist",
        "--no-simulate",
        "-f",
        DEFAULT_URL_AUDIO_FORMAT,
        "--print-to-file",
        "after_move:filepath",
        str(manifest_path),
        "-P",
        str(download_dir),
        "-o",
        DEFAULT_URL_FILENAME_TEMPLATE,
    ]
    if cookies_from_browser:
        cmd += ["--cookies-from-browser", cookies_from_browser]
    cmd += ["--", url]
    return cmd


def _sanitize_leading_dot_filename(path: Path, download_dir: Path) -> Path:
    """Rename files whose video title starts with '.' so outputs are never hidden dotfiles on macOS."""
    if not path.name.startswith("."):
        return path
    cleaned_stem = path.stem.lstrip(".").strip() or "_"
    candidate = download_dir / f"{cleaned_stem}{path.suffix}"
    if candidate == path:
        return path
    if candidate.exists():
        # Avoid clobbering an existing file while staying inside download_dir.
        counter = 1
        while True:
            alt = download_dir / f"{cleaned_stem}_{counter}{path.suffix}"
            if not alt.exists():
                candidate = alt
                break
            counter += 1
    path.rename(candidate)
    return candidate.resolve()


def _resolve_downloaded_audio_path(
    manifest_path: Path,
    download_dir: Path,
    *,
    allow_dir_scan: bool,
) -> Path | None:
    resolved_dir = download_dir.resolve()
    if manifest_path.is_file():
        lines = [
            line.strip()
            for line in manifest_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()
        ]
        for raw_path in reversed(lines):
            candidate = Path(raw_path).expanduser()
            if not candidate.is_absolute():
                candidate = resolved_dir / candidate
            resolved = candidate.resolve()
            if resolved.is_file() and resolved.is_relative_to(resolved_dir):
                return _sanitize_leading_dot_filename(resolved, resolved_dir)
    if allow_dir_scan and resolved_dir.is_dir():
        candidates = [
            p
            for p in resolved_dir.iterdir()
            if p.is_file()
            and p.name != ".DS_Store"
            and p.suffix.lower() not in {".part", ".ytdl"}
        ]
        if len(candidates) == 1:
            resolved = candidates[0].resolve()
            if resolved.is_relative_to(resolved_dir):
                return _sanitize_leading_dot_filename(resolved, resolved_dir)
    return None


def download_url_audio(
    url: str,
    *,
    yt_dlp: str,
    download_dir: Path,
    cookies_from_browser: str | None = None,
    allow_dir_scan: bool = False,
) -> Path:
    """Silently download only the audio track for *url* into *download_dir* via yt-dlp."""
    download_dir.mkdir(parents=True, exist_ok=True)
    manifest_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            prefix="qwen-ytdlp-",
            suffix=".txt",
            encoding="utf-8",
            delete=False,
        ) as tf:
            manifest_path = Path(tf.name)
        cmd = build_yt_dlp_command(
            yt_dlp,
            url,
            download_dir,
            manifest_path,
            cookies_from_browser=cookies_from_browser,
        )
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            if cookies_from_browser:
                hint = "请检查链接是否有效、浏览器登录状态，或更新 yt-dlp（brew upgrade yt-dlp）。"
            else:
                hint = (
                    "如视频需要登录或触发平台限制，可尝试传入 --cookies-from-browser chrome"
                    "（或 safari），或更新 yt-dlp（brew upgrade yt-dlp）。"
                )
            raise RuntimeError(f"yt-dlp 下载纯音频失败（退出码 {proc.returncode}）：{url}。{hint}")
        downloaded = _resolve_downloaded_audio_path(
            manifest_path,
            download_dir,
            allow_dir_scan=allow_dir_scan,
        )
        if downloaded is None:
            raise RuntimeError(f"yt-dlp 执行成功但未找到下载的音频文件：{url}")
        return downloaded
    finally:
        if manifest_path is not None:
            _unlink_if_exists(manifest_path)


def _format_srt(cues: list[tuple[int, str, str]]) -> str:
    return "".join(f"{idx}\n{timing}\n{text}\n\n" for idx, timing, text in cues)


def _rewrite_file(path: Path, transform) -> None:
    if not path.is_file():
        return
    raw = path.read_text(encoding="utf-8")
    updated = transform(raw)
    if updated != raw:
        path.write_text(updated, encoding="utf-8")


def _replace_preserving_speaker(text: str, rules: list[tuple[str, str]], preserve_speaker: bool = False) -> str:
    if not rules:
        return text
    if preserve_speaker:
        match = MOSS_SPEAKER.match(text)
        if match:
            prefix = match.group(1)
            return prefix + apply_replacements(text[len(prefix) :], rules)
    return apply_replacements(text, rules)


def _markdown_title_from_stem(stem: str) -> str:
    """Derive a clean single-line Markdown H1 title from an output file stem."""
    cleaned = _URL_ID_SUFFIX_RE.sub("", stem).strip()
    title = " ".join((cleaned or stem).splitlines()).strip()
    return title or stem


def _format_markdown_transcript(title: str, body: str) -> str:
    cleaned_body = body.strip()
    if not cleaned_body:
        return f"# {title}\n"
    return f"# {title}\n\n{cleaned_body}\n"


def _split_markdown_heading_and_body(raw: str, fallback_title: str) -> tuple[str, str]:
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if lines and lines[0].startswith("# "):
        heading = lines[0][2:].strip() or fallback_title
        rest = lines[1:]
        if rest and not rest[0].strip():
            rest = rest[1:]
        return heading, "\n".join(rest)
    return fallback_title, normalized


def _apply_replacements_to_md(
    path: Path,
    rules: list[tuple[str, str]],
    *,
    fallback_title: str,
) -> None:
    if not rules:
        return

    def _transform(raw: str) -> str:
        heading, body = _split_markdown_heading_and_body(raw, fallback_title)
        updated_body = apply_replacements(body, rules)
        return _format_markdown_transcript(heading, updated_body)

    _rewrite_file(path, _transform)


def _apply_replacements_to_txt(path: Path, rules: list[tuple[str, str]], preserve_speaker: bool = False) -> None:
    if not rules:
        return

    def _transform(raw: str) -> str:
        if preserve_speaker:
            lines = [_replace_preserving_speaker(line, rules, preserve_speaker=True) for line in raw.splitlines()]
            return "\n".join(lines) + ("\n" if raw.endswith("\n") else "")
        return apply_replacements(raw, rules)

    _rewrite_file(path, _transform)


def _apply_replacements_to_srt(path: Path, rules: list[tuple[str, str]], preserve_speaker: bool = False) -> None:
    if not rules or not path.is_file():
        return
    if not path.read_text(encoding="utf-8-sig").strip():
        return
    cues = read_srt(path)
    updated_cues = [
        (
            idx,
            timing,
            "\n".join(_replace_preserving_speaker(line, rules, preserve_speaker=preserve_speaker) for line in text.splitlines()),
        )
        for idx, timing, text in cues
    ]
    if updated_cues != cues:
        path.write_text(_format_srt(updated_cues), encoding="utf-8")


def _apply_replacements_to_vtt(path: Path, rules: list[tuple[str, str]]) -> None:
    if not rules:
        return

    def _transform(raw: str) -> str:
        out_lines: list[str] = []
        in_cue = False
        for line in raw.splitlines():
            if not line.strip():
                in_cue = False
                out_lines.append(line)
            elif line.startswith("WEBVTT") or VTT_TIMING.match(line):
                in_cue = bool(VTT_TIMING.match(line))
                out_lines.append(line)
            elif in_cue:
                out_lines.append(apply_replacements(line, rules))
            else:
                out_lines.append(line)
        return "\n".join(out_lines) + ("\n" if raw.endswith("\n") else "")

    _rewrite_file(path, _transform)


def _apply_replacements_to_tsv(path: Path, rules: list[tuple[str, str]]) -> None:
    if not rules:
        return

    def _transform(raw: str) -> str:
        lines = raw.splitlines()
        if not lines:
            return raw
        out_lines = [lines[0]]
        for line in lines[1:]:
            parts = line.split("\t", 2)
            if len(parts) == 3:
                out_lines.append(f"{parts[0]}\t{parts[1]}\t{apply_replacements(parts[2], rules)}")
            else:
                out_lines.append(line)
        return "\n".join(out_lines) + ("\n" if raw.endswith("\n") else "")

    _rewrite_file(path, _transform)


def read_srt(path: Path) -> list[tuple[int, str, str]]:
    cues = []
    for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8-sig").strip()):
        lines = block.splitlines()
        if len(lines) < 3 or not lines[0].isdigit() or not TIMING.fullmatch(lines[1]):
            raise ValueError(f"无法解析 SRT 字幕块：{block[:80]!r}")
        cues.append((int(lines[0]), lines[1], "\n".join(lines[2:])))
    if not cues or [cue[0] for cue in cues] != list(range(1, len(cues) + 1)):
        raise ValueError("SRT 为空或编号不连续")
    return cues


def _to_proofread_items(entries: list[ProofreadItem] | list[tuple[int, str, str]]) -> list[ProofreadItem]:
    if not entries:
        return []
    first = entries[0]
    if isinstance(first, ProofreadItem):
        return list(entries)  # type: ignore[arg-type]
    return [ProofreadItem(id=i, text=text) for i, _, text in entries]  # type: ignore[misc]


def checked_corrections(payload: object, cues: list[ProofreadItem] | list[tuple[int, str, str]]) -> list[str]:
    return _llm_proofread.checked_corrections(payload, _to_proofread_items(cues))


@dataclass(frozen=True)
class _PolishOptions:
    mode: str
    hotwords: list[str]
    llm_config: LLMConfig | None
    batch_size: int | None
    max_chars: int | None
    overlap: int
    workers: int | None
    agy_model: str = DEFAULT_AGY_MODEL
    explicit: bool = False


def resolve_agy_model(
    cli_model: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve the Antigravity CLI model: --agy-model > QWEN_TRANSCRIBE_AGY_MODEL > default."""
    if cli_model is not None and cli_model.strip():
        return cli_model.strip()
    env_map = os.environ if env is None else env
    raw_env = env_map.get(AGY_MODEL_ENV_VAR)
    if isinstance(raw_env, str) and raw_env.strip():
        return raw_env.strip()
    return DEFAULT_AGY_MODEL


def build_agy_command(
    prompt: str,
    *,
    model: str = DEFAULT_AGY_MODEL,
    schema_json: str | None = None,
    agy_bin: str = "agy",
) -> list[str]:
    """Build the non-interactive sandboxed Antigravity CLI proofreading command."""
    resolved_schema = schema_json if schema_json is not None else json.dumps(SCHEMA, ensure_ascii=False)
    return [
        agy_bin,
        "-p",
        prompt,
        "--model",
        model,
        "--output-format",
        "json",
        "--json-schema",
        resolved_schema,
        "--disable-slash-commands",
        "--sandbox",
    ]


def _parse_json_lenient(text: str) -> object:
    cleaned = text.strip()
    fence = _CODE_FENCE_RE.match(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except ValueError:
        pass
    # Handle outputs with leading plain-text log lines followed by a JSON object line.
    for line in reversed(cleaned.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                return json.loads(stripped)
            except ValueError:
                continue
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return json.loads(cleaned[start : end + 1])
    raise ValueError("输出不是有效 JSON")


def _extract_cli_error_detail(stdout: str, stderr: str) -> str:
    for stream in (stdout, stderr):
        if not stream or not stream.strip():
            continue
        try:
            parsed = _parse_json_lenient(stream)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            err = parsed.get("error") or parsed.get("message")
            if isinstance(err, str) and err.strip():
                return " ".join(err.strip().splitlines())[:240]
    for stream in (stderr, stdout):
        if not stream:
            continue
        lines = [line.strip() for line in stream.splitlines() if line.strip()]
        if lines:
            return " ".join(lines[:2])[:240]
    return ""


def _classify_cli_error(
    tool_name: str,
    detail: str,
    *,
    returncode: int | None = None,
) -> ProofreadError:
    """Classify local CLI failures so quota/auth/permanent failures skip useless retries."""
    label = _POLISH_TOOL_LABELS.get(tool_name, tool_name)
    cleaned = detail.strip()
    if _QUOTA_ERROR_RE.search(cleaned):
        return PermanentProofreadError(f"{label} 额度不足或触发限额：{cleaned}")
    if _AUTH_ERROR_RE.search(cleaned):
        return PermanentProofreadError(f"{label} 未登录或认证失败：{cleaned}")
    if cleaned and _TRANSIENT_CLI_ERROR_RE.search(cleaned):
        return TransientProofreadError(f"{label} 暂时不可用：{cleaned}")
    if returncode is not None:
        if cleaned:
            return PermanentProofreadError(f"{label} 运行失败（退出码 {returncode}）：{cleaned}")
        return PermanentProofreadError(f"{label} 运行失败（退出码 {returncode}）")
    if cleaned:
        return PermanentProofreadError(f"{label} 运行失败：{cleaned}")
    return PermanentProofreadError(f"{label} 运行失败")


def _extract_agy_json_payload(stdout_text: str) -> object:
    raw = _parse_json_lenient(stdout_text)
    if isinstance(raw, dict):
        status = str(raw.get("status") or "").strip().upper()
        if status and status != "SUCCESS":
            detail = str(raw.get("error") or raw.get("message") or status).strip()
            raise _classify_cli_error("agy", detail)
        if "structured_output" in raw and isinstance(raw["structured_output"], dict):
            return raw["structured_output"]
        if "corrections" in raw:
            return raw
        for key in ("response", "result"):
            val = raw.get(key)
            if isinstance(val, str) and val.strip():
                return _parse_json_lenient(val)
    return raw


def review_with_agy(
    cues: list[ProofreadItem] | list[tuple[int, str, str]],
    work_dir: Path,
    hotwords: list[str] | None = None,
    *,
    model: str | None = None,
    batch_size: int | None = None,
    max_chars: int | None = None,
    overlap: int = 3,
    max_workers: int = 1,
    checkpoint_path: Path | None = None,
    cleanup_checkpoint: bool = True,
    validate_batch: Callable[[list[ProofreadItem], list[str]], None] | None = None,
) -> list[str]:
    if not shutil.which("agy"):
        raise PermanentProofreadError("未找到 agy 命令")
    items = _to_proofread_items(cues)
    if not items:
        return []
    resolved_model = resolve_agy_model(model)
    schema_json = json.dumps(SCHEMA, ensure_ascii=False)

    def _run_batch(batch: list[ProofreadItem], context: list[ProofreadItem]) -> list[str]:
        prompt = build_proofread_prompt(
            batch,
            context_items=context,
            hotwords=hotwords,
            include_system_instructions=True,
        )
        command = build_agy_command(prompt, model=resolved_model, schema_json=schema_json)
        try:
            proc = subprocess.run(
                command,
                text=True,
                capture_output=True,
                check=False,
                cwd=str(work_dir),
            )
        except OSError as exc:
            raise PermanentProofreadError(f"无法启动 agy 命令：{exc}") from exc
        if proc.returncode != 0:
            detail = _extract_cli_error_detail(proc.stdout or "", proc.stderr or "")
            raise _classify_cli_error("agy", detail, returncode=proc.returncode)
        try:
            payload = _extract_agy_json_payload(proc.stdout or "")
            return _llm_proofread.checked_corrections(payload, batch)
        except ProofreadError:
            raise
        except ValueError as exc:
            raise TransientProofreadError(f"Antigravity 校订输出解析失败：{exc}") from exc

    return proofread_batches(
        items,
        _run_batch,
        batch_size=batch_size,
        max_chars=max_chars,
        overlap=overlap,
        max_workers=max_workers,
        checkpoint_path=checkpoint_path,
        checkpoint_key=f"agy|{resolved_model}|" + ",".join(hotwords or ()),
        cleanup_checkpoint=cleanup_checkpoint,
        validate_batch=validate_batch,
    )


def _validate_moss_speakers(batch: list[ProofreadItem], texts: list[str]) -> None:
    for item, new in zip(batch, texts):
        label = MOSS_SPEAKER.match(item.text.strip())
        if label and not new.strip().startswith(label.group()):
            raise ValueError("校订结果改动了 MOSS 说话人标签，已拒绝写回")


def review_with_codex(
    cues: list[ProofreadItem] | list[tuple[int, str, str]],
    work_dir: Path,
    hotwords: list[str] | None = None,
    *,
    batch_size: int | None = None,
    max_chars: int | None = None,
    overlap: int = 3,
    max_workers: int = 1,
    checkpoint_path: Path | None = None,
    cleanup_checkpoint: bool = True,
    validate_batch: Callable[[list[ProofreadItem], list[str]], None] | None = None,
) -> list[str]:
    if not shutil.which("codex"):
        raise PermanentProofreadError("没有找到 codex 命令")
    items = _to_proofread_items(cues)
    if not items:
        return []
    with tempfile.TemporaryDirectory(prefix="qwen-review-") as temp_name:
        temp = Path(temp_name)
        schema = temp / "schema.json"
        schema.write_text(json.dumps(SCHEMA), encoding="utf-8")

        def _run_batch(batch: list[ProofreadItem], context: list[ProofreadItem]) -> list[str]:
            response = temp / f"response-{batch[0].id}.json"
            prompt = build_proofread_prompt(
                batch,
                context_items=context,
                hotwords=hotwords,
                include_system_instructions=True,
            )
            command = [
                "codex", "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only",
                "--cd", str(work_dir), "--output-schema", str(schema),
                "--output-last-message", str(response), "-",
            ]
            try:
                proc = subprocess.run(
                    command,
                    input=prompt,
                    text=True,
                    capture_output=True,
                    check=False,
                )
            except OSError as exc:
                raise PermanentProofreadError(f"无法启动 codex 命令：{exc}") from exc
            if proc.returncode != 0:
                detail = _extract_cli_error_detail(proc.stdout or "", proc.stderr or "")
                raise _classify_cli_error("codex", detail, returncode=proc.returncode)
            try:
                raw = json.loads(response.read_text(encoding="utf-8"))
                return _llm_proofread.checked_corrections(raw, batch)
            except (OSError, ValueError) as exc:
                raise TransientProofreadError(f"Codex 校订失败：{exc}") from exc

        return proofread_batches(
            items,
            _run_batch,
            batch_size=batch_size,
            max_chars=max_chars,
            overlap=overlap,
            max_workers=max_workers,
            checkpoint_path=checkpoint_path,
            checkpoint_key="codex|" + ",".join(hotwords or ()),
            cleanup_checkpoint=cleanup_checkpoint,
            validate_batch=validate_batch,
        )


def _extract_claude_json_payload(stdout_text: str) -> object:
    raw = _parse_json_lenient(stdout_text)
    if isinstance(raw, dict):
        if "structured_output" in raw and isinstance(raw["structured_output"], dict):
            return raw["structured_output"]
        if "corrections" in raw:
            return raw
        result = raw.get("result")
        if isinstance(result, str) and result.strip():
            return _parse_json_lenient(result)
    return raw


def review_with_claude(
    cues: list[ProofreadItem] | list[tuple[int, str, str]],
    work_dir: Path,
    hotwords: list[str] | None = None,
    *,
    batch_size: int | None = None,
    max_chars: int | None = None,
    overlap: int = 3,
    max_workers: int = 1,
    checkpoint_path: Path | None = None,
    cleanup_checkpoint: bool = True,
    validate_batch: Callable[[list[ProofreadItem], list[str]], None] | None = None,
) -> list[str]:
    if not shutil.which("claude"):
        raise PermanentProofreadError("没有找到 claude 命令")
    items = _to_proofread_items(cues)
    if not items:
        return []
    schema_json = json.dumps(SCHEMA, ensure_ascii=False)

    def _run_batch(batch: list[ProofreadItem], context: list[ProofreadItem]) -> list[str]:
        prompt = build_proofread_prompt(
            batch,
            context_items=context,
            hotwords=hotwords,
            include_system_instructions=True,
        )
        command = [
            "claude", "-p",
            "--output-format", "json",
            "--json-schema", schema_json,
        ]
        try:
            proc = subprocess.run(
                command,
                input=prompt,
                text=True,
                capture_output=True,
                check=False,
                cwd=str(work_dir),
            )
        except OSError as exc:
            raise PermanentProofreadError(f"无法启动 claude 命令：{exc}") from exc
        if proc.returncode != 0:
            detail = _extract_cli_error_detail(proc.stdout or "", proc.stderr or "")
            raise _classify_cli_error("claude", detail, returncode=proc.returncode)
        try:
            payload = _extract_claude_json_payload(proc.stdout or "")
            return _llm_proofread.checked_corrections(payload, batch)
        except ProofreadError:
            raise
        except ValueError as exc:
            raise TransientProofreadError(f"Claude 校订失败：{exc}") from exc

    return proofread_batches(
        items,
        _run_batch,
        batch_size=batch_size,
        max_chars=max_chars,
        overlap=overlap,
        max_workers=max_workers,
        checkpoint_path=checkpoint_path,
        checkpoint_key="claude|" + ",".join(hotwords or ()),
        cleanup_checkpoint=cleanup_checkpoint,
        validate_batch=validate_batch,
    )


class _DialogUnavailableError(RuntimeError):
    """Raised when macOS native dialog cannot be displayed (e.g. headless WindowServer)."""


def _escape_applescript_string(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    escaped = normalized.replace("\\", "\\\\").replace('"', '\\"')
    return escaped.replace("\n", "\\n")


def _is_truthy_env(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() not in {"", "0", "false", "no", "off"}


def _can_show_macos_dialog(
    *,
    env: Mapping[str, str] | None = None,
    platform: str | None = None,
) -> bool:
    """Return True only in an interactive local macOS desktop environment."""
    active_platform = sys.platform if platform is None else platform
    if active_platform != "darwin":
        return False
    env_map = os.environ if env is None else env
    if any((env_map.get(k) or "").strip() for k in _SSH_ENV_VARS):
        return False
    if any(_is_truthy_env(env_map.get(k)) for k in _NON_INTERACTIVE_ENV_VARS):
        return False
    if (env_map.get("TERM") or "").strip().lower() == "dumb":
        return False
    if not shutil.which("osascript"):
        return False
    stdin_tty = bool(getattr(sys.stdin, "isatty", lambda: False)())
    stdout_tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
    return stdin_tty and stdout_tty


def _parse_osascript_dialog_output(stdout: str) -> tuple[str | None, bool]:
    text = (stdout or "").strip()
    gave_up = False
    gave_up_match = re.search(r"gave up\s*:\s*(true|false)", text, re.IGNORECASE)
    if gave_up_match:
        gave_up = gave_up_match.group(1).lower() == "true"
    button: str | None = None
    btn_match = re.search(r"button returned\s*:\s*(.*?)(?:,\s*gave up\s*:|$)", text, re.IGNORECASE)
    if btn_match:
        candidate = btn_match.group(1).strip()
        if candidate:
            button = candidate
    return button, gave_up


def _run_osascript_dialog(script: str, *, timeout_sec: int) -> tuple[str | None, bool, bool]:
    """Execute an AppleScript display dialog and return (button, gave_up, user_canceled)."""
    try:
        proc = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            check=False,
            timeout=max(1, int(timeout_sec)) + 5,
        )
    except subprocess.TimeoutExpired:
        return None, True, False
    except OSError as exc:
        raise _DialogUnavailableError(str(exc)) from exc

    if proc.returncode != 0:
        err = (proc.stderr or "").strip()
        if "-128" in err or "User canceled" in err:
            return None, False, True
        raise _DialogUnavailableError(err or f"osascript exited with {proc.returncode}")

    button, gave_up = _parse_osascript_dialog_output(proc.stdout or "")
    return button, gave_up, False


def prompt_macos_polish_choice(
    *,
    target_label: str,
    timeout_sec: int = POLISH_DIALOG_TIMEOUT_SEC,
) -> str | None:
    """Show the native macOS polish-backend picker (15s timeout defaults to Antigravity)."""
    btn_keep = "保留原稿"
    btn_codex = "Codex"
    btn_agy = "Antigravity（默认）"
    msg = (
        f"转写已完成（{target_label}），原始文字稿已保存。\n"
        f"请选择本次润色校订方式（{timeout_sec} 秒未操作将自动使用 Antigravity）："
    )
    script = (
        f'display dialog "{_escape_applescript_string(msg)}" '
        f'with title "Qwen 转写校订" '
        f'buttons {{"{btn_keep}", "{btn_codex}", "{btn_agy}"}} '
        f'default button "{btn_agy}" '
        f'cancel button "{btn_keep}" '
        f"giving up after {int(timeout_sec)}"
    )
    try:
        button, gave_up, canceled = _run_osascript_dialog(script, timeout_sec=timeout_sec)
    except _DialogUnavailableError:
        return DEFAULT_POLISH_MODE
    if canceled:
        return None
    if gave_up:
        return DEFAULT_POLISH_MODE
    if button == btn_agy:
        return "agy"
    if button == btn_codex:
        return "codex"
    return None


def prompt_macos_polish_fallback(
    *,
    failed_mode: str,
    alt_mode: str,
    reason: str,
    timeout_sec: int = POLISH_DIALOG_TIMEOUT_SEC,
) -> bool:
    """Ask user whether to switch to the alternative backend after a failure (15s timeout keeps raw)."""
    failed_label = _POLISH_TOOL_LABELS.get(failed_mode, failed_mode)
    alt_label = _POLISH_TOOL_LABELS.get(alt_mode, alt_mode)
    btn_keep = "保留原稿"
    btn_switch = f"切换到 {alt_label}"
    short_reason = " ".join((reason or "未知错误").splitlines()).strip()[:200]
    msg = (
        f"{failed_label} 校订失败：{short_reason}\n\n"
        f"是否改用 {alt_label} 继续校订？\n"
        f"（{timeout_sec} 秒未操作将默认保留原稿）"
    )
    script = (
        f'display dialog "{_escape_applescript_string(msg)}" '
        f'with title "Qwen 转写校订失败" '
        f'buttons {{"{btn_switch}", "{btn_keep}"}} '
        f'default button "{btn_keep}" '
        f'cancel button "{btn_keep}" '
        f"giving up after {int(timeout_sec)}"
    )
    try:
        button, gave_up, canceled = _run_osascript_dialog(script, timeout_sec=timeout_sec)
    except _DialogUnavailableError:
        return False
    if canceled or gave_up:
        return False
    return button == btn_switch


def _review_items(
    items: list[ProofreadItem],
    options: _PolishOptions,
    *,
    work_dir: Path,
    checkpoint_path: Path,
    validate_batch: Callable[[list[ProofreadItem], list[str]], None] | None = None,
) -> list[str]:
    if not items:
        return []
    if options.mode == "api":
        assert options.llm_config is not None
        with OpenAICompatibleClient(options.llm_config) as client:
            return proofread_with_api(
                items,
                client,
                hotwords=options.hotwords,
                batch_size=options.batch_size,
                max_chars=options.max_chars,
                overlap=options.overlap,
                max_workers=options.workers if options.workers is not None else 4,
                checkpoint_path=checkpoint_path,
                cleanup_checkpoint=False,
                validate_batch=validate_batch,
            )
    if options.mode == "agy":
        return review_with_agy(
            items,
            work_dir,
            hotwords=options.hotwords,
            model=options.agy_model,
            batch_size=options.batch_size,
            max_chars=options.max_chars,
            overlap=options.overlap,
            max_workers=options.workers if options.workers is not None else 1,
            checkpoint_path=checkpoint_path,
            cleanup_checkpoint=False,
            validate_batch=validate_batch,
        )
    if options.mode == "claude":
        return review_with_claude(
            items,
            work_dir,
            hotwords=options.hotwords,
            batch_size=options.batch_size,
            max_chars=options.max_chars,
            overlap=options.overlap,
            max_workers=options.workers if options.workers is not None else 1,
            checkpoint_path=checkpoint_path,
            cleanup_checkpoint=False,
            validate_batch=validate_batch,
        )
    return review_with_codex(
        items,
        work_dir,
        hotwords=options.hotwords,
        batch_size=options.batch_size,
        max_chars=options.max_chars,
        overlap=options.overlap,
        max_workers=options.workers if options.workers is not None else 1,
        checkpoint_path=checkpoint_path,
        cleanup_checkpoint=False,
        validate_batch=validate_batch,
    )


def _review_items_or_fallback(
    items: list[ProofreadItem],
    options: _PolishOptions,
    *,
    work_dir: Path,
    checkpoint_path: Path,
    validate_batch: Callable[[list[ProofreadItem], list[str]], None] | None = None,
) -> list[str] | None:
    """Run proofreading, degrading gracefully to raw output when a local CLI agent fails."""
    try:
        return _review_items(
            items,
            options,
            work_dir=work_dir,
            checkpoint_path=checkpoint_path,
            validate_batch=validate_batch,
        )
    except (ProofreadError, subprocess.CalledProcessError, OSError, RuntimeError, ValueError) as exc:
        if options.mode == "api":
            raise
        print(f"{options.mode} 未被调用（{exc}），已保留原始转写结果。")
        return None


def _polish_items_with_optional_dialog(
    items: list[ProofreadItem],
    options: _PolishOptions,
    *,
    target_label: str,
    work_dir: Path,
    checkpoint_path: Path,
    validate_batch: Callable[[list[ProofreadItem], list[str]], None] | None = None,
) -> tuple[list[str] | None, str | None]:
    """Run proofreading with optional macOS desktop picker and failure-switch confirmation."""
    if not items:
        return None, None

    if options.explicit:
        texts = _review_items_or_fallback(
            items,
            options,
            work_dir=work_dir,
            checkpoint_path=checkpoint_path,
            validate_batch=validate_batch,
        )
        return texts, (options.mode if texts is not None else None)

    interactive = _can_show_macos_dialog() and bool(shutil.which("agy") or shutil.which("codex"))
    chosen_mode: str | None
    if interactive:
        chosen_mode = prompt_macos_polish_choice(target_label=target_label)
        if chosen_mode is None:
            print("已选择保留原始转写稿，跳过校订。")
            return None, None
    else:
        chosen_mode = options.mode

    chosen_options = _PolishOptions(
        mode=chosen_mode,
        hotwords=options.hotwords,
        llm_config=options.llm_config,
        batch_size=options.batch_size,
        max_chars=options.max_chars,
        overlap=options.overlap,
        workers=options.workers,
        agy_model=options.agy_model,
        explicit=False,
    )
    try:
        texts = _review_items(
            items,
            chosen_options,
            work_dir=work_dir,
            checkpoint_path=checkpoint_path,
            validate_batch=validate_batch,
        )
        return texts, chosen_mode
    except (ProofreadError, subprocess.CalledProcessError, OSError, RuntimeError, ValueError) as exc:
        reason = str(exc).strip() or exc.__class__.__name__
        print(f"{chosen_mode} 未被调用（{reason}），已保留原始转写结果。")
        if interactive and chosen_mode in ("agy", "codex"):
            alt_mode = "codex" if chosen_mode == "agy" else "agy"
            if shutil.which(alt_mode) and prompt_macos_polish_fallback(
                failed_mode=chosen_mode,
                alt_mode=alt_mode,
                reason=reason,
            ):
                alt_options = _PolishOptions(
                    mode=alt_mode,
                    hotwords=options.hotwords,
                    llm_config=options.llm_config,
                    batch_size=options.batch_size,
                    max_chars=options.max_chars,
                    overlap=options.overlap,
                    workers=options.workers,
                    agy_model=options.agy_model,
                    explicit=False,
                )
                alt_texts = _review_items_or_fallback(
                    items,
                    alt_options,
                    work_dir=work_dir,
                    checkpoint_path=checkpoint_path,
                    validate_batch=validate_batch,
                )
                return alt_texts, (alt_mode if alt_texts is not None else None)
        return None, None


def _unlink_if_exists(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def write_reviewed(
    cues: list[tuple[int, str, str]],
    texts: list[str],
    base: Path,
    *,
    mode: str = "codex",
) -> None:
    srt = base.with_name(base.name + ".srt")
    txt = base.with_name(base.name + ".txt")
    srt_body = _format_srt([(i, timing, new) for (i, timing, _), new in zip(cues, texts)])
    txt_body = "\n".join(texts) + "\n"
    edits = sum(1 for (_, _, old), new in zip(cues, texts) if old != new)
    srt.write_text(srt_body, encoding="utf-8")
    txt.write_text(txt_body, encoding="utf-8")
    print(f"已使用 {mode} 完成转录校订：{txt}（修改 {edits} 条）")


def write_reviewed_markdown(
    doc: PlainTextDocument,
    texts: list[str],
    base: Path,
    *,
    title: str,
    mode: str = "codex",
) -> None:
    md = base.with_name(base.name + ".md")
    md_body = _format_markdown_transcript(title, doc.render(texts))
    edits = sum(1 for item, new in zip(doc.items, texts) if item.text != new)
    md.write_text(md_body, encoding="utf-8")
    print(f"已使用 {mode} 完成转录校订：{md}（修改 {edits} 处）")


_VAD_UNAVAILABLE_EXIT_CODE = 75


@dataclass(frozen=True)
class _QwenRunOptions:
    model_name: str
    language: str | None
    merged_context: str
    timestamps: bool
    diarize: bool
    num_speakers: int | None
    replacement_rules: list[tuple[str, str]]
    use_vad: bool


def _resolve_vad_worker_script() -> Path | None:
    for candidate in (
        _REPO_ROOT / "core" / "vad_transcribe.py",
        _SHARED_DIR / "vad_transcribe.py",
    ):
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def _is_python_basename(name: str) -> bool:
    base = Path(name).name.lower()
    return base == "python" or base.startswith("python3")


def _resolve_mlx_python(engine_path: str) -> list[str] | None:
    override = os.environ.get("QWEN_TRANSCRIBE_MLX_PYTHON", "").strip()
    if override:
        return [override]
    try:
        with Path(engine_path).open("rb") as fh:
            first_line = fh.readline(512)
    except OSError:
        return None
    if not first_line.startswith(b"#!"):
        return None
    shebang = first_line[2:].decode("utf-8", errors="ignore").strip()
    if not shebang:
        return None
    # Direct path (even if it contains spaces): check verbatim before tokenizing.
    direct = Path(shebang)
    if direct.is_file() and _is_python_basename(direct.name):
        return [shebang]
    try:
        parts = shlex.split(shebang)
    except ValueError:
        return None
    if not parts:
        return None
    first_name = Path(parts[0]).name.lower()
    if _is_python_basename(first_name):
        return parts
    if first_name == "env":
        for token in parts[1:]:
            if token.startswith("-"):
                continue
            return parts if _is_python_basename(token) else None
    return None


def _append_common_qwen_flags(cmd: list[str], options: _QwenRunOptions) -> None:
    if options.timestamps:
        cmd.append("--timestamps")
    if options.language:
        cmd += ["--language", options.language]
    if options.merged_context:
        cmd += ["--context", options.merged_context]
    if options.diarize:
        cmd.append("--diarize")
    if options.num_speakers:
        cmd += ["--num-speakers", str(options.num_speakers)]


def _run_qwen_with_vad_or_fallback(
    *,
    engine: str,
    source: Path,
    out: Path,
    options: _QwenRunOptions,
) -> None:
    if options.use_vad:
        worker_script = _resolve_vad_worker_script()
        mlx_python = _resolve_mlx_python(engine)
        if worker_script is not None and mlx_python is not None:
            vad_cmd = [
                *mlx_python,
                str(worker_script),
                str(source),
                "--output-dir",
                str(out),
                "--model",
                options.model_name,
            ]
            _append_common_qwen_flags(vad_cmd, options)

            rules_tmp: Path | None = None
            reason_tmp: Path | None = None
            try:
                if options.replacement_rules:
                    with tempfile.NamedTemporaryFile(
                        mode="w",
                        suffix=".json",
                        prefix="qwen-vad-rules-",
                        encoding="utf-8",
                        delete=False,
                    ) as tf:
                        json.dump(options.replacement_rules, tf, ensure_ascii=False)
                        rules_tmp = Path(tf.name)
                    vad_cmd += ["--replacements-file", str(rules_tmp)]

                with tempfile.NamedTemporaryFile(
                    mode="w",
                    suffix=".txt",
                    prefix="qwen-vad-reason-",
                    encoding="utf-8",
                    delete=False,
                ) as rf:
                    reason_tmp = Path(rf.name)
                vad_cmd += ["--unavailable-reason-file", str(reason_tmp)]

                proc = subprocess.run(vad_cmd, check=False)
                unavailable_reason = ""
                if reason_tmp.is_file():
                    unavailable_reason = reason_tmp.read_text(encoding="utf-8").strip()
            finally:
                if rules_tmp is not None:
                    _unlink_if_exists(rules_tmp)
                if reason_tmp is not None:
                    _unlink_if_exists(reason_tmp)

            if proc.returncode == 0:
                return
            if proc.returncode == _VAD_UNAVAILABLE_EXIT_CODE:
                reason = unavailable_reason or "缺少 Silero VAD 运行依赖"
                print(
                    f"警告：Silero VAD 不可用（{reason}），已自动回退到默认切分流程继续转写。"
                    "如需跳过检测，可显式传入 --no-vad。",
                    file=sys.stderr,
                )
            else:
                raise subprocess.CalledProcessError(proc.returncode, vad_cmd)
        else:
            print(
                "警告：未找到 Silero VAD 工作脚本或 mlx-qwen3-asr 的 Python 环境，"
                "已自动回退到默认切分流程继续转写。如需启用 Silero VAD，请重新运行 `./install.sh transcribe`。",
                file=sys.stderr,
            )

    command = [
        engine,
        str(source),
        "--model",
        options.model_name,
        "-f",
        "all" if options.timestamps else "json",
        "-o",
        str(out),
        "--quiet",
    ]
    _append_common_qwen_flags(command, options)
    subprocess.run(command, check=True)


def _format_ts_srt(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000.0)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _format_ts_vtt(seconds: float) -> str:
    return _format_ts_srt(seconds).replace(",", ".")


def _write_server_outputs(
    payload: dict[str, object],
    out: Path,
    stem: str,
    *,
    timestamps: bool,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    raw_formats = payload.get("formats")
    formats = raw_formats if isinstance(raw_formats, dict) else {}

    if not timestamps:
        text = str(payload.get("text") or "").rstrip()
        title = _markdown_title_from_stem(stem)
        (out / f"{stem}.md").write_text(_format_markdown_transcript(title, text), encoding="utf-8")
        return

    if isinstance(formats.get("json"), str):
        (out / f"{stem}.json").write_text(formats["json"], encoding="utf-8")
    else:
        json_data: dict[str, object] = {
            "text": str(payload.get("text") or ""),
            "language": str(payload.get("language") or "unknown"),
        }
        for key in ("finish_reason", "truncated", "segments", "speaker_segments", "chunks"):
            val = payload.get(key)
            if val is not None:
                json_data[key] = val
        (out / f"{stem}.json").write_text(
            json.dumps(json_data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    text = str(payload.get("text") or "")
    (out / f"{stem}.txt").write_text(
        formats["txt"] if isinstance(formats.get("txt"), str) else text + "\n",
        encoding="utf-8",
    )

    segments = payload.get("segments") if isinstance(payload.get("segments"), list) else []
    if isinstance(formats.get("srt"), str):
        (out / f"{stem}.srt").write_text(formats["srt"], encoding="utf-8")
    elif segments:
        lines = []
        for idx, seg in enumerate(segments, 1):
            start = _format_ts_srt(float(seg.get("start", 0.0)))
            end = _format_ts_srt(float(seg.get("end", 0.0)))
            lines.append(f"{idx}\n{start} --> {end}\n{seg.get('text', '')}\n\n")
        (out / f"{stem}.srt").write_text("".join(lines), encoding="utf-8")
    else:
        (out / f"{stem}.srt").write_text("", encoding="utf-8")

    if isinstance(formats.get("vtt"), str):
        (out / f"{stem}.vtt").write_text(formats["vtt"], encoding="utf-8")
    elif segments:
        lines = ["WEBVTT\n\n"]
        for seg in segments:
            start = _format_ts_vtt(float(seg.get("start", 0.0)))
            end = _format_ts_vtt(float(seg.get("end", 0.0)))
            lines.append(f"{start} --> {end}\n{seg.get('text', '')}\n\n")
        (out / f"{stem}.vtt").write_text("".join(lines), encoding="utf-8")
    else:
        (out / f"{stem}.vtt").write_text("WEBVTT\n\n", encoding="utf-8")

    if isinstance(formats.get("tsv"), str):
        (out / f"{stem}.tsv").write_text(formats["tsv"], encoding="utf-8")
    else:
        tsv_lines = ["start\tend\ttext\n"]
        for seg in segments:
            start_ms = int(round(float(seg.get("start", 0.0)) * 1000))
            end_ms = int(round(float(seg.get("end", 0.0)) * 1000))
            tsv_lines.append(f"{start_ms}\t{end_ms}\t{seg.get('text', '')}\n")
        (out / f"{stem}.tsv").write_text("".join(tsv_lines), encoding="utf-8")


def _select_local_server(
    *,
    backend: str,
    force_local: bool,
    server_url: str | None,
    model_name: str,
    diarize: bool,
) -> ServerHealth | None:
    if backend != "qwen" or force_local or probe_local_server is None or transcribe_via_server is None:
        return None
    health = probe_local_server(server_url=server_url)
    if health is None:
        return None
    if health.model != model_name:
        return None
    if diarize and not health.diarize_available:
        return None
    return health


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="在现有 Qwen3-ASR MLX 流程上增加时间轴、说话人和可选 Agent 校订")
    parser.add_argument(
        "sources",
        nargs="+",
        metavar="SOURCE",
        help="本地音频/视频文件路径，或网页链接（如 YouTube URL，自动静默拉取纯音轨）",
    )
    parser.add_argument("--backend", choices=["qwen", "moss"], default="qwen")
    parser.add_argument("--language", help="例如 Chinese；默认自动识别")
    parser.add_argument("--context", help="人名、财经术语等本次额外识别提示（默认与全局热词表合并）")
    parser.add_argument("--no-global-hotwords", action="store_true", help="忽略全局热词表（~/.config/qwen-dictation/hotwords.txt）")
    parser.add_argument("--no-replacements", action="store_true", help="跳过全局替换规则（~/.config/qwen-dictation/replacements.txt），保留模型原始文本")
    parser.add_argument("--model", help=f"模型 ID 或本地路径；Qwen 默认 {DEFAULT_QWEN_MODEL}")
    parser.add_argument("--output-dir", type=Path, help="默认在源文件旁建 transcripts 文件夹；网页链接默认输出到 ~/Downloads/transcripts")
    parser.add_argument("--keep-audio", action="store_true", help="转写网页链接时将纯音频保留在输出目录（默认转写后自动删除）")
    parser.add_argument("--cookies-from-browser", help="可选：下载网页链接时静默借用本机浏览器登录态（如 chrome、safari、firefox，默认关闭）")
    ts_group = parser.add_mutually_exclusive_group()
    ts_group.add_argument(
        "--timestamps",
        action="store_true",
        help="同时生成带时间轴的字幕与结构化文件（SRT / VTT / TSV / JSON / TXT）；默认只生成单个干净的 Markdown 文件（.md）",
    )
    ts_group.add_argument(
        "--no-timestamps",
        action="store_true",
        help="兼容旧参数：默认即只生成单个干净的 Markdown 文件（.md）",
    )
    parser.add_argument("--no-vad", action="store_true", help="关闭 Silero VAD 人声切分与跨段上下文，改用默认切分对比")
    parser.add_argument("--local", action="store_true", help="强制本地独立加载模型运行，跳过正在运行的语音输入共享服务")
    parser.add_argument("--server-url", help="可选：指定本地语音输入共享服务地址（默认自动探测 127.0.0.1）")
    parser.add_argument("--diarize", action="store_true", help="用 pyannote 区分说话人；需另装 diarize 依赖")
    parser.add_argument("--num-speakers", type=int, help="已知说话人数时指定")
    parser.add_argument("--max-new-tokens", type=int, default=8192, help="MOSS 输出 token 上限")
    parser.add_argument(
        "--polish",
        choices=["agy", "codex", "claude", "api"],
        help="转录校订方式（默认使用本机 Antigravity agy，也可指定 codex、claude 或 api）",
    )
    parser.add_argument(
        "--agy-model",
        help=f"Antigravity (agy) 校订模型（默认 {DEFAULT_AGY_MODEL}，也可用环境变量 {AGY_MODEL_ENV_VAR} 覆盖）",
    )
    parser.add_argument("--no-polish", action="store_true", help="关闭转录校订，直接保留原始转写结果")
    parser.add_argument("--profile", help="指定 llm.json 中的校订模型配置方案名称（默认使用 active 方案，仅本次生效）")
    parser.add_argument("--api-base-url", help="API 校订接口 Base URL（也可用 LLM_API_BASE_URL / llm.json）")
    parser.add_argument("--api-key", help="API 校订密钥（也可用 LLM_API_KEY / llm.json）")
    parser.add_argument("--api-model", help="API 校订模型名称（也可用 LLM_MODEL / llm.json）")
    parser.add_argument("--api-timeout", type=float, help="单次 API 请求超时秒数（默认 60）")
    parser.add_argument("--polish-workers", type=int, help="校订并发数（api 默认 4，agy/codex/claude 默认 1）")
    parser.add_argument(
        "--polish-max-chars",
        type=int,
        default=None,
        help=f"每批校订字符数预算（默认 {DEFAULT_BATCH_MAX_CHARS}；若显式传入 --polish-batch-size 且未指定本参数则按条数分批）",
    )
    parser.add_argument(
        "--polish-batch-size",
        type=int,
        default=None,
        help="可选：每批校订固定条数上限（兼容旧参数；不传时默认按字符数预算动态分批）",
    )
    parser.add_argument("--polish-overlap", type=int, default=3, help="跨批附带的只读前文条数（默认 3）")
    parser.add_argument("--force", action="store_true", help="覆盖已有原始转录")
    args = parser.parse_args(argv)
    if args.polish_max_chars is not None and args.polish_max_chars <= 0:
        parser.error("--polish-max-chars 必须大于 0")
    if args.polish_batch_size is not None and args.polish_batch_size <= 0:
        parser.error("--polish-batch-size 必须大于 0")
    if args.polish_overlap < 0:
        parser.error("--polish-overlap 不能为负数")
    if args.polish_workers is not None and args.polish_workers <= 0:
        parser.error("--polish-workers 必须大于 0")
    if args.agy_model is not None and not args.agy_model.strip():
        parser.error("--agy-model 不能为空")
    if args.num_speakers and not args.diarize:
        parser.error("--num-speakers 需要 --diarize")
    if args.backend == "moss" and (args.no_timestamps or args.num_speakers):
        parser.error("MOSS 自带时间戳和说话人标签，不支持 --no-timestamps 或 --num-speakers")
    cookies_from_browser = args.cookies_from_browser.strip() if args.cookies_from_browser is not None else None
    if args.cookies_from_browser is not None and not cookies_from_browser:
        parser.error("--cookies-from-browser 不能为空")
    with_timestamps = bool(args.timestamps)
    url_inputs = [item.strip() for item in args.sources if is_url(item)]
    yt_dlp = shutil.which("yt-dlp") if url_inputs else None
    if url_inputs and yt_dlp is None:
        needs_download = any(
            _resolve_url_output_and_cache(
                url,
                output_dir=args.output_dir,
                backend=args.backend,
                timestamps=with_timestamps,
                force=args.force,
                keep_audio=args.keep_audio,
            )[1]
            is None
            for url in url_inputs
        )
        if needs_download:
            raise RuntimeError(
                "没有找到 yt-dlp 命令；转写网页链接需要先安装：brew install yt-dlp（或 uv tool install yt-dlp）"
            )
    requested_model = args.model or DEFAULT_QWEN_MODEL
    active_server = _select_local_server(
        backend=args.backend,
        force_local=args.local,
        server_url=args.server_url,
        model_name=requested_model,
        diarize=args.diarize,
    )
    engine_name = "mtd-subtitle" if args.backend == "moss" else "mlx-qwen3-asr"
    engine = shutil.which(engine_name)
    if not engine and active_server is None:
        parser.error(f"没有找到 {engine_name}；请先安装对应的本地模型运行程序")
    llm_config: LLMConfig | None = None
    explicit_polish = args.polish is not None
    effective_polish: str | None = None if args.no_polish else (args.polish or DEFAULT_POLISH_MODE)
    resolved_agy_model = resolve_agy_model(args.agy_model)
    if effective_polish == "api":
        llm_config = load_llm_config(
            base_url=args.api_base_url,
            api_key=args.api_key,
            model=args.api_model,
            timeout=args.api_timeout,
            profile=args.profile,
        )
    elif explicit_polish and effective_polish in ("agy", "codex", "claude") and not shutil.which(effective_polish):
        print(f"{effective_polish} 未被调用（未找到 {effective_polish} 命令），已保留原始转写结果。")
        effective_polish = None
    global_hotwords = [] if args.no_global_hotwords else load_hotwords_file()
    hotword_terms = merge_hotwords(global_hotwords, args.context)
    merged_context = format_hotwords(hotword_terms)
    replacement_rules = [] if args.no_replacements else load_replacements_file()
    polish_options = (
        _PolishOptions(
            mode=effective_polish,
            hotwords=hotword_terms,
            llm_config=llm_config,
            batch_size=args.polish_batch_size,
            max_chars=args.polish_max_chars,
            overlap=args.polish_overlap,
            workers=args.polish_workers,
            agy_model=resolved_agy_model,
            explicit=explicit_polish,
        )
        if effective_polish
        else None
    )
    for raw_input in args.sources:
        with ExitStack() as stack:
            source: Path | None
            if is_url(raw_input):
                url = raw_input.strip()
                out, cached_stem = _resolve_url_output_and_cache(
                    url,
                    output_dir=args.output_dir,
                    backend=args.backend,
                    timestamps=with_timestamps,
                    force=args.force,
                    keep_audio=args.keep_audio,
                )
                out.mkdir(parents=True, exist_ok=True)
                if cached_stem is not None:
                    source = None
                    stem = cached_stem
                else:
                    assert yt_dlp is not None
                    if args.keep_audio:
                        download_dir = out
                        allow_dir_scan = False
                    else:
                        download_dir = Path(
                            stack.enter_context(tempfile.TemporaryDirectory(prefix="qwen-url-audio-"))
                        )
                        allow_dir_scan = True
                    print(f"拉取纯音轨：{url}", flush=True)
                    source = download_url_audio(
                        url,
                        yt_dlp=yt_dlp,
                        download_dir=download_dir,
                        cookies_from_browser=cookies_from_browser,
                        allow_dir_scan=allow_dir_scan,
                    )
                    stem = source.stem
                    if args.keep_audio:
                        print(f"已保留音频：{source}", flush=True)
            else:
                source = Path(raw_input).expanduser().resolve()
                if not source.is_file():
                    print(f"文件不存在：{source}", file=sys.stderr)
                    return 2
                out = (args.output_dir or source.parent / "transcripts").expanduser().resolve()
                out.mkdir(parents=True, exist_ok=True)
                stem = source.stem

            if args.backend == "moss":
                moss_out = out / f"{stem}.moss"
                raw_srt = moss_out / "subtitle.srt"
                if args.force or not raw_srt.exists():
                    assert source is not None
                    command = [
                        engine, str(source), "--backend", "mlx", "--model",
                        args.model or "vanch007/mlx-MOSS-Transcribe-Diarize-8bit",
                        "--out-dir", str(moss_out), "--max-new-tokens", str(args.max_new_tokens),
                    ]
                    if merged_context or args.language:
                        language_hint = f"语言：{args.language}。" if args.language else ""
                        hotword_hint = "热词提示：" + merged_context if merged_context else ""
                        command += ["--prompt", "请将音频转写为带时间戳和说话人编号的文本。" + language_hint + hotword_hint]
                    print(f"MOSS 转录：{source}", flush=True)
                    subprocess.run(command, check=True)
                    _apply_replacements_to_srt(raw_srt, replacement_rules, preserve_speaker=True)
                    _apply_replacements_to_txt(moss_out / "subtitle.txt", replacement_rules, preserve_speaker=True)
                else:
                    print(f"沿用已有 MOSS 转录：{raw_srt}")
                if polish_options is not None:
                    moss_base = moss_out / "subtitle"
                    checkpoint = moss_base.with_name(moss_base.name + ".polish-cache.json")
                    if raw_srt.is_file() and raw_srt.read_text(encoding="utf-8-sig").strip():
                        cues = read_srt(raw_srt)
                        texts, used_mode = _polish_items_with_optional_dialog(
                            _to_proofread_items(cues),
                            polish_options,
                            target_label=stem,
                            work_dir=moss_out,
                            checkpoint_path=checkpoint,
                            validate_batch=_validate_moss_speakers,
                        )
                        if texts is not None and used_mode is not None:
                            texts = [
                                "\n".join(_replace_preserving_speaker(line, replacement_rules, preserve_speaker=True) for line in t.splitlines())
                                for t in texts
                            ]
                            write_reviewed(cues, texts, moss_base, mode=used_mode)
                            _unlink_if_exists(checkpoint)
                    else:
                        _unlink_if_exists(checkpoint)
                print(f"MOSS 原始结果：{moss_out}")
                continue

            base = out / stem
            raw_md = out / f"{stem}.md"
            raw_txt = out / f"{stem}.txt"
            raw_srt = out / f"{stem}.srt"
            default_title = _markdown_title_from_stem(stem)
            needs_transcribe = (
                args.force or not raw_txt.exists() or not raw_srt.exists()
                if with_timestamps
                else args.force or not raw_md.exists()
            )
            if needs_transcribe:
                assert source is not None
                qwen_options = _QwenRunOptions(
                    model_name=requested_model,
                    language=args.language,
                    merged_context=merged_context,
                    timestamps=with_timestamps,
                    diarize=args.diarize,
                    num_speakers=args.num_speakers,
                    replacement_rules=replacement_rules,
                    use_vad=not args.no_vad,
                )
                used_server = False
                if active_server is not None:
                    print(f"转录（复用本地语音输入服务 {active_server.url}）：{source}", flush=True)
                    try:
                        server_payload = transcribe_via_server(
                            active_server.url,
                            audio_path=source,
                            model=qwen_options.model_name,
                            language=qwen_options.language,
                            context=qwen_options.merged_context,
                            return_timestamps=qwen_options.timestamps,
                            use_vad=qwen_options.use_vad,
                            diarize=qwen_options.diarize,
                            num_speakers=qwen_options.num_speakers,
                            replacement_rules=qwen_options.replacement_rules,
                        )
                    except LocalASRServerError as exc:
                        if not engine:
                            raise RuntimeError(f"本地语音输入共享服务失败且未找到本地 {engine_name}：{exc}") from exc
                        print(
                            f"警告：本地语音输入共享服务不可用（{exc}），已自动回退到本地独立运行。",
                            file=sys.stderr,
                        )
                        active_server = None
                    else:
                        vad_fallback = server_payload.get("vad_fallback_reason")
                        if vad_fallback and qwen_options.use_vad:
                            print(
                                f"警告：本地服务的 Silero VAD 不可用（{vad_fallback}），已自动回退到默认切分流程继续转写。",
                                file=sys.stderr,
                            )
                        _write_server_outputs(
                            server_payload,
                            out,
                            stem,
                            timestamps=qwen_options.timestamps,
                        )
                        used_server = True

                if not used_server:
                    assert engine is not None
                    print(f"转录：{source}", flush=True)
                    if with_timestamps:
                        _run_qwen_with_vad_or_fallback(
                            engine=engine,
                            source=source,
                            out=out,
                            options=qwen_options,
                        )
                    else:
                        with tempfile.TemporaryDirectory(prefix="qwen-plain-out-") as tmp_name:
                            tmp_out = Path(tmp_name)
                            _run_qwen_with_vad_or_fallback(
                                engine=engine,
                                source=source,
                                out=tmp_out,
                                options=qwen_options,
                            )
                            payload = json.loads((tmp_out / f"{stem}.json").read_text(encoding="utf-8"))
                            raw_text = str(payload["text"]).rstrip()
                            raw_md.write_text(
                                _format_markdown_transcript(default_title, raw_text),
                                encoding="utf-8",
                            )

                if with_timestamps:
                    _apply_replacements_to_txt(raw_txt, replacement_rules)
                    _apply_replacements_to_srt(raw_srt, replacement_rules)
                    _apply_replacements_to_vtt(out / f"{stem}.vtt", replacement_rules)
                    _apply_replacements_to_tsv(out / f"{stem}.tsv", replacement_rules)
                else:
                    _apply_replacements_to_md(raw_md, replacement_rules, fallback_title=default_title)
            else:
                reused_path = raw_txt if with_timestamps else raw_md
                print(f"沿用已有原始转录：{reused_path}")
            if polish_options is not None:
                checkpoint = base.with_name(base.name + ".polish-cache.json")
                if not with_timestamps:
                    heading, body = _split_markdown_heading_and_body(
                        raw_md.read_text(encoding="utf-8"),
                        default_title,
                    )
                    doc = split_plain_text(body)
                    if doc.items:
                        texts, used_mode = _polish_items_with_optional_dialog(
                            doc.items,
                            polish_options,
                            target_label=stem,
                            work_dir=out,
                            checkpoint_path=checkpoint,
                        )
                        if texts is not None and used_mode is not None:
                            texts = [apply_replacements(t, replacement_rules) for t in texts]
                            write_reviewed_markdown(
                                doc,
                                texts,
                                base,
                                title=heading,
                                mode=used_mode,
                            )
                            _unlink_if_exists(checkpoint)
                    else:
                        _unlink_if_exists(checkpoint)
                else:
                    if raw_srt.is_file() and raw_srt.read_text(encoding="utf-8-sig").strip():
                        cues = read_srt(raw_srt)
                        texts, used_mode = _polish_items_with_optional_dialog(
                            _to_proofread_items(cues),
                            polish_options,
                            target_label=stem,
                            work_dir=out,
                            checkpoint_path=checkpoint,
                        )
                        if texts is not None and used_mode is not None:
                            texts = [apply_replacements(t, replacement_rules) for t in texts]
                            write_reviewed(cues, texts, base, mode=used_mode)
                            _unlink_if_exists(checkpoint)
                    else:
                        _unlink_if_exists(checkpoint)
            print(f"原始结果：{out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (subprocess.CalledProcessError, ValueError, RuntimeError) as exc:
        print(f"失败：{exc}", file=sys.stderr)
        raise SystemExit(1)
