#!/usr/bin/env python3
"""Add timed output and optional transcript review to the existing MLX Qwen CLI."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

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

DEFAULT_QWEN_MODEL = _textproc.DEFAULT_QWEN_MODEL
apply_replacements = _textproc.apply_replacements
format_hotwords = _textproc.format_hotwords
load_hotwords_file = _textproc.load_hotwords_file
load_replacements_file = _textproc.load_replacements_file
merge_hotwords = _textproc.merge_hotwords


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


def checked_corrections(payload: object, cues: list[tuple[int, str, str]]) -> list[str]:
    if not isinstance(payload, dict) or not isinstance(payload.get("corrections"), list):
        raise ValueError("校订结果不是 corrections 数组")
    items = payload["corrections"]
    if [item.get("id") for item in items if isinstance(item, dict)] != [c[0] for c in cues] or len(items) != len(cues):
        raise ValueError("校订结果的字幕编号或数量与原文不一致")
    texts = [item.get("text") for item in items]
    if any(not isinstance(value, str) or not value.strip() or "\n" in value for value in texts):
        raise ValueError("校订结果含空文本或多行文本")
    return texts


def review_with_codex(
    cues: list[tuple[int, str, str]],
    work_dir: Path,
    hotwords: list[str] | None = None,
) -> list[str]:
    if not shutil.which("codex"):
        raise RuntimeError("没有找到 codex 命令")
    reviewed = []
    hotword_line = ""
    if hotwords:
        hotword_line = (
            "参考热词/专有名词表（仅当上下文和读音吻合时优先采用这些写法，不要凭空加入未听到的词）："
            + format_hotwords(hotwords)
            + "\n"
        )
    with tempfile.TemporaryDirectory(prefix="qwen-review-") as temp_name:
        temp = Path(temp_name)
        schema = temp / "schema.json"
        schema.write_text(json.dumps(SCHEMA), encoding="utf-8")
        for offset in range(0, len(cues), 40):
            batch = cues[offset : offset + 40]
            response = temp / "response.json"
            prompt = (
                "你是转录校对员。只纠正有上下文证据的明显错字、同音误听、专名和标点。"
                "保留原话、语言、句数和顺序；不要补出未听到的事实，不要改写。"
                "不确定时保留原文。只返回符合 schema 的 JSON；每条 id 原样保留。\n"
                + hotword_line
                + json.dumps([{"id": i, "text": text} for i, _, text in batch], ensure_ascii=False)
            )
            command = [
                "codex", "exec", "--ephemeral", "--sandbox", "read-only",
                "--cd", str(work_dir), "--output-schema", str(schema),
                "--output-last-message", str(response), "-",
            ]
            subprocess.run(command, input=prompt, text=True, check=True, stdout=subprocess.DEVNULL)
            reviewed.extend(checked_corrections(json.loads(response.read_text(encoding="utf-8")), batch))
    return reviewed


def write_reviewed(cues: list[tuple[int, str, str]], texts: list[str], base: Path) -> None:
    srt = base.with_name(base.name + ".reviewed.srt")
    txt = base.with_name(base.name + ".reviewed.txt")
    changes = base.with_name(base.name + ".reviewed.changes.json")
    # Build every output before writing; never modify the raw model output.
    srt_body = _format_srt([(i, timing, new) for (i, timing, _), new in zip(cues, texts)])
    txt_body = "\n".join(texts) + "\n"
    edits = [
        {"id": i, "time": timing, "before": old, "after": new}
        for (i, timing, old), new in zip(cues, texts) if old != new
    ]
    srt.write_text(srt_body, encoding="utf-8")
    txt.write_text(txt_body, encoding="utf-8")
    changes.write_text(json.dumps(edits, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"校订完成：{txt}；修改 {len(edits)} 条。请对照音频复核。")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="在现有 Qwen3-ASR MLX 流程上增加时间轴、说话人和可选 Agent 校订")
    parser.add_argument("files", nargs="+", type=Path, help="音频或视频文件")
    parser.add_argument("--backend", choices=["qwen", "moss"], default="qwen")
    parser.add_argument("--language", help="例如 Chinese；默认自动识别")
    parser.add_argument("--context", help="人名、财经术语等本次额外识别提示（默认与全局热词表合并）")
    parser.add_argument("--no-global-hotwords", action="store_true", help="忽略全局热词表（~/.config/qwen-dictation/hotwords.txt）")
    parser.add_argument("--no-replacements", action="store_true", help="跳过全局替换规则（~/.config/qwen-dictation/replacements.txt），保留模型原始文本")
    parser.add_argument("--model", help=f"模型 ID 或本地路径；Qwen 默认 {DEFAULT_QWEN_MODEL}")
    parser.add_argument("--output-dir", type=Path, help="默认在源文件旁建 transcripts 文件夹")
    parser.add_argument("--no-timestamps", action="store_true", help="只写原始 TXT 和 JSON")
    parser.add_argument("--diarize", action="store_true", help="用 pyannote 区分说话人；需另装 diarize 依赖")
    parser.add_argument("--num-speakers", type=int, help="已知说话人数时指定")
    parser.add_argument("--max-new-tokens", type=int, default=8192, help="MOSS 输出 token 上限")
    parser.add_argument("--polish", choices=["codex"], help="可选：把字幕文本发给 Codex 校订")
    parser.add_argument("--force", action="store_true", help="覆盖已有原始转录")
    args = parser.parse_args(argv)
    if args.polish and args.no_timestamps:
        parser.error("--polish 需要时间轴，不能与 --no-timestamps 同用")
    if args.num_speakers and not args.diarize:
        parser.error("--num-speakers 需要 --diarize")
    if args.backend == "moss" and (args.no_timestamps or args.num_speakers):
        parser.error("MOSS 自带时间戳和说话人标签，不支持 --no-timestamps 或 --num-speakers")
    engine_name = "mtd-subtitle" if args.backend == "moss" else "mlx-qwen3-asr"
    engine = shutil.which(engine_name)
    if not engine:
        parser.error(f"没有找到 {engine_name}；请先安装对应的本地模型运行程序")
    global_hotwords = [] if args.no_global_hotwords else load_hotwords_file()
    hotword_terms = merge_hotwords(global_hotwords, args.context)
    merged_context = format_hotwords(hotword_terms)
    replacement_rules = [] if args.no_replacements else load_replacements_file()
    for source in args.files:
        source = source.expanduser().resolve()
        if not source.is_file():
            print(f"文件不存在：{source}", file=sys.stderr)
            return 2
        out = (args.output_dir or source.parent / "transcripts").expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        if args.backend == "moss":
            moss_out = out / f"{source.stem}.moss"
            raw_srt = moss_out / "subtitle.srt"
            if args.force or not raw_srt.exists():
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
            if args.polish:
                cues = read_srt(raw_srt)
                texts = review_with_codex(cues, moss_out, hotwords=hotword_terms)
                texts = [_replace_preserving_speaker(t, replacement_rules, preserve_speaker=True) for t in texts]
                for (_, _, old), new in zip(cues, texts):
                    label = MOSS_SPEAKER.match(old.strip())
                    if label and not new.strip().startswith(label.group()):
                        raise ValueError("校订结果改动了 MOSS 说话人标签，已拒绝写回")
                write_reviewed(cues, texts, moss_out / "subtitle")
            print(f"MOSS 原始结果：{moss_out}")
            continue
        base = out / source.stem
        raw_txt = out / f"{source.stem}.txt"
        raw_json = out / f"{source.stem}.json"
        raw_srt = out / f"{source.stem}.srt"
        if args.force or not raw_txt.exists() or (not args.no_timestamps and not raw_srt.exists()):
            command = [engine, str(source), "--model", args.model or DEFAULT_QWEN_MODEL, "-f", "all" if not args.no_timestamps else "json", "-o", str(out), "--quiet"]
            if not args.no_timestamps:
                command.append("--timestamps")
            if args.language:
                command += ["--language", args.language]
            if merged_context:
                command += ["--context", merged_context]
            if args.diarize:
                command.append("--diarize")
            if args.num_speakers:
                command += ["--num-speakers", str(args.num_speakers)]
            print(f"转录：{source}", flush=True)
            subprocess.run(command, check=True)
            if args.no_timestamps:
                payload = json.loads(raw_json.read_text(encoding="utf-8"))
                raw_text = str(payload["text"]).rstrip()
                final_text = apply_replacements(raw_text, replacement_rules) if replacement_rules else raw_text
                raw_txt.write_text(final_text + "\n", encoding="utf-8")
            else:
                _apply_replacements_to_txt(raw_txt, replacement_rules)
                _apply_replacements_to_srt(raw_srt, replacement_rules)
                _apply_replacements_to_vtt(out / f"{source.stem}.vtt", replacement_rules)
                _apply_replacements_to_tsv(out / f"{source.stem}.tsv", replacement_rules)
        else:
            print(f"沿用已有原始转录：{raw_txt}")
        if args.polish:
            cues = read_srt(raw_srt)
            texts = review_with_codex(cues, out, hotwords=hotword_terms)
            texts = [apply_replacements(t, replacement_rules) for t in texts]
            write_reviewed(cues, texts, base)
        print(f"原始结果：{out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (subprocess.CalledProcessError, ValueError, RuntimeError) as exc:
        print(f"失败：{exc}", file=sys.stderr)
        raise SystemExit(1)
