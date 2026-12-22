"""End-to-end CLI tests for transcribe.qwen_transcribe shared config, hotwords, replacements, and 8-bit default."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import urllib.error

from core.textproc import (
    DEFAULT_QWEN_MODEL,
    Learner,
    add_hotword_to_file,
    add_replacement_to_file,
    apply_replacements,
    clean_fillers,
    load_hotwords_file,
    load_replacements_file,
)
from core.asr_server import ASRJobCoordinator, LocalASRServer, TranscribeRequest
from transcribe import qwen_transcribe


def _write_executable(path: Path, body: str) -> None:
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _hermetic_path(bin_dir: Path) -> str:
    """Return a PATH containing bin_dir and standard OS dirs without host codex/claude CLIs."""
    return f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin"


FAKE_MLX_QWEN = r"""
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
log_file = Path(os.environ["FAKE_CALL_LOG"])
log_file.write_text(json.dumps({"argv": args}, ensure_ascii=False), encoding="utf-8")

source = Path(args[0])
out_dir = Path(args[args.index("-o") + 1])
fmt = args[args.index("-f") + 1]
stem = source.stem

raw_text = "今天用克劳德和agented reg做演示。"
payload = {
    "text": raw_text,
    "language": "Chinese",
    "segments": [{"text": "今天", "start": 0.0, "end": 0.5}],
}
(out_dir / f"{stem}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

if fmt == "all":
    (out_dir / f"{stem}.txt").write_text(raw_text + "\n", encoding="utf-8")
    (out_dir / f"{stem}.srt").write_text(
        "1\n00:00:00,000 --> 00:00:02,000\n今天用克劳德做演示。\n\n"
        "2\n00:00:02,000 --> 00:00:04,000\n这里演示agented reg。\n\n",
        encoding="utf-8",
    )
    (out_dir / f"{stem}.vtt").write_text(
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:02.000\n今天用克劳德做演示。\n\n"
        "00:02.000 --> 00:04.000\n这里演示agented reg。\n\n",
        encoding="utf-8",
    )
    (out_dir / f"{stem}.tsv").write_text(
        "start\tend\ttext\n"
        "0\t2000\t今天用克劳德做演示。\n"
        "2000\t4000\t这里演示agented reg。\n",
        encoding="utf-8",
    )
"""


FAKE_EMPTY_MLX_QWEN = r"""
import json
import sys
from pathlib import Path

args = sys.argv[1:]
source = Path(args[0])
out_dir = Path(args[args.index("-o") + 1])
stem = source.stem
(out_dir / f"{stem}.json").write_text(json.dumps({"text": "", "language": "Chinese"}) + "\n", encoding="utf-8")
(out_dir / f"{stem}.txt").write_text("\n", encoding="utf-8")
(out_dir / f"{stem}.srt").write_text("", encoding="utf-8")
(out_dir / f"{stem}.vtt").write_text("WEBVTT\n\n", encoding="utf-8")
(out_dir / f"{stem}.tsv").write_text("start\tend\ttext\n", encoding="utf-8")
"""


class TestQwenTranscribeDefaultsAndHotwords(unittest.TestCase):
    def _setup_env(self, root: Path) -> tuple[Path, Path, Path, Path, dict[str, str]]:
        bin_dir = root / "bin"
        bin_dir.mkdir()
        _write_executable(bin_dir / "mlx-qwen3-asr", FAKE_MLX_QWEN)

        cfg_dir = root / "home" / ".config" / "qwen-dictation"
        cfg_dir.mkdir(parents=True)
        (cfg_dir / "hotwords.txt").write_text(
            "# comment\nClaude Code\nQwen\n千问\n",
            encoding="utf-8",
        )

        audio = root / "meeting.mp3"
        audio.write_bytes(b"fake-audio")
        out_dir = root / "out"
        call_log = root / "call.json"

        env = {
            **os.environ,
            "HOME": str(root / "home"),
            "PATH": _hermetic_path(bin_dir),
            "FAKE_CALL_LOG": str(call_log),
        }
        return audio, out_dir, cfg_dir, call_log, env

    def test_uses_default_8bit_model_and_injects_global_hotwords(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio, out_dir, _, call_log, env = self._setup_env(Path(tmp))
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([str(audio), "--output-dir", str(out_dir)])

            self.assertEqual(rc, 0)
            recorded = json.loads(call_log.read_text(encoding="utf-8"))["argv"]
            self.assertEqual(recorded[recorded.index("--model") + 1], DEFAULT_QWEN_MODEL)
            self.assertEqual(recorded[recorded.index("--context") + 1], "Claude Code, Qwen, 千问")

    def test_merges_per_run_context_without_duplicates_and_allows_model_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio, out_dir, _, call_log, env = self._setup_env(Path(tmp))
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([
                    str(audio),
                    "--output-dir",
                    str(out_dir),
                    "--model",
                    "Qwen/Qwen3-ASR-0.6B",
                    "--context",
                    "qwen, MCP, claude code",
                ])

            self.assertEqual(rc, 0)
            recorded = json.loads(call_log.read_text(encoding="utf-8"))["argv"]
            self.assertEqual(recorded[recorded.index("--model") + 1], "Qwen/Qwen3-ASR-0.6B")
            self.assertEqual(recorded[recorded.index("--context") + 1], "Claude Code, Qwen, 千问, MCP")

    def test_no_global_hotwords_flag_ignores_global_glossary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio, out_dir, _, call_log, env = self._setup_env(Path(tmp))
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([
                    str(audio),
                    "--output-dir",
                    str(out_dir),
                    "--no-global-hotwords",
                ])
            self.assertEqual(rc, 0)
            recorded = json.loads(call_log.read_text(encoding="utf-8"))["argv"]
            self.assertNotIn("--context", recorded)

            # With --no-global-hotwords + explicit --context, only per-run context is passed.
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([
                    str(audio),
                    "--output-dir",
                    str(out_dir),
                    "--force",
                    "--no-global-hotwords",
                    "--context",
                    "术语A 术语B",
                ])
            self.assertEqual(rc, 0)
            recorded = json.loads(call_log.read_text(encoding="utf-8"))["argv"]
            self.assertEqual(recorded[recorded.index("--context") + 1], "术语A, 术语B")


FAKE_MTD_SUBTITLE = r"""
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
Path(os.environ["FAKE_MOSS_LOG"]).write_text(
    json.dumps({"argv": args}, ensure_ascii=False),
    encoding="utf-8",
)
out_dir = Path(args[args.index("--out-dir") + 1])
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "subtitle.srt").write_text(
    "1\n00:00:00,000 --> 00:00:02,000\nS1: 今天用克劳德做演示。\n\n"
    "2\n00:00:02,000 --> 00:00:04,000\nS2: 这里演示agented reg。\n\n",
    encoding="utf-8",
)
"""


class TestQwenTranscribeReplacementsAndMoss(unittest.TestCase):
    def _setup_env(self, root: Path) -> tuple[Path, Path, Path, dict[str, str]]:
        bin_dir = root / "bin"
        bin_dir.mkdir()
        _write_executable(bin_dir / "mlx-qwen3-asr", FAKE_MLX_QWEN)
        _write_executable(bin_dir / "mtd-subtitle", FAKE_MTD_SUBTITLE)

        cfg_dir = root / "home" / ".config" / "qwen-dictation"
        cfg_dir.mkdir(parents=True)
        (cfg_dir / "hotwords.txt").write_text("Claude\nAgentic RAG\n", encoding="utf-8")
        (cfg_dir / "replacements.txt").write_text(
            "克劳德 => Claude\n"
            "Agented Reg => Agentic RAG\n",
            encoding="utf-8",
        )

        audio = root / "demo.mp3"
        audio.write_bytes(b"fake-audio")
        out_dir = root / "out"
        env = {
            **os.environ,
            "HOME": str(root / "home"),
            "PATH": _hermetic_path(bin_dir),
            "FAKE_CALL_LOG": str(root / "qwen_call.json"),
            "FAKE_MOSS_LOG": str(root / "moss_call.json"),
        }
        return audio, out_dir, cfg_dir, env

    def test_applies_replacements_to_text_and_subtitles_while_preserving_raw_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio, out_dir, _, env = self._setup_env(Path(tmp))
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([str(audio), "--output-dir", str(out_dir), "--timestamps"])

            self.assertEqual(rc, 0)
            self.assertEqual(
                (out_dir / "demo.txt").read_text(encoding="utf-8"),
                "今天用Claude和Agentic RAG做演示。\n",
            )
            srt = (out_dir / "demo.srt").read_text(encoding="utf-8")
            self.assertIn("00:00:00,000 --> 00:00:02,000\n今天用Claude做演示。", srt)
            self.assertIn("00:00:02,000 --> 00:00:04,000\n这里演示Agentic RAG。", srt)

            vtt = (out_dir / "demo.vtt").read_text(encoding="utf-8")
            self.assertTrue(vtt.startswith("WEBVTT\n\n"))
            self.assertIn("今天用Claude做演示。", vtt)
            self.assertIn("这里演示Agentic RAG。", vtt)

            tsv = (out_dir / "demo.tsv").read_text(encoding="utf-8")
            self.assertIn("0\t2000\t今天用Claude做演示。", tsv)
            self.assertIn("2000\t4000\t这里演示Agentic RAG。", tsv)

            # Raw JSON stays untouched as original model output.
            raw_json = json.loads((out_dir / "demo.json").read_text(encoding="utf-8"))
            self.assertEqual(raw_json["text"], "今天用克劳德和agented reg做演示。")

    def test_default_writes_only_single_md_and_supports_legacy_no_timestamps_alias(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio, out_dir, _, env = self._setup_env(root)
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([str(audio), "--output-dir", str(out_dir)])

            self.assertEqual(rc, 0)
            self.assertEqual(
                (out_dir / "demo.md").read_text(encoding="utf-8"),
                "# demo\n\n今天用Claude和Agentic RAG做演示。\n",
            )
            self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["demo.md"])

            # Legacy --no-timestamps remains a no-op alias writing only MD.
            legacy_out = root / "legacy_out"
            with mock.patch.dict(os.environ, env, clear=True):
                rc_legacy = qwen_transcribe.main([str(audio), "--output-dir", str(legacy_out), "--no-timestamps"])
            self.assertEqual(rc_legacy, 0)
            self.assertEqual(sorted(p.name for p in legacy_out.iterdir()), ["demo.md"])

            # Passing --timestamps later on the same output dir upgrades to full timed outputs without --force.
            with mock.patch.dict(os.environ, env, clear=True):
                rc_ts = qwen_transcribe.main([str(audio), "--output-dir", str(out_dir), "--timestamps"])
            self.assertEqual(rc_ts, 0)
            self.assertTrue((out_dir / "demo.srt").is_file())
            self.assertTrue((out_dir / "demo.vtt").is_file())
            self.assertTrue((out_dir / "demo.tsv").is_file())
            self.assertTrue((out_dir / "demo.json").is_file())

            # Mutually exclusive flags fail cleanly.
            with self.assertRaises(SystemExit) as ctx:
                with mock.patch("sys.stderr", io.StringIO()):
                    qwen_transcribe.main([str(audio), "--timestamps", "--no-timestamps"])
            self.assertNotEqual(ctx.exception.code, 0)

    def test_no_replacements_flag_preserves_untouched_raw_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio, out_dir, _, env = self._setup_env(Path(tmp))
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([
                    str(audio),
                    "--output-dir",
                    str(out_dir),
                    "--timestamps",
                    "--no-replacements",
                ])

            self.assertEqual(rc, 0)
            self.assertEqual(
                (out_dir / "demo.txt").read_text(encoding="utf-8"),
                "今天用克劳德和agented reg做演示。\n",
            )
            self.assertIn("今天用克劳德做演示。", (out_dir / "demo.srt").read_text(encoding="utf-8"))

    def test_moss_backend_injects_global_hotwords_and_applies_replacements(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio, out_dir, _, env = self._setup_env(root)
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([
                    str(audio),
                    "--backend",
                    "moss",
                    "--output-dir",
                    str(out_dir),
                ])

            self.assertEqual(rc, 0)
            moss_argv = json.loads((root / "moss_call.json").read_text(encoding="utf-8"))["argv"]
            prompt = moss_argv[moss_argv.index("--prompt") + 1]
            self.assertIn("热词提示：Claude, Agentic RAG", prompt)

            srt = (out_dir / "demo.moss" / "subtitle.srt").read_text(encoding="utf-8")
            self.assertIn("S1: 今天用Claude做演示。", srt)
            self.assertIn("S2: 这里演示Agentic RAG。", srt)

    def test_empty_srt_from_silent_audio_does_not_fail_replacement_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            _write_executable(bin_dir / "mlx-qwen3-asr", FAKE_EMPTY_MLX_QWEN)

            cfg_dir = root / "home" / ".config" / "qwen-dictation"
            cfg_dir.mkdir(parents=True)
            (cfg_dir / "replacements.txt").write_text("克劳德 => Claude\n", encoding="utf-8")

            audio = root / "silence.mp3"
            audio.write_bytes(b"fake-audio")
            out_dir = root / "out"
            env = {
                **os.environ,
                "HOME": str(root / "home"),
                "PATH": _hermetic_path(bin_dir),
            }
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([str(audio), "--output-dir", str(out_dir), "--timestamps"])

            self.assertEqual(rc, 0)
            self.assertEqual((out_dir / "silence.srt").read_text(encoding="utf-8"), "")


FAKE_CODEX = r"""
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
prompt = sys.stdin.read()
Path(os.environ["FAKE_CODEX_PROMPT"]).write_text(prompt, encoding="utf-8")

response_path = Path(args[args.index("--output-last-message") + 1])
# Extract JSON payload from the last line of the prompt and simulate a proofreading pass
# that leaves a known replacement target in cue 1 to verify post-polish replacement consistency.
cues = json.loads(prompt.splitlines()[-1])
out = []
for item in cues:
    text = item["text"]
    if item["id"] == 1:
        text = text.replace("Claude", "克劳德")
    out.append({"id": item["id"], "text": text})
response_path.write_text(json.dumps({"corrections": out}, ensure_ascii=False), encoding="utf-8")
"""


class TestProofreadingAndCrossComponentSharing(unittest.TestCase):
    def test_polish_codex_receives_merged_hotwords_and_applies_replacements(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            _write_executable(bin_dir / "mlx-qwen3-asr", FAKE_MLX_QWEN)
            _write_executable(bin_dir / "codex", FAKE_CODEX)

            cfg_dir = root / "home" / ".config" / "qwen-dictation"
            cfg_dir.mkdir(parents=True)
            (cfg_dir / "hotwords.txt").write_text("Claude Code\nAgentic RAG\n", encoding="utf-8")
            (cfg_dir / "replacements.txt").write_text(
                "克劳德 => Claude\nAgented Reg => Agentic RAG\n",
                encoding="utf-8",
            )

            audio = root / "talk.mp3"
            audio.write_bytes(b"fake-audio")
            out_dir = root / "out"
            codex_prompt_log = root / "codex_prompt.txt"
            env = {
                **os.environ,
                "HOME": str(root / "home"),
                "PATH": _hermetic_path(bin_dir),
                "FAKE_CALL_LOG": str(root / "qwen_call.json"),
                "FAKE_CODEX_PROMPT": str(codex_prompt_log),
            }

            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([
                    str(audio),
                    "--output-dir",
                    str(out_dir),
                    "--timestamps",
                    "--context",
                    "MCP, claude code",
                    "--polish",
                    "codex",
                ])

            self.assertEqual(rc, 0)
            prompt = codex_prompt_log.read_text(encoding="utf-8")
            self.assertIn("Claude Code, Agentic RAG, MCP", prompt)

            reviewed_txt = (out_dir / "talk.txt").read_text(encoding="utf-8")
            self.assertIn("今天用Claude做演示。", reviewed_txt)
            self.assertNotIn("克劳德", reviewed_txt)
            self.assertFalse((out_dir / "talk.reviewed.txt").exists())

    def test_shared_config_takes_effect_across_dictation_and_transcription(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            _write_executable(bin_dir / "mlx-qwen3-asr", FAKE_MLX_QWEN)

            cfg_dir = root / "home" / ".config" / "qwen-dictation"
            hotwords_file = cfg_dir / "hotwords.txt"
            replacements_file = cfg_dir / "replacements.txt"
            learned_file = cfg_dir / "learned.json"

            # Simulate dictation's Learner promoting corrections into the shared config directory.
            learner = Learner(
                learned_file=learned_file,
                on_promote_hotword=lambda term: add_hotword_to_file(hotwords_file, term),
                on_promote_replacement=lambda w, r: add_replacement_to_file(replacements_file, w, r),
                promote_at=2,
            )
            learner.observe("Agented Reg", "Agentic RAG")
            self.assertTrue(learner.observe("Agented Reg", "Agentic RAG"))
            learner.observe("克劳德", "Claude")
            self.assertTrue(learner.observe("克劳德", "Claude"))

            audio = root / "shared.mp3"
            audio.write_bytes(b"fake-audio")
            out_dir = root / "out"
            call_log = root / "qwen_call.json"
            env = {
                **os.environ,
                "HOME": str(root / "home"),
                "PATH": _hermetic_path(bin_dir),
                "FAKE_CALL_LOG": str(call_log),
            }

            with mock.patch.dict(os.environ, env, clear=True):
                # 1. Dictation side reads shared hotwords & applies shared replacements.
                dictation_context = " ".join(load_hotwords_file())
                dictation_output = apply_replacements(
                    clean_fillers("嗯，今天用克劳德和agented reg做演示。"),
                    load_replacements_file(),
                )

                # 2. Transcription CLI reads the exact same shared config.
                rc = qwen_transcribe.main([str(audio), "--output-dir", str(out_dir)])

            self.assertEqual(rc, 0)
            self.assertEqual(dictation_context, "Agentic RAG Claude")
            self.assertEqual(dictation_output, "今天用Claude和Agentic RAG做演示。")

            recorded = json.loads(call_log.read_text(encoding="utf-8"))["argv"]
            self.assertEqual(recorded[recorded.index("--context") + 1], "Agentic RAG, Claude")
            self.assertEqual(
                (out_dir / "shared.md").read_text(encoding="utf-8"),
                f"# shared\n\n{dictation_output}\n",
            )

            # Verify dictation/app.py binds to the exact same shared config helpers & default model.
            app_source = (Path(__file__).resolve().parent.parent / "dictation" / "app.py").read_text(encoding="utf-8")
            self.assertIn("DEFAULT_QWEN_MODEL", app_source)
            self.assertIn("default_config_dir()", app_source)
            self.assertIn("load_hotwords_file(", app_source)
            self.assertIn("load_replacements_file(", app_source)

    def test_installed_standalone_script_runs_with_system_python_outside_repo(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp) / "home"
            bin_dir = fake_home / ".local" / "bin"
            share_dir = fake_home / ".local" / "share" / "qwen-dictation"
            cfg_dir = fake_home / ".config" / "qwen-dictation"
            bin_dir.mkdir(parents=True)
            share_dir.mkdir(parents=True)
            cfg_dir.mkdir(parents=True)

            installed_cli = bin_dir / "qwen-transcribe"
            shutil.copy2(repo_root / "transcribe" / "qwen_transcribe.py", installed_cli)
            installed_cli.chmod(installed_cli.stat().st_mode | stat.S_IXUSR)
            shutil.copy2(repo_root / "core" / "textproc.py", share_dir / "textproc.py")
            shutil.copy2(repo_root / "core" / "llm_proofread.py", share_dir / "llm_proofread.py")
            _write_executable(bin_dir / "mlx-qwen3-asr", FAKE_MLX_QWEN)

            (cfg_dir / "hotwords.txt").write_text("Claude\n", encoding="utf-8")
            (cfg_dir / "replacements.txt").write_text("克劳德 => Claude\n", encoding="utf-8")

            audio = Path(tmp) / "clip.mp3"
            audio.write_bytes(b"fake-audio")
            out_dir = Path(tmp) / "out"
            call_log = Path(tmp) / "call.json"

            env = {
                "HOME": str(fake_home),
                "PATH": f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin",
                "FAKE_CALL_LOG": str(call_log),
            }
            proc = subprocess.run(
                ["/usr/bin/python3", str(installed_cli), str(audio), "--output-dir", str(out_dir)],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            recorded = json.loads(call_log.read_text(encoding="utf-8"))["argv"]
            self.assertEqual(recorded[recorded.index("--model") + 1], DEFAULT_QWEN_MODEL)
            self.assertEqual(recorded[recorded.index("--context") + 1], "Claude")
            self.assertIn("今天用Claude", (out_dir / "clip.md").read_text(encoding="utf-8"))


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def _make_fake_urlopen(
    transform,
    *,
    on_request=None,
):
    def _urlopen(req, timeout=None):  # noqa: ANN001
        body = json.loads(req.data.decode("utf-8"))
        user_msg = body["messages"][1]["content"]
        batch = json.loads(user_msg.splitlines()[-1])
        if on_request is not None:
            on_request(req, body, user_msg, batch)
        corrections = [{"id": item["id"], "text": transform(item)} for item in batch]
        return _FakeHTTPResponse(
            {"choices": [{"message": {"content": json.dumps({"corrections": corrections}, ensure_ascii=False)}}]}
        )

    return _urlopen


FAKE_MULTILINE_MLX_QWEN = r"""
import json
import sys
from pathlib import Path

args = sys.argv[1:]
source = Path(args[0])
out_dir = Path(args[args.index("-o") + 1])
fmt = args[args.index("-f") + 1]
stem = source.stem

raw_text = "今天聊克劳德。它支持很多工具！还有人问 agented reg 怎么用？"
(out_dir / f"{stem}.json").write_text(
    json.dumps({"text": raw_text, "language": "Chinese"}, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
if fmt == "all":
    (out_dir / f"{stem}.txt").write_text(raw_text + "\n", encoding="utf-8")
    (out_dir / f"{stem}.srt").write_text(
        "1\n00:00:00,000 --> 00:00:02,000\n第一行聊克劳德\n第二行讲工具\n\n"
        "2\n00:00:02,000 --> 00:00:04,000\n第三句提到克劳德\n\n"
        "3\n00:00:04,000 --> 00:00:06,000\n第四句演示agented reg\n\n"
        "4\n00:00:06,000 --> 00:00:08,000\n第五句收尾\n\n",
        encoding="utf-8",
    )
    (out_dir / f"{stem}.vtt").write_text("WEBVTT\n\n", encoding="utf-8")
    (out_dir / f"{stem}.tsv").write_text("start\tend\ttext\n", encoding="utf-8")
"""


class TestPolishApiMultilineResumeAndPlainText(unittest.TestCase):
    def _setup_env(self, root: Path) -> tuple[Path, Path, dict[str, str]]:
        bin_dir = root / "bin"
        bin_dir.mkdir()
        _write_executable(bin_dir / "mlx-qwen3-asr", FAKE_MULTILINE_MLX_QWEN)
        _write_executable(bin_dir / "codex", FAKE_CODEX)

        cfg_dir = root / "home" / ".config" / "qwen-dictation"
        cfg_dir.mkdir(parents=True)
        (cfg_dir / "hotwords.txt").write_text("Claude\nAgentic RAG\n", encoding="utf-8")

        audio = root / "long_talk.mp3"
        audio.write_bytes(b"fake-audio")
        out_dir = root / "out"
        env = {
            **os.environ,
            "HOME": str(root / "home"),
            "PATH": _hermetic_path(bin_dir),
            "FAKE_CODEX_PROMPT": str(root / "codex_prompt.txt"),
        }
        return audio, out_dir, env

    def test_polish_api_supports_multiline_cues_overlap_and_resume_after_partial_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio, out_dir, env = self._setup_env(root)

            seen_batches_run1: list[list[int]] = []
            seen_prompts_run1: list[str] = []

            def _fix_terms(item: dict[str, object]) -> str:
                return str(item["text"]).replace("克劳德", "Claude").replace("agented reg", "Agentic RAG")

            def _on_run1(req, _body, user_msg, batch):  # noqa: ANN001
                seen_prompts_run1.append(user_msg)
                ids = [item["id"] for item in batch]
                seen_batches_run1.append(ids)
                if 3 in ids:
                    raise urllib.error.HTTPError(
                        req.full_url, 503, "Service Unavailable", {}, io.BytesIO(b"busy")
                    )

            fake_urlopen_fail_batch2 = _make_fake_urlopen(_fix_terms, on_request=_on_run1)

            cli_args = [
                str(audio),
                "--output-dir",
                str(out_dir),
                "--no-replacements",
                "--polish",
                "api",
                "--timestamps",
                "--api-base-url",
                "https://api.example.com/v1",
                "--api-key",
                "secret-key",
                "--api-model",
                "fast-model",
                "--polish-batch-size",
                "2",
                "--polish-overlap",
                "1",
                "--polish-workers",
                "2",
            ]

            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen_fail_batch2):
                    with mock.patch("time.sleep", return_value=None):
                        with self.assertRaises(RuntimeError):
                            qwen_transcribe.main(cli_args)

            # Batch 1 (ids 1..2) succeeded and is cached; raw SRT stays untouched.
            cache_file = out_dir / "long_talk.polish-cache.json"
            self.assertTrue(cache_file.is_file())
            self.assertIn("第一行聊克劳德\n第二行讲工具", (out_dir / "long_talk.srt").read_text(encoding="utf-8"))
            self.assertTrue(any("仅供上下文对照" in p and "第三句提到克劳德" in p for p in seen_prompts_run1))

            # Second run resumes ONLY batch 2 (ids 3..4) and writes final reviewed files.
            seen_batches_run2: list[list[int]] = []
            fake_urlopen_succeed = _make_fake_urlopen(
                _fix_terms,
                on_request=lambda _r, _b, _u, batch: seen_batches_run2.append([item["id"] for item in batch]),
            )

            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen_succeed):
                    rc = qwen_transcribe.main(cli_args)

            self.assertEqual(rc, 0)
            self.assertEqual(seen_batches_run2, [[3, 4]])
            self.assertFalse(cache_file.exists())

            reviewed_srt = (out_dir / "long_talk.srt").read_text(encoding="utf-8")
            self.assertIn("第一行聊Claude\n第二行讲工具", reviewed_srt)
            self.assertIn("第四句演示Agentic RAG", reviewed_srt)
            self.assertFalse((out_dir / "long_talk.reviewed.srt").exists())
            self.assertFalse((out_dir / "long_talk.reviewed.changes.json").exists())

    def test_plain_text_proofreading_works_with_no_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio, out_dir, env = self._setup_env(root)

            fake_urlopen = _make_fake_urlopen(
                lambda item: str(item["text"]).replace("克劳德", "Claude").replace("agented reg", "Agentic RAG")
            )

            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                    rc = qwen_transcribe.main([
                        str(audio),
                        "--output-dir",
                        str(out_dir),
                        "--no-timestamps",
                        "--no-replacements",
                        "--polish",
                        "api",
                        "--api-base-url",
                        "https://api.example.com/v1",
                        "--api-key",
                        "k",
                        "--api-model",
                        "m",
                    ])

            self.assertEqual(rc, 0)
            self.assertFalse((out_dir / "long_talk.reviewed.srt").exists())
            self.assertFalse((out_dir / "long_talk.reviewed.txt").exists())
            self.assertFalse((out_dir / "long_talk.reviewed.changes.json").exists())
            self.assertEqual(
                (out_dir / "long_talk.md").read_text(encoding="utf-8"),
                "# long_talk\n\n今天聊Claude。它支持很多工具！还有人问 Agentic RAG 怎么用？\n",
            )

    def test_codex_mode_also_handles_multiline_cues_and_no_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio, out_dir, env = self._setup_env(root)

            with mock.patch.dict(os.environ, env, clear=True):
                rc_srt = qwen_transcribe.main([
                    str(audio),
                    "--output-dir",
                    str(out_dir),
                    "--timestamps",
                    "--no-replacements",
                    "--polish",
                    "codex",
                ])
            self.assertEqual(rc_srt, 0)
            self.assertIn("第一行聊克劳德\n第二行讲工具", (out_dir / "long_talk.srt").read_text(encoding="utf-8"))

            out_plain = root / "out_plain"
            with mock.patch.dict(os.environ, env, clear=True):
                rc_plain = qwen_transcribe.main([
                    str(audio),
                    "--output-dir",
                    str(out_plain),
                    "--no-replacements",
                    "--polish",
                    "codex",
                ])
            self.assertEqual(rc_plain, 0)
            self.assertTrue((out_plain / "long_talk.md").is_file())
            self.assertFalse((out_plain / "long_talk.txt").exists())
            self.assertFalse((out_plain / "long_talk.reviewed.txt").exists())
            self.assertFalse((out_plain / "long_talk.reviewed.changes.json").exists())
            self.assertFalse((out_plain / "long_talk.json").exists())
            self.assertFalse((out_plain / "long_talk.reviewed.srt").exists())

    def test_polish_api_reads_shared_llm_json_and_protects_moss_speaker_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            _write_executable(bin_dir / "mtd-subtitle", FAKE_MTD_SUBTITLE)

            cfg_dir = root / "home" / ".config" / "qwen-dictation"
            cfg_dir.mkdir(parents=True)
            (cfg_dir / "llm.json").write_text(
                json.dumps(
                    {
                        "base_url": "https://api.example.com/v1",
                        "api_key": "from-file-key",
                        "model": "from-file-model",
                    }
                ),
                encoding="utf-8",
            )

            audio = root / "panel.mp3"
            audio.write_bytes(b"fake-audio")
            out_dir = root / "out"
            env = {
                **os.environ,
                "HOME": str(root / "home"),
                "PATH": _hermetic_path(bin_dir),
                "FAKE_MOSS_LOG": str(root / "moss_call.json"),
            }

            def _check_file_cfg(req, body, _u, _b):  # noqa: ANN001
                self.assertEqual(req.headers.get("Authorization"), "Bearer from-file-key")
                self.assertEqual(body["model"], "from-file-model")

            fake_urlopen = _make_fake_urlopen(
                lambda item: str(item["text"]).replace("克劳德", "Claude"),
                on_request=_check_file_cfg,
            )

            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                    rc = qwen_transcribe.main([
                        str(audio),
                        "--backend",
                        "moss",
                        "--output-dir",
                        str(out_dir),
                        "--polish",
                        "api",
                    ])

            self.assertEqual(rc, 0)
            reviewed_srt = (out_dir / "panel.moss" / "subtitle.srt").read_text(encoding="utf-8")
            self.assertIn("S1: 今天用Claude做演示。", reviewed_srt)
            self.assertFalse((out_dir / "panel.moss" / "subtitle.reviewed.srt").exists())

    def test_polish_api_uses_active_profile_and_supports_one_shot_profile_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio, out_dir, env = self._setup_env(root)
            cfg_file = root / "home" / ".config" / "qwen-dictation" / "llm.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "active": "gemini",
                        "timeout": 45,
                        "profiles": {
                            "gemini": {
                                "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                                "api_key": "gem-key",
                                "model": "gemini-2.5-flash-lite",
                            },
                            "cerebras": {
                                "base_url": "https://api.cerebras.ai/v1",
                                "api_key": "csk-key",
                                "model": "qwen-3-235b",
                                "reasoning_effort": "none",
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            seen_calls: list[tuple[str, str | None, str, object]] = []

            def _record(req, body, _u, _b):  # noqa: ANN001
                seen_calls.append(
                    (
                        req.full_url,
                        req.headers.get("Authorization"),
                        str(body["model"]),
                        body.get("reasoning_effort"),
                    )
                )

            fake_urlopen = _make_fake_urlopen(
                lambda item: str(item["text"]).replace("克劳德", "Claude"),
                on_request=_record,
            )

            # 1. Default run uses active profile ("gemini").
            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                    rc = qwen_transcribe.main([
                        str(audio),
                        "--output-dir",
                        str(out_dir),
                        "--no-timestamps",
                        "--no-replacements",
                        "--no-vad",
                        "--local",
                        "--polish",
                        "api",
                    ])
            self.assertEqual(rc, 0)
            self.assertEqual(
                seen_calls[-1],
                (
                    "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                    "Bearer gem-key",
                    "gemini-2.5-flash-lite",
                    None,
                ),
            )

            # 2. --profile cerebras targets cerebras for one run without changing active on disk.
            seen_calls.clear()
            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                    rc2 = qwen_transcribe.main([
                        str(audio),
                        "--output-dir",
                        str(out_dir),
                        "--no-timestamps",
                        "--no-replacements",
                        "--no-vad",
                        "--local",
                        "--polish",
                        "api",
                        "--profile",
                        "cerebras",
                    ])
            self.assertEqual(rc2, 0)
            self.assertEqual(
                seen_calls[-1],
                (
                    "https://api.cerebras.ai/v1/chat/completions",
                    "Bearer csk-key",
                    "qwen-3-235b",
                    "none",
                ),
            )
            self.assertEqual(json.loads(cfg_file.read_text(encoding="utf-8"))["active"], "gemini")

            # 3. Explicit --api-model overrides the selected profile's model.
            seen_calls.clear()
            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                    rc3 = qwen_transcribe.main([
                        str(audio),
                        "--output-dir",
                        str(out_dir),
                        "--no-timestamps",
                        "--no-replacements",
                        "--no-vad",
                        "--local",
                        "--polish",
                        "api",
                        "--profile",
                        "cerebras",
                        "--api-model",
                        "custom-override-model",
                    ])
            self.assertEqual(rc3, 0)
            self.assertEqual(seen_calls[-1][2], "custom-override-model")

            # 4. Unknown --profile fails clearly.
            with mock.patch.dict(os.environ, env, clear=True):
                with self.assertRaises(ValueError) as cm:
                    qwen_transcribe.main([
                        str(audio),
                        "--output-dir",
                        str(out_dir),
                        "--no-timestamps",
                        "--no-vad",
                        "--local",
                        "--polish",
                        "api",
                        "--profile",
                        "nonexistent",
                    ])
            self.assertIn("nonexistent", str(cm.exception))
            self.assertIn("gemini", str(cm.exception))

    def test_moss_speaker_label_rejection_does_not_poison_checkpoint_on_rerun(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            _write_executable(bin_dir / "mtd-subtitle", FAKE_MTD_SUBTITLE)

            cfg_dir = root / "home" / ".config" / "qwen-dictation"
            cfg_dir.mkdir(parents=True)
            (cfg_dir / "llm.json").write_text(
                json.dumps({"base_url": "https://api.example.com/v1", "api_key": "k", "model": "m"}),
                encoding="utf-8",
            )

            audio = root / "panel.mp3"
            audio.write_bytes(b"fake-audio")
            out_dir = root / "out"
            env = {
                **os.environ,
                "HOME": str(root / "home"),
                "PATH": _hermetic_path(bin_dir),
                "FAKE_MOSS_LOG": str(root / "moss_call.json"),
            }

            bad_speaker_urlopen = _make_fake_urlopen(
                lambda item: str(item["text"]).replace("S2: ", "") if item["id"] == 2 else str(item["text"])
            )

            cli_args = [
                str(audio),
                "--backend",
                "moss",
                "--output-dir",
                str(out_dir),
                "--polish",
                "api",
                "--polish-batch-size",
                "1",
                "--polish-workers",
                "1",
            ]

            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch("urllib.request.urlopen", side_effect=bad_speaker_urlopen):
                    with mock.patch("time.sleep", return_value=None):
                        with self.assertRaises(RuntimeError):
                            qwen_transcribe.main(cli_args)

            # Re-run with fixed response must succeed (bad batch 2 was NOT poisoned into checkpoint).
            seen_rerun_ids: list[list[int]] = []
            good_speaker_urlopen = _make_fake_urlopen(
                lambda item: str(item["text"]).replace("克劳德", "Claude"),
                on_request=lambda _r, _b, _u, batch: seen_rerun_ids.append([item["id"] for item in batch]),
            )

            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch("urllib.request.urlopen", side_effect=good_speaker_urlopen):
                    rc = qwen_transcribe.main(cli_args)

            self.assertEqual(rc, 0)
            # Batch 1 stayed cached; only rejected batch 2 re-ran.
            self.assertEqual(seen_rerun_ids, [[2]])
            self.assertIn("S2:", (out_dir / "panel.moss" / "subtitle.srt").read_text(encoding="utf-8"))


FAKE_VAD_PYTHON_OK = r"""
import json
import os
import sys
from pathlib import Path

# Invoked as: <fake-python> <vad_transcribe.py> <source> --output-dir ...
args = sys.argv[2:]
Path(os.environ["FAKE_VAD_LOG"]).write_text(
    json.dumps({"script": sys.argv[1], "argv": args}, ensure_ascii=False),
    encoding="utf-8",
)
source = Path(args[0])
out_dir = Path(args[args.index("--output-dir") + 1])
stem = source.stem
raw_text = "前段聊克劳德。后段聊agented reg。"
payload = {
    "text": raw_text,
    "language": "Chinese",
    "segments": [
        {"text": "前", "start": 5.0, "end": 5.3},
        {"text": "后", "start": 42.0, "end": 42.4},
    ],
    "chunks": [
        {"text": "前段聊克劳德。", "start": 5.0, "end": 27.0, "chunk_index": 0, "language": "Chinese"},
        {"text": "后段聊agented reg。", "start": 42.0, "end": 65.0, "chunk_index": 1, "language": "Chinese"},
    ],
}
(out_dir / f"{stem}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
if "--timestamps" in args:
    (out_dir / f"{stem}.txt").write_text(raw_text + "\n", encoding="utf-8")
    (out_dir / f"{stem}.srt").write_text(
        "1\n00:00:05,000 --> 00:00:07,000\n前段聊克劳德。\n\n"
        "2\n00:00:42,000 --> 00:00:44,000\n后段聊agented reg。\n\n",
        encoding="utf-8",
    )
    (out_dir / f"{stem}.vtt").write_text(
        "WEBVTT\n\n"
        "00:00:05.000 --> 00:00:07.000\n前段聊克劳德。\n\n"
        "00:00:42.000 --> 00:00:44.000\n后段聊agented reg。\n\n",
        encoding="utf-8",
    )
    (out_dir / f"{stem}.tsv").write_text(
        "start\tend\ttext\n"
        "5000\t7000\t前段聊克劳德。\n"
        "42000\t44000\t后段聊agented reg。\n",
        encoding="utf-8",
    )
"""

FAKE_VAD_PYTHON_UNAVAILABLE = r"""
import sys
print("未安装 onnxruntime", file=sys.stderr)
raise SystemExit(75)
"""


class TestVadCliIntegration(unittest.TestCase):
    def _setup_env(self, root: Path, fake_vad_python: str) -> tuple[Path, Path, Path, Path, dict[str, str]]:
        bin_dir = root / "bin"
        bin_dir.mkdir()
        _write_executable(bin_dir / "mlx-qwen3-asr", FAKE_MLX_QWEN)
        vad_py = bin_dir / "fake-mlx-python"
        _write_executable(vad_py, fake_vad_python)

        cfg_dir = root / "home" / ".config" / "qwen-dictation"
        cfg_dir.mkdir(parents=True)
        (cfg_dir / "hotwords.txt").write_text("Claude\nAgentic RAG\n", encoding="utf-8")
        (cfg_dir / "replacements.txt").write_text("克劳德 => Claude\nAgented Reg => Agentic RAG\n", encoding="utf-8")

        audio = root / "long_meeting.mp3"
        audio.write_bytes(b"fake-audio")
        out_dir = root / "out"
        qwen_log = root / "qwen_call.json"
        vad_log = root / "vad_call.json"
        env = {
            **os.environ,
            "HOME": str(root / "home"),
            "PATH": _hermetic_path(bin_dir),
            "QWEN_TRANSCRIBE_MLX_PYTHON": str(vad_py),
            "FAKE_CALL_LOG": str(qwen_log),
            "FAKE_VAD_LOG": str(vad_log),
        }
        return audio, out_dir, qwen_log, vad_log, env

    def test_vad_is_enabled_by_default_and_preserves_aligned_outputs_and_replacements(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio, out_dir, qwen_log, vad_log, env = self._setup_env(Path(tmp), FAKE_VAD_PYTHON_OK)
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([
                    str(audio),
                    "--output-dir",
                    str(out_dir),
                    "--language",
                    "Chinese",
                    "--timestamps",
                ])

            self.assertEqual(rc, 0)
            self.assertTrue(vad_log.is_file())
            self.assertFalse(qwen_log.exists())  # default CLI not needed when VAD worker succeeded

            recorded = json.loads(vad_log.read_text(encoding="utf-8"))
            self.assertTrue(recorded["script"].endswith("vad_transcribe.py"))
            argv = recorded["argv"]
            self.assertIn("--timestamps", argv)
            self.assertEqual(argv[argv.index("--model") + 1], DEFAULT_QWEN_MODEL)
            self.assertEqual(argv[argv.index("--context") + 1], "Claude, Agentic RAG")
            self.assertEqual(argv[argv.index("--language") + 1], "Chinese")

            self.assertEqual(
                (out_dir / "long_meeting.txt").read_text(encoding="utf-8"),
                "前段聊Claude。后段聊Agentic RAG。\n",
            )
            srt = (out_dir / "long_meeting.srt").read_text(encoding="utf-8")
            self.assertIn("00:00:05,000 --> 00:00:07,000\n前段聊Claude。", srt)
            self.assertIn("00:00:42,000 --> 00:00:44,000\n后段聊Agentic RAG。", srt)
            # Raw JSON remains unmodified
            raw_json = json.loads((out_dir / "long_meeting.json").read_text(encoding="utf-8"))
            self.assertEqual(raw_json["text"], "前段聊克劳德。后段聊agented reg。")

    def test_no_vad_flag_bypasses_vad_worker_and_uses_default_chunking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio, out_dir, qwen_log, vad_log, env = self._setup_env(Path(tmp), FAKE_VAD_PYTHON_OK)
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([str(audio), "--output-dir", str(out_dir), "--no-vad"])

            self.assertEqual(rc, 0)
            self.assertFalse(vad_log.exists())
            self.assertTrue(qwen_log.is_file())

    def test_missing_vad_runtime_warns_and_falls_back_to_default_chunking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio, out_dir, qwen_log, _vad_log, env = self._setup_env(Path(tmp), FAKE_VAD_PYTHON_UNAVAILABLE)
            stderr_buf = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch("sys.stderr", stderr_buf):
                    rc = qwen_transcribe.main([str(audio), "--output-dir", str(out_dir)])

            self.assertEqual(rc, 0)
            self.assertTrue(qwen_log.is_file())
            warning = stderr_buf.getvalue()
            self.assertIn("Silero VAD", warning)
            self.assertIn("回退", warning)
            self.assertEqual(
                (out_dir / "long_meeting.md").read_text(encoding="utf-8"),
                "# long_meeting\n\n今天用Claude和Agentic RAG做演示。\n",
            )

    def test_vad_default_single_md_writes_only_md(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio, out_dir, qwen_log, vad_log, env = self._setup_env(Path(tmp), FAKE_VAD_PYTHON_OK)
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([str(audio), "--output-dir", str(out_dir)])

            self.assertEqual(rc, 0)
            self.assertTrue(vad_log.is_file())
            self.assertFalse(qwen_log.exists())
            argv = json.loads(vad_log.read_text(encoding="utf-8"))["argv"]
            self.assertNotIn("--timestamps", argv)
            self.assertEqual(
                (out_dir / "long_meeting.md").read_text(encoding="utf-8"),
                "# long_meeting\n\n前段聊Claude。后段聊Agentic RAG。\n",
            )
            self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["long_meeting.md"])

    def test_shell_wrapper_engine_falls_back_gracefully_instead_of_running_sh_on_python_worker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            # Simulate a pyenv/mise shell shim (#!/bin/sh) wrapping mlx-qwen3-asr
            real_engine = bin_dir / "real-mlx-qwen3-asr"
            _write_executable(real_engine, FAKE_MLX_QWEN)
            shim = bin_dir / "mlx-qwen3-asr"
            shim.write_text(f"#!/bin/sh\nexec \"{real_engine}\" \"$@\"\n", encoding="utf-8")
            shim.chmod(shim.stat().st_mode | stat.S_IXUSR)

            audio = root / "shim_test.mp3"
            audio.write_bytes(b"fake-audio")
            out_dir = root / "out"
            qwen_log = root / "qwen_call.json"
            env = {
                **os.environ,
                "HOME": str(root / "home"),
                "PATH": _hermetic_path(bin_dir),
                "FAKE_CALL_LOG": str(qwen_log),
            }
            stderr_buf = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch("sys.stderr", stderr_buf):
                    rc = qwen_transcribe.main([str(audio), "--output-dir", str(out_dir)])

            self.assertEqual(rc, 0)
            self.assertTrue(qwen_log.is_file())
            warning = stderr_buf.getvalue()
            self.assertIn("Silero VAD", warning)
            self.assertIn("./install.sh transcribe", warning)


class TestLocalServerCliIntegration(unittest.TestCase):
    def _write_fake_engine(self, bin_dir: Path, name: str, log_path: Path, body: str) -> None:
        script = bin_dir / name
        script.write_text(f"#!/usr/bin/env python3\n{body}\n", encoding="utf-8")
        script.chmod(0o755)

    def test_cli_auto_detects_running_server_applies_hotwords_and_replacements_and_skips_local_engine(self) -> None:
        seen_requests: list[TranscribeRequest] = []

        def handle_transcribe(req: TranscribeRequest, coord: ASRJobCoordinator) -> dict[str, object]:
            seen_requests.append(req)

            def _infer(_model: object) -> dict[str, object]:
                raw_text = "克劳德很强。"
                raw_json = json.dumps(
                    {
                        "text": raw_text,
                        "language": req.language or "Chinese",
                        "segments": [{"text": "克劳德很强。", "start": 0.0, "end": 1.2}],
                    },
                    ensure_ascii=False,
                )
                return {
                    "text": raw_text,
                    "language": req.language or "Chinese",
                    "segments": [{"text": "克劳德很强。", "start": 0.0, "end": 1.2}] if req.return_timestamps else None,
                    "chunks": [{"text": raw_text, "start": 0.0, "end": 1.2, "chunk_index": 0, "language": "Chinese"}],
                    "finish_reason": "stop",
                    "truncated": False,
                    "used_vad": req.use_vad,
                    "formats": (
                        {
                            "json": raw_json + "\n",
                            "txt": raw_text + "\n",
                            "srt": "1\n00:00:00,000 --> 00:00:01,200\n克劳德很强。\n\n",
                            "vtt": "WEBVTT\n\n00:00:00.000 --> 00:00:01.200\n克劳德很强。\n\n",
                            "tsv": "start\tend\ttext\n0\t1200\t克劳德很强。\n",
                        }
                        if req.return_timestamps
                        else {"json": raw_json + "\n"}
                    ),
                }

            return coord.submit(_infer, priority=1).result()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            cfg = home / ".config" / "qwen-dictation"
            cfg.mkdir(parents=True)
            (cfg / "hotwords.txt").write_text("Claude\n", encoding="utf-8")
            (cfg / "replacements.txt").write_text("克劳德 => Claude\n", encoding="utf-8")

            discovery_file = home / ".cache" / "qwen-dictation" / "server.json"
            audio = root / "meeting.mp3"
            audio.write_bytes(b"fake audio")
            out_dir = root / "out"

            coordinator = ASRJobCoordinator(
                load_model=lambda: "shared-weights",
                unload_model=lambda: None,
                idle_unload_sec=60.0,
                preload_on_start=True,
            )
            coordinator.start()
            server = LocalASRServer(
                model="moona3k/mlx-qwen3-asr-1.7b-8bit",
                coordinator=coordinator,
                transcribe_handler=handle_transcribe,
                port=0,
                discovery_path=discovery_file,
                vad_available=True,
                diarize_available=False,
            )
            server.start()
            try:
                self.assertTrue(coordinator.wait_until_loaded(timeout=2.0))
                # Deliberately omit mlx-qwen3-asr from PATH to prove CLI runs entirely via server.
                env = {
                    "HOME": str(home),
                    "PATH": str(root / "empty-bin"),
                }
                with mock.patch.dict(os.environ, env, clear=True):
                    rc = qwen_transcribe.main(
                        [
                            str(audio),
                            "--language",
                            "Chinese",
                            "--context",
                            "本地术语",
                            "--timestamps",
                            "--output-dir",
                            str(out_dir),
                        ]
                    )

                self.assertEqual(rc, 0)
                self.assertEqual(len(seen_requests), 1)
                req = seen_requests[0]
                self.assertEqual(req.audio_path, audio.resolve())
                self.assertEqual(req.language, "Chinese")
                self.assertIn("Claude", req.context)
                self.assertIn("本地术语", req.context)
                self.assertTrue(req.return_timestamps)
                self.assertTrue(req.use_vad)

                # Replacements applied to txt/srt/vtt/tsv while json preserves raw model text.
                self.assertEqual((out_dir / "meeting.txt").read_text(encoding="utf-8").strip(), "Claude很强。")
                self.assertIn("Claude很强。", (out_dir / "meeting.srt").read_text(encoding="utf-8"))
                self.assertIn("Claude很强。", (out_dir / "meeting.vtt").read_text(encoding="utf-8"))
                self.assertIn("Claude很强。", (out_dir / "meeting.tsv").read_text(encoding="utf-8"))
                raw_payload = json.loads((out_dir / "meeting.json").read_text(encoding="utf-8"))
                self.assertEqual(raw_payload["text"], "克劳德很强。")

                # Default single-MD mode through server writes ONLY replaced md (no txt/json/srt/vtt/tsv).
                out_plain = root / "out_plain"
                with mock.patch.dict(os.environ, env, clear=True):
                    rc_plain = qwen_transcribe.main(
                        [
                            str(audio),
                            "--output-dir",
                            str(out_plain),
                        ]
                    )
                self.assertEqual(rc_plain, 0)
                self.assertFalse(seen_requests[1].return_timestamps)
                self.assertEqual(
                    (out_plain / "meeting.md").read_text(encoding="utf-8"),
                    "# meeting\n\nClaude很强。\n",
                )
                self.assertEqual(sorted(p.name for p in out_plain.iterdir()), ["meeting.md"])
            finally:
                server.stop()
                coordinator.stop()

    def test_local_flag_model_mismatch_moss_and_offline_server_all_use_direct_local_execution(self) -> None:
        server_calls: list[TranscribeRequest] = []

        def handle_transcribe(req: TranscribeRequest, coord: ASRJobCoordinator) -> dict[str, object]:
            server_calls.append(req)
            return {"text": "from-server", "language": "Chinese", "formats": {"json": '{"text":"from-server"}\n'}}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            home.mkdir(parents=True)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            qwen_log = root / "qwen.log"
            moss_log = root / "moss.log"

            self._write_fake_engine(
                bin_dir,
                "mlx-qwen3-asr",
                qwen_log,
                """
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with open(os.environ["QWEN_LOG"], "a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")
out = Path(args[args.index("-o") + 1])
stem = Path(args[0]).stem
(out / f"{stem}.json").write_text(json.dumps({"text": "from-local", "language": "Chinese"}) + "\\n", encoding="utf-8")
if "-f" in args and args[args.index("-f") + 1] == "all":
    (out / f"{stem}.txt").write_text("from-local\\n", encoding="utf-8")
    (out / f"{stem}.srt").write_text("1\\n00:00:00,000 --> 00:00:01,000\\nfrom-local\\n\\n", encoding="utf-8")
    (out / f"{stem}.vtt").write_text("WEBVTT\\n\\n00:00:00.000 --> 00:00:01.000\\nfrom-local\\n\\n", encoding="utf-8")
    (out / f"{stem}.tsv").write_text("start\\tend\\ttext\\n0\\t1000\\tfrom-local\\n", encoding="utf-8")
""",
            )
            self._write_fake_engine(
                bin_dir,
                "mtd-subtitle",
                moss_log,
                """
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with open(os.environ["MOSS_LOG"], "a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")
out = Path(args[args.index("--out-dir") + 1])
out.mkdir(parents=True, exist_ok=True)
(out / "subtitle.srt").write_text("1\\n00:00:00,000 --> 00:00:01,000\\nS1: from-moss\\n\\n", encoding="utf-8")
(out / "subtitle.txt").write_text("S1: from-moss\\n", encoding="utf-8")
""",
            )

            discovery_file = home / ".cache" / "qwen-dictation" / "server.json"
            audio = root / "clip.mp3"
            audio.write_bytes(b"fake audio")

            coordinator = ASRJobCoordinator(
                load_model=lambda: "shared-weights",
                unload_model=lambda: None,
                idle_unload_sec=60.0,
                preload_on_start=True,
            )
            coordinator.start()
            server = LocalASRServer(
                model="moona3k/mlx-qwen3-asr-1.7b-8bit",
                coordinator=coordinator,
                transcribe_handler=handle_transcribe,
                port=0,
                discovery_path=discovery_file,
            )
            server.start()
            base_env = {
                **os.environ,
                "HOME": str(home),
                "PATH": _hermetic_path(bin_dir),
                "QWEN_LOG": str(qwen_log),
                "MOSS_LOG": str(moss_log),
            }
            try:
                self.assertTrue(coordinator.wait_until_loaded(timeout=2.0))

                # 1. --local forces direct local execution even while server is online.
                out_local = root / "out_local"
                with mock.patch.dict(os.environ, base_env, clear=True):
                    rc = qwen_transcribe.main(
                        [str(audio), "--local", "--no-vad", "--output-dir", str(out_local)]
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(server_calls, [])
                self.assertEqual((out_local / "clip.md").read_text(encoding="utf-8"), "# clip\n\nfrom-local\n")

                # 2. Mismatched --model transparently falls back to direct local execution.
                out_mismatch = root / "out_mismatch"
                with mock.patch.dict(os.environ, base_env, clear=True):
                    rc = qwen_transcribe.main(
                        [
                            str(audio),
                            "--model",
                            "Qwen/Qwen3-ASR-0.6B",
                            "--no-vad",
                            "--output-dir",
                            str(out_mismatch),
                        ]
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(server_calls, [])
                self.assertEqual((out_mismatch / "clip.md").read_text(encoding="utf-8"), "# clip\n\nfrom-local\n")

                # 3. MOSS backend bypasses Qwen server completely.
                out_moss = root / "out_moss"
                with mock.patch.dict(os.environ, base_env, clear=True):
                    rc = qwen_transcribe.main(
                        [str(audio), "--backend", "moss", "--output-dir", str(out_moss)]
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(server_calls, [])
                self.assertTrue(moss_log.is_file())
            finally:
                server.stop()
                coordinator.stop()

            # 4. Offline server transparently falls back to direct local execution.
            out_offline = root / "out_offline"
            with mock.patch.dict(os.environ, base_env, clear=True):
                rc = qwen_transcribe.main(
                    [str(audio), "--no-vad", "--output-dir", str(out_offline)]
                )
            self.assertEqual(rc, 0)
            self.assertEqual((out_offline / "clip.md").read_text(encoding="utf-8"), "# clip\n\nfrom-local\n")

    def test_server_runtime_error_falls_back_cleanly_to_local_engine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            home.mkdir(parents=True)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            qwen_log = root / "qwen.log"
            self._write_fake_engine(
                bin_dir,
                "mlx-qwen3-asr",
                qwen_log,
                """
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with open(os.environ["QWEN_LOG"], "a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")
out = Path(args[args.index("-o") + 1])
stem = Path(args[0]).stem
(out / f"{stem}.json").write_text(json.dumps({"text": "fallback-ok", "language": "Chinese"}) + "\\n", encoding="utf-8")
(out / f"{stem}.txt").write_text("fallback-ok\\n", encoding="utf-8")
(out / f"{stem}.srt").write_text("1\\n00:00:00,000 --> 00:00:01,000\\nfallback-ok\\n\\n", encoding="utf-8")
(out / f"{stem}.vtt").write_text("WEBVTT\\n\\n00:00:00.000 --> 00:00:01.000\\nfallback-ok\\n\\n", encoding="utf-8")
(out / f"{stem}.tsv").write_text("start\\tend\\ttext\\n0\\t1000\\tfallback-ok\\n", encoding="utf-8")
""",
            )
            discovery_file = home / ".cache" / "qwen-dictation" / "server.json"
            audio = root / "clip.mp3"
            audio.write_bytes(b"fake audio")
            out_dir = root / "out"

            coordinator = ASRJobCoordinator(
                load_model=lambda: "shared-weights",
                unload_model=lambda: None,
                idle_unload_sec=60.0,
                preload_on_start=False,
            )
            coordinator.start()

            def failing_handler(_req: TranscribeRequest, _coord: ASRJobCoordinator) -> dict[str, object]:
                raise RuntimeError("transient metal error")

            server = LocalASRServer(
                model="moona3k/mlx-qwen3-asr-1.7b-8bit",
                coordinator=coordinator,
                transcribe_handler=failing_handler,
                port=0,
                discovery_path=discovery_file,
            )
            server.start()
            stderr_buf = io.StringIO()
            try:
                env = {
                    **os.environ,
                    "HOME": str(home),
                    "PATH": _hermetic_path(bin_dir),
                    "QWEN_LOG": str(qwen_log),
                }
                with mock.patch.dict(os.environ, env, clear=True):
                    with mock.patch("sys.stderr", stderr_buf):
                        rc = qwen_transcribe.main([str(audio), "--no-vad", "--output-dir", str(out_dir)])
            finally:
                server.stop()
                coordinator.stop()

            self.assertEqual(rc, 0)
            self.assertEqual((out_dir / "clip.md").read_text(encoding="utf-8"), "# clip\n\nfallback-ok\n")
            self.assertIn("已自动回退到本地独立运行", stderr_buf.getvalue())


FAKE_YT_DLP = r"""
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
log_path = os.environ.get("FAKE_YTDLP_LOG")
if log_path:
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"argv": args}, ensure_ascii=False) + "\n")

if os.environ.get("FAKE_YTDLP_FAIL"):
    print("ERROR: Sign in to confirm you're not a bot", file=sys.stderr)
    raise SystemExit(int(os.environ["FAKE_YTDLP_FAIL"]))

if "-P" in args:
    out_dir = Path(args[args.index("-P") + 1])
else:
    template = args[args.index("-o") + 1]
    out_dir = Path(template).parent
out_dir.mkdir(parents=True, exist_ok=True)
title = os.environ.get("FAKE_YTDLP_TITLE", "测试视频标题")
vid = os.environ.get("FAKE_YTDLP_ID", "dQw4w9WgXcQ")
ext = os.environ.get("FAKE_YTDLP_EXT", "m4a")
dest = out_dir / f"{title} [{vid}].{ext}"
dest.write_bytes(b"fake-m4a-audio-stream")

if "--print-to-file" in args:
    idx = args.index("--print-to-file")
    manifest = Path(args[idx + 2])
    override_manifest = os.environ.get("FAKE_YTDLP_MANIFEST_PATH")
    manifest.write_text((override_manifest or str(dest)) + "\n", encoding="utf-8")
"""


class TestUrlTranscriptionViaYtDlp(unittest.TestCase):
    def _setup_url_env(
        self,
        root: Path,
        *,
        include_yt_dlp: bool = True,
        fake_yt_dlp_env: dict[str, str] | None = None,
    ) -> tuple[Path, Path, Path, dict[str, str]]:
        home = root / "home"
        cfg_dir = home / ".config" / "qwen-dictation"
        cfg_dir.mkdir(parents=True)
        (cfg_dir / "hotwords.txt").write_text("Claude Code\nQwen\n", encoding="utf-8")
        (cfg_dir / "replacements.txt").write_text("克劳德 => Claude\n", encoding="utf-8")

        bin_dir = root / "bin"
        bin_dir.mkdir()
        _write_executable(bin_dir / "mlx-qwen3-asr", FAKE_MLX_QWEN)
        if include_yt_dlp:
            _write_executable(bin_dir / "yt-dlp", FAKE_YT_DLP)

        qwen_log = root / "qwen_call.json"
        ytdlp_log = root / "ytdlp_calls.jsonl"
        env = {
            **os.environ,
            "HOME": str(home),
            "PATH": str(bin_dir),
            "FAKE_CALL_LOG": str(qwen_log),
            "FAKE_YTDLP_LOG": str(ytdlp_log),
        }
        if fake_yt_dlp_env:
            env.update(fake_yt_dlp_env)
        return home, qwen_log, ytdlp_log, env

    def test_url_detection_and_youtube_id_extraction(self) -> None:
        self.assertTrue(qwen_transcribe.is_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ"))
        self.assertTrue(qwen_transcribe.is_url("  http://youtu.be/dQw4w9WgXcQ  "))
        self.assertTrue(qwen_transcribe.is_url("https://www.bilibili.com/video/BV1xx411c7mD"))
        self.assertFalse(qwen_transcribe.is_url("/tmp/meeting.mp3"))
        self.assertFalse(qwen_transcribe.is_url("meeting.mp4"))
        self.assertFalse(qwen_transcribe.is_url("ftp://example.com/audio.mp3"))
        self.assertFalse(qwen_transcribe.is_url("https://"))

        self.assertEqual(
            qwen_transcribe.extract_youtube_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PL123"),
            "dQw4w9WgXcQ",
        )
        self.assertEqual(
            qwen_transcribe.extract_youtube_video_id("https://youtu.be/dQw4w9WgXcQ?t=42"),
            "dQw4w9WgXcQ",
        )
        self.assertEqual(
            qwen_transcribe.extract_youtube_video_id("https://m.youtube.com/shorts/AbCdEf_1234"),
            "AbCdEf_1234",
        )
        self.assertEqual(
            qwen_transcribe.extract_youtube_video_id("https://youtube.com/live/AbCdEf-1234"),
            "AbCdEf-1234",
        )
        self.assertIsNone(qwen_transcribe.extract_youtube_video_id("https://www.bilibili.com/video/BV1xx411c7mD"))
        self.assertIsNone(qwen_transcribe.extract_youtube_video_id("https://www.youtube.com/watch?v=short"))

    def test_build_yt_dlp_command_defaults_and_cookies(self) -> None:
        cmd = qwen_transcribe.build_yt_dlp_command(
            "/opt/homebrew/bin/yt-dlp",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            Path("/tmp/100%_notes"),
            Path("/tmp/manifest.txt"),
        )
        self.assertIn("--no-playlist", cmd)
        self.assertIn("--no-simulate", cmd)
        self.assertEqual(cmd[cmd.index("-f") + 1], "bestaudio/best")
        self.assertIn("--print-to-file", cmd)
        self.assertIn("after_move:filepath", cmd)
        # Directory goes through -P (not -o) so '%' in paths is never parsed as yt-dlp template syntax.
        self.assertEqual(cmd[cmd.index("-P") + 1], "/tmp/100%_notes")
        self.assertEqual(cmd[cmd.index("-o") + 1], "%(title).120B [%(id)s].%(ext)s")
        self.assertNotIn("--cookies-from-browser", cmd)
        self.assertEqual(cmd[-2:], ["--", "https://www.youtube.com/watch?v=dQw4w9WgXcQ"])

        cmd_cookies = qwen_transcribe.build_yt_dlp_command(
            "/opt/homebrew/bin/yt-dlp",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            Path("/tmp/dl"),
            Path("/tmp/manifest.txt"),
            cookies_from_browser="chrome",
        )
        self.assertEqual(cmd_cookies[cmd_cookies.index("--cookies-from-browser") + 1], "chrome")

    def test_url_defaults_to_downloads_transcripts_and_cleans_up_temp_audio(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home, qwen_log, ytdlp_log, env = self._setup_url_env(Path(tmp))
            url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([url, "--local", "--no-vad"])

            self.assertEqual(rc, 0)
            default_out = home / "Downloads" / "transcripts"
            expected_stem = "测试视频标题 [dQw4w9WgXcQ]"
            md_file = default_out / f"{expected_stem}.md"
            self.assertTrue(md_file.is_file())
            # URL default is single-md-only: skips timestamps and removes intermediate json.
            self.assertEqual([p.name for p in default_out.iterdir()], [f"{expected_stem}.md"])
            md_content = md_file.read_text(encoding="utf-8")
            self.assertTrue(md_content.startswith("# 测试视频标题\n\n"))
            # Global replacement rule was applied to the URL transcript body.
            self.assertIn("Claude", md_content)
            self.assertNotIn("克劳德", md_content)

            # Audio file was downloaded to a temp directory and deleted after transcription.
            qwen_argv = json.loads(qwen_log.read_text(encoding="utf-8"))["argv"]
            self.assertNotIn("--timestamps", qwen_argv)
            downloaded_audio = Path(qwen_argv[0])
            self.assertFalse(downloaded_audio.exists())
            self.assertFalse(downloaded_audio.parent.exists())
            self.assertEqual(list(default_out.glob("*.m4a")), [])

            yt_calls = [json.loads(line)["argv"] for line in ytdlp_log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(yt_calls), 1)
            self.assertIn("--no-playlist", yt_calls[0])
            self.assertEqual(yt_calls[0][yt_calls[0].index("-f") + 1], "bestaudio/best")

    def test_url_timestamps_flag_and_conflicting_timestamp_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, qwen_log, _, env = self._setup_url_env(root)
            url = "https://youtu.be/dQw4w9WgXcQ"
            url_out = root / "url_full"
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([
                    url,
                    "--local",
                    "--no-vad",
                    "--timestamps",
                    "--output-dir",
                    str(url_out),
                ])
            self.assertEqual(rc, 0)
            qwen_argv = json.loads(qwen_log.read_text(encoding="utf-8"))["argv"]
            self.assertIn("--timestamps", qwen_argv)
            expected_stem = "测试视频标题 [dQw4w9WgXcQ]"
            self.assertTrue((url_out / f"{expected_stem}.txt").is_file())
            self.assertTrue((url_out / f"{expected_stem}.srt").is_file())
            self.assertTrue((url_out / f"{expected_stem}.json").is_file())

            # Legacy --no-timestamps alias produces single MD only, matching default.
            out_no_ts = root / "url_no_ts"
            with mock.patch.dict(os.environ, env, clear=True):
                rc2 = qwen_transcribe.main([
                    url,
                    "--local",
                    "--no-vad",
                    "--no-timestamps",
                    "--output-dir",
                    str(out_no_ts),
                ])
            self.assertEqual(rc2, 0)
            self.assertEqual([p.name for p in out_no_ts.iterdir()], [f"{expected_stem}.md"])

            # Conflicting --timestamps and --no-timestamps rejected cleanly.
            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch("sys.stderr", io.StringIO()):
                    with self.assertRaises(SystemExit) as ctx:
                        qwen_transcribe.main([url, "--local", "--timestamps", "--no-timestamps"])
            self.assertEqual(ctx.exception.code, 2)

    def test_leading_dot_title_sanitized_and_manifest_escape_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Leading-dot video title must not become a hidden dotfile in macOS Finder.
            _, _, _, env_dot = self._setup_url_env(
                root / "dot_case",
                fake_yt_dlp_env={"FAKE_YTDLP_TITLE": ".NET Conf 2026"},
            )
            out_dot = root / "out_100%_dir"
            url = "https://youtu.be/dQw4w9WgXcQ"
            with mock.patch.dict(os.environ, env_dot, clear=True):
                rc = qwen_transcribe.main([
                    url,
                    "--local",
                    "--no-vad",
                    "--keep-audio",
                    "--output-dir",
                    str(out_dot),
                ])
            self.assertEqual(rc, 0)
            names = sorted(p.name for p in out_dot.iterdir())
            self.assertEqual(names, ["NET Conf 2026 [dQw4w9WgXcQ].m4a", "NET Conf 2026 [dQw4w9WgXcQ].md"])

            # A manifest path pointing outside download_dir must be rejected (path-traversal defense).
            escaped = root / "outside.m4a"
            escaped.write_bytes(b"outside")
            manifest = root / "manifest.txt"
            manifest.write_text(str(escaped) + "\n", encoding="utf-8")
            dl_dir = root / "dl_only"
            dl_dir.mkdir()
            self.assertIsNone(
                qwen_transcribe._resolve_downloaded_audio_path(
                    manifest,
                    dl_dir,
                    allow_dir_scan=False,
                )
            )

    def test_url_polish_in_default_plain_text_mode_writes_reviewed_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, _, env = self._setup_url_env(root)
            out_dir = root / "polished"
            url = "https://youtu.be/dQw4w9WgXcQ"
            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch.object(
                    qwen_transcribe,
                    "_review_items",
                    return_value=["今天用 Claude 和 Agentic RAG 做演示。"],
                ):
                    rc = qwen_transcribe.main([
                        url,
                        "--local",
                        "--no-vad",
                        "--output-dir",
                        str(out_dir),
                        "--polish",
                        "api",
                        "--api-base-url",
                        "https://example.com/v1",
                        "--api-key",
                        "sk-test",
                        "--api-model",
                        "test-model",
                    ])
            self.assertEqual(rc, 0)
            expected_stem = "测试视频标题 [dQw4w9WgXcQ]"
            self.assertEqual(
                sorted(p.name for p in out_dir.iterdir()),
                [
                    f"{expected_stem}.md",
                ],
            )
            self.assertEqual(
                (out_dir / f"{expected_stem}.md").read_text(encoding="utf-8"),
                "# 测试视频标题\n\n今天用 Claude 和 Agentic RAG 做演示。\n",
            )

    def test_url_keep_audio_saves_audio_in_custom_output_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, _, env = self._setup_url_env(root)
            custom_out = root / "my_notes"
            url = "https://youtu.be/dQw4w9WgXcQ"
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([
                    url,
                    "--local",
                    "--no-vad",
                    "--keep-audio",
                    "--output-dir",
                    str(custom_out),
                ])

            self.assertEqual(rc, 0)
            kept_audio = custom_out / "测试视频标题 [dQw4w9WgXcQ].m4a"
            self.assertTrue(kept_audio.is_file())
            self.assertEqual(
                sorted(p.name for p in custom_out.iterdir()),
                ["测试视频标题 [dQw4w9WgXcQ].m4a", "测试视频标题 [dQw4w9WgXcQ].md"],
            )

    def test_cookies_from_browser_forwarded_and_blank_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, ytdlp_log, env = self._setup_url_env(root)
            out_dir = root / "out"
            url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([
                    url,
                    "--local",
                    "--no-vad",
                    "--cookies-from-browser",
                    "safari",
                    "--output-dir",
                    str(out_dir),
                ])
            self.assertEqual(rc, 0)
            yt_calls = [json.loads(line)["argv"] for line in ytdlp_log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(yt_calls[0][yt_calls[0].index("--cookies-from-browser") + 1], "safari")

            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch("sys.stderr", io.StringIO()):
                    with self.assertRaises(SystemExit) as ctx:
                        qwen_transcribe.main([url, "--local", "--cookies-from-browser", "   "])
            self.assertEqual(ctx.exception.code, 2)

    def test_missing_yt_dlp_raises_clear_error_for_url_but_not_local_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, _, env = self._setup_url_env(root, include_yt_dlp=False)
            url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
            with mock.patch.dict(os.environ, env, clear=True):
                with self.assertRaises(RuntimeError) as ctx:
                    qwen_transcribe.main([url, "--local", "--no-vad"])
            self.assertIn("yt-dlp", str(ctx.exception))
            self.assertIn("brew install yt-dlp", str(ctx.exception))

            local_audio = root / "sample.mp3"
            local_audio.write_bytes(b"fake-audio")
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([str(local_audio), "--local", "--no-vad"])
            self.assertEqual(rc, 0)
            self.assertTrue((root / "transcripts" / "sample.md").is_file())

    def test_yt_dlp_failure_raises_helpful_hint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, _, env = self._setup_url_env(root, fake_yt_dlp_env={"FAKE_YTDLP_FAIL": "1"})
            url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
            with mock.patch.dict(os.environ, env, clear=True):
                with self.assertRaises(RuntimeError) as ctx:
                    qwen_transcribe.main([url, "--local", "--no-vad"])
            self.assertIn("yt-dlp 下载纯音频失败", str(ctx.exception))
            self.assertIn("--cookies-from-browser", str(ctx.exception))

    def test_rerun_same_youtube_url_reuses_existing_transcript_without_redownloading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, ytdlp_log, env = self._setup_url_env(root)
            out_dir = root / "out"
            url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

            # First run downloads and transcribes into single .md.
            with mock.patch.dict(os.environ, env, clear=True):
                rc1 = qwen_transcribe.main([url, "--local", "--no-vad", "--output-dir", str(out_dir)])
            self.assertEqual(rc1, 0)
            self.assertEqual(len(ytdlp_log.read_text(encoding="utf-8").splitlines()), 1)
            self.assertEqual([p.name for p in out_dir.iterdir()], ["测试视频标题 [dQw4w9WgXcQ].md"])

            # Second run reuses existing .md without calling yt-dlp at all (even if yt-dlp is missing).
            no_ytdlp_dir = root / "bin_no_ytdlp"
            no_ytdlp_dir.mkdir()
            _write_executable(no_ytdlp_dir / "mlx-qwen3-asr", FAKE_MLX_QWEN)
            env_no_ytdlp = {**env, "PATH": str(no_ytdlp_dir)}
            with mock.patch.dict(os.environ, env_no_ytdlp, clear=True):
                rc2 = qwen_transcribe.main([url, "--local", "--no-vad", "--output-dir", str(out_dir)])
            self.assertEqual(rc2, 0)
            self.assertEqual(len(ytdlp_log.read_text(encoding="utf-8").splitlines()), 1)

            # Third run with --force re-downloads and re-transcribes.
            with mock.patch.dict(os.environ, env, clear=True):
                rc3 = qwen_transcribe.main([url, "--local", "--no-vad", "--force", "--output-dir", str(out_dir)])
            self.assertEqual(rc3, 0)
            self.assertEqual(len(ytdlp_log.read_text(encoding="utf-8").splitlines()), 2)

    def test_mixed_url_and_local_file_with_shared_server_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home, _, _, env = self._setup_url_env(root)
            local_audio = root / "local_clip.mp3"
            local_audio.write_bytes(b"local-audio")
            discovery_file = home / ".cache" / "qwen-dictation" / "server.json"

            seen_audio_paths: list[Path] = []
            coordinator = ASRJobCoordinator(
                load_model=lambda: "shared-weights",
                unload_model=lambda: None,
                idle_unload_sec=60.0,
                preload_on_start=False,
            )
            coordinator.start()

            def fake_handler(req: TranscribeRequest, coord: ASRJobCoordinator) -> dict[str, object]:
                def _run(_model: object) -> dict[str, object]:
                    seen_audio_paths.append(req.audio_path)
                    # Temp audio must still exist while the server transcribes it.
                    self.assertTrue(req.audio_path.is_file())
                    return {
                        "text": f"server-ok:{req.audio_path.stem}",
                        "language": "Chinese",
                        "segments": [{"start": 0.0, "end": 1.0, "text": f"server-ok:{req.audio_path.stem}"}],
                    }

                return coord.submit(_run).result()

            server = LocalASRServer(
                model=DEFAULT_QWEN_MODEL,
                coordinator=coordinator,
                transcribe_handler=fake_handler,
                port=0,
                discovery_path=discovery_file,
            )
            server.start()
            try:
                url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
                with mock.patch.dict(os.environ, env, clear=True):
                    rc = qwen_transcribe.main([url, str(local_audio), "--no-vad"])
            finally:
                server.stop()
                coordinator.stop()

            self.assertEqual(rc, 0)
            self.assertEqual(len(seen_audio_paths), 2)
            # URL temp audio is cleaned up after server transcription; local file remains intact.
            self.assertFalse(seen_audio_paths[0].exists())
            self.assertTrue(local_audio.is_file())
            # Outputs land in ~/Downloads/transcripts for URL and <local.parent>/transcripts for local (both single MD by default).
            url_out = home / "Downloads" / "transcripts"
            local_out = root / "transcripts"
            url_md = url_out / "测试视频标题 [dQw4w9WgXcQ].md"
            local_md = local_out / "local_clip.md"
            self.assertEqual([p.name for p in url_out.iterdir()], ["测试视频标题 [dQw4w9WgXcQ].md"])
            self.assertEqual([p.name for p in local_out.iterdir()], ["local_clip.md"])
            self.assertEqual(
                url_md.read_text(encoding="utf-8"),
                "# 测试视频标题\n\nserver-ok:测试视频标题 [dQw4w9WgXcQ]\n",
            )
            self.assertEqual(
                local_md.read_text(encoding="utf-8"),
                "# local_clip\n\nserver-ok:local_clip\n",
            )


FAKE_CLAUDE = r"""
import json
import os
import sys

prompt = sys.stdin.read()
if os.environ.get("FAKE_CLAUDE_PROMPT"):
    with open(os.environ["FAKE_CLAUDE_PROMPT"], "w", encoding="utf-8") as fh:
        fh.write(prompt)
if os.environ.get("FAKE_CLAUDE_FAIL"):
    sys.stderr.write("claude unavailable\n")
    raise SystemExit(1)

items = json.loads(prompt.splitlines()[-1])
corrections = [
    {"id": item["id"], "text": item["text"].replace("克劳德", "Claude")}
    for item in items
    if "克劳德" in item["text"]
]
print(json.dumps({"structured_output": {"corrections": corrections}}, ensure_ascii=False))
"""


class TestDefaultCodexAndDirectFinalOutput(unittest.TestCase):
    def test_default_transcribe_calls_codex_prints_notice_and_overwrites_final_md(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            bin_dir = root / "bin"
            bin_dir.mkdir()
            out_dir = root / "out"
            audio = root / "talk.mp3"
            audio.write_bytes(b"fake")
            _write_executable(bin_dir / "mlx-qwen3-asr", FAKE_MLX_QWEN)
            _write_executable(bin_dir / "codex", FAKE_CODEX)
            codex_prompt_log = root / "codex_prompt.txt"
            env = {
                "HOME": str(home),
                "PATH": _hermetic_path(bin_dir),
                "FAKE_CALL_LOG": str(root / "asr.json"),
                "FAKE_CODEX_PROMPT": str(codex_prompt_log),
            }
            stdout = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=True), mock.patch("sys.stdout", stdout):
                rc = qwen_transcribe.main([
                    str(audio),
                    "--local",
                    "--no-vad",
                    "--polish",
                    "codex",
                    "--output-dir",
                    str(out_dir),
                ])

            self.assertEqual(rc, 0)
            self.assertTrue(codex_prompt_log.is_file(), "Expected codex to run when selected")
            self.assertIn("已使用 codex 完成转录校订", stdout.getvalue())
            self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["talk.md"])
            final_md = (out_dir / "talk.md").read_text(encoding="utf-8")
            self.assertTrue(final_md.startswith("# talk\n\n"))
            self.assertIn("今天用克劳德和agented reg做演示。", final_md)
            self.assertFalse((out_dir / "talk.txt").exists())
            self.assertFalse((out_dir / "talk.reviewed.txt").exists())
            self.assertFalse((out_dir / "talk.reviewed.changes.json").exists())

    def test_default_codex_missing_or_failing_prints_notice_and_keeps_raw_without_aborting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            bin_dir = root / "bin"
            bin_dir.mkdir()
            audio = root / "talk.mp3"
            audio.write_bytes(b"fake")
            _write_executable(bin_dir / "mlx-qwen3-asr", FAKE_MLX_QWEN)

            # Case A: codex missing from PATH
            out_missing = root / "out_missing"
            env_missing = {
                "HOME": str(home),
                "PATH": str(bin_dir),
                "FAKE_CALL_LOG": str(root / "asr_missing.json"),
            }
            stdout_a = io.StringIO()
            with mock.patch.dict(os.environ, env_missing, clear=True), mock.patch("sys.stdout", stdout_a):
                rc_a = qwen_transcribe.main([
                    str(audio),
                    "--local",
                    "--no-vad",
                    "--polish",
                    "codex",
                    "--output-dir",
                    str(out_missing),
                ])
            self.assertEqual(rc_a, 0)
            self.assertIn("codex 未被调用", stdout_a.getvalue())
            self.assertEqual(
                (out_missing / "talk.md").read_text(encoding="utf-8"),
                "# talk\n\n今天用克劳德和agented reg做演示。\n",
            )

            # Case B: codex exists on PATH but exits with failure
            _write_executable(bin_dir / "codex", "import sys\nsys.exit(1)\n")
            out_fail = root / "out_fail"
            env_fail = {
                "HOME": str(home),
                "PATH": _hermetic_path(bin_dir),
                "FAKE_CALL_LOG": str(root / "asr_fail.json"),
            }
            stdout_b = io.StringIO()
            with mock.patch.dict(os.environ, env_fail, clear=True), mock.patch("sys.stdout", stdout_b):
                rc_b = qwen_transcribe.main([
                    str(audio),
                    "--local",
                    "--no-vad",
                    "--polish",
                    "codex",
                    "--output-dir",
                    str(out_fail),
                ])
            self.assertEqual(rc_b, 0)
            self.assertIn("codex 未被调用", stdout_b.getvalue())
            self.assertEqual(
                (out_fail / "talk.md").read_text(encoding="utf-8"),
                "# talk\n\n今天用克劳德和agented reg做演示。\n",
            )

    def test_no_polish_skips_codex_and_polish_claude_uses_claude_cli_directly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            bin_dir = root / "bin"
            bin_dir.mkdir()
            audio = root / "talk.mp3"
            audio.write_bytes(b"fake")
            _write_executable(bin_dir / "mlx-qwen3-asr", FAKE_MLX_QWEN)
            _write_executable(bin_dir / "codex", FAKE_CODEX)
            _write_executable(bin_dir / "claude", FAKE_CLAUDE)

            # --no-polish skips codex even when installed
            out_skip = root / "out_skip"
            codex_log = root / "should_not_exist.txt"
            env_skip = {
                "HOME": str(home),
                "PATH": _hermetic_path(bin_dir),
                "FAKE_CALL_LOG": str(root / "asr_skip.json"),
                "FAKE_CODEX_PROMPT": str(codex_log),
            }
            with mock.patch.dict(os.environ, env_skip, clear=True):
                rc_skip = qwen_transcribe.main([
                    str(audio), "--local", "--no-vad", "--no-polish", "--output-dir", str(out_skip)
                ])
            self.assertEqual(rc_skip, 0)
            self.assertFalse(codex_log.exists())
            self.assertEqual(
                (out_skip / "talk.md").read_text(encoding="utf-8"),
                "# talk\n\n今天用克劳德和agented reg做演示。\n",
            )

            # --polish claude calls claude CLI and overwrites final talk.md directly
            out_claude = root / "out_claude"
            claude_log = root / "claude_prompt.txt"
            env_claude = {
                "HOME": str(home),
                "PATH": _hermetic_path(bin_dir),
                "FAKE_CALL_LOG": str(root / "asr_claude.json"),
                "FAKE_CLAUDE_PROMPT": str(claude_log),
            }
            stdout_c = io.StringIO()
            with mock.patch.dict(os.environ, env_claude, clear=True), mock.patch("sys.stdout", stdout_c):
                rc_claude = qwen_transcribe.main([
                    str(audio), "--local", "--no-vad", "--polish", "claude", "--output-dir", str(out_claude)
                ])
            self.assertEqual(rc_claude, 0)
            self.assertTrue(claude_log.is_file())
            self.assertIn("已使用 claude 完成转录校订", stdout_c.getvalue())
            self.assertEqual(sorted(p.name for p in out_claude.iterdir()), ["talk.md"])
            self.assertEqual(
                (out_claude / "talk.md").read_text(encoding="utf-8"),
                "# talk\n\n今天用Claude和agented reg做演示。\n",
            )


FAKE_LONG_MLX_QWEN = r"""
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
source = Path(args[0])
out_dir = Path(args[args.index("-o") + 1])
stem = source.stem

# ~150 short sentences (~3000 chars total): previously 4 batches at 40/batch, now 1 batch under 8000 chars.
sentences = [f"第{i:03d}句聊克劳德和工具效果不错。" for i in range(1, 151)]
raw_text = "".join(sentences)
(out_dir / f"{stem}.json").write_text(
    json.dumps({"text": raw_text, "language": "Chinese"}, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
"""


FAKE_DIFF_CODEX = r"""
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
prompt = sys.stdin.read()
calls_log = Path(os.environ["FAKE_CODEX_CALLS"])
with calls_log.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({"argv": args, "prompt": prompt}, ensure_ascii=False) + "\n")

response_path = Path(args[args.index("--output-last-message") + 1])
items = json.loads(prompt.splitlines()[-1])

# Optional: fail first attempt with an invalid out-of-batch id to verify retry interception.
fail_once_file = os.environ.get("FAKE_CODEX_BAD_ID_ONCE")
if fail_once_file and not Path(fail_once_file).exists():
    Path(fail_once_file).write_text("1", encoding="utf-8")
    response_path.write_text(
        json.dumps({"corrections": [{"id": 99999, "text": "越界"}]}, ensure_ascii=False),
        encoding="utf-8",
    )
    raise SystemExit(0)

# Diff output: only return modified items (or empty array if none modified).
if os.environ.get("FAKE_CODEX_EMPTY_DIFF"):
    corrections = []
else:
    corrections = [
        {"id": item["id"], "text": item["text"].replace("克劳德", "Claude")}
        for item in items
        if "克劳德" in item["text"] and item["id"] in {1, 2}
    ]
response_path.write_text(json.dumps({"corrections": corrections}, ensure_ascii=False), encoding="utf-8")
"""


FAKE_DIFF_CLAUDE = r"""
import json
import os
import sys
from pathlib import Path

prompt = sys.stdin.read()
calls_log = Path(os.environ["FAKE_CLAUDE_CALLS"])
with calls_log.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({"argv": sys.argv[1:], "prompt": prompt}, ensure_ascii=False) + "\n")

items = json.loads(prompt.splitlines()[-1])
corrections = [
    {"id": item["id"], "text": item["text"].replace("克劳德", "Claude")}
    for item in items
    if item["id"] == 1
]
print(json.dumps({"structured_output": {"corrections": corrections}}, ensure_ascii=False))
"""


class TestIssue32MarkdownDiffAndCharBatching(unittest.TestCase):
    def test_default_single_markdown_protects_heading_from_replacements_and_uses_8000_char_diff_codex(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            cfg_dir = home / ".config" / "qwen-dictation"
            cfg_dir.mkdir(parents=True)
            (cfg_dir / "hotwords.txt").write_text("Claude\nQwen\n", encoding="utf-8")
            # Replacement term deliberately appears in the filename/heading to verify heading protection.
            (cfg_dir / "replacements.txt").write_text("克劳德 => Claude\n", encoding="utf-8")

            bin_dir = root / "bin"
            bin_dir.mkdir()
            _write_executable(bin_dir / "mlx-qwen3-asr", FAKE_LONG_MLX_QWEN)
            _write_executable(bin_dir / "codex", FAKE_DIFF_CODEX)

            audio = root / "克劳德技术分享.mp3"
            audio.write_bytes(b"fake-audio")
            out_dir = root / "out"
            calls_log = root / "codex_calls.jsonl"
            bad_once = root / "bad_once.flag"
            env = {
                "HOME": str(home),
                "PATH": _hermetic_path(bin_dir),
                "FAKE_CODEX_CALLS": str(calls_log),
                "FAKE_CODEX_BAD_ID_ONCE": str(bad_once),
            }

            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch("time.sleep", return_value=None):
                    rc = qwen_transcribe.main([
                        str(audio),
                        "--local",
                        "--no-vad",
                        "--polish",
                        "codex",
                        "--output-dir",
                        str(out_dir),
                    ])

            self.assertEqual(rc, 0)
            # Only 1 clean .md file in output dir (no .txt/.json/.srt/.vtt/.tsv/.polish-cache.json).
            self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["克劳德技术分享.md"])

            md_text = (out_dir / "克劳德技术分享.md").read_text(encoding="utf-8")
            # Top heading preserved intact even though replacements.txt maps 克劳德 => Claude.
            self.assertTrue(md_text.startswith("# 克劳德技术分享\n\n"))
            # Body has replacements applied and no timestamp markers.
            body = md_text.split("\n\n", 1)[1]
            self.assertIn("第001句聊Claude和工具效果不错。", body)
            self.assertIn("第150句聊Claude和工具效果不错。", body)
            self.assertNotIn("克劳德", body)
            self.assertNotIn("-->", body)

            # 3000 chars (~150 sentences) packed into 1 batch; 2 calls only because attempt 1 returned invalid id.
            calls = [json.loads(line) for line in calls_log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(calls), 2)
            sent_items = json.loads(calls[0]["prompt"].splitlines()[-1])
            self.assertEqual(len(sent_items), 150)

            # Codex CLI keeps read-only sandbox & output-schema, without overriding default model or reasoning_effort.
            argv = calls[0]["argv"]
            self.assertIn("--sandbox", argv)
            self.assertEqual(argv[argv.index("--sandbox") + 1], "read-only")
            self.assertIn("--output-schema", argv)
            self.assertNotIn("--model", argv)
            self.assertNotIn("-m", argv)
            self.assertFalse(any("model_reasoning_effort" in tok for tok in argv))

    def test_claude_and_api_share_char_budget_diff_and_checkpoint_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            bin_dir = root / "bin"
            bin_dir.mkdir()
            _write_executable(bin_dir / "mlx-qwen3-asr", FAKE_LONG_MLX_QWEN)
            _write_executable(bin_dir / "claude", FAKE_DIFF_CLAUDE)

            audio = root / "session.mp3"
            audio.write_bytes(b"fake-audio")

            # 1. Claude mode with --polish-max-chars 1500 splits ~3000 chars into 2 batches and merges diff output.
            out_claude = root / "out_claude"
            claude_calls = root / "claude_calls.jsonl"
            env_claude = {
                "HOME": str(home),
                "PATH": _hermetic_path(bin_dir),
                "FAKE_CLAUDE_CALLS": str(claude_calls),
            }
            with mock.patch.dict(os.environ, env_claude, clear=True):
                rc = qwen_transcribe.main([
                    str(audio),
                    "--local",
                    "--no-vad",
                    "--no-replacements",
                    "--output-dir",
                    str(out_claude),
                    "--polish",
                    "claude",
                    "--polish-max-chars",
                    "1500",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(sorted(p.name for p in out_claude.iterdir()), ["session.md"])
            calls = [json.loads(line) for line in claude_calls.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(calls), 2)
            md_claude = (out_claude / "session.md").read_text(encoding="utf-8")
            self.assertTrue(md_claude.startswith("# session\n\n"))
            self.assertIn("第001句聊Claude和工具效果不错。", md_claude)
            self.assertIn("第002句聊克劳德和工具效果不错。", md_claude)

            # 2. API mode with --polish-max-chars 1500 resumes from checkpoint after batch 2 fails and cleans cache.
            out_api = root / "out_api"
            env_api = {
                "HOME": str(home),
                "PATH": _hermetic_path(bin_dir),
            }
            fail_batch2 = {"flag": True}
            seen_api_batches: list[int] = []

            def fake_api_urlopen(req, timeout=None):  # noqa: ANN001
                body = json.loads(req.data.decode("utf-8"))
                batch = json.loads(body["messages"][1]["content"].splitlines()[-1])
                seen_api_batches.append(batch[0]["id"])
                if fail_batch2["flag"] and batch[0]["id"] > 1:
                    raise urllib.error.HTTPError(req.full_url, 503, "Busy", {}, io.BytesIO(b"busy"))
                # Empty diff for batch 2, single diff for batch 1.
                diffs = (
                    [{"id": 1, "text": batch[0]["text"].replace("克劳德", "Claude")}]
                    if batch[0]["id"] == 1
                    else []
                )
                return _FakeHTTPResponse(
                    {"choices": [{"message": {"content": json.dumps({"corrections": diffs}, ensure_ascii=False)}}]}
                )

            api_args = [
                str(audio),
                "--local",
                "--no-vad",
                "--no-replacements",
                "--output-dir",
                str(out_api),
                "--polish",
                "api",
                "--api-base-url",
                "https://api.example.com/v1",
                "--api-key",
                "k",
                "--api-model",
                "m",
                "--polish-max-chars",
                "1500",
                "--polish-workers",
                "1",
            ]
            with mock.patch.dict(os.environ, env_api, clear=True):
                with mock.patch("urllib.request.urlopen", side_effect=fake_api_urlopen):
                    with mock.patch("time.sleep", return_value=None):
                        with self.assertRaises(RuntimeError):
                            qwen_transcribe.main(api_args)

            self.assertTrue((out_api / "session.polish-cache.json").is_file())
            fail_batch2["flag"] = False
            seen_api_batches.clear()
            with mock.patch.dict(os.environ, env_api, clear=True):
                with mock.patch("urllib.request.urlopen", side_effect=fake_api_urlopen):
                    rc_resume = qwen_transcribe.main(api_args)

            self.assertEqual(rc_resume, 0)
            # Only batch 2 ran on resume; cache file removed; single .md remains.
            self.assertEqual(len(seen_api_batches), 1)
            self.assertGreater(seen_api_batches[0], 1)
            self.assertEqual(sorted(p.name for p in out_api.iterdir()), ["session.md"])
            md_api = (out_api / "session.md").read_text(encoding="utf-8")
            self.assertIn("第001句聊Claude和工具效果不错。", md_api)
            self.assertIn("第150句聊克劳德和工具效果不错。", md_api)

    def test_explicit_polish_batch_size_remains_compatible_and_silent_audio_writes_clean_md(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            bin_dir = root / "bin"
            bin_dir.mkdir()
            _write_executable(bin_dir / "mlx-qwen3-asr", FAKE_LONG_MLX_QWEN)
            _write_executable(bin_dir / "codex", FAKE_DIFF_CODEX)

            audio = root / "compat.mp3"
            audio.write_bytes(b"fake-audio")
            out_dir = root / "out"
            calls_log = root / "codex_calls.jsonl"
            env = {
                "HOME": str(home),
                "PATH": _hermetic_path(bin_dir),
                "FAKE_CODEX_CALLS": str(calls_log),
                "FAKE_CODEX_EMPTY_DIFF": "1",
            }
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([
                    str(audio),
                    "--local",
                    "--no-vad",
                    "--no-replacements",
                    "--polish",
                    "codex",
                    "--output-dir",
                    str(out_dir),
                    "--polish-batch-size",
                    "40",
                ])
            self.assertEqual(rc, 0)
            # 150 items / 40 per batch = 4 batches when --polish-batch-size is explicitly set.
            calls = [json.loads(line) for line in calls_log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(calls), 4)
            # Empty diff preserves every sentence verbatim.
            md = (out_dir / "compat.md").read_text(encoding="utf-8")
            self.assertTrue(md.startswith("# compat\n\n"))
            self.assertIn("第001句聊克劳德和工具效果不错。", md)
            self.assertIn("第150句聊克劳德和工具效果不错。", md)

            # Silent audio in default single-md mode with codex enabled writes heading only and leaves no cache.
            _write_executable(bin_dir / "mlx-qwen3-asr", FAKE_EMPTY_MLX_QWEN)
            silent_audio = root / "silent.mp3"
            silent_audio.write_bytes(b"fake-audio")
            silent_out = root / "silent_out"
            with mock.patch.dict(os.environ, env, clear=True):
                rc_silent = qwen_transcribe.main([
                    str(silent_audio),
                    "--local",
                    "--no-vad",
                    "--output-dir",
                    str(silent_out),
                ])
            self.assertEqual(rc_silent, 0)
            self.assertEqual(sorted(p.name for p in silent_out.iterdir()), ["silent.md"])
            self.assertEqual((silent_out / "silent.md").read_text(encoding="utf-8"), "# silent\n")

    def test_moss_diff_polish_rejects_speaker_label_tampering_and_falls_back_gracefully_in_codex(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            bin_dir = root / "bin"
            bin_dir.mkdir()
            _write_executable(bin_dir / "mtd-subtitle", FAKE_MTD_SUBTITLE)
            # Fake codex returns a sparse diff that drops the S2: speaker prefix on cue 2.
            _write_executable(
                bin_dir / "codex",
                r"""
import json, sys
from pathlib import Path
args = sys.argv[1:]
_ = sys.stdin.read()
response_path = Path(args[args.index("--output-last-message") + 1])
response_path.write_text(
    json.dumps({"corrections": [{"id": 2, "text": "这里演示Agentic RAG。"}]}, ensure_ascii=False),
    encoding="utf-8",
)
""",
            )
            audio = root / "panel.mp3"
            audio.write_bytes(b"fake-audio")
            out_dir = root / "out"
            env = {
                "HOME": str(home),
                "PATH": _hermetic_path(bin_dir),
                "FAKE_MOSS_LOG": str(root / "moss_call.json"),
            }
            stdout = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=True), mock.patch("sys.stdout", stdout):
                with mock.patch("time.sleep", return_value=None):
                    rc = qwen_transcribe.main([
                        str(audio),
                        "--backend",
                        "moss",
                        "--no-replacements",
                        "--polish",
                        "codex",
                        "--output-dir",
                        str(out_dir),
                    ])
            self.assertEqual(rc, 0)
            self.assertIn("codex 未被调用", stdout.getvalue())
            srt = (out_dir / "panel.moss" / "subtitle.srt").read_text(encoding="utf-8")
            self.assertIn("S2: 这里演示agented reg。", srt)


FAKE_AGY = r"""
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
prompt = args[args.index("-p") + 1]
calls_log = os.environ.get("FAKE_AGY_CALLS")
if calls_log:
    with Path(calls_log).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"argv": args, "prompt": prompt}, ensure_ascii=False) + "\n")

fail_mode = os.environ.get("FAKE_AGY_FAIL_MODE", "")
if fail_mode == "quota":
    err_payload = {
        "conversation_id": "",
        "status": "ERROR",
        "response": "",
        "error": "Quota exceeded: insufficient credits for gemini-4-neon-medium",
    }
    sys.stderr.write("error: Quota exceeded\n")
    print(json.dumps(err_payload, ensure_ascii=False))
    raise SystemExit(1)
if fail_mode == "auth":
    sys.stderr.write("Error: not logged in. Run agy login.\n")
    raise SystemExit(1)
if fail_mode == "status_error_exit0":
    print(json.dumps({"status": "ERROR", "error": "authentication required"}, ensure_ascii=False))
    raise SystemExit(0)

items = json.loads(prompt.splitlines()[-1])
corrections = [
    {"id": item["id"], "text": item["text"].replace("克劳德", "Claude")}
    for item in items
    if "克劳德" in item["text"]
]
if os.environ.get("FAKE_AGY_RESPONSE_ONLY"):
    print(json.dumps({
        "status": "SUCCESS",
        "response": "```json\n" + json.dumps({"corrections": corrections}, ensure_ascii=False) + "\n```",
    }, ensure_ascii=False))
else:
    print(json.dumps({
        "conversation_id": "conv-123",
        "status": "SUCCESS",
        "response": json.dumps({"corrections": corrections}, ensure_ascii=False),
        "structured_output": {"corrections": corrections},
    }, ensure_ascii=False))
"""


class TestIssue38AgyPolishAndMacOSDialogs(unittest.TestCase):
    def test_agy_command_construction_model_precedence_and_json_payload_parsing(self) -> None:
        # 1. Model precedence: CLI arg > QWEN_TRANSCRIBE_AGY_MODEL env > default gemini-4-neon-medium.
        self.assertEqual(qwen_transcribe.resolve_agy_model(None, env={}), "gemini-4-neon-medium")
        self.assertEqual(
            qwen_transcribe.resolve_agy_model(None, env={"QWEN_TRANSCRIBE_AGY_MODEL": "gemini-4-neon-low"}),
            "gemini-4-neon-low",
        )
        self.assertEqual(
            qwen_transcribe.resolve_agy_model(
                "gemini-4-neon-high",
                env={"QWEN_TRANSCRIBE_AGY_MODEL": "gemini-4-neon-low"},
            ),
            "gemini-4-neon-high",
        )

        # 2. Command flags include -p, --model, --output-format json, --json-schema, --disable-slash-commands, --sandbox.
        cmd = qwen_transcribe.build_agy_command("hello prompt", model="gemini-4-neon-medium")
        self.assertEqual(cmd[0], "agy")
        self.assertEqual(cmd[cmd.index("-p") + 1], "hello prompt")
        self.assertEqual(cmd[cmd.index("--model") + 1], "gemini-4-neon-medium")
        self.assertEqual(cmd[cmd.index("--output-format") + 1], "json")
        self.assertIn("--json-schema", cmd)
        self.assertEqual(json.loads(cmd[cmd.index("--json-schema") + 1]), qwen_transcribe.SCHEMA)
        self.assertIn("--disable-slash-commands", cmd)
        self.assertIn("--sandbox", cmd)

        # 3. JSON payload extraction handles structured_output, response string, fenced JSON, prefix lines, and errors.
        self.assertEqual(
            qwen_transcribe._extract_agy_json_payload(
                json.dumps({"status": "SUCCESS", "structured_output": {"corrections": [{"id": 1, "text": "ok"}]}})
            ),
            {"corrections": [{"id": 1, "text": "ok"}]},
        )
        self.assertEqual(
            qwen_transcribe._extract_agy_json_payload(
                'log line\n{"status": "SUCCESS", "response": "```json\\n{\\"corrections\\": []}\\n```"}'
            ),
            {"corrections": []},
        )
        with self.assertRaises(qwen_transcribe.PermanentProofreadError) as err_ctx:
            qwen_transcribe._extract_agy_json_payload(
                json.dumps({"status": "ERROR", "error": "Quota exceeded"})
            )
        self.assertIn("额度", str(err_ctx.exception))

        # Exit-0 error JSON without status (is_error / error-only) also fails fast as PermanentProofreadError.
        with self.assertRaises(qwen_transcribe.PermanentProofreadError) as err_ctx2:
            qwen_transcribe._extract_agy_json_payload(
                json.dumps({"is_error": True, "result": "Not logged in"})
            )
        self.assertIn("未登录", str(err_ctx2.exception))

        # Multi-line stderr with quota error at the tail is still detected cleanly.
        detail = qwen_transcribe._extract_cli_error_detail(
            "",
            "Banner line 1\nBanner line 2\nConnecting...\nError: 429 Quota exceeded for account\n",
        )
        self.assertIn("Quota exceeded", detail)

    def test_default_polish_uses_agy_with_default_and_overridden_model_and_skips_dialog_when_non_interactive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            bin_dir = root / "bin"
            bin_dir.mkdir()
            _write_executable(bin_dir / "mlx-qwen3-asr", FAKE_MLX_QWEN)
            _write_executable(bin_dir / "agy", FAKE_AGY)

            audio = root / "talk.mp3"
            audio.write_bytes(b"fake")
            out_dir = root / "out"
            agy_calls = root / "agy_calls.jsonl"
            env = {
                "HOME": str(home),
                "PATH": _hermetic_path(bin_dir),
                "FAKE_CALL_LOG": str(root / "asr.json"),
                "FAKE_AGY_CALLS": str(agy_calls),
                "CI": "1",
            }
            stdout = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=True), mock.patch("sys.stdout", stdout):
                with mock.patch.object(qwen_transcribe, "prompt_macos_polish_choice") as mock_dialog:
                    rc = qwen_transcribe.main([
                        str(audio),
                        "--local",
                        "--no-vad",
                        "--no-replacements",
                        "--output-dir",
                        str(out_dir),
                    ])

            self.assertEqual(rc, 0)
            mock_dialog.assert_not_called()
            self.assertIn("已使用 agy 完成转录校订", stdout.getvalue())
            calls = [json.loads(line) for line in agy_calls.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(calls), 1)
            argv = calls[0]["argv"]
            self.assertEqual(argv[argv.index("--model") + 1], "gemini-4-neon-medium")
            self.assertIn("--disable-slash-commands", argv)
            self.assertIn("--sandbox", argv)
            self.assertEqual(
                (out_dir / "talk.md").read_text(encoding="utf-8"),
                "# talk\n\n今天用Claude和agented reg做演示。\n",
            )

            # Verify --agy-model override and response-only JSON fallback.
            out_dir2 = root / "out2"
            agy_calls2 = root / "agy_calls2.jsonl"
            env2 = {
                **env,
                "FAKE_AGY_CALLS": str(agy_calls2),
                "FAKE_AGY_RESPONSE_ONLY": "1",
                "QWEN_TRANSCRIBE_AGY_MODEL": "gemini-4-neon-low",
            }
            with mock.patch.dict(os.environ, env2, clear=True):
                rc2 = qwen_transcribe.main([
                    str(audio),
                    "--local",
                    "--no-vad",
                    "--no-replacements",
                    "--polish",
                    "agy",
                    "--agy-model",
                    "gemini-4-neon-high",
                    "--output-dir",
                    str(out_dir2),
                ])
            self.assertEqual(rc2, 0)
            calls2 = [json.loads(line) for line in agy_calls2.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(calls2[0]["argv"][calls2[0]["argv"].index("--model") + 1], "gemini-4-neon-high")
            self.assertEqual(
                (out_dir2 / "talk.md").read_text(encoding="utf-8"),
                "# talk\n\n今天用Claude和agented reg做演示。\n",
            )

    def test_macos_dialog_environment_detection_and_osascript_parsing_with_15s_timeout(self) -> None:
        class _FakeTTY:
            def __init__(self, tty: bool) -> None:
                self._tty = tty

            def isatty(self) -> bool:
                return self._tty

        with mock.patch("shutil.which", return_value="/usr/bin/osascript"):
            with mock.patch("sys.stdin", _FakeTTY(True)), mock.patch("sys.stdout", _FakeTTY(True)):
                self.assertTrue(qwen_transcribe._can_show_macos_dialog(env={"TERM": "xterm-256color"}, platform="darwin"))
                self.assertFalse(qwen_transcribe._can_show_macos_dialog(env={"TERM": "xterm-256color"}, platform="linux"))
                self.assertFalse(qwen_transcribe._can_show_macos_dialog(env={"SSH_CONNECTION": "1 2 3 4"}, platform="darwin"))
                self.assertFalse(qwen_transcribe._can_show_macos_dialog(env={"SSH_TTY": "/dev/ttys001"}, platform="darwin"))
                self.assertFalse(qwen_transcribe._can_show_macos_dialog(env={"CI": "true"}, platform="darwin"))
                self.assertFalse(qwen_transcribe._can_show_macos_dialog(env={"QWEN_TRANSCRIBE_NO_DIALOG": "1"}, platform="darwin"))
                self.assertFalse(qwen_transcribe._can_show_macos_dialog(env={"TERM": "dumb"}, platform="darwin"))
            with mock.patch("sys.stdin", _FakeTTY(False)), mock.patch("sys.stdout", _FakeTTY(True)):
                self.assertFalse(qwen_transcribe._can_show_macos_dialog(env={}, platform="darwin"))

        # Initial dialog: 15s timeout (gave up:true) -> default "agy".
        def _fake_osascript(stdout: str = "", stderr: str = "", returncode: int = 0):
            return subprocess.CompletedProcess(args=["osascript"], returncode=returncode, stdout=stdout, stderr=stderr)

        captured_scripts: list[str] = []

        def _run_capture(cmd, **_kwargs):  # noqa: ANN001
            captured_scripts.append(cmd[-1])
            return _fake_osascript(stdout="button returned:, gave up:true\n")

        with mock.patch("subprocess.run", side_effect=_run_capture):
            choice_timeout = qwen_transcribe.prompt_macos_polish_choice(target_label="demo")
        self.assertEqual(choice_timeout, "agy")
        self.assertIn("giving up after 15", captured_scripts[0])
        self.assertIn("Antigravity（默认）", captured_scripts[0])
        self.assertIn("Codex", captured_scripts[0])
        self.assertIn("保留原稿", captured_scripts[0])

        # User picks Codex -> "codex"; picks 保留原稿 or cancel (-128) -> None.
        with mock.patch("subprocess.run", return_value=_fake_osascript(stdout="button returned:Codex, gave up:false\n")):
            self.assertEqual(qwen_transcribe.prompt_macos_polish_choice(target_label="demo"), "codex")
        with mock.patch("subprocess.run", return_value=_fake_osascript(stdout="button returned:保留原稿, gave up:false\n")):
            self.assertIsNone(qwen_transcribe.prompt_macos_polish_choice(target_label="demo"))
        with mock.patch("subprocess.run", return_value=_fake_osascript(stderr="execution error: User canceled. (-128)", returncode=1)):
            self.assertIsNone(qwen_transcribe.prompt_macos_polish_choice(target_label="demo"))

        # Fallback dialog: 15s timeout -> False (keep raw); clicking switch button -> True.
        fb_scripts: list[str] = []

        def _run_fb(cmd, **_kwargs):  # noqa: ANN001
            fb_scripts.append(cmd[-1])
            return _fake_osascript(stdout="button returned:, gave up:true\n")

        with mock.patch("subprocess.run", side_effect=_run_fb):
            self.assertFalse(
                qwen_transcribe.prompt_macos_polish_fallback(
                    failed_mode="agy",
                    alt_mode="codex",
                    reason="额度不足",
                )
            )
        self.assertIn("giving up after 15", fb_scripts[0])
        self.assertIn('default button "保留原稿"', fb_scripts[0])
        self.assertIn("切换到 Codex", fb_scripts[0])

        with mock.patch(
            "subprocess.run",
            return_value=_fake_osascript(stdout="button returned:切换到 Codex, gave up:false\n"),
        ):
            self.assertTrue(
                qwen_transcribe.prompt_macos_polish_fallback(
                    failed_mode="agy",
                    alt_mode="codex",
                    reason="额度不足",
                )
            )

    def test_interactive_dialog_quota_failure_skips_retries_and_switches_between_agy_and_codex(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            bin_dir = root / "bin"
            bin_dir.mkdir()
            _write_executable(bin_dir / "mlx-qwen3-asr", FAKE_MLX_QWEN)
            _write_executable(bin_dir / "agy", FAKE_AGY)
            _write_executable(bin_dir / "codex", FAKE_DIFF_CODEX)

            audio = root / "talk.mp3"
            audio.write_bytes(b"fake")

            # Scenario 1: Dialog picks Antigravity -> agy fails with quota -> 0 retries (1 call) ->
            # fallback dialog switches to Codex -> succeeds and writes final .md.
            out_switch = root / "out_switch"
            agy_calls = root / "agy_quota_calls.jsonl"
            codex_calls = root / "codex_fallback_calls.jsonl"
            env_switch = {
                "HOME": str(home),
                "PATH": _hermetic_path(bin_dir),
                "FAKE_CALL_LOG": str(root / "asr_switch.json"),
                "FAKE_AGY_CALLS": str(agy_calls),
                "FAKE_AGY_FAIL_MODE": "quota",
                "FAKE_CODEX_CALLS": str(codex_calls),
            }
            stdout_1 = io.StringIO()
            with mock.patch.dict(os.environ, env_switch, clear=True), mock.patch("sys.stdout", stdout_1):
                with (
                    mock.patch.object(qwen_transcribe, "_can_show_macos_dialog", return_value=True),
                    mock.patch.object(qwen_transcribe, "prompt_macos_polish_choice", return_value="agy") as mock_pick,
                    mock.patch.object(qwen_transcribe, "prompt_macos_polish_fallback", return_value=True) as mock_fb,
                ):
                    rc = qwen_transcribe.main([
                        str(audio),
                        "--local",
                        "--no-vad",
                        "--no-replacements",
                        "--output-dir",
                        str(out_switch),
                    ])

            self.assertEqual(rc, 0)
            mock_pick.assert_called_once()
            mock_fb.assert_called_once()
            self.assertEqual(mock_fb.call_args.kwargs["failed_mode"], "agy")
            self.assertEqual(mock_fb.call_args.kwargs["alt_mode"], "codex")
            self.assertIn("额度", mock_fb.call_args.kwargs["reason"])
            # Skipped useless retries: agy invoked exactly once.
            self.assertEqual(len(agy_calls.read_text(encoding="utf-8").splitlines()), 1)
            self.assertEqual(len(codex_calls.read_text(encoding="utf-8").splitlines()), 1)
            self.assertIn("已使用 codex 完成转录校订", stdout_1.getvalue())
            self.assertEqual(
                (out_switch / "talk.md").read_text(encoding="utf-8"),
                "# talk\n\n今天用Claude和agented reg做演示。\n",
            )

            # Scenario 2: Fallback dialog times out / user chooses 保留原稿 -> raw .md stays intact.
            out_keep = root / "out_keep"
            agy_calls_keep = root / "agy_keep_calls.jsonl"
            codex_calls_keep = root / "codex_keep_calls.jsonl"
            env_keep = {
                **env_switch,
                "FAKE_AGY_CALLS": str(agy_calls_keep),
                "FAKE_CODEX_CALLS": str(codex_calls_keep),
            }
            with mock.patch.dict(os.environ, env_keep, clear=True):
                with (
                    mock.patch.object(qwen_transcribe, "_can_show_macos_dialog", return_value=True),
                    mock.patch.object(qwen_transcribe, "prompt_macos_polish_choice", return_value="agy"),
                    mock.patch.object(qwen_transcribe, "prompt_macos_polish_fallback", return_value=False),
                ):
                    rc2 = qwen_transcribe.main([
                        str(audio),
                        "--local",
                        "--no-vad",
                        "--no-replacements",
                        "--output-dir",
                        str(out_keep),
                    ])
            self.assertEqual(rc2, 0)
            self.assertFalse(codex_calls_keep.exists())
            self.assertEqual(
                (out_keep / "talk.md").read_text(encoding="utf-8"),
                "# talk\n\n今天用克劳德和agented reg做演示。\n",
            )

            # Scenario 3: Initial dialog selects 保留原稿 -> neither agy nor codex runs, raw .md preserved.
            out_raw = root / "out_raw"
            agy_calls_raw = root / "agy_raw_calls.jsonl"
            env_raw = {**env_switch, "FAKE_AGY_FAIL_MODE": "", "FAKE_AGY_CALLS": str(agy_calls_raw)}
            with mock.patch.dict(os.environ, env_raw, clear=True):
                with (
                    mock.patch.object(qwen_transcribe, "_can_show_macos_dialog", return_value=True),
                    mock.patch.object(qwen_transcribe, "prompt_macos_polish_choice", return_value=None),
                ):
                    rc3 = qwen_transcribe.main([
                        str(audio),
                        "--local",
                        "--no-vad",
                        "--no-replacements",
                        "--output-dir",
                        str(out_raw),
                    ])
            self.assertEqual(rc3, 0)
            self.assertFalse(agy_calls_raw.exists())
            self.assertEqual(
                (out_raw / "talk.md").read_text(encoding="utf-8"),
                "# talk\n\n今天用克劳德和agented reg做演示。\n",
            )

            # Scenario 4: Explicit --polish agy skips both initial and fallback dialogs even on macOS desktop.
            out_explicit = root / "out_explicit"
            with mock.patch.dict(os.environ, env_switch, clear=True):
                with (
                    mock.patch.object(qwen_transcribe, "_can_show_macos_dialog", return_value=True),
                    mock.patch.object(qwen_transcribe, "prompt_macos_polish_choice") as mock_pick_ex,
                    mock.patch.object(qwen_transcribe, "prompt_macos_polish_fallback") as mock_fb_ex,
                ):
                    rc4 = qwen_transcribe.main([
                        str(audio),
                        "--local",
                        "--no-vad",
                        "--no-replacements",
                        "--polish",
                        "agy",
                        "--output-dir",
                        str(out_explicit),
                    ])
            self.assertEqual(rc4, 0)
            mock_pick_ex.assert_not_called()
            mock_fb_ex.assert_not_called()
            self.assertEqual(
                (out_explicit / "talk.md").read_text(encoding="utf-8"),
                "# talk\n\n今天用克劳德和agented reg做演示。\n",
            )

            # Scenario 5: Reverse direction — Codex fails with auth -> fallback switches to Antigravity -> succeeds.
            _write_executable(
                bin_dir / "codex",
                "import sys\nsys.stderr.write('Error: not logged in\\n')\nraise SystemExit(1)\n",
            )
            out_rev = root / "out_rev"
            agy_calls_rev = root / "agy_rev_calls.jsonl"
            env_rev = {
                "HOME": str(home),
                "PATH": _hermetic_path(bin_dir),
                "FAKE_CALL_LOG": str(root / "asr_rev.json"),
                "FAKE_AGY_CALLS": str(agy_calls_rev),
            }
            with mock.patch.dict(os.environ, env_rev, clear=True):
                with (
                    mock.patch.object(qwen_transcribe, "_can_show_macos_dialog", return_value=True),
                    mock.patch.object(qwen_transcribe, "prompt_macos_polish_choice", return_value="codex"),
                    mock.patch.object(qwen_transcribe, "prompt_macos_polish_fallback", return_value=True) as mock_fb_rev,
                ):
                    rc5 = qwen_transcribe.main([
                        str(audio),
                        "--local",
                        "--no-vad",
                        "--no-replacements",
                        "--output-dir",
                        str(out_rev),
                    ])
            self.assertEqual(rc5, 0)
            mock_fb_rev.assert_called_once()
            self.assertEqual(mock_fb_rev.call_args.kwargs["failed_mode"], "codex")
            self.assertEqual(mock_fb_rev.call_args.kwargs["alt_mode"], "agy")
            self.assertEqual(len(agy_calls_rev.read_text(encoding="utf-8").splitlines()), 1)
            self.assertEqual(
                (out_rev / "talk.md").read_text(encoding="utf-8"),
                "# talk\n\n今天用Claude和agented reg做演示。\n",
            )


if __name__ == "__main__":
    unittest.main()
