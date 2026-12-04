"""End-to-end CLI tests for transcribe.qwen_transcribe shared config, hotwords, replacements, and 8-bit default."""
from __future__ import annotations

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
from transcribe import qwen_transcribe


def _write_executable(path: Path, body: str) -> None:
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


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
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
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
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "FAKE_CALL_LOG": str(root / "qwen_call.json"),
            "FAKE_MOSS_LOG": str(root / "moss_call.json"),
        }
        return audio, out_dir, cfg_dir, env

    def test_applies_replacements_to_text_and_subtitles_while_preserving_raw_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio, out_dir, _, env = self._setup_env(Path(tmp))
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([str(audio), "--output-dir", str(out_dir)])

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

    def test_no_timestamps_applies_replacements_to_txt_and_keeps_raw_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio, out_dir, _, env = self._setup_env(Path(tmp))
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([str(audio), "--output-dir", str(out_dir), "--no-timestamps"])

            self.assertEqual(rc, 0)
            self.assertEqual(
                (out_dir / "demo.txt").read_text(encoding="utf-8"),
                "今天用Claude和Agentic RAG做演示。\n",
            )
            raw_json = json.loads((out_dir / "demo.json").read_text(encoding="utf-8"))
            self.assertEqual(raw_json["text"], "今天用克劳德和agented reg做演示。")

    def test_no_replacements_flag_preserves_untouched_raw_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio, out_dir, _, env = self._setup_env(Path(tmp))
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([
                    str(audio),
                    "--output-dir",
                    str(out_dir),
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
                "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            }
            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([str(audio), "--output-dir", str(out_dir)])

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
                "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
                "FAKE_CALL_LOG": str(root / "qwen_call.json"),
                "FAKE_CODEX_PROMPT": str(codex_prompt_log),
            }

            with mock.patch.dict(os.environ, env, clear=True):
                rc = qwen_transcribe.main([
                    str(audio),
                    "--output-dir",
                    str(out_dir),
                    "--context",
                    "MCP, claude code",
                    "--polish",
                    "codex",
                ])

            self.assertEqual(rc, 0)
            prompt = codex_prompt_log.read_text(encoding="utf-8")
            self.assertIn("Claude Code, Agentic RAG, MCP", prompt)

            reviewed_txt = (out_dir / "talk.reviewed.txt").read_text(encoding="utf-8")
            self.assertIn("今天用Claude做演示。", reviewed_txt)
            self.assertNotIn("克劳德", reviewed_txt)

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
                "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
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
                (out_dir / "shared.txt").read_text(encoding="utf-8").strip(),
                dictation_output,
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
            self.assertIn("今天用Claude", (out_dir / "clip.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
