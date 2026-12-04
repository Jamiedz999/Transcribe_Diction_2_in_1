"""Tests for dictation settings persistence and LLM post-correction pipeline."""
from __future__ import annotations

import io
import json
import logging
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
import urllib.error

from core.llm_proofread import LLMConfig, OpenAICompatibleClient
from dictation.postprocess import (
    DEFAULT_DICTATION_TIMEOUT,
    DEFAULT_SETTINGS,
    load_settings,
    postprocess_utterance,
    save_settings,
    toggle_setting,
)


class TestDictationSettings(unittest.TestCase):
    def test_llm_polish_defaults_off_persists_across_restarts_and_preserves_legacy_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings_file = Path(tmp) / "settings.json"

            # Missing file falls back to safe offline defaults.
            initial = load_settings(settings_file)
            self.assertEqual(initial, {"echo_cancel": False, "llm_polish": False})
            self.assertFalse(DEFAULT_SETTINGS["llm_polish"])

            # Existing legacy settings file with only echo_cancel remains compatible.
            settings_file.write_text(json.dumps({"echo_cancel": True}), encoding="utf-8")
            legacy = load_settings(settings_file)
            self.assertEqual(legacy, {"echo_cancel": True, "llm_polish": False})

            # Toggling llm_polish persists to disk and survives reload.
            new_state = toggle_setting(settings_file, legacy, "llm_polish")
            self.assertTrue(new_state)
            self.assertEqual(load_settings(settings_file), {"echo_cancel": True, "llm_polish": True})

            # Toggling off again returns to purely offline mode.
            self.assertFalse(toggle_setting(settings_file, legacy, "llm_polish"))
            self.assertEqual(load_settings(settings_file), {"echo_cancel": True, "llm_polish": False})

    def test_corrupt_or_non_dict_settings_file_falls_back_to_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings_file = Path(tmp) / "settings.json"
            for bad in ("{not valid json", "[]", '"hello"'):
                settings_file.write_text(bad, encoding="utf-8")
                self.assertEqual(load_settings(settings_file), {"echo_cancel": False, "llm_polish": False})

            nested = Path(tmp) / "sub" / "settings.json"
            save_settings(nested, {"echo_cancel": False, "llm_polish": True})
            self.assertEqual(load_settings(nested), {"echo_cancel": False, "llm_polish": True})


class TestDictationPostprocessPipeline(unittest.TestCase):
    def test_offline_mode_skips_llm_and_enabled_mode_uses_hotwords_app_context_and_fast_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "llm.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "base_url": "https://api.example.com/v1",
                        "api_key": "secret-key",
                        "model": "gemini-2.5-flash-lite",
                        "timeout": 60,
                    }
                ),
                encoding="utf-8",
            )

            recorded: list[tuple[LLMConfig, dict[str, object]]] = []

            def make_client(cfg: LLMConfig) -> OpenAICompatibleClient:
                def fake_post(
                    _url: str,
                    _headers: dict[str, str],
                    body: dict[str, object],
                    _timeout: float,
                ) -> dict[str, object]:
                    recorded.append((cfg, body))
                    return {
                        "choices": [
                            {
                                "message": {
                                    "content": '{"text": "帮我用 Claude 看一下 git rebase 报错"}'
                                }
                            }
                        ]
                    }

                return OpenAICompatibleClient(cfg, http_post=fake_post)

            # 1. Disabled mode: stays purely offline, only local cleanup + replacements run.
            offline = postprocess_utterance(
                "嗯，帮我用克劳德看一下给特瑞贝斯报错",
                hotwords=["Claude", "git rebase"],
                replacements=[("克劳德", "Claude")],
                llm_enabled=False,
                app_name="Ghostty",
                config_path=cfg_file,
                env={},
                client_factory=make_client,
            )
            self.assertEqual(offline.raw_text, "嗯，帮我用克劳德看一下给特瑞贝斯报错")
            self.assertEqual(offline.cleaned_text, "帮我用Claude看一下给特瑞贝斯报错")
            self.assertEqual(offline.final_text, "帮我用Claude看一下给特瑞贝斯报错")
            self.assertFalse(offline.used_llm)
            self.assertEqual(offline.skipped_reason, "disabled")
            self.assertEqual(recorded, [])

            # 2. Enabled mode: sends cleaned text with hotwords + app name + fast dictation timeout,
            #    and logs raw ASR separately from LLM-corrected output.
            test_logger = logging.getLogger("test.dictation.postprocess.slice1")
            with self.assertLogs(test_logger, level="INFO") as cm:
                online = postprocess_utterance(
                    "嗯，帮我帮我用克劳德看一下给特瑞贝斯报错",
                    hotwords=["Claude", "git rebase"],
                    replacements=[],
                    llm_enabled=True,
                    app_name="Ghostty",
                    config_path=cfg_file,
                    env={},
                    client_factory=make_client,
                    logger=test_logger,
                )

            self.assertTrue(online.used_llm)
            self.assertIsNone(online.fallback_reason)
            self.assertEqual(online.raw_text, "嗯，帮我帮我用克劳德看一下给特瑞贝斯报错")
            self.assertEqual(online.cleaned_text, "帮我帮我用克劳德看一下给特瑞贝斯报错")
            self.assertEqual(online.final_text, "帮我用 Claude 看一下 git rebase 报错")
            self.assertEqual(len(recorded), 1)
            used_cfg, req_body = recorded[0]
            self.assertEqual(used_cfg.timeout, DEFAULT_DICTATION_TIMEOUT)
            user_prompt = str(req_body["messages"][1]["content"])
            self.assertIn("Ghostty", user_prompt)
            self.assertIn("Claude, git rebase", user_prompt)

            logs = "\n".join(cm.output)
            self.assertIn("原始识别", logs)
            self.assertIn("嗯，帮我帮我用克劳德看一下给特瑞贝斯报错", logs)
            self.assertIn("大模型校对", logs)
            self.assertIn("帮我用 Claude 看一下 git rebase 报错", logs)

    def test_short_utterances_and_empty_clean_text_bypass_llm_without_network_or_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_cfg = Path(tmp) / "missing_llm.json"
            called = False

            def fail_if_called(cfg: LLMConfig) -> OpenAICompatibleClient:
                nonlocal called
                called = True
                return OpenAICompatibleClient(cfg)

            for raw, expected_cleaned in (
                ("好的。", "好的。"),
                ("嗯，收到！", "收到！"),
                ("OK!", "OK!"),
            ):
                res = postprocess_utterance(
                    raw,
                    llm_enabled=True,
                    config_path=missing_cfg,
                    env={},
                    client_factory=fail_if_called,
                )
                self.assertEqual(res.final_text, expected_cleaned)
                self.assertFalse(res.used_llm)
                self.assertEqual(res.skipped_reason, "too_short")
                self.assertIsNone(res.fallback_reason)

            # Pure fillers clean to empty and also bypass LLM.
            empty_res = postprocess_utterance(
                "嗯，呃",
                llm_enabled=True,
                config_path=missing_cfg,
                env={},
                client_factory=fail_if_called,
            )
            self.assertEqual(empty_res.final_text, "")
            self.assertFalse(empty_res.used_llm)
            self.assertEqual(empty_res.skipped_reason, "empty")
            self.assertFalse(called)

    def test_falls_back_immediately_on_missing_credentials_timeout_network_http_and_bad_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_cfg = Path(tmp) / "missing_llm.json"
            raw = "嗯，帮我把克劳德这个脚本跑一下"
            expected_cleaned = "帮我把Claude这个脚本跑一下"

            # 1. Missing credentials
            res_missing = postprocess_utterance(
                raw,
                replacements=[("克劳德", "Claude")],
                llm_enabled=True,
                app_name="Terminal",
                config_path=missing_cfg,
                env={},
            )
            self.assertEqual(res_missing.final_text, expected_cleaned)
            self.assertFalse(res_missing.used_llm)
            self.assertTrue(res_missing.fallback_reason)

            # Write valid config for network/API failure cases
            cfg_file = Path(tmp) / "llm.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "base_url": "https://api.example.com/v1",
                        "api_key": "k",
                        "model": "m",
                        "dictation_timeout": 3.5,
                    }
                ),
                encoding="utf-8",
            )

            failure_cases = [
                ("timeout", lambda _u, _h, _b, _t: (_ for _ in ()).throw(socket.timeout("timed out"))),
                ("network", lambda _u, _h, _b, _t: (_ for _ in ()).throw(urllib.error.URLError("offline"))),
                (
                    "http_500",
                    lambda u, _h, _b, _t: (_ for _ in ()).throw(
                        urllib.error.HTTPError(u, 500, "Server Error", {}, io.BytesIO(b"boom"))
                    ),
                ),
                ("bad_json", lambda _u, _h, _b, _t: {"choices": [{"message": {"content": "{bad"}}]}),
            ]

            for label, post_fn in failure_cases:
                with self.subTest(case=label):
                    seen_timeouts: list[float] = []

                    def make_failing_client(
                        cfg: LLMConfig,
                        fn=post_fn,
                        timeouts=seen_timeouts,
                    ) -> OpenAICompatibleClient:
                        timeouts.append(cfg.timeout)
                        return OpenAICompatibleClient(cfg, http_post=fn)

                    test_logger = logging.getLogger(f"test.dictation.fallback.{label}")
                    with self.assertLogs(test_logger, level="INFO") as cm:
                        res = postprocess_utterance(
                            raw,
                            replacements=[("克劳德", "Claude")],
                            llm_enabled=True,
                            app_name="Terminal",
                            config_path=cfg_file,
                            env={},
                            client_factory=make_failing_client,
                            logger=test_logger,
                        )
                    self.assertEqual(res.final_text, expected_cleaned)
                    self.assertEqual(res.cleaned_text, expected_cleaned)
                    self.assertFalse(res.used_llm)
                    self.assertTrue(res.fallback_reason)
                    self.assertEqual(seen_timeouts, [3.5])
                    logs = "\n".join(cm.output)
                    self.assertIn("原始识别", logs)
                    self.assertIn("回退", logs)

    def test_env_dictation_timeout_overrides_file_and_standalone_layout_imports_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "llm.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "base_url": "https://api.example.com/v1",
                        "api_key": "k",
                        "model": "m",
                        "timeout": 60,
                        "dictation_timeout": 4.0,
                    }
                ),
                encoding="utf-8",
            )
            seen: list[float] = []

            def make_client(cfg: LLMConfig) -> OpenAICompatibleClient:
                seen.append(cfg.timeout)
                return OpenAICompatibleClient(
                    cfg,
                    http_post=lambda _u, _h, _b, _t: {"choices": [{"message": {"content": '{"text": "已校对的测试句子"}'}}]},
                )

            res = postprocess_utterance(
                "原始的长测试句子在这里",
                llm_enabled=True,
                config_path=cfg_file,
                env={"LLM_DICTATION_TIMEOUT": "2.5"},
                client_factory=make_client,
            )
            self.assertTrue(res.used_llm)
            self.assertEqual(res.final_text, "已校对的测试句子")
            self.assertEqual(seen, [2.5])

            # Stricter general timeout (< 5s) must be respected instead of lengthened to 5s.
            strict_cfg = Path(tmp) / "strict_llm.json"
            strict_cfg.write_text(
                json.dumps(
                    {
                        "base_url": "https://api.example.com/v1",
                        "api_key": "k",
                        "model": "m",
                        "timeout": 2.0,
                    }
                ),
                encoding="utf-8",
            )
            seen.clear()
            strict_res = postprocess_utterance(
                "原始的长测试句子在这里",
                llm_enabled=True,
                config_path=strict_cfg,
                env={},
                client_factory=make_client,
            )
            self.assertTrue(strict_res.used_llm)
            self.assertEqual(seen, [2.0])

            # Simulate standalone flat install layout in ~/.local/share/qwen-dictation
            repo_root = Path(__file__).resolve().parent.parent
            install_dir = Path(tmp) / "installed_dictation"
            install_dir.mkdir()
            for src in (
                repo_root / "dictation" / "postprocess.py",
                repo_root / "core" / "textproc.py",
                repo_root / "core" / "llm_proofread.py",
            ):
                shutil.copy2(src, install_dir / src.name)

            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import postprocess; "
                        "r = postprocess.postprocess_utterance('嗯，你好世界', llm_enabled=False); "
                        "assert r.final_text == '你好世界', r"
                    ),
                ],
                cwd=str(install_dir),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
