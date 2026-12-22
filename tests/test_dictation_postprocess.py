"""Tests for dictation settings persistence and LLM post-correction pipeline."""
from __future__ import annotations

import http.server
import importlib.util
import io
import json
import logging
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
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

_HAS_PYPINYIN = importlib.util.find_spec("pypinyin") is not None


class TestDictationSettings(unittest.TestCase):
    def test_llm_polish_defaults_off_persists_across_restarts_and_preserves_legacy_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings_file = Path(tmp) / "settings.json"

            # Missing file falls back to safe offline defaults (whole-utterance mode,
            # auto_mute_output enabled, and screen_ocr enabled by default).
            initial = load_settings(settings_file)
            self.assertEqual(
                initial,
                {
                    "echo_cancel": False,
                    "auto_mute_output": True,
                    "llm_polish": False,
                    "streaming_dictation": False,
                    "screen_ocr": True,
                },
            )
            self.assertFalse(DEFAULT_SETTINGS["llm_polish"])
            self.assertFalse(DEFAULT_SETTINGS["streaming_dictation"])
            self.assertTrue(DEFAULT_SETTINGS["auto_mute_output"])
            self.assertTrue(DEFAULT_SETTINGS["screen_ocr"])

            # Existing legacy settings file with only echo_cancel=True keeps echo_cancel
            # and disables auto_mute_output deterministically so existing users aren't unexpectedly muted.
            settings_file.write_text(json.dumps({"echo_cancel": True}), encoding="utf-8")
            legacy = load_settings(settings_file)
            self.assertEqual(
                legacy,
                {
                    "echo_cancel": True,
                    "auto_mute_output": False,
                    "llm_polish": False,
                    "streaming_dictation": False,
                    "screen_ocr": True,
                },
            )

            # Toggling llm_polish persists to disk and survives reload.
            new_state = toggle_setting(settings_file, legacy, "llm_polish")
            self.assertTrue(new_state)
            self.assertEqual(
                load_settings(settings_file),
                {
                    "echo_cancel": True,
                    "auto_mute_output": False,
                    "llm_polish": True,
                    "streaming_dictation": False,
                    "screen_ocr": True,
                },
            )

            # Toggling streaming_dictation on persists across restarts when user opts in.
            self.assertTrue(toggle_setting(settings_file, legacy, "streaming_dictation"))
            self.assertEqual(
                load_settings(settings_file),
                {
                    "echo_cancel": True,
                    "auto_mute_output": False,
                    "llm_polish": True,
                    "streaming_dictation": True,
                    "screen_ocr": True,
                },
            )

            # Toggling llm_polish off again returns to purely offline mode while keeping streaming_dictation on.
            self.assertFalse(toggle_setting(settings_file, legacy, "llm_polish"))
            self.assertEqual(
                load_settings(settings_file),
                {
                    "echo_cancel": True,
                    "auto_mute_output": False,
                    "llm_polish": False,
                    "streaming_dictation": True,
                    "screen_ocr": True,
                },
            )

            # Toggling screen_ocr off and back on persists across restarts.
            self.assertFalse(toggle_setting(settings_file, legacy, "screen_ocr"))
            self.assertFalse(load_settings(settings_file)["screen_ocr"])
            self.assertTrue(toggle_setting(settings_file, legacy, "screen_ocr"))
            self.assertTrue(load_settings(settings_file)["screen_ocr"])

    def test_auto_mute_output_defaults_on_and_enforces_mutual_exclusion_with_echo_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings_file = Path(tmp) / "settings.json"

            # 1. Fresh install defaults: auto_mute_output=True, echo_cancel=False.
            settings = load_settings(settings_file)
            self.assertTrue(settings["auto_mute_output"])
            self.assertFalse(settings["echo_cancel"])

            # 2. Turning echo_cancel ON automatically turns auto_mute_output OFF and persists atomically.
            self.assertTrue(toggle_setting(settings_file, settings, "echo_cancel"))
            self.assertTrue(settings["echo_cancel"])
            self.assertFalse(settings["auto_mute_output"])
            reloaded = load_settings(settings_file)
            self.assertTrue(reloaded["echo_cancel"])
            self.assertFalse(reloaded["auto_mute_output"])

            # 3. Turning auto_mute_output ON automatically turns echo_cancel OFF and persists atomically.
            self.assertTrue(toggle_setting(settings_file, settings, "auto_mute_output"))
            self.assertTrue(settings["auto_mute_output"])
            self.assertFalse(settings["echo_cancel"])
            reloaded = load_settings(settings_file)
            self.assertTrue(reloaded["auto_mute_output"])
            self.assertFalse(reloaded["echo_cancel"])

            # 4. Turning auto_mute_output OFF leaves BOTH off and persists across restarts.
            self.assertFalse(toggle_setting(settings_file, settings, "auto_mute_output"))
            self.assertFalse(settings["auto_mute_output"])
            self.assertFalse(settings["echo_cancel"])
            reloaded = load_settings(settings_file)
            self.assertFalse(reloaded["auto_mute_output"])
            self.assertFalse(reloaded["echo_cancel"])

            # 5. Hand-edited settings file with BOTH True resolves deterministically to echo_cancel=True, auto_mute_output=False.
            settings_file.write_text(
                json.dumps({"echo_cancel": True, "auto_mute_output": True}),
                encoding="utf-8",
            )
            resolved = load_settings(settings_file)
            self.assertTrue(resolved["echo_cancel"])
            self.assertFalse(resolved["auto_mute_output"])

            # 6. Legacy file with echo_cancel=False (no auto_mute_output key) enables default auto_mute_output=True.
            settings_file.write_text(json.dumps({"echo_cancel": False}), encoding="utf-8")
            legacy_off = load_settings(settings_file)
            self.assertFalse(legacy_off["echo_cancel"])
            self.assertTrue(legacy_off["auto_mute_output"])

    def test_corrupt_or_non_dict_settings_file_falls_back_to_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings_file = Path(tmp) / "settings.json"
            for bad in ("{not valid json", "[]", '"hello"'):
                settings_file.write_text(bad, encoding="utf-8")
                self.assertEqual(
                    load_settings(settings_file),
                    {
                        "echo_cancel": False,
                        "auto_mute_output": True,
                        "llm_polish": False,
                        "streaming_dictation": False,
                        "screen_ocr": True,
                    },
                )

            nested = Path(tmp) / "sub" / "settings.json"
            save_settings(
                nested,
                {
                    "echo_cancel": False,
                    "auto_mute_output": False,
                    "llm_polish": True,
                    "streaming_dictation": False,
                    "screen_ocr": True,
                },
            )
            self.assertEqual(
                load_settings(nested),
                {
                    "echo_cancel": False,
                    "auto_mute_output": False,
                    "llm_polish": True,
                    "streaming_dictation": False,
                    "screen_ocr": True,
                },
            )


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

    def test_short_utterance_with_self_correction_cue_bypasses_min_char_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "llm.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "base_url": "https://api.example.com/v1",
                        "api_key": "sk-short-repair",
                        "model": "gemini-2.5-flash-lite",
                    }
                ),
                encoding="utf-8",
            )
            calls: list[str] = []

            def make_client(cfg: LLMConfig) -> OpenAICompatibleClient:
                def fake_post(_url, _headers, body, _timeout):
                    user_msg = str(body["messages"][1]["content"])
                    calls.append(user_msg)
                    if "周三，不，周四" in user_msg:
                        return {"choices": [{"message": {"content": '{"text": "周四"}'}}]}
                    if "A，不对，B" in user_msg:
                        return {"choices": [{"message": {"content": '{"text": "B"}'}}]}
                    return {"choices": [{"message": {"content": '{"text": "4pm"}'}}]}

                return OpenAICompatibleClient(cfg, http_post=fake_post)

            for raw, expected in (
                ("周三，不，周四", "周四"),
                ("A，不对，B", "B"),
                ("3点改4点", "4pm"),
                ("3点，no，4点", "4pm"),
                ("3pm, no, 4pm", "4pm"),
            ):
                res = postprocess_utterance(
                    raw,
                    llm_enabled=True,
                    config_path=cfg_path,
                    env={},
                    client_factory=make_client,
                )
                self.assertTrue(res.used_llm, f"Expected LLM to run for {raw!r}")
                self.assertEqual(res.final_text, expected)
                self.assertIsNone(res.skipped_reason)

            self.assertEqual(len(calls), 5)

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
                        "assert r.final_text == '你好世界', r; "
                        "r2 = postprocess.postprocess_utterance('嗯，一百五十二', llm_enabled=False); "
                        "assert r2.final_text == '152', r2"
                    ),
                ],
                cwd=str(install_dir),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)


class TestDictationDeliveryFallback(unittest.TestCase):
    def test_missing_post_event_permission_keeps_text_on_clipboard_without_pasting(self) -> None:
        from dictation.postprocess import deliver_text

        pasted: list[str] = []
        copied: list[str] = []
        test_logger = logging.getLogger("test-dictation-delivery-perm")

        with self.assertLogs(test_logger, level="INFO") as cm:
            res = deliver_text(
                "我发现没有用。",
                detect_target=lambda: (True, "com.mitchellh.ghostty（终端）"),
                can_post_event=lambda: False,
                paste_fn=pasted.append,
                copy_fn=copied.append,
                logger=test_logger,
            )

        self.assertEqual(res.method, "copied")
        self.assertEqual(res.reason, "no_post_event_permission")
        self.assertEqual(pasted, [])
        self.assertEqual(copied, ["我发现没有用。"])
        self.assertIn("辅助功能", res.flash_text or "")
        self.assertIn("辅助功能", "\n".join(cm.output))

    def test_paste_exception_falls_back_to_clipboard(self) -> None:
        from dictation.postprocess import deliver_text

        copied: list[str] = []
        test_logger = logging.getLogger("test-dictation-delivery-err")

        def broken_paste(_text: str) -> None:
            raise RuntimeError("CGEventPost failed")

        with self.assertLogs(test_logger, level="INFO"):
            res = deliver_text(
                "测试回退到剪贴板",
                detect_target=lambda: (True, "com.apple.TextEdit：AXTextArea/None"),
                can_post_event=lambda: True,
                paste_fn=broken_paste,
                copy_fn=copied.append,
                logger=test_logger,
            )

        self.assertEqual(res.method, "copied")
        self.assertEqual(res.reason, "paste_error")
        self.assertEqual(copied, ["测试回退到剪贴板"])

    def test_normal_target_with_permission_pastes_and_non_input_copies(self) -> None:
        from dictation.postprocess import deliver_text

        pasted: list[str] = []
        copied: list[str] = []
        test_logger = logging.getLogger("test-dictation-delivery-ok")

        res_paste = deliver_text(
            "正常粘贴",
            detect_target=lambda: (True, "com.mitchellh.ghostty（终端）"),
            can_post_event=lambda: True,
            paste_fn=pasted.append,
            copy_fn=copied.append,
            logger=test_logger,
        )
        self.assertEqual(res_paste.method, "pasted")
        self.assertEqual(pasted, ["正常粘贴"])
        self.assertEqual(copied, [])

        res_copy = deliver_text(
            "无输入框复制",
            detect_target=lambda: (False, "com.apple.finder：AXGroup/None（不是输入框）"),
            can_post_event=lambda: True,
            paste_fn=pasted.append,
            copy_fn=copied.append,
            logger=test_logger,
        )
        self.assertEqual(res_copy.method, "copied")
        self.assertEqual(res_copy.reason, "no_input_target")
        self.assertEqual(pasted, ["正常粘贴"])
        self.assertEqual(copied, ["无输入框复制"])


class TestInstallScriptPreservesAppBundle(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "darwin" and shutil.which("clang") and shutil.which("codesign"), "macOS toolchain required")
    def test_install_app_bundle_skips_rebuild_when_launcher_and_plist_unchanged(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        install_sh = (repo_root / "install.sh").read_text(encoding="utf-8")

        def extract_func(name: str) -> str:
            marker = f"{name}() {{"
            self.assertIn(marker, install_sh, f"install.sh must define {name}()")
            start = install_sh.index(marker)
            end = install_sh.index("\n}\n", start) + 3
            return install_sh[start:end]

        funcs = "\n".join(extract_func(n) for n in ("require_cmd", "copy_file", "install_app_bundle"))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_repo = tmp_path / "repo"
            (fake_repo / "dictation" / "macos").mkdir(parents=True)
            shutil.copy2(repo_root / "dictation" / "macos" / "launcher.c", fake_repo / "dictation" / "macos" / "launcher.c")
            shutil.copy2(repo_root / "dictation" / "macos" / "Info.plist", fake_repo / "dictation" / "macos" / "Info.plist")

            dictation_dir = tmp_path / "share"
            (dictation_dir / "build").mkdir(parents=True)
            app_dir = tmp_path / "Applications" / "QwenDictation.app"

            def run_bundle() -> subprocess.CompletedProcess[str]:
                script = (
                    "set -euo pipefail\n"
                    f"REPO_DIR={str(fake_repo)!r}\n"
                    f"DICTATION_DIR={str(dictation_dir)!r}\n"
                    f"APP_DIR={str(app_dir)!r}\n"
                    f"{funcs}\n"
                    "install_app_bundle\n"
                )
                return subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)

            first = run_bundle()
            self.assertEqual(first.returncode, 0, msg=first.stderr)
            bin_path = app_dir / "Contents" / "MacOS" / "QwenDictation"
            self.assertTrue(bin_path.is_file())
            st1 = bin_path.stat()

            # Second run with identical launcher.c and Info.plist must NOT rebuild/re-sign.
            second = run_bundle()
            self.assertEqual(second.returncode, 0, msg=second.stderr)
            st2 = bin_path.stat()
            self.assertEqual(st1.st_ino, st2.st_ino)
            self.assertEqual(st1.st_mtime_ns, st2.st_mtime_ns)
            self.assertIn("保留已有", second.stdout)

            # Changing Info.plist must trigger a rebuild.
            plist = fake_repo / "dictation" / "macos" / "Info.plist"
            plist.write_text(plist.read_text(encoding="utf-8") + "\n<!-- changed -->\n", encoding="utf-8")
            third = run_bundle()
            self.assertEqual(third.returncode, 0, msg=third.stderr)
            self.assertIn("语音输入 App 已安装到", third.stdout)


class TestLLMConfigTemplateAndReasoningEffort(unittest.TestCase):
    def test_ensure_llm_config_file_creates_private_template_and_preserves_existing(self) -> None:
        import os
        import stat
        from dictation.postprocess import ensure_llm_config_file

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "nested" / "llm.json"
            created = ensure_llm_config_file(cfg_path)
            self.assertEqual(created, cfg_path)
            self.assertTrue(cfg_path.is_file())
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(cfg_path.stat().st_mode), 0o600)
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertIn("active", data)
            self.assertIn("profiles", data)
            active_profile = data["profiles"][data["active"]]
            self.assertIn("base_url", active_profile)
            self.assertIn("api_key", active_profile)
            self.assertIn("model", active_profile)

            # Must not overwrite an existing user config file.
            cfg_path.write_text('{"api_key": "custom-secret"}\n', encoding="utf-8")
            ensure_llm_config_file(cfg_path)
            self.assertEqual(json.loads(cfg_path.read_text(encoding="utf-8")), {"api_key": "custom-secret"})

    def test_reasoning_effort_is_optional_and_forwarded_only_when_configured(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "llm.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "base_url": "https://api.cerebras.ai/v1",
                        "api_key": "csk-test",
                        "model": "qwen-3.8-27b",
                        "reasoning_effort": "none",
                        "timeout": 60,
                    }
                ),
                encoding="utf-8",
            )
            seen_bodies: list[dict[str, object]] = []

            def make_client(cfg: LLMConfig) -> OpenAICompatibleClient:
                def fake_post(
                    _u: str,
                    _h: dict[str, str],
                    body: dict[str, object],
                    _t: float,
                ) -> dict[str, object]:
                    seen_bodies.append(dict(body))
                    return {"choices": [{"message": {"content": '{"text": "测试校对结果输出"}'}}]}

                return OpenAICompatibleClient(cfg, http_post=fake_post)

            res = postprocess_utterance(
                "原始的长测试句子在这里",
                llm_enabled=True,
                config_path=cfg_file,
                env={},
                client_factory=make_client,
            )
            self.assertTrue(res.used_llm)
            self.assertEqual(seen_bodies[-1].get("reasoning_effort"), "none")

            # Env var overrides file value.
            postprocess_utterance(
                "原始的长测试句子在这里",
                llm_enabled=True,
                config_path=cfg_file,
                env={"LLM_REASONING_EFFORT": "low"},
                client_factory=make_client,
            )
            self.assertEqual(seen_bodies[-1].get("reasoning_effort"), "low")

            # Omitted from payload when neither file nor env sets reasoning_effort.
            cfg_file.write_text(
                json.dumps(
                    {
                        "base_url": "https://api.example.com/v1",
                        "api_key": "k",
                        "model": "m",
                    }
                ),
                encoding="utf-8",
            )
            postprocess_utterance(
                "原始的长测试句子在这里",
                llm_enabled=True,
                config_path=cfg_file,
                env={},
                client_factory=make_client,
            )
            self.assertNotIn("reasoning_effort", seen_bodies[-1])


class TestDictationProfileSwitchingAndMenu(unittest.TestCase):
    def tearDown(self) -> None:
        from dictation.postprocess import close_dictation_llm_client

        close_dictation_llm_client()

    def test_profile_switch_takes_effect_on_next_utterance_and_invalid_active_falls_back(self) -> None:
        from dictation.postprocess import set_active_llm_profile

        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "llm.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "active": "gemini",
                        "timeout": 60,
                        "dictation_timeout": 4.5,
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
                                "dictation_timeout": 2.0,
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            seen_cfgs: list[LLMConfig] = []

            def make_client(cfg: LLMConfig) -> OpenAICompatibleClient:
                seen_cfgs.append(cfg)
                return OpenAICompatibleClient(
                    cfg,
                    http_post=lambda _u, _h, _b, _t: {
                        "choices": [{"message": {"content": json.dumps({"text": f"by:{cfg.model}"})}}]
                    },
                )

            # Utterance 1 uses active profile "gemini".
            r1 = postprocess_utterance(
                "第一条需要校对的长语音句子",
                llm_enabled=True,
                config_path=cfg_file,
                env={},
                client_factory=make_client,
            )
            self.assertTrue(r1.used_llm)
            self.assertEqual(r1.final_text, "by:gemini-2.5-flash-lite")
            self.assertEqual(seen_cfgs[-1].timeout, 4.5)
            self.assertEqual(seen_cfgs[-1].profile, "gemini")

            # Switch active profile on disk; next utterance immediately picks up "cerebras".
            set_active_llm_profile("cerebras", config_path=cfg_file)
            r2 = postprocess_utterance(
                "第二条需要校对的长语音句子",
                llm_enabled=True,
                config_path=cfg_file,
                env={},
                client_factory=make_client,
            )
            self.assertTrue(r2.used_llm)
            self.assertEqual(r2.final_text, "by:qwen-3-235b")
            self.assertEqual(seen_cfgs[-1].timeout, 2.0)
            self.assertEqual(seen_cfgs[-1].reasoning_effort, "none")
            self.assertEqual(seen_cfgs[-1].profile, "cerebras")

            # Invalid active profile falls back cleanly to locally cleaned text.
            raw = json.loads(cfg_file.read_text(encoding="utf-8"))
            raw["active"] = "removed-model"
            cfg_file.write_text(json.dumps(raw), encoding="utf-8")
            r3 = postprocess_utterance(
                "嗯，第三条需要校对的长语音句子",
                llm_enabled=True,
                config_path=cfg_file,
                env={},
                client_factory=make_client,
            )
            self.assertFalse(r3.used_llm)
            self.assertEqual(r3.final_text, "第3条需要校对的长语音句子")
            self.assertIn("removed-model", r3.fallback_reason or "")

    def test_build_profile_menu_entries_covers_all_config_states_and_standalone_imports(self) -> None:
        from dictation.postprocess import ProfileMenuEntry, build_profile_menu_entries

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Missing file
            title_missing, entries_missing = build_profile_menu_entries(Path(tmp) / "missing.json")
            self.assertEqual(title_missing, "切换校对模型")
            self.assertEqual(len(entries_missing), 1)
            self.assertFalse(entries_missing[0].enabled)
            self.assertIsNone(entries_missing[0].profile_name)

            # 2. Legacy flat config
            flat = Path(tmp) / "flat.json"
            flat.write_text(
                json.dumps({"base_url": "https://a/v1", "api_key": "k", "model": "gemini-2.5-flash-lite"}),
                encoding="utf-8",
            )
            title_flat, entries_flat = build_profile_menu_entries(flat)
            self.assertIn("gemini-2.5-flash-lite", title_flat)
            self.assertTrue(all(not e.enabled and e.profile_name is None for e in entries_flat))
            self.assertTrue(any("profiles" in e.title for e in entries_flat))

            # 3. Multi-profile with valid active (marks active with checked=True and flags missing key)
            multi = Path(tmp) / "multi.json"
            multi.write_text(
                json.dumps(
                    {
                        "active": "cerebras",
                        "profiles": {
                            "gemini": {"base_url": "https://a/v1", "api_key": "", "model": "gemini-2.5-flash-lite"},
                            "cerebras": {"base_url": "https://b/v1", "api_key": "csk-1", "model": "qwen-3-235b"},
                        },
                    }
                ),
                encoding="utf-8",
            )
            title_multi, entries_multi = build_profile_menu_entries(multi)
            self.assertIn("cerebras", title_multi)
            self.assertEqual(len(entries_multi), 2)
            self.assertIsInstance(entries_multi[0], ProfileMenuEntry)
            self.assertEqual(entries_multi[0].profile_name, "gemini")
            self.assertFalse(entries_multi[0].checked)
            self.assertTrue(entries_multi[0].enabled)
            self.assertIn("未填密钥", entries_multi[0].title)
            self.assertEqual(entries_multi[1].profile_name, "cerebras")
            self.assertTrue(entries_multi[1].checked)
            self.assertTrue(entries_multi[1].enabled)

            # 4. Multi-profile with invalid active shows warning + selectable profiles
            bad_active = Path(tmp) / "bad_active.json"
            bad_active.write_text(
                json.dumps(
                    {
                        "active": "ghost",
                        "profiles": {
                            "gemini": {"base_url": "https://a/v1", "api_key": "k1", "model": "m1"},
                        },
                    }
                ),
                encoding="utf-8",
            )
            title_bad, entries_bad = build_profile_menu_entries(bad_active)
            self.assertIn("无效", title_bad)
            self.assertFalse(entries_bad[0].enabled)
            self.assertIn("ghost", entries_bad[0].title)
            self.assertEqual(entries_bad[1].profile_name, "gemini")
            self.assertTrue(entries_bad[1].enabled)
            self.assertFalse(entries_bad[1].checked)

            # 5. Corrupt JSON produces disabled error entry without raising
            corrupt = Path(tmp) / "corrupt.json"
            corrupt.write_text("{broken", encoding="utf-8")
            _, entries_corrupt = build_profile_menu_entries(corrupt)
            self.assertEqual(len(entries_corrupt), 1)
            self.assertFalse(entries_corrupt[0].enabled)

            # 6. Standalone flat install layout exports profile helpers cleanly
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
                        "from pathlib import Path; import postprocess; "
                        f"t, es = postprocess.build_profile_menu_entries(Path({str(multi)!r})); "
                        "assert 'cerebras' in t and len(es) == 2; "
                        f"info = postprocess.set_active_llm_profile('gemini', Path({str(multi)!r})); "
                        "assert info.name == 'gemini'"
                    ),
                ],
                cwd=str(install_dir),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)


class TestDictationLLMConnectionReuse(unittest.TestCase):
    def tearDown(self) -> None:
        from dictation.postprocess import close_dictation_llm_client

        close_dictation_llm_client()

    def test_reuses_client_and_tcp_connection_across_utterances_resets_on_config_change_and_closes(self) -> None:
        from dictation.postprocess import close_dictation_llm_client

        accepted_conns = 0
        request_count = 0
        lock = threading.Lock()
        active_sockets: list[socket.socket] = []

        class _Server(http.server.ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

            def get_request(self):
                nonlocal accepted_conns
                sock, addr = super().get_request()
                with lock:
                    accepted_conns += 1
                    active_sockets.append(sock)
                return sock, addr

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                nonlocal request_count
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                with lock:
                    request_count += 1
                    idx = request_count
                body = json.dumps(
                    {"choices": [{"message": {"content": json.dumps({"text": f"校对结果{idx}"}, ensure_ascii=False)}}]},
                    ensure_ascii=False,
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

        server = _Server(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg_file = Path(tmp) / "llm.json"
                base_url = f"http://127.0.0.1:{server.server_port}/v1"
                cfg_file.write_text(
                    json.dumps(
                        {
                            "base_url": base_url,
                            "api_key": "k1",
                            "model": "model-a",
                            "dictation_timeout": 5.0,
                        }
                    ),
                    encoding="utf-8",
                )

                # Two consecutive dictation utterances with unchanged config reuse 1 TCP connection.
                res1 = postprocess_utterance(
                    "第一句需要大模型校对的长语音",
                    llm_enabled=True,
                    config_path=cfg_file,
                    env={},
                )
                res2 = postprocess_utterance(
                    "第二句需要大模型校对的长语音",
                    llm_enabled=True,
                    config_path=cfg_file,
                    env={},
                )
                self.assertEqual(res1.final_text, "校对结果1")
                self.assertEqual(res2.final_text, "校对结果2")
                self.assertEqual(request_count, 2)
                self.assertEqual(accepted_conns, 1)

                # Changing config (e.g., switching model) closes old client and opens a fresh connection.
                cfg_file.write_text(
                    json.dumps(
                        {
                            "base_url": base_url,
                            "api_key": "k1",
                            "model": "model-b",
                            "dictation_timeout": 5.0,
                        }
                    ),
                    encoding="utf-8",
                )
                res3 = postprocess_utterance(
                    "第三句切换模型后的长语音测试",
                    llm_enabled=True,
                    config_path=cfg_file,
                    env={},
                )
                self.assertEqual(res3.final_text, "校对结果3")
                self.assertEqual(accepted_conns, 2)

                # Explicit shutdown cleanup closes cached connection so next call opens a new one.
                close_dictation_llm_client()
                res4 = postprocess_utterance(
                    "第四句关闭清理后的长语音测试",
                    llm_enabled=True,
                    config_path=cfg_file,
                    env={},
                )
                self.assertEqual(res4.final_text, "校对结果4")
                self.assertEqual(accepted_conns, 3)
        finally:
            close_dictation_llm_client()
            for sock in active_sockets:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    sock.close()
                except OSError:
                    pass
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_client_factory_cache_closes_replaced_and_shutdown_clients(self) -> None:
        from dictation.postprocess import close_dictation_llm_client

        created_clients: list[object] = []
        closed_clients: list[object] = []

        class _TrackingClient(OpenAICompatibleClient):
            def close(self) -> None:
                closed_clients.append(self)
                super().close()

        def factory(cfg: LLMConfig) -> OpenAICompatibleClient:
            client = _TrackingClient(
                cfg,
                http_post=lambda _u, _h, _b, _t: {"choices": [{"message": {"content": '{"text": "跟踪校对结果"}'}}]},
            )
            created_clients.append(client)
            return client

        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "llm.json"
            cfg_file.write_text(
                json.dumps({"base_url": "https://api.example.com/v1", "api_key": "k", "model": "m1"}),
                encoding="utf-8",
            )
            postprocess_utterance(
                "第一句需要跟踪客户端复用的语音",
                llm_enabled=True,
                config_path=cfg_file,
                env={},
                client_factory=factory,
            )
            postprocess_utterance(
                "第二句需要跟踪客户端复用的语音",
                llm_enabled=True,
                config_path=cfg_file,
                env={},
                client_factory=factory,
            )
            self.assertEqual(len(created_clients), 1)
            self.assertEqual(closed_clients, [])

            # Config change closes the first client and builds a second one.
            cfg_file.write_text(
                json.dumps({"base_url": "https://api.example.com/v1", "api_key": "k", "model": "m2"}),
                encoding="utf-8",
            )
            postprocess_utterance(
                "第三句配置变更后重建客户端语音",
                llm_enabled=True,
                config_path=cfg_file,
                env={},
                client_factory=factory,
            )
            self.assertEqual(len(created_clients), 2)
            self.assertEqual(closed_clients, [created_clients[0]])

            # Shutdown cleanup closes the second client cleanly.
            close_dictation_llm_client()
            self.assertEqual(closed_clients, [created_clients[0], created_clients[1]])

    def test_set_active_llm_profile_immediately_closes_cached_client(self) -> None:
        from dictation.postprocess import set_active_llm_profile

        created_clients: list[object] = []
        closed_clients: list[object] = []

        class _TrackingClient(OpenAICompatibleClient):
            def close(self) -> None:
                closed_clients.append(self)
                super().close()

        def factory(cfg: LLMConfig) -> OpenAICompatibleClient:
            client = _TrackingClient(
                cfg,
                http_post=lambda _u, _h, _b, _t: {
                    "choices": [{"message": {"content": json.dumps({"text": f"by:{cfg.profile}"})}}]
                },
            )
            created_clients.append(client)
            return client

        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "llm.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "active": "gemini",
                        "profiles": {
                            "gemini": {"base_url": "https://a.example/v1", "api_key": "k1", "model": "m1"},
                            "cerebras": {"base_url": "https://b.example/v1", "api_key": "k2", "model": "m2"},
                        },
                    }
                ),
                encoding="utf-8",
            )
            r1 = postprocess_utterance(
                "第一句使用默认方案的长语音测试",
                llm_enabled=True,
                config_path=cfg_file,
                env={},
                client_factory=factory,
            )
            self.assertEqual(r1.final_text, "by:gemini")
            self.assertEqual(len(created_clients), 1)
            self.assertEqual(closed_clients, [])

            # Switching profile immediately invalidates and closes the previous Keep-Alive client.
            set_active_llm_profile("cerebras", config_path=cfg_file)
            self.assertEqual(closed_clients, [created_clients[0]])

            r2 = postprocess_utterance(
                "第二句切换方案后的长语音测试",
                llm_enabled=True,
                config_path=cfg_file,
                env={},
                client_factory=factory,
            )
            self.assertEqual(r2.final_text, "by:cerebras")
            self.assertEqual(len(created_clients), 2)

    def test_invalid_config_edit_closes_previously_cached_client_immediately(self) -> None:
        created_clients: list[object] = []
        closed_clients: list[object] = []

        class _TrackingClient(OpenAICompatibleClient):
            def close(self) -> None:
                closed_clients.append(self)
                super().close()

        def factory(cfg: LLMConfig) -> OpenAICompatibleClient:
            client = _TrackingClient(
                cfg,
                http_post=lambda _u, _h, _b, _t: {"choices": [{"message": {"content": '{"text": "校对成功结果"}'}}]},
            )
            created_clients.append(client)
            return client

        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "llm.json"
            cfg_file.write_text(
                json.dumps({"base_url": "https://api.example.com/v1", "api_key": "k", "model": "m1"}),
                encoding="utf-8",
            )
            r1 = postprocess_utterance(
                "第一句配置正常时的长语音测试",
                llm_enabled=True,
                config_path=cfg_file,
                env={},
                client_factory=factory,
            )
            self.assertTrue(r1.used_llm)
            self.assertEqual(len(created_clients), 1)
            self.assertEqual(closed_clients, [])

            # Externally break llm.json -> next utterance falls back AND immediately closes old client.
            cfg_file.write_text("{broken json", encoding="utf-8")
            r2 = postprocess_utterance(
                "第二句配置损坏后的长语音测试",
                llm_enabled=True,
                config_path=cfg_file,
                env={},
                client_factory=factory,
            )
            self.assertFalse(r2.used_llm)
            self.assertEqual(r2.final_text, "第2句配置损坏后的长语音测试")
            self.assertTrue(r2.fallback_reason)
            self.assertEqual(closed_clients, [created_clients[0]])


class TestDictationChineseNumberNormalization(unittest.TestCase):
    def test_short_utterances_normalize_locally_offline_and_when_llm_skips_short_text(self) -> None:
        cases = [
            ("十五", "15"),
            ("一百五十二", "152"),
            ("嗯，三百二十七。", "327。"),
            ("百分之十五", "15%"),
            ("三点一四", "3.14"),
            ("二零二六年", "2026年"),
            ("第十五", "第15"),
            ("五分钟", "5分钟"),
        ]
        for raw, expected in cases:
            with self.subTest(mode="offline", raw=raw):
                res = postprocess_utterance(raw, llm_enabled=False)
                self.assertEqual(res.cleaned_text, expected)
                self.assertEqual(res.final_text, expected)
                self.assertFalse(res.used_llm)
                self.assertEqual(res.skipped_reason, "disabled")

            with self.subTest(mode="llm_short_skip", raw=raw):
                res = postprocess_utterance(raw, llm_enabled=True)
                self.assertEqual(res.cleaned_text, expected)
                self.assertEqual(res.final_text, expected)
                self.assertFalse(res.used_llm)
                self.assertEqual(res.skipped_reason, "too_short")

    def test_user_replacement_rules_run_after_number_normalization_and_always_win(self) -> None:
        # User can override normalized Arabic digits back to Chinese or custom formatting.
        override_back = postprocess_utterance(
            "嗯，一共十五个",
            replacements=[("15", "十五")],
            llm_enabled=False,
        )
        self.assertEqual(override_back.final_text, "一共十五个")

        custom_format = postprocess_utterance(
            "预算三万五千",
            replacements=[("35000", "35k")],
            llm_enabled=False,
        )
        self.assertEqual(custom_format.final_text, "预算35k")

        # Non-overlapping replacements compose cleanly with fillers, numbers, and protected idioms.
        combined = postprocess_utterance(
            "嗯，克劳德在二零二六年十分稳定，只需要五分钟就能处理一百五十二条记录。",
            replacements=[("克劳德", "Claude")],
            llm_enabled=False,
        )
        self.assertEqual(
            combined.final_text,
            "Claude在2026年十分稳定，只需要5分钟就能处理152条记录。",
        )

    def test_normalized_output_preserves_punctuation_cleanup_and_learner_promotion(self) -> None:
        from core.textproc import Learner, add_hotword_to_file, add_replacement_to_file, parse_replacements

        res = postprocess_utterance(
            "好的。嗯，克劳德等五分钟再看一百五十二条。",
            llm_enabled=False,
        )
        self.assertEqual(res.final_text, "好的。克劳德等5分钟再看152条。")

        # Auto-learning promotion still works cleanly alongside normalized numbers.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hotwords_file = root / "hotwords.txt"
            replacements_file = root / "replacements.txt"
            learner = Learner(
                learned_file=root / "learned.json",
                on_promote_hotword=lambda term: add_hotword_to_file(hotwords_file, term),
                on_promote_replacement=lambda w, r: add_replacement_to_file(replacements_file, w, r),
                promote_at=2,
            )
            # 1st observation fast-tracks English proper noun "Claude" into hotwords,
            # while hard replacement rule still requires the 2nd observation.
            self.assertTrue(learner.observe("克劳德", "Claude"))
            self.assertFalse(replacements_file.exists())
            self.assertTrue(learner.observe("克劳德", "Claude"))
            learned_rules = parse_replacements(replacements_file.read_text(encoding="utf-8").splitlines())
            after_learn = postprocess_utterance(
                "好的。嗯，克劳德等五分钟再看一百五十二条。",
                replacements=learned_rules,
                llm_enabled=False,
            )
            self.assertEqual(after_learn.final_text, "好的。Claude等5分钟再看152条。")

    @unittest.skipUnless(_HAS_PYPINYIN, "pypinyin not installed in this interpreter")
    def test_extract_corrections_works_next_to_normalized_numbers(self) -> None:
        from core.textproc import extract_corrections

        res = postprocess_utterance(
            "好的。嗯，克劳德等五分钟再看一百五十二条。",
            llm_enabled=False,
        )
        self.assertEqual(res.final_text, "好的。克劳德等5分钟再看152条。")
        corrections = extract_corrections(
            res.final_text,
            "好的。Claude等5分钟再看152条。",
        )
        self.assertEqual(corrections, [("克劳德", "Claude")])

    def test_llm_receives_locally_normalized_text_for_longer_utterances(self) -> None:
        seen_user_prompts: list[str] = []

        def make_client(cfg: LLMConfig) -> OpenAICompatibleClient:
            def fake_post(
                _url: str,
                _headers: dict[str, str],
                body: dict[str, object],
                _timeout: float,
            ) -> dict[str, object]:
                messages = body["messages"]
                assert isinstance(messages, list)
                seen_user_prompts.append(str(messages[1]["content"]))
                return {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {"text": "我们在2026年需要5分钟处理327条记录，十分顺利。"},
                                    ensure_ascii=False,
                                )
                            }
                        }
                    ]
                }

            return OpenAICompatibleClient(cfg, http_post=fake_post)

        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "llm.json"
            cfg_file.write_text(
                json.dumps({"base_url": "https://api.example.com/v1", "api_key": "k", "model": "m"}),
                encoding="utf-8",
            )
            res = postprocess_utterance(
                "嗯，我们在二零二六年需要五分钟处理三百二十七条记录，十分顺利。",
                llm_enabled=True,
                config_path=cfg_file,
                env={},
                client_factory=make_client,
            )
            self.assertTrue(res.used_llm)
            self.assertEqual(res.cleaned_text, "我们在2026年需要5分钟处理327条记录，十分顺利。")
            self.assertEqual(res.final_text, "我们在2026年需要5分钟处理327条记录，十分顺利。")
            self.assertEqual(len(seen_user_prompts), 1)
            self.assertIn("2026年", seen_user_prompts[0])
            self.assertIn("5分钟", seen_user_prompts[0])
            self.assertIn("327条", seen_user_prompts[0])
            self.assertIn("十分顺利", seen_user_prompts[0])


class TestDictationCursorContextForwarding(unittest.TestCase):
    def tearDown(self) -> None:
        from dictation.postprocess import close_dictation_llm_client

        close_dictation_llm_client()

    def test_postprocess_utterance_forwards_cursor_and_screen_context_in_xml(self) -> None:
        import xml.etree.ElementTree as ET
        from dictation.ax_context import CursorContext

        seen_prompts: list[str] = []

        def make_client(cfg: LLMConfig) -> OpenAICompatibleClient:
            def fake_post(_u, _h, body, _t):
                seen_prompts.append(str(body["messages"][1]["content"]))
                return {"choices": [{"message": {"content": '{"text": "请帮我把 PyTorch 脚本跑一下。"}'}}]}

            return OpenAICompatibleClient(cfg, http_post=fake_post)

        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "llm.json"
            cfg_file.write_text(
                json.dumps({"base_url": "https://api.example.com/v1", "api_key": "k", "model": "m"}),
                encoding="utf-8",
            )
            ctx = CursorContext(
                window_title="train.py — Cursor",
                before_cursor="模型刚训练完，",
                selected_text="旧脚本",
                after_cursor="，然后导出权重。",
            )
            res = postprocess_utterance(
                "嗯，请帮我把派托奇脚本跑一下",
                hotwords=["PyTorch"],
                llm_enabled=True,
                app_name="Cursor",
                cursor_context=ctx,
                screen_text="Epoch 5 loss=0.12",
                config_path=cfg_file,
                env={},
                client_factory=make_client,
            )
            self.assertTrue(res.used_llm)
            self.assertEqual(res.final_text, "请帮我把 PyTorch 脚本跑一下。")
            root = ET.fromstring(f"<root>{seen_prompts[-1]}</root>")
            ctx_el = root.find("context")
            assert ctx_el is not None
            self.assertEqual(ctx_el.findtext("app"), "Cursor")
            self.assertEqual(ctx_el.findtext("window_title"), "train.py — Cursor")
            self.assertEqual(ctx_el.findtext("hotwords"), "PyTorch")
            self.assertEqual(ctx_el.findtext("before_cursor"), "模型刚训练完，")
            self.assertEqual(ctx_el.findtext("selected_text"), "旧脚本")
            self.assertEqual(ctx_el.findtext("after_cursor"), "，然后导出权重。")
            self.assertEqual(ctx_el.findtext("screen_context"), "Epoch 5 loss=0.12")
            self.assertEqual(root.findtext("dictation"), "请帮我把派托奇脚本跑一下")

            # Also supports direct keyword arguments without CursorContext object.
            res2 = postprocess_utterance(
                "继续测试直接关键字参数传入",
                llm_enabled=True,
                window_title="notes.md",
                before_cursor="前面一段话",
                after_cursor="后面一段话",
                selected_text="选中段",
                config_path=cfg_file,
                env={},
                client_factory=make_client,
            )
            self.assertTrue(res2.used_llm)
            root2 = ET.fromstring(f"<root>{seen_prompts[-1]}</root>")
            ctx_el2 = root2.find("context")
            assert ctx_el2 is not None
            self.assertEqual(ctx_el2.findtext("window_title"), "notes.md")
            self.assertEqual(ctx_el2.findtext("before_cursor"), "前面一段话")
            self.assertEqual(ctx_el2.findtext("selected_text"), "选中段")
            self.assertEqual(ctx_el2.findtext("after_cursor"), "后面一段话")

    def test_postprocess_utterance_withholds_all_cursor_and_screen_context_for_secure_field(self) -> None:
        import xml.etree.ElementTree as ET
        from dictation.ax_context import CursorContext

        seen_prompts: list[str] = []

        def make_client(cfg: LLMConfig) -> OpenAICompatibleClient:
            def fake_post(_u, _h, body, _t):
                seen_prompts.append(str(body["messages"][1]["content"]))
                return {"choices": [{"message": {"content": '{"text": "帮我填一下这个表单"}'}}]}

            return OpenAICompatibleClient(cfg, http_post=fake_post)

        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "llm.json"
            cfg_file.write_text(
                json.dumps({"base_url": "https://api.example.com/v1", "api_key": "k", "model": "m"}),
                encoding="utf-8",
            )
            secure_ctx = CursorContext(
                window_title="1Password Login",
                before_cursor="super-secret-before",
                after_cursor="super-secret-after",
                selected_text="super-secret-sel",
                is_secure_field=True,
                skipped_reason="secure_text_field",
            )
            res = postprocess_utterance(
                "帮我填一下这个表单",
                llm_enabled=True,
                app_name="Safari",
                before_cursor="should-also-be-stripped",
                screen_text="secret-screen-text",
                cursor_context=secure_ctx,
                config_path=cfg_file,
                env={},
                client_factory=make_client,
            )
            self.assertTrue(res.used_llm)
            prompt = seen_prompts[-1]
            for forbidden in (
                "1Password Login",
                "super-secret",
                "should-also-be-stripped",
                "secret-screen-text",
                "<window_title>",
                "<before_cursor>",
                "<after_cursor>",
                "<selected_text>",
                "<screen_context>",
            ):
                self.assertNotIn(forbidden, prompt)
            root = ET.fromstring(f"<root>{prompt}</root>")
            self.assertEqual(root.findtext("dictation"), "帮我填一下这个表单")

    def test_postprocess_utterance_forwards_soft_correction_hints_as_read_only_xml_and_strips_on_secure(self) -> None:
        import xml.etree.ElementTree as ET
        from dictation.ax_context import CursorContext

        seen_prompts: list[str] = []

        def make_client(cfg: LLMConfig) -> OpenAICompatibleClient:
            def fake_post(_u, _h, body, _t):
                seen_prompts.append(str(body["messages"][1]["content"]))
                return {"choices": [{"message": {"content": '{"text": "帮我打开 agents.md 看看"}'}}]}

            return OpenAICompatibleClient(cfg, http_post=fake_post)

        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "llm.json"
            cfg_file.write_text(
                json.dumps({"base_url": "https://api.example.com/v1", "api_key": "k", "model": "m"}),
                encoding="utf-8",
            )
            hints = [("agent md", "agents.md"), ("can", "cannot"), ("a<b", "c>d")]
            res = postprocess_utterance(
                "帮我打开 agent md 看看",
                correction_hints=hints,
                llm_enabled=True,
                app_name="Cursor",
                bundle_id="com.todesktop.230313mzl4w4u92",
                config_path=cfg_file,
                env={},
                client_factory=make_client,
            )
            self.assertTrue(res.used_llm)
            # Soft reference did NOT blindly hard-replace locally; cleaned_text still has original "agent md".
            self.assertEqual(res.cleaned_text, "帮我打开 agent md 看看")
            self.assertEqual(res.final_text, "帮我打开 agents.md 看看")

            root = ET.fromstring(f"<root>{seen_prompts[-1]}</root>")
            hint_texts = [el.text for el in root.findall("./context/correction_hints/hint")]
            self.assertEqual(hint_texts, ["agent md => agents.md", "can => cannot", "a<b => c>d"])

            # Password field strips correction_hints as well.
            postprocess_utterance(
                "帮我打开 agent md 看看",
                correction_hints=hints,
                llm_enabled=True,
                cursor_context=CursorContext(is_secure_field=True),
                config_path=cfg_file,
                env={},
                client_factory=make_client,
            )
            self.assertNotIn("<correction_hints>", seen_prompts[-1])
            self.assertNotIn("agents.md", seen_prompts[-1])


if __name__ == "__main__":
    unittest.main()
