"""Tests for optional Screen OCR ("看屏取词") capture, distillation, guards, and pipeline integration."""
from __future__ import annotations

from dataclasses import dataclass, field
import contextlib
import importlib.util
import io
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from unittest import mock

from core.asr_server import ASRJobCoordinator, PRIORITY_DICTATION
from core.llm_proofread import LLMConfig, OpenAICompatibleClient
from dictation.ax_context import CursorContext
from dictation.postprocess import postprocess_utterance
from dictation.screen_ocr import (
    DEFAULT_MAX_EN_HOTWORDS,
    DEFAULT_MAX_SCREEN_TEXT_CHARS,
    DEFAULT_MAX_ZH_HOTWORDS,
    DEFAULT_OCR_LANGUAGES,
    SCREEN_OCR_MENU_TITLE,
    SCREEN_OCR_MENU_TITLE_NO_PERM,
    VN_RECOGNITION_LEVEL_ACCURATE,
    MacOSScreenOcrBackend,
    OcrLine,
    ScreenDistillation,
    ScreenOcrJob,
    ScreenOcrResult,
    WindowTarget,
    check_sensitive_screen_target,
    distill_screen_context,
    extract_dynamic_hotwords,
    format_screen_ocr_menu_title,
    has_screen_capture_permission,
    is_sensitive_screen_target,
    merge_static_and_dynamic_hotwords,
    recognize_cgimage_with_vision,
    request_screen_capture_permission,
    select_frontmost_window,
    start_screen_ocr_async,
    truncate_screen_text_head_tail,
)

_HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class _FakeQuartzPermission:
    def __init__(self, *, preflight: bool, request: bool = False, fail: bool = False) -> None:
        self.preflight_val = preflight
        self.request_val = request
        self.fail = fail
        self.preflight_calls = 0
        self.request_calls = 0

    def CGPreflightScreenCaptureAccess(self) -> bool:
        self.preflight_calls += 1
        if self.fail:
            raise RuntimeError("quartz preflight failure")
        return self.preflight_val

    def CGRequestScreenCaptureAccess(self) -> bool:
        self.request_calls += 1
        if self.fail:
            raise RuntimeError("quartz request failure")
        return self.request_val


class TestPermissionAndSensitiveTargetGuard(unittest.TestCase):
    def test_sensitive_target_skips_secure_fields_password_managers_and_auth_prompts(self) -> None:
        # Password field always skipped regardless of app/title.
        self.assertTrue(
            is_sensitive_screen_target(
                bundle_id="com.tencent.xinWeChat",
                window_title="WeChat",
                is_secure_field=True,
            )
        )
        self.assertEqual(
            check_sensitive_screen_target(
                bundle_id="com.tencent.xinWeChat",
                window_title="WeChat",
                is_secure_field=True,
            ),
            (True, "secure_field"),
        )

        # Known password manager & security agent bundle IDs.
        sensitive_bundles = (
            "com.1password.1password",
            "com.agilebits.onepassword7",
            "com.apple.keychainaccess",
            "com.apple.Passwords",
            "com.bitwarden.desktop",
            "org.keepassxc.keepassxc",
            "com.lastpass.lastpass",
            "com.dashlane.Dashlane",
            "in.sinew.Enpass-Desktop",
            "com.apple.SecurityAgent",
            "com.apple.AuthDialogs",
        )
        for bundle in sensitive_bundles:
            with self.subTest(bundle=bundle):
                is_sens, reason = check_sensitive_screen_target(bundle_id=bundle, window_title="Main")
                self.assertTrue(is_sens)
                self.assertEqual(reason, "sensitive_app")

        # Sensitive window titles (even when bundle_id is generic or empty).
        sensitive_titles = (
            "1Password",
            "Keychain Access — login",
            "钥匙串访问",
            "Passwords",
            "密码",
            "Bitwarden",
            "KeePassXC — Personal.kdbx",
            "LastPass Vault",
            "Dashlane",
            "Enpass",
            "SecurityAgent",
            "Authentication Required",
        )
        for title in sensitive_titles:
            with self.subTest(title=title):
                is_sens, reason = check_sensitive_screen_target(bundle_id="", window_title=title)
                self.assertTrue(is_sens)
                self.assertEqual(reason, "sensitive_window")

        # Normal apps & technical docs discussing auth/passwords must NOT false-positive.
        normal_targets = (
            ("com.tencent.xinWeChat", "微信 - 张明远"),
            ("com.todesktop.230313mzl4w4u92", "screen_ocr.py — Cursor"),
            ("com.google.Chrome", "OAuth2 Password Flow Spec - Google Chrome"),
            ("com.apple.Terminal", "zsh — qwen-dictation"),
            ("com.electron.lark", "飞书 - 密码策略讨论"),
        )
        for bundle, title in normal_targets:
            with self.subTest(bundle=bundle, title=title):
                self.assertFalse(is_sensitive_screen_target(bundle_id=bundle, window_title=title))
                self.assertEqual(
                    check_sensitive_screen_target(bundle_id=bundle, window_title=title),
                    (False, None),
                )

    def test_screen_capture_permission_preflight_and_request_handle_quartz_safely(self) -> None:
        q_denied = _FakeQuartzPermission(preflight=False, request=False)
        self.assertFalse(has_screen_capture_permission(quartz_module=q_denied))
        self.assertEqual(q_denied.preflight_calls, 1)
        self.assertEqual(q_denied.request_calls, 0)

        self.assertFalse(request_screen_capture_permission(quartz_module=q_denied))
        self.assertEqual(q_denied.request_calls, 1)

        q_ok = _FakeQuartzPermission(preflight=True, request=True)
        self.assertTrue(has_screen_capture_permission(quartz_module=q_ok))
        self.assertTrue(request_screen_capture_permission(quartz_module=q_ok))

        q_err = _FakeQuartzPermission(preflight=True, request=True, fail=True)
        self.assertFalse(has_screen_capture_permission(quartz_module=q_err))
        self.assertFalse(request_screen_capture_permission(quartz_module=q_err))

        # Menu title surfaces missing Screen Recording permission when enabled.
        self.assertEqual(format_screen_ocr_menu_title(True, True), SCREEN_OCR_MENU_TITLE)
        self.assertEqual(format_screen_ocr_menu_title(True, False), SCREEN_OCR_MENU_TITLE_NO_PERM)
        self.assertEqual(format_screen_ocr_menu_title(False, False), SCREEN_OCR_MENU_TITLE)
        self.assertEqual(format_screen_ocr_menu_title(False, True), SCREEN_OCR_MENU_TITLE)


class TestFrontmostWindowSelection(unittest.TestCase):
    def test_select_frontmost_window_picks_main_layer0_window_and_skips_hud_own_app_and_tiny_windows(self) -> None:
        windows = [
            # Our own floating HUD at higher layer and matching own_pid
            {
                "kCGWindowNumber": 900,
                "kCGWindowOwnerPID": 4242,
                "kCGWindowOwnerName": "QwenDictation",
                "kCGWindowLayer": 25,
                "kCGWindowBounds": {"X": 500, "Y": 900, "Width": 220, "Height": 44},
                "kCGWindowAlpha": 1.0,
                "kCGWindowIsOnscreen": True,
            },
            # Frontmost app's popover/overlay on non-zero layer -> skip
            {
                "kCGWindowNumber": 101,
                "kCGWindowOwnerPID": 777,
                "kCGWindowOwnerName": "WeChat",
                "kCGWindowName": "Tooltip",
                "kCGWindowLayer": 3,
                "kCGWindowBounds": {"X": 100, "Y": 100, "Width": 300, "Height": 200},
                "kCGWindowAlpha": 1.0,
                "kCGWindowIsOnscreen": True,
            },
            # Frontmost app's invisible (alpha=0) window -> skip
            {
                "kCGWindowNumber": 102,
                "kCGWindowOwnerPID": 777,
                "kCGWindowOwnerName": "WeChat",
                "kCGWindowLayer": 0,
                "kCGWindowBounds": {"X": 0, "Y": 0, "Width": 800, "Height": 600},
                "kCGWindowAlpha": 0.0,
                "kCGWindowIsOnscreen": True,
            },
            # Frontmost app's tiny helper window (40x36) -> deprioritized behind main window
            {
                "kCGWindowNumber": 103,
                "kCGWindowOwnerPID": 777,
                "kCGWindowOwnerName": "WeChat",
                "kCGWindowLayer": 0,
                "kCGWindowBounds": {"X": 10, "Y": 10, "Width": 40, "Height": 36},
                "kCGWindowAlpha": 1.0,
                "kCGWindowIsOnscreen": True,
            },
            # Frontmost app's main layer-0 window -> MUST be selected
            {
                "kCGWindowNumber": 104,
                "kCGWindowOwnerPID": 777,
                "kCGWindowOwnerName": "WeChat",
                "kCGWindowName": "微信 - 张明远",
                "kCGWindowLayer": 0,
                "kCGWindowBounds": {"X": 120, "Y": 80, "Width": 1024, "Height": 768},
                "kCGWindowAlpha": 1.0,
                "kCGWindowIsOnscreen": True,
            },
            # Another background window of the same app (lower in z-order)
            {
                "kCGWindowNumber": 105,
                "kCGWindowOwnerPID": 777,
                "kCGWindowOwnerName": "WeChat",
                "kCGWindowName": "设置",
                "kCGWindowLayer": 0,
                "kCGWindowBounds": {"X": 200, "Y": 200, "Width": 600, "Height": 500},
                "kCGWindowAlpha": 1.0,
                "kCGWindowIsOnscreen": True,
            },
        ]
        target = select_frontmost_window(windows, frontmost_pid=777, own_pid=4242)
        self.assertEqual(
            target,
            WindowTarget(
                window_id=104,
                owner_pid=777,
                owner_name="WeChat",
                window_title="微信 - 张明远",
                bounds=(120.0, 80.0, 1024.0, 768.0),
            ),
        )

        # Never capture our own app even if frontmost_pid equals own_pid.
        self.assertIsNone(select_frontmost_window(windows, frontmost_pid=4242, own_pid=4242))

        # No matching windows -> None.
        self.assertIsNone(select_frontmost_window(windows, frontmost_pid=9999, own_pid=4242))


class TestDynamicHotwordDistillation(unittest.TestCase):
    def test_filters_ui_stopwords_timestamps_numbers_urls_clipped_fragments_and_low_confidence(self) -> None:
        ocr_lines = [
            OcrLine("File Edit View Window Help Settings Search Cancel Send", confidence=0.99),
            OcrLine("文件 编辑 显示 窗口 帮助 设置 搜索 取消 发送 复制 粘贴 刷新", confidence=0.99),
            OcrLine("14:32 2026-04-12 09:05:18 100% 48MB 120px 987654", confidence=0.99),
            OcrLine("https://github.com/Jamiedz999/example/blob/7f3e730a/index.html", confidence=0.99),
            OcrLine("Kubernet... ...netes -broken trailing- a x 中", confidence=0.99),
            OcrLine("LowConfSecretTerm", confidence=0.15),
            OcrLine("今天 昨天 上午 10:20 正在输入 语音输入 按回车发送", confidence=0.99),
            OcrLine("请帮我看看 Qwen3-ASR 和 mlx_qwen3_asr 在 PyTorch 上怎么配置", confidence=0.98),
            OcrLine("刚刚在《深度探索千问》里看到「张明远」和【欧阳修】提到 FastAPI", confidence=0.97),
        ]

        hotwords = extract_dynamic_hotwords(
            ocr_lines,
            window_title="微信 - 林致远",
            selected_text="",
        )
        lowered = {w.lower() for w in hotwords}

        # High-signal English and Chinese proper nouns MUST be extracted.
        self.assertIn("Qwen3-ASR", hotwords)
        self.assertIn("mlx_qwen3_asr", hotwords)
        self.assertIn("PyTorch", hotwords)
        self.assertIn("FastAPI", hotwords)
        self.assertIn("林致远", hotwords)
        self.assertIn("深度探索千问", hotwords)
        self.assertIn("张明远", hotwords)
        self.assertIn("欧阳修", hotwords)

        # UI chrome, timestamps, numbers, clipped fragments, URLs, low-conf lines MUST be excluded.
        for forbidden in (
            "file", "edit", "view", "window", "help", "settings", "search", "cancel", "send",
            "文件", "编辑", "显示", "窗口", "帮助", "设置", "搜索", "取消", "发送", "复制", "粘贴",
            "14:32", "2026-04-12", "987654", "48MB", "120px",
            "Kubernet", "netes", "broken", "trailing", "LowConfSecretTerm",
            "微信", "正在输入", "今天", "昨天", "7f3e730a",
        ):
            self.assertNotIn(forbidden.lower(), lowered, msg=f"noisy token leaked: {forbidden} in {hotwords}")

    def test_enforces_split_en_and_zh_quotas_and_prioritizes_selection_title_and_brackets(self) -> None:
        # 15 distinct English technical/proper terms + 10 distinct Chinese bracketed/title/selected proper nouns
        ocr_lines = [
            OcrLine(
                "PyTorch FastAPI ClickHouse LangGraph DeepSeek OpenAI Anthropic Cerebras "
                "Terraform Prometheus Kubernetes Tailscale Supabase Cloudflare Vercel",
                confidence=0.99,
            ),
            OcrLine(
                "《星河计划》「周明远」『司马迁』【诸葛亮】[慕容复] “东方朔” "
                "《北冥神功》「南宫问天」『西门吹雪』【独孤求败】",
                confidence=0.99,
            ),
        ]

        hotwords = extract_dynamic_hotwords(
            ocr_lines,
            window_title="Cursor - CoreAudioMonitor — 上官婉儿",
            selected_text="SileroVAD 令狐冲",
        )

        zh_terms = [t for t in hotwords if any("\u4e00" <= ch <= "\u9fff" for ch in t)]
        en_terms = [t for t in hotwords if t not in zh_terms]

        self.assertLessEqual(len(en_terms), DEFAULT_MAX_EN_HOTWORDS)
        self.assertEqual(len(en_terms), 10)
        self.assertLessEqual(len(zh_terms), DEFAULT_MAX_ZH_HOTWORDS)
        self.assertEqual(len(zh_terms), 6)

        # Selected text and window title terms MUST beat lower-priority body terms.
        self.assertIn("SileroVAD", en_terms)
        self.assertIn("CoreAudioMonitor", en_terms)
        self.assertIn("令狐冲", zh_terms)
        self.assertIn("上官婉儿", zh_terms)

    def test_merge_static_and_dynamic_hotwords_preserves_order_and_dedups_case_insensitively(self) -> None:
        static = ["PyTorch", "Qwen3-ASR", "张三"]
        dynamic = ["pytorch", "FastAPI", "张明远", "QWEN3-ASR", "  ClickHouse, "]
        merged = merge_static_and_dynamic_hotwords(static, dynamic)
        self.assertEqual(merged, ["PyTorch", "Qwen3-ASR", "张三", "FastAPI", "张明远", "ClickHouse"])


class TestHeadTailTruncationAndDistillation(unittest.TestCase):
    def test_truncate_screen_text_head_tail_preserves_top_header_and_bottom_latest_messages(self) -> None:
        header = "TOP_WINDOW_HEADER: 项目代号 ProjectOrion-X2"
        middle = "\n".join(f"历史旧消息第 {i:03d} 条：这是一段占位置的普通聊天记录内容。" for i in range(60))
        latest = "LATEST_CHAT_BOTTOM: 张明远刚刚发来消息说把 ClickHouse 切到 v24.8"
        full_text = f"{header}\n{middle}\n{latest}"
        self.assertGreater(len(full_text), 400)

        truncated = truncate_screen_text_head_tail(full_text, max_chars=300)
        self.assertLessEqual(len(truncated), 300)
        self.assertIn("TOP_WINDOW_HEADER", truncated)
        self.assertIn("ProjectOrion-X2", truncated)
        self.assertIn("LATEST_CHAT_BOTTOM", truncated)
        self.assertIn("ClickHouse", truncated)
        self.assertIn("...", truncated)

        # Short text under budget stays untouched.
        short = "短短一行上下文"
        self.assertEqual(truncate_screen_text_head_tail(short, max_chars=300), short)

        # Tiny max_chars never exceeds budget.
        self.assertLessEqual(len(truncate_screen_text_head_tail(full_text, max_chars=10)), 10)
        self.assertEqual(truncate_screen_text_head_tail(full_text, max_chars=0), "")

    def test_distill_screen_context_orders_vision_bboxes_top_to_bottom_and_extracts_both_tracks(self) -> None:
        # Vision coordinates have origin at bottom-left (higher y = closer to top of window).
        # Pass lines out of order to verify deterministic top-to-bottom, left-to-right sorting.
        lines = [
            OcrLine("陈致远: 刚发了最新版本，记得测一下 Qwen3-ASR", confidence=0.98, bbox=(0.05, 0.08, 0.8, 0.04)),
            OcrLine("TOP_BAR_TITLE @林青霞", confidence=0.99, bbox=(0.05, 0.92, 0.4, 0.04)),
            OcrLine("右侧状态栏 PyTorch", confidence=0.97, bbox=(0.60, 0.92, 0.3, 0.04)),
            OcrLine("中间历史内容 " + ("普通文本" * 80), confidence=0.95, bbox=(0.05, 0.50, 0.9, 0.04)),
        ]

        distilled = distill_screen_context(
            lines,
            window_title="WeChat - 研发群",
            max_en=10,
            max_zh=6,
            max_screen_chars=180,
        )
        self.assertIsInstance(distilled, ScreenDistillation)
        self.assertTrue(distilled.truncated)
        self.assertLessEqual(len(distilled.screen_text), 180)
        # Top row comes first (left before right), bottom newest chat message comes at the end!
        self.assertTrue(distilled.screen_text.startswith("TOP_BAR_TITLE"))
        self.assertIn("右侧状态栏 PyTorch", distilled.screen_text)
        self.assertIn("Qwen3-ASR", distilled.screen_text)
        # Dynamic hotwords include both EN identifiers and ZH mentions/chat speakers.
        self.assertIn("PyTorch", distilled.en_hotwords)
        self.assertIn("Qwen3-ASR", distilled.en_hotwords)
        self.assertIn("林青霞", distilled.zh_hotwords)
        self.assertIn("陈致远", distilled.zh_hotwords)
        self.assertEqual(distilled.dynamic_hotwords, distilled.en_hotwords + distilled.zh_hotwords)


@dataclass
class _FakeImage:
    window_id: int
    released: bool = False


@dataclass
class _FakeScreenOcrBackend:
    permission: bool = True
    frontmost_pid: int | None = 777
    bundle_id: str = "com.tencent.xinWeChat"
    app_name: str = "WeChat"
    window: WindowTarget | None = field(
        default_factory=lambda: WindowTarget(
            window_id=104,
            owner_pid=777,
            owner_name="WeChat",
            window_title="微信 - 林致远",
            bounds=(0.0, 0.0, 960.0, 720.0),
        )
    )
    ocr_lines: list[OcrLine] = field(
        default_factory=lambda: [
            OcrLine("TOP: 项目代号 ProjectOrion", confidence=0.99, bbox=(0.05, 0.90, 0.6, 0.04)),
            OcrLine("张明远: 请把 Qwen3-ASR 和 FastAPI 接入完成", confidence=0.98, bbox=(0.05, 0.10, 0.8, 0.04)),
        ]
    )
    capture_returns_none: bool = False
    ocr_error: Exception | None = None
    ocr_gate: threading.Event | None = None
    ocr_started: threading.Event | None = None
    events: list[str] = field(default_factory=list)
    captured_images: list[_FakeImage] = field(default_factory=list)
    request_permission_calls: int = 0

    def has_permission(self) -> bool:
        self.events.append("has_permission")
        return self.permission

    def request_permission(self) -> bool:
        self.request_permission_calls += 1
        self.events.append("request_permission")
        return self.permission

    def get_frontmost_app(self) -> tuple[int | None, str, str]:
        self.events.append("get_frontmost_app")
        return self.frontmost_pid, self.bundle_id, self.app_name

    def find_frontmost_window(self, pid: int, own_pid: int) -> WindowTarget | None:
        self.events.append(f"find_window:{pid}")
        return self.window

    def capture_window_image(self, window_id: int) -> object | None:
        self.events.append(f"capture:{window_id}")
        if self.capture_returns_none:
            return None
        img = _FakeImage(window_id=window_id)
        self.captured_images.append(img)
        return img

    def recognize_text(self, image: object) -> list[OcrLine]:
        self.events.append("ocr_start")
        if self.ocr_started is not None:
            self.ocr_started.set()
        if self.ocr_gate is not None:
            self.ocr_gate.wait(timeout=5.0)
        if self.ocr_error is not None:
            self.events.append("ocr_error")
            raise self.ocr_error
        self.events.append("ocr_done")
        return list(self.ocr_lines)

    def release_image(self, image: object) -> None:
        if isinstance(image, _FakeImage):
            image.released = True
        self.events.append("release_image")


def _capture_logger(name: str) -> tuple[logging.Logger, io.StringIO]:
    buf = io.StringIO()
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(logging.StreamHandler(buf))
    return logger, buf


class TestAsyncScreenOcrLifecycle(unittest.TestCase):
    def test_single_shot_async_capture_releases_image_immediately_and_logs_elapsed_ms(self) -> None:
        backend = _FakeScreenOcrBackend()
        logger, log_buf = _capture_logger("test.screen_ocr.happy")

        job = start_screen_ocr_async(
            backend=backend,
            own_pid=4242,
            logger=logger,
        )
        self.assertIsInstance(job, ScreenOcrJob)
        res = job.collect(timeout_sec=2.0)

        self.assertIsInstance(res, ScreenOcrResult)
        self.assertTrue(res.ok)
        self.assertIsNone(res.skipped_reason)
        self.assertIn("Qwen3-ASR", res.dynamic_hotwords)
        self.assertIn("FastAPI", res.dynamic_hotwords)
        self.assertIn("林致远", res.dynamic_hotwords)
        self.assertIn("ProjectOrion", res.screen_text)
        self.assertGreaterEqual(res.elapsed_ms, 0.0)

        # Single window captured ONCE, image released immediately right after OCR, never requested permission.
        self.assertEqual(len(backend.captured_images), 1)
        self.assertTrue(backend.captured_images[0].released)
        self.assertEqual(backend.request_permission_calls, 0)
        self.assertEqual(
            backend.events,
            [
                "has_permission",
                "get_frontmost_app",
                "find_window:777",
                "capture:104",
                "ocr_start",
                "ocr_done",
                "release_image",
            ],
        )
        # peek() returns the finished result without blocking.
        self.assertEqual(job.peek(), res)
        self.assertIn("看屏取词完成", log_buf.getvalue())

    def test_ocr_exception_still_releases_image_and_degrades_gracefully(self) -> None:
        backend = _FakeScreenOcrBackend(ocr_error=RuntimeError("vision neural engine busy"))
        logger, log_buf = _capture_logger("test.screen_ocr.error")

        job = start_screen_ocr_async(backend=backend, own_pid=4242, logger=logger)
        res = job.collect(timeout_sec=2.0)

        self.assertFalse(res.ok)
        self.assertEqual(res.skipped_reason, "ocr_error")
        self.assertEqual(res.dynamic_hotwords, ())
        self.assertEqual(res.screen_text, "")
        self.assertEqual(len(backend.captured_images), 1)
        self.assertTrue(backend.captured_images[0].released)
        self.assertIn("ocr_error", backend.events)
        self.assertIn("release_image", backend.events)
        self.assertIn("失败", log_buf.getvalue())

    def test_missing_permission_skips_without_requesting_os_prompt_or_capturing(self) -> None:
        backend = _FakeScreenOcrBackend(permission=False)
        logger, log_buf = _capture_logger("test.screen_ocr.noperm")

        job = start_screen_ocr_async(backend=backend, own_pid=4242, logger=logger)
        res = job.collect(timeout_sec=0.05)

        self.assertFalse(res.ok)
        self.assertEqual(res.skipped_reason, "no_permission")
        self.assertEqual(backend.request_permission_calls, 0)
        self.assertEqual(backend.captured_images, [])
        self.assertEqual(backend.events, ["has_permission"])
        self.assertIn("屏幕录制权限", log_buf.getvalue())

    def test_password_field_and_sensitive_window_never_capture_screen(self) -> None:
        # Case 1: password field flag is True -> immediate skip before permission/capture.
        backend_pw = _FakeScreenOcrBackend()
        res_pw = start_screen_ocr_async(
            backend=backend_pw,
            is_secure_field=True,
            own_pid=4242,
        ).collect(timeout_sec=0.05)
        self.assertEqual(res_pw.skipped_reason, "secure_field")
        self.assertEqual(backend_pw.events, [])

        # Case 2: Carbon secure input callback reports True -> skip before capture.
        backend_carbon = _FakeScreenOcrBackend()
        res_carbon = start_screen_ocr_async(
            backend=backend_carbon,
            secure_input_check=lambda: True,
            own_pid=4242,
        ).collect(timeout_sec=0.05)
        self.assertEqual(res_carbon.skipped_reason, "secure_field")
        self.assertEqual(backend_carbon.events, [])

        # Case 3: Sensitive window title discovered only after inspecting frontmost window -> skip before capture.
        backend_title = _FakeScreenOcrBackend(
            bundle_id="com.google.Chrome",
            window=WindowTarget(
                window_id=205,
                owner_pid=777,
                owner_name="Chrome",
                window_title="1Password — Unlock Vault",
                bounds=(0.0, 0.0, 800.0, 600.0),
            ),
        )
        res_title = start_screen_ocr_async(backend=backend_title, own_pid=4242).collect(timeout_sec=2.0)
        self.assertEqual(res_title.skipped_reason, "sensitive_window")
        self.assertEqual(backend_title.captured_images, [])
        self.assertNotIn("capture:205", backend_title.events)

    def test_short_utterance_timeout_skips_without_blocking_and_still_releases_image(self) -> None:
        gate = threading.Event()
        started = threading.Event()
        backend = _FakeScreenOcrBackend(ocr_gate=gate, ocr_started=started)
        logger, log_buf = _capture_logger("test.screen_ocr.timeout")

        job = start_screen_ocr_async(backend=backend, own_pid=4242, logger=logger)
        self.assertTrue(started.wait(timeout=2.0))
        # While OCR is still running, peek() is strictly non-blocking and returns None.
        self.assertIsNone(job.peek())

        # Short utterance stops while OCR is still busy -> collect returns promptly with timeout.
        t0 = time.monotonic()
        res = job.collect(timeout_sec=0.03)
        waited = time.monotonic() - t0
        self.assertLess(waited, 0.3)
        self.assertFalse(res.ok)
        self.assertEqual(res.skipped_reason, "timeout")
        self.assertEqual(res.dynamic_hotwords, ())
        self.assertEqual(res.screen_text, "")
        self.assertIn("超时", log_buf.getvalue())

        # Unblock background OCR and verify it still releases image cleanly with zero leaks.
        gate.set()
        self.assertTrue(job.wait_background(timeout_sec=2.0))
        self.assertEqual(len(backend.captured_images), 1)
        self.assertTrue(backend.captured_images[0].released)

    def test_worker_runs_entire_capture_and_ocr_lifecycle_inside_autorelease_pool(self) -> None:
        import dictation.screen_ocr as so

        for case_name, ocr_err in (("happy_path", None), ("ocr_error", RuntimeError("vision boom"))):
            with self.subTest(case=case_name):
                backend = _FakeScreenOcrBackend(ocr_error=ocr_err)

                @contextlib.contextmanager
                def _tracking_pool():
                    backend.events.append("pool_enter")
                    try:
                        yield
                    finally:
                        backend.events.append("pool_exit")

                with mock.patch.object(so, "_autorelease_context", side_effect=_tracking_pool):
                    job = start_screen_ocr_async(backend=backend, own_pid=4242)
                    res = job.collect(timeout_sec=2.0)

                if ocr_err is None:
                    self.assertTrue(res.ok)
                else:
                    self.assertEqual(res.skipped_reason, "ocr_error")

                self.assertIn("pool_enter", backend.events)
                self.assertIn("pool_exit", backend.events)
                enter_idx = backend.events.index("pool_enter")
                exit_idx = backend.events.index("pool_exit")
                self.assertLess(enter_idx, backend.events.index("get_frontmost_app"))
                self.assertLess(backend.events.index("find_window:777"), exit_idx)
                self.assertLess(backend.events.index("capture:104"), exit_idx)
                self.assertLess(backend.events.index("release_image"), exit_idx)


class _FakePoint:
    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y


class _FakeSize:
    def __init__(self, width: float, height: float) -> None:
        self.width = width
        self.height = height


class _FakeRect:
    def __init__(self, x: float, y: float, w: float, h: float) -> None:
        self.origin = _FakePoint(x, y)
        self.size = _FakeSize(w, h)


class _FakeVisionCandidate:
    def __init__(self, text: str, conf: float) -> None:
        self._text = text
        self._conf = conf

    def string(self) -> str:
        return self._text

    def confidence(self) -> float:
        return self._conf


class _FakeVisionObservation:
    def __init__(self, text: str, conf: float, bbox: tuple[float, float, float, float]) -> None:
        self._cand = _FakeVisionCandidate(text, conf)
        self._bbox = _FakeRect(*bbox)

    def topCandidates_(self, _n: int) -> list[_FakeVisionCandidate]:
        return [self._cand]

    def boundingBox(self) -> _FakeRect:
        return self._bbox


def _make_fake_vision_classes(perform_return: object, observations: list[_FakeVisionObservation]) -> tuple[type, type, dict[str, object]]:
    captured: dict[str, object] = {}

    class FakeRequest:
        @classmethod
        def alloc(cls) -> "FakeRequest":
            return cls()

        def init(self) -> "FakeRequest":
            return self

        def setRecognitionLevel_(self, level: int) -> None:
            captured["level"] = level

        def setRecognitionLanguages_(self, langs: list[str]) -> None:
            captured["languages"] = list(langs)

        def setUsesLanguageCorrection_(self, flag: bool) -> None:
            captured["uses_language_correction"] = bool(flag)

        def results(self) -> list[_FakeVisionObservation]:
            return list(observations)

    class FakeHandler:
        @classmethod
        def alloc(cls) -> "FakeHandler":
            return cls()

        def initWithCGImage_options_(self, cg_image: object, opts: dict[str, object]) -> "FakeHandler":
            captured["cg_image"] = cg_image
            captured["options"] = opts
            return self

        def performRequests_error_(self, reqs: list[object], _err: object) -> object:
            captured["request_count"] = len(reqs)
            return perform_return

    return FakeRequest, FakeHandler, captured


class TestVisionBackendAndSmoke(unittest.TestCase):
    def test_recognize_cgimage_handles_both_bool_and_tuple_perform_returns_and_uses_accurate_mode(self) -> None:
        obs = [
            _FakeVisionObservation("PyTorch Qwen3-ASR", 0.99, (0.05, 0.70, 0.8, 0.1)),
            _FakeVisionObservation("实时语音输入测试", 0.95, (0.05, 0.30, 0.6, 0.1)),
        ]
        for ret_val in (True, (True, None)):
            with self.subTest(perform_return=ret_val):
                req_cls, handler_cls, captured = _make_fake_vision_classes(ret_val, obs)
                lines = recognize_cgimage_with_vision(
                    object(),
                    vision_classes=(req_cls, handler_cls),
                )
                self.assertEqual(captured["level"], VN_RECOGNITION_LEVEL_ACCURATE)
                self.assertEqual(captured["languages"], list(DEFAULT_OCR_LANGUAGES))
                self.assertTrue(captured["uses_language_correction"])
                self.assertEqual(len(lines), 2)
                self.assertEqual(lines[0].text, "PyTorch Qwen3-ASR")
                self.assertEqual(lines[1].text, "实时语音输入测试")
                self.assertEqual(lines[0].bbox, (0.05, 0.70, 0.8, 0.1))

        # False or (False, err) raises RuntimeError so caller degrades cleanly.
        for bad_ret in (False, (False, "vision error")):
            with self.subTest(bad_return=bad_ret):
                req_cls, handler_cls, _ = _make_fake_vision_classes(bad_ret, obs)
                with self.assertRaises(RuntimeError):
                    recognize_cgimage_with_vision(object(), vision_classes=(req_cls, handler_cls))

    def test_macos_backend_uses_single_window_quartz_capture_option(self) -> None:
        calls: list[tuple[object, ...]] = []

        class FakeQuartz:
            CGRectNull = "CGRectNull"
            kCGWindowListOptionIncludingWindow = 8
            kCGWindowImageBoundsIgnoreFraming = 1

            def CGWindowListCreateImage(self, rect: object, opt: int, wid: int, img_opt: int) -> object:
                calls.append((rect, opt, wid, img_opt))
                return "FAKE_CGIMAGE"

        backend = MacOSScreenOcrBackend(quartz_module=FakeQuartz())
        img = backend.capture_window_image(12345)
        self.assertEqual(img, "FAKE_CGIMAGE")
        self.assertEqual(calls, [("CGRectNull", 8, 12345, 1)])

    def test_real_apple_vision_synthetic_cgimage_smoke_recognizes_english_and_chinese(self) -> None:
        if sys.platform != "darwin":
            self.skipTest("Apple Vision smoke test requires macOS")
        try:
            import CoreText  # type: ignore[import-not-found]
            import Foundation  # type: ignore[import-not-found]
            import Quartz  # type: ignore[import-not-found]
            import objc  # type: ignore[import-not-found]
        except ImportError:
            self.skipTest("PyObjC Quartz/CoreText/objc not available in this interpreter")

        # Synthesize an 900x220 in-memory white CGImage with crisp English + Chinese text (no screen permission needed).
        width, height = 900, 220
        cs = Quartz.CGColorSpaceCreateDeviceRGB()
        ctx = Quartz.CGBitmapContextCreate(
            None,
            width,
            height,
            8,
            width * 4,
            cs,
            Quartz.kCGImageAlphaPremultipliedLast,
        )
        self.assertIsNotNone(ctx)
        Quartz.CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0)
        Quartz.CGContextFillRect(ctx, Quartz.CGRectMake(0, 0, width, height))

        font = CoreText.CTFontCreateWithName("PingFangSC-Regular", 34.0, None)
        black = Quartz.CGColorCreateGenericRGB(0.0, 0.0, 0.0, 1.0)
        attrs = {
            CoreText.kCTFontAttributeName: font,
            CoreText.kCTForegroundColorAttributeName: black,
        }
        for y_pos, sample in ((140.0, "PyTorch Qwen3-ASR Kubernetes"), (60.0, "实时语音输入与屏幕识别测试")):
            astr = Foundation.NSAttributedString.alloc().initWithString_attributes_(sample, attrs)
            line = CoreText.CTLineCreateWithAttributedString(astr)
            Quartz.CGContextSetTextPosition(ctx, 40.0, y_pos)
            CoreText.CTLineDraw(line, ctx)

        cg_image = Quartz.CGBitmapContextCreateImage(ctx)
        self.assertIsNotNone(cg_image)
        try:
            lines = recognize_cgimage_with_vision(cg_image)
        finally:
            cg_image = None
        joined = "\n".join(ln.text for ln in lines)
        self.assertIn("PyTorch", joined)
        self.assertIn("Kubernetes", joined)
        self.assertIn("实时语音输入", joined)


class TestPipelineIntegrationWithLocalAsrAndCloudPolish(unittest.TestCase):
    @unittest.skipUnless(_HAS_NUMPY, "numpy not installed in this interpreter")
    def test_streaming_and_vad_guard_use_merged_dynamic_hotwords_and_protect_against_dynamic_dump(self) -> None:
        import numpy as np
        from dictation.streaming import StreamingDictationSession, StreamingRuntime
        from dictation.vad_guard import DictationVadGuard

        backend = _FakeScreenOcrBackend(
            window=WindowTarget(
                window_id=301,
                owner_pid=777,
                owner_name="WeChat",
                window_title="微信 - 林致远",
                bounds=(0.0, 0.0, 1000.0, 700.0),
            ),
            ocr_lines=[
                OcrLine("ProjectOrion ClickHouse FastAPI DeepSeek", confidence=0.99),
            ],
        )
        job = start_screen_ocr_async(backend=backend, own_pid=4242)
        res = job.collect(timeout_sec=2.0)
        self.assertTrue(res.ok)

        static_hotwords = ["Qwen3-ASR"]
        merged_hotwords = merge_static_and_dynamic_hotwords(static_hotwords, res.dynamic_hotwords)
        self.assertIn("Qwen3-ASR", merged_hotwords)
        self.assertIn("ProjectOrion", merged_hotwords)
        self.assertIn("ClickHouse", merged_hotwords)
        self.assertIn("林致远", merged_hotwords)

        # 1. StreamingDictationSession picks up dynamic hotwords via context_provider!
        coord = ASRJobCoordinator(
            load_model=lambda: object(),
            unload_model=lambda: None,
            preload_on_start=False,
        )
        coord.start()
        self.addCleanup(lambda: coord.stop(timeout=2.0))
        coord.submit(lambda _m: None, priority=PRIORITY_DICTATION).result(timeout=5.0)

        seen_init_ctx: list[str] = []

        @dataclass
        class _FakeState:
            text: str = ""
            chunk_id: int = 0

        def _init_streaming(**kwargs: object) -> _FakeState:
            seen_init_ctx.append(str(kwargs.get("context", "")))
            return _FakeState()

        def _feed(_pcm: object, state: _FakeState, model: object = None) -> _FakeState:
            state.chunk_id += 1
            state.text = "请把 ProjectOrion 接入 ClickHouse"
            return state

        def _finish(state: _FakeState, model: object = None) -> _FakeState:
            return state

        rt = StreamingRuntime(init_streaming=_init_streaming, feed_audio=_feed, finish_streaming=_finish)
        session = StreamingDictationSession(
            coordinator=coord,
            model_id="m",
            context=" ".join(static_hotwords),
            context_provider=lambda: " ".join(
                merge_static_and_dynamic_hotwords(
                    static_hotwords,
                    (job.peek().dynamic_hotwords if job.peek() is not None else ()),
                )
            ),
            runtime=rt,
            chunk_size_sec=0.5,
        )
        fut = session.push_audio(np.zeros(24000, dtype=np.float32), 48000)
        self.assertIsNotNone(fut)
        assert fut is not None
        fut.result(timeout=5.0)
        self.assertEqual(len(seen_init_ctx), 1)
        self.assertIn("ProjectOrion", seen_init_ctx[0])
        self.assertIn("ClickHouse", seen_init_ctx[0])
        self.assertIn("林致远", seen_init_ctx[0])
        session.abort()

        # 2. #26 DictationVadGuard hotword-dump circuit breaker catches sequential dump of dynamic OCR hotwords
        # and retries batch ASR with empty context!
        class _FakeVad:
            def predict_probabilities(self, waveform: object, *, sample_rate: int = 16000) -> list[float]:
                n = len(waveform)  # type: ignore[arg-type]
                return [0.95] * max(1, n // 512)

        guard = DictationVadGuard(vad_factory=_FakeVad)
        batch_contexts: list[str] = []

        def _fake_batch(_audio: object, _sr: int, ctx: str) -> str:
            batch_contexts.append(ctx)
            if ctx:
                # Simulate local ASR hallucinating a sequential dump of static + dynamic hotwords!
                return " ".join(merged_hotwords[:4])
            return "真实口述内容"

        # 1.2s voiced 180 Hz sine wave so vocal periodicity check passes cleanly
        t = np.arange(19200, dtype=np.float32) / 16000.0
        voiced = (0.2 * np.sin(2.0 * np.pi * 180.0 * t)).astype(np.float32)
        guarded = guard.transcribe_with_guards(
            voiced,
            16000,
            batch_transcribe=_fake_batch,
            hotwords=merged_hotwords,
            context_str=" ".join(merged_hotwords),
        )
        self.assertFalse(guarded.intercepted)
        self.assertTrue(guarded.hotword_dump_retried)
        self.assertEqual(guarded.raw_text, "真实口述内容")
        self.assertEqual(len(batch_contexts), 2)
        self.assertIn("ProjectOrion", batch_contexts[0])
        self.assertEqual(batch_contexts[1], "")

    def test_cloud_faithful_polish_wraps_head_tail_screen_context_in_xml_and_strips_on_secure_field(self) -> None:
        header = "TOP_DOC_HEADER: <ProjectOrion & v2>"
        middle = "\n".join(f"历史记录第{i}行用于测试头尾截断策略。" for i in range(80))
        latest = "BOTTOM_LATEST: 张明远刚说用 ClickHouse 跑基准测试"
        distilled = distill_screen_context([header, middle, latest], max_screen_chars=260)
        self.assertTrue(distilled.truncated)

        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "llm.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "base_url": "https://api.example.com/v1",
                        "api_key": "secret-key",
                        "model": "test-model",
                    }
                ),
                encoding="utf-8",
            )
            seen_prompts: list[str] = []

            def make_client(cfg: LLMConfig) -> OpenAICompatibleClient:
                def fake_post(_url: str, _headers: dict[str, str], body: dict[str, object], _timeout: float) -> dict[str, object]:
                    msgs = body["messages"]
                    assert isinstance(msgs, list)
                    seen_prompts.append(str(msgs[1]["content"]))
                    return {"choices": [{"message": {"content": json.dumps({"text": "我刚刚用 ClickHouse 跑了测试。"})}}]}

                return OpenAICompatibleClient(cfg, http_post=fake_post)

            # Normal field: XML-escaped head+tail screen_text appears inside <screen_context>
            res = postprocess_utterance(
                "我刚刚用克里克豪斯跑了测试",
                hotwords=list(distilled.dynamic_hotwords),
                llm_enabled=True,
                app_name="WeChat",
                screen_text=distilled.screen_text,
                cursor_context=CursorContext(window_title="微信 - 张明远", is_secure_field=False),
                config_path=cfg_file,
                client_factory=make_client,
            )
            self.assertTrue(res.used_llm)
            self.assertEqual(res.final_text, "我刚刚用 ClickHouse 跑了测试。")
            self.assertEqual(len(seen_prompts), 1)
            prompt = seen_prompts[0]
            self.assertIn("<screen_context>", prompt)
            self.assertIn("</screen_context>", prompt)
            self.assertIn("&lt;ProjectOrion &amp; v2&gt;", prompt)
            self.assertIn("BOTTOM_LATEST", prompt)

            # Defense-in-depth: if cursor_context.is_secure_field=True, screen_text MUST be stripped!
            res_sec = postprocess_utterance(
                "我刚刚用克里克豪斯跑了测试",
                hotwords=["Qwen3-ASR"],
                llm_enabled=True,
                app_name="1Password",
                screen_text=distilled.screen_text,
                cursor_context=CursorContext(is_secure_field=True),
                config_path=cfg_file,
                client_factory=make_client,
            )
            self.assertTrue(res_sec.used_llm)
            self.assertEqual(len(seen_prompts), 2)
            self.assertNotIn("<screen_context>", seen_prompts[1])
            self.assertNotIn("BOTTOM_LATEST", seen_prompts[1])
            self.assertNotIn("TOP_DOC_HEADER", seen_prompts[1])


class TestFlatInstallAndAppWiring(unittest.TestCase):
    def test_standalone_flat_directory_imports_screen_ocr_cleanly(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            flat_dir = Path(tmp) / "standalone"
            flat_dir.mkdir()
            shutil.copy2(repo_root / "dictation" / "screen_ocr.py", flat_dir / "screen_ocr.py")
            shutil.copy2(repo_root / "core" / "textproc.py", flat_dir / "textproc.py")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    (
                        f"import sys; sys.path.insert(0, {str(flat_dir)!r}); "
                        "import screen_ocr; "
                        "assert screen_ocr.is_sensitive_screen_target(bundle_id='com.1password.1password'); "
                        "assert 'PyTorch' in screen_ocr.extract_dynamic_hotwords(['Using PyTorch now']); "
                        "assert len(screen_ocr.truncate_screen_text_head_tail('A' * 500, max_chars=80)) <= 80"
                    ),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_install_script_copies_screen_ocr_for_dictation(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        install_sh = (repo_root / "install.sh").read_text(encoding="utf-8")
        self.assertIn(
            'copy_file "$REPO_DIR/dictation/screen_ocr.py" "$DICTATION_DIR/screen_ocr.py"',
            install_sh,
        )

    @unittest.skipUnless(_HAS_NUMPY, "numpy not installed in this interpreter")
    def test_app_wiring_menu_toggle_permission_guidance_fn_start_and_job_merge(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            harness = textwrap.dedent(
                f"""
                import json, os, sys, types
                from pathlib import Path
                repo_root = Path({str(repo_root)!r})
                sys.path.insert(0, str(repo_root))

                class _DummyObj:
                    def __getattr__(self, _name):
                        return lambda *a, **kw: self
                    def __call__(self, *a, **kw):
                        return self

                class _FakeMenuItem:
                    def __init__(self, title="", action=None, key=""):
                        self.title = title
                        self.action = action
                        self.state = 0
                        self.hidden = False
                    def setState_(self, s):
                        self.state = int(s)
                    def setTitle_(self, t):
                        self.title = str(t)
                    def setHidden_(self, h):
                        self.hidden = bool(h)

                class _FakeHUD:
                    def __init__(self):
                        self.flashes = []
                        self.shows = []
                    def show(self, mode, text):
                        self.shows.append((mode, text))
                        return 1
                    def hide(self):
                        pass
                    def update_live_text(self, text):
                        pass
                    def flash(self, text, seconds=1.8, mode="info"):
                        self.flashes.append((text, seconds, mode))

                appkit = types.ModuleType("AppKit")
                for attr in (
                    "NSApplication", "NSApplicationActivationPolicyAccessory",
                    "NSBackingStoreBuffered", "NSColor", "NSEvent", "NSFont",
                    "NSFontWeightMedium", "NSImage", "NSMakeRect", "NSMenu",
                    "NSMenuItem", "NSMouseInRect", "NSPanel", "NSPasteboard",
                    "NSPasteboardItem", "NSPasteboardTypeString", "NSScreen",
                    "NSStatusBar", "NSStatusWindowLevel", "NSTextField",
                    "NSVariableStatusItemLength", "NSView",
                    "NSWindowCollectionBehaviorCanJoinAllSpaces",
                    "NSWindowCollectionBehaviorFullScreenAuxiliary",
                    "NSWindowCollectionBehaviorStationary",
                    "NSWindowStyleMaskBorderless",
                    "NSWindowStyleMaskNonactivatingPanel",
                    "NSWorkspace",
                ):
                    setattr(appkit, attr, _DummyObj())
                sys.modules["AppKit"] = appkit

                foundation = types.ModuleType("Foundation")
                class _NSObject:
                    @classmethod
                    def alloc(cls):
                        return cls()
                    def init(self):
                        return self
                foundation.NSObject = _NSObject
                sys.modules["Foundation"] = foundation

                quartz = types.ModuleType("Quartz")
                quartz.CABasicAnimation = _DummyObj()
                sys.modules["Quartz"] = quartz

                ax = types.ModuleType("ApplicationServices")
                sys.modules["ApplicationServices"] = ax

                pyobjc_tools = types.ModuleType("PyObjCTools")
                app_helper = types.ModuleType("PyObjCTools.AppHelper")
                app_helper.callLater = lambda *a, **kw: None
                app_helper.callAfter = lambda *a, **kw: None
                app_helper.runEventLoop = lambda *a, **kw: None
                pyobjc_tools.AppHelper = app_helper
                sys.modules["PyObjCTools"] = pyobjc_tools
                sys.modules["PyObjCTools.AppHelper"] = app_helper

                import numpy as np

                class FakeRawRecorder:
                    name = "原始麦克风(测试)"
                    sr = 48000
                    streaming_supported = True
                    def start(self):
                        pass
                    def read_new(self, cursor):
                        return np.zeros(0, dtype=np.float32), self.sr, cursor
                    def stop(self):
                        return np.zeros(4800, dtype=np.float32), self.sr

                rec_mod = types.ModuleType("recorder")
                rec_mod.RawRecorder = FakeRawRecorder
                rec_mod.HybridRecorder = FakeRawRecorder
                rec_mod.release_warm_vp = lambda: None
                sys.modules["recorder"] = rec_mod

                _orig_stdout, _orig_stderr = sys.stdout, sys.stderr
                import dictation.app as app_mod
                sys.stdout, sys.stderr = _orig_stdout, _orig_stderr
                from dictation import screen_ocr as so
                from dictation.ax_context import CursorContext

                fake_hud = _FakeHUD()
                app_mod.HUD = lambda: fake_hud
                app_mod.frontmost_bundle_id = lambda: "com.tencent.xinWeChat"
                app_mod.frontmost_app_name = lambda: "WeChat"
                secure_state = {{"secure": False}}
                app_mod.is_secure_event_input_enabled = lambda: secure_state["secure"]
                app_mod.is_secure_focused_element = lambda *a, **kw: secure_state["secure"]
                app_mod.HOTWORDS_FILE.parent.mkdir(parents=True, exist_ok=True)
                app_mod.HOTWORDS_FILE.write_text("StaticTerm\\n", encoding="utf-8")

                perm_state = {{"granted": False, "requests": 0}}
                app_mod.has_screen_capture_permission = lambda: perm_state["granted"]
                def _fake_req_perm():
                    perm_state["requests"] += 1
                    return perm_state["granted"]
                app_mod.request_screen_capture_permission = _fake_req_perm

                ocr_starts = []
                def _fake_start_ocr(**kwargs):
                    ocr_starts.append(kwargs)
                    if kwargs.get("is_secure_field"):
                        return so.ScreenOcrJob(
                            started_at=0.0,
                            immediate_result=so.ScreenOcrResult(skipped_reason="secure_field"),
                        )
                    if not perm_state["granted"]:
                        return so.ScreenOcrJob(
                            started_at=0.0,
                            immediate_result=so.ScreenOcrResult(skipped_reason="no_permission"),
                        )
                    return so.ScreenOcrJob(
                        started_at=0.0,
                        immediate_result=so.ScreenOcrResult(
                            en_hotwords=("ProjectOrion", "ClickHouse"),
                            zh_hotwords=("林致远",),
                            dynamic_hotwords=("ProjectOrion", "ClickHouse", "林致远"),
                            screen_text="TOP: ProjectOrion\\n...\\nBOTTOM: 林致远用 ClickHouse",
                            window_title="微信 - 林致远",
                            elapsed_ms=42.0,
                        ),
                    )
                app_mod.start_screen_ocr_async = _fake_start_ocr

                d = app_mod.Dictation()
                app_mod.DICT = d

                # 1. Default settings: pure whole-utterance mode (streaming OFF) + screen_ocr ON.
                assert d.settings["streaming_dictation"] is False, d.settings
                assert d.settings["screen_ocr"] is True, d.settings

                # Without Screen Recording permission: starts OCR job smoothly (degrades with no_permission),
                # does NOT start 1.2s streaming session, HUD shows "录音中", and never spams permission dialog!
                d.start_recording()
                assert d.stream_session is None, "default mode must be pure whole-utterance (no streaming)"
                assert ("rec", "录音中") in fake_hud.shows, fake_hud.shows
                assert len(ocr_starts) == 1
                assert perm_state["requests"] == 0
                d.stop_recording()

                # Menu refresh clearly shows missing Screen Recording permission AND reveals auth action item.
                controller = app_mod.MenuController.alloc().init()
                item = _FakeMenuItem("看屏取词", "toggleScreenOcr:", "")
                auth_item = _FakeMenuItem(app_mod.SCREEN_OCR_AUTH_MENU_TITLE, "requestScreenOcrPermission:", "")
                controller.screen_ocr_item = item
                controller.screen_ocr_auth_item = auth_item
                controller._refresh_screen_ocr_menu()
                assert item.state == 1
                assert "屏幕录制" in item.title, item.title
                assert auth_item.hidden is False

                # Unauthorized dictation job still pastes cleanly and shows one-time non-blocking HUD guidance.
                pasted_texts = []
                app_mod.input_target = lambda: (True, "WeChat")
                app_mod.can_post_paste_event = lambda: True
                app_mod.paste_text = pasted_texts.append
                app_mod.copy_text = lambda _t: None
                fake_mlx = types.ModuleType("mlx_qwen3_asr")
                fake_mlx.transcribe = lambda *a, **kw: types.SimpleNamespace(text="ok")
                sys.modules["mlx_qwen3_asr"] = fake_mlx

                class _FakeGuardResult:
                    intercepted = False
                    intercept_reason = None
                    raw_text = "测试无权限降级粘贴"

                orig_guard = d.vad_guard.transcribe_with_guards
                d.vad_guard.transcribe_with_guards = lambda audio, sr, **kw: _FakeGuardResult()
                orig_post = app_mod.postprocess_utterance
                app_mod.postprocess_utterance = lambda raw_text, **kw: app_mod._postprocess.PostprocessResult(
                    raw_text=raw_text, cleaned_text=raw_text, final_text=raw_text, used_llm=False
                )
                no_perm_job = app_mod._ASRJob(
                    audio=np.zeros(16000, dtype=np.float32),
                    sr=16000,
                    app_name="WeChat",
                    llm_enabled=False,
                    screen_ocr_job=_fake_start_ocr(is_secure_field=False),
                )
                out_noperm = d._run_dictation_job(object(), no_perm_job)
                assert out_noperm.final_text == "测试无权限降级粘贴"
                peeked_noperm = no_perm_job.screen_ocr_job.peek()
                assert peeked_noperm is not None and peeked_noperm.skipped_reason == "no_permission"

                # Race guard 1: if user toggled screen_ocr OFF while job was in flight, on_result must NOT flash hint.
                d.settings["screen_ocr"] = False
                d.pending = 1
                d.on_result("关闭后不闪提示", "关闭后不闪提示", screen_ocr_no_permission=True)
                assert fake_hud.flashes == [], fake_hud.flashes
                d.settings["screen_ocr"] = True

                # Race guard 2: queued password-field job (screen_ocr_no_permission=False) must NOT flash stale hint.
                d.pending = 2
                d.on_result("首句排队中", "首句排队中", screen_ocr_no_permission=True)
                assert fake_hud.flashes == [], fake_hud.flashes
                d.on_result("密码框粘贴", "密码框粘贴", screen_ocr_no_permission=False)
                assert fake_hud.flashes == [], fake_hud.flashes

                # Normal unauthorized paste flashes guidance ONCE (and does not nag on second paste).
                d.pending = 1
                d.on_result(out_noperm.final_text, out_noperm.cleaned_text, screen_ocr_no_permission=True)
                assert "测试无权限降级粘贴" in pasted_texts
                assert len(fake_hud.flashes) == 1 and "屏幕录制" in fake_hud.flashes[0][0], fake_hud.flashes

                d.pending = 1
                d.on_result("第二句粘贴", "第二句粘贴", screen_ocr_no_permission=True)
                assert len(fake_hud.flashes) == 1, fake_hud.flashes
                d.vad_guard.transcribe_with_guards = orig_guard
                app_mod.postprocess_utterance = orig_post

                # Clicking the dedicated auth menu item requests permission & opens Settings WITHOUT disabling screen_ocr!
                opened_settings = []
                app_mod.open_screen_recording_settings = lambda: opened_settings.append(True)
                fake_hud.flashes.clear()
                controller.requestScreenOcrPermission_(auth_item)
                assert d.settings["screen_ocr"] is True
                assert perm_state["requests"] == 1
                assert opened_settings == [True]
                assert any("QwenDictation" in msg for msg, _, _ in fake_hud.flashes), fake_hud.flashes

                # 2. Toggling OFF disables Screen OCR & hides auth item; toggling back ON without permission requests & flashes.
                controller.toggleScreenOcr_(item)
                assert d.settings["screen_ocr"] is False
                assert item.state == 0
                assert item.title == "看屏取词"
                assert auth_item.hidden is True
                ocr_starts.clear()
                d.start_recording()
                assert ocr_starts == [], ocr_starts
                d.stop_recording()

                fake_hud.flashes.clear()
                controller.toggleScreenOcr_(item)
                assert d.settings["screen_ocr"] is True
                assert item.state == 1
                assert "屏幕录制" in item.title
                assert auth_item.hidden is False
                assert perm_state["requests"] == 2
                assert any("屏幕录制" in msg for msg, _, _ in fake_hud.flashes), fake_hud.flashes
                disk = json.loads(app_mod.SETTINGS_FILE.read_text(encoding="utf-8"))
                assert disk["screen_ocr"] is True

                # 3. Fn start while still lacking permission does NOT spam request_screen_capture_permission.
                d.start_recording()
                assert len(ocr_starts) == 1
                assert perm_state["requests"] == 2
                d.stop_recording()

                # 4. Grant permission: menu title clears warning & hides auth item; default whole-utterance runs without streaming;
                #    opt-in streaming still receives dynamic hotwords via context_provider!
                perm_state["granted"] = True
                controller._refresh_screen_ocr_menu()
                assert item.title == "看屏取词"
                assert auth_item.hidden is True
                ocr_starts.clear()
                d.start_recording()
                assert len(ocr_starts) == 1
                assert d._screen_ocr_job is not None
                assert d.stream_session is None
                d.stop_recording()

                d.settings["streaming_dictation"] = True
                ocr_starts.clear()
                d.start_recording()
                assert len(ocr_starts) == 1
                assert d._screen_ocr_job is not None
                assert d.stream_session is not None
                assert d.stream_session._context_provider is not None
                stream_ctx = d.stream_session._context_provider()
                assert "StaticTerm" in stream_ctx and "ProjectOrion" in stream_ctx and "林致远" in stream_ctx, stream_ctx
                d.stop_recording()
                d.settings["streaming_dictation"] = False

                # 5. Password field skips screen OCR (passes is_secure_field=True).
                secure_state["secure"] = True
                ocr_starts.clear()
                d.start_recording()
                assert len(ocr_starts) == 1
                assert ocr_starts[0]["is_secure_field"] is True
                d.stop_recording()
                secure_state["secure"] = False

                # 6. _run_dictation_job merges dynamic hotwords into vad_guard & forwards screen_text to postprocess!
                captured_vad = {{}}
                captured_post = {{}}
                class _FakeGuardResult2:
                    intercepted = False
                    intercept_reason = None
                    raw_text = "请把 ProjectOrion 接入 ClickHouse"
                d.vad_guard.transcribe_with_guards = lambda audio, sr, **kw: (captured_vad.update(kw) or _FakeGuardResult2())
                def _fake_post(raw_text, **kw):
                    captured_post.update(kw)
                    return app_mod._postprocess.PostprocessResult(
                        raw_text=raw_text, cleaned_text=raw_text, final_text=raw_text, used_llm=False
                    )
                app_mod.postprocess_utterance = _fake_post

                job = app_mod._ASRJob(
                    audio=np.zeros(16000, dtype=np.float32),
                    sr=16000,
                    app_name="WeChat",
                    llm_enabled=True,
                    cursor_context=CursorContext(window_title="微信 - 林致远", is_secure_field=False),
                    screen_ocr_job=_fake_start_ocr(is_secure_field=False),
                )
                d._run_dictation_job(object(), job)
                assert captured_vad["hotwords"] == ["StaticTerm", "ProjectOrion", "ClickHouse", "林致远"], captured_vad
                assert "ProjectOrion" in captured_vad["context_str"]
                assert captured_post["hotwords"] == ["StaticTerm", "ProjectOrion", "ClickHouse", "林致远"], captured_post
                assert "BOTTOM: 林致远用 ClickHouse" in captured_post["screen_text"], captured_post

                # 7. Verify exact menu item title ("看屏取词") & selector exist in app.py source,
                #    and NO cloud polish style switcher was added to the menu.
                app_src = (repo_root / "dictation" / "app.py").read_text(encoding="utf-8")
                assert '"看屏取词", "toggleScreenOcr:"' in app_src
                assert "看屏取词（实验）" not in app_src
                assert "润色风格" not in app_src
                print("SCREEN_OCR_APP_WIRING_OK")
                """
            )
            env = dict(os.environ)
            env["HOME"] = str(tmp_path)
            env["QWEN_ASR_SERVER_DISABLE"] = "1"
            proc = subprocess.run(
                [sys.executable, "-c", harness],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertIn("SCREEN_OCR_APP_WIRING_OK", proc.stdout)

    @unittest.skipUnless(_HAS_NUMPY, "numpy not installed in this interpreter")
    def test_screen_ocr_on_with_llm_polish_off_captures_title_selection_and_electron_security(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            harness = textwrap.dedent(
                f"""
                import os, sys, types
                from pathlib import Path
                repo_root = Path({str(repo_root)!r})
                sys.path.insert(0, str(repo_root))

                class _DummyObj:
                    def __getattr__(self, _name):
                        return lambda *a, **kw: self
                    def __call__(self, *a, **kw):
                        return self

                appkit = types.ModuleType("AppKit")
                for attr in (
                    "NSApplication", "NSApplicationActivationPolicyAccessory",
                    "NSBackingStoreBuffered", "NSColor", "NSEvent", "NSFont",
                    "NSFontWeightMedium", "NSImage", "NSMakeRect", "NSMenu",
                    "NSMenuItem", "NSMouseInRect", "NSPanel", "NSPasteboard",
                    "NSPasteboardItem", "NSPasteboardTypeString", "NSScreen",
                    "NSStatusBar", "NSStatusWindowLevel", "NSTextField",
                    "NSVariableStatusItemLength", "NSView",
                    "NSWindowCollectionBehaviorCanJoinAllSpaces",
                    "NSWindowCollectionBehaviorFullScreenAuxiliary",
                    "NSWindowCollectionBehaviorStationary",
                    "NSWindowStyleMaskBorderless",
                    "NSWindowStyleMaskNonactivatingPanel",
                    "NSWorkspace",
                ):
                    setattr(appkit, attr, _DummyObj())
                sys.modules["AppKit"] = appkit

                foundation = types.ModuleType("Foundation")
                class _NSObject:
                    @classmethod
                    def alloc(cls):
                        return cls()
                    def init(self):
                        return self
                foundation.NSObject = _NSObject
                sys.modules["Foundation"] = foundation

                quartz = types.ModuleType("Quartz")
                quartz.CABasicAnimation = _DummyObj()
                sys.modules["Quartz"] = quartz
                sys.modules["ApplicationServices"] = types.ModuleType("ApplicationServices")

                pyobjc_tools = types.ModuleType("PyObjCTools")
                app_helper = types.ModuleType("PyObjCTools.AppHelper")
                app_helper.callLater = lambda *a, **kw: None
                app_helper.callAfter = lambda *a, **kw: None
                app_helper.runEventLoop = lambda *a, **kw: None
                pyobjc_tools.AppHelper = app_helper
                sys.modules["PyObjCTools"] = pyobjc_tools
                sys.modules["PyObjCTools.AppHelper"] = app_helper

                import numpy as np

                class FakeRawRecorder:
                    name = "原始麦克风(测试)"
                    sr = 16000
                    streaming_supported = False
                    def start(self):
                        pass
                    def read_new(self, cursor):
                        return np.zeros(0, dtype=np.float32), self.sr, cursor
                    def stop(self):
                        t = np.arange(16000, dtype=np.float32) / 16000.0
                        return (0.15 * np.sin(2.0 * np.pi * 180.0 * t)).astype(np.float32), self.sr

                rec_mod = types.ModuleType("recorder")
                rec_mod.RawRecorder = FakeRawRecorder
                rec_mod.HybridRecorder = FakeRawRecorder
                rec_mod.release_warm_vp = lambda: None
                sys.modules["recorder"] = rec_mod

                _orig_stdout, _orig_stderr = sys.stdout, sys.stderr
                import dictation.app as app_mod
                sys.stdout, sys.stderr = _orig_stdout, _orig_stderr
                from dictation import screen_ocr as so
                from dictation.ax_context import CursorContext

                app_mod.HUD = lambda: _DummyObj()
                app_mod.frontmost_bundle_id = lambda: "com.electron.lark"
                app_mod.frontmost_app_name = lambda: "Lark"
                app_mod.is_secure_event_input_enabled = lambda: False

                ax_state = {{"electron_enabled": False, "password_field": False, "enable_calls": 0}}

                def _fake_ax_enable():
                    ax_state["enable_calls"] += 1
                    ax_state["electron_enabled"] = True

                def _fake_capture_ctx(**_kw):
                    # Electron exposes password role & selection ONLY after AXManualAccessibility is enabled.
                    if not ax_state["electron_enabled"]:
                        return CursorContext(skipped_reason="no_focused_element")
                    if ax_state["password_field"]:
                        return CursorContext(is_secure_field=True, skipped_reason="secure_text_field")
                    return CursorContext(
                        window_title="飞书文档 - 欧阳修",
                        selected_text="SileroVAD 令狐冲",
                        before_cursor="前文",
                        is_secure_field=False,
                    )

                def _fake_is_secure_focused(*_a, **_kw):
                    return ax_state["electron_enabled"] and ax_state["password_field"]

                app_mod.ax_enable_for_frontmost_app = _fake_ax_enable
                app_mod.capture_cursor_context = _fake_capture_ctx
                app_mod.is_secure_focused_element = _fake_is_secure_focused

                ocr_calls = []
                def _fake_start_ocr(**kwargs):
                    ocr_calls.append(kwargs)
                    if kwargs.get("is_secure_field"):
                        return so.ScreenOcrJob(
                            started_at=0.0,
                            immediate_result=so.ScreenOcrResult(skipped_reason="secure_field"),
                        )
                    distilled = so.distill_screen_context(
                        [so.OcrLine("PyTorch FastAPI", confidence=0.99)],
                        window_title=kwargs.get("window_title", ""),
                        selected_text=kwargs.get("selected_text", ""),
                    )
                    return so.ScreenOcrJob(
                        started_at=0.0,
                        immediate_result=so.ScreenOcrResult(
                            en_hotwords=distilled.en_hotwords,
                            zh_hotwords=distilled.zh_hotwords,
                            dynamic_hotwords=distilled.dynamic_hotwords,
                            screen_text=distilled.screen_text,
                            window_title=kwargs.get("window_title", ""),
                        ),
                    )
                app_mod.start_screen_ocr_async = _fake_start_ocr

                d = app_mod.Dictation()
                app_mod.DICT = d
                d.settings["screen_ocr"] = True
                d.settings["llm_polish"] = False
                d.settings["streaming_dictation"] = False

                # Capture submitted jobs without running MLX worker.
                submitted_jobs = []
                class _FakeFut:
                    def add_done_callback(self, cb):
                        pass
                def _fake_submit(fn, priority=0):
                    submitted_jobs.append(fn)
                    return _FakeFut()
                d.coordinator.submit = _fake_submit

                # Case 1: screen_ocr=True, llm_polish=False on normal Electron field ->
                # MUST call ax_enable_for_frontmost_app, forward window_title & selected_text into dynamic hotwords,
                # and keep cloud llm_polish strictly OFF!
                d.start_recording()
                assert ax_state["enable_calls"] >= 1, "must enable AX for Electron when screen_ocr=True"
                assert len(ocr_calls) == 1, ocr_calls
                assert ocr_calls[0]["window_title"] == "飞书文档 - 欧阳修", ocr_calls[0]
                assert ocr_calls[0]["selected_text"] == "SileroVAD 令狐冲", ocr_calls[0]
                assert ocr_calls[0]["is_secure_field"] is False, ocr_calls[0]
                res = d._screen_ocr_job.collect(timeout_sec=1.0)
                assert "SileroVAD" in res.dynamic_hotwords, res.dynamic_hotwords
                assert "令狐冲" in res.dynamic_hotwords, res.dynamic_hotwords
                assert "欧阳修" in res.dynamic_hotwords, res.dynamic_hotwords

                # Run the submitted job and verify llm_enabled=False (no cloud polish call).
                d.stop_recording()
                assert len(submitted_jobs) == 1
                captured_post = {{}}
                class _FakeGuardRes:
                    intercepted = False
                    intercept_reason = None
                    raw_text = "测试动态热词"
                d.vad_guard.transcribe_with_guards = lambda audio, sr, **kw: _FakeGuardRes()
                def _fake_post(raw_text, **kw):
                    captured_post.update(kw)
                    return app_mod._postprocess.PostprocessResult(
                        raw_text=raw_text, cleaned_text=raw_text, final_text=raw_text, used_llm=False
                    )
                app_mod.postprocess_utterance = _fake_post
                fake_mlx = types.ModuleType("mlx_qwen3_asr")
                fake_mlx.transcribe = lambda *a, **kw: types.SimpleNamespace(text="ok")
                sys.modules["mlx_qwen3_asr"] = fake_mlx
                submitted_jobs[0](object())
                assert captured_post["llm_enabled"] is False, captured_post
                assert captured_post["cursor_context"] is None, captured_post
                assert "SileroVAD" in captured_post["hotwords"] and "令狐冲" in captured_post["hotwords"], captured_post

                # Case 2: Electron password field with screen_ocr=True, llm_polish=False ->
                # MUST enable AX, detect AXSecureTextField, and skip Screen OCR!
                ax_state["electron_enabled"] = False
                ax_state["password_field"] = True
                ax_state["enable_calls"] = 0
                ocr_calls.clear()
                submitted_jobs.clear()
                d.start_recording()
                assert ax_state["enable_calls"] >= 1, "must enable AX for Electron password check"
                assert len(ocr_calls) == 1
                assert ocr_calls[0]["is_secure_field"] is True, ocr_calls[0]
                assert ocr_calls[0]["window_title"] == "", ocr_calls[0]
                assert ocr_calls[0]["selected_text"] == "", ocr_calls[0]

                # Even if focus leaves password field before stop_recording, screen_ocr_job from password start is dropped!
                ax_state["password_field"] = False
                d.stop_recording()
                assert len(submitted_jobs) == 1
                captured_post.clear()
                submitted_jobs[0](object())
                assert captured_post["screen_text"] is None, captured_post
                print("SCREEN_OCR_LLM_OFF_OK")
                """
            )
            env = dict(os.environ)
            env["HOME"] = str(tmp_path)
            env["QWEN_ASR_SERVER_DISABLE"] = "1"
            proc = subprocess.run(
                [sys.executable, "-c", harness],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertIn("SCREEN_OCR_LLM_OFF_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
