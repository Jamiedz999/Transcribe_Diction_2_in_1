"""Tests for macOS Accessibility cursor context capture and password-field guards."""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

from dictation.ax_context import (
    MAX_AFTER_CURSOR_CHARS,
    MAX_BEFORE_CURSOR_CHARS,
    MAX_FALLBACK_DOC_CHARS,
    MAX_SELECTED_TEXT_CHARS,
    MAX_WINDOW_TITLE_CHARS,
    CursorContext,
    MacOSAXReader,
    capture_cursor_context,
    extract_ax_range,
    is_secure_event_input_enabled,
    is_secure_focused_element,
    should_skip_auto_learning,
    unpack_cf_range,
)


@dataclass
class FakeAXReader:
    """In-memory fake for the macOS Accessibility / Carbon system boundary."""

    secure_input: bool = False
    trusted: bool = True
    focused_element: object | None = field(default_factory=object)
    window_title: str | None = "main.py — Cursor"
    role: str | None = "AXTextArea"
    subrole: str | None = None
    doc_text: str | None = ""
    selected_range: tuple[int, int] | None = (0, 0)
    selected_text_override: str | None = None
    support_string_for_range: bool = True
    expose_num_chars: bool = True
    num_chars_override: int | None = None
    calls: list[tuple[str, tuple[object, ...]]] = field(default_factory=list)

    def is_secure_input_enabled(self) -> bool:
        self.calls.append(("is_secure_input_enabled", ()))
        return self.secure_input

    def is_process_trusted(self) -> bool:
        self.calls.append(("is_process_trusted", ()))
        return self.trusted

    def get_focused_element(self, timeout_sec: float) -> object | None:
        self.calls.append(("get_focused_element", (timeout_sec,)))
        return self.focused_element

    def get_focused_window_title(self, timeout_sec: float) -> str | None:
        self.calls.append(("get_focused_window_title", (timeout_sec,)))
        return self.window_title

    def get_role(self, element: object) -> str | None:
        self.calls.append(("get_role", ()))
        return self.role

    def get_subrole(self, element: object) -> str | None:
        self.calls.append(("get_subrole", ()))
        return self.subrole

    def get_selected_range(self, element: object) -> tuple[int, int] | None:
        self.calls.append(("get_selected_range", ()))
        return self.selected_range

    def get_selected_text(self, element: object) -> str | None:
        self.calls.append(("get_selected_text", ()))
        if self.selected_text_override is not None:
            return self.selected_text_override
        if self.doc_text is None or self.selected_range is None:
            return None
        loc, length = self.selected_range
        raw = self.doc_text.encode("utf-16-le")
        return raw[2 * loc : 2 * (loc + length)].decode("utf-16-le", errors="ignore")

    def get_number_of_characters(self, element: object) -> int | None:
        self.calls.append(("get_number_of_characters", ()))
        if self.num_chars_override is not None:
            return self.num_chars_override
        if not self.expose_num_chars or self.doc_text is None:
            return None
        return len(self.doc_text.encode("utf-16-le")) // 2

    def get_string_for_range(self, element: object, location: int, length: int) -> str | None:
        self.calls.append(("get_string_for_range", (location, length)))
        if not self.support_string_for_range or self.doc_text is None:
            return None
        raw = self.doc_text.encode("utf-16-le")
        return raw[2 * location : 2 * (location + length)].decode("utf-16-le", errors="ignore")

    def get_value(self, element: object) -> str | None:
        self.calls.append(("get_value", ()))
        return self.doc_text


class TestCursorContextCapture(unittest.TestCase):
    def test_captures_bounded_before_after_selected_and_window_title(self) -> None:
        before_full = "前" * 450 + "最近五十字" * 10  # 500 chars tail
        prefix_overflow = "早" * 300 + before_full  # 800 chars before cursor
        selected_full = "选" * 620
        after_head = "后" * 290 + "末尾五个字" * 2  # 300 chars head
        after_overflow = after_head + "远" * 250  # 550 chars after cursor
        doc = prefix_overflow + selected_full + after_overflow
        long_title = "项目文档：" + "T" * 300

        reader = FakeAXReader(
            window_title=long_title,
            doc_text=doc,
            selected_range=(len(prefix_overflow), len(selected_full)),
        )

        ctx = capture_cursor_context(reader=reader)

        self.assertIsInstance(ctx, CursorContext)
        self.assertFalse(ctx.is_secure_field)
        self.assertIsNone(ctx.skipped_reason)
        self.assertEqual(len(ctx.before_cursor), MAX_BEFORE_CURSOR_CHARS)
        self.assertEqual(ctx.before_cursor, before_full)
        self.assertEqual(len(ctx.after_cursor), MAX_AFTER_CURSOR_CHARS)
        self.assertEqual(ctx.after_cursor, after_head)
        self.assertEqual(len(ctx.selected_text), MAX_SELECTED_TEXT_CHARS)
        self.assertEqual(ctx.selected_text, selected_full[:MAX_SELECTED_TEXT_CHARS])
        self.assertEqual(len(ctx.window_title), MAX_WINDOW_TITLE_CHARS)
        self.assertEqual(ctx.window_title, long_title[:MAX_WINDOW_TITLE_CHARS])
        # Must NOT fall back to full document read when parameterized range read works.
        self.assertNotIn("get_value", [name for name, _ in reader.calls])

    def test_huge_document_uses_only_bounded_range_reads_and_never_pulls_full_value(self) -> None:
        huge_doc = "A" * 250_000 + "最近的前文片段" + "之后的局部文本" + "B" * 250_000
        caret = 250_000 + len("最近的前文片段")
        reader = FakeAXReader(
            window_title="huge.log",
            doc_text=huge_doc,
            selected_range=(caret, 0),
            support_string_for_range=True,
        )

        ctx = capture_cursor_context(reader=reader)

        self.assertNotIn("get_value", [name for name, _ in reader.calls])
        range_calls = [args for name, args in reader.calls if name == "get_string_for_range"]
        self.assertEqual(len(range_calls), 2)
        for _loc, req_len in range_calls:
            self.assertLessEqual(req_len, MAX_BEFORE_CURSOR_CHARS)
        self.assertTrue(ctx.before_cursor.endswith("最近的前文片段"))
        self.assertEqual(len(ctx.before_cursor), MAX_BEFORE_CURSOR_CHARS)
        self.assertTrue(ctx.after_cursor.startswith("之后的局部文本"))
        self.assertEqual(len(ctx.after_cursor), MAX_AFTER_CURSOR_CHARS)
        self.assertEqual(ctx.selected_text, "")

    def test_huge_document_refuses_ax_value_fallback_when_string_for_range_unsupported(self) -> None:
        reader = FakeAXReader(
            window_title="giant.txt",
            doc_text=None,
            num_chars_override=MAX_FALLBACK_DOC_CHARS + 50_000,
            selected_range=(100_000, 0),
            support_string_for_range=False,
        )
        test_logger = logging.getLogger("test.ax_context.huge_fallback")

        with self.assertLogs(test_logger, level="INFO") as cm:
            ctx = capture_cursor_context(reader=reader, logger=test_logger)

        self.assertNotIn("get_value", [name for name, _ in reader.calls])
        self.assertEqual(ctx.window_title, "giant.txt")
        self.assertEqual(ctx.before_cursor, "")
        self.assertEqual(ctx.after_cursor, "")
        self.assertEqual(ctx.skipped_reason, "doc_too_large")
        self.assertIn("过大", "\n".join(cm.output))

        # Even if AXNumberOfCharacters is unavailable, a huge cursor offset must also block AXValue fallback.
        reader_no_count = FakeAXReader(
            window_title="giant-no-count.txt",
            doc_text=None,
            expose_num_chars=False,
            selected_range=(MAX_FALLBACK_DOC_CHARS + 10, 0),
            support_string_for_range=False,
        )
        with self.assertLogs(test_logger, level="INFO"):
            ctx2 = capture_cursor_context(reader=reader_no_count, logger=test_logger)
        self.assertNotIn("get_value", [name for name, _ in reader_no_count.calls])
        self.assertEqual(ctx2.skipped_reason, "doc_too_large")

    def test_small_document_falls_back_to_ax_value_with_utf16_emoji_slicing(self) -> None:
        # Each emoji occupies 2 UTF-16 code units in macOS AX CFRange indices.
        prefix = "Hi 😀🚀 前文"
        selected = "选中🔥词"
        suffix = "后文🎉结束"
        doc = prefix + selected + suffix
        utf16_loc = len(prefix.encode("utf-16-le")) // 2
        utf16_sel_len = len(selected.encode("utf-16-le")) // 2

        reader = FakeAXReader(
            window_title="Notes",
            doc_text=doc,
            selected_range=(utf16_loc, utf16_sel_len),
            support_string_for_range=False,
        )

        ctx = capture_cursor_context(reader=reader)

        self.assertIn("get_value", [name for name, _ in reader.calls])
        self.assertEqual(ctx.before_cursor, prefix)
        self.assertEqual(ctx.selected_text, selected)
        self.assertEqual(ctx.after_cursor, suffix)
        self.assertIsNone(ctx.skipped_reason)

    def test_no_selected_range_keeps_window_title_and_selected_text_without_pulling_value(self) -> None:
        reader = FakeAXReader(
            window_title="Chrome — GitHub",
            doc_text="full document text",
            selected_range=None,
            selected_text_override="PyTorch",
        )

        ctx = capture_cursor_context(reader=reader)

        self.assertEqual(ctx.window_title, "Chrome — GitHub")
        self.assertEqual(ctx.selected_text, "PyTorch")
        self.assertEqual(ctx.before_cursor, "")
        self.assertEqual(ctx.after_cursor, "")
        self.assertEqual(ctx.skipped_reason, "no_selected_range")
        self.assertNotIn("get_value", [name for name, _ in reader.calls])


class TestPasswordFieldHardBoundary(unittest.TestCase):
    _FORBIDDEN_TEXT_CALLS = {
        "get_focused_window_title",
        "get_selected_range",
        "get_selected_text",
        "get_number_of_characters",
        "get_string_for_range",
        "get_value",
    }

    def test_secure_event_input_blocks_all_ax_reads_and_auto_learning(self) -> None:
        reader = FakeAXReader(
            secure_input=True,
            window_title="1Password — Master Password",
            doc_text="s3cr3t-password",
            selected_range=(7, 0),
        )
        ctx = capture_cursor_context(reader=reader)

        self.assertTrue(ctx.is_secure_field)
        self.assertTrue(ctx.is_empty)
        self.assertEqual(ctx.skipped_reason, "secure_event_input")
        called_names = {name for name, _ in reader.calls}
        self.assertEqual(called_names, {"is_secure_input_enabled"})

        reader.calls.clear()
        self.assertTrue(is_secure_focused_element(reader=reader))
        skip, reason = should_skip_auto_learning(bundle_id="com.example.App", reader=reader)
        self.assertTrue(skip)
        self.assertEqual(reason, "secure_event_input")
        self.assertEqual({name for name, _ in reader.calls}, {"is_secure_input_enabled"})

    def test_secure_text_field_subrole_and_role_never_read_any_text_and_skip_auto_learning(self) -> None:
        for role, subrole in (
            ("AXTextField", "AXSecureTextField"),
            ("AXSecureTextField", None),
        ):
            with self.subTest(role=role, subrole=subrole):
                reader = FakeAXReader(
                    window_title="Login — Safari",
                    role=role,
                    subrole=subrole,
                    doc_text="my-secret-pass",
                    selected_range=(5, 4),
                )
                ctx = capture_cursor_context(reader=reader)

                self.assertTrue(ctx.is_secure_field)
                self.assertTrue(ctx.is_empty)
                self.assertEqual(ctx.skipped_reason, "secure_text_field")
                called_names = {name for name, _ in reader.calls}
                self.assertTrue(called_names.isdisjoint(self._FORBIDDEN_TEXT_CALLS), msg=called_names)

                reader.calls.clear()
                self.assertTrue(is_secure_focused_element(reader.focused_element, reader=reader))
                skip, reason = should_skip_auto_learning(
                    bundle_id="com.apple.Safari",
                    element=reader.focused_element,
                    reader=reader,
                )
                self.assertTrue(skip)
                self.assertEqual(reason, "secure_text_field")
                self.assertTrue(
                    {name for name, _ in reader.calls}.isdisjoint(self._FORBIDDEN_TEXT_CALLS)
                )

    def test_normal_text_field_allows_auto_learning_while_no_learn_app_skips(self) -> None:
        reader = FakeAXReader(role="AXTextArea", subrole="AXStandardTextArea")
        self.assertFalse(is_secure_focused_element(reader.focused_element, reader=reader))

        skip_ok, reason_ok = should_skip_auto_learning(
            bundle_id="com.apple.TextEdit",
            no_learn_apps={"com.apple.Terminal"},
            element=reader.focused_element,
            reader=reader,
        )
        self.assertFalse(skip_ok)
        self.assertIsNone(reason_ok)

        skip_term, reason_term = should_skip_auto_learning(
            bundle_id="com.apple.Terminal",
            no_learn_apps={"com.apple.Terminal"},
            element=reader.focused_element,
            reader=reader,
        )
        self.assertTrue(skip_term)
        self.assertEqual(reason_term, "no_learn_app")


class TestCFRangeUnpackingAndGracefulDegradation(unittest.TestCase):
    def test_unpack_cf_range_and_extract_ax_range_support_tuple_and_object(self) -> None:
        class _FakeCFRange:
            def __init__(self, location: int, length: int) -> None:
                self.location = location
                self.length = length

        self.assertEqual(unpack_cf_range((12, 5)), (12, 5))
        self.assertEqual(unpack_cf_range(_FakeCFRange(7, 3)), (7, 3))
        self.assertIsNone(unpack_cf_range((-1, 3)))
        self.assertIsNone(unpack_cf_range((5, -2)))
        self.assertIsNone(unpack_cf_range(None))
        self.assertIsNone(unpack_cf_range("bad"))

        class _FakeAXModule:
            kAXValueCFRangeType = 4

            def __init__(self, ret: object, *, raises: bool = False) -> None:
                self._ret = ret
                self._raises = raises

            def AXValueGetValue(self, _val: object, _val_type: int, _out: object) -> object:
                if self._raises:
                    raise RuntimeError("AXValueGetValue failed")
                return self._ret

        self.assertEqual(
            extract_ax_range(object(), ax_module=_FakeAXModule((True, (42, 8)))),
            (42, 8),
        )
        self.assertEqual(
            extract_ax_range(object(), ax_module=_FakeAXModule((True, _FakeCFRange(10, 0)))),
            (10, 0),
        )
        self.assertIsNone(extract_ax_range(object(), ax_module=_FakeAXModule((False, None))))
        self.assertIsNone(extract_ax_range(object(), ax_module=_FakeAXModule(None, raises=True)))

    def test_untrusted_process_and_ax_exceptions_degrade_silently_with_diagnostic_logs(self) -> None:
        untrusted_reader = FakeAXReader(trusted=False)
        logger_untrusted = logging.getLogger("test.ax_context.untrusted")
        with self.assertLogs(logger_untrusted, level="INFO") as cm_u:
            ctx_u = capture_cursor_context(reader=untrusted_reader, logger=logger_untrusted)
        self.assertTrue(ctx_u.is_empty)
        self.assertEqual(ctx_u.skipped_reason, "not_trusted")
        self.assertIn("辅助功能", "\n".join(cm_u.output))

        class _ExplodingAXReader(FakeAXReader):
            def get_focused_element(self, timeout_sec: float) -> object | None:
                raise RuntimeError("IPC timeout -25204")

        logger_err = logging.getLogger("test.ax_context.error")
        with self.assertLogs(logger_err, level="WARNING") as cm_e:
            ctx_e = capture_cursor_context(reader=_ExplodingAXReader(), logger=logger_err)
        self.assertTrue(ctx_e.is_empty)
        self.assertFalse(ctx_e.is_secure_field)
        self.assertEqual(ctx_e.skipped_reason, "ax_error")
        self.assertIn("-25204", "\n".join(cm_e.output))

    def test_deadline_exceeded_stops_remaining_ax_reads_and_logs_timeout(self) -> None:
        now = [0.0]

        def fake_clock() -> float:
            return now[0]

        class _SlowAXReader(FakeAXReader):
            def get_focused_window_title(self, timeout_sec: float) -> str | None:
                self.calls.append(("get_focused_window_title", (timeout_sec,)))
                now[0] += 0.25  # Exceeds 0.10s deadline
                return "SlowApp"

        reader = _SlowAXReader(doc_text="hello world", selected_range=(5, 0))
        logger_to = logging.getLogger("test.ax_context.timeout")
        with self.assertLogs(logger_to, level="WARNING") as cm:
            ctx = capture_cursor_context(
                reader=reader,
                timeout_sec=0.10,
                deadline_sec=0.10,
                clock=fake_clock,
                logger=logger_to,
            )

        self.assertEqual(ctx.skipped_reason, "timeout")
        self.assertEqual(ctx.window_title, "SlowApp")
        self.assertEqual(ctx.before_cursor, "")
        self.assertNotIn("get_selected_range", [name for name, _ in reader.calls])
        self.assertNotIn("get_string_for_range", [name for name, _ in reader.calls])
        self.assertIn("超时", "\n".join(cm.output))


class TestMacOSAXReaderAndPackaging(unittest.TestCase):
    def test_macos_ax_reader_sets_timeouts_reads_parameterized_range_and_window_title(self) -> None:
        timeouts: list[tuple[object, float]] = []
        param_ranges: list[tuple[int, int]] = []
        doc = "hello PyTorch world"

        sys_el = ("system",)
        app_el = ("app",)
        win_el = ("window",)
        focus_el = ("focus",)

        class _FakeAX:
            kAXFocusedUIElementAttribute = "AXFocusedUIElement"
            kAXFocusedApplicationAttribute = "AXFocusedApplication"
            kAXFocusedWindowAttribute = "AXFocusedWindow"
            kAXWindowAttribute = "AXWindow"
            kAXTitleAttribute = "AXTitle"
            kAXRoleAttribute = "AXRole"
            kAXSubroleAttribute = "AXSubrole"
            kAXSelectedTextRangeAttribute = "AXSelectedTextRange"
            kAXSelectedTextAttribute = "AXSelectedText"
            kAXNumberOfCharactersAttribute = "AXNumberOfCharacters"
            kAXStringForRangeParameterizedAttribute = "AXStringForRange"
            kAXValueAttribute = "AXValue"
            kAXValueCFRangeType = 4

            def AXIsProcessTrusted(self) -> bool:
                return True

            def AXUIElementCreateSystemWide(self) -> object:
                return sys_el

            def AXUIElementSetMessagingTimeout(self, el: object, sec: float) -> int:
                timeouts.append((el, sec))
                return 0

            def AXUIElementCopyAttributeValue(self, el: object, attr: str, _out: object) -> tuple[int, object]:
                table = {
                    (sys_el, "AXFocusedUIElement"): focus_el,
                    (sys_el, "AXFocusedApplication"): app_el,
                    (app_el, "AXFocusedWindow"): win_el,
                    (win_el, "AXTitle"): "demo.py — VS Code",
                    (focus_el, "AXRole"): "AXTextArea",
                    (focus_el, "AXSubrole"): None,
                    (focus_el, "AXSelectedTextRange"): ("ax_range", (6, 7)),
                    (focus_el, "AXNumberOfCharacters"): len(doc),
                }
                if (el, attr) in table and table[(el, attr)] is not None:
                    return 0, table[(el, attr)]
                return -25212, None

            def AXValueCreate(self, val_type: int, rng: object) -> object:
                assert val_type == 4
                return ("cf_range", rng)

            def AXValueGetValue(self, ax_val: object, val_type: int, _out: object) -> tuple[bool, object]:
                assert val_type == 4
                if isinstance(ax_val, tuple) and ax_val[0] == "ax_range":
                    # Simulate PyObjC 13.0 plain tuple return shape
                    return True, ax_val[1]
                return False, None

            def AXUIElementCopyParameterizedAttributeValue(
                self, el: object, attr: str, param: object, _out: object
            ) -> tuple[int, object]:
                if el == focus_el and attr == "AXStringForRange":
                    _, rng = param
                    loc, length = (rng.location, rng.length) if hasattr(rng, "location") else rng
                    param_ranges.append((int(loc), int(length)))
                    return 0, doc[int(loc) : int(loc) + int(length)]
                return -25202, None

        reader = MacOSAXReader(ax_module=_FakeAX(), secure_input_fn=lambda: False)
        ctx = capture_cursor_context(reader=reader, timeout_sec=0.12)

        self.assertEqual(ctx.window_title, "demo.py — VS Code")
        self.assertEqual(ctx.before_cursor, "hello ")
        self.assertEqual(ctx.selected_text, "PyTorch")
        self.assertEqual(ctx.after_cursor, " world")
        self.assertFalse(ctx.is_secure_field)
        self.assertTrue(any(el == sys_el and sec == 0.12 for el, sec in timeouts))
        self.assertTrue(any(el == focus_el and sec == 0.12 for el, sec in timeouts))
        self.assertTrue(any(el == app_el and sec == 0.12 for el, sec in timeouts))
        self.assertTrue(any(el == win_el and sec == 0.12 for el, sec in timeouts))
        self.assertEqual(param_ranges, [(0, 6), (13, 6), (6, 7)])
        self.assertIsInstance(is_secure_event_input_enabled(), bool)

    def test_flat_install_imports_cleanly_and_install_sh_copies_ax_context(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        install_sh = (repo_root / "install.sh").read_text(encoding="utf-8")
        self.assertIn('copy_file "$REPO_DIR/dictation/ax_context.py" "$DICTATION_DIR/ax_context.py"', install_sh)

        with tempfile.TemporaryDirectory() as tmp:
            flat_dir = Path(tmp) / "flat"
            flat_dir.mkdir()
            shutil.copy2(repo_root / "dictation" / "ax_context.py", flat_dir / "ax_context.py")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import ax_context; "
                        "assert ax_context.unpack_cf_range((3, 5)) == (3, 5); "
                        "assert isinstance(ax_context.CursorContext(), ax_context.CursorContext)"
                    ),
                ],
                cwd=str(flat_dir),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_app_py_wires_ax_context_secure_guards_and_safe_range_unpacking(self) -> None:
        import ast

        repo_root = Path(__file__).resolve().parent.parent
        app_src = (repo_root / "dictation" / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(app_src, filename="dictation/app.py")

        # 1. Dual import of dictation.ax_context / ax_context
        self.assertIn("import dictation.ax_context as _ax_context", app_src)
        self.assertIn("import ax_context as _ax_context", app_src)

        # 2. ax_selected_range delegates to extract_ax_range instead of buggy rng.location
        fn_map = {
            node.name: node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
        }
        self.assertIn("ax_selected_range", fn_map)
        sel_range_src = ast.get_source_segment(app_src, fn_map["ax_selected_range"]) or ""
        self.assertIn("extract_ax_range", sel_range_src)
        self.assertNotIn("rng.location", sel_range_src)

        # 3. track_paste checks secure field BEFORE calling ax_text
        track_src = ast.get_source_segment(app_src, fn_map["track_paste"]) or ""
        self.assertIn("should_skip_auto_learning", track_src)
        self.assertLess(track_src.index("should_skip_auto_learning"), track_src.index("ax_text("))

        # 4. check_pending_edit checks secure field BEFORE calling ax_text
        check_src = ast.get_source_segment(app_src, fn_map["check_pending_edit"]) or ""
        self.assertIn("is_secure_focused_element", check_src)
        self.assertLess(check_src.index("is_secure_focused_element"), check_src.index("ax_text("))

        # 5. _run_dictation_job forwards cursor_context into postprocess_utterance
        run_src = ast.get_source_segment(app_src, fn_map["_run_dictation_job"]) or ""
        self.assertIn("cursor_context=job.cursor_context", run_src)


class TestLazyLoaderThreadSafety(unittest.TestCase):
    def test_concurrent_is_secure_event_input_enabled_never_observes_uninitialized_none(self) -> None:
        import dictation.ax_context as ax_ctx

        orig_fn = ax_ctx._CARBON_SECURE_FN
        orig_attempted = ax_ctx._CARBON_LOAD_ATTEMPTED

        def _restore() -> None:
            ax_ctx._CARBON_SECURE_FN = orig_fn
            ax_ctx._CARBON_LOAD_ATTEMPTED = orig_attempted

        self.addCleanup(_restore)
        ax_ctx._CARBON_SECURE_FN = None
        ax_ctx._CARBON_LOAD_ATTEMPTED = False

        in_cdll = threading.Event()
        release_cdll = threading.Event()
        cdll_calls = 0

        class _FakeCarbonFn:
            argtypes: list[object] = []
            restype: object = None

            def __call__(self) -> int:
                return 1

        class _FakeCarbonLib:
            IsSecureEventInputEnabled = _FakeCarbonFn()

        def _slow_cdll(_path: str) -> object:
            nonlocal cdll_calls
            cdll_calls += 1
            in_cdll.set()
            release_cdll.wait(timeout=2.0)
            return _FakeCarbonLib()

        results: list[bool] = []
        results_lock = threading.Lock()
        peer_started = threading.Barrier(4)

        def _first_caller() -> None:
            res = ax_ctx.is_secure_event_input_enabled()
            with results_lock:
                results.append(res)

        def _peer_caller() -> None:
            peer_started.wait(timeout=2.0)
            res = ax_ctx.is_secure_event_input_enabled()
            with results_lock:
                results.append(res)

        with mock.patch.object(ax_ctx.sys, "platform", "darwin"), mock.patch.object(
            ax_ctx.ctypes, "CDLL", side_effect=_slow_cdll
        ):
            t1 = threading.Thread(target=_first_caller)
            t1.start()
            self.assertTrue(in_cdll.wait(timeout=2.0))

            peers = [threading.Thread(target=_peer_caller) for _ in range(4)]
            for t in peers:
                t.start()
            # Give peers time to reach the lazy-load fast path while t1 is still inside CDLL.
            threading.Event().wait(0.05)
            release_cdll.set()

            t1.join(timeout=2.0)
            for t in peers:
                t.join(timeout=2.0)

        self.assertEqual(cdll_calls, 1)
        self.assertEqual(len(results), 5)
        self.assertTrue(all(results), msg=f"concurrent callers observed False during CDLL init: {results}")

    def test_concurrent_macos_ax_reader_lazy_import_never_observes_none(self) -> None:
        import builtins

        reader = MacOSAXReader(secure_input_fn=lambda: False)
        in_import = threading.Event()
        release_import = threading.Event()
        import_calls = 0
        real_import = builtins.__import__

        class _FakeAXModule:
            @staticmethod
            def AXIsProcessTrusted() -> bool:
                return True

        def _slow_import(name: str, *args: object, **kwargs: object) -> object:
            nonlocal import_calls
            if name == "ApplicationServices":
                import_calls += 1
                in_import.set()
                release_import.wait(timeout=2.0)
                return _FakeAXModule()
            return real_import(name, *args, **kwargs)

        results: list[bool] = []
        results_lock = threading.Lock()
        peer_started = threading.Barrier(4)

        def _first_caller() -> None:
            res = reader.is_process_trusted()
            with results_lock:
                results.append(res)

        def _peer_caller() -> None:
            peer_started.wait(timeout=2.0)
            res = reader.is_process_trusted()
            with results_lock:
                results.append(res)

        with mock.patch.object(builtins, "__import__", side_effect=_slow_import):
            t1 = threading.Thread(target=_first_caller)
            t1.start()
            self.assertTrue(in_import.wait(timeout=2.0))

            peers = [threading.Thread(target=_peer_caller) for _ in range(4)]
            for t in peers:
                t.start()
            threading.Event().wait(0.05)
            release_import.set()

            t1.join(timeout=2.0)
            for t in peers:
                t.join(timeout=2.0)

        self.assertEqual(import_calls, 1)
        self.assertEqual(len(results), 5)
        self.assertTrue(all(results), msg=f"concurrent callers observed False during AX import: {results}")


if __name__ == "__main__":
    unittest.main()
