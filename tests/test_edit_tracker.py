"""Unit tests for Issue #36 multi-checkpoint post-paste edit tracking."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from core.textproc import Learner, add_hotword_to_file, add_replacement_to_file, extract_corrections
from dictation.edit_tracker import DEFAULT_LEARN_CHECK_DELAYS, PasteCheckStatus, PasteEditTracker

_HAS_PYPINYIN = importlib.util.find_spec("pypinyin") is not None


class TestPasteEditTracker(unittest.TestCase):
    def test_default_check_delays_include_early_chat_checkpoints(self) -> None:
        self.assertEqual(DEFAULT_LEARN_CHECK_DELAYS, (3.0, 10.0, 30.0, 120.0))

    @unittest.skipUnless(_HAS_PYPINYIN, "pypinyin not installed in this interpreter")
    def test_early_checkpoint_captures_edit_before_chat_send_and_never_double_counts(self) -> None:
        tracker = PasteEditTracker()
        fake_el = object()
        state = {"text": "帮我看看克劳德的配置"}

        seq = tracker.start(fake_el, "帮我看看克劳德的配置", state["text"], bundle_id="com.tencent.xinWeChat")
        self.assertIsNotNone(seq)

        # 3s checkpoint: user has fixed typo to "Claude" -> buffered (not yet prematurely committed).
        state["text"] = "帮我看看Claude的配置"
        r_3s = tracker.check(
            seq,
            read_text=lambda _el: state["text"],
            is_secure=lambda _el: False,
            extract_fn=extract_corrections,
            final=False,
        )
        self.assertEqual(r_3s.status, PasteCheckStatus.PENDING_EDIT)
        self.assertFalse(r_3s.ended)

        # User immediately hits Enter to send chat message at 5s -> input box clears!
        # 10s checkpoint sees empty box and flushes the buffered 3s correction!
        state["text"] = ""
        r_10s = tracker.check(
            seq,
            read_text=lambda _el: state["text"],
            is_secure=lambda _el: False,
            extract_fn=extract_corrections,
            final=False,
        )
        self.assertEqual(r_10s.status, PasteCheckStatus.CAPTURED)
        self.assertTrue(r_10s.ended)
        self.assertEqual(r_10s.corrections, (("克劳德", "Claude"),))
        self.assertIsNone(tracker.active_seq)

        # Later checkpoints (30s, 120s) and next Fn must be no-ops -> zero double counting!
        for is_final in (False, True):
            r_later = tracker.check(
                seq,
                read_text=lambda _el: state["text"],
                is_secure=lambda _el: False,
                extract_fn=extract_corrections,
                final=is_final,
            )
            self.assertEqual(r_later.status, PasteCheckStatus.INACTIVE)
            self.assertEqual(r_later.corrections, ())

        # Feed into Learner to verify exact single count.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hotwords = root / "hotwords.txt"
            replacements = root / "replacements.txt"
            learner = Learner(
                root / "learned.json",
                on_promote_hotword=lambda t: add_hotword_to_file(hotwords, t),
                on_promote_replacement=lambda w, r: add_replacement_to_file(replacements, w, r),
            )
            for wrong, right in r_10s.corrections:
                learner.observe(wrong, right)
            self.assertEqual(learner.data["candidates"]["克劳德\tClaude"]["count"], 1)

    @unittest.skipUnless(_HAS_PYPINYIN, "pypinyin not installed in this interpreter")
    def test_mid_typing_at_3s_does_not_poison_hotwords_and_commits_final_stable_word(self) -> None:
        tracker = PasteEditTracker()
        fake_el = object()
        state = {"text": "帮我打开 agent md 文件"}
        seq = tracker.start(fake_el, "帮我打开 agent md 文件", state["text"])

        # At 3s user is mid-keystroke ("agents.m") -> buffered only, NOT committed!
        state["text"] = "帮我打开 agents.m 文件"
        r_3s = tracker.check(
            seq,
            read_text=lambda _el: state["text"],
            is_secure=lambda _el: False,
            extract_fn=extract_corrections,
            final=False,
        )
        self.assertEqual(r_3s.status, PasteCheckStatus.PENDING_EDIT)
        self.assertFalse(r_3s.ended)

        # At 10s user finished typing "agents.md" -> replaces buffered partial with final word.
        state["text"] = "帮我打开 agents.md 文件"
        r_10s = tracker.check(
            seq,
            read_text=lambda _el: state["text"],
            is_secure=lambda _el: False,
            extract_fn=extract_corrections,
            final=False,
        )
        self.assertEqual(r_10s.status, PasteCheckStatus.PENDING_EDIT)
        self.assertFalse(r_10s.ended)

        # At 30s text is unchanged -> confirmed stable, commits ONLY "agents.md" (never "agents.m")!
        r_30s = tracker.check(
            seq,
            read_text=lambda _el: state["text"],
            is_secure=lambda _el: False,
            extract_fn=extract_corrections,
            final=False,
        )
        self.assertEqual(r_30s.status, PasteCheckStatus.CAPTURED)
        self.assertTrue(r_30s.ended)
        self.assertEqual(r_30s.corrections, (("agent md", "agents.md"),))

    @unittest.skipUnless(_HAS_PYPINYIN, "pypinyin not installed in this interpreter")
    def test_mid_edit_stays_active_until_user_finishes_typing_correction(self) -> None:
        tracker = PasteEditTracker()
        fake_el = object()
        state = {"text": "帮我看看克劳德的配置"}
        seq = tracker.start(fake_el, "帮我看看克劳德的配置", state["text"])

        # At 3s user deleted "克劳德" and is still typing "Claude" (pure deletion -> no correction yet).
        state["text"] = "帮我看看的配置"
        r_3s = tracker.check(
            seq,
            read_text=lambda _el: state["text"],
            is_secure=lambda _el: False,
            extract_fn=extract_corrections,
            final=False,
        )
        self.assertEqual(r_3s.status, PasteCheckStatus.PENDING_EDIT)
        self.assertFalse(r_3s.ended)

        # At 10s user finished typing "Claude" -> buffered.
        state["text"] = "帮我看看Claude的配置"
        r_10s = tracker.check(
            seq,
            read_text=lambda _el: state["text"],
            is_secure=lambda _el: False,
            extract_fn=extract_corrections,
            final=False,
        )
        self.assertEqual(r_10s.status, PasteCheckStatus.PENDING_EDIT)
        self.assertFalse(r_10s.ended)

        # On next Fn (final=True) -> committed immediately!
        r_fn = tracker.check(
            None,
            read_text=lambda _el: state["text"],
            is_secure=lambda _el: False,
            extract_fn=extract_corrections,
            final=True,
        )
        self.assertEqual(r_fn.status, PasteCheckStatus.CAPTURED)
        self.assertEqual(r_fn.corrections, (("克劳德", "Claude"),))
        self.assertTrue(r_fn.ended)

    def test_cleared_chat_box_secure_field_and_outside_change_terminate_safely(self) -> None:
        tracker = PasteEditTracker()
        fake_el = object()

        # 1. User hit Enter in chat app -> input box cleared -> ends immediately.
        seq1 = tracker.start(fake_el, "刚说的话", "刚说的话")
        r_clear = tracker.check(
            seq1,
            read_text=lambda _el: "",
            is_secure=lambda _el: False,
            extract_fn=lambda a, b: [],
            final=False,
        )
        self.assertEqual(r_clear.status, "cleared")
        self.assertTrue(r_clear.ended)
        self.assertIsNone(tracker.active_seq)

        # 2. Focus turned into secure field -> ends immediately without reading text.
        read_called = False

        def _should_not_read(_el):
            nonlocal read_called
            read_called = True
            return "secret"

        seq2 = tracker.start(fake_el, "普通文本", "普通文本")
        r_sec = tracker.check(
            seq2,
            read_text=_should_not_read,
            is_secure=lambda _el: True,
            extract_fn=lambda a, b: [],
            final=False,
        )
        self.assertEqual(r_sec.status, "secure_skipped")
        self.assertTrue(r_sec.ended)
        self.assertFalse(read_called)

        # 3. Prefix/suffix outside pasted region changed -> ends immediately.
        seq3 = tracker.start(fake_el, "中间词", "前缀 中间词 后缀")
        r_out = tracker.check(
            seq3,
            read_text=lambda _el: "改了前缀 中间词 后缀",
            is_secure=lambda _el: False,
            extract_fn=lambda a, b: [],
            final=False,
        )
        self.assertEqual(r_out.status, "outside_changed")
        self.assertTrue(r_out.ended)

        # 4. Unchanged at final checkpoint -> ends cleanly.
        seq4 = tracker.start(fake_el, "一直没改", "一直没改")
        r_final = tracker.check(
            seq4,
            read_text=lambda _el: "一直没改",
            is_secure=lambda _el: False,
            extract_fn=lambda a, b: [],
            final=True,
        )
        self.assertEqual(r_final.status, "unchanged")
        self.assertTrue(r_final.ended)
        self.assertIsNone(tracker.active_seq)

    def test_standalone_flat_install_layout_imports_edit_tracker_cleanly(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            install_dir = Path(tmp) / "installed_dictation"
            install_dir.mkdir()
            shutil.copy2(repo_root / "dictation" / "edit_tracker.py", install_dir / "edit_tracker.py")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import edit_tracker; "
                        "t = edit_tracker.PasteEditTracker(); "
                        "seq = t.start(object(), 'abc', 'abc'); "
                        "assert seq == 1"
                    ),
                ],
                cwd=str(install_dir),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_app_wiring_multi_checkpoint_memory_soft_hints_and_asr_cap(self) -> None:
        import importlib.util as _iu
        if _iu.find_spec("numpy") is None or _iu.find_spec("pypinyin") is None:
            self.skipTest("numpy and pypinyin required for dictation/app.py wiring test")

        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            harness = f"""
import importlib.util, os, sys, types
from pathlib import Path
import numpy as np

tmp_home = Path({str(tmp)!r})
os.environ["HOME"] = str(tmp_home)
os.environ["QWEN_ASR_SERVER_DISABLE"] = "1"

# Lightweight stubs for macOS AppKit / Quartz / ApplicationServices / PyObjCTools
scheduled = []
class _FakeAppHelper:
    @staticmethod
    def callLater(delay, fn, *args, **kwargs):
        scheduled.append((delay, lambda: fn(*args, **kwargs)))
    @staticmethod
    def callAfter(fn, *args, **kwargs):
        fn(*args, **kwargs)

pyobjc_pkg = types.ModuleType("PyObjCTools")
pyobjc_pkg.AppHelper = _FakeAppHelper
sys.modules["PyObjCTools"] = pyobjc_pkg

appkit = types.ModuleType("AppKit")
for name in (
    "NSApplication", "NSApplicationActivationPolicyAccessory", "NSBackingStoreBuffered",
    "NSColor", "NSEvent", "NSFont", "NSFontWeightMedium", "NSImage", "NSMakeRect",
    "NSMenu", "NSMenuItem", "NSMouseInRect", "NSPanel", "NSPasteboard",
    "NSPasteboardItem", "NSPasteboardTypeString", "NSScreen", "NSStatusBar",
    "NSStatusWindowLevel", "NSTextField", "NSVariableStatusItemLength", "NSView",
    "NSWindowCollectionBehaviorCanJoinAllSpaces", "NSWindowCollectionBehaviorFullScreenAuxiliary",
    "NSWindowCollectionBehaviorStationary", "NSWindowStyleMaskBorderless",
    "NSWindowStyleMaskNonactivatingPanel", "NSWorkspace",
):
    setattr(appkit, name, type(name, (), {{}}))
sys.modules["AppKit"] = appkit

foundation = types.ModuleType("Foundation")
foundation.NSObject = object
sys.modules["Foundation"] = foundation

quartz = types.ModuleType("Quartz")
sys.modules["Quartz"] = quartz

ax_mod = types.ModuleType("ApplicationServices")
sys.modules["ApplicationServices"] = ax_mod

rec_mod = types.ModuleType("recorder")
rec_mod.HybridRecorder = object
rec_mod.RawRecorder = object
rec_mod.release_warm_vp = lambda: None
sys.modules["recorder"] = rec_mod

sys.path.insert(0, {str(repo_root)!r})
_orig_out, _orig_err = sys.stdout, sys.stderr
spec = importlib.util.spec_from_file_location("dictation_app_test", {str(repo_root / "dictation" / "app.py")!r})
app_mod = importlib.util.module_from_spec(spec)
sys.modules["dictation_app_test"] = app_mod
try:
    spec.loader.exec_module(app_mod)
finally:
    sys.stdout, sys.stderr = _orig_out, _orig_err

# Seed 100 static hotwords (> 80 cap) + auto section
cfg = tmp_home / ".config" / "qwen-dictation"
cfg.mkdir(parents=True, exist_ok=True)
static_lines = [f"ManualTerm{{i}}" for i in range(95)]
(cfg / "hotwords.txt").write_text(
    "\\n".join(static_lines) + f"\\n\\n{{app_mod.AUTO_SECTION}}\\nAutoTrackedTerm\\n",
    encoding="utf-8",
)
(cfg / "replacements.txt").write_text("", encoding="utf-8")

# Stub HUD and macOS hooks
class _FakeHUD:
    def __init__(self): self.flashes = []
    def show(self, *a, **kw): return 1
    def hide(self): pass
    def flash(self, msg, *a, **kw): self.flashes.append(msg)

app_mod.HUD = _FakeHUD
app_mod.frontmost_bundle_id = lambda: "com.tencent.xinWeChat"
app_mod.frontmost_app_name = lambda: "WeChat"
app_mod.ax_enable_for_frontmost_app = lambda: None
app_mod.is_secure_event_input_enabled = lambda: False
app_mod.is_secure_focused_element = lambda *a, **kw: False
app_mod.should_skip_auto_learning = lambda **kw: (False, None)
app_mod.input_target = lambda: (True, "ok")
app_mod.can_post_paste_event = lambda: True
app_mod.paste_text = lambda t: None
app_mod.copy_text = lambda t: None

fake_el = object()
field_state = {{"text": ""}}
app_mod.ax_focused_element = lambda: fake_el
app_mod.ax_text = lambda _el: field_state["text"]

d = app_mod.Dictation()

# 1. Finalize utterance 1 in WeChat "医生群" -> recorded in short-term memory & hits AutoTrackedTerm!
d.pending = 1
d.on_result(
    "医生说准备做麻醉，顺便看 AutoTrackedTerm",
    "医生说准备做麻醉，顺便看 AutoTrackedTerm",
    memory_ctx=app_mod.MemoryContext(
        bundle_id="com.tencent.xinWeChat",
        app_name="WeChat",
        window_title="医生群",
        is_secure=False,
    ),
)
assert d.recent_memory.get_recent(bundle_id="com.tencent.xinWeChat", window_title="医生群") == [
    "医生说准备做麻醉，顺便看 AutoTrackedTerm"
]
assert d.learner.data["auto_hotwords"]["autotrackedterm"]["hits"] == 1

# Secure utterance MUST NOT be recorded in memory AND MUST NOT increment hotword hits!
d.pending = 1
d.on_result(
    "secret-password AutoTrackedTerm",
    "secret-password AutoTrackedTerm",
    memory_ctx=app_mod.MemoryContext(
        bundle_id="com.tencent.xinWeChat",
        app_name="WeChat",
        window_title="医生群",
        is_secure=True,
    ),
)
assert len(d.recent_memory.get_recent(bundle_id="com.tencent.xinWeChat", window_title="医生群")) == 1
assert d.learner.data["auto_hotwords"]["autotrackedterm"]["hits"] == 1

# 2. Track paste schedules all 4 checkpoints (3s, 10s, 30s, 120s); edit at 3s confirmed at 10s without double-count!
scheduled.clear()
field_state["text"] = "帮我看看克劳德的配置"
d.track_paste("帮我看看克劳德的配置")
delays = [delay for delay, _ in scheduled]
assert delays == [3.0, 10.0, 30.0, 120.0], delays
field_state["text"] = "帮我看看Claude的配置"
for _, cb in scheduled:
    cb()
assert d.learner.data["candidates"]["克劳德\\tClaude"]["count"] == 1
assert "Claude" in app_mod.load_hotwords_file(cfg / "hotwords.txt")

# 3. _run_dictation_job caps local ASR hotwords to 80 while cloud LLM keeps full hotwords,
#    AND forwards recent_history + correction_hints!
captured_vad = {{}}
captured_post = {{}}
class _FakeGuard:
    intercepted = False
    intercept_reason = None
    raw_text = "先全码然后再注射"
d.vad_guard.transcribe_with_guards = lambda audio, sr, **kw: (captured_vad.update(kw) or _FakeGuard())
def _fake_post(raw_text, **kw):
    captured_post.update(kw)
    return app_mod._postprocess.PostprocessResult(
        raw_text=raw_text, cleaned_text=raw_text, final_text="先全麻，然后再注射", used_llm=True
    )
app_mod.postprocess_utterance = _fake_post

job = app_mod._ASRJob(
    audio=np.zeros(16000, dtype=np.float32),
    sr=16000,
    app_name="WeChat",
    bundle_id="com.tencent.xinWeChat",
    llm_enabled=True,
    cursor_context=app_mod.CursorContext(window_title="医生群", is_secure_field=False),
)
d._run_dictation_job(object(), job)
assert len(captured_vad["hotwords"]) == app_mod.DEFAULT_MAX_ASR_HOTWORDS, len(captured_vad["hotwords"])
assert len(captured_post["hotwords"]) > app_mod.DEFAULT_MAX_ASR_HOTWORDS, len(captured_post["hotwords"])
assert "Claude" in captured_post["hotwords"], captured_post["hotwords"]
assert captured_post["recent_history"] == ["医生说准备做麻醉，顺便看 AutoTrackedTerm"], captured_post
assert ("克劳德", "Claude") in captured_post["correction_hints"], captured_post
print("APP_WIRING_35_36_OK")
"""
            proc = subprocess.run(
                [sys.executable, "-c", harness],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertIn("APP_WIRING_35_36_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
