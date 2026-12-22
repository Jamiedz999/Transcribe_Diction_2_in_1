"""Tests for macOS CoreAudio output mute guard and recording mute lifecycle (#27)."""
from __future__ import annotations

import ctypes
import importlib.util
import json
import logging
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest

from dictation.output_mute import (
    AudioObjectPropertyAddress,
    CoreAudioMuteBackend,
    K_AUDIO_DEVICE_PROPERTY_MUTE,
    K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE,
    K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
    K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
    K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
    K_AUDIO_OBJECT_SYSTEM_OBJECT,
    OutputMuteError,
    OutputMuteGuard,
)


class FakeMuteBackend:
    """In-memory system-boundary fake for OutputMuteBackend."""

    def __init__(
        self,
        *,
        default_device: int | None = 71,
        device_elements: dict[int, tuple[int, ...]] | None = None,
        mute_states: dict[tuple[int, int], bool] | None = None,
        fail_get_default: Exception | None = None,
        fail_get_mute: dict[tuple[int, int], Exception] | None = None,
        fail_set_mute: dict[tuple[int, int, bool], Exception] | None = None,
    ) -> None:
        self.default_device = default_device
        self.device_elements: dict[int, tuple[int, ...]] = (
            dict(device_elements) if device_elements is not None else {71: (0,)}
        )
        self.mute_states: dict[tuple[int, int], bool] = (
            dict(mute_states) if mute_states is not None else {(71, 0): False}
        )
        self.fail_get_default = fail_get_default
        self.fail_get_mute = dict(fail_get_mute or {})
        self.fail_set_mute = dict(fail_set_mute or {})
        self.set_calls: list[tuple[int, int, bool]] = []

    def get_default_output_device(self) -> int | None:
        if self.fail_get_default is not None:
            raise self.fail_get_default
        return self.default_device

    def probe_mutable_elements(self, device_id: int) -> tuple[int, ...]:
        return self.device_elements.get(device_id, ())

    def get_mute(self, device_id: int, element: int) -> bool:
        err = self.fail_get_mute.get((device_id, element))
        if err is not None:
            raise err
        return self.mute_states[(device_id, element)]

    def set_mute(self, device_id: int, element: int, muted: bool) -> None:
        self.set_calls.append((device_id, element, muted))
        err = self.fail_set_mute.get((device_id, element, muted))
        if err is not None:
            raise err
        self.mute_states[(device_id, element)] = muted


class TestOutputMuteGuard(unittest.TestCase):
    def test_unmuted_output_is_muted_on_record_start_and_restored_on_stop(self) -> None:
        backend = FakeMuteBackend(default_device=71, device_elements={71: (0,)}, mute_states={(71, 0): False})
        guard = OutputMuteGuard(backend=backend, logger=logging.getLogger("test.output_mute.slice1"))

        self.assertFalse(guard.active)
        self.assertTrue(guard.mute_for_recording())
        self.assertTrue(guard.active)
        self.assertTrue(backend.mute_states[(71, 0)])

        self.assertTrue(guard.restore())
        self.assertFalse(guard.active)
        self.assertFalse(backend.mute_states[(71, 0)])
        self.assertEqual(backend.set_calls, [(71, 0, True), (71, 0, False)])

    def test_already_muted_output_remains_muted_after_restore(self) -> None:
        backend = FakeMuteBackend(default_device=71, device_elements={71: (0,)}, mute_states={(71, 0): True})
        guard = OutputMuteGuard(backend=backend, logger=logging.getLogger("test.output_mute.slice2"))

        self.assertTrue(guard.mute_for_recording())
        self.assertTrue(guard.active)
        self.assertTrue(backend.mute_states[(71, 0)])

        self.assertTrue(guard.restore())
        self.assertFalse(guard.active)
        self.assertTrue(backend.mute_states[(71, 0)])
        self.assertEqual(backend.set_calls, [])

    def test_rapid_double_mute_preserves_original_state_and_restore_is_idempotent(self) -> None:
        backend = FakeMuteBackend(default_device=71, device_elements={71: (0,)}, mute_states={(71, 0): False})
        guard = OutputMuteGuard(backend=backend, logger=logging.getLogger("test.output_mute.slice3"))

        # Rapid double start: second call must NOT snapshot the muted state as original!
        self.assertTrue(guard.mute_for_recording())
        self.assertTrue(backend.mute_states[(71, 0)])
        self.assertTrue(guard.mute_for_recording())
        self.assertTrue(backend.mute_states[(71, 0)])

        # First restore must still unmute back to False; repeated restores (cancel/quit/atexit) are no-ops.
        self.assertTrue(guard.restore())
        self.assertFalse(backend.mute_states[(71, 0)])
        self.assertFalse(guard.active)
        self.assertFalse(guard.restore())
        self.assertFalse(guard.restore())
        self.assertEqual(backend.set_calls, [(71, 0, True), (71, 0, False)])

        # Next recording cycle works cleanly after restore.
        self.assertTrue(guard.mute_for_recording())
        self.assertTrue(backend.mute_states[(71, 0)])
        self.assertTrue(guard.restore())
        self.assertFalse(backend.mute_states[(71, 0)])
        self.assertEqual(
            backend.set_calls,
            [(71, 0, True), (71, 0, False), (71, 0, True), (71, 0, False)],
        )

    def test_multi_channel_mute_preserves_per_channel_state_and_rolls_back_on_partial_failure(self) -> None:
        # 1. Partial original mute: ch1 unmuted, ch2 already muted -> only ch1 toggled and restored.
        backend = FakeMuteBackend(
            default_device=80,
            device_elements={80: (1, 2)},
            mute_states={(80, 1): False, (80, 2): True},
        )
        guard = OutputMuteGuard(backend=backend, logger=logging.getLogger("test.output_mute.slice4a"))
        self.assertTrue(guard.mute_for_recording())
        self.assertEqual(backend.mute_states, {(80, 1): True, (80, 2): True})
        self.assertTrue(guard.restore())
        self.assertEqual(backend.mute_states, {(80, 1): False, (80, 2): True})
        self.assertEqual(backend.set_calls, [(80, 1, True), (80, 1, False)])

        # 2. Failure halfway through muting ch2 rolls back ch1 and degrades gracefully without raising.
        fail_backend = FakeMuteBackend(
            default_device=80,
            device_elements={80: (1, 2)},
            mute_states={(80, 1): False, (80, 2): False},
            fail_set_mute={(80, 2, True): OutputMuteError("OSStatus=-50")},
        )
        test_logger = logging.getLogger("test.output_mute.slice4b")
        fail_guard = OutputMuteGuard(backend=fail_backend, logger=test_logger)
        with self.assertLogs(test_logger, level="WARNING") as cm:
            self.assertFalse(fail_guard.mute_for_recording())
        self.assertFalse(fail_guard.active)
        self.assertFalse(fail_backend.mute_states[(80, 1)])
        self.assertFalse(fail_backend.mute_states[(80, 2)])
        self.assertIn("-50", "\n".join(cm.output))

    def test_device_change_during_recording_logs_and_restores_original_device_without_touching_new_device(self) -> None:
        backend = FakeMuteBackend(
            default_device=71,
            device_elements={71: (0,), 85: (0,)},
            mute_states={(71, 0): False, (85, 0): False},
        )
        test_logger = logging.getLogger("test.output_mute.slice5a")
        guard = OutputMuteGuard(backend=backend, logger=test_logger)

        self.assertTrue(guard.mute_for_recording())
        self.assertTrue(backend.mute_states[(71, 0)])

        # Simulate headphones plugged in during recording (default output changes 71 -> 85).
        backend.default_device = 85
        with self.assertLogs(test_logger, level="INFO") as cm:
            self.assertTrue(guard.restore())

        self.assertFalse(guard.active)
        self.assertFalse(backend.mute_states[(71, 0)])
        self.assertFalse(backend.mute_states[(85, 0)])
        self.assertEqual(backend.set_calls, [(71, 0, True), (71, 0, False)])
        logs = "\n".join(cm.output)
        self.assertIn("71", logs)
        self.assertIn("85", logs)

        # Simulate unplugged original device whose restore fails: logs warning, clears active, never raises.
        backend2 = FakeMuteBackend(
            default_device=71,
            device_elements={71: (0,), 85: (0,)},
            mute_states={(71, 0): False, (85, 0): False},
            fail_set_mute={(71, 0, False): OutputMuteError("kAudioHardwareBadObjectError")},
        )
        guard2 = OutputMuteGuard(backend=backend2, logger=test_logger)
        self.assertTrue(guard2.mute_for_recording())
        backend2.default_device = 85
        with self.assertLogs(test_logger, level="WARNING") as cm2:
            self.assertFalse(guard2.restore())
        self.assertFalse(guard2.active)
        self.assertIn("kAudioHardwareBadObjectError", "\n".join(cm2.output))

    def test_unsupported_device_or_backend_failure_degrades_gracefully_with_logs(self) -> None:
        test_logger = logging.getLogger("test.output_mute.slice5b")

        # 1. No default output device
        b_none = FakeMuteBackend(default_device=None)
        g_none = OutputMuteGuard(backend=b_none, logger=test_logger)
        with self.assertLogs(test_logger, level="INFO"):
            self.assertFalse(g_none.mute_for_recording())
        self.assertFalse(g_none.active)

        # 2. Device does not support mute control
        b_unsup = FakeMuteBackend(default_device=99, device_elements={99: ()})
        g_unsup = OutputMuteGuard(backend=b_unsup, logger=test_logger)
        with self.assertLogs(test_logger, level="INFO"):
            self.assertFalse(g_unsup.mute_for_recording())
        self.assertFalse(g_unsup.active)

        # 3. Default device query raises
        b_err_dev = FakeMuteBackend(fail_get_default=OutputMuteError("device query failed"))
        g_err_dev = OutputMuteGuard(backend=b_err_dev, logger=test_logger)
        with self.assertLogs(test_logger, level="WARNING") as cm_dev:
            self.assertFalse(g_err_dev.mute_for_recording())
        self.assertFalse(g_err_dev.active)
        self.assertIn("device query failed", "\n".join(cm_dev.output))

        # 4. get_mute raises
        b_err_get = FakeMuteBackend(fail_get_mute={(71, 0): OutputMuteError("get mute failed")})
        g_err_get = OutputMuteGuard(backend=b_err_get, logger=test_logger)
        with self.assertLogs(test_logger, level="WARNING") as cm_get:
            self.assertFalse(g_err_get.mute_for_recording())
        self.assertFalse(g_err_get.active)
        self.assertIn("get mute failed", "\n".join(cm_get.output))

        # 5. restore failure on ch1 still attempts to restore ch2 and clears active state
        b_err_res = FakeMuteBackend(
            default_device=80,
            device_elements={80: (1, 2)},
            mute_states={(80, 1): False, (80, 2): False},
            fail_set_mute={(80, 1, False): OutputMuteError("ch1 restore failed")},
        )
        g_err_res = OutputMuteGuard(backend=b_err_res, logger=test_logger)
        self.assertTrue(g_err_res.mute_for_recording())
        with self.assertLogs(test_logger, level="WARNING") as cm_res:
            self.assertFalse(g_err_res.restore())
        self.assertFalse(g_err_res.active)
        self.assertFalse(b_err_res.mute_states[(80, 2)])
        self.assertIn("ch1 restore failed", "\n".join(cm_res.output))

    def test_concurrent_mute_and_restore_preserves_invariants(self) -> None:
        # Unmuted start: heavy concurrent start/stop never gets stuck muted after final restore.
        backend = FakeMuteBackend(default_device=71, device_elements={71: (0,)}, mute_states={(71, 0): False})
        guard = OutputMuteGuard(backend=backend, logger=logging.getLogger("test.output_mute.slice6a"))
        errors: list[Exception] = []

        def worker(idx: int) -> None:
            try:
                for step in range(40):
                    if (idx + step) % 2 == 0:
                        guard.mute_for_recording()
                    else:
                        guard.restore()
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        guard.restore()

        self.assertEqual(errors, [])
        self.assertFalse(guard.active)
        self.assertFalse(backend.mute_states[(71, 0)])

        # Originally muted start: concurrent calls NEVER unmute the device.
        muted_backend = FakeMuteBackend(default_device=71, device_elements={71: (0,)}, mute_states={(71, 0): True})
        muted_guard = OutputMuteGuard(backend=muted_backend, logger=logging.getLogger("test.output_mute.slice6b"))
        threads2 = [threading.Thread(target=lambda: [muted_guard.mute_for_recording(), muted_guard.restore()]) for _ in range(8)]
        for t in threads2:
            t.start()
        for t in threads2:
            t.join(timeout=5.0)
        muted_guard.restore()
        self.assertTrue(muted_backend.mute_states[(71, 0)])
        self.assertEqual(muted_backend.set_calls, [])


class FakeCoreAudioLib:
    """Pure-Python stand-in for macOS CoreAudio.framework ctypes CDLL."""

    def __init__(
        self,
        *,
        default_device: int = 71,
        has_mute: dict[tuple[int, int], bool] | None = None,
        settable_mute: dict[tuple[int, int], bool] | None = None,
        mute_values: dict[tuple[int, int], int] | None = None,
        default_device_status: int = 0,
        get_mute_status: int = 0,
        set_mute_status: int = 0,
    ) -> None:
        self.default_device = default_device
        self.has_mute = dict(has_mute if has_mute is not None else {(71, 0): True})
        self.settable_mute = dict(settable_mute if settable_mute is not None else {(71, 0): True})
        self.mute_values = dict(mute_values if mute_values is not None else {(71, 0): 0})
        self.default_device_status = default_device_status
        self.get_mute_status = get_mute_status
        self.set_mute_status = set_mute_status

    @staticmethod
    def _unwrap(arg: object) -> object:
        return getattr(arg, "_obj", arg)

    def AudioObjectHasProperty(self, obj_id: int, addr_ptr: object) -> int:
        addr = self._unwrap(addr_ptr)
        assert isinstance(addr, AudioObjectPropertyAddress)
        if addr.mSelector == K_AUDIO_DEVICE_PROPERTY_MUTE and addr.mScope == K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT:
            return 1 if self.has_mute.get((int(obj_id), int(addr.mElement)), False) else 0
        return 0

    def AudioObjectIsPropertySettable(self, obj_id: int, addr_ptr: object, out_settable: object) -> int:
        addr = self._unwrap(addr_ptr)
        out = self._unwrap(out_settable)
        assert isinstance(addr, AudioObjectPropertyAddress)
        if addr.mSelector == K_AUDIO_DEVICE_PROPERTY_MUTE and addr.mScope == K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT:
            out.value = 1 if self.settable_mute.get((int(obj_id), int(addr.mElement)), False) else 0
            return 0
        return -50

    def AudioObjectGetPropertyData(
        self,
        obj_id: int,
        addr_ptr: object,
        qual_size: int,
        qual_data: object,
        io_size: object,
        out_data: object,
    ) -> int:
        addr = self._unwrap(addr_ptr)
        size_obj = self._unwrap(io_size)
        data_obj = self._unwrap(out_data)
        assert isinstance(addr, AudioObjectPropertyAddress)
        assert qual_size == 0 and qual_data is None
        if (
            int(obj_id) == K_AUDIO_OBJECT_SYSTEM_OBJECT
            and addr.mSelector == K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE
            and addr.mScope == K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL
            and addr.mElement == K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN
        ):
            if self.default_device_status != 0:
                return self.default_device_status
            size_obj.value = 4
            data_obj.value = self.default_device
            return 0
        if addr.mSelector == K_AUDIO_DEVICE_PROPERTY_MUTE and addr.mScope == K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT:
            if self.get_mute_status != 0:
                return self.get_mute_status
            size_obj.value = 4
            data_obj.value = self.mute_values[(int(obj_id), int(addr.mElement))]
            return 0
        return -50

    def AudioObjectSetPropertyData(
        self,
        obj_id: int,
        addr_ptr: object,
        qual_size: int,
        qual_data: object,
        in_size: object,
        in_data: object,
    ) -> int:
        addr = self._unwrap(addr_ptr)
        data_obj = self._unwrap(in_data)
        assert isinstance(addr, AudioObjectPropertyAddress)
        assert qual_size == 0 and qual_data is None
        size_val = int(in_size.value) if hasattr(in_size, "value") else int(in_size)
        assert size_val == 4
        if addr.mSelector == K_AUDIO_DEVICE_PROPERTY_MUTE and addr.mScope == K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT:
            if self.set_mute_status != 0:
                return self.set_mute_status
            self.mute_values[(int(obj_id), int(addr.mElement))] = int(data_obj.value)
            return 0
        return -50


class TestCoreAudioMuteBackend(unittest.TestCase):
    def test_struct_layout_and_fourcc_constants(self) -> None:
        self.assertEqual(ctypes.sizeof(AudioObjectPropertyAddress), 12)
        self.assertEqual(K_AUDIO_OBJECT_SYSTEM_OBJECT, 1)
        self.assertEqual(K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE, int.from_bytes(b"dOut", "big"))
        self.assertEqual(K_AUDIO_DEVICE_PROPERTY_MUTE, int.from_bytes(b"mute", "big"))
        self.assertEqual(K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL, int.from_bytes(b"glob", "big"))
        self.assertEqual(K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT, int.from_bytes(b"outp", "big"))
        self.assertEqual(K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN, 0)

    def test_prefers_master_element_zero_and_falls_back_to_channels_1_2(self) -> None:
        # 1. Master element 0 available & settable -> prefers (0,) even if channels 1,2 exist.
        lib_master = FakeCoreAudioLib(
            default_device=71,
            has_mute={(71, 0): True, (71, 1): True, (71, 2): True},
            settable_mute={(71, 0): True, (71, 1): True, (71, 2): True},
            mute_values={(71, 0): 0},
        )
        backend_master = CoreAudioMuteBackend(lib=lib_master)
        self.assertEqual(backend_master.get_default_output_device(), 71)
        self.assertEqual(backend_master.probe_mutable_elements(71), (0,))
        self.assertFalse(backend_master.get_mute(71, 0))
        backend_master.set_mute(71, 0, True)
        self.assertTrue(backend_master.get_mute(71, 0))
        self.assertEqual(lib_master.mute_values[(71, 0)], 1)
        backend_master.set_mute(71, 0, False)
        self.assertFalse(backend_master.get_mute(71, 0))

        # 2. Master element 0 missing -> falls back to channels (1, 2).
        lib_ch = FakeCoreAudioLib(
            default_device=72,
            has_mute={(72, 0): False, (72, 1): True, (72, 2): True},
            settable_mute={(72, 1): True, (72, 2): True},
            mute_values={(72, 1): 0, (72, 2): 0},
        )
        backend_ch = CoreAudioMuteBackend(lib=lib_ch)
        self.assertEqual(backend_ch.probe_mutable_elements(72), (1, 2))

        # 3. Master element 0 present but NOT settable -> falls back to channels (1, 2).
        lib_ro = FakeCoreAudioLib(
            default_device=73,
            has_mute={(73, 0): True, (73, 1): True, (73, 2): True},
            settable_mute={(73, 0): False, (73, 1): True, (73, 2): True},
            mute_values={(73, 1): 0, (73, 2): 0},
        )
        backend_ro = CoreAudioMuteBackend(lib=lib_ro)
        self.assertEqual(backend_ro.probe_mutable_elements(73), (1, 2))

        # 4. No settable elements -> empty tuple.
        lib_none = FakeCoreAudioLib(
            default_device=74,
            has_mute={(74, 0): True},
            settable_mute={(74, 0): False},
        )
        self.assertEqual(CoreAudioMuteBackend(lib=lib_none).probe_mutable_elements(74), ())

        # 5. Unknown default device (0) -> returns None.
        lib_zero = FakeCoreAudioLib(default_device=0)
        self.assertIsNone(CoreAudioMuteBackend(lib=lib_zero).get_default_output_device())

    def test_osstatus_errors_and_unavailable_framework_handling(self) -> None:
        lib_err_dev = FakeCoreAudioLib(default_device_status=560947818)
        with self.assertRaisesRegex(OutputMuteError, "560947818"):
            CoreAudioMuteBackend(lib=lib_err_dev).get_default_output_device()

        lib_err_get = FakeCoreAudioLib(get_mute_status=-50)
        with self.assertRaisesRegex(OutputMuteError, "-50"):
            CoreAudioMuteBackend(lib=lib_err_get).get_mute(71, 0)

        lib_err_set = FakeCoreAudioLib(set_mute_status=-10851)
        with self.assertRaisesRegex(OutputMuteError, "-10851"):
            CoreAudioMuteBackend(lib=lib_err_set).set_mute(71, 0, True)

        # Missing framework path degrades gracefully instead of crashing.
        missing = CoreAudioMuteBackend(framework_path="/nonexistent/CoreAudio.framework/CoreAudio")
        self.assertIsNone(missing.get_default_output_device())
        self.assertEqual(missing.probe_mutable_elements(71), ())
        guard = OutputMuteGuard(backend=missing, logger=logging.getLogger("test.output_mute.missing"))
        self.assertFalse(guard.mute_for_recording())
        self.assertFalse(guard.active)

    @unittest.skipUnless(sys.platform == "darwin", "macOS CoreAudio read-only probe")
    def test_live_macos_coreaudio_readonly_probe(self) -> None:
        # Read-only probe: NEVER calls set_mute on the host speakers.
        backend = CoreAudioMuteBackend()
        dev = backend.get_default_output_device()
        if dev is None:
            self.skipTest("No default output audio device present on host")
        self.assertIsInstance(dev, int)
        self.assertGreater(dev, 0)
        elems = backend.probe_mutable_elements(dev)
        self.assertIsInstance(elems, tuple)
        for el in elems:
            state = backend.get_mute(dev, el)
            self.assertIsInstance(state, bool)


class TestOutputMuteInstallAndAppWiring(unittest.TestCase):
    def test_standalone_flat_directory_imports_output_mute_cleanly(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            flat_dir = Path(tmp) / "standalone"
            flat_dir.mkdir()
            shutil.copy2(repo_root / "dictation" / "output_mute.py", flat_dir / "output_mute.py")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    (
                        f"import sys; sys.path.insert(0, {str(flat_dir)!r}); "
                        "import output_mute; "
                        "g = output_mute.OutputMuteGuard(); "
                        "assert g.active is False"
                    ),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_install_script_copies_output_mute_module_for_dictation(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        install_sh = (repo_root / "install.sh").read_text(encoding="utf-8")
        self.assertIn(
            'copy_file "$REPO_DIR/dictation/output_mute.py" "$DICTATION_DIR/output_mute.py"',
            install_sh,
        )

    @unittest.skipUnless(importlib.util.find_spec("numpy") is not None, "numpy required for app.py wiring test")
    def test_dictation_app_mute_lifecycle_menu_mutual_exclusion_and_streaming(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            harness = textwrap.dedent(
                f"""
                import json
                import os
                import sys
                import types
                from pathlib import Path

                repo_root = Path({str(repo_root)!r})
                sys.path.insert(0, str(repo_root))
                sys.path.insert(0, str(repo_root / "dictation"))

                # Stub system GUI/audio frameworks only (system boundary).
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
                        self.target = None
                        self.enabled = True
                        self.submenu = None
                    @classmethod
                    def alloc(cls):
                        return cls()
                    def initWithTitle_action_keyEquivalent_(self, title, action, key):
                        self.title = title
                        self.action = action
                        return self
                    def setTarget_(self, t):
                        self.target = t
                    def setState_(self, s):
                        self.state = int(s)
                    def setEnabled_(self, e):
                        self.enabled = bool(e)
                    def setSubmenu_(self, sm):
                        self.submenu = sm
                    def setTitle_(self, t):
                        self.title = t
                    @classmethod
                    def separatorItem(cls):
                        return cls("---")

                appkit = types.ModuleType("AppKit")
                for name in (
                    "NSApplication", "NSApplicationActivationPolicyAccessory",
                    "NSBackingStoreBuffered", "NSColor", "NSEvent", "NSFont",
                    "NSFontWeightMedium", "NSImage", "NSMakeRect", "NSMenu",
                    "NSMouseInRect", "NSPanel", "NSPasteboard", "NSPasteboardItem",
                    "NSPasteboardTypeString", "NSScreen", "NSStatusBar",
                    "NSStatusWindowLevel", "NSTextField", "NSVariableStatusItemLength",
                    "NSView", "NSWindowCollectionBehaviorCanJoinAllSpaces",
                    "NSWindowCollectionBehaviorFullScreenAuxiliary",
                    "NSWindowCollectionBehaviorStationary",
                    "NSWindowStyleMaskBorderless",
                    "NSWindowStyleMaskNonactivatingPanel", "NSWorkspace",
                ):
                    setattr(appkit, name, _DummyObj())
                appkit.NSMenuItem = _FakeMenuItem
                sys.modules["AppKit"] = appkit

                foundation = types.ModuleType("Foundation")
                class NSObject:
                    @classmethod
                    def alloc(cls):
                        return cls()
                    def init(self):
                        return self
                foundation.NSObject = NSObject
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

                # Stub hardware recorder module to observe ordering and streaming support.
                events = []
                recorder_state = {{"fail_raw_start": False, "cancel_on_start": False, "dictation": None}}
                vp_releases = []

                import numpy as np

                class FakeRawRecorder:
                    name = "原始麦克风(测试)"
                    sr = 48000
                    streaming_supported = True
                    def start(self):
                        events.append("raw_start")
                        if recorder_state["fail_raw_start"]:
                            raise RuntimeError("mic open failed")
                        if recorder_state["cancel_on_start"]:
                            recorder_state["dictation"].cancel_start = True
                    def read_new(self, cursor):
                        return np.zeros(0, dtype=np.float32), self.sr, cursor
                    def stop(self):
                        events.append("raw_stop")
                        return np.zeros(4800, dtype=np.float32), self.sr  # 0.1s (< MIN_RECORD_SEC)

                class FakeHybridRecorder(FakeRawRecorder):
                    name = "回声消除(测试)"
                    streaming_supported = False
                    def start(self):
                        events.append("hybrid_start")

                rec_mod = types.ModuleType("recorder")
                rec_mod.RawRecorder = FakeRawRecorder
                rec_mod.HybridRecorder = FakeHybridRecorder
                rec_mod.release_warm_vp = lambda: vp_releases.append("released")
                sys.modules["recorder"] = rec_mod

                _orig_stdout, _orig_stderr = sys.stdout, sys.stderr
                import dictation.app as app_mod
                sys.stdout, sys.stderr = _orig_stdout, _orig_stderr
                from dictation.output_mute import OutputMuteGuard

                class FakeBackend:
                    def __init__(self, muted=False):
                        self.muted = muted
                    def get_default_output_device(self):
                        return 71
                    def probe_mutable_elements(self, dev):
                        return (0,)
                    def get_mute(self, dev, el):
                        return self.muted
                    def set_mute(self, dev, el, muted):
                        events.append(f"set_mute:{{muted}}")
                        self.muted = muted

                # Instantiate Dictation with isolated fake speaker backend.
                app_mod.HUD = lambda: _DummyObj()
                d = app_mod.Dictation()
                app_mod.DICT = d
                recorder_state["dictation"] = d
                backend = FakeBackend(muted=False)
                d.output_mute = OutputMuteGuard(backend=backend, logger=app_mod.log)

                # 1. Default settings: auto_mute_output=True, echo_cancel=False, streaming_dictation=False.
                assert d.settings["auto_mute_output"] is True, d.settings
                assert d.settings["echo_cancel"] is False, d.settings
                assert d.settings["streaming_dictation"] is False, d.settings

                # Start recording in default whole-utterance mode -> mutes BEFORE raw_start, uses RawRecorder, no streaming!
                d.start_recording()
                assert backend.muted is True
                assert d.recording is True
                assert d.stream_session is None, "default mode must be pure whole-utterance (streaming off)"
                assert events == ["set_mute:True", "raw_start"], events

                # Stop recording -> stops recorder FIRST, then restores unmuted even on short clip!
                d.stop_recording()
                assert backend.muted is False
                assert d.recording is False
                assert events == ["set_mute:True", "raw_start", "raw_stop", "set_mute:False"], events

                # Opt-in streaming_dictation=True still works seamlessly alongside auto_mute_output=True!
                events.clear()
                d.settings["streaming_dictation"] = True
                d.start_recording()
                assert backend.muted is True
                assert d.stream_session is not None, "opt-in streaming must stay enabled with auto_mute_output=True"
                d.stop_recording()
                assert backend.muted is False
                d.settings["streaming_dictation"] = False

                # 2. Already muted before recording -> stays muted after stop!
                events.clear()
                backend.muted = True
                d.start_recording()
                assert backend.muted is True
                d.stop_recording()
                assert backend.muted is True
                assert events == ["raw_start", "raw_stop"], events

                # 3. Cancel during start -> restores output unmuted!
                events.clear()
                backend.muted = False
                recorder_state["cancel_on_start"] = True
                d.start_recording()
                recorder_state["cancel_on_start"] = False
                assert d.recording is False
                assert backend.muted is False
                assert events == ["set_mute:True", "raw_start", "raw_stop", "set_mute:False"], events

                # 4. Recorder start failure -> restores output unmuted!
                events.clear()
                backend.muted = False
                recorder_state["fail_raw_start"] = True
                d.start_recording()
                recorder_state["fail_raw_start"] = False
                assert d.recording is False
                assert backend.muted is False
                assert events == ["set_mute:True", "raw_start", "set_mute:False"], events

                # 5. Exit / restart while recording -> stop_services() restores output unmuted!
                events.clear()
                backend.muted = False
                d.start_recording()
                assert backend.muted is True
                d.stop_services()
                assert backend.muted is False
                assert events == ["set_mute:True", "raw_start", "set_mute:False"], events

                # 6. MenuController mutual exclusion + warm VP release + live mute restore.
                d.recording = False
                d.recorder = None
                controller = app_mod.MenuController.alloc().init()
                auto_item = _FakeMenuItem("录音时自动静音外放", "toggleAutoMuteOutput:", "")
                auto_item.setState_(1)
                ec_item = _FakeMenuItem("回声消除+降噪", "toggleEchoCancel:", "")
                ec_item.setState_(0)
                controller.auto_mute_item = auto_item
                controller.echo_cancel_item = ec_item

                # Simulate currently muted during recording, then user switches to echo_cancel:
                backend.muted = False
                d.output_mute.mute_for_recording()
                assert backend.muted is True
                controller.toggleEchoCancel_(ec_item)
                assert d.settings["echo_cancel"] is True
                assert d.settings["auto_mute_output"] is False
                assert ec_item.state == 1
                assert auto_item.state == 0
                assert backend.muted is False, "switching away from auto_mute must restore speaker immediately"

                # Persisted on disk:
                disk = json.loads(app_mod.SETTINGS_FILE.read_text(encoding="utf-8"))
                assert disk["echo_cancel"] is True and disk["auto_mute_output"] is False

                # Switch back to auto_mute_output -> turns off echo_cancel and calls release_warm_vp()!
                vp_releases.clear()
                controller.toggleAutoMuteOutput_(auto_item)
                assert d.settings["auto_mute_output"] is True
                assert d.settings["echo_cancel"] is False
                assert auto_item.state == 1
                assert ec_item.state == 0
                assert vp_releases == ["released"], vp_releases

                # Turn auto_mute_output OFF while muted -> immediately restores speaker!
                d.output_mute.mute_for_recording()
                assert backend.muted is True
                controller.toggleAutoMuteOutput_(auto_item)
                assert d.settings["auto_mute_output"] is False
                assert d.settings["echo_cancel"] is False
                assert auto_item.state == 0
                assert ec_item.state == 0
                assert backend.muted is False

                # With auto_mute_output OFF, recording does NOT mute the speaker.
                events.clear()
                d.start_recording()
                assert backend.muted is False
                assert events == ["raw_start"], events
                d.stop_recording()
                assert backend.muted is False
                assert events == ["raw_start", "raw_stop"], events

                # 7. AppDelegate.applicationWillTerminate_ restores muted speakers during active recording!
                d.settings["auto_mute_output"] = True
                events.clear()
                backend.muted = False
                d.start_recording()
                assert backend.muted is True
                app_delegate = app_mod.AppDelegate.alloc().init()
                app_delegate.applicationWillTerminate_(None)
                assert backend.muted is False, "applicationWillTerminate_ must restore speaker mute"

                # 8. Signal handler wired for SIGTERM/SIGINT restores muted speakers during active recording!
                import signal as _sig
                events.clear()
                backend.muted = False
                d.start_recording()
                assert backend.muted is True
                registered = {{}}
                exit_codes = []
                app_mod.install_shutdown_handlers(
                    d.stop_services,
                    signal_fn=lambda s, h: registered.setdefault(int(s), h),
                    exit_fn=lambda code: exit_codes.append(code),
                    logger=app_mod.log,
                )
                assert int(_sig.SIGTERM) in registered and int(_sig.SIGINT) in registered
                registered[int(_sig.SIGTERM)](int(_sig.SIGTERM), None)
                assert backend.muted is False, "SIGTERM handler must restore speaker mute"
                assert exit_codes == [128 + int(_sig.SIGTERM)], exit_codes

                # Verify menu item title, AppDelegate & signal handler wiring exist in app.py source.
                app_src = (repo_root / "dictation" / "app.py").read_text(encoding="utf-8")
                assert "录音时自动静音外放" in app_src
                assert "toggleAutoMuteOutput:" in app_src
                assert "applicationWillTerminate_" in app_src
                assert "setDelegate_" in app_src
                assert "install_shutdown_handlers" in app_src
                print("APP_WIRING_OK")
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
            self.assertIn("APP_WIRING_OK", proc.stdout)

    def test_install_shutdown_handlers_restores_mute_on_signals_and_real_sigterm(self) -> None:
        from dictation.output_mute import install_shutdown_handlers

        backend = FakeMuteBackend(default_device=71, device_elements={71: (0,)}, mute_states={(71, 0): False})
        guard = OutputMuteGuard(backend=backend, logger=logging.getLogger("test.output_mute.signals"))
        self.assertTrue(guard.mute_for_recording())
        self.assertTrue(backend.mute_states[(71, 0)])

        registered: dict[int, object] = {}
        exit_codes: list[int] = []
        shutdown_calls = 0

        def _on_shutdown() -> None:
            nonlocal shutdown_calls
            shutdown_calls += 1
            guard.restore()

        def _fake_signal(sig: int, handler: object) -> str:
            registered[int(sig)] = handler
            return f"prev_{int(sig)}"

        prev = install_shutdown_handlers(
            _on_shutdown,
            signal_fn=_fake_signal,
            exit_fn=exit_codes.append,
            logger=logging.getLogger("test.output_mute.signals"),
        )
        self.assertIn(int(signal.SIGTERM), registered)
        self.assertIn(int(signal.SIGINT), registered)
        self.assertEqual(prev[int(signal.SIGTERM)], f"prev_{int(signal.SIGTERM)}")

        # Trigger SIGTERM handler -> restores speaker mute and exits with 128 + SIGTERM.
        handler = registered[int(signal.SIGTERM)]
        assert callable(handler)
        handler(int(signal.SIGTERM), None)
        self.assertFalse(backend.mute_states[(71, 0)])
        self.assertFalse(guard.active)
        self.assertEqual(shutdown_calls, 1)
        self.assertEqual(exit_codes, [128 + int(signal.SIGTERM)])

        # Duplicate SIGINT firing after SIGTERM must not re-run shutdown callback.
        handler(int(signal.SIGINT), None)
        self.assertEqual(shutdown_calls, 1)
        self.assertEqual(exit_codes, [128 + int(signal.SIGTERM), 128 + int(signal.SIGINT)])

        # Real OS SIGTERM delivered to a child process with active OutputMuteGuard restores mute before exit.
        repo_root = Path(__file__).resolve().parent.parent
        child_code = textwrap.dedent(
            f"""
            import sys, time
            sys.path.insert(0, {str(repo_root)!r})
            from dictation.output_mute import OutputMuteGuard, install_shutdown_handlers

            class _Backend:
                muted = False
                def get_default_output_device(self): return 71
                def probe_mutable_elements(self, d): return (0,)
                def get_mute(self, d, e): return self.muted
                def set_mute(self, d, e, m):
                    self.muted = m
                    print(f"MUTE_STATE={{m}}", flush=True)

            b = _Backend()
            g = OutputMuteGuard(backend=b)
            g.mute_for_recording()
            install_shutdown_handlers(g.restore)
            print("READY", flush=True)
            while True:
                time.sleep(0.05)
            """
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", child_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert proc.stdout is not None
            lines_seen: list[str] = []
            for _ in range(5):
                line = proc.stdout.readline().strip()
                lines_seen.append(line)
                if line == "READY":
                    break
            self.assertIn("READY", lines_seen)
            proc.send_signal(signal.SIGTERM)
            out, err = proc.communicate(timeout=3.0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
        all_out = "\n".join(lines_seen) + "\n" + out
        self.assertEqual(proc.returncode, 128 + int(signal.SIGTERM), msg=f"out={all_out}\nerr={err}")
        self.assertIn("MUTE_STATE=True", all_out)
        self.assertIn("MUTE_STATE=False", all_out)


if __name__ == "__main__":
    unittest.main()
