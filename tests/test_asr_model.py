"""Tests for dictation ASR model switching, persistence, offline fallback, and rollback."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

from core.asr_server import ASRJobCoordinator, LocalASRServer, TranscribeRequest, probe_local_server
from dictation.asr_model import (
    ASR_MODEL_ENV_VAR,
    ASR_MODEL_SETTING_KEY,
    ASRModelSwitcher,
    MODEL_0_6B,
    MODEL_1_7B_8BIT,
    ModelSwitchOutcome,
    SwitchStatus,
    build_asr_model_menu_entries,
    is_asr_model_cached,
    persist_asr_model,
    resolve_asr_model,
    temporary_hf_online,
)
from dictation.postprocess import load_settings, toggle_setting


class TestASRModelResolutionAndMenu(unittest.TestCase):
    def test_resolution_precedence_and_atomic_persistence_preserves_other_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings_path = Path(tmp) / "settings.json"
            settings = load_settings(settings_path)

            # 1. Default without settings.json or env is 1.7B 8-bit.
            resolved_default = resolve_asr_model(settings, env={})
            self.assertEqual(resolved_default.model_id, MODEL_1_7B_8BIT)
            self.assertEqual(resolved_default.short_label, "1.7B 8-bit")
            self.assertFalse(resolved_default.env_override)

            # 2. Persist 0.6B atomically and verify it survives reload without disturbing toggles.
            toggle_setting(settings_path, settings, "llm_polish")
            persist_asr_model(settings_path, settings, MODEL_0_6B)
            reloaded = load_settings(settings_path)
            self.assertTrue(reloaded["llm_polish"])
            self.assertEqual(reloaded[ASR_MODEL_SETTING_KEY], MODEL_0_6B)

            resolved_persisted = resolve_asr_model(reloaded, env={})
            self.assertEqual(resolved_persisted.model_id, MODEL_0_6B)
            self.assertEqual(resolved_persisted.short_label, "0.6B")
            self.assertFalse(resolved_persisted.env_override)
            self.assertEqual(resolved_persisted.persisted_model, MODEL_0_6B)

            # 3. QWEN_DICTATION_MODEL env var overrides persisted selection.
            resolved_env = resolve_asr_model(reloaded, env={ASR_MODEL_ENV_VAR: MODEL_1_7B_8BIT})
            self.assertEqual(resolved_env.model_id, MODEL_1_7B_8BIT)
            self.assertEqual(resolved_env.short_label, "1.7B 8-bit")
            self.assertTrue(resolved_env.env_override)
            self.assertEqual(resolved_env.persisted_model, MODEL_0_6B)

    def test_build_asr_model_menu_entries_normal_env_override_and_switching(self) -> None:
        # Normal menu with 1.7B active.
        title, entries = build_asr_model_menu_entries(MODEL_1_7B_8BIT)
        self.assertEqual(title, "切换识别模型（当前：1.7B 8-bit）")
        self.assertEqual(len(entries), 2)
        self.assertTrue(entries[0].checked and entries[0].enabled)
        self.assertEqual(entries[0].model_id, MODEL_1_7B_8BIT)
        self.assertFalse(entries[1].checked)
        self.assertTrue(entries[1].enabled)
        self.assertEqual(entries[1].model_id, MODEL_0_6B)

        # Env override clearly shown in title and disables switching.
        env_title, env_entries = build_asr_model_menu_entries(MODEL_0_6B, env_override=True)
        self.assertIn("环境变量", env_title)
        self.assertIn("0.6B", env_title)
        self.assertIn(ASR_MODEL_ENV_VAR, env_entries[0].title)
        self.assertTrue(all(not e.enabled for e in env_entries))
        self.assertTrue(any(e.model_id == MODEL_0_6B and e.checked for e in env_entries))

        # Switching in progress disables menu items.
        sw_title, sw_entries = build_asr_model_menu_entries(MODEL_1_7B_8BIT, switching_to=MODEL_0_6B)
        self.assertIn("0.6B", sw_title)
        self.assertTrue(all(not e.enabled for e in sw_entries))

    def test_cache_detection_and_temporary_hf_online_restores_offline_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            local_dir = Path(tmp) / "local-model"
            local_dir.mkdir()
            self.assertFalse(
                is_asr_model_cached(
                    str(local_dir),
                    snapshot_download_fn=lambda **_kw: (_ for _ in ()).throw(FileNotFoundError()),
                )
            )
            # Partial cache (config.json only, no safetensors weights) must NOT count as complete cache.
            (local_dir / "config.json").write_text("{}", encoding="utf-8")
            self.assertFalse(is_asr_model_cached(str(local_dir), snapshot_download_fn=lambda **_kw: str(local_dir)))
            (local_dir / "model.safetensors").write_bytes(b"weights")
            self.assertTrue(is_asr_model_cached(str(local_dir)))

            self.assertTrue(is_asr_model_cached(MODEL_0_6B, snapshot_download_fn=lambda **_kw: str(local_dir)))
            self.assertFalse(
                is_asr_model_cached(
                    MODEL_0_6B,
                    snapshot_download_fn=lambda **_kw: (_ for _ in ()).throw(FileNotFoundError("not cached")),
                )
            )

        fake_hf = types.ModuleType("huggingface_hub")
        fake_hf_constants = types.ModuleType("huggingface_hub.constants")
        fake_hf_constants.HF_HUB_OFFLINE = True  # type: ignore[attr-defined]
        fake_hf_constants.TRANSFORMERS_OFFLINE = True  # type: ignore[attr-defined]
        fake_hf.constants = fake_hf_constants  # type: ignore[attr-defined]

        with mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}, clear=False):
            with mock.patch.dict(
                sys.modules,
                {"huggingface_hub": fake_hf, "huggingface_hub.constants": fake_hf_constants},
            ):
                with self.assertRaises(RuntimeError):
                    with temporary_hf_online():
                        self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "0")
                        self.assertEqual(os.environ.get("TRANSFORMERS_OFFLINE"), "0")
                        self.assertFalse(fake_hf_constants.HF_HUB_OFFLINE)
                        self.assertFalse(fake_hf_constants.TRANSFORMERS_OFFLINE)
                        raise RuntimeError("simulated network error")

                # Restored cleanly even after exception.
                self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
                self.assertEqual(os.environ.get("TRANSFORMERS_OFFLINE"), "1")
                self.assertTrue(fake_hf_constants.HF_HUB_OFFLINE)
                self.assertTrue(fake_hf_constants.TRANSFORMERS_OFFLINE)


class TestASRModelHotSwapCoordinatorAndServer(unittest.TestCase):
    def test_hot_swap_unloads_old_loads_new_updates_server_and_persists_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings_path = root / "settings.json"
            discovery_path = root / "server.json"
            settings = load_settings(settings_path)

            events: list[str] = []
            statuses: list[str] = []
            completed: list[ModelSwitchOutcome] = []
            done_evt = threading.Event()
            offline_states_during_load: list[str | None] = []
            cached_models = {MODEL_1_7B_8BIT}

            def load_weights(model_id: str) -> str:
                offline_states_during_load.append(os.environ.get("HF_HUB_OFFLINE"))
                events.append(f"load:{model_id}")
                if model_id not in cached_models:
                    # Must have temporarily allowed online download.
                    if os.environ.get("HF_HUB_OFFLINE") != "0":
                        raise RuntimeError("OfflineModeIsEnabled")
                    cached_models.add(model_id)
                return f"weights:{model_id}"

            def unload_weights() -> None:
                events.append("unload")

            switcher_box: list[ASRModelSwitcher] = []
            coordinator = ASRJobCoordinator(
                load_model=lambda: load_weights(switcher_box[0].current_model),
                unload_model=unload_weights,
                idle_unload_sec=60.0,
                preload_on_start=True,
            )

            server = LocalASRServer(
                model=MODEL_1_7B_8BIT,
                coordinator=coordinator,
                transcribe_handler=lambda req, coord: {"text": coord.submit(lambda m: m).result(), "language": "zh"},
                port=0,
                discovery_path=discovery_path,
            )

            def on_complete(outcome: ModelSwitchOutcome) -> None:
                completed.append(outcome)
                done_evt.set()

            switcher = ASRModelSwitcher(
                initial_model=MODEL_1_7B_8BIT,
                env_override=False,
                coordinator=coordinator,
                load_model_fn=load_weights,
                settings_path=settings_path,
                settings=settings,
                is_recording_fn=lambda: False,
                is_cached_fn=lambda mid: mid in cached_models,
                on_model_activated=server.set_model,
                on_status=statuses.append,
                on_complete=on_complete,
            )
            switcher_box.append(switcher)

            with mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}, clear=False):
                coordinator.start()
                server.start()
                try:
                    self.assertTrue(coordinator.wait_until_loaded(timeout=2.0))
                    health_before = probe_local_server(server_url=server.base_url)
                    self.assertIsNotNone(health_before)
                    assert health_before is not None
                    self.assertEqual(health_before.model, MODEL_1_7B_8BIT)

                    # Switch to uncached 0.6B -> downloads online temporarily, unloads old, updates server + settings.
                    immediate, fut = switcher.request_switch(MODEL_0_6B)
                    self.assertEqual(immediate.status, "started")
                    self.assertIn("下载/加载模型中", immediate.message)
                    self.assertIsNotNone(fut)
                    assert fut is not None
                    self.assertEqual(fut.result(timeout=3.0), f"weights:{MODEL_0_6B}")
                    self.assertTrue(done_evt.wait(timeout=2.0))

                    # Old model unloaded BEFORE new model loaded.
                    self.assertEqual(events, [f"load:{MODEL_1_7B_8BIT}", "unload", f"load:{MODEL_0_6B}"])
                    self.assertEqual(offline_states_during_load[-1], "0")
                    self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")

                    self.assertEqual(completed[0].status, "switched")
                    self.assertTrue(completed[0].downloaded)
                    self.assertEqual(switcher.current_model, MODEL_0_6B)

                    # Persisted atomically to settings.json.
                    self.assertEqual(load_settings(settings_path)[ASR_MODEL_SETTING_KEY], MODEL_0_6B)

                    # LocalASRServer /health and server.json discovery file updated in sync.
                    health_after = probe_local_server(server_url=server.base_url)
                    self.assertIsNotNone(health_after)
                    assert health_after is not None
                    self.assertEqual(health_after.model, MODEL_0_6B)
                    self.assertTrue(health_after.model_loaded)
                    discovery_data = json.loads(discovery_path.read_text(encoding="utf-8"))
                    self.assertEqual(discovery_data["model"], MODEL_0_6B)

                    # Coordinator now serves jobs using the new 0.6B weights.
                    self.assertEqual(
                        coordinator.submit(lambda m: m).result(timeout=2.0),
                        f"weights:{MODEL_0_6B}",
                    )
                finally:
                    server.stop()
                    coordinator.stop()

    def test_failed_switch_rolls_back_to_previous_model_and_preserves_settings_and_server(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings_path = root / "settings.json"
            discovery_path = root / "server.json"
            settings = load_settings(settings_path)
            persist_asr_model(settings_path, settings, MODEL_1_7B_8BIT)

            events: list[str] = []
            completed: list[ModelSwitchOutcome] = []
            done_evt = threading.Event()

            def load_weights(model_id: str) -> str:
                events.append(f"load:{model_id}")
                if model_id == MODEL_0_6B:
                    raise ConnectionError("network unreachable")
                return f"weights:{model_id}"

            coordinator = ASRJobCoordinator(
                load_model=lambda: load_weights(MODEL_1_7B_8BIT),
                unload_model=lambda: events.append("unload"),
                idle_unload_sec=60.0,
                preload_on_start=True,
            )
            server = LocalASRServer(
                model=MODEL_1_7B_8BIT,
                coordinator=coordinator,
                transcribe_handler=lambda req, coord: {"text": "ok", "language": "zh"},
                port=0,
                discovery_path=discovery_path,
            )

            def on_complete(outcome: ModelSwitchOutcome) -> None:
                completed.append(outcome)
                done_evt.set()

            switcher = ASRModelSwitcher(
                initial_model=MODEL_1_7B_8BIT,
                env_override=False,
                coordinator=coordinator,
                load_model_fn=load_weights,
                settings_path=settings_path,
                settings=settings,
                is_recording_fn=lambda: False,
                is_cached_fn=lambda mid: mid == MODEL_1_7B_8BIT,
                on_model_activated=server.set_model,
                on_complete=on_complete,
            )

            with mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}, clear=False):
                coordinator.start()
                server.start()
                try:
                    self.assertTrue(coordinator.wait_until_loaded(timeout=2.0))
                    immediate, fut = switcher.request_switch(MODEL_0_6B)
                    self.assertEqual(immediate.status, "started")
                    assert fut is not None
                    with self.assertRaises(ConnectionError):
                        fut.result(timeout=3.0)
                    self.assertTrue(done_evt.wait(timeout=2.0))

                    # Offline mode restored, old model rolled back and still usable.
                    self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
                    self.assertEqual(
                        events,
                        [f"load:{MODEL_1_7B_8BIT}", "unload", f"load:{MODEL_0_6B}", f"load:{MODEL_1_7B_8BIT}"],
                    )
                    self.assertEqual(completed[0].status, SwitchStatus.FAILED)
                    self.assertTrue(completed[0].rolled_back)
                    self.assertEqual(completed[0].active_model, MODEL_1_7B_8BIT)
                    self.assertIn("已回滚", completed[0].message)
                    self.assertEqual(switcher.current_model, MODEL_1_7B_8BIT)
                    self.assertFalse(switcher.is_switching)

                    # Settings and LocalASRServer remain on previous 1.7B model.
                    self.assertEqual(load_settings(settings_path)[ASR_MODEL_SETTING_KEY], MODEL_1_7B_8BIT)
                    self.assertEqual(server.model, MODEL_1_7B_8BIT)
                    self.assertTrue(coordinator.model_loaded)
                    self.assertEqual(
                        coordinator.submit(lambda m: m).result(timeout=2.0),
                        f"weights:{MODEL_1_7B_8BIT}",
                    )
                finally:
                    server.stop()
                    coordinator.stop()

    def test_dual_failure_reports_rollback_failure_honestly_and_server_rejects_mid_switch_requests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings_path = root / "settings.json"
            audio = root / "clip.wav"
            audio.write_bytes(b"RIFF")
            settings = load_settings(settings_path)

            entered_switch = threading.Event()
            release_switch = threading.Event()
            completed: list[ModelSwitchOutcome] = []
            done_evt = threading.Event()

            def load_weights(model_id: str) -> str:
                if model_id == MODEL_0_6B:
                    entered_switch.set()
                    release_switch.wait(timeout=3.0)
                    raise ConnectionError("offline")
                # Also fail rollback to verify honest reporting.
                raise RuntimeError("corrupt local weights")

            coordinator = ASRJobCoordinator(
                load_model=lambda: "initial-weights",
                unload_model=lambda: None,
                idle_unload_sec=60.0,
                preload_on_start=True,
            )
            server = LocalASRServer(
                model=MODEL_1_7B_8BIT,
                coordinator=coordinator,
                transcribe_handler=lambda req, coord: {"text": "ok", "language": "zh"},
                port=0,
            )
            switcher = ASRModelSwitcher(
                initial_model=MODEL_1_7B_8BIT,
                env_override=False,
                coordinator=coordinator,
                load_model_fn=load_weights,
                settings_path=settings_path,
                settings=settings,
                is_recording_fn=lambda: False,
                is_cached_fn=lambda _mid: False,
                on_complete=lambda outcome: (completed.append(outcome), done_evt.set()),
            )

            coordinator.start()
            server.start()
            try:
                self.assertTrue(coordinator.wait_until_loaded(timeout=2.0))
                _, fut = switcher.request_switch(MODEL_0_6B)
                assert fut is not None
                self.assertTrue(entered_switch.wait(timeout=2.0))

                # Mid-switch HTTP request must be rejected with 409 Conflict instead of running on mismatched weights.
                from core.asr_server import LocalASRServerError, transcribe_via_server

                with self.assertRaises(LocalASRServerError) as http_exc:
                    transcribe_via_server(server.base_url, audio_path=audio, model=MODEL_1_7B_8BIT)
                self.assertEqual(http_exc.exception.status_code, 409)
                self.assertIn("switch in progress", str(http_exc.exception))

                release_switch.set()
                with self.assertRaises(ConnectionError):
                    fut.result(timeout=3.0)
                self.assertTrue(done_evt.wait(timeout=2.0))

                self.assertEqual(completed[0].status, SwitchStatus.FAILED)
                self.assertFalse(completed[0].rolled_back)
                self.assertIn("回滚也失败", completed[0].message)
                self.assertNotIn("已回滚", completed[0].message)
                self.assertFalse(coordinator.model_loaded)
                self.assertFalse(coordinator.switching)
            finally:
                server.stop()
                coordinator.stop()

    def test_recording_env_override_and_noop_guards_block_switch_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings_path = Path(tmp) / "settings.json"
            settings = load_settings(settings_path)
            recording = {"active": True}
            load_calls: list[str] = []

            coordinator = ASRJobCoordinator(
                load_model=lambda: "m",
                unload_model=lambda: None,
                idle_unload_sec=60.0,
                preload_on_start=False,
            )
            coordinator.start()
            try:
                switcher = ASRModelSwitcher(
                    initial_model=MODEL_1_7B_8BIT,
                    env_override=False,
                    coordinator=coordinator,
                    load_model_fn=lambda mid: (load_calls.append(mid), mid)[1],
                    settings_path=settings_path,
                    settings=settings,
                    is_recording_fn=lambda: recording["active"],
                    is_cached_fn=lambda _mid: True,
                )

                # Blocked while recording.
                res_rec, fut_rec = switcher.request_switch(MODEL_0_6B)
                self.assertEqual(res_rec.status, "blocked_recording")
                self.assertIn("录音", res_rec.message)
                self.assertIsNone(fut_rec)
                self.assertEqual(load_calls, [])

                # Selecting already-active model is a no-op.
                recording["active"] = False
                res_noop, fut_noop = switcher.request_switch(MODEL_1_7B_8BIT)
                self.assertEqual(res_noop.status, "noop")
                self.assertIsNone(fut_noop)

                # Env-override switcher blocks menu switching.
                env_switcher = ASRModelSwitcher(
                    initial_model=MODEL_0_6B,
                    env_override=True,
                    coordinator=coordinator,
                    load_model_fn=lambda mid: (load_calls.append(mid), mid)[1],
                    settings_path=settings_path,
                    settings=settings,
                    is_recording_fn=lambda: False,
                    is_cached_fn=lambda _mid: True,
                )
                res_env, fut_env = env_switcher.request_switch(MODEL_1_7B_8BIT)
                self.assertEqual(res_env.status, "blocked_env")
                self.assertIn(ASR_MODEL_ENV_VAR, res_env.message)
                self.assertIsNone(fut_env)
                self.assertEqual(load_calls, [])
            finally:
                coordinator.stop()


if __name__ == "__main__":
    unittest.main()
