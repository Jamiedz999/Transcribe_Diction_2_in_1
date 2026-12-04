"""Tests for the loopback local ASR server, serialized coordinator, and client."""
from __future__ import annotations

import gc
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import weakref

from core.asr_server import (
    ASRJobCoordinator,
    LocalASRServer,
    LocalASRServerError,
    TranscribeRequest,
    probe_local_server,
    transcribe_via_server,
)


class TestASRJobCoordinator(unittest.TestCase):
    def test_serializes_dictation_and_cli_prioritizes_dictation_reuses_model_and_resets_idle(self) -> None:
        events: list[str] = []
        active = 0
        max_concurrent = 0
        state_lock = threading.Lock()
        load_calls = 0
        unload_calls = 0
        model_token: list[object] = []

        def load_model() -> object:
            nonlocal load_calls
            load_calls += 1
            obj = object()
            model_token.append(obj)
            events.append(f"load:{load_calls}")
            return obj

        def unload_model() -> None:
            nonlocal unload_calls
            unload_calls += 1
            events.append(f"unload:{unload_calls}")

        coordinator = ASRJobCoordinator(
            load_model=load_model,
            unload_model=unload_model,
            idle_unload_sec=0.18,
            preload_on_start=True,
        )
        coordinator.start()
        try:
            # Wait for initial preload.
            self.assertTrue(coordinator.wait_until_loaded(timeout=2.0))
            self.assertEqual(load_calls, 1)

            cli_started = threading.Event()
            release_cli = threading.Event()

            def cli_chunk_1(model: object) -> str:
                nonlocal active, max_concurrent
                with state_lock:
                    active += 1
                    max_concurrent = max(max_concurrent, active)
                self.assertIs(model, model_token[-1])
                events.append("cli-1-start")
                cli_started.set()
                release_cli.wait(timeout=2.0)
                events.append("cli-1-end")
                with state_lock:
                    active -= 1
                return "chunk1"

            def cli_chunk_2(model: object) -> str:
                nonlocal active, max_concurrent
                with state_lock:
                    active += 1
                    max_concurrent = max(max_concurrent, active)
                self.assertIs(model, model_token[-1])
                events.append("cli-2")
                with state_lock:
                    active -= 1
                return "chunk2"

            def live_dictation(model: object) -> str:
                nonlocal active, max_concurrent
                with state_lock:
                    active += 1
                    max_concurrent = max(max_concurrent, active)
                self.assertIs(model, model_token[-1])
                events.append("dictation")
                with state_lock:
                    active -= 1
                return "live"

            # Start CLI chunk 1, then queue CLI chunk 2 and live dictation while chunk 1 is running.
            f1 = coordinator.submit(cli_chunk_1, priority=1)
            self.assertTrue(cli_started.wait(timeout=2.0))
            f2 = coordinator.submit(cli_chunk_2, priority=1)
            f_dict = coordinator.submit(live_dictation, priority=0)
            release_cli.set()

            self.assertEqual(f1.result(timeout=2.0), "chunk1")
            self.assertEqual(f_dict.result(timeout=2.0), "live")
            self.assertEqual(f2.result(timeout=2.0), "chunk2")

            # Strictly serialized (never concurrent) and live dictation jumped ahead of cli-2.
            self.assertEqual(max_concurrent, 1)
            self.assertEqual(
                events,
                ["load:1", "cli-1-start", "cli-1-end", "dictation", "cli-2"],
            )
            # Single model load shared across both CLI and dictation.
            self.assertEqual(load_calls, 1)

            # A CLI request before idle expiry resets the idle timer (does not unload mid-activity).
            time.sleep(0.11)
            self.assertEqual(coordinator.submit(lambda m: "keepalive", priority=1).result(timeout=2.0), "keepalive")
            time.sleep(0.11)
            self.assertEqual(unload_calls, 0)
            self.assertTrue(coordinator.model_loaded)

            # After full idle period, model unloads cleanly.
            deadline = time.monotonic() + 1.5
            while coordinator.model_loaded and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertFalse(coordinator.model_loaded)
            self.assertEqual(unload_calls, 1)

            # An incoming external request after unload automatically reloads the model once.
            self.assertEqual(
                coordinator.submit(lambda m: m is model_token[-1], priority=1).result(timeout=2.0),
                True,
            )
            self.assertEqual(load_calls, 2)
            self.assertTrue(coordinator.model_loaded)
        finally:
            coordinator.stop()

    def test_exception_in_cli_job_does_not_crash_worker_or_subsequent_dictation(self) -> None:
        coordinator = ASRJobCoordinator(
            load_model=lambda: "shared-model",
            unload_model=lambda: None,
            idle_unload_sec=60.0,
            preload_on_start=False,
        )
        coordinator.start()
        try:
            def broken_job(_model: object) -> str:
                raise RuntimeError("corrupt audio")

            with self.assertRaisesRegex(RuntimeError, "corrupt audio"):
                coordinator.submit(broken_job, priority=1).result(timeout=2.0)

            self.assertEqual(
                coordinator.submit(lambda m: f"ok:{m}", priority=0).result(timeout=2.0),
                "ok:shared-model",
            )
        finally:
            coordinator.stop()

    def test_idle_unload_releases_model_reference_before_cleanup_and_stop_fails_pending_futures(self) -> None:
        class _DummyWeights:
            pass

        weight_refs: list[weakref.ReferenceType[_DummyWeights]] = []
        collected_during_unload = {"done": False}

        def load_model() -> _DummyWeights:
            w = _DummyWeights()
            weight_refs.append(weakref.ref(w))
            return w

        def unload_model() -> None:
            gc.collect()
            collected_during_unload["done"] = weight_refs[-1]() is None

        coordinator = ASRJobCoordinator(
            load_model=load_model,
            unload_model=unload_model,
            idle_unload_sec=0.12,
            preload_on_start=True,
        )
        coordinator.start()
        try:
            self.assertTrue(coordinator.wait_until_loaded(timeout=2.0))
            # touch_idle_timer() must keep the loaded model alive without submitting inference.
            time.sleep(0.07)
            coordinator.touch_idle_timer()
            time.sleep(0.07)
            self.assertTrue(coordinator.model_loaded)

            # Once truly idle, unload_model must run AFTER coordinator dropped its reference.
            deadline = time.monotonic() + 1.5
            while coordinator.model_loaded and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertFalse(coordinator.model_loaded)
            self.assertTrue(
                collected_during_unload["done"],
                "Coordinator still held a strong reference to model weights during unload_model()",
            )

            # Stopping while jobs are queued must fail pending futures instead of hanging callers.
            started = threading.Event()
            release = threading.Event()

            def blocking_job(_m: object) -> str:
                started.set()
                release.wait(timeout=2.0)
                return "first"

            f_running = coordinator.submit(blocking_job, priority=1)
            self.assertTrue(started.wait(timeout=2.0))
            f_queued = coordinator.submit(lambda _m: "never", priority=1)

            stopper = threading.Thread(target=coordinator.stop, kwargs={"timeout": 2.0})
            stopper.start()
            time.sleep(0.05)
            release.set()
            stopper.join(timeout=2.0)

            self.assertEqual(f_running.result(timeout=1.0), "first")
            with self.assertRaisesRegex(RuntimeError, "stopped"):
                f_queued.result(timeout=1.0)
        finally:
            coordinator.stop()


class TestLocalASRServerAndClient(unittest.TestCase):
    def test_rejects_non_loopback_bind_host_and_dns_rebinding_host_header(self) -> None:
        coordinator = ASRJobCoordinator(
            load_model=lambda: "m",
            unload_model=lambda: None,
            idle_unload_sec=60.0,
            preload_on_start=False,
        )
        with self.assertRaises(ValueError):
            LocalASRServer(
                model="moona3k/mlx-qwen3-asr-1.7b-8bit",
                coordinator=coordinator,
                transcribe_handler=lambda req, coord: {"text": "", "language": "unknown"},
                host="0.0.0.0",
                port=0,
            )

        coordinator.start()
        server = LocalASRServer(
            model="moona3k/mlx-qwen3-asr-1.7b-8bit",
            coordinator=coordinator,
            transcribe_handler=lambda req, coord: {"text": "ok", "language": "Chinese"},
            port=0,
        )
        server.start()
        try:
            self.assertEqual(server.host, "127.0.0.1")
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            req = urllib.request.Request(
                f"{server.base_url}/health",
                headers={"Host": "evil.example.com"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                opener.open(req, timeout=2.0)
            self.assertEqual(ctx.exception.code, 403)
        finally:
            server.stop()
            coordinator.stop()

    def test_health_json_path_raw_audio_and_single_model_reuse_over_loopback(self) -> None:
        load_calls = 0
        received: list[TranscribeRequest] = []
        raw_files_seen: list[Path] = []

        def load_model() -> dict[str, str]:
            nonlocal load_calls
            load_calls += 1
            return {"weights": "shared-1.7b-8bit"}

        def handle_transcribe(req: TranscribeRequest, coord: ASRJobCoordinator) -> dict[str, object]:
            received.append(req)
            if not req.audio_path.is_file():
                raise FileNotFoundError(req.audio_path)
            if req.is_temp_upload:
                raw_files_seen.append(req.audio_path)
                payload_size = req.audio_path.stat().st_size
            else:
                payload_size = req.audio_path.stat().st_size

            def _infer(model: object) -> dict[str, object]:
                return {
                    "text": f"heard:{payload_size}:{req.language}:{req.context}",
                    "language": req.language or "Chinese",
                    "segments": [{"text": "heard", "start": 0.0, "end": 0.5}] if req.return_timestamps else None,
                    "chunks": [{"text": "heard", "start": 0.0, "end": 0.5, "chunk_index": 0, "language": "Chinese"}],
                    "finish_reason": "stop",
                    "truncated": False,
                    "used_vad": req.use_vad,
                }

            return coord.submit(_infer, priority=1).result()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            discovery_file = tmp_dir / "server.json"
            sample_audio = tmp_dir / "meeting.mp3"
            sample_audio.write_bytes(b"FAKE-MP3-DATA")

            coordinator = ASRJobCoordinator(
                load_model=load_model,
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
                self.assertTrue(discovery_file.is_file())

                # 1. Discovery finds running server via discovery_path.
                health = probe_local_server(discovery_path=discovery_file, env={})
                self.assertIsNotNone(health)
                assert health is not None
                self.assertEqual(health.url, server.base_url)
                self.assertEqual(health.model, "moona3k/mlx-qwen3-asr-1.7b-8bit")
                self.assertTrue(health.model_loaded)
                self.assertTrue(health.vad_available)
                self.assertFalse(health.diarize_available)

                # 2. JSON audio_path transcription passes language + context hints and reuses loaded model.
                result = transcribe_via_server(
                    server.base_url,
                    audio_path=sample_audio,
                    model="moona3k/mlx-qwen3-asr-1.7b-8bit",
                    language="Chinese",
                    context="Claude Qwen",
                    return_timestamps=True,
                    use_vad=True,
                )
                self.assertEqual(result["text"], f"heard:{len(b'FAKE-MP3-DATA')}:Chinese:Claude Qwen")
                self.assertEqual(result["language"], "Chinese")
                self.assertEqual(load_calls, 1)

                # 3. Direct raw audio HTTP POST with query params works and cleans up its temp upload.
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                raw_req = urllib.request.Request(
                    f"{server.base_url}/transcribe?language=English&context=MLX",
                    data=b"RIFF1234WAVE",
                    headers={"Content-Type": "audio/wav"},
                    method="POST",
                )
                with opener.open(raw_req, timeout=5.0) as resp:
                    self.assertEqual(resp.status, 200)
                    raw_body = resp.read().decode("utf-8")
                self.assertIn("heard:12:English:MLX", raw_body)
                self.assertEqual(len(raw_files_seen), 1)
                self.assertFalse(raw_files_seen[0].exists())

                # 4. Model mismatch returns 409 Conflict without loading a second model.
                with self.assertRaises(LocalASRServerError) as mismatch_ctx:
                    transcribe_via_server(
                        server.base_url,
                        audio_path=sample_audio,
                        model="Qwen/Qwen3-ASR-0.6B",
                    )
                self.assertEqual(mismatch_ctx.exception.status_code, 409)
                self.assertEqual(load_calls, 1)

                # 5. Live dictation still runs on the exact same single loaded model.
                dict_res = coordinator.submit(lambda m: m["weights"], priority=0).result(timeout=2.0)
                self.assertEqual(dict_res, "shared-1.7b-8bit")
                self.assertEqual(load_calls, 1)
            finally:
                server.stop()
                coordinator.stop()

            # Discovery file cleaned up on shutdown, and stale probe returns None.
            self.assertFalse(discovery_file.exists())
            self.assertIsNone(probe_local_server(discovery_path=discovery_file, env={}))

    def test_port_conflict_falls_back_to_ephemeral_port_and_stale_discovery_is_ignored(self) -> None:
        # Hold a loopback port open to force fallback.
        blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        occupied_port = blocker.getsockname()[1]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                discovery_file = Path(tmp) / "server.json"
                coordinator = ASRJobCoordinator(
                    load_model=lambda: "m",
                    unload_model=lambda: None,
                    idle_unload_sec=60.0,
                    preload_on_start=False,
                )
                coordinator.start()
                server = LocalASRServer(
                    model="moona3k/mlx-qwen3-asr-1.7b-8bit",
                    coordinator=coordinator,
                    transcribe_handler=lambda req, coord: {"text": "ok", "language": "Chinese"},
                    port=occupied_port,
                    fallback_ephemeral=True,
                    discovery_path=discovery_file,
                )
                server.start()
                try:
                    self.assertNotEqual(server.port, occupied_port)
                    health = probe_local_server(discovery_path=discovery_file, env={})
                    self.assertIsNotNone(health)
                    assert health is not None
                    self.assertEqual(health.url, server.base_url)
                finally:
                    server.stop()
                    coordinator.stop()

                # Simulate crash leaving a stale discovery file behind.
                discovery_file.write_text(
                    f'{{"url": "http://127.0.0.1:{occupied_port}", "pid": 999999}}',
                    encoding="utf-8",
                )
                blocker.close()
                self.assertIsNone(probe_local_server(discovery_path=discovery_file, env={}))
        finally:
            try:
                blocker.close()
            except OSError:
                pass

    def test_health_remains_responsive_while_busy_and_handler_error_does_not_kill_server(self) -> None:
        job_started = threading.Event()
        release_job = threading.Event()
        should_fail = {"flag": False}

        def handler(req: TranscribeRequest, coord: ASRJobCoordinator) -> dict[str, object]:
            if should_fail["flag"]:
                raise RuntimeError("boom during transcribe")

            def _infer(_model: object) -> dict[str, object]:
                job_started.set()
                release_job.wait(timeout=2.0)
                return {"text": "done", "language": "Chinese"}

            return coord.submit(_infer, priority=1).result()

        with tempfile.TemporaryDirectory() as tmp:
            sample_audio = Path(tmp) / "clip.mp3"
            sample_audio.write_bytes(b"DATA")
            coordinator = ASRJobCoordinator(
                load_model=lambda: "shared-model",
                unload_model=lambda: None,
                idle_unload_sec=60.0,
                preload_on_start=True,
            )
            coordinator.start()
            server = LocalASRServer(
                model="moona3k/mlx-qwen3-asr-1.7b-8bit",
                coordinator=coordinator,
                transcribe_handler=handler,
                port=0,
            )
            server.start()
            try:
                self.assertTrue(coordinator.wait_until_loaded(timeout=2.0))
                results: list[dict[str, object]] = []

                def _run_client() -> None:
                    results.append(transcribe_via_server(server.base_url, audio_path=sample_audio))

                client_thread = threading.Thread(target=_run_client)
                client_thread.start()
                self.assertTrue(job_started.wait(timeout=2.0))

                # /health must respond immediately and report busy=True while inference is running.
                health = probe_local_server(server_url=server.base_url, timeout=1.0)
                self.assertIsNotNone(health)
                assert health is not None
                self.assertTrue(health.busy)

                release_job.set()
                client_thread.join(timeout=2.0)
                self.assertEqual(results[0]["text"], "done")

                # A server-side exception returns HTTP 500 cleanly without crashing subsequent jobs.
                should_fail["flag"] = True
                with self.assertRaises(LocalASRServerError) as err_ctx:
                    transcribe_via_server(server.base_url, audio_path=sample_audio)
                self.assertEqual(err_ctx.exception.status_code, 500)

                # Subsequent live dictation still succeeds.
                self.assertEqual(
                    coordinator.submit(lambda m: f"live:{m}", priority=0).result(timeout=2.0),
                    "live:shared-model",
                )
            finally:
                server.stop()
                coordinator.stop()


if __name__ == "__main__":
    unittest.main()
