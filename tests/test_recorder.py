from __future__ import annotations

import ctypes
import sys
import threading
import unittest
from unittest.mock import patch

import numpy as np

from dictation import recorder


class _FakeAudioToolbox:
    """In-memory AudioToolbox double for testing RawRecorder without mic hardware."""

    def __init__(
        self,
        *,
        new_input_err: int = 0,
        alloc_fail_at: int | None = None,
        start_err: int = 0,
        stop_gate: threading.Event | None = None,
    ) -> None:
        self.new_input_err = new_input_err
        self.alloc_fail_at = alloc_fail_at
        self.start_err = start_err
        self.stop_gate = stop_gate
        self.events: list[tuple[str, object]] = []
        self.asbd_seen: recorder._AudioStreamBasicDescription | None = None
        self.callback = None
        self.queue_handle = 0x12345678
        self._alloc_count = 0
        self._backing_arrays: list[np.ndarray] = []
        self._buf_structs: list[recorder._AudioQueueBuffer] = []
        self.enqueued: list[object] = []

    def AudioQueueNewInput(self, asbd_ptr, cb, _ud, _rl, _mode, _flags, out_q_ptr) -> int:
        self.events.append(("new_input", None))
        self.asbd_seen = asbd_ptr._obj
        self.callback = cb
        if self.new_input_err == 0:
            out_q_ptr._obj.value = self.queue_handle
        return self.new_input_err

    def AudioQueueAllocateBuffer(self, queue, byte_size: int, out_buf_ptr) -> int:
        self._alloc_count += 1
        self.events.append(("alloc", byte_size))
        if self.alloc_fail_at is not None and self._alloc_count == self.alloc_fail_at:
            return -50
        arr = np.zeros(byte_size // 4, dtype=np.float32)
        self._backing_arrays.append(arr)
        buf = recorder._AudioQueueBuffer(
            mAudioDataBytesCapacity=byte_size,
            mAudioData=arr.ctypes.data,
            mAudioDataByteSize=0,
        )
        self._buf_structs.append(buf)
        out_buf_ptr._obj.contents = buf
        return 0

    def AudioQueueEnqueueBuffer(self, queue, buf_ptr, _num_desc: int, _desc) -> int:
        self.events.append(("enqueue", queue.value if isinstance(queue, ctypes.c_void_p) else queue))
        self.enqueued.append(buf_ptr)
        return 0

    def AudioQueueStart(self, queue, _start_time) -> int:
        self.events.append(("start", queue.value))
        return self.start_err

    def AudioQueueStop(self, queue, immediate: bool) -> int:
        self.events.append(("stop", (queue.value, immediate)))
        if self.stop_gate is not None:
            self.stop_gate.wait(timeout=2.0)
        return 0

    def AudioQueueDispose(self, queue, immediate: bool) -> int:
        self.events.append(("dispose", (queue.value, immediate)))
        return 0

    def emit_samples(self, samples: np.ndarray, buf_index: int = 0) -> None:
        """Simulate CoreAudio delivering a filled float32 buffer to the input callback."""
        samples_f32 = np.ascontiguousarray(samples, dtype=np.float32)
        buf = self._buf_structs[buf_index]
        backing = self._backing_arrays[buf_index]
        backing[: len(samples_f32)] = samples_f32
        buf.mAudioDataByteSize = samples_f32.nbytes
        buf_ptr = ctypes.pointer(buf)
        assert self.callback is not None
        self.callback(None, self.queue_handle, buf_ptr, None, len(samples_f32), None)


class TestRawRecorderAudioQueue(unittest.TestCase):
    def test_start_stream_and_stop_does_not_import_sounddevice(self) -> None:
        fake = _FakeAudioToolbox()
        # Ensure sounddevice is not loaded or imported by RawRecorder.
        with patch.dict(sys.modules, {"sounddevice": None}):
            with patch.object(recorder, "_load_audio_toolbox", return_value=fake):
                rec = recorder.RawRecorder()
                rec.start()

                self.assertEqual(rec.sr, 48000)
                self.assertIsNotNone(fake.asbd_seen)
                assert fake.asbd_seen is not None
                self.assertEqual(fake.asbd_seen.mSampleRate, 48000.0)
                self.assertEqual(fake.asbd_seen.mChannelsPerFrame, 1)
                self.assertEqual(fake.asbd_seen.mBitsPerChannel, 32)
                self.assertEqual(len(rec._buffers), recorder.RawRecorder.NUM_BUFFERS)

                # Deliver two audio callbacks and check incremental + final reads.
                chunk1 = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
                chunk2 = np.array([0.5, 0.6], dtype=np.float32)
                enq_before = len(fake.enqueued)
                fake.emit_samples(chunk1, 0)
                part1, sr1, cursor = rec.read_new(0)
                self.assertEqual(sr1, 48000)
                self.assertEqual(cursor, 1)
                self.assertTrue(np.allclose(part1, chunk1))
                self.assertEqual(len(fake.enqueued), enq_before + 1)

                fake.emit_samples(chunk2, 1)
                audio, sr = rec.stop()
                self.assertEqual(sr, 48000)
                self.assertTrue(np.allclose(audio, np.concatenate([chunk1, chunk2])))

                # Stop must dispose cleanly and clear references; second stop is a no-op.
                self.assertIsNone(rec._queue)
                self.assertIsNone(rec._cb)
                self.assertEqual(rec._buffers, [])
                event_names = [name for name, _ in fake.events]
                self.assertEqual(event_names[-2:], ["stop", "dispose"])

                rec._stop_stream()
                self.assertEqual([name for name, _ in fake.events].count("dispose"), 1)

    def test_start_failure_disposes_queue_and_clears_state(self) -> None:
        fake = _FakeAudioToolbox(start_err=-66681)
        with patch.object(recorder, "_load_audio_toolbox", return_value=fake):
            rec = recorder.RawRecorder()
            with self.assertRaisesRegex(RuntimeError, "OSStatus=-66681"):
                rec.start()
            self.assertIsNone(rec._queue)
            self.assertIsNone(rec._cb)
            self.assertEqual(rec._buffers, [])
            event_names = [name for name, _ in fake.events]
            self.assertIn("dispose", event_names)

    def test_alloc_failure_midway_disposes_queue(self) -> None:
        fake = _FakeAudioToolbox(alloc_fail_at=2)
        with patch.object(recorder, "_load_audio_toolbox", return_value=fake):
            rec = recorder.RawRecorder()
            with self.assertRaisesRegex(RuntimeError, "OSStatus=-50"):
                rec.start()
            self.assertIsNone(rec._queue)
            self.assertIn("dispose", [name for name, _ in fake.events])

    def test_detach_serializes_next_start_until_background_dispose_finishes(self) -> None:
        gate = threading.Event()
        fake1 = _FakeAudioToolbox(stop_gate=gate)
        fake2 = _FakeAudioToolbox()
        libs = iter([fake1, fake2])

        with patch.object(recorder, "_load_audio_toolbox", side_effect=lambda: next(libs)):
            rec1 = recorder.RawRecorder()
            rec1.start()
            sample = np.array([0.25, -0.25], dtype=np.float32)
            fake1.emit_samples(sample, 0)

            audio, sr, t0 = rec1.detach()
            self.assertEqual(sr, 48000)
            self.assertIsNotNone(t0)
            self.assertTrue(np.allclose(audio, sample))

            # Late callback arriving after detach must be ignored and not re-enqueued.
            enq_count = len(fake1.enqueued)
            fake1.emit_samples(np.array([0.9], dtype=np.float32), 1)
            self.assertEqual(len(fake1.enqueued), enq_count)

            # Wait until background stop thread actually enters AudioQueueStop (holding _RAW_LOCK).
            deadline = threading.Event()
            while not any(name == "stop" for name, _ in fake1.events):
                deadline.wait(0.005)

            started_rec2 = threading.Event()
            rec2 = recorder.RawRecorder()

            def start_second() -> None:
                rec2.start()
                started_rec2.set()

            t = threading.Thread(target=start_second, daemon=True)
            t.start()
            # rec2.start() must wait while rec1's background AudioQueueDispose holds _RAW_LOCK.
            self.assertFalse(started_rec2.wait(timeout=0.05))

            # Release rec1's stop gate; rec2 should now start cleanly.
            gate.set()
            self.assertTrue(started_rec2.wait(timeout=2.0))
            t.join(timeout=2.0)
            rec2.stop()
            self.assertIn("dispose", [name for name, _ in fake1.events])
            self.assertIn("start", [name for name, _ in fake2.events])


if __name__ == "__main__":
    unittest.main()
