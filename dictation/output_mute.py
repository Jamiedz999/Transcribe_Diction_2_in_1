"""macOS CoreAudio output mute guard for zero-latency speaker muting during dictation."""
from __future__ import annotations

from collections.abc import Callable, Sequence
import ctypes
from dataclasses import dataclass
import logging
import signal
import sys
import threading
from typing import Any, Protocol

COREAUDIO_FRAMEWORK_PATH = "/System/Library/Frameworks/CoreAudio.framework/CoreAudio"

K_AUDIO_OBJECT_UNKNOWN = 0
K_AUDIO_OBJECT_SYSTEM_OBJECT = 1
K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE = 0x644F7574  # 'dOut'
K_AUDIO_DEVICE_PROPERTY_MUTE = 0x6D757465  # 'mute'
K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL = 0x676C6F62  # 'glob'
K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT = 0x6F757470  # 'outp'
K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN = 0
FALLBACK_OUTPUT_CHANNELS: tuple[int, ...] = (1, 2)


class AudioObjectPropertyAddress(ctypes.Structure):
    """Exact 12-byte macOS CoreAudio AudioObjectPropertyAddress struct."""

    _fields_ = [
        ("mSelector", ctypes.c_uint32),
        ("mScope", ctypes.c_uint32),
        ("mElement", ctypes.c_uint32),
    ]


class OutputMuteError(RuntimeError):
    """Raised when a system audio output mute operation fails."""


class OutputMuteBackend(Protocol):
    """System-boundary interface for querying and toggling default output device mute state."""

    def get_default_output_device(self) -> int | None: ...

    def probe_mutable_elements(self, device_id: int) -> tuple[int, ...]: ...

    def get_mute(self, device_id: int, element: int) -> bool: ...

    def set_mute(self, device_id: int, element: int, muted: bool) -> None: ...


class CoreAudioMuteBackend:
    """macOS CoreAudio HAL backend via ctypes (zero third-party dependencies)."""

    def __init__(
        self,
        *,
        lib: Any = None,
        framework_path: str = COREAUDIO_FRAMEWORK_PATH,
    ) -> None:
        self._framework_path = framework_path
        self._lib: Any = lib
        self._load_attempted = lib is not None
        self._load_lock = threading.Lock()

    def _ensure_lib(self) -> Any:
        if self._load_attempted:
            return self._lib
        with self._load_lock:
            if self._load_attempted:
                return self._lib
            loaded: Any = None
            if sys.platform == "darwin":
                try:
                    lib = ctypes.CDLL(self._framework_path)
                    addr_ptr = ctypes.POINTER(AudioObjectPropertyAddress)
                    lib.AudioObjectHasProperty.argtypes = [ctypes.c_uint32, addr_ptr]
                    lib.AudioObjectHasProperty.restype = ctypes.c_uint8

                    lib.AudioObjectIsPropertySettable.argtypes = [
                        ctypes.c_uint32,
                        addr_ptr,
                        ctypes.POINTER(ctypes.c_uint8),
                    ]
                    lib.AudioObjectIsPropertySettable.restype = ctypes.c_int32

                    lib.AudioObjectGetPropertyData.argtypes = [
                        ctypes.c_uint32,
                        addr_ptr,
                        ctypes.c_uint32,
                        ctypes.c_void_p,
                        ctypes.POINTER(ctypes.c_uint32),
                        ctypes.c_void_p,
                    ]
                    lib.AudioObjectGetPropertyData.restype = ctypes.c_int32

                    lib.AudioObjectSetPropertyData.argtypes = [
                        ctypes.c_uint32,
                        addr_ptr,
                        ctypes.c_uint32,
                        ctypes.c_void_p,
                        ctypes.c_uint32,
                        ctypes.c_void_p,
                    ]
                    lib.AudioObjectSetPropertyData.restype = ctypes.c_int32
                    loaded = lib
                except OSError:
                    loaded = None
            self._lib = loaded
            self._load_attempted = True
            return self._lib

    def _is_mute_settable(self, lib: Any, device_id: int, element: int) -> bool:
        addr = AudioObjectPropertyAddress(
            K_AUDIO_DEVICE_PROPERTY_MUTE,
            K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
            element,
        )
        if not bool(lib.AudioObjectHasProperty(device_id, ctypes.byref(addr))):
            return False
        settable = ctypes.c_uint8(0)
        status = int(lib.AudioObjectIsPropertySettable(device_id, ctypes.byref(addr), ctypes.byref(settable)))
        return status == 0 and bool(settable.value)

    def get_default_output_device(self) -> int | None:
        lib = self._ensure_lib()
        if lib is None:
            return None
        addr = AudioObjectPropertyAddress(
            K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE,
            K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
            K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
        )
        dev_id = ctypes.c_uint32(K_AUDIO_OBJECT_UNKNOWN)
        size = ctypes.c_uint32(ctypes.sizeof(dev_id))
        status = int(
            lib.AudioObjectGetPropertyData(
                K_AUDIO_OBJECT_SYSTEM_OBJECT,
                ctypes.byref(addr),
                0,
                None,
                ctypes.byref(size),
                ctypes.byref(dev_id),
            )
        )
        if status != 0:
            raise OutputMuteError(f"CoreAudio 获取默认输出设备失败 (OSStatus={status})")
        if int(dev_id.value) == K_AUDIO_OBJECT_UNKNOWN:
            return None
        return int(dev_id.value)

    def probe_mutable_elements(self, device_id: int) -> tuple[int, ...]:
        lib = self._ensure_lib()
        if lib is None:
            return ()
        if self._is_mute_settable(lib, device_id, K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN):
            return (K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,)
        return tuple(ch for ch in FALLBACK_OUTPUT_CHANNELS if self._is_mute_settable(lib, device_id, ch))

    def get_mute(self, device_id: int, element: int) -> bool:
        lib = self._ensure_lib()
        if lib is None:
            raise OutputMuteError("CoreAudio 不可用")
        addr = AudioObjectPropertyAddress(
            K_AUDIO_DEVICE_PROPERTY_MUTE,
            K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
            element,
        )
        val = ctypes.c_uint32(0)
        size = ctypes.c_uint32(ctypes.sizeof(val))
        status = int(
            lib.AudioObjectGetPropertyData(
                device_id,
                ctypes.byref(addr),
                0,
                None,
                ctypes.byref(size),
                ctypes.byref(val),
            )
        )
        if status != 0:
            raise OutputMuteError(
                f"CoreAudio 读取静音状态失败 (device={device_id}, elem={element}, OSStatus={status})"
            )
        return bool(val.value)

    def set_mute(self, device_id: int, element: int, muted: bool) -> None:
        lib = self._ensure_lib()
        if lib is None:
            raise OutputMuteError("CoreAudio 不可用")
        addr = AudioObjectPropertyAddress(
            K_AUDIO_DEVICE_PROPERTY_MUTE,
            K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
            element,
        )
        val = ctypes.c_uint32(1 if muted else 0)
        status = int(
            lib.AudioObjectSetPropertyData(
                device_id,
                ctypes.byref(addr),
                0,
                None,
                ctypes.c_uint32(ctypes.sizeof(val)),
                ctypes.byref(val),
            )
        )
        if status != 0:
            raise OutputMuteError(
                f"CoreAudio 设置静音={muted} 失败 (device={device_id}, elem={element}, OSStatus={status})"
            )


@dataclass(frozen=True)
class _MuteSnapshot:
    device_id: int
    original_states: tuple[tuple[int, bool], ...]
    changed_elements: tuple[int, ...]


class OutputMuteGuard:
    """Thread-safe guard that mutes default audio output during recording and restores exact prior state."""

    def __init__(
        self,
        backend: OutputMuteBackend | None = None,
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        self._backend: OutputMuteBackend = backend if backend is not None else CoreAudioMuteBackend()
        self._logger = logger if logger is not None else logging.getLogger("qwen-dictation")
        self._lock = threading.RLock()
        self._snapshot: _MuteSnapshot | None = None

    @property
    def active(self) -> bool:
        with self._lock:
            return self._snapshot is not None

    def mute_for_recording(self) -> bool:
        with self._lock:
            if self._snapshot is not None:
                return True
            backend = self._backend
            try:
                device_id = backend.get_default_output_device()
            except Exception as exc:  # noqa: BLE001
                self._logger.warning("查询默认输出设备失败，跳过录音自动静音：%s", exc)
                return False
            if not device_id:
                self._logger.info("未检测到默认输出设备，跳过录音自动静音")
                return False
            try:
                elements = tuple(backend.probe_mutable_elements(device_id))
            except Exception as exc:  # noqa: BLE001
                self._logger.warning("检测输出设备静音能力失败（device=%s）：%s", device_id, exc)
                return False
            if not elements:
                self._logger.info("当前默认输出设备（device=%s）不支持静音控制，跳过录音自动静音", device_id)
                return False
            try:
                original_states = tuple((el, bool(backend.get_mute(device_id, el))) for el in elements)
            except Exception as exc:  # noqa: BLE001
                self._logger.warning("读取输出设备原始静音状态失败（device=%s）：%s", device_id, exc)
                return False

            changed: list[int] = []
            try:
                for el, was_muted in original_states:
                    if not was_muted:
                        backend.set_mute(device_id, el, True)
                        changed.append(el)
            except Exception as exc:  # noqa: BLE001
                self._logger.warning("录音前静音默认输出设备失败（device=%s）：%s", device_id, exc)
                for rollback_el in reversed(changed):
                    try:
                        backend.set_mute(device_id, rollback_el, False)
                    except Exception as rb_exc:  # noqa: BLE001
                        self._logger.warning(
                            "回滚部分静音状态失败（device=%s, elem=%s）：%s",
                            device_id,
                            rollback_el,
                            rb_exc,
                        )
                return False

            self._snapshot = _MuteSnapshot(
                device_id=device_id,
                original_states=original_states,
                changed_elements=tuple(changed),
            )
            if changed:
                self._logger.info("录音自动静音外放：已静音设备 %s（通道=%s）", device_id, changed)
            else:
                self._logger.info("录音自动静音外放：设备 %s 原本已静音，结束后将保持静音", device_id)
            return True

    def restore(self) -> bool:
        with self._lock:
            snap = self._snapshot
            if snap is None:
                return False
            self._snapshot = None
            backend = self._backend

            if not snap.changed_elements:
                self._logger.info("录音结束：设备 %s 原本已静音，保持静音状态", snap.device_id)
                return True

            try:
                current_device = backend.get_default_output_device()
            except Exception as exc:  # noqa: BLE001
                self._logger.warning("恢复静音前检查默认输出设备失败：%s", exc)
                current_device = None
            if current_device is not None and current_device != snap.device_id:
                self._logger.info(
                    "录音期间默认输出设备发生变化（%s -> %s），仍尝试恢复原设备静音状态",
                    snap.device_id,
                    current_device,
                )

            all_ok = True
            for el in snap.changed_elements:
                try:
                    backend.set_mute(snap.device_id, el, False)
                except Exception as exc:  # noqa: BLE001
                    all_ok = False
                    self._logger.warning(
                        "恢复输出设备静音状态失败（device=%s, elem=%s）：%s",
                        snap.device_id,
                        el,
                        exc,
                    )
            if all_ok:
                self._logger.info("录音结束：已恢复设备 %s 的原有外放状态", snap.device_id)
            return all_ok


DEFAULT_SHUTDOWN_SIGNALS: tuple[int, ...] = tuple(
    int(sig)
    for name in ("SIGTERM", "SIGINT", "SIGHUP")
    if (sig := getattr(signal, name, None)) is not None
)


def install_shutdown_handlers(
    on_shutdown: Callable[[], Any],
    *,
    signals: Sequence[int] | None = None,
    signal_fn: Callable[[int, Any], Any] = signal.signal,
    exit_fn: Callable[[int], Any] = sys.exit,
    logger: logging.Logger | None = None,
) -> dict[int, Any]:
    """Install SIGTERM/SIGINT/SIGHUP handlers that run ``on_shutdown`` once before terminating.

    Returns ``{signum: previous_handler}`` for every signal registered successfully.
    """
    active_logger = logger if logger is not None else logging.getLogger("qwen-dictation")
    target_signals = tuple(DEFAULT_SHUTDOWN_SIGNALS if signals is None else signals)
    lock = threading.RLock()
    handled = False
    previous: dict[int, Any] = {}

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal handled
        should_run = False
        with lock:
            if not handled:
                handled = True
                should_run = True
        if should_run:
            try:
                sig_name = signal.Signals(signum).name
            except Exception:  # noqa: BLE001
                sig_name = str(signum)
            try:
                active_logger.info("收到退出信号 %s（%s），正在恢复系统外放并停止服务", sig_name, signum)
            except Exception:  # noqa: BLE001
                pass
            try:
                on_shutdown()
            except Exception:  # noqa: BLE001
                try:
                    active_logger.exception("退出信号清理回调出错")
                except Exception:  # noqa: BLE001
                    pass
        exit_fn(128 + int(signum))

    for sig in target_signals:
        try:
            previous[int(sig)] = signal_fn(sig, _handle_signal)
        except (ValueError, OSError) as exc:
            active_logger.warning("注册退出信号处理器失败（sig=%s）：%s", sig, exc)
    return previous
