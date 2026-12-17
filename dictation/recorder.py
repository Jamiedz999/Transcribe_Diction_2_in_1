"""录音方式：
- RawRecorder：直接读麦克风，启动约 0.1 秒。
- VoiceProcessingRecorder：macOS 系统语音处理（与 FaceTime 相同：回声消除 + 降噪），启动约 0.8 秒。
- HybridRecorder：按下即录。先用原始录音，后台同时启动语音处理，准备好后切换过去，结束时拼成一段。

接口相同：start() 开始；stop() 返回 (单声道 float32 波形, 采样率)。
"""
from __future__ import annotations

import ctypes
import logging
import threading
import time

import numpy as np

try:
    import dictation.audio_prep as _audio_prep
except ImportError:
    try:
        import audio_prep as _audio_prep  # type: ignore[no-redef]
    except ImportError:
        _audio_prep = None  # type: ignore[assignment]

log = logging.getLogger("qwen-dictation")

# 关闭语音处理需要约 0.7 秒，放到后台做；下次启动前先等上次关闭完成，避免冲突
_VP_LOCK = threading.Lock()
# 串行化原始录音 AudioQueue 的关闭与下次启动，避免后台 detach 尚未结束时重叠开启
_RAW_LOCK = threading.Lock()

# macOS AudioToolbox (CoreAudio AudioQueue) 常量与结构体
_AUDIO_TOOLBOX_PATH = "/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox"
_K_AUDIO_FORMAT_LINEAR_PCM = 0x6C70636D  # 'lpcm'
_K_AUDIO_FORMAT_FLAG_IS_FLOAT = 1 << 0
_K_AUDIO_FORMAT_FLAG_IS_PACKED = 1 << 3


class _AudioStreamBasicDescription(ctypes.Structure):
    _fields_ = [
        ("mSampleRate", ctypes.c_double),
        ("mFormatID", ctypes.c_uint32),
        ("mFormatFlags", ctypes.c_uint32),
        ("mBytesPerPacket", ctypes.c_uint32),
        ("mFramesPerPacket", ctypes.c_uint32),
        ("mBytesPerFrame", ctypes.c_uint32),
        ("mChannelsPerFrame", ctypes.c_uint32),
        ("mBitsPerChannel", ctypes.c_uint32),
        ("mReserved", ctypes.c_uint32),
    ]


class _AudioQueueBuffer(ctypes.Structure):
    _fields_ = [
        ("mAudioDataBytesCapacity", ctypes.c_uint32),
        ("mAudioData", ctypes.c_void_p),
        ("mAudioDataByteSize", ctypes.c_uint32),
        ("mUserData", ctypes.c_void_p),
        ("mPacketDescriptionCapacity", ctypes.c_uint32),
        ("mPacketDescriptions", ctypes.c_void_p),
        ("mPacketDescriptionCount", ctypes.c_uint32),
    ]


_AudioQueueRef = ctypes.c_void_p
_AudioQueueBufferRef = ctypes.POINTER(_AudioQueueBuffer)
_AudioQueueInputCallback = ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,       # inUserData
    _AudioQueueRef,        # inAQ
    _AudioQueueBufferRef,  # inBuffer
    ctypes.c_void_p,       # inStartTime
    ctypes.c_uint32,       # inNumPackets
    ctypes.c_void_p,       # inPacketDesc
)

_AT_LOCK = threading.Lock()
_AUDIO_TOOLBOX = None


def _load_audio_toolbox():
    """延迟加载 macOS AudioToolbox 框架，避免依赖 PortAudio/sounddevice。"""
    global _AUDIO_TOOLBOX
    if _AUDIO_TOOLBOX is not None:
        return _AUDIO_TOOLBOX
    with _AT_LOCK:
        if _AUDIO_TOOLBOX is not None:
            return _AUDIO_TOOLBOX
        lib = ctypes.CDLL(_AUDIO_TOOLBOX_PATH)
        lib.AudioQueueNewInput.argtypes = [
            ctypes.POINTER(_AudioStreamBasicDescription),
            _AudioQueueInputCallback,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(_AudioQueueRef),
        ]
        lib.AudioQueueNewInput.restype = ctypes.c_int32
        lib.AudioQueueAllocateBuffer.argtypes = [
            _AudioQueueRef,
            ctypes.c_uint32,
            ctypes.POINTER(_AudioQueueBufferRef),
        ]
        lib.AudioQueueAllocateBuffer.restype = ctypes.c_int32
        lib.AudioQueueEnqueueBuffer.argtypes = [
            _AudioQueueRef,
            _AudioQueueBufferRef,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        lib.AudioQueueEnqueueBuffer.restype = ctypes.c_int32
        lib.AudioQueueStart.argtypes = [_AudioQueueRef, ctypes.c_void_p]
        lib.AudioQueueStart.restype = ctypes.c_int32
        lib.AudioQueueStop.argtypes = [_AudioQueueRef, ctypes.c_bool]
        lib.AudioQueueStop.restype = ctypes.c_int32
        lib.AudioQueueDispose.argtypes = [_AudioQueueRef, ctypes.c_bool]
        lib.AudioQueueDispose.restype = ctypes.c_int32
        _AUDIO_TOOLBOX = lib
        return lib


def _in_background(fn, name: str) -> None:
    def run() -> None:
        try:
            fn()
        except Exception:  # noqa: BLE001
            log.exception("%s 出错", name)

    threading.Thread(target=run, daemon=True, name=name).start()


# 录完后语音处理先保留一会儿：连续口述时下一句可直接使用，避免反复启动/关闭造成录音空白。
# 保留期间麦克风仍开着（菜单栏指示灯亮），但音频在下次使用前会被丢弃。
KEEP_WARM_SEC = 10.0
_warm_lock = threading.Lock()
_warm_vp: "VoiceProcessingRecorder | None" = None
_warm_timer: threading.Timer | None = None


def _take_warm_vp() -> "VoiceProcessingRecorder | None":
    global _warm_vp, _warm_timer
    with _warm_lock:
        if _warm_timer is not None:
            _warm_timer.cancel()
            _warm_timer = None
        vp, _warm_vp = _warm_vp, None
    if vp is not None:
        vp.chunks.take()  # 丢掉闲置期间录到的声音
    return vp


def _park_vp(vp: "VoiceProcessingRecorder") -> None:
    global _warm_vp, _warm_timer
    with _warm_lock:
        old, _warm_vp = _warm_vp, vp
        if _warm_timer is not None:
            _warm_timer.cancel()
        _warm_timer = threading.Timer(KEEP_WARM_SEC, _expire_warm_vp)
        _warm_timer.daemon = True
        _warm_timer.start()
    if old is not None and old is not vp:
        _in_background(old._stop_engine, "关闭多余的语音处理")


def _expire_warm_vp() -> None:
    global _warm_vp, _warm_timer
    with _warm_lock:
        vp, _warm_vp, _warm_timer = _warm_vp, None, None
    if vp is not None:
        vp._stop_engine()
        log.info("语音处理闲置 %.0f 秒，已关闭", KEEP_WARM_SEC)


def release_warm_vp() -> None:
    """立即关闭保留中的语音处理（例如用户在菜单里关掉回声消除时）。"""
    vp = _take_warm_vp()
    if vp is not None:
        _in_background(vp._stop_engine, "关闭语音处理")


class _Chunks:
    """收集音频块，记下每块到达的时间（time.monotonic 时钟）。

    语音处理启动时会让原始录音中断约 0.17 秒；取出时用静音补上空白，
    保证“第 i 个样本 = t0 + i/sr”这条时间线不被打乱，拼接时才能对齐。
    """

    GAP_FILL_MIN_SEC = 0.03

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.frames: list[tuple[float, np.ndarray]] = []
        self.sr = 16000

    def add(self, arr: np.ndarray, sr: int) -> None:
        now = time.monotonic()
        with self.lock:
            self.sr = sr
            self.frames.append((now, arr))

    @classmethod
    def _assemble_frames(
        cls,
        frames: list[tuple[float, np.ndarray]],
        sr: int,
        *,
        start_index: int = 0,
    ) -> tuple[np.ndarray, float | None, int]:
        """按统一累计时间线拼接音频块，返回 (从 start_index 起的音频, t0, 该切片补齐的静音样本数)。"""
        if not frames or sr <= 0:
            return np.zeros(0, dtype=np.float32), None, 0
        t0 = frames[0][0] - len(frames[0][1]) / sr
        parts: list[np.ndarray] = []
        filled = 0
        pos = 0  # 从 t0 起的累计已输出样本数
        for idx, (arrival, arr) in enumerate(frames):
            start = arrival - len(arr) / sr  # 这一块第一个样本的大致时间
            gap = start - (t0 + pos / sr)
            if gap > cls.GAP_FILL_MIN_SEC:
                z = int(round(gap * sr))
                if idx >= start_index:
                    parts.append(np.zeros(z, dtype=np.float32))
                    filled += z
                pos += z
            if idx >= start_index:
                parts.append(arr)
            pos += len(arr)
        audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        return audio, t0, filled

    def read_from(self, cursor: int) -> tuple[np.ndarray, int, int]:
        """非破坏性地读取从 cursor 开始的新到达音频块，与 take() 共用完全一致的累计时间线。"""
        with self.lock:
            total = len(self.frames)
            sr = self.sr
            if cursor >= total:
                return np.zeros(0, dtype=np.float32), sr, total
            frames_snapshot = list(self.frames[:total])
        audio, _, _ = self._assemble_frames(frames_snapshot, sr, start_index=max(0, cursor))
        return audio, sr, total

    def take(self) -> tuple[np.ndarray, float | None]:
        with self.lock:
            frames, self.frames = self.frames, []
            sr = self.sr
        audio, t0, filled = self._assemble_frames(frames, sr, start_index=0)
        if filled and sr > 0:
            log.info("录音中断 %.2fs，已用静音补齐", filled / sr)
        return audio, t0


class RawRecorder:
    """直接读麦克风，不做任何处理。

    使用 macOS 原生 AudioToolbox AudioQueue 采集 48kHz 单声道 float32 PCM，
    彻底避开 PortAudio (sounddevice) 在 CoreAudio 上 stop/startStopCallback 互锁导致的进程卡死。
    """

    name = "原始录音"
    DEFAULT_SR = 48000
    BUFFER_SEC = 0.05
    NUM_BUFFERS = 4

    def __init__(self) -> None:
        self._queue: _AudioQueueRef | None = None
        self._cb = None
        self._buffers: list[_AudioQueueBufferRef] = []
        self._stopping = False
        self._lib = None
        self.chunks = _Chunks()
        self.sr = self.DEFAULT_SR

    def _on_audio_buffer(
        self,
        _user_data,
        aq,
        buf_ptr,
        _start_time,
        _num_packets,
        _packet_desc,
    ) -> None:
        if self._stopping:
            return
        try:
            buf = buf_ptr.contents
            nbytes = int(buf.mAudioDataByteSize)
            usable = nbytes - (nbytes % 4)
            if usable > 0 and buf.mAudioData:
                arr = np.frombuffer(
                    (ctypes.c_char * usable).from_address(buf.mAudioData),
                    dtype=np.float32,
                ).copy()
                self.chunks.add(arr, self.sr)
            if not self._stopping and self._lib is not None:
                self._lib.AudioQueueEnqueueBuffer(aq, buf_ptr, 0, None)
        except Exception:  # noqa: BLE001
            log.exception("原始录音回调处理出错")

    def start(self) -> None:
        with _RAW_LOCK:  # 等上一次后台 detach 的 AudioQueue 释放完成
            pass
        lib = _load_audio_toolbox()
        sr = self.DEFAULT_SR
        asbd = _AudioStreamBasicDescription(
            mSampleRate=float(sr),
            mFormatID=_K_AUDIO_FORMAT_LINEAR_PCM,
            mFormatFlags=_K_AUDIO_FORMAT_FLAG_IS_FLOAT | _K_AUDIO_FORMAT_FLAG_IS_PACKED,
            mBytesPerPacket=4,
            mFramesPerPacket=1,
            mBytesPerFrame=4,
            mChannelsPerFrame=1,
            mBitsPerChannel=32,
            mReserved=0,
        )
        self._stopping = False
        self._lib = lib
        self.sr = sr
        cb = _AudioQueueInputCallback(self._on_audio_buffer)
        queue = _AudioQueueRef()
        err = lib.AudioQueueNewInput(
            ctypes.byref(asbd),
            cb,
            None,
            None,
            None,
            0,
            ctypes.byref(queue),
        )
        if err != 0 or not queue.value:
            self._lib = None
            raise RuntimeError(f"创建录音队列失败 (OSStatus={err})")

        self._queue = queue
        self._cb = cb
        self._buffers = []
        buf_bytes = max(1024, int(round(sr * self.BUFFER_SEC))) * 4
        try:
            for _ in range(self.NUM_BUFFERS):
                buf_ref = _AudioQueueBufferRef()
                err = lib.AudioQueueAllocateBuffer(queue, buf_bytes, ctypes.byref(buf_ref))
                if err != 0:
                    raise RuntimeError(f"分配录音缓冲区失败 (OSStatus={err})")
                self._buffers.append(buf_ref)
                err = lib.AudioQueueEnqueueBuffer(queue, buf_ref, 0, None)
                if err != 0:
                    raise RuntimeError(f"入队录音缓冲区失败 (OSStatus={err})")
            err = lib.AudioQueueStart(queue, None)
            if err != 0:
                raise RuntimeError(f"启动录音队列失败 (OSStatus={err})")
        except Exception:
            self._stop_stream()
            raise

    def _stop_stream(self) -> None:
        self._stopping = True
        with _RAW_LOCK:
            queue, self._queue = self._queue, None
            lib = self._lib
            if queue is not None and lib is not None:
                try:
                    lib.AudioQueueStop(queue, True)
                except Exception:  # noqa: BLE001
                    log.exception("停止录音队列出错")
                finally:
                    try:
                        lib.AudioQueueDispose(queue, True)
                    except Exception:  # noqa: BLE001
                        log.exception("释放录音队列出错")
            # 必须等 AudioQueueDispose(queue, True) 返回后再释放回调与缓冲区引用
            self._cb = None
            self._buffers = []
            self._lib = None

    def stop_timed(self) -> tuple[np.ndarray, int, float | None]:
        self._stop_stream()
        audio, t0 = self.chunks.take()
        return audio, self.sr, t0

    def detach(self) -> tuple[np.ndarray, int, float | None]:
        """立即取出已录的音频，关闭麦克风放到后台。"""
        self._stopping = True
        audio, t0 = self.chunks.take()
        _in_background(self._stop_stream, "关闭原始录音")
        return audio, self.sr, t0

    @property
    def streaming_supported(self) -> bool:
        return True

    def read_new(self, cursor: int) -> tuple[np.ndarray, int, int]:
        return self.chunks.read_from(cursor)

    def stop(self) -> tuple[np.ndarray, int]:
        audio, sr, _ = self.stop_timed()
        return audio, sr


class VoiceProcessingRecorder:
    """macOS 系统语音处理（与 FaceTime 相同）：回声消除、降噪、自动增益。"""

    name = "回声消除+降噪"

    def __init__(self) -> None:
        self.engine = None
        self.chunks = _Chunks()
        self.sr = 16000
        self._block = None

    def start(self) -> None:
        with _VP_LOCK:  # 等上一次的语音处理在后台关闭完成
            pass
        import AVFoundation as AVF

        engine = AVF.AVAudioEngine.alloc().init()
        inp = engine.inputNode()
        ok, err = inp.setVoiceProcessingEnabled_error_(True, None)
        if not ok:
            raise RuntimeError(f"无法开启语音处理: {err}")
        # 尽量少压低其他应用的音量（macOS 14+）
        try:
            cfg = inp.voiceProcessingOtherAudioDuckingConfiguration()
            cfg.enableAdvancedDucking = False
            cfg.duckingLevel = AVF.AVAudioVoiceProcessingOtherAudioDuckingLevelMin
            inp.setVoiceProcessingOtherAudioDuckingConfiguration_(cfg)
        except Exception as e:  # noqa: BLE001
            log.info("设置音量压低级别失败（不影响录音）: %s", e)

        fmt = inp.outputFormatForBus_(0)
        self.sr = int(fmt.sampleRate())

        def block(buf, when) -> None:
            n = int(buf.frameLength())
            data = buf.floatChannelData()
            if data is None or n == 0:
                return
            self.chunks.add(np.frombuffer(data[0].as_buffer(n), dtype=np.float32).copy(), self.sr)

        self._block = block  # 防止被回收
        inp.installTapOnBus_bufferSize_format_block_(0, 4096, fmt, block)
        # 注意：开启语音处理后不要访问 engine.mainMixerNode()，否则启动报 -10875
        engine.prepare()
        ok, err = engine.startAndReturnError_(None)
        if not ok:
            inp.removeTapOnBus_(0)
            raise RuntimeError(f"录音引擎启动失败: {err}")
        self.engine = engine

    def _stop_engine(self) -> None:
        engine, self.engine = self.engine, None
        if engine is None:
            return
        with _VP_LOCK:
            inp = engine.inputNode()
            try:
                inp.removeTapOnBus_(0)
                engine.stop()
                inp.setVoiceProcessingEnabled_error_(False, None)  # 约 0.7 秒；结束后恢复其他应用的音量
            except Exception:  # noqa: BLE001
                log.exception("关闭录音引擎出错")

    def stop_timed(self) -> tuple[np.ndarray, int, float | None]:
        self._stop_engine()
        audio, t0 = self.chunks.take()
        return audio, self.sr, t0

    def detach(self) -> tuple[np.ndarray, int, float | None]:
        """立即取出已录的音频，关闭语音处理放到后台。"""
        audio, t0 = self.chunks.take()
        _in_background(self._stop_engine, "关闭语音处理")
        return audio, self.sr, t0

    @property
    def streaming_supported(self) -> bool:
        return True

    def read_new(self, cursor: int) -> tuple[np.ndarray, int, int]:
        return self.chunks.read_from(cursor)

    def stop(self) -> tuple[np.ndarray, int]:
        audio, sr, _ = self.stop_timed()
        return audio, sr


class HybridRecorder:
    """按下即录：原始录音先顶上，语音处理在后台启动，准备好后切换，结束时拼接。"""

    name = "回声消除+降噪（即时启动）"
    SETTLE_SEC = 0.3  # 语音处理开始出数据后，再等这么久才切换（让它先适应）
    XFADE_SEC = 0.02  # 拼接处的淡入淡出
    MATCH_SEC = 0.5  # 用切换点之后多长的重叠段来对齐音量和时间
    MAX_LAG_SEC = 0.12  # 时间对齐最多修正多少

    def __init__(self) -> None:
        self.raw = RawRecorder()
        self.vp: VoiceProcessingRecorder | None = None
        self.vp_error: Exception | None = None
        self._thread: threading.Thread | None = None
        self.sr = 16000
        self.last_info = ""
        self.warm = False

    def start(self) -> None:
        warm = _take_warm_vp()
        if warm is not None:
            # 上一句刚用过，语音处理还开着：直接用，不需要原始录音顶替
            self.vp, self.warm, self.sr = warm, True, warm.sr
            return
        self.raw.start()
        self.sr = self.raw.sr

        def bg() -> None:
            vp = VoiceProcessingRecorder()
            try:
                vp.start()
                self.vp = vp
            except Exception as e:  # noqa: BLE001
                self.vp_error = e
                log.exception("回声消除启动失败，本次全程使用原始录音")

        self._thread = threading.Thread(target=bg, daemon=True, name="vp-start")
        self._thread.start()

    @property
    def streaming_supported(self) -> bool:
        return bool(self.warm)

    def read_new(self, cursor: int) -> tuple[np.ndarray, int, int]:
        """增量读取当前主音频源：暖启动直接读语音处理，冷启动持续读原始录音以保证时间线连续。"""
        if self.warm and self.vp is not None:
            return self.vp.read_new(cursor)
        return self.raw.read_new(cursor)

    def stop(self) -> tuple[np.ndarray, int]:
        if self.warm and self.vp is not None:
            audio, _ = self.vp.chunks.take()
            _park_vp(self.vp)
            self.last_info = "全程语音处理（沿用上一句的，无需准备）"
            log.info("拼接录音：%s", self.last_info)
            return audio, self.vp.sr
        raw, raw_sr, raw_t0 = self.raw.detach()
        vp_audio, vp_sr, vp_t0 = (np.zeros(0, np.float32), raw_sr, None)
        if self._thread is not None and self._thread.is_alive():
            # 很短的录音：语音处理还没启动完，这次不用它；启动完后留着给下一句用
            starter = self._thread

            def park_later() -> None:
                starter.join(timeout=5.0)
                if self.vp is not None:
                    _park_vp(self.vp)

            _in_background(park_later, "保留语音处理")
        elif self.vp is not None:
            vp_audio, vp_t0 = self.vp.chunks.take()
            vp_sr = self.vp.sr
            _park_vp(self.vp)
        audio, info = stitch(raw, raw_sr, raw_t0, vp_audio, vp_sr, vp_t0,
                             settle=self.SETTLE_SEC, xfade=self.XFADE_SEC,
                             match=self.MATCH_SEC, max_lag=self.MAX_LAG_SEC)
        self.last_info = info
        log.info("拼接录音：%s", info)
        return audio, raw_sr


def _resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to or len(x) == 0:
        return x
    if _audio_prep is not None:
        return _audio_prep.resample_audio(x, sr_from, sr_to)
    n = int(round(len(x) * sr_to / sr_from))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


VOICE_RMS = 2e-3  # 低于这个音量视为没有说话声


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if len(x) else 0.0


def _best_lag(ref: np.ndarray, sig: np.ndarray, max_lag: int) -> int:
    """在 ±max_lag 范围内找让 sig 与 ref 最吻合的偏移（sig[i+lag] ≈ ref[i]）。"""
    if len(ref) < 2 * max_lag + 1 or _rms(ref) < VOICE_RMS:
        return 0  # 没有说话声时不对齐（底噪会给出错误结果）
    seg = ref[max_lag : len(ref) - max_lag]
    best, best_score = 0, -np.inf
    step = 8  # 粗搜，48kHz 下约 0.17ms 精度已足够
    for lag in range(-max_lag, max_lag + 1, step):
        s = sig[max_lag + lag : max_lag + lag + len(seg)]
        if len(s) < len(seg):
            continue
        denom = np.linalg.norm(seg) * np.linalg.norm(s)
        score = float(np.dot(seg, s) / denom) if denom > 0 else -np.inf
        if score > best_score:
            best, best_score = lag, score
    return best if best_score > 0.3 else 0


def stitch(raw, raw_sr, raw_t0, vp, vp_sr, vp_t0, *, settle, xfade, match, max_lag):
    """前段用原始录音，从语音处理稳定后起改用语音处理的录音。返回 (音频, 说明)。"""
    if len(vp) == 0 or vp_t0 is None or raw_t0 is None:
        return raw, "语音处理未就绪，全程原始录音"
    sr = raw_sr
    vp = _resample(vp, vp_sr, sr)
    j = int(round(settle * sr))  # 切换点在 vp 中的位置
    k = int(round((vp_t0 + settle - raw_t0) * sr))  # 切换点在 raw 中的位置（按时钟估算）
    if j >= len(vp) or k >= len(raw):
        return raw, "录音在切换前就结束了，全程原始录音"
    k = max(k, 0)
    m = int(match * sr)
    L = int(max_lag * sr)
    # 时间对齐：用切换点附近的重叠段做互相关，修正两路的时钟误差
    ref = raw[max(k - L, 0) : k + m + L]
    sig = vp[max(j - L, 0) : j + m + L]
    lag = _best_lag(ref, sig, L) if k >= L and j >= L else 0
    j = min(max(j + lag, 0), len(vp) - 1)
    # 音量对齐：语音处理带自动增益，把前段原始录音调到相近音量
    r_rms, v_rms = _rms(raw[k : k + m]), _rms(vp[j : j + m])
    gain = float(np.clip(v_rms / r_rms, 0.2, 5.0)) if r_rms > VOICE_RMS and v_rms > VOICE_RMS else 1.0
    head = raw[:k] * gain
    f = min(int(xfade * sr), len(head), len(vp) - j)
    if f > 0:
        fade = np.linspace(0, 1, f, dtype=np.float32)
        mid = head[-f:] * (1 - fade) + vp[j : j + f] * fade
        out = np.concatenate([head[:-f], mid, vp[j + f :]])
    else:
        out = np.concatenate([head, vp[j:]])
    info = f"前 {k / sr:.2f}s 原始录音（音量×{gain:.2f}），之后语音处理（对齐修正 {lag / sr * 1000:+.0f}ms）"
    return out.astype(np.float32), info
