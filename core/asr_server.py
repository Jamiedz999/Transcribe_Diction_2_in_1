"""Loopback-only local ASR server, serialized worker coordinator, and CLI client.

Enables `qwen-transcribe` to reuse the already-loaded Qwen3-ASR MLX model held by
`QwenDictation.app` over `127.0.0.1` instead of loading a second copy into unified memory.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass
import errno
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import itertools
import json
import logging
import os
from pathlib import Path
import queue
import tempfile
import threading
from typing import Any, TypeVar
import urllib.error
import urllib.parse
import urllib.request

T = TypeVar("T")

SERVICE_NAME = "qwen-dictation-asr"
LOOPBACK_HOST = "127.0.0.1"
DEFAULT_SERVER_PORT = 18321
DEFAULT_HEALTH_TIMEOUT_SEC = 1.0
DEFAULT_TRANSCRIBE_TIMEOUT_SEC = 3600.0
MAX_RAW_UPLOAD_BYTES = 256 * 1024 * 1024  # 256 MiB

PRIORITY_DICTATION = 0
PRIORITY_EXTERNAL = 1
_PRIORITY_STOP = -1

_SENTINEL_STOP = object()
_SENTINEL_WARMUP = object()
_SENTINEL_TOUCH = object()


@dataclass(frozen=True)
class _SwitchModelTask:
    load_new: Callable[[], Any]
    rollback_load: Callable[[], Any] | None = None

_ALLOWED_HOST_NAMES = frozenset({"127.0.0.1", "localhost", "[::1]"})
_CONTENT_TYPE_EXT = {
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/mp4": ".m4a",
    "audio/m4a": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/flac": ".flac",
    "audio/ogg": ".ogg",
    "audio/webm": ".webm",
    "video/mp4": ".mp4",
}

log = logging.getLogger("qwen-dictation.asr-server")


def default_discovery_path() -> Path:
    return Path.home() / ".cache" / "qwen-dictation" / "server.json"


def _loopback_opener() -> urllib.request.OpenerDirector:
    """Return an opener that never routes loopback traffic through system/env proxies."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _is_loopback_host_header(host_header: str | None) -> bool:
    if not host_header:
        return True
    raw = host_header.strip().lower()
    if raw.startswith("["):
        bracket_end = raw.find("]")
        if bracket_end < 0:
            return False
        hostname = raw[: bracket_end + 1]
    else:
        hostname = raw.split(":", 1)[0]
    return hostname in _ALLOWED_HOST_NAMES


def _parse_bool_flag(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def _safe_suffix(filename: str | None, content_type: str = "") -> str:
    if filename:
        ext = Path(filename).suffix.lower()
        if ext and len(ext) <= 10 and ext[1:].isalnum():
            return ext
    mime = content_type.split(";", 1)[0].strip().lower()
    return _CONTENT_TYPE_EXT.get(mime, ".audio")


class LocalASRServerError(RuntimeError):
    """Error raised when the local loopback ASR server rejects or fails a request."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class TranscribeRequest:
    """Validated transcription request handed to the server's ASR backend."""

    audio_path: Path
    language: str | None = None
    context: str = ""
    return_timestamps: bool = False
    use_vad: bool = False
    diarize: bool = False
    num_speakers: int | None = None
    replacement_rules: tuple[tuple[str, str], ...] = ()
    is_temp_upload: bool = False


@dataclass(frozen=True)
class ServerHealth:
    """Parsed `/health` response from a reachable local dictation ASR server."""

    url: str
    model: str
    model_loaded: bool
    busy: bool
    vad_available: bool
    diarize_available: bool
    pid: int | None = None


class ASRJobCoordinator:
    """Single-threaded serialized executor that shares one loaded model and idle unload lifecycle.

    All MLX inference (live dictation and external HTTP transcription requests) executes
    exclusively on the coordinator's single worker thread, preventing concurrent Metal GPU
    access while letting higher-priority live dictation jobs jump ahead of queued CLI chunks.
    Every executed job resets the idle unload timer.
    """

    def __init__(
        self,
        *,
        load_model: Callable[[], Any],
        unload_model: Callable[[], None],
        idle_unload_sec: float = 30 * 60,
        preload_on_start: bool = True,
        on_load_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self._load_model = load_model
        self._unload_model = unload_model
        self._idle_unload_sec = float(idle_unload_sec)
        self._preload_on_start = preload_on_start
        self._on_load_error = on_load_error

        self._queue: queue.PriorityQueue[tuple[int, int, Any, Future[Any] | None]] = queue.PriorityQueue()
        self._seq = itertools.count()
        self._state_lock = threading.Lock()
        self._loaded_event = threading.Event()
        self._model: Any = None
        self._model_loaded = False
        self._busy = False
        self._pending_switches = 0
        self._stopped = False
        self._thread: threading.Thread | None = None

    @property
    def model_loaded(self) -> bool:
        with self._state_lock:
            return self._model_loaded

    @property
    def busy(self) -> bool:
        with self._state_lock:
            return self._busy

    @property
    def switching(self) -> bool:
        with self._state_lock:
            return self._pending_switches > 0

    def wait_until_loaded(self, timeout: float | None = None) -> bool:
        return self._loaded_event.wait(timeout=timeout)

    def start(self) -> None:
        with self._state_lock:
            if self._thread is not None:
                return
            self._stopped = False
            self._thread = threading.Thread(target=self._worker_loop, daemon=True, name="asr-worker")
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        with self._state_lock:
            self._stopped = True
            thread = self._thread
        if thread is None:
            self._drain_pending_futures()
            return
        self._queue.put((_PRIORITY_STOP, next(self._seq), _SENTINEL_STOP, None))
        thread.join(timeout=timeout)
        self._drain_pending_futures()
        if not thread.is_alive():
            with self._state_lock:
                if self._thread is thread:
                    self._thread = None

    def _drain_pending_futures(self) -> None:
        while True:
            try:
                _priority, _seq, payload, fut = self._queue.get_nowait()
            except queue.Empty:
                return
            if isinstance(payload, _SwitchModelTask):
                with self._state_lock:
                    self._pending_switches = max(0, self._pending_switches - 1)
            if fut is not None and not fut.done():
                fut.set_exception(RuntimeError("ASR worker has stopped"))

    def touch_idle_timer(self) -> None:
        """Reset the idle unload timer without loading the model if currently unloaded."""
        with self._state_lock:
            if self._stopped or not self._model_loaded:
                return
        self._queue.put((PRIORITY_EXTERNAL, next(self._seq), _SENTINEL_TOUCH, None))

    def warmup(self) -> None:
        """Schedule asynchronous model preload at dictation priority without waiting."""
        with self._state_lock:
            if self._stopped:
                return
        self._queue.put((PRIORITY_DICTATION, next(self._seq), _SENTINEL_WARMUP, None))

    def submit(self, fn: Callable[[Any], T], *, priority: int = PRIORITY_EXTERNAL) -> Future[T]:
        """Enqueue a callable `fn(loaded_model)` to run sequentially on the ASR worker thread."""
        fut: Future[T] = Future()
        with self._state_lock:
            if self._stopped:
                fut.set_exception(RuntimeError("ASR worker has stopped"))
                return fut
        self._queue.put((priority, next(self._seq), fn, fut))
        return fut

    def switch_model(
        self,
        load_new: Callable[[], Any],
        *,
        rollback_load: Callable[[], Any] | None = None,
        priority: int = PRIORITY_DICTATION,
    ) -> Future[Any]:
        """Unload the active model and load a replacement model serially on the ASR worker thread."""
        fut: Future[Any] = Future()
        with self._state_lock:
            if self._stopped:
                fut.set_exception(RuntimeError("ASR worker has stopped"))
                return fut
            self._pending_switches += 1
        task = _SwitchModelTask(load_new=load_new, rollback_load=rollback_load)
        self._queue.put((priority, next(self._seq), task, fut))
        return fut

    def _ensure_loaded(self) -> Any:
        if self._model_loaded:
            return self._model
        model = self._load_model()
        with self._state_lock:
            self._model = model
            self._model_loaded = True
            self._loaded_event.set()
        return model

    def _do_unload(self) -> None:
        with self._state_lock:
            if not self._model_loaded:
                return
            # Drop the coordinator's strong reference BEFORE calling unload_model()
            # so gc.collect() and Metal cache clearing can reclaim the model weights.
            self._model = None
            self._model_loaded = False
            self._loaded_event.clear()
        self._unload_model()

    def _worker_loop(self) -> None:
        if self._preload_on_start:
            try:
                self._ensure_loaded()
            except Exception as exc:  # noqa: BLE001
                log.exception("初始模型加载失败")
                if self._on_load_error is not None:
                    self._on_load_error(exc)

        while True:
            timeout = self._idle_unload_sec if (self._model_loaded and self._idle_unload_sec > 0) else None
            try:
                _priority, _seq, payload, fut = self._queue.get(timeout=timeout)
            except queue.Empty:
                self._do_unload()
                continue

            if payload is _SENTINEL_STOP:
                self._drain_pending_futures()
                break

            if payload is _SENTINEL_TOUCH:
                continue

            if payload is _SENTINEL_WARMUP:
                if not self._model_loaded:
                    try:
                        self._ensure_loaded()
                    except Exception as exc:  # noqa: BLE001
                        log.exception("预热模型加载失败")
                        if self._on_load_error is not None:
                            self._on_load_error(exc)
                continue

            if isinstance(payload, _SwitchModelTask):
                assert fut is not None
                if not fut.set_running_or_notify_cancel():
                    with self._state_lock:
                        self._pending_switches = max(0, self._pending_switches - 1)
                    continue
                with self._state_lock:
                    self._busy = True
                try:
                    self._do_unload()
                    try:
                        new_model = payload.load_new()
                    except Exception as exc:  # noqa: BLE001
                        if payload.rollback_load is not None:
                            try:
                                restored_model = payload.rollback_load()
                            except Exception:  # noqa: BLE001
                                log.exception("切换模型失败后回滚旧模型也失败")
                            else:
                                with self._state_lock:
                                    self._model = restored_model
                                    self._model_loaded = True
                                    self._loaded_event.set()
                        fut.set_exception(exc)
                    else:
                        with self._state_lock:
                            self._model = new_model
                            self._model_loaded = True
                            self._loaded_event.set()
                        fut.set_result(new_model)
                finally:
                    with self._state_lock:
                        self._busy = False
                        self._pending_switches = max(0, self._pending_switches - 1)
                continue

            assert fut is not None
            if not fut.set_running_or_notify_cancel():
                continue

            with self._state_lock:
                self._busy = True
            try:
                model = self._ensure_loaded()
                result = payload(model)
            except Exception as exc:  # noqa: BLE001
                fut.set_exception(exc)
            else:
                fut.set_result(result)
            finally:
                with self._state_lock:
                    self._busy = False


class _LoopbackHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class LocalASRServer:
    """Lightweight loopback-only (`127.0.0.1`) HTTP transcription server."""

    def __init__(
        self,
        *,
        model: str,
        coordinator: ASRJobCoordinator,
        transcribe_handler: Callable[[TranscribeRequest, ASRJobCoordinator], dict[str, Any]],
        host: str = LOOPBACK_HOST,
        port: int = DEFAULT_SERVER_PORT,
        fallback_ephemeral: bool = True,
        discovery_path: Path | None = None,
        vad_available: bool = False,
        diarize_available: bool = False,
    ) -> None:
        if host != LOOPBACK_HOST:
            raise ValueError(f"LocalASRServer must bind strictly to {LOOPBACK_HOST}, got {host!r}")
        self.host = host
        self._requested_port = int(port)
        self._fallback_ephemeral = fallback_ephemeral
        self._model_lock = threading.Lock()
        self._model = model
        self.coordinator = coordinator
        self._transcribe_handler = transcribe_handler
        self._discovery_path = discovery_path
        self.vad_available = bool(vad_available)
        self.diarize_available = bool(diarize_available)

        self._httpd: _LoopbackHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    @property
    def model(self) -> str:
        with self._model_lock:
            return self._model

    def set_model(self, model: str) -> None:
        """Update the advertised model ID and refresh the discovery file atomically."""
        cleaned = str(model or "").strip()
        if not cleaned:
            raise ValueError("model must be a non-empty string")
        with self._model_lock:
            self._model = cleaned
            running = self._httpd is not None
        if running:
            self._write_discovery_file()

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> None:
        if self._httpd is not None:
            return
        handler_cls = self._build_handler_class()
        try:
            httpd = _LoopbackHTTPServer((self.host, self._requested_port), handler_cls)
        except OSError as exc:
            if (
                self._fallback_ephemeral
                and self._requested_port != 0
                and exc.errno in (errno.EADDRINUSE, errno.EACCES)
            ):
                httpd = _LoopbackHTTPServer((self.host, 0), handler_cls)
            else:
                raise
        self._httpd = httpd
        self.port = int(httpd.server_address[1])
        self._write_discovery_file()
        self._thread = threading.Thread(target=httpd.serve_forever, daemon=True, name="asr-http")
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        httpd = self._httpd
        thread = self._thread
        self._httpd = None
        self._thread = None
        if httpd is not None:
            try:
                httpd.shutdown()
            finally:
                httpd.server_close()
        if thread is not None:
            thread.join(timeout=timeout)
        self._remove_discovery_file()

    def _health_payload(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "service": SERVICE_NAME,
            "model": self.model,
            "model_loaded": self.coordinator.model_loaded,
            "busy": self.coordinator.busy,
            "vad_available": self.vad_available,
            "diarize_available": self.diarize_available,
            "pid": os.getpid(),
        }

    def _write_discovery_file(self) -> None:
        if self._discovery_path is None:
            return
        try:
            self._discovery_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "service": SERVICE_NAME,
                "url": self.base_url,
                "host": self.host,
                "port": self.port,
                "pid": os.getpid(),
                "model": self.model,
            }
            tmp_path = self._discovery_path.with_name(
                f".{self._discovery_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
            os.replace(tmp_path, self._discovery_path)
        except OSError:
            log.exception("写入本地服务发现文件失败：%s", self._discovery_path)

    def _remove_discovery_file(self) -> None:
        if self._discovery_path is None or not self._discovery_path.exists():
            return
        try:
            data = json.loads(self._discovery_path.read_text(encoding="utf-8"))
            if data.get("pid") == os.getpid() and data.get("url") == self.base_url:
                self._discovery_path.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass

    def _build_handler_class(self) -> type[BaseHTTPRequestHandler]:
        parent = self

        class _RequestHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                log.debug("HTTP %s - " + format, self.address_string(), *args)

            def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def _validate_host(self) -> bool:
                if not _is_loopback_host_header(self.headers.get("Host")):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden host header"})
                    return False
                return True

            def do_GET(self) -> None:  # noqa: N802
                if not self._validate_host():
                    return
                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path == "/health":
                    self._send_json(HTTPStatus.OK, parent._health_payload())
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                if not self._validate_host():
                    return
                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path != "/transcribe":
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                    return

                content_length_raw = self.headers.get("Content-Length")
                try:
                    content_length = int(content_length_raw) if content_length_raw is not None else 0
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length"})
                    return
                if content_length < 0 or content_length > MAX_RAW_UPLOAD_BYTES:
                    self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "request body too large"})
                    return

                raw_body = self.rfile.read(content_length) if content_length > 0 else b""
                content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                temp_upload_path: Path | None = None

                try:
                    req_obj, requested_model, temp_upload_path = _parse_transcribe_http_request(
                        raw_body=raw_body,
                        content_type=content_type,
                        query_string=parsed.query,
                    )
                except _BadRequestError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return

                try:
                    if parent.coordinator.switching:
                        self._send_json(
                            HTTPStatus.CONFLICT,
                            {
                                "error": "model switch in progress; please retry or run locally",
                                "server_model": parent.model,
                            },
                        )
                        return
                    server_model = parent.model
                    if requested_model and requested_model != server_model:
                        self._send_json(
                            HTTPStatus.CONFLICT,
                            {
                                "error": (
                                    f"model mismatch: server hosts {server_model!r}, "
                                    f"requested {requested_model!r}"
                                ),
                                "server_model": server_model,
                            },
                        )
                        return
                    if req_obj.diarize and not parent.diarize_available:
                        self._send_json(
                            HTTPStatus.CONFLICT,
                            {"error": "diarization is not available in the local dictation server"},
                        )
                        return

                    parent.coordinator.touch_idle_timer()
                    result = parent._transcribe_handler(req_obj, parent.coordinator)
                    if not isinstance(result, dict):
                        raise TypeError("transcribe_handler must return a JSON-serializable dict")
                    payload = dict(result)
                    payload.setdefault("model", parent.model)
                    self._send_json(HTTPStatus.OK, payload)
                except Exception as exc:  # noqa: BLE001
                    log.exception("本地 ASR 服务处理 /transcribe 失败")
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc) or exc.__class__.__name__})
                finally:
                    if temp_upload_path is not None:
                        try:
                            temp_upload_path.unlink(missing_ok=True)
                        except OSError:
                            pass

        return _RequestHandler


class _BadRequestError(ValueError):
    pass


def _parse_num_speakers(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise _BadRequestError("num_speakers must be an integer")
    try:
        num = int(raw)
    except (TypeError, ValueError) as exc:
        raise _BadRequestError("num_speakers must be an integer") from exc
    if num <= 0:
        raise _BadRequestError("num_speakers must be positive")
    return num


def _parse_transcribe_http_request(
    *,
    raw_body: bytes,
    content_type: str,
    query_string: str,
) -> tuple[TranscribeRequest, str | None, Path | None]:
    if content_type == "application/json":
        try:
            data = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise _BadRequestError(f"invalid JSON body: {exc}") from exc
        if not isinstance(data, dict):
            raise _BadRequestError("JSON body must be an object")

        requested_model = str(data["model"]).strip() if data.get("model") else None
        language = str(data["language"]).strip() if data.get("language") else None
        context = str(data.get("context") or "")
        return_timestamps = _parse_bool_flag(data.get("return_timestamps"), default=False)
        use_vad = _parse_bool_flag(data.get("use_vad"), default=False)
        diarize = _parse_bool_flag(data.get("diarize"), default=False)
        num_speakers = _parse_num_speakers(data.get("num_speakers"))

        rules_raw = data.get("replacement_rules") or []
        if not isinstance(rules_raw, list):
            raise _BadRequestError("replacement_rules must be a list of [wrong, right] pairs")
        rules: list[tuple[str, str]] = []
        for entry in rules_raw:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise _BadRequestError("each replacement rule must have exactly 2 items")
            rules.append((str(entry[0]), str(entry[1])))

        audio_path_raw = data.get("audio_path")
        if not audio_path_raw:
            raise _BadRequestError("JSON body must provide audio_path")
        audio_path = Path(str(audio_path_raw)).expanduser().resolve()
        if not audio_path.is_file():
            raise _BadRequestError(f"audio_path does not exist: {audio_path}")
        return (
            TranscribeRequest(
                audio_path=audio_path,
                language=language,
                context=context,
                return_timestamps=return_timestamps,
                use_vad=use_vad,
                diarize=diarize,
                num_speakers=num_speakers,
                replacement_rules=tuple(rules),
                is_temp_upload=False,
            ),
            requested_model,
            None,
        )

    # Raw audio upload mode (e.g. Content-Type: audio/wav with query hints).
    if not raw_body:
        raise _BadRequestError("empty audio body")
    params = urllib.parse.parse_qs(query_string, keep_blank_values=False)

    def _q(name: str) -> str | None:
        vals = params.get(name)
        return vals[0] if vals else None

    requested_model = (_q("model") or "").strip() or None
    language = (_q("language") or "").strip() or None
    context = _q("context") or ""
    return_timestamps = _parse_bool_flag(_q("timestamps") or _q("return_timestamps"), default=False)
    use_vad = _parse_bool_flag(_q("vad") or _q("use_vad"), default=False)
    diarize = _parse_bool_flag(_q("diarize"), default=False)
    num_speakers = _parse_num_speakers(_q("num_speakers"))

    suffix = _safe_suffix(_q("filename"), content_type=content_type)
    tmp_path = _write_temp_audio(raw_body, suffix=suffix)
    return (
        TranscribeRequest(
            audio_path=tmp_path,
            language=language,
            context=context,
            return_timestamps=return_timestamps,
            use_vad=use_vad,
            diarize=diarize,
            num_speakers=num_speakers,
            is_temp_upload=True,
        ),
        requested_model,
        tmp_path,
    )


def _write_temp_audio(data: bytes, *, suffix: str) -> Path:
    fd, name = tempfile.mkstemp(prefix="qwen-asr-upload-", suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
    except Exception:
        try:
            os.unlink(name)
        except OSError:
            pass
        raise
    return Path(name)


def _normalize_loopback_url(url: str) -> str | None:
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        return None
    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme != "http":
        return None
    if (parsed.hostname or "").lower() not in {"127.0.0.1", "localhost", "::1"}:
        return None
    return cleaned


def resolve_candidate_server_urls(
    *,
    server_url: str | None = None,
    discovery_path: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Return ordered loopback candidate URLs: explicit arg > env > discovery file > default port."""
    candidates: list[str] = []

    def _add(raw: str | None) -> None:
        if not raw:
            return
        norm = _normalize_loopback_url(raw)
        if norm and norm not in candidates:
            candidates.append(norm)

    if server_url:
        _add(server_url)
        return candidates

    env_map = os.environ if env is None else env
    if (env_map.get("QWEN_ASR_SERVER_DISABLE") or "").strip().lower() in {"1", "true", "yes"}:
        return candidates
    env_url = (env_map.get("QWEN_ASR_SERVER_URL") or "").strip()
    if env_url:
        _add(env_url)
        return candidates

    path = discovery_path if discovery_path is not None else default_discovery_path()
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                _add(str(data.get("url") or ""))
    except (OSError, ValueError):
        pass

    env_port = (env_map.get("QWEN_ASR_SERVER_PORT") or "").strip()
    if env_port.isdigit():
        _add(f"http://{LOOPBACK_HOST}:{int(env_port)}")
    _add(f"http://{LOOPBACK_HOST}:{DEFAULT_SERVER_PORT}")
    return candidates


def probe_local_server(
    *,
    server_url: str | None = None,
    discovery_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_HEALTH_TIMEOUT_SEC,
) -> ServerHealth | None:
    """Return `ServerHealth` if a local Qwen dictation ASR server is reachable, else `None`."""
    opener = _loopback_opener()
    for base_url in resolve_candidate_server_urls(
        server_url=server_url,
        discovery_path=discovery_path,
        env=env,
    ):
        req = urllib.request.Request(f"{base_url}/health", method="GET")
        try:
            with opener.open(req, timeout=timeout) as resp:
                if resp.status != HTTPStatus.OK:
                    continue
                payload = json.loads(resp.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        if payload.get("status") != "ok" or payload.get("service") != SERVICE_NAME:
            continue
        model = str(payload.get("model") or "").strip()
        if not model:
            continue
        pid_raw = payload.get("pid")
        pid = int(pid_raw) if isinstance(pid_raw, int) and not isinstance(pid_raw, bool) else None
        return ServerHealth(
            url=base_url,
            model=model,
            model_loaded=bool(payload.get("model_loaded")),
            busy=bool(payload.get("busy")),
            vad_available=bool(payload.get("vad_available")),
            diarize_available=bool(payload.get("diarize_available")),
            pid=pid,
        )
    return None


def transcribe_via_server(
    base_url: str,
    *,
    audio_path: Path,
    model: str | None = None,
    language: str | None = None,
    context: str = "",
    return_timestamps: bool = False,
    use_vad: bool = True,
    diarize: bool = False,
    num_speakers: int | None = None,
    replacement_rules: list[tuple[str, str]] | None = None,
    timeout: float = DEFAULT_TRANSCRIBE_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Send a local file transcription request to the loopback ASR server and return JSON result."""
    normalized = _normalize_loopback_url(base_url)
    if normalized is None:
        raise LocalASRServerError(f"refusing non-loopback server URL: {base_url!r}")

    body_dict: dict[str, Any] = {
        "audio_path": str(Path(audio_path).expanduser().resolve()),
        "context": context or "",
        "return_timestamps": bool(return_timestamps),
        "use_vad": bool(use_vad),
        "diarize": bool(diarize),
    }
    if model:
        body_dict["model"] = model
    if language:
        body_dict["language"] = language
    if num_speakers is not None:
        body_dict["num_speakers"] = int(num_speakers)
    if replacement_rules:
        body_dict["replacement_rules"] = [[w, r] for w, r in replacement_rules]

    raw = json.dumps(body_dict, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{normalized}/transcribe",
        data=raw,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    opener = _loopback_opener()
    try:
        with opener.open(req, timeout=timeout) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            err_body = json.loads(exc.read().decode("utf-8"))
            if isinstance(err_body, dict) and err_body.get("error"):
                detail = str(err_body["error"])
        except Exception:  # noqa: BLE001
            detail = exc.reason or ""
        raise LocalASRServerError(
            detail or f"HTTP {exc.code}",
            status_code=int(exc.code),
        ) from exc
    except (OSError, urllib.error.URLError) as exc:
        raise LocalASRServerError(f"无法连接本地 ASR 服务：{exc}") from exc
    except ValueError as exc:
        raise LocalASRServerError(f"本地 ASR 服务返回了无效 JSON：{exc}") from exc

    if not isinstance(parsed, dict) or "text" not in parsed:
        raise LocalASRServerError("本地 ASR 服务返回格式缺少 text 字段")
    return parsed
