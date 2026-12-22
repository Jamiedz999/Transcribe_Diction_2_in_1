"""Pure-Python dictation ASR model selection, persistence, cache check, and hot-swap controller."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import logging
import os
from pathlib import Path
import threading
from typing import Any, Iterator

try:
    import core.textproc as _textproc
except ImportError:
    import textproc as _textproc  # type: ignore[no-redef]

try:
    import dictation.postprocess as _postprocess
except ImportError:
    import postprocess as _postprocess  # type: ignore[no-redef]

DEFAULT_QWEN_MODEL: str = _textproc.DEFAULT_QWEN_MODEL
MODEL_1_7B_8BIT: str = DEFAULT_QWEN_MODEL
MODEL_0_6B: str = "Qwen/Qwen3-ASR-0.6B"
ASR_MODEL_ENV_VAR = "QWEN_DICTATION_MODEL"
ASR_MODEL_SETTING_KEY = "asr_model"
HF_ALLOW_PATTERNS: tuple[str, ...] = ("*.json", "*.safetensors", "*.txt", "*.model")


class SwitchStatus(str, Enum):
    """Lifecycle states returned by ASR model switch requests and completions."""

    STARTED = "started"
    SWITCHED = "switched"
    FAILED = "failed"
    BLOCKED_RECORDING = "blocked_recording"
    BLOCKED_ENV = "blocked_env"
    BLOCKED_BUSY = "blocked_busy"
    NOOP = "noop"


@dataclass(frozen=True)
class ASRModelOption:
    """Selectable local ASR model preset shown in the menu bar."""

    model_id: str
    short_label: str
    menu_title: str


PRESET_ASR_MODELS: tuple[ASRModelOption, ...] = (
    ASRModelOption(
        model_id=MODEL_1_7B_8BIT,
        short_label="1.7B 8-bit",
        menu_title="1.7B 8-bit（默认，准度优先）",
    ),
    ASRModelOption(
        model_id=MODEL_0_6B,
        short_label="0.6B",
        menu_title="0.6B（轻量，速度与省内存优先）",
    ),
)

_PRESET_BY_ID: dict[str, ASRModelOption] = {opt.model_id: opt for opt in PRESET_ASR_MODELS}


@dataclass(frozen=True)
class ResolvedASRModel:
    """Resolved startup ASR model along with whether an env override is active."""

    model_id: str
    short_label: str
    env_override: bool
    persisted_model: str | None


@dataclass(frozen=True)
class ASRModelMenuEntry:
    """Menu item descriptor for the macOS ASR model switcher submenu."""

    title: str
    model_id: str | None
    checked: bool = False
    enabled: bool = False


@dataclass(frozen=True)
class ModelSwitchOutcome:
    """Result of requesting or completing a live ASR model switch."""

    status: SwitchStatus
    active_model: str
    target_model: str
    message: str
    downloaded: bool = False
    rolled_back: bool = False
    error: str | None = None


def format_asr_model_short_label(model_id: str) -> str:
    """Return a concise human-readable label for a model ID or local path."""
    cleaned = (model_id or "").strip()
    if not cleaned:
        return PRESET_ASR_MODELS[0].short_label
    preset = _PRESET_BY_ID.get(cleaned)
    if preset is not None:
        return preset.short_label
    return Path(cleaned).name or cleaned


def resolve_asr_model(
    settings: Mapping[str, object] | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> ResolvedASRModel:
    """Resolve active ASR model: QWEN_DICTATION_MODEL env > settings.json > default 1.7B 8-bit."""
    env_map = os.environ if env is None else env
    raw_env = env_map.get(ASR_MODEL_ENV_VAR)
    env_model = raw_env.strip() if isinstance(raw_env, str) and raw_env.strip() else None

    persisted_raw = settings.get(ASR_MODEL_SETTING_KEY) if isinstance(settings, Mapping) else None
    persisted = (
        persisted_raw.strip()
        if isinstance(persisted_raw, str) and persisted_raw.strip()
        else None
    )

    if env_model:
        return ResolvedASRModel(
            model_id=env_model,
            short_label=format_asr_model_short_label(env_model),
            env_override=True,
            persisted_model=persisted,
        )
    chosen = persisted or MODEL_1_7B_8BIT
    return ResolvedASRModel(
        model_id=chosen,
        short_label=format_asr_model_short_label(chosen),
        env_override=False,
        persisted_model=persisted,
    )


def persist_asr_model(
    settings_path: Path,
    settings: dict[str, object],
    model_id: str,
) -> str:
    """Atomically save the selected ASR model to settings.json while preserving all other settings."""
    cleaned = (model_id or "").strip()
    if not cleaned:
        raise ValueError("识别模型 ID 不能为空")
    settings[ASR_MODEL_SETTING_KEY] = cleaned
    _postprocess.save_settings(settings_path, settings)
    return cleaned


def build_asr_model_menu_entries(
    current_model: str,
    *,
    env_override: bool = False,
    switching_to: str | None = None,
) -> tuple[str, list[ASRModelMenuEntry]]:
    """Build submenu title and menu entries for the macOS '切换识别模型' submenu."""
    current_short = format_asr_model_short_label(current_model)
    entries: list[ASRModelMenuEntry] = []

    if env_override:
        submenu_title = f"切换识别模型（环境变量：{current_short}）"
        entries.append(
            ASRModelMenuEntry(
                title=f"已由环境变量 {ASR_MODEL_ENV_VAR} 覆写（菜单切换暂不可用）",
                model_id=None,
                enabled=False,
            )
        )
        items_enabled = False
    elif switching_to:
        target_short = format_asr_model_short_label(switching_to)
        submenu_title = f"切换识别模型（加载 {target_short} 中…）"
        items_enabled = False
    else:
        submenu_title = f"切换识别模型（当前：{current_short}）"
        items_enabled = True

    for opt in PRESET_ASR_MODELS:
        entries.append(
            ASRModelMenuEntry(
                title=opt.menu_title,
                model_id=opt.model_id,
                checked=(opt.model_id == current_model),
                enabled=items_enabled,
            )
        )
    if current_model and current_model not in _PRESET_BY_ID:
        entries.append(
            ASRModelMenuEntry(
                title=f"自定义：{current_model}",
                model_id=current_model,
                checked=True,
                enabled=items_enabled,
            )
        )
    return submenu_title, entries


def _has_complete_model_files(model_dir: Path) -> bool:
    """Return True if *model_dir* contains config.json and at least one safetensors weight file."""
    try:
        if not model_dir.is_dir() or not (model_dir / "config.json").is_file():
            return False
        return any(model_dir.glob("*.safetensors"))
    except OSError:
        return False


def is_asr_model_cached(
    model_id: str,
    *,
    snapshot_download_fn: Callable[..., Any] | None = None,
) -> bool:
    """Return True if *model_id* exists as a complete local folder or local HuggingFace cache."""
    cleaned = (model_id or "").strip()
    if not cleaned:
        return False
    local_path = Path(cleaned).expanduser()
    if _has_complete_model_files(local_path):
        return True

    downloader = snapshot_download_fn
    if downloader is None:
        try:
            from huggingface_hub import snapshot_download as downloader
        except Exception:  # noqa: BLE001
            return False

    try:
        resolved = downloader(
            repo_id=cleaned,
            allow_patterns=list(HF_ALLOW_PATTERNS),
            local_files_only=True,
        )
    except Exception:  # noqa: BLE001
        return False
    if not resolved:
        return False
    return _has_complete_model_files(Path(str(resolved)))


_HF_OFFLINE_LOCK = threading.RLock()


@contextmanager
def temporary_hf_online() -> Iterator[None]:
    """Temporarily disable HF_HUB_OFFLINE (env + huggingface_hub.constants) and restore on exit."""
    with _HF_OFFLINE_LOCK:
        prev_hf_env = os.environ.get("HF_HUB_OFFLINE")
        prev_tf_env = os.environ.get("TRANSFORMERS_OFFLINE")
        hf_constants = None
        prev_hf_const = None
        prev_tf_const = None
        has_tf_const = False
        try:
            import huggingface_hub.constants as hf_constants  # type: ignore[import-not-found]
        except Exception:  # noqa: BLE001
            hf_constants = None

        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
        if hf_constants is not None:
            prev_hf_const = getattr(hf_constants, "HF_HUB_OFFLINE", None)
            setattr(hf_constants, "HF_HUB_OFFLINE", False)
            if hasattr(hf_constants, "TRANSFORMERS_OFFLINE"):
                has_tf_const = True
                prev_tf_const = getattr(hf_constants, "TRANSFORMERS_OFFLINE", None)
                setattr(hf_constants, "TRANSFORMERS_OFFLINE", False)
        try:
            yield
        finally:
            if prev_hf_env is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_hf_env
            if prev_tf_env is None:
                os.environ.pop("TRANSFORMERS_OFFLINE", None)
            else:
                os.environ["TRANSFORMERS_OFFLINE"] = prev_tf_env
            if hf_constants is not None:
                if prev_hf_const is not None:
                    setattr(hf_constants, "HF_HUB_OFFLINE", prev_hf_const)
                if has_tf_const and prev_tf_const is not None:
                    setattr(hf_constants, "TRANSFORMERS_OFFLINE", prev_tf_const)


class ASRModelSwitcher:
    """Coordinates safe, serialized hot-switching of the dictation ASR model with rollback."""

    def __init__(
        self,
        *,
        initial_model: str,
        env_override: bool,
        coordinator: Any,
        load_model_fn: Callable[[str], Any],
        settings_path: Path,
        settings: dict[str, object],
        is_recording_fn: Callable[[], bool],
        is_cached_fn: Callable[[str], bool] = is_asr_model_cached,
        online_context_fn: Callable[[], Any] = temporary_hf_online,
        persist_fn: Callable[[str], None] | None = None,
        on_model_activated: Callable[[str], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        on_complete: Callable[[ModelSwitchOutcome], None] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._current_model = initial_model
        self._env_override = bool(env_override)
        self._switching_to: str | None = None
        self._coordinator = coordinator
        self._load_model_fn = load_model_fn
        self._settings_path = settings_path
        self._settings = settings
        self._is_recording_fn = is_recording_fn
        self._is_cached_fn = is_cached_fn
        self._online_context_fn = online_context_fn
        self._persist_fn = persist_fn
        self._on_model_activated = on_model_activated
        self._on_status = on_status
        self._on_complete = on_complete
        self._logger = logger if logger is not None else logging.getLogger("qwen-dictation")

    @property
    def current_model(self) -> str:
        with self._lock:
            return self._current_model

    @property
    def env_override(self) -> bool:
        return self._env_override

    @property
    def switching_to(self) -> str | None:
        with self._lock:
            return self._switching_to

    @property
    def is_switching(self) -> bool:
        with self._lock:
            return self._switching_to is not None

    def load_with_offline_fallback(self, model_id: str, *, cached_hint: bool | None = None) -> tuple[Any, bool]:
        """Load *model_id*, temporarily allowing network download when not cached or offline load fails.

        Returns ``(model_obj, downloaded_online)``.
        """
        cached = self._is_cached_fn(model_id) if cached_hint is None else cached_hint
        if cached:
            try:
                return self._load_model_fn(model_id), False
            except Exception as offline_exc:
                self._logger.warning(
                    "离线加载 %s 失败（%s），将临时允许联网拉取后重试",
                    model_id,
                    offline_exc,
                )

        if self._on_status is not None:
            self._on_status(f"下载/加载模型中（{format_asr_model_short_label(model_id)}）…")
        with self._online_context_fn():
            return self._load_model_fn(model_id), True

    def request_switch(self, target_model: str):
        """Validate guards and enqueue an asynchronous hot-swap on the ASR coordinator.

        Returns ``(immediate_outcome, future_or_none)``.
        """
        cleaned_target = (target_model or "").strip()
        if not cleaned_target:
            return (
                ModelSwitchOutcome(
                    status=SwitchStatus.NOOP,
                    active_model=self.current_model,
                    target_model="",
                    message="识别模型名称无效",
                ),
                None,
            )

        with self._lock:
            current = self._current_model
            if self._env_override:
                return (
                    ModelSwitchOutcome(
                        status=SwitchStatus.BLOCKED_ENV,
                        active_model=current,
                        target_model=cleaned_target,
                        message=f"当前由环境变量 {ASR_MODEL_ENV_VAR} 指定模型，无法从菜单切换",
                    ),
                    None,
                )
            if self._switching_to is not None:
                return (
                    ModelSwitchOutcome(
                        status=SwitchStatus.BLOCKED_BUSY,
                        active_model=current,
                        target_model=cleaned_target,
                        message=f"正在切换到 {format_asr_model_short_label(self._switching_to)}，请稍候",
                    ),
                    None,
                )
            if cleaned_target == current:
                return (
                    ModelSwitchOutcome(
                        status=SwitchStatus.NOOP,
                        active_model=current,
                        target_model=cleaned_target,
                        message=f"当前已使用 {format_asr_model_short_label(current)}",
                    ),
                    None,
                )
            if self._is_recording_fn():
                return (
                    ModelSwitchOutcome(
                        status=SwitchStatus.BLOCKED_RECORDING,
                        active_model=current,
                        target_model=cleaned_target,
                        message="正在录音中，请等录音结束后再切换识别模型",
                    ),
                    None,
                )
            self._switching_to = cleaned_target

        target_short = format_asr_model_short_label(cleaned_target)
        start_msg = f"下载/加载模型中（{target_short}）…"
        downloaded_flag = {"value": False}
        rollback_ok = {"value": False}

        def _load_target() -> Any:
            model_obj, downloaded = self.load_with_offline_fallback(cleaned_target)
            downloaded_flag["value"] = downloaded
            return model_obj

        def _rollback_previous() -> Any:
            self._logger.warning(
                "切换到 %s 失败，正在回滚至原模型 %s",
                cleaned_target,
                current,
            )
            if self._on_status is not None:
                self._on_status(f"切换失败，正在回滚至 {format_asr_model_short_label(current)}…")
            restored = self._load_model_fn(current)
            rollback_ok["value"] = True
            return restored

        try:
            if self._on_status is not None:
                self._on_status(start_msg)
            fut = self._coordinator.switch_model(_load_target, rollback_load=_rollback_previous)
        except Exception:
            with self._lock:
                self._switching_to = None
            raise

        def _on_done(done_fut) -> None:
            if done_fut.cancelled():
                with self._lock:
                    self._current_model = current
                    self._switching_to = None
                outcome = ModelSwitchOutcome(
                    status=SwitchStatus.FAILED,
                    active_model=current,
                    target_model=cleaned_target,
                    message=f"切换 {target_short} 已取消",
                    rolled_back=False,
                    error="cancelled",
                )
                if self._on_complete is not None:
                    self._on_complete(outcome)
                return

            exc = done_fut.exception()
            if exc is None:
                with self._lock:
                    self._current_model = cleaned_target
                    self._switching_to = None
                try:
                    if self._persist_fn is not None:
                        self._persist_fn(cleaned_target)
                    else:
                        persist_asr_model(self._settings_path, self._settings, cleaned_target)
                except OSError:
                    self._logger.exception("保存识别模型选择到 settings.json 失败")
                if self._on_model_activated is not None:
                    try:
                        self._on_model_activated(cleaned_target)
                    except Exception:  # noqa: BLE001
                        self._logger.exception("同步更新本地共享 ASR 服务模型标识失败")
                outcome = ModelSwitchOutcome(
                    status=SwitchStatus.SWITCHED,
                    active_model=cleaned_target,
                    target_model=cleaned_target,
                    message=f"已切换识别模型：{target_short}",
                    downloaded=downloaded_flag["value"],
                )
            else:
                with self._lock:
                    self._current_model = current
                    self._switching_to = None
                err_text = str(exc).strip() or exc.__class__.__name__
                prev_short = format_asr_model_short_label(current)
                if rollback_ok["value"]:
                    fail_msg = f"切换 {target_short} 失败，已回滚至 {prev_short}"
                else:
                    fail_msg = f"切换 {target_short} 失败，原模型 {prev_short} 回滚也失败，请查看日志"
                outcome = ModelSwitchOutcome(
                    status=SwitchStatus.FAILED,
                    active_model=current,
                    target_model=cleaned_target,
                    message=fail_msg,
                    downloaded=downloaded_flag["value"],
                    rolled_back=rollback_ok["value"],
                    error=err_text,
                )
            if self._on_complete is not None:
                self._on_complete(outcome)

        try:
            fut.add_done_callback(_on_done)
        except Exception:
            with self._lock:
                self._switching_to = None
            raise

        return (
            ModelSwitchOutcome(
                status=SwitchStatus.STARTED,
                active_model=current,
                target_model=cleaned_target,
                message=start_msg,
            ),
            fut,
        )
