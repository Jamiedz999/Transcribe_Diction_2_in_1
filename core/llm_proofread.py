"""Reusable LLM proofreading component (pure Python stdlib, Python 3.9+)."""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import threading
import time
from typing import Mapping, Sequence
import urllib.error
import urllib.request


DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_DICTATION_TIMEOUT_SECONDS = 5.0
CHECKPOINT_VERSION = 1


class ProofreadError(RuntimeError):
    """Base error for LLM proofreading failures."""


class TransientProofreadError(ProofreadError):
    """Retryable proofreading error (rate limit, timeout, 5xx, malformed model reply)."""


class PermanentProofreadError(ProofreadError):
    """Non-retryable proofreading error (auth failure, bad URL/model, invalid config)."""


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    api_key: str
    model: str
    timeout: float = DEFAULT_TIMEOUT_SECONDS
    reasoning_effort: str | None = None


@dataclass(frozen=True)
class ProofreadItem:
    id: int
    text: str


def _normalize_cue_text(value: str) -> str:
    normalized = value.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in normalized.split("\n") if line.strip()]
    return "\n".join(lines)


def checked_corrections(payload: object, items: Sequence[ProofreadItem]) -> list[str]:
    """Validate proofreading JSON response while safely allowing multiline cue text."""
    if not isinstance(payload, dict) or not isinstance(payload.get("corrections"), list):
        raise ValueError("校订结果不是 corrections 数组")
    raw_items = payload["corrections"]
    expected_ids = [item.id for item in items]
    actual_ids = [entry.get("id") for entry in raw_items if isinstance(entry, dict)]
    if len(raw_items) != len(items) or actual_ids != expected_ids:
        raise ValueError("校订结果的编号或数量与原文不一致")

    cleaned_texts: list[str] = []
    for entry in raw_items:
        value = entry.get("text")
        if not isinstance(value, str):
            raise ValueError("校订结果含非字符串文本")
        cleaned = _normalize_cue_text(value)
        if not cleaned:
            raise ValueError("校订结果含空文本")
        cleaned_texts.append(cleaned)
    return cleaned_texts


def default_llm_config_path() -> Path:
    return Path.home() / ".config" / "qwen-dictation" / "llm.json"


DEFAULT_LLM_CONFIG_TEMPLATE: dict[str, object] = {
    "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
    "api_key": "",
    "model": "gemini-2.5-flash-lite",
    "reasoning_effort": "",
    "timeout": 60,
    "dictation_timeout": 5,
}


def ensure_llm_config_file(path: Path | None = None) -> Path:
    """Create a starter llm.json (mode 0600) if missing and return its path."""
    target = Path(path) if path is not None else default_llm_config_path()
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(DEFAULT_LLM_CONFIG_TEMPLATE, ensure_ascii=False, indent=2) + "\n"
    fd = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
    except Exception:
        try:
            target.unlink()
        except OSError:
            pass
        raise
    return target


def _normalize_base_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    if cleaned.endswith("/chat/completions"):
        cleaned = cleaned[: -len("/chat/completions")].rstrip("/")
    return cleaned


def _read_config_file(path: Path) -> dict[str, object]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        return {}
    except ValueError as exc:
        raise ValueError(f"无法解析 LLM 配置文件 {path}：{exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"LLM 配置文件 {path} 必须是 JSON 对象")
    return raw


def _first_non_empty(*values: object) -> str:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _parse_positive_timeout(raw_timeout: object, label: str = "LLM timeout") -> float:
    if isinstance(raw_timeout, bool):
        raise ValueError(f"无效的 {label} 配置：{raw_timeout!r}")
    try:
        resolved_timeout = float(raw_timeout)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"无效的 {label} 配置：{raw_timeout!r}") from exc
    if resolved_timeout <= 0:
        raise ValueError(f"{label} 必须大于 0")
    return resolved_timeout


def _build_llm_config(
    *,
    file_path: Path,
    file_data: Mapping[str, object],
    env_map: Mapping[str, str],
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    timeout: float | None = None,
    reasoning_effort: str | None = None,
) -> LLMConfig:
    resolved_url = _normalize_base_url(
        _first_non_empty(
            base_url,
            env_map.get("LLM_API_BASE_URL"),
            env_map.get("OPENAI_BASE_URL"),
            file_data.get("base_url"),
        )
    )
    resolved_key = _first_non_empty(
        api_key,
        env_map.get("LLM_API_KEY"),
        env_map.get("OPENAI_API_KEY"),
        file_data.get("api_key"),
    )
    resolved_model = _first_non_empty(
        model,
        env_map.get("LLM_MODEL"),
        env_map.get("OPENAI_MODEL"),
        file_data.get("model"),
    )
    resolved_reasoning_effort = (
        _first_non_empty(
            reasoning_effort,
            env_map.get("LLM_REASONING_EFFORT"),
            file_data.get("reasoning_effort"),
        )
        or None
    )

    raw_timeout: object
    env_timeout = env_map.get("LLM_TIMEOUT")
    if timeout is not None:
        raw_timeout = timeout
    elif isinstance(env_timeout, str) and env_timeout.strip():
        raw_timeout = env_timeout.strip()
    elif "timeout" in file_data and file_data["timeout"] is not None:
        raw_timeout = file_data["timeout"]
    else:
        raw_timeout = DEFAULT_TIMEOUT_SECONDS

    resolved_timeout = _parse_positive_timeout(raw_timeout)

    missing = []
    if not resolved_url:
        missing.append("base_url (--api-base-url / LLM_API_BASE_URL)")
    if not resolved_key:
        missing.append("api_key (--api-key / LLM_API_KEY)")
    if not resolved_model:
        missing.append("model (--api-model / LLM_MODEL)")
    if missing:
        raise ValueError(
            "缺少 API 校订配置："
            + "、".join(missing)
            + f"；也可配置在 {file_path}"
        )

    return LLMConfig(
        base_url=resolved_url,
        api_key=resolved_key,
        model=resolved_model,
        timeout=resolved_timeout,
        reasoning_effort=resolved_reasoning_effort,
    )


def load_llm_config(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    timeout: float | None = None,
    reasoning_effort: str | None = None,
    config_path: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> LLMConfig:
    """Load OpenAI-compatible API config with precedence: explicit args > env > config file."""
    env_map = os.environ if env is None else env
    file_path = Path(config_path) if config_path is not None else default_llm_config_path()
    file_data = _read_config_file(file_path)
    return _build_llm_config(
        file_path=file_path,
        file_data=file_data,
        env_map=env_map,
        base_url=base_url,
        api_key=api_key,
        model=model,
        timeout=timeout,
        reasoning_effort=reasoning_effort,
    )


def load_dictation_llm_config(
    *,
    config_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    default_timeout: float = DEFAULT_DICTATION_TIMEOUT_SECONDS,
) -> LLMConfig:
    """Load LLM config tailored for low-latency voice dictation.

    Uses LLM_DICTATION_TIMEOUT or llm.json's ``dictation_timeout`` when set;
    otherwise caps the general timeout at ``default_timeout`` so stricter user
    timeouts (e.g. 2s) are respected while long batch timeouts (e.g. 60s) stay fast.
    """
    env_map = os.environ if env is None else env
    file_path = Path(config_path) if config_path is not None else default_llm_config_path()
    file_data = _read_config_file(file_path)

    explicit_dictation_timeout: float | None = None
    env_dict_timeout = env_map.get("LLM_DICTATION_TIMEOUT")
    if isinstance(env_dict_timeout, str) and env_dict_timeout.strip():
        explicit_dictation_timeout = _parse_positive_timeout(
            env_dict_timeout.strip(), label="LLM_DICTATION_TIMEOUT"
        )
    elif file_data.get("dictation_timeout") is not None:
        explicit_dictation_timeout = _parse_positive_timeout(
            file_data["dictation_timeout"], label="dictation_timeout"
        )

    cfg = _build_llm_config(
        file_path=file_path,
        file_data=file_data,
        env_map=env_map,
        timeout=explicit_dictation_timeout,
    )
    if explicit_dictation_timeout is not None:
        return cfg
    capped_timeout = min(cfg.timeout, _parse_positive_timeout(default_timeout, label="default_timeout"))
    if capped_timeout == cfg.timeout:
        return cfg
    return LLMConfig(
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        model=cfg.model,
        timeout=capped_timeout,
        reasoning_effort=cfg.reasoning_effort,
    )


def _compute_fingerprint(
    items: Sequence[ProofreadItem],
    batch_size: int,
    overlap: int,
    checkpoint_key: str | None,
) -> str:
    hasher = hashlib.sha256()
    payload = {
        "v": CHECKPOINT_VERSION,
        "batch_size": batch_size,
        "overlap": overlap,
        "key": checkpoint_key or "",
        "items": [[item.id, item.text] for item in items],
    }
    hasher.update(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return hasher.hexdigest()


def _load_checkpoint(path: Path, fingerprint: str, expected_sizes: dict[int, int]) -> dict[int, list[str]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    if raw.get("version") != CHECKPOINT_VERSION or raw.get("fingerprint") != fingerprint:
        return {}
    raw_batches = raw.get("batches")
    if not isinstance(raw_batches, dict):
        return {}
    loaded: dict[int, list[str]] = {}
    for key, texts in raw_batches.items():
        if not isinstance(key, str) or not key.isdigit():
            continue
        idx = int(key)
        expected_len = expected_sizes.get(idx)
        if (
            expected_len is not None
            and isinstance(texts, list)
            and len(texts) == expected_len
            and all(isinstance(t, str) and t.strip() for t in texts)
        ):
            loaded[idx] = list(texts)
    return loaded


def _save_checkpoint(path: Path, fingerprint: str, results: dict[int, list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": CHECKPOINT_VERSION,
        "fingerprint": fingerprint,
        "batches": {str(idx): texts for idx, texts in sorted(results.items())},
    }
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def proofread_batches(
    items: Sequence[ProofreadItem],
    run_batch: Callable[[list[ProofreadItem], list[ProofreadItem]], list[str]],
    *,
    batch_size: int = 40,
    overlap: int = 3,
    max_workers: int = 1,
    max_retries: int = 3,
    retry_delay: float = 1.0,
    sleep_fn: Callable[[float], None] | None = None,
    checkpoint_path: Path | None = None,
    checkpoint_key: str | None = None,
    cleanup_checkpoint: bool = True,
    validate_batch: Callable[[list[ProofreadItem], list[str]], None] | None = None,
) -> list[str]:
    """Run batch proofreading with read-only overlap, concurrency, retry, and incremental resume."""
    if batch_size <= 0:
        raise ValueError("batch_size 必须大于 0")
    if overlap < 0:
        raise ValueError("overlap 不能为负数")
    if max_workers <= 0:
        raise ValueError("max_workers 必须大于 0")
    if max_retries <= 0:
        raise ValueError("max_retries 必须大于 0")
    if not items:
        return []

    item_list = list(items)
    batches: list[tuple[int, list[ProofreadItem], list[ProofreadItem]]] = []
    expected_sizes: dict[int, int] = {}
    for batch_idx, offset in enumerate(range(0, len(item_list), batch_size)):
        batch = item_list[offset : offset + batch_size]
        ctx_start = max(0, offset - overlap)
        context = item_list[ctx_start:offset] if overlap > 0 and offset > 0 else []
        batches.append((batch_idx, batch, context))
        expected_sizes[batch_idx] = len(batch)

    ckpt = Path(checkpoint_path) if checkpoint_path is not None else None
    fingerprint = _compute_fingerprint(item_list, batch_size, overlap, checkpoint_key) if ckpt is not None else ""
    results: dict[int, list[str]] = _load_checkpoint(ckpt, fingerprint, expected_sizes) if ckpt is not None else {}
    pending = [entry for entry in batches if entry[0] not in results]

    lock = threading.Lock()
    abort = threading.Event()

    def _run_with_retry(entry: tuple[int, list[ProofreadItem], list[ProofreadItem]]) -> tuple[int, list[str]] | None:
        idx, batch, context = entry
        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            if abort.is_set():
                return None
            try:
                out = run_batch(batch, context)
                if len(out) != len(batch):
                    raise TransientProofreadError(
                        f"第 {idx + 1} 批校订数量不匹配：期望 {len(batch)}，实际 {len(out)}"
                    )
                if validate_batch is not None:
                    try:
                        validate_batch(batch, out)
                    except ProofreadError:
                        raise
                    except ValueError as exc:
                        raise TransientProofreadError(str(exc)) from exc
                if ckpt is not None:
                    with lock:
                        results[idx] = out
                        _save_checkpoint(ckpt, fingerprint, results)
                else:
                    with lock:
                        results[idx] = out
                return idx, out
            except PermanentProofreadError:
                abort.set()
                raise
            except TransientProofreadError as exc:
                last_exc = exc
                if attempt < max_retries and not abort.is_set():
                    delay = retry_delay * (2 ** (attempt - 1))
                    if delay > 0:
                        (sleep_fn or time.sleep)(delay)
        if abort.is_set():
            return None
        assert last_exc is not None
        raise last_exc

    first_error: Exception | None = None
    if pending:
        worker_count = min(max_workers, len(pending))
        if worker_count == 1:
            for entry in pending:
                _run_with_retry(entry)
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as pool:
                futures = [pool.submit(_run_with_retry, entry) for entry in pending]
                for future in as_completed(futures):
                    if future.cancelled():
                        continue
                    try:
                        future.result()
                    except PermanentProofreadError as exc:
                        abort.set()
                        if first_error is None or not isinstance(first_error, PermanentProofreadError):
                            first_error = exc
                        for other in futures:
                            other.cancel()
                    except Exception as exc:  # noqa: BLE001
                        if first_error is None:
                            first_error = exc

    if first_error is not None:
        raise first_error

    if ckpt is not None and cleanup_checkpoint:
        try:
            ckpt.unlink()
        except OSError:
            pass

    ordered: list[str] = []
    for idx in range(len(batches)):
        ordered.extend(results[idx])
    return ordered


PROOFREAD_SYSTEM_PROMPT = (
    "你是转录校对员。只纠正有上下文证据的明显错字、同音误听、专有名词和标点。"
    "保留原话、语言、条数、顺序以及多行字幕中原本的换行结构；不要补出未听到的事实，不要改写。"
    "不确定时保留原文。只返回 JSON 对象 {\"corrections\": [{\"id\": <int>, \"text\": <str>}, ...]}，"
    "每条 id 原样保留，不要输出任何额外说明。"
)

_TRANSIENT_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


def _format_hotwords(hotwords: Sequence[str] | None) -> str:
    if not hotwords:
        return ""
    return ", ".join(term.strip() for term in hotwords if term and term.strip())


def build_proofread_prompt(
    batch: Sequence[ProofreadItem],
    *,
    context_items: Sequence[ProofreadItem] = (),
    hotwords: Sequence[str] | None = None,
    include_system_instructions: bool = False,
) -> str:
    """Build the user prompt (or combined prompt for CLI agents) for one proofreading batch."""
    parts: list[str] = []
    if include_system_instructions:
        parts.append(PROOFREAD_SYSTEM_PROMPT)
    terms = _format_hotwords(hotwords)
    if terms:
        parts.append(
            "参考热词/专有名词表（仅当上下文和读音吻合时优先采用这些写法，不要凭空加入未听到的词）："
            + terms
        )
    if context_items:
        parts.append(
            "前文末尾片段（仅供上下文对照以保持人名/术语一致，禁止修改也不要放入 corrections 返回）："
            + json.dumps([{"id": item.id, "text": item.text} for item in context_items], ensure_ascii=False)
        )
    parts.append(
        "待校对条目（只返回这些 id 对应的 corrections JSON）：\n"
        + json.dumps([{"id": item.id, "text": item.text} for item in batch], ensure_ascii=False)
    )
    return "\n".join(parts)


def _default_http_post(
    url: str,
    headers: dict[str, str],
    body: dict[str, object],
    timeout: float,
) -> dict[str, object]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise TransientProofreadError("API 响应不是 JSON 对象")
    return parsed


def _parse_json_content(content: str) -> object:
    text = content.strip()
    fence_match = _CODE_FENCE_RE.match(text)
    if fence_match:
        text = fence_match.group(1).strip()
    try:
        return json.loads(text)
    except ValueError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except ValueError as exc:
                raise TransientProofreadError(f"模型返回的 JSON 无法解析：{exc}") from exc
        raise TransientProofreadError("模型返回内容不是有效 JSON")


class OpenAICompatibleClient:
    """Minimal stdlib OpenAI-compatible Chat Completions client."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        http_post: Callable[[str, dict[str, str], dict[str, object], float], dict[str, object]] | None = None,
    ) -> None:
        self.config = config
        self._http_post = http_post or _default_http_post

    @property
    def endpoint_url(self) -> str:
        return f"{self.config.base_url}/chat/completions"

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
        temperature: float = 0.0,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, object] = {
            "model": self.config.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.config.reasoning_effort:
            body["reasoning_effort"] = self.config.reasoning_effort

        try:
            payload = self._http_post(self.endpoint_url, headers, body, self.config.timeout)
        except ProofreadError:
            raise
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace").strip()[:300]
            except Exception:  # noqa: BLE001
                detail = ""
            msg = f"LLM API HTTP {exc.code}: {detail or exc.reason}"
            if exc.code in _TRANSIENT_HTTP_STATUSES or exc.code >= 500:
                raise TransientProofreadError(msg) from exc
            raise PermanentProofreadError(msg) from exc
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
            raise TransientProofreadError(f"LLM API 网络或超时错误：{exc}") from exc
        except ValueError as exc:
            raise TransientProofreadError(f"LLM API 响应解析失败：{exc}") from exc

        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise TransientProofreadError("LLM API 响应缺少 choices")
        message = choices[0].get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise TransientProofreadError("LLM API 响应缺少 message.content")
        return message["content"]

    def complete_json(self, system_prompt: str, user_prompt: str) -> object:
        raw_content = self.complete_text(system_prompt, user_prompt, json_mode=True)
        return _parse_json_content(raw_content)


def proofread_with_api(
    items: Sequence[ProofreadItem],
    client: OpenAICompatibleClient,
    *,
    hotwords: Sequence[str] | None = None,
    batch_size: int = 40,
    overlap: int = 3,
    max_workers: int = 4,
    max_retries: int = 3,
    retry_delay: float = 1.0,
    sleep_fn: Callable[[float], None] | None = None,
    checkpoint_path: Path | None = None,
    checkpoint_key: str | None = None,
    cleanup_checkpoint: bool = True,
    validate_batch: Callable[[list[ProofreadItem], list[str]], None] | None = None,
) -> list[str]:
    """Proofread ordered items concurrently via an OpenAI-compatible API."""

    def _run_batch(batch: list[ProofreadItem], context: list[ProofreadItem]) -> list[str]:
        user_prompt = build_proofread_prompt(batch, context_items=context, hotwords=hotwords)
        payload = client.complete_json(PROOFREAD_SYSTEM_PROMPT, user_prompt)
        try:
            return checked_corrections(payload, batch)
        except ValueError as exc:
            raise TransientProofreadError(str(exc)) from exc

    key_parts = [
        "api",
        client.config.base_url,
        client.config.model,
        ",".join(hotwords or ()),
        checkpoint_key or "",
    ]
    return proofread_batches(
        items,
        _run_batch,
        batch_size=batch_size,
        overlap=overlap,
        max_workers=max_workers,
        max_retries=max_retries,
        retry_delay=retry_delay,
        sleep_fn=sleep_fn,
        checkpoint_path=checkpoint_path,
        checkpoint_key="|".join(key_parts),
        cleanup_checkpoint=cleanup_checkpoint,
        validate_batch=validate_batch,
    )


DICTATION_SYSTEM_PROMPT = (
    "你是实时语音输入校对员。请快速修正语音识别文本中的同音错字、中英混排技术术语和明显口语重复，"
    "结合当前输入应用场景和热词表选用最贴合语境的写法。"
    "严格保持说话人的原意、语气与语言，不要改写意思、不要扩写、不要凭空补出未说过的内容；"
    "不确定时保留原文。只返回 JSON 对象 {\"text\": \"<校对后的最终文本>\"}，不要输出任何额外说明。"
)


def build_dictation_prompt(
    text: str,
    *,
    hotwords: Sequence[str] | None = None,
    app_name: str | None = None,
) -> str:
    """Build the user prompt for fast single-utterance dictation post-correction."""
    parts: list[str] = []
    if app_name and app_name.strip():
        parts.append(f"当前输入应用：{app_name.strip()}")
    terms = _format_hotwords(hotwords)
    if terms:
        parts.append(
            "参考热词/专有名词表（仅当读音和语境吻合时优先采用，不要凭空添加）："
            + terms
        )
    parts.append("待校对语音文本：\n" + text)
    return "\n".join(parts)


def proofread_dictation(
    text: str,
    client: OpenAICompatibleClient,
    *,
    hotwords: Sequence[str] | None = None,
    app_name: str | None = None,
) -> str:
    """Post-correct a single voice dictation utterance via an OpenAI-compatible API."""
    cleaned_input = text.strip()
    if not cleaned_input:
        return ""
    user_prompt = build_dictation_prompt(cleaned_input, hotwords=hotwords, app_name=app_name)
    payload = client.complete_json(DICTATION_SYSTEM_PROMPT, user_prompt)
    if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
        raise TransientProofreadError("语音校对结果缺少 text 字段")
    corrected = payload["text"].strip()
    if not corrected:
        raise TransientProofreadError("语音校对结果为空文本")
    return corrected


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])|(?<=…)(?!…)|(?<=[.?!])(?=\s+)")
_PARA_SEP_RE = re.compile(r"(\n+)")


@dataclass(frozen=True)
class PlainTextDocument:
    """Segmented plain-text transcript that reconstructs original paragraph/space layout."""

    items: list[ProofreadItem]
    _separators: list[str]

    def render(self, reviewed_texts: Sequence[str]) -> str:
        if len(reviewed_texts) != len(self.items):
            raise ValueError(
                f"校订条数与原文分段数不一致：期望 {len(self.items)}，实际 {len(reviewed_texts)}"
            )
        if not reviewed_texts:
            return ""
        chunks: list[str] = []
        for idx, text in enumerate(reviewed_texts):
            chunks.append(text)
            if idx < len(self._separators):
                chunks.append(self._separators[idx])
        return "".join(chunks) + "\n"


def _split_long_segment(segment: str, max_chars: int) -> list[tuple[str, str]]:
    """Split a single segment exceeding max_chars, returning (chunk, trailing_sep) pairs."""
    if len(segment) <= max_chars:
        return [(segment, "")]
    out: list[tuple[str, str]] = []
    pos = 0
    length = len(segment)
    while pos < length:
        if length - pos <= max_chars:
            out.append((segment[pos:].strip(), ""))
            break
        end = pos + max_chars
        # Prefer breaking on clause punctuation or whitespace near the boundary.
        window = segment[pos:end]
        cut = -1
        for sep_ch in ("，", "；", "：", ",", ";", " "):
            idx = window.rfind(sep_ch)
            if idx >= max_chars // 2:
                cut = idx + 1
                break
        if cut == -1:
            cut = max_chars
        raw_chunk = segment[pos : pos + cut]
        pos += cut
        skipped_ws = pos < length and segment[pos].isspace()
        while pos < length and segment[pos].isspace():
            pos += 1
        sep = " " if (raw_chunk.endswith(" ") or skipped_ws) else ""
        out.append((raw_chunk.strip(), sep))
    return [(chunk, sep) for chunk, sep in out if chunk]


def split_plain_text(raw_text: str, *, max_chars: int = 200) -> PlainTextDocument:
    """Split plain text into ordered ProofreadItems while remembering paragraph/space separators."""
    if max_chars <= 0:
        raise ValueError("max_chars 必须大于 0")
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return PlainTextDocument(items=[], _separators=[])

    tokens = _PARA_SEP_RE.split(normalized)
    segments: list[str] = []
    separators: list[str] = []

    pending_sep = ""
    inner_sep_prev = ""
    for part in tokens:
        if not part:
            continue
        if _PARA_SEP_RE.fullmatch(part):
            if segments:
                pending_sep = part
            continue
        para = part.strip()
        if not para:
            continue
        raw_sentences = _SENTENCE_SPLIT_RE.split(para)
        for raw_sentence in raw_sentences:
            if not raw_sentence or not raw_sentence.strip():
                continue
            had_leading_space = raw_sentence[0].isspace()
            sentence = raw_sentence.strip()
            sub_chunks = _split_long_segment(sentence, max_chars)
            for sub_idx, (chunk, inner_sep) in enumerate(sub_chunks):
                if segments:
                    if pending_sep:
                        separators.append(pending_sep)
                        pending_sep = ""
                    elif sub_idx == 0 and had_leading_space:
                        separators.append(" ")
                    else:
                        separators.append(inner_sep_prev)
                segments.append(chunk)
                inner_sep_prev = inner_sep

    items = [ProofreadItem(id=idx, text=text) for idx, text in enumerate(segments, start=1)]
    return PlainTextDocument(items=items, _separators=separators)
