"""文字后处理：去语气词、热词清洗与替换规则、从用户修改中提取纠错与自动学习。纯 Python，便于测试。"""
from __future__ import annotations

from collections.abc import Callable
import difflib
import json
import logging
from pathlib import Path
import re
import time
import unicodedata

log = logging.getLogger("qwen-dictation")

DEFAULT_QWEN_MODEL = "moona3k/mlx-qwen3-asr-1.7b-8bit"
_CONTEXT_DELIM = re.compile(r"[,，;；、\n\r]+")

_CJK = "一-鿿"
_ZH_PUNCT = "，。？！；：、"
_SEP = rf"[{_ZH_PUNCT},.?!;:\s]"
AUTO_SECTION = "# ===== 自动学习 / Fn+Shift 添加 ====="
_EXTRA_STRIP_CHARS = frozenset("`~<>|\u200b\u200c\u200d\ufeff")

# ---------------------------------------------------------------- 1. 去语气词

_EN_FILLER = re.compile(r"\b(?:u+h+m*|u+m+|e+r+m*|h+m+)\b", re.IGNORECASE)
_LAUGH = "哈呵嘻嘿啦哇"
_EN_KEEP_DOUBLE = {"that", "had", "is"}


def clean_fillers(text: str) -> str:
    """只删除没有实际意义的语气词和口吃式重复，不碰“那个/就是/然后/like”这类可能有意义的词。"""
    if not text:
        return text
    original = text
    # 中文：嗯、呃 几乎不会出现在正常词语里，全部删除
    text = re.sub(r"[嗯呃]+", "", text)
    # 额（额外/金额）、啊（吃饭啊）只有单独成句时才删
    text = re.sub(rf"(?:(?<=^)|(?<={_SEP}))[额啊]+(?={_SEP}|$)", "", text)
    # 英文：um / uh / er / hmm
    text = _EN_FILLER.sub("", text)
    # 口吃：同一个汉字连续 3 次以上（笑声除外）
    text = re.sub(rf"([{_CJK}])\1{{2,}}", lambda m: m.group(0) if m.group(1) in _LAUGH else m.group(1), text)
    # 口吃：英文同一个词连说两遍以上
    text = re.sub(
        r"\b([A-Za-z']+)(?:\s+\1\b)+",
        lambda m: m.group(0) if m.group(1).lower() in _EN_KEEP_DOUBLE else m.group(1),
        text,
        flags=re.IGNORECASE,
    )
    text = _tidy_punct(text)
    # 原文以大写开头而清理后变成小写开头（如 "Um, so..." → "so..."），恢复大写
    if text and original[:1].isupper() and text[:1].islower():
        text = text[0].upper() + text[1:]
    return text


def _tidy_punct(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    # 语气词被删后留下的孤立句号（如 "Hello. Uh. Next." → "Hello. . Next."），保留 "..." 省略号
    text = re.sub(r"([。？！.?!；;：:])\s+[。.](?!\.)", r"\1", text)
    text = re.sub(r"\s+([，。？！；：、,.?!;:])", r"\1", text)
    for _ in range(3):
        text = re.sub(r"([，,、])\s*[，,、]+", r"\1", text)
        # 句末标点/分号/冒号后紧跟逗号/顿号：保留前者（如 "？，" → "？"、"., " → ". "），避免误伤 "e.g.,"
        text = re.sub(r"(?<!\.[A-Za-z])([。？！.?!；;：:])\s*[，,、]+", r"\1", text)
        # 逗号/顿号后紧跟句末标点或分号：保留后者（如 "，。" → "。"）
        text = re.sub(r"[，,、]+\s*([。？！.?!；;])", r"\1", text)
        # 问号/感叹号后紧跟孤立句号（如 "Really? Um, um. Next." → "Really?. Next."）
        text = re.sub(r"([?!？！])\s*[。.](?!\.)", r"\1", text)
        # 中文句末标点/分号/冒号后紧跟多余中文句号（如 "好的。嗯。继续" → "好的。。继续"）
        text = re.sub(r"([。？！；：])\s*。+", r"\1", text)
    text = re.sub(r"^[\s，,、。.；;：:]+", "", text)
    text = re.sub(r"[，,、]\s*$", "", text)
    return text.strip()


# ---------------------------------------------------------------- 2. 热词与替换规则


def _is_edge_junk(ch: str) -> bool:
    return ch.isspace() or ch in _EXTRA_STRIP_CHARS or unicodedata.category(ch).startswith("P")


def sanitize_hotword(term: str) -> str:
    """去掉热词首尾空白与标点；含换行或清理后为空时返回空字符串。"""
    if not term:
        return ""
    start = 0
    end = len(term)
    while start < end and _is_edge_junk(term[start]):
        start += 1
    while end > start and _is_edge_junk(term[end - 1]):
        end -= 1
    cleaned = term[start:end]
    if not cleaned or "\n" in cleaned or "\r" in cleaned:
        return ""
    return cleaned


def parse_hotwords(lines: list[str]) -> list[str]:
    terms: list[str] = []
    for ln in lines:
        s = ln.strip()
        if s and not s.startswith("#"):
            terms.append(s)
    return terms


def default_config_dir() -> Path:
    return Path.home() / ".config" / "qwen-dictation"


def load_hotwords_file(path: Path | None = None) -> list[str]:
    target = Path(path) if path is not None else default_config_dir() / "hotwords.txt"
    try:
        lines = target.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    return parse_hotwords(lines)


def load_replacements_file(path: Path | None = None) -> list[tuple[str, str]]:
    target = Path(path) if path is not None else default_config_dir() / "replacements.txt"
    try:
        lines = target.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    return parse_replacements(lines)


def merge_hotwords(global_terms: list[str], extra_context: str | None = None) -> list[str]:
    """合并全局热词与单次上下文提示，清理首尾标点并忽略大小写去重。"""
    merged: list[str] = []
    seen: set[str] = set()

    def _add(raw_term: str) -> None:
        cleaned = sanitize_hotword(raw_term)
        if not cleaned:
            return
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            merged.append(cleaned)

    for term in global_terms:
        _add(term)

    if extra_context and extra_context.strip():
        raw_ctx = extra_context.strip()
        if _CONTEXT_DELIM.search(raw_ctx):
            parts = _CONTEXT_DELIM.split(raw_ctx)
        else:
            # Strip already-known multi-word terms before whitespace splitting so e.g.
            # "--context 'Claude Code MCP'" doesn't split "Claude Code" into duplicates.
            remainder = raw_ctx
            multiword_terms = sorted((t for t in merged if " " in t), key=len, reverse=True)
            for phrase in multiword_terms:
                remainder = re.sub(
                    rf"(?<!\S){re.escape(phrase)}(?!\S)",
                    " ",
                    remainder,
                    flags=re.IGNORECASE,
                )
            parts = remainder.split()
        for part in parts:
            _add(part)

    return merged


def format_hotwords(terms: list[str]) -> str:
    return ", ".join(terms)


def has_hotword(term: str, existing: list[str]) -> bool:
    cleaned = sanitize_hotword(term)
    if not cleaned:
        return False
    needle = cleaned.casefold()
    for item in existing:
        norm = sanitize_hotword(item)
        if norm and norm.casefold() == needle:
            return True
    return False


def add_hotword_to_file(path: Path, term: str, auto_section: str = AUTO_SECTION) -> bool:
    """清理后把热词追加到热词表末尾；无效或已存在（忽略大小写）则返回 False。"""
    cleaned = sanitize_hotword(term)
    if not cleaned:
        return False
    path = Path(path)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if has_hotword(cleaned, parse_hotwords(text.splitlines())):
        return False
    if auto_section not in text:
        prefix = text.rstrip("\n")
        text = f"{prefix}\n\n{auto_section}\n" if prefix else f"{auto_section}\n"
    elif text and not text.endswith("\n"):
        text += "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + cleaned + "\n", encoding="utf-8")
    return True


def add_replacement_to_file(path: Path, wrong: str, right: str) -> bool:
    """把替换规则追加到规则文件末尾；无效或已存在则返回 False。"""
    wrong = wrong.strip()
    right = right.strip()
    if (
        not wrong
        or not right
        or wrong == right
        or "\n" in wrong
        or "\r" in wrong
        or "\n" in right
        or "\r" in right
    ):
        return False
    path = Path(path)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if (wrong, right) in parse_replacements(text.splitlines()):
        return False
    if text and not text.endswith("\n"):
        text += "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + f"{wrong} => {right}\n", encoding="utf-8")
    return True


def parse_replacements(lines: list[str]) -> list[tuple[str, str]]:
    rules = []
    for ln in lines:
        ln = ln.strip()
        if not ln or ln.startswith("#") or "=>" not in ln:
            continue
        wrong, right = (p.strip() for p in ln.split("=>", 1))
        if wrong and right and wrong != right:
            rules.append((wrong, right))
    return rules


def apply_replacements(text: str, rules: list[tuple[str, str]]) -> str:
    for wrong, right in rules:
        if re.search(r"[A-Za-z]", wrong):
            left = r"(?<![A-Za-z0-9])" if re.match(r"[A-Za-z0-9]", wrong) else ""
            rgt = r"(?![A-Za-z0-9])" if re.search(r"[A-Za-z0-9]$", wrong) else ""
            text = re.sub(left + re.escape(wrong) + rgt, lambda _m: right, text, flags=re.IGNORECASE)
        else:
            text = text.replace(wrong, right)
    return text


# ---------------------------------------------------------------- 3. 从修改中提取纠错

_TOKEN = re.compile(rf"[A-Za-z0-9][A-Za-z0-9'\-.]*[A-Za-z0-9]|[A-Za-z0-9]|[{_CJK}]|\S")
MAX_SPAN_TOKENS = 8
MIN_SENTENCE_SIMILARITY = 0.5
MIN_SOUND_SIMILARITY = 0.6


def _tokens(s: str) -> list[tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in _TOKEN.finditer(s)]


def _is_word(tok: str) -> bool:
    return bool(re.match(rf"[A-Za-z0-9{_CJK}]", tok))


def _is_cjk(tok: str) -> bool:
    return bool(re.fullmatch(rf"[{_CJK}]", tok))


def sound_key(s: str) -> str:
    from pypinyin import lazy_pinyin

    return re.sub(r"[^a-z0-9]", "", "".join(lazy_pinyin(s)).lower())


def sound_similarity(a: str, b: str) -> float:
    ka, kb = sound_key(a), sound_key(b)
    if not ka or not kb:
        return 0.0
    return difflib.SequenceMatcher(None, ka, kb).ratio()


def _content(s: str) -> str:
    return re.sub(rf"[^A-Za-z0-9{_CJK}]", "", s)


def extract_corrections(pasted: str, edited: str) -> list[tuple[str, str]]:
    """对比“粘贴的原文”和“用户改过的文字”，返回疑似识别错误的 (错, 对) 列表。

    只认“替换”且读音相近的修改；增删内容、读音差别大的改动视为改写内容，忽略。
    """
    a, b = _tokens(pasted), _tokens(edited)
    at, bt = [t[0] for t in a], [t[0] for t in b]
    sm = difflib.SequenceMatcher(None, at, bt, autojunk=False)
    if sm.ratio() < MIN_SENTENCE_SIMILARITY:
        return []
    out: list[tuple[str, str]] = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op != "replace":
            continue
        if not any(_is_word(t) for t in bt[j1:j2]) or not any(_is_word(t) for t in at[i1:i2]):
            continue
        # 读音只比较真正被改动的部分，避免相邻未改动的字抬高相似度
        core_wrong = pasted[a[i1][1] : a[i2 - 1][2]]
        core_right = edited[b[j1][1] : b[j2 - 1][2]]
        if _content(core_wrong) != _content(core_right) and (
            sound_similarity(core_wrong, core_right) < MIN_SOUND_SIMILARITY
        ):
            continue
        # 单个汉字或很短的英文词：带上相邻未改动的词，形成有意义的词组
        short = j2 - j1 == 1 and (_is_cjk(bt[j1]) or len(bt[j1]) <= 3)
        if short:
            if _is_cjk(bt[j1]):
                if i1 > 0 and j1 > 0 and at[i1 - 1] == bt[j1 - 1] and _is_cjk(bt[j1 - 1]):
                    i1, j1 = i1 - 1, j1 - 1
                if i2 < len(at) and j2 < len(bt) and at[i2] == bt[j2] and _is_cjk(bt[j2]):
                    i2, j2 = i2 + 1, j2 + 1
            elif i2 < len(at) and j2 < len(bt) and at[i2] == bt[j2] and _is_word(bt[j2]):
                i2, j2 = i2 + 1, j2 + 1
            elif i1 > 0 and j1 > 0 and at[i1 - 1] == bt[j1 - 1] and _is_word(bt[j1 - 1]):
                i1, j1 = i1 - 1, j1 - 1
        if i2 - i1 > MAX_SPAN_TOKENS or j2 - j1 > MAX_SPAN_TOKENS:
            continue
        wrong = pasted[a[i1][1] : a[i2 - 1][2]].strip()
        right = edited[b[j1][1] : b[j2 - 1][2]].strip()
        if _content(wrong) == _content(right):
            continue  # 只是标点/空格变化
        out.append((wrong, right))
    return out


# ---------------------------------------------------------------- 4. 自动学习


class Learner:
    """记录纠错候选：目标词累计达到 promote_at 次即加入热词，同一 (错, 对) 达到 promote_at 次加入替换规则。"""

    def __init__(
        self,
        learned_file: Path,
        on_promote_hotword: Callable[[str], bool],
        on_promote_replacement: Callable[[str, str], bool],
        promote_at: int = 2,
    ) -> None:
        self.learned_file = Path(learned_file)
        self.on_promote_hotword = on_promote_hotword
        self.on_promote_replacement = on_promote_replacement
        self.promote_at = promote_at
        self.data = self._load()

    def _load(self) -> dict:
        try:
            raw = json.loads(self.learned_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        candidates = raw.get("candidates")
        if not isinstance(candidates, dict):
            candidates = {}
        targets = raw.get("targets")
        if not isinstance(targets, dict):
            targets = self._rebuild_targets(candidates)
        return {"candidates": candidates, "targets": targets}

    @staticmethod
    def _rebuild_targets(candidates: dict) -> dict:
        targets: dict[str, dict] = {}
        for entry in candidates.values():
            if not isinstance(entry, dict):
                continue
            term = sanitize_hotword(str(entry.get("right", "")))
            if not term:
                continue
            tkey = term.casefold()
            t = targets.setdefault(
                tkey,
                {"term": term, "count": 0, "wrongs": [], "promoted": False},
            )
            t["term"] = term
            t["count"] += int(entry.get("count", 0))
            wrong = sanitize_hotword(str(entry.get("wrong", "")))
            if wrong and wrong not in t["wrongs"]:
                t["wrongs"].append(wrong)
            if entry.get("promoted"):
                t["promoted"] = True
            last_seen = entry.get("last_seen")
            if isinstance(last_seen, str) and last_seen > t.get("last_seen", ""):
                t["last_seen"] = last_seen
        return targets

    def _save(self) -> None:
        self.learned_file.parent.mkdir(parents=True, exist_ok=True)
        self.learned_file.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def observe(self, wrong: str, right: str) -> bool:
        clean_wrong = sanitize_hotword(wrong)
        clean_right = sanitize_hotword(right)
        if not clean_wrong or not clean_right or clean_wrong == clean_right:
            return False

        now = time.strftime("%Y-%m-%d %H:%M:%S")
        pair_key = f"{clean_wrong}\t{clean_right}"
        pair = self.data["candidates"].setdefault(
            pair_key,
            {"wrong": clean_wrong, "right": clean_right, "count": 0},
        )
        pair["count"] += 1
        pair["last_seen"] = now

        target_key = clean_right.casefold()
        target = self.data["targets"].setdefault(
            target_key,
            {"term": clean_right, "count": 0, "wrongs": []},
        )
        target["term"] = clean_right
        target["count"] += 1
        if clean_wrong not in target["wrongs"]:
            target["wrongs"].append(clean_wrong)
        target["last_seen"] = now

        promoted_hotword = False
        if target["count"] >= self.promote_at and not target.get("promoted"):
            target["promoted"] = True
            promoted_hotword = bool(self.on_promote_hotword(clean_right))

        promoted_replacement = False
        if pair["count"] >= self.promote_at and not pair.get("promoted"):
            pair["promoted"] = True
            promoted_replacement = bool(self.on_promote_replacement(clean_wrong, clean_right))

        self._save()
        promoted = promoted_hotword or promoted_replacement
        status_parts = []
        if promoted_hotword:
            status_parts.append("热词已转正")
        if promoted_replacement:
            status_parts.append("替换规则已转正")
        suffix = f"→ {'、'.join(status_parts)}" if status_parts else ""
        log.info(
            "纠错候选 %s => %s（组合第 %d 次，目标词第 %d 次）%s",
            clean_wrong,
            clean_right,
            pair["count"],
            target["count"],
            suffix,
        )
        return promoted
