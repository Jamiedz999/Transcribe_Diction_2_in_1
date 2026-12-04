"""文字后处理：去语气词、套用替换规则、从用户修改中提取纠错。纯函数，便于测试。"""
from __future__ import annotations

import difflib
import re

from pypinyin import lazy_pinyin

_CJK = "一-鿿"
_ZH_PUNCT = "，。？！；：、"
_SEP = rf"[{_ZH_PUNCT},.?!;:\s]"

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
    text = re.sub(r"\s+([，。？！；：、,.?!;:])", r"\1", text)
    for _ in range(3):
        text = re.sub(r"([，,、])\s*[，,、]", r"\1", text)
    text = re.sub(r"[，,、]\s*([。？！.?!；;])", r"\1", text)
    text = re.sub(r"^[\s，,、。.；;：:]+", "", text)
    text = re.sub(r"[，,、]\s*$", "", text)
    return text.strip()


# ---------------------------------------------------------------- 2. 替换规则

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
