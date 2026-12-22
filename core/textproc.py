"""文字后处理：去语气词、中文数字规范化、热词清洗与替换规则、从用户修改中提取纠错与自动学习。纯 Python，便于测试。"""
from __future__ import annotations

from collections.abc import Callable, Sequence
import difflib
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
import unicodedata

log = logging.getLogger("qwen-dictation")

DEFAULT_QWEN_MODEL = "moona3k/mlx-qwen3-asr-1.7b-8bit"
_CONTEXT_DELIM = re.compile(r"[,，;；、\n\r]+")

_CJK = "一-鿿"
_ZH_PUNCT = "，。？！；：、"
_SEP = rf"[{_ZH_PUNCT},.?!;:\s]"
AUTO_SECTION = "# ===== 自动学习 / Fn+Shift 添加 ====="
_SECTION_HEADER_RE = re.compile(r"^\s*#\s*={3,}")
_EXTRA_STRIP_CHARS = frozenset("`~<>|\u200b\u200c\u200d\ufeff")
_INTERNAL_DIRTY_PUNCT_RE = re.compile(r"[，。？！；：、?!;,]")
DEFAULT_MAX_ASR_HOTWORDS = 80
DEFAULT_AUTO_HOTWORD_IDLE_DAYS = 30
DEFAULT_SOFT_HINT_MAX_ITEMS = 20
DEFAULT_SOFT_HINT_MAX_AGE_DAYS = 30
_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"
_SECONDS_PER_DAY = 86_400.0
_HAS_CJK_RE = re.compile(rf"[{_CJK}]")
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
_TECH_SYMBOL_RE = re.compile(r"[.\-_/+&#]")
_TECH_CONNECTOR_BETWEEN_ALNUM_RE = re.compile(r"[A-Za-z0-9][.\-_][A-Za-z0-9]")
_HOTWORDS_FILE_LOCK = threading.RLock()

# 纯功能词/虚词与极短常见词：既不走 1 次热词直通、也不自动加入热词表或硬替换规则。
_EN_STOPWORDS_BLOCK_HOTWORD = frozenset(
    {
        "the", "and", "for", "are", "but", "not", "you", "all", "can", "had", "her", "was",
        "one", "our", "out", "day", "get", "has", "him", "his", "how", "man", "new", "now",
        "old", "see", "two", "way", "who", "boy", "did", "its", "let", "put", "say", "she",
        "too", "use", "bit", "set", "run", "add", "end", "try", "ask", "big", "own", "any",
        "few", "why", "ago", "per", "via", "yes", "yet", "off", "far", "top", "low", "bad",
        "this", "that", "with", "from", "have", "been", "were", "will", "would", "could",
        "should", "cannot", "cant", "dont", "wont", "isnt", "arent", "wasnt", "werent",
        "there", "their", "they", "them", "these", "those", "where", "which", "while",
        "when", "what", "whom", "whose", "your", "yours", "mine", "ours", "self", "such",
        "into", "onto", "over", "under", "about", "after", "before", "above", "below",
        "between", "through", "during", "without", "within", "along", "around", "against",
        "also", "just", "only", "very", "more", "most", "some", "many", "much", "other",
        "another", "each", "every", "either", "neither", "both", "same", "then", "than",
        "here", "well", "back", "down", "even", "still", "again", "already", "always",
        "never", "often", "sometimes", "maybe", "really", "actually", "almost", "enough",
    }
)

# 常见高频英文基础词：不走“1 次快速入热词”，也严禁自动转正为本地硬替换规则（避免误伤正常英文句子）；
# 但非虚词的常规词（如 pull/push/test/error/string）若被反复纠错 >=2 次，仍允许正常转正热词。
_HIGH_RISK_COMMON_EN_WORDS = _EN_STOPWORDS_BLOCK_HOTWORD | frozenset(
    {
        # High-frequency everyday verbs, nouns, adjectives
        "make", "made", "take", "took", "give", "gave", "come", "came", "know", "knew",
        "need", "want", "like", "look", "find", "keep", "call", "turn", "move", "play",
        "read", "show", "tell", "told", "talk", "work", "time", "good", "great", "small",
        "long", "high", "free", "full", "hard", "kind", "late", "left", "right", "wrong",
        "first", "second", "third", "last", "next", "best", "better", "sure", "true", "false",
        "open", "close", "save", "send", "sent", "start", "stop", "wait", "help", "check",
        "test", "code", "file", "line", "text", "word", "page", "name", "list", "data",
        "user", "item", "part", "plan", "post", "pull", "push", "note", "step", "task",
        "team", "term", "type", "unit", "view", "size", "site", "sign", "sort", "rule",
        "role", "room", "rest", "safe", "slow", "soft", "soon", "once", "week", "year",
        "today", "tomorrow", "yesterday", "hello", "thanks", "thank", "please", "sorry",
        "okay", "yeah", "think", "thought", "thing", "things", "people", "person", "place",
        "point", "world", "house", "home", "life", "live", "love", "mind", "near", "nice",
        "change", "create", "delete", "update", "remove", "select", "search", "cancel",
        "confirm", "submit", "continue", "finish", "return", "result", "error", "warning",
        "message", "system", "window", "button", "screen", "number", "string", "value",
    }
)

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


# ---------------------------------------------------------------- 1b. 中文数字规范化 (保守 ITN)

_CN_DIGIT_VALUES: dict[str, int] = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_SMALL_UNITS: dict[str, int] = {"十": 10, "百": 100, "千": 1000}
_CN_NONZERO_STRICT = "一二三四五六七八九"
_CN_STRICT_DIGIT_CHARS = "零〇一二三四五六七八九"
_CN_NUM_CHARS_UNDER_YI = "零〇一二两三四五六七八九十百千万"
_CN_ALL_NUM_CHARS = _CN_NUM_CHARS_UNDER_YI + "亿"
_CN_NUM_BOUNDARY = rf"(?<![{_CN_ALL_NUM_CHARS}0-9])"

# 无条件受保护的成语、惯用语、编程术语与高频词：绝不会作为合法复合数字的后缀，
# 先行切分保护区间可避免前面贪婪匹配的复合数字/序数/小数吞掉紧随其后的受保护词首字
# （如 "考了一百一般人做不到"、"这一点一定要注意"、"第一一定要看"、"第三千万别忘了"）。
_CN_PROTECTED_UNCONDITIONAL: tuple[str, ...] = (
    # 多字成语、固定搭配与常见表达
    "不管三七二十一",
    "不论三七二十一",
    "三天打鱼两天晒网",
    "五十步笑百步",
    "八竿子打不着",
    "百闻不如一见",
    "两耳不闻窗外事",
    "九曲十八弯",
    "三百六十行",
    "八九不离十",
    "三思而后行",
    "五一劳动节",
    "五四青年节",
    "六一儿童节",
    "十一黄金周",
    "十八般武艺",
    "二元一次",
    "二元二次",
    "一元一次",
    "一元二次",
    "三元运算",
    "二元运算",
    "一元运算",
    "三元表达",
    "千万不要",
    "千万不能",
    "千万别",
    # 四字成语与固定表达
    "一心一意",
    "一举两得",
    "一石二鸟",
    "一清二楚",
    "一干二净",
    "一模一样",
    "一板一眼",
    "一草一木",
    "一朝一夕",
    "一言一行",
    "一举一动",
    "一字一句",
    "一点一滴",
    "一点一点",
    "一分一秒",
    "一针一线",
    "一生一世",
    "一如既往",
    "一塌糊涂",
    "一知半解",
    "一见钟情",
    "一帆风顺",
    "一鸣惊人",
    "一无所有",
    "一窍不通",
    "一视同仁",
    "一厢情愿",
    "一筹莫展",
    "一蹴而就",
    "一意孤行",
    "一马平川",
    "一败涂地",
    "一落千丈",
    "一泻千里",
    "一日千里",
    "一日三餐",
    "一诺千金",
    "一掷千金",
    "一刻千金",
    "一字千金",
    "一发千钧",
    "一呼百应",
    "一了百了",
    "一碧万顷",
    "一决雌雄",
    "一网打尽",
    "一举成名",
    "一概而论",
    "一成不变",
    "一脉相承",
    "一气呵成",
    "一针见血",
    "一尘不染",
    "一劳永逸",
    "一目了然",
    "一目十行",
    "一往无前",
    "一马当先",
    "一刀两断",
    "一拍两散",
    "一拍即合",
    "一分为二",
    "一差二错",
    "一穷二白",
    "一来二去",
    "一箭双雕",
    "一触即发",
    "一举多得",
    "一应俱全",
    "一丝不苟",
    "一贫如洗",
    "一刻不停",
    "一步登天",
    "一步一步",
    "一天到晚",
    "一年到头",
    "一年四季",
    "一年半载",
    "一时半会",
    "一波三折",
    "有朝一日",
    "二话不说",
    "二话没说",
    "两全其美",
    "两败俱伤",
    "两袖清风",
    "两小无猜",
    "两面三刀",
    "两肋插刀",
    "两厢情愿",
    "两手空空",
    "三心二意",
    "三言两语",
    "三言两句",
    "三长两短",
    "三番两次",
    "三番五次",
    "三头六臂",
    "三顾茅庐",
    "三令五申",
    "三教九流",
    "三五成群",
    "三生有幸",
    "三三两两",
    "三十六计",
    "三六九等",
    "三足鼎立",
    "三从四德",
    "三天两头",
    "三更半夜",
    "三点一线",
    "四面八方",
    "四通八达",
    "四分五裂",
    "四平八稳",
    "四海为家",
    "四舍五入",
    "四脚朝天",
    "四书五经",
    "五花八门",
    "五湖四海",
    "五颜六色",
    "五光十色",
    "五彩缤纷",
    "五体投地",
    "五脏六腑",
    "五谷丰登",
    "五味杂陈",
    "五险一金",
    "六神无主",
    "六亲不认",
    "七上八下",
    "七零八落",
    "七零八碎",
    "七嘴八舌",
    "七手八脚",
    "七拼八凑",
    "七窍生烟",
    "七情六欲",
    "七十二变",
    "七扭八歪",
    "八仙过海",
    "八面玲珑",
    "九牛一毛",
    "九死一生",
    "九霄云外",
    "九牛二虎",
    "九九归一",
    "九天揽月",
    "十全十美",
    "十拿九稳",
    "十指连心",
    "十恶不赦",
    "十面埋伏",
    "十年寒窗",
    "十有八九",
    "十之八九",
    "十里八乡",
    "十冬腊月",
    "十目所视",
    "十室九空",
    "十月怀胎",
    "十二生肖",
    "十字路口",
    "百发百中",
    "百战百胜",
    "百折不挠",
    "百思不解",
    "百步穿杨",
    "百花齐放",
    "百依百顺",
    "百尺竿头",
    "百废待兴",
    "百无聊赖",
    "百口莫辩",
    "百年好合",
    "百感交集",
    "百密一疏",
    "百川归海",
    "百炼成钢",
    "千方百计",
    "千辛万苦",
    "千军万马",
    "千山万水",
    "千变万化",
    "千载难逢",
    "千钧一发",
    "千篇一律",
    "千真万确",
    "千丝万缕",
    "千头万绪",
    "千姿百态",
    "千差万别",
    "千奇百怪",
    "千家万户",
    "千秋万代",
    "千言万语",
    "千呼万唤",
    "千疮百孔",
    "千锤百炼",
    "千叮万嘱",
    "千恩万谢",
    "千千万万",
    "成千上万",
    "成百上千",
    "万众一心",
    "万无一失",
    "万事大吉",
    "万事如意",
    "万水千山",
    "万紫千红",
    "万象更新",
    "万古长青",
    "万念俱灰",
    "万马奔腾",
    "万丈深渊",
    "万般无奈",
    "万不得已",
    "半斤八两",
    "不三不四",
    "不二法门",
    "不一而足",
    "乱七八糟",
    "颠三倒四",
    "丢三落四",
    "推三阻四",
    "朝三暮四",
    "说三道四",
    "挑三拣四",
    "横七竖八",
    "接二连三",
    "独一无二",
    "数一数二",
    "说一不二",
    "举一反三",
    "挂一漏万",
    "以一当十",
    "以一敌百",
    "闻一知十",
    "杀一儆百",
    "网开一面",
    "略知一二",
    "合二为一",
    "低三下四",
    "不拘一格",
    "别具一格",
    "首屈一指",
    "梅开二度",
    "第一时间",
    "第一印象",
    "零日漏洞",
    # 三字/二字固定非数值词（不会紧跟在复合数字后充当量词/数位）
    "三明治",
    "三脚猫",
    "三轮车",
    "三角形",
    "三伏天",
    "三九天",
    "六边形",
    "四合院",
    "四不像",
    "五线谱",
    "八宝粥",
    "十字架",
    "五百强",
    "双十一",
    "双十二",
    "二维码",
    "二选一",
    "这一块",
    "那一块",
    "哪一块",
    "一块儿",
    "一块去",
    "一块来",
    "一块吃",
    "一块走",
    "一块玩",
    "一块做",
    "一块看",
    "这一天",
    "那一天",
    "哪一天",
    "每一天",
    "有一天",
    "前一天",
    "后一天",
    "头一天",
    "隔一天",
    "一会儿",
    "一方面",
    "一点点",
    "一点儿",
    "一步步",
    "一天天",
    "一辈子",
    "一元化",
    "二元化",
    "第一眼",
    "一般",
    "一定",
    "一直",
    "一起",
    "一样",
    "一贯",
    "一向",
    "一律",
    "一概",
    "一再",
    "一共",
    "一切",
    "一致",
    "一并",
    "一同",
    "一连",
    "一味",
    "一经",
    "一旦",
)

# 依赖上下文的受保护词：前面不能紧跟中文数字字符，避免截断 "一万一千"、"二十一下"、"来了二十一个人"、"三千万" 等真实复合数字。
_CN_PROTECTED_CONTEXT_WORDS: tuple[str, ...] = (
    "十万火急",
    "十万八千里",
    "百万富翁",
    "九九八十一",
    "三七二十一",
    "一五一十",
    "一下子",
    "一个人",
    "一下",
    "一会",
    "一边",
    "一面",
    "一时",
    "一度",
    "一举",
    "一生",
    "一世",
    "二手",
    "二流",
    "二心",
    "二胡",
    "三观",
    "三体",
    "三伏",
    "三峡",
    "三八",
    "四季",
    "四周",
    "四处",
    "四方",
    "四肢",
    "五官",
    "五金",
    "六腑",
    "六合",
    "八卦",
    "八字",
    "十足",
    "十字",
    "百姓",
    "百科",
    "百货",
    "百年",
    "千万",
    "万一",
    "万分",
    "万万",
    "万能",
    "万岁",
    "万幸",
    "两难",
    "两端",
    "两侧",
    "两边",
    "两旁",
    "两岸",
)

_CN_SINGLE_UNITS: tuple[str, ...] = (
    # 时间与日期（单字 "天" 单独通过负向前瞻避开 "天气/天黑/天空" 等日常词）
    "分钟",
    "小时",
    "秒钟",
    "毫秒",
    "微秒",
    "个月",
    "周年",
    "点钟",
    "点半",
    "点整",
    "日",
    "周",
    "月",
    "年",
    "秒",
    # 货币
    "块钱",
    "美元",
    "欧元",
    "英镑",
    "日元",
    "港币",
    "人民币",
    "美金",
    "毛钱",
    "分钱",
    "块",
    "元",
    # 长度/面积/重量/体积/温度/物理单位
    "平方米",
    "平方千米",
    "平方公里",
    "立方米",
    "摄氏度",
    "华氏度",
    "千瓦时",
    "帕斯卡",
    "公里",
    "千米",
    "厘米",
    "毫米",
    "微米",
    "纳米",
    "平米",
    "公顷",
    "英里",
    "英尺",
    "英寸",
    "公斤",
    "千克",
    "毫克",
    "盎司",
    "毫升",
    "加仑",
    "赫兹",
    "千赫",
    "兆赫",
    "伏特",
    "安培",
    "瓦特",
    "千瓦",
    "焦耳",
    "牛顿",
    "分贝",
    "欧姆",
    "字节",
    "比特",
    "米",
    "克",
    "斤",
    "吨",
    "磅",
    "升",
    "度",
    "伏",
    "瓦",
    # 明确数量/编号单位
    "倍",
    "折",
    "楼",
    "页",
    "岁",
    "号",
)
_CN_SINGLE_UNIT_PATTERN = "|".join(
    sorted((re.escape(u) for u in _CN_SINGLE_UNITS), key=len, reverse=True)
)
_CN_DAY_UNIT_PATTERN = r"天(?![气黑亮空下然才真生堂赋平线花涯际体文灾价使敌])"
_ASCII_UNIT_PATTERN = r"(?:km/h|KB|MB|GB|TB|PB|ms|px|Hz|kHz|MHz|GHz|km|cm|mm|kg|mL|ml)(?![A-Za-z])"
_CN_SINGLE_UNIT_LOOKAHEAD = (
    rf"(?:{_CN_SINGLE_UNIT_PATTERN}|{_CN_DAY_UNIT_PATTERN}|{_ASCII_UNIT_PATTERN}|点(?=(?:[一二三四五]十|十[一二三四五六七八九])))"
)

_CN_PROTECTED_UNCONDITIONAL_PATTERN = "|".join(
    re.escape(w) for w in sorted(_CN_PROTECTED_UNCONDITIONAL, key=len, reverse=True)
)
_CN_PROTECTED_CONTEXT_PATTERN = "|".join(
    re.escape(w) for w in sorted(_CN_PROTECTED_CONTEXT_WORDS, key=len, reverse=True)
)
_CN_PROTECTED_SPAN_RE = re.compile(
    rf"(?:{_CN_PROTECTED_UNCONDITIONAL_PATTERN})"
    rf"|(?:(?<![二三四五六七八九])(?<![零〇百千万]一)十分(?!钟))"
    rf"|(?:(?<![{_CN_ALL_NUM_CHARS}])(?:十二分(?!钟)|{_CN_PROTECTED_CONTEXT_PATTERN}))"
    rf"|(?:每(?:星期|周|礼拜)[一二三四五六日天末](?!{_CN_SINGLE_UNIT_LOOKAHEAD}))"
    rf"|(?:(?<!每)(?:星期|周|礼拜)[一二三四五六日天末])"
    rf"|(?:初[一二三四五六七八九十])"
)

_CN_NUM_TOKEN_RE = re.compile(
    rf"(?P<percent>百分之(?:百|[{_CN_NUM_CHARS_UNDER_YI}]+(?:点[{_CN_STRICT_DIGIT_CHARS}]+)?))"
    rf"|(?P<year>{_CN_NUM_BOUNDARY}[一二][{_CN_STRICT_DIGIT_CHARS}]{{3}}(?=年))"
    rf"|(?P<ordinal>第[{_CN_STRICT_DIGIT_CHARS}十百千万]+)"
    rf"|(?P<decimal_scale>{_CN_NUM_BOUNDARY}[{_CN_NUM_CHARS_UNDER_YI}]+点[{_CN_STRICT_DIGIT_CHARS}]+[万亿])"
    rf"|(?P<yi_num>{_CN_NUM_BOUNDARY}[{_CN_NUM_CHARS_UNDER_YI}]+亿(?:[{_CN_NUM_CHARS_UNDER_YI}]*[{_CN_STRICT_DIGIT_CHARS}十百千万])?)"
    rf"|(?P<decimal>{_CN_NUM_BOUNDARY}[{_CN_NUM_CHARS_UNDER_YI}]+点[{_CN_STRICT_DIGIT_CHARS}]+(?![十百千万亿刻]))"
    rf"|(?P<compound>{_CN_NUM_BOUNDARY}[{_CN_NUM_CHARS_UNDER_YI}]+[{_CN_STRICT_DIGIT_CHARS}十百千万])"
    rf"|(?P<single_unit>(?<![{_CN_ALL_NUM_CHARS}0-9初])[零〇一二两三四五六七八九十](?={_CN_SINGLE_UNIT_LOOKAHEAD}))"
)


def _parse_cn_int_under_10000(
    s: str,
    *,
    allow_leading_zero: bool = False,
    allow_bare_ten: bool = True,
) -> int | None:
    if not s:
        return None

    idx = 0
    saw_zero = False
    if s[0] in ("零", "〇"):
        if not allow_leading_zero or len(s) == 1:
            return None
        saw_zero = True
        idx = 1

    total = 0
    current_digit: int | None = None
    current_is_liang = False
    last_unit: int | None = None

    while idx < len(s):
        ch = s[idx]
        idx += 1
        if ch in ("零", "〇"):
            if saw_zero or current_digit is not None or last_unit is None or idx == len(s):
                return None
            saw_zero = True
        elif ch in _CN_DIGIT_VALUES:
            if current_digit is not None:
                return None
            current_digit = _CN_DIGIT_VALUES[ch]
            current_is_liang = ch == "两"
        elif ch in _CN_SMALL_UNITS:
            unit = _CN_SMALL_UNITS[ch]
            if last_unit is not None and unit >= last_unit:
                return None
            if current_digit is None:
                if unit == 10 and last_unit is None and allow_bare_ten and not saw_zero:
                    digit = 1
                else:
                    return None
            else:
                if current_is_liang and unit == 10:
                    return None
                digit = current_digit
            total += digit * unit
            last_unit = unit
            current_digit = None
            current_is_liang = False
            saw_zero = False
        else:
            return None

    if saw_zero and current_digit is None:
        return None
    if current_digit is not None:
        if current_is_liang and last_unit is not None:
            return None
        if last_unit is not None and last_unit >= 100 and not saw_zero:
            total += current_digit * (last_unit // 10)
        else:
            total += current_digit
    return total


def _parse_cn_int_under_yi(s: str, *, allow_leading_zero: bool = False) -> int | None:
    if not s:
        return None
    if "万" in s:
        head, tail = s.split("万", 1)
        if not head or "万" in tail:
            return None
        head_val = _parse_cn_int_under_10000(
            head,
            allow_leading_zero=allow_leading_zero,
            allow_bare_ten=not allow_leading_zero,
        )
        if head_val is None or head_val == 0:
            return None
        if not tail:
            return head_val * 10_000
        if len(tail) == 1 and tail in _CN_NONZERO_STRICT:
            return head_val * 10_000 + _CN_DIGIT_VALUES[tail] * 1_000
        tail_val = _parse_cn_int_under_10000(tail, allow_leading_zero=True, allow_bare_ten=False)
        if tail_val is None:
            return None
        return head_val * 10_000 + tail_val
    return _parse_cn_int_under_10000(s, allow_leading_zero=allow_leading_zero, allow_bare_ten=True)


def _parse_cn_int_or_zero(s: str) -> int | None:
    if s in ("零", "〇"):
        return 0
    return _parse_cn_int_under_yi(s)


def _cn_digits_to_arabic(s: str) -> str:
    return "".join(str(_CN_DIGIT_VALUES[ch]) for ch in s)


def _format_cn_decimal(s: str) -> str | None:
    int_part, frac_part = s.split("点", 1)
    int_val = _parse_cn_int_or_zero(int_part)
    if int_val is None:
        return None
    return f"{int_val}.{_cn_digits_to_arabic(frac_part)}"


def _format_yi_value(total: int) -> str:
    if total % 10_000 == 0:
        whole, rem = divmod(total, 100_000_000)
        if rem == 0:
            return f"{whole}亿"
        frac = f"{rem:08d}".rstrip("0")
        return f"{whole}.{frac}亿"
    return str(total)


def _convert_cn_number_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    kind = match.lastgroup
    if kind == "percent":
        body = raw[3:]
        if body == "百":
            return "100%"
        if "点" in body:
            formatted = _format_cn_decimal(body)
            return f"{formatted}%" if formatted is not None else raw
        val = _parse_cn_int_or_zero(body)
        return f"{val}%" if val is not None else raw

    if kind == "year":
        return _cn_digits_to_arabic(raw)

    if kind == "ordinal":
        body = raw[1:]
        if body in ("零", "〇"):
            return raw
        val = _parse_cn_int_under_yi(body)
        return f"第{val}" if val is not None else raw

    if kind == "decimal_scale":
        suffix = raw[-1]
        body = raw[:-1]
        if suffix == "万" and "万" in body.split("点", 1)[0]:
            return raw
        formatted = _format_cn_decimal(body)
        return f"{formatted}{suffix}" if formatted is not None else raw

    if kind == "yi_num":
        head, tail = raw.split("亿", 1)
        head_val = _parse_cn_int_under_yi(head)
        if head_val is None or head_val == 0:
            return raw
        if not tail:
            return f"{head_val}亿"
        if len(tail) == 1 and tail in _CN_NONZERO_STRICT:
            return f"{head_val}.{_CN_DIGIT_VALUES[tail]}亿"
        tail_val = _parse_cn_int_under_yi(tail, allow_leading_zero=True)
        if tail_val is None:
            return raw
        return _format_yi_value(head_val * 100_000_000 + tail_val)

    if kind == "decimal":
        formatted = _format_cn_decimal(raw)
        return formatted if formatted is not None else raw

    if kind == "compound":
        if len(raw) < 2 or not any(u in raw for u in ("十", "百", "千", "万")):
            return raw
        val = _parse_cn_int_under_yi(raw)
        return str(val) if val is not None else raw

    if kind == "single_unit":
        if raw == "十":
            return "10"
        return str(_CN_DIGIT_VALUES[raw])

    return raw


def normalize_chinese_numbers(text: str) -> str:
    """保守地将口语中文数字规范化为阿拉伯数字，避免误伤日常词语与成语。"""
    if not text:
        return text
    parts: list[str] = []
    pos = 0
    for protected in _CN_PROTECTED_SPAN_RE.finditer(text):
        start, end = protected.span()
        if start > pos:
            parts.append(_CN_NUM_TOKEN_RE.sub(_convert_cn_number_match, text[pos:start]))
        parts.append(text[start:end])
        pos = end
    if pos < len(text):
        parts.append(_CN_NUM_TOKEN_RE.sub(_convert_cn_number_match, text[pos:]))
    return "".join(parts)


# ---------------------------------------------------------------- 2. 热词与替换规则


def _is_edge_junk(ch: str) -> bool:
    return ch.isspace() or ch in _EXTRA_STRIP_CHARS or unicodedata.category(ch).startswith("P")


def _is_trailing_junk(text: str, idx: int) -> bool:
    ch = text[idx]
    # Keep technical trailing '#' like C#, F# when immediately preceded by an ASCII letter.
    if ch == "#" and idx > 0 and text[idx - 1].isascii() and text[idx - 1].isalpha():
        return False
    return _is_edge_junk(ch)


def sanitize_hotword(term: str) -> str:
    """去掉热词首尾空白与全角/半角标点；含换行、内部句读脏标点或无有效字符时返回空字符串。"""
    if not term or not isinstance(term, str):
        return ""
    start = 0
    end = len(term)
    while start < end and _is_edge_junk(term[start]):
        start += 1
    while end > start and _is_trailing_junk(term, end - 1):
        end -= 1
    cleaned = term[start:end]
    if not cleaned or "\n" in cleaned or "\r" in cleaned:
        return ""
    if _INTERNAL_DIRTY_PUNCT_RE.search(cleaned):
        return ""
    if not any(ch.isalpha() or ("\u4e00" <= ch <= "\u9fff") for ch in cleaned):
        return ""
    return cleaned


def parse_hotwords(lines: list[str]) -> list[str]:
    """解析热词表行列表：忽略注释/空行，自动清洗首尾标点脏词并忽略大小写去重。"""
    terms: list[str] = []
    seen: set[str] = set()
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        cleaned = sanitize_hotword(s)
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        terms.append(cleaned)
    return terms


def split_hotwords_sections(
    text: str,
    auto_section: str = AUTO_SECTION,
) -> tuple[list[str], list[str], list[str], bool]:
    """Split hotwords file text into (before_lines, auto_lines, after_lines, has_auto_section).

    ``before_lines`` includes the ``auto_section`` header line when present, and both
    ``before_lines`` and ``after_lines`` represent user-maintained sections that automated
    pruning must never modify.
    """
    lines = text.splitlines()
    auto_header_idx = -1
    target_header = auto_section.strip()
    for idx, line in enumerate(lines):
        if line.strip() == target_header:
            auto_header_idx = idx
            break
    if auto_header_idx < 0:
        return lines, [], [], False

    after_idx = len(lines)
    for idx in range(auto_header_idx + 1, len(lines)):
        if _SECTION_HEADER_RE.match(lines[idx]):
            after_idx = idx
            break
    before_lines = lines[: auto_header_idx + 1]
    auto_lines = lines[auto_header_idx + 1 : after_idx]
    after_lines = lines[after_idx:]
    return before_lines, auto_lines, after_lines, True


def load_auto_hotwords_file(
    path: Path | None = None,
    *,
    auto_section: str = AUTO_SECTION,
) -> list[str]:
    """Return cleaned, deduplicated hotwords strictly within the auto-learned section."""
    target = Path(path) if path is not None else default_config_dir() / "hotwords.txt"
    try:
        text = target.read_text(encoding="utf-8")
    except OSError:
        return []
    _, auto_lines, _, has_auto = split_hotwords_sections(text, auto_section=auto_section)
    if not has_auto:
        return []
    return parse_hotwords(auto_lines)


def cap_asr_hotwords(
    static_hotwords: Sequence[str],
    dynamic_hotwords: Sequence[str] = (),
    *,
    max_total: int = DEFAULT_MAX_ASR_HOTWORDS,
) -> list[str]:
    """Combine static and dynamic hotwords under a hard total cap without starving dynamic terms."""
    limit = max(0, int(max_total))
    if limit == 0:
        return []

    clean_dynamic: list[str] = []
    dyn_keys: set[str] = set()
    for raw in dynamic_hotwords:
        cleaned = sanitize_hotword(str(raw or ""))
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in dyn_keys:
            continue
        dyn_keys.add(key)
        clean_dynamic.append(cleaned)
        if len(clean_dynamic) >= limit:
            break

    non_dyn_budget = max(0, limit - len(clean_dynamic))
    non_dyn_used = 0
    merged: list[str] = []
    seen: set[str] = set()

    for raw in static_hotwords:
        cleaned = sanitize_hotword(str(raw or ""))
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        if key in dyn_keys:
            seen.add(key)
            merged.append(cleaned)
        elif non_dyn_used < non_dyn_budget:
            seen.add(key)
            merged.append(cleaned)
            non_dyn_used += 1

    for term in clean_dynamic:
        if len(merged) >= limit:
            break
        key = term.casefold()
        if key in seen:
            continue
        seen.add(key)
        merged.append(term)

    return merged


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def is_fast_track_hotword(term: str) -> bool:
    """Return True if an English/proper/technical term qualifies for 1-correction hotword promotion."""
    cleaned = sanitize_hotword(term)
    if not cleaned:
        return False
    # Pure or mixed CJK terms stay at the standard 2-correction threshold.
    if _HAS_CJK_RE.search(cleaned):
        return False
    if not cleaned.isascii():
        return False

    letters = _ASCII_LETTER_RE.findall(cleaned)
    if not letters:
        return False

    low = cleaned.casefold()
    if low in _HIGH_RISK_COMMON_EN_WORDS:
        return False

    # Multi-word ASCII phrase (e.g. "Claude Code")
    if " " in cleaned:
        tokens = [tok for tok in cleaned.split() if tok]
        if len(cleaned) < 4 or not tokens:
            return False
        if all(tok.casefold() in _HIGH_RISK_COMMON_EN_WORDS for tok in tokens):
            return False
        return any(
            (len(tok) >= 4 and tok.casefold() not in _HIGH_RISK_COMMON_EN_WORDS)
            or any(ch.isupper() or ch.isdigit() for ch in tok)
            or bool(_TECH_SYMBOL_RE.search(tok))
            for tok in tokens
        )

    # Technical symbol terms (e.g. agents.md, built-in, fine-tune, screen_ocr, C++, C#, Qwen3-ASR)
    if _TECH_SYMBOL_RE.search(cleaned):
        if len(cleaned) >= 2 and any(ch in "+#" for ch in cleaned):
            return True
        if len(cleaned) >= 4 and len(letters) >= 2:
            return True
        return False

    if len(letters) < 2:
        return False

    # CamelCase / PascalCase with internal uppercase or alphanumeric model name (FastAPI, vLLM, Qwen3)
    if len(cleaned) >= 3 and (
        any(ch.isupper() for ch in cleaned[1:])
        or any(ch.isdigit() for ch in cleaned)
    ):
        return True

    # ALL-CAPS acronym of length >= 3 (MLX, RAG, MCP, ASR, VAD)
    if cleaned.isupper() and 3 <= len(cleaned) <= 10:
        return True

    # Regular English / proper noun / brand word (dify, agentic, Claude, Typeless)
    if len(cleaned) >= 4:
        return True

    return False


def is_safe_hard_replacement(wrong: str, right: str) -> bool:
    """Block single-char, short ASCII, numeric, or high-risk common English words from hard replacements."""
    clean_wrong = sanitize_hotword(wrong)
    clean_right = sanitize_hotword(right)
    if not clean_wrong or not clean_right or clean_wrong == clean_right:
        return False
    # Never auto-create single-character hard replacements (CJK or ASCII).
    if len(clean_wrong) <= 1:
        return False
    if clean_wrong.isdigit():
        return False

    if clean_wrong.isascii() and not _HAS_CJK_RE.search(clean_wrong):
        tokens = clean_wrong.split()
        if len(tokens) == 1:
            if len(clean_wrong) <= 3:
                return False
            if clean_wrong.casefold() in _HIGH_RISK_COMMON_EN_WORDS:
                return False
        elif all(len(t) <= 2 or t.casefold() in _HIGH_RISK_COMMON_EN_WORDS for t in tokens):
            # Allow multi-word phrases like "built in" -> "built-in" or "agent md" -> "agents.md",
            # but block pure ultra-short function word pairs like "in to" / "to be".
            if len(clean_wrong) <= 5:
                return False

    return True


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
    """清理后把热词追加到热词表的自动学习段落末尾；无效或已存在（忽略大小写）则返回 False。"""
    cleaned = sanitize_hotword(term)
    if not cleaned:
        return False
    path = Path(path)
    with _HOTWORDS_FILE_LOCK:
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        if has_hotword(cleaned, parse_hotwords(text.splitlines())):
            return False
        before_lines, auto_lines, after_lines, has_auto = split_hotwords_sections(
            text, auto_section=auto_section
        )
        if not has_auto:
            prefix = text.rstrip("\n")
            updated = f"{prefix}\n\n{auto_section}\n{cleaned}\n" if prefix else f"{auto_section}\n{cleaned}\n"
        else:
            new_auto = list(auto_lines)
            if after_lines:
                # Insert before trailing blank lines separating the next user section.
                insert_at = len(new_auto)
                while insert_at > 0 and not new_auto[insert_at - 1].strip():
                    insert_at -= 1
                new_auto.insert(insert_at, cleaned)
            else:
                new_auto.append(cleaned)
            updated = "\n".join(before_lines + new_auto + after_lines) + "\n"
        _write_text_atomic(path, updated)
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
            # Preserve intentional technical compound formatting like "built in" -> "built-in" or "node js" -> "Node.js",
            # while still ignoring ordinary punctuation or whitespace edits.
            is_tech_compound = (
                wrong != right
                and bool(_TECH_CONNECTOR_BETWEEN_ALNUM_RE.search(right))
                and not _INTERNAL_DIRTY_PUNCT_RE.search(right)
            )
            if not is_tech_compound:
                continue  # 只是标点/空格变化
        out.append((wrong, right))
    return out


# ---------------------------------------------------------------- 4. 自动学习


def _format_timestamp(epoch_sec: float) -> str:
    return time.strftime(_TIMESTAMP_FORMAT, time.localtime(epoch_sec))


def _parse_timestamp(value: object) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return time.mktime(time.strptime(value.strip(), _TIMESTAMP_FORMAT))
    except (ValueError, OverflowError):
        return None


def _hotword_appears_in_text(term: str, text: str) -> bool:
    if not term or not text:
        return False
    if _ASCII_LETTER_RE.search(term):
        prefix = r"(?<![A-Za-z0-9])" if (term[0].isascii() and term[0].isalnum()) else ""
        suffix = r"(?![A-Za-z0-9])" if (term[-1].isascii() and term[-1].isalnum()) else ""
        parts = [re.escape(tok) for tok in term.split()]
        body = r"\s+".join(parts)
        return re.search(f"{prefix}{body}{suffix}", text, flags=re.IGNORECASE) is not None
    return term in text


class Learner:
    """记录纠错候选并执行分层转正、未转正软参考输出，以及自动热词命中追踪与 30 天瘦身。"""

    def __init__(
        self,
        learned_file: Path,
        on_promote_hotword: Callable[[str], bool],
        on_promote_replacement: Callable[[str, str], bool],
        promote_at: int = 2,
        *,
        hotwords_file: Path | None = None,
        auto_section: str = AUTO_SECTION,
        now_fn: Callable[[], float] | None = None,
    ) -> None:
        self.learned_file = Path(learned_file)
        self.on_promote_hotword = on_promote_hotword
        self.on_promote_replacement = on_promote_replacement
        self.promote_at = promote_at
        self.hotwords_file = Path(hotwords_file) if hotwords_file is not None else None
        self.auto_section = auto_section
        self._now_fn = now_fn or time.time
        self._lock = threading.Lock()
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
        auto_hotwords = raw.get("auto_hotwords")
        if not isinstance(auto_hotwords, dict):
            auto_hotwords = {}
        archived_hotwords = raw.get("archived_hotwords")
        if not isinstance(archived_hotwords, dict):
            archived_hotwords = {}
        return {
            "candidates": candidates,
            "targets": targets,
            "auto_hotwords": auto_hotwords,
            "archived_hotwords": archived_hotwords,
        }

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
        _write_text_atomic(
            self.learned_file,
            json.dumps(self.data, ensure_ascii=False, indent=2),
        )

    def _touch_auto_hotword_locked(
        self,
        term: str,
        now_str: str,
        *,
        increment_hit: bool = False,
        source: str | None = None,
    ) -> None:
        key = term.casefold()
        auto_map = self.data.setdefault("auto_hotwords", {})
        entry = auto_map.get(key)
        if not isinstance(entry, dict):
            entry = {
                "term": term,
                "added_at": now_str,
                "last_hit_at": now_str,
                "hits": 0,
                "source": source or "auto",
            }
            auto_map[key] = entry
        else:
            entry["term"] = term
            entry.setdefault("added_at", now_str)
            entry["last_hit_at"] = now_str
            if source is not None:
                entry["source"] = source
            else:
                entry.setdefault("source", "auto")
        if increment_hit:
            entry["hits"] = int(entry.get("hits", 0)) + 1
        archived = self.data.get("archived_hotwords")
        if isinstance(archived, dict):
            archived.pop(key, None)

    def record_auto_hotword_added(self, term: str, *, source: str = "auto") -> None:
        """Record or refresh metadata when a hotword is added to the auto-learned section.

        Pass ``source="manual_hotkey"`` for explicit ``Fn+Shift`` user additions so 30-day
        auto-pruning never deletes words the user manually saved.
        """
        cleaned = sanitize_hotword(term)
        if not cleaned:
            return
        with self._lock:
            now_str = _format_timestamp(self._now_fn())
            self._touch_auto_hotword_locked(cleaned, now_str, increment_hit=False, source=source)
            self._save()

    def observe(self, wrong: str, right: str) -> bool:
        clean_wrong = sanitize_hotword(wrong)
        clean_right = sanitize_hotword(right)
        if not clean_wrong or not clean_right or clean_wrong == clean_right:
            return False

        with self._lock:
            now = _format_timestamp(self._now_fn())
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

            hotword_threshold = 1 if is_fast_track_hotword(clean_right) else self.promote_at
            is_blocked_stopword_hotword = (
                clean_right.isascii()
                and not _HAS_CJK_RE.search(clean_right)
                and clean_right.casefold() in _EN_STOPWORDS_BLOCK_HOTWORD
            )
            promoted_hotword = False
            if target_key in self.data.get("auto_hotwords", {}):
                self._touch_auto_hotword_locked(clean_right, now, increment_hit=False)
            if (
                not is_blocked_stopword_hotword
                and target["count"] >= hotword_threshold
                and not target.get("promoted")
            ):
                target["promoted"] = True
                promoted_hotword = bool(self.on_promote_hotword(clean_right))
                if promoted_hotword:
                    self._touch_auto_hotword_locked(clean_right, now, increment_hit=False, source="auto")

            promoted_replacement = False
            replacement_blocked = False
            if pair["count"] >= self.promote_at and not pair.get("promoted"):
                if is_safe_hard_replacement(clean_wrong, clean_right):
                    pair["promoted"] = True
                    pair.pop("replacement_blocked", None)
                    promoted_replacement = bool(self.on_promote_replacement(clean_wrong, clean_right))
                else:
                    pair["replacement_blocked"] = True
                    replacement_blocked = True

            self._save()

        promoted = promoted_hotword or promoted_replacement
        status_parts = []
        if promoted_hotword:
            status_parts.append("热词已转正（英文/专有词 1 次直通）" if hotword_threshold == 1 else "热词已转正")
        if promoted_replacement:
            status_parts.append("替换规则已转正")
        if replacement_blocked:
            status_parts.append("高风险短词已拦截硬替换（保留云端软参考）")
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

    def get_soft_correction_hints(
        self,
        *,
        max_items: int = DEFAULT_SOFT_HINT_MAX_ITEMS,
        max_age_days: int = DEFAULT_SOFT_HINT_MAX_AGE_DAYS,
    ) -> list[tuple[str, str]]:
        """Return recent unpromoted (wrong, right) candidates as read-only cloud LLM soft hints."""
        limit = max(0, int(max_items))
        if limit == 0:
            return []
        now_ts = float(self._now_fn())
        cutoff_ts = now_ts - max(0.0, float(max_age_days)) * _SECONDS_PER_DAY

        with self._lock:
            candidates = list(self.data.get("candidates", {}).values())

        ranked: list[tuple[float, int, str, str]] = []
        for entry in candidates:
            if not isinstance(entry, dict) or entry.get("promoted"):
                continue
            wrong = sanitize_hotword(str(entry.get("wrong", "")))
            right = sanitize_hotword(str(entry.get("right", "")))
            if not wrong or not right or wrong == right:
                continue
            ts = _parse_timestamp(entry.get("last_seen"))
            if ts is not None and max_age_days > 0 and ts < cutoff_ts:
                continue
            count = int(entry.get("count", 0))
            if count <= 0:
                continue
            ranked.append((ts if ts is not None else 0.0, count, wrong, right))

        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        hints: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for _, _, wrong, right in ranked:
            key = (wrong.casefold(), right.casefold())
            if key in seen:
                continue
            seen.add(key)
            hints.append((wrong, right))
            if len(hints) >= limit:
                break
        return hints

    def record_hotword_hits(
        self,
        text: str,
        *,
        hotwords_file: Path | None = None,
    ) -> list[str]:
        """Update last-hit timestamps ONLY for hotwords in the auto-learned section that appear in ``text``."""
        target_file = Path(hotwords_file) if hotwords_file is not None else self.hotwords_file
        if target_file is None or not target_file.exists():
            return []
        auto_terms = load_auto_hotwords_file(target_file, auto_section=self.auto_section)
        if not auto_terms:
            return []

        now_str = _format_timestamp(self._now_fn())
        matched: list[str] = []
        dirty = False

        with self._lock:
            auto_map = self.data.setdefault("auto_hotwords", {})
            for term in auto_terms:
                key = term.casefold()
                if key not in auto_map:
                    # Grace window for pre-existing auto hotwords created before hit tracking existed.
                    auto_map[key] = {
                        "term": term,
                        "added_at": now_str,
                        "last_hit_at": now_str,
                        "hits": 0,
                    }
                    dirty = True
                if text and _hotword_appears_in_text(term, text):
                    self._touch_auto_hotword_locked(term, now_str, increment_hit=True)
                    matched.append(term)
                    dirty = True
            if dirty:
                self._save()

        return matched

    def prune_stale_auto_hotwords(
        self,
        *,
        hotwords_file: Path | None = None,
        max_idle_days: int = DEFAULT_AUTO_HOTWORD_IDLE_DAYS,
    ) -> list[str]:
        """Prune stale (>max_idle_days unhit) and dirty/duplicate auto-learned hotwords.

        Manual sections outside ``auto_section`` and explicit ``Fn+Shift`` user additions
        (``source="manual_hotkey"``) are preserved untouched.
        """
        target_file = Path(hotwords_file) if hotwords_file is not None else self.hotwords_file
        if target_file is None or not target_file.exists():
            return []

        now_ts = float(self._now_fn())
        now_str = _format_timestamp(now_ts)
        idle_limit_sec = max(0.0, float(max_idle_days)) * _SECONDS_PER_DAY
        pruned_terms: list[str] = []

        with _HOTWORDS_FILE_LOCK, self._lock:
            try:
                raw_text = target_file.read_text(encoding="utf-8")
            except OSError:
                return []

            before_lines, auto_lines, after_lines, has_auto = split_hotwords_sections(
                raw_text, auto_section=self.auto_section
            )
            if not has_auto:
                return []

            manual_terms = parse_hotwords(before_lines + after_lines)
            manual_keys = {t.casefold() for t in manual_terms}

            kept_auto_lines: list[str] = []
            seen_auto_keys: set[str] = set()
            data_dirty = False

            auto_map = self.data.setdefault("auto_hotwords", {})
            archived_map = self.data.setdefault("archived_hotwords", {})
            targets_map = self.data.setdefault("targets", {})

            for line in auto_lines:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    kept_auto_lines.append(line)
                    continue

                cleaned = sanitize_hotword(stripped)
                if not cleaned:
                    # Drop dirty non-comment line inside auto section.
                    continue

                key = cleaned.casefold()
                if key in manual_keys or key in seen_auto_keys:
                    # Duplicate of a manual hotword or earlier auto hotword; never touch manual section.
                    continue

                meta = auto_map.get(key)
                if not isinstance(meta, dict):
                    # First time seeing a pre-existing auto-section word: grant a full grace window.
                    auto_map[key] = {
                        "term": cleaned,
                        "added_at": now_str,
                        "last_hit_at": now_str,
                        "hits": 0,
                        "source": "auto",
                    }
                    data_dirty = True
                    seen_auto_keys.add(key)
                    kept_auto_lines.append(cleaned)
                    continue

                # Explicit Fn+Shift user additions are never auto-pruned.
                if meta.get("source") == "manual_hotkey":
                    seen_auto_keys.add(key)
                    kept_auto_lines.append(cleaned)
                    continue

                last_hit_ts = _parse_timestamp(meta.get("last_hit_at")) or _parse_timestamp(meta.get("added_at"))
                if last_hit_ts is None:
                    meta["last_hit_at"] = now_str
                    data_dirty = True
                    seen_auto_keys.add(key)
                    kept_auto_lines.append(cleaned)
                    continue

                if now_ts - last_hit_ts > idle_limit_sec:
                    pruned_terms.append(cleaned)
                    archived_entry = dict(meta)
                    archived_entry["term"] = cleaned
                    archived_entry["archived_at"] = now_str
                    archived_map[key] = archived_entry
                    auto_map.pop(key, None)
                    target_entry = targets_map.get(key)
                    if isinstance(target_entry, dict):
                        target_entry["promoted"] = False
                        target_entry["count"] = 0
                    data_dirty = True
                    continue

                seen_auto_keys.add(key)
                kept_auto_lines.append(cleaned)

            trailing_nl = "\n" if raw_text.endswith("\n") else ""
            updated_text = "\n".join(before_lines + kept_auto_lines + after_lines) + trailing_nl
            if updated_text != raw_text:
                _write_text_atomic(target_file, updated_text)
            if data_dirty:
                self._save()

        if pruned_terms:
            log.info(
                "自动热词瘦身：清理 %d 个超过 %d 天未命中的自动学习热词：%s",
                len(pruned_terms),
                max_idle_days,
                "、".join(pruned_terms),
            )
        return pruned_terms
