"""文本处理工具：分词、归一化、关键信息抽取。"""

import re
import string
from typing import List

import jieba

# 领域词，避免被 jieba 切碎
CUSTOM_WORDS = [
    "艾梅莉埃", "娜维娅", "夜兰", "妮露", "玛拉妮", "基尼奇", "枫原万叶", "钟离", "香菱", "班尼特",
    "托马", "纳西妲", "胡桃", "行秋", "万叶", "神里绫华", "申鹤", "珊瑚宫心海", "迪卢克",
    "未竟的遐思", "回声之林夜话", "黑曜秘典", "烬城勇者绘卷", "绝缘之旗印", "乐园遗落之花", "千岩牢固",
    "柔灯挽歌", "决斗之枪", "匣里灭辰", "裁断", "螭骨剑", "若水", "西风猎弓", "祭礼弓", "圣显之钥",
    "苦离果", "初露之源", "柔灯铃", "虹彩蔷薇", "浪沫羽鳃", "肉龙掌", "枯叶紫英", "虹彩晶石",
    "燃素", "夜魂", "夜魂加持", "夜魂值", "祝圣之霜", "希穆兰卡", "欢夏礼券", "荣光徽记", "纳塔巡礼",
    "深境螺旋", "原粹树脂", "脆弱树脂", "智识之冕", "大英雄的经验", "异梦溶媒",
    "阮·梅", "真理医生", "雪衣", "卡芙卡", "黑天鹅", "花火", "丹恒·饮月", "米沙", "托帕", "罗刹",
    "停云", "银狼", "布洛妮娅", "符玄", "佩拉", "桑博", "卢卡", "刃", "景元",
    "未竟的遐思", "骇域漫游的信使", "盗匪荒漠的废土客", "幽锁深牢的系囚", "毁烬焚骨的大公",
    "死水深潜的先驱", "机心戏梦的钟表匠", "出云显世与高天神国", "无主荒星茨冈尼亚",
    "镜中故我", "纯粹思维的洗礼", "重塑时光之忆", "游戏尘寰", "比阳光更明亮的", "好戏开演",
    "击破特攻", "效果命中", "追加攻击", "持续伤害", "负面效果", "奥迹", "战技点", "开拓力", "星琼",
    "匹诺康尼", "黄金与机械", "异宠拾遗", "哈努兄弟越狱记", "模拟宇宙", "混沌回忆", "历战余响",
    "黑熊精", "黄风大圣", "黄眉", "毒敌大王", "亢金龙", "广智", "广谋", "虎先锋",
    "定身术", "聚形散气", "身外身法", "铜头铁臂", "安身法", "禁字法", "避火罩", "定风珠",
    "劈棍", "立棍", "戳棍", "棍势", "灵光点", "玲珑内丹", "铁中血", "三冬虫", "九转还魂丹",
    "玉观音葫芦", "如意金箍棒", "飞龙宝杖", "三尖两刃刀", "行者套", "龙鳞套", "大力套",
    "黑风山", "黄风岭", "小西天", "盘丝岭", "火焰山", "土地庙", "精魄", "泡酒物",
]

for _w in CUSTOM_WORDS:
    jieba.add_word(_w)

STOPWORDS = set("""
的 了 和 是 在 我 有 就 不 人 都 一 一个 上 也 很 到 说 要 去 你 会 着 没有 看 好 自己 这
那 他 她 它 们 与 及 或 而 但 如果 因为 所以 可以 需要 什么 怎么 如何 多少 哪些 哪个 哪里 吗 呢 吧 啊
请问 一下 告诉 一下 对于 关于 以及 还是 这个 那个 我们 你们 他们 时候 的话 应该 是否 有没有 能 不能
把 被 让 给 对 从 向 以 为 之 其 于 并 且 则 即 等 等等 中 内 外 时 后 前 里
the a an is are was were be been being to of and or in on for with by at from as that this it its
目标 达到 以上 以下 左右 以内 建议 推荐 通常 主要 非常 之后 之前 同时 分别 一共 最多 最少 需要 可以 使用
选择 属于 位于 提供 获得 包括 进行 对应 相关 比较 提升 提高 降低 增加 保持 保证 优先 直接 继续 已经 还要 以及
其中 这些 这个 那个 这样 那样 不同 相同 其他 其余 主要 重要 常用 常见 具体 详细 简单 容易 困难
""".split())

_PUNCT_RE = re.compile(r"[\s\u3000" + re.escape(string.punctuation) + r"，。！？；：、“”‘’（）《》【】…—·~`]+")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?%?")


def normalize_query(text: str) -> str:
    """用于 Redis 精确匹配的归一化：全角转半角、小写、去空白和标点。"""
    if not text:
        return ""
    trans = str.maketrans("０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ", "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
    s = text.translate(trans).lower()
    return _PUNCT_RE.sub("", s)


def tokenize(text: str) -> List[str]:
    """BM25 分词：jieba 精确模式 + 去停用词/标点。"""
    if not text:
        return []
    text = text.lower().replace("·", "")
    tokens = []
    for tok in jieba.lcut(text):
        tok = tok.strip()
        if not tok:
            continue
        if _PUNCT_RE.fullmatch(tok):
            continue
        if tok in STOPWORDS:
            continue
        # 单个语气词/单字停用词过滤；有意义的单字（如 毒/火）保留
        if len(tok) == 1 and tok in "的了呢吗吧啊呀哦嗯我你他她它是就都也还又很":
            continue
        tokens.append(tok)
    return tokens


def extract_numbers(text: str) -> List[str]:
    return _NUM_RE.findall(text or "")


def extract_key_terms(text: str) -> List[str]:
    """抽取句子中的关键信息词：数字单独处理，其余取长度>=2的实词及英文/数字词。"""
    seen, terms = set(), []
    for tok in tokenize(text):
        if tok in seen:
            continue
        if len(tok) >= 2 or re.fullmatch(r"[a-zA-Z]+", tok):
            seen.add(tok)
            terms.append(tok)
    return terms


def split_sentences(text: str) -> List[str]:
    """按句号/问号/感叹号/分号/换行切句，保留标点。"""
    if not text:
        return []
    parts = re.split(r"(?<=[。！？!?；;])|\n+", text)
    return [p.strip() for p in parts if p and p.strip()]


def split_units(text: str, max_unit_len: int) -> List[str]:
    """把文本切成可组合的最小单元：句子 → 逗号分句 → 硬切。"""
    units = []
    for sent in split_sentences(text):
        if sent.startswith("#"):
            sent = "\n" + sent + "\n"
        if len(sent) <= max_unit_len:
            units.append(sent)
            continue
        clauses = re.split(r"(?<=[，,、：:])", sent)
        for clause in clauses:
            clause = clause.strip()
            if not clause:
                continue
            if len(clause) <= max_unit_len:
                units.append(clause)
            else:
                for i in range(0, len(clause), max_unit_len):
                    units.append(clause[i:i + max_unit_len])
    return units
