#!/usr/bin/env python3
"""novel2audiobook · Stage 3: 多角色 TTS 合成与章节混音拼接 (v3.7)

v3.7 · 听审修复：全角 ％、单独大写字母转中文读法（M→艾姆）

v3.6 · edge pitch（Q5 补丁）：VoiceSpec 支持可选 `pitch`（如 "+12Hz"），仅 edge 使用；
  空值不进缓存键（兼容历史）；pitch 参与 build_units 合并判定与「后端::音色::pitch」增益分组。

v3.5 · A2 语音适配器（Step 4，可选插件，均不改默认 sherpa 路径与历史缓存键）：
  - `tts/http_tts.py`：OpenAI 兼容 `/v1/audio/speech`（Qwen3-TTS 优先），零依赖、支持 ref_audio；
  - `tts/edge.py`：edge-tts（MP3）+ ffmpeg 解码，需外网；缺 edge-tts/ffmpeg 时 fail-fast；
  - `--backend` choices 与 `tts.CLI_BACKEND_CHOICES` 对齐。

v3.4 · A-core 后端抽象（Step 2，无网络、无新依赖）：
  - `cast` 的单角色支持 `backend` / `ref_audio`（narrator 也支持），未写则用 `--backend`；
  - 同一章可混用多个后端，每个后端实例只创建/加载一次；
  - `compute_cache_key` 纳入后端名 + 模型版本 + 参考音频内容指纹，避免跨后端/跨音色复用错音频；
  - 当前只接 `sherpa_kokoro`（`ref_audio` 先占位：不支持的后端告警忽略，但缓存键仍含指纹）。

v3.3 · B1 听感四件套（零依赖，默认开启，`--no-listen-polish` 一键回退）：
  1. 四档气口停顿：短句快怼 / 段内 / 换段 / 转场大留白；
  2. 旁白整体 -1.2 dB（相对角色）；
  3. `inner` 独白降速 0.95× + 降增益 -1.0 dB；
  4. 章头 0.8s / 章尾 1.2s 留白。

v3.2 改进（合并 DSH 基线补丁并解决全部 5 项剩余问题）：
  1. 保留 DSH 基线：to_standard_samples() channels 除零保护。
  2. 失败时旧 WAV 隔离：存在旧输出文件时重命名为 `<name>.wav.stale` 并提示，防止误当最新成品。
  3. 缓存键纳入 max_chunk_chars 并暴露 `--max-chunk-chars` 参数，参数变更自动失效。
  4. 纯内容寻址缓存：同一文本+音色+参数跨行/跨章共享缓存文件 `{backend}_{hash}.wav`，不再重复合成。
  5. 精确章节归属清单 + 可见清理：通过 `cache/.manifest_{backend}.json` 精确按章节 ID 管理引用，
     彻底避免 `ch01` 误删 `ch01-2`；`--prune-cache` 打印删除清单，并支持 `--prune-dry-run` 预览。

零外部依赖（mock 后端与音频拼接纯标准库实现，兼容 Python 3.10+）。
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from tts import (
    CLI_BACKEND_CHOICES,
    AudioData,
    TTSBackend,
    TTSBackendUnavailableError,
    TTSError,
    create_backend,
)
from tts.base import TARGET_CHANNELS, TARGET_SAMPLE_RATE, TARGET_SAMPLE_WIDTH

NORMALIZER_VERSION = "v3"
DEFAULT_INTRA_PAUSE = 0.20  # 段内切人/跨段承接停顿（0.15~0.25s）
DEFAULT_INTER_PAUSE = 0.60  # 换段停顿（0.50~0.80s）
DEFAULT_MAX_CHUNK_CHARS = 80
DEFAULT_TARGET_DBFS = -18.0
DEFAULT_PEAK_LIMIT_DBFS = -1.0
DEFAULT_FADE_MS = 8.0

# -----------------------------
# B1 听感四件套（Step 1）：四档气口 / 旁白电平 / 独白语速 / 章头尾留白
# -----------------------------
# 四档气口：短句快怼 < 段内 < 换段 < 转场大留白
PAUSE_TIER_FAST = "fast"
PAUSE_TIER_INTRA = "intra"
PAUSE_TIER_INTER = "inter"
PAUSE_TIER_SCENE = "scene"
PAUSE_TIERS = (PAUSE_TIER_FAST, PAUSE_TIER_INTRA, PAUSE_TIER_INTER, PAUSE_TIER_SCENE)

DEFAULT_FAST_PAUSE = 0.12      # 短句快怼：一来一往的短台词，气口要短
DEFAULT_SCENE_PAUSE = 1.10     # 转场大留白：换场/时间跳跃前的深呼吸
# 「短句」判定：去掉标点后的可读字数（含数字/字母）
FAST_EXCHANGE_MAX_CHARS = 8

DEFAULT_NARRATION_GAIN_DB = -1.2   # 旁白相对角色整体降 1.2 dB
DEFAULT_INNER_SPEED_FACTOR = 0.95  # inner 独白放慢 5%（Q3 听审：F 略优于 E，锁定 0.95）
DEFAULT_INNER_GAIN_DB = -1.0       # inner 独白再轻 1 dB
DEFAULT_LEAD_IN_SEC = 0.8          # 章头留白
DEFAULT_TAIL_OUT_SEC = 1.2         # 章尾留白

# 场景转场线索：与 attribute.SCENE_BREAK_RE 同源（那里用于断开无名对话块），
# 这里只取「时间/地点跳跃」类，不掺动作词（走出/推开门不是换场）。
_SCENE_SHIFT_RE = re.compile(
    r"^(?:"
    r"次日|第二天|翌日|隔天|当晚|同日|"
    r"与此同时|同一时间|另一边|另一方面|镜头一转|"
    r"[一二三四五六七八九十百千零〇两\d]+(?:分钟|小时|天|日|周|个月|年)(?:之后|后|以后)|"
    r"片刻之后|不久之后|数小时后|几小时后|"
    r"第[一二三四五六七八九十百零〇\d]+[章节回幕]|序章|楔子|尾声|终章|番外"
    r")"
)
_PUNCT_ONLY_RE = re.compile(r"[，。！？；：、…—\-·\s“”‘’「」『』（）()《》〈〉]")


def _str_or_none(value: Any) -> str | None:
    """cast 字段归一：空串/None 统一成 None，其余 strip 后保留。"""
    if value is None:
        return None
    text = str(value).strip()
    return text or None

# 默认旁白音色。
# 必须用当前推荐后端（sherpa_kokoro）认得的写法：sid:N。
# 之前写的是 Kokoro v1.0 的名字 zf_xiaoyi，换成 sherpa 后会静默降级到 sid=0（英文洋腔）。
DEFAULT_NARRATOR_VOICE = "sid:50"


# -----------------------------
# 专名 / 多音字纠偏（pronunciation.json）
# -----------------------------

DEFAULT_PRONUNCIATION_PATH = Path(__file__).resolve().parent / "pronunciation.json"

# (原文, 替换) 按 key 长度降序，避免「莎缇拉」先被「莎」吃掉
_PRON_REPLACE: list[tuple[str, str]] = []
_PRON_REGEX: list[tuple[re.Pattern[str], str]] = []


def set_pronunciation(
    replace: Mapping[str, str] | None = None,
    rules: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """安装发音纠偏规则（供 CLI 与测试使用）。"""
    global _PRON_REPLACE, _PRON_REGEX
    pairs = [(str(k), str(v)) for k, v in (replace or {}).items() if str(k)]
    pairs.sort(key=lambda kv: len(kv[0]), reverse=True)
    _PRON_REPLACE = pairs

    compiled: list[tuple[re.Pattern[str], str]] = []
    for rule in rules or []:
        if not isinstance(rule, Mapping):
            continue
        pattern = rule.get("pattern")
        repl = rule.get("replace")
        if not isinstance(pattern, str) or not pattern or not isinstance(repl, str):
            continue
        try:
            compiled.append((re.compile(pattern), repl))
        except re.error:
            continue
    _PRON_REGEX = compiled


def load_pronunciation(path: Path | None = None) -> int:
    """
    从 JSON 加载纠偏表，返回生效的规则条数；文件不存在时静默跳过。

    格式：
        {
          "replace": {"昴": "卯", "莎缇拉": "沙提拉"},
          "regex":   [{"pattern": "还给", "replace": "还给"}]
        }
    """
    target = path or DEFAULT_PRONUNCIATION_PATH
    try:
        if not target.exists():
            set_pronunciation()
            return 0
        data = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        set_pronunciation()
        return 0
    if not isinstance(data, Mapping):
        set_pronunciation()
        return 0
    replace = data.get("replace") if isinstance(data.get("replace"), Mapping) else {}
    rules = data.get("regex") if isinstance(data.get("regex"), list) else []
    set_pronunciation(replace, rules)
    return len(_PRON_REPLACE) + len(_PRON_REGEX)


# -----------------------------
# 合成前临时文本规范化（不修改原文）
# -----------------------------

_CN_DIGITS = "零一二三四五六七八九"
_CN_UNITS = ("", "十", "百", "千")


def _digits_to_chinese(digits: str) -> str:
    return "".join(_CN_DIGITS[int(ch)] for ch in digits)


def _int_to_chinese(num: int) -> str:
    """将非负整数转为自然中文读法（支持到亿级，超大数字按位读）。"""
    if num == 0:
        return "零"
    if num >= 10**9:
        return _digits_to_chinese(str(num))

    def _under_10000(n: int) -> str:
        s = str(n)
        length = len(s)
        out: list[str] = []
        zero_pending = False
        for idx, ch in enumerate(s):
            d = int(ch)
            pos = length - 1 - idx
            if d == 0:
                zero_pending = True
            else:
                if zero_pending and out:
                    out.append("零")
                zero_pending = False
                if not (d == 1 and pos == 1 and not out):
                    out.append(_CN_DIGITS[d])
                out.append(_CN_UNITS[pos])
        return "".join(out)

    parts: list[str] = []
    yi = num // 100_000_000
    rem = num % 100_000_000
    wan = rem // 10_000
    tail = rem % 10_000

    if yi:
        parts.append(_under_10000(yi) + "亿")
    if wan:
        if yi and wan < 1000:
            parts.append("零")
        parts.append(_under_10000(wan) + "万")
    if tail:
        if (yi or wan) and tail < 1000:
            parts.append("零")
        parts.append(_under_10000(tail))
    return "".join(parts)


def _num_str_to_chinese(raw: str) -> str:
    if "." in raw:
        int_part, dec_part = raw.split(".", 1)
        left = _int_to_chinese(int(int_part)) if int_part else "零"
        right = _digits_to_chinese(dec_part)
        return f"{left}点{right}"
    # 前导零编号（如 007）或 7 位以上长号码（手机号/座机/QQ）逐位读
    if (len(raw) > 1 and raw.startswith("0")) or len(raw) >= 7:
        return _digits_to_chinese(raw)
    return _int_to_chinese(int(raw))


_YEAR_RE = re.compile(r"(?<!\d)(\d{4})年")
_PERCENT_RE = re.compile(r"(?<!\d)(\d+(?:\.\d+)?)[%％]")
# 常见报警/公共服务短号，按位读而非读作「一百一十」
_SERVICE_NUM_RE = re.compile(
    r"(?<!\d)(110|119|120|122|911|10086|10010|10000|12345|12315|12306)(?!\d)"
)
# 号码语境前缀后的数字串，按位读
_CONTEXT_CODE_RE = re.compile(
    r"(拨打|打给|打了|电话|号码|房号|房间|尾号|密码|编号|代号)\s*([:：]?)\s*(\d{3,})"
)
_NUMBER_RE = re.compile(r"(?<!\d)(\d+(?:\.\d+)?)(?!\d)")
_ELLIPSIS_RE = re.compile(r"[…\.]{2,}")
_DASH_RE = re.compile(r"[—\-]{2,}")



# 句首的长停顿符号（破折号/省略号）：单独送检时会让声学模型从静音直接起音，
# 实测「——啊！」会被念成尖锐失真，「……嗯」被拉长。去掉它，停顿交给渲染层。
_LEAD_PAUSE_RE = re.compile(r"^[—…\.·\s、，,]+")
_MULTI_COMMA_RE = re.compile(r"[，,]{2,}")
# 过滤 sherpa-onnx 词典外的括号/书名号等非朗读符号，避免静默 OOV 告警
_OOV_SYMBOLS_RE = re.compile(r"[（）()《》【】「」『』“”‘’]")
# 常见英文缩写 -> 中文读法。
# sherpa 的中文词典里没有拉丁字母，遇到会整词静默丢弃（实测「PPT」直接被吞掉，
# 音频时长完全不变）。这里只覆盖高频词，其余靠渲染时的告警提示。
_LATIN_WORD_MAP = {
    "PPT": "幻灯片",
    "APP": "应用",
    "OK": "好的",
    "ID": "编号",
    "WiFi": "无线网络",
    "wifi": "无线网络",
}
# 季度写法 Q1~Q4 -> 第一~第四季度
_QUARTER_RE = re.compile(r"[Qq]([1-4])")
_CN_QUARTER = {1: "第一季度", 2: "第二季度", 3: "第三季度", 4: "第四季度"}
_CN_NUM = {1: "一", 2: "二", 3: "三", 4: "四"}
_LATIN_RE = re.compile(r"[A-Za-z]")
# 单独出现的大写字母（「是M」「A/B」）按中文读法念，避免生硬英文腔；
# 只匹配前后都不是字母的大写单字母，不碰 MP3/PPT 这类词。
_LATIN_LETTER_CN = {
    "A": "诶", "B": "必", "C": "西", "D": "迪", "E": "伊", "F": "艾弗", "G": "吉",
    "H": "艾尺", "I": "艾", "J": "杰", "K": "开", "L": "艾勒", "M": "艾姆", "N": "艾恩",
    "O": "欧", "P": "屁", "Q": "丘", "R": "阿尔", "S": "艾斯", "T": "提", "U": "优",
    "V": "维", "W": "达不溜", "X": "艾克斯", "Y": "歪", "Z": "贼德",
}
_STANDALONE_LETTER_RE = re.compile(r"(?<![A-Za-z])([A-Z])(?![A-Za-z])")
# 可朗读字符：清洗后一个都不剩，说明整句只是标点（「……？」「——！」），
# 送进 TTS 会退化成孤立的「？」「！」甚至崩坏，直接置空。
_READABLE_CHAR_RE = re.compile(r"[\u4e00-\u9fff0-9A-Za-z]")


def normalize_for_tts(text: str) -> str:
    """
    合成前临时文本规范化：
      - 专名/多音字纠偏（pronunciation.json，可选）
      - 省略号与破折号转为自然停顿逗号
      - 年份（2026年）、报警/服务号（110）、号码语境与 7 位以上长号逐位读
      - 百分比（80%）与普通数值转为中文口语读法

    注意：纠偏在数字处理之前，且作用于送进 TTS 的文本，
    因此改词表只会让「文本真的变了」的句子缓存失效，不影响其它句子。
    """
    s = text.strip()
    if not s:
        return ""

    if _PRON_REPLACE:
        for _src, _dst in _PRON_REPLACE:
            if _src in s:
                s = s.replace(_src, _dst)
    for _pat, _dst in _PRON_REGEX:
        s = _pat.sub(_dst, s)

    s = _OOV_SYMBOLS_RE.sub("", s)
    s = _QUARTER_RE.sub(lambda m: _CN_QUARTER[int(m.group(1))], s)
    for _k, _v in _LATIN_WORD_MAP.items():
        if _k in s:
            s = s.replace(_k, _v)
    s = _STANDALONE_LETTER_RE.sub(lambda m: _LATIN_LETTER_CN.get(m.group(1), m.group(1)), s)
    s = _ELLIPSIS_RE.sub("，", s)
    s = _DASH_RE.sub("，", s)
    # 句首长停顿符号：必须在省略号/破折号转逗号之后处理，
    # 否则「——啊！」会先变成「，啊！」，逗号留在句首。
    s = _LEAD_PAUSE_RE.sub("", s)
    s = _YEAR_RE.sub(lambda m: _digits_to_chinese(m.group(1)) + "年", s)
    s = _CONTEXT_CODE_RE.sub(
        lambda m: f"{m.group(1)}{m.group(2)}{_digits_to_chinese(m.group(3))}",
        s,
    )
    s = _SERVICE_NUM_RE.sub(lambda m: _digits_to_chinese(m.group(1)), s)
    s = _PERCENT_RE.sub(lambda m: f"百分之{_num_str_to_chinese(m.group(1))}", s)
    s = _NUMBER_RE.sub(lambda m: _num_str_to_chinese(m.group(1)), s)
    s = re.sub(r"\s+", " ", s)
    s = _MULTI_COMMA_RE.sub("，", s)
    # 「咦，？」这种逗号紧贴句末标点的组合会被读成怪调，去掉逗号
    s = re.sub(r"[，,]+([。！？])", r"\1", s)
    s = s.strip("，,")
    # 纯标点句（……？/——！ 之类）清洗后只剩标点：没有任何可朗读字符就置空，
    # 避免把孤立的「？」「！」送进声学模型。位置必须在数字转中文之后，
    # 否则「110」这类纯数字句会被误杀。
    if not _READABLE_CHAR_RE.search(s):
        return ""
    # 极短句（≤2 个汉字）没有句末标点时补一个句号，给模型明确的收束点
    if s and len(re.findall(r"[\u4e00-\u9fff]", s)) <= 2 and s[-1] not in "。！？!?":
        s += "。"
    return s.strip()


# 优先按句末/分句标点切分，不把顿号「、」当常规断句符
_SPLIT_PRIMARY_RE = re.compile(r"([^。！？!?；;，,]+[。！？!?；;，,]?)")
_SPLIT_FALLBACK_RE = re.compile(r"([^、]+、?)")


_SOFT_TAIL = "的地得了着过吗呢吧啊呀嘛哦么"
# 只保留多字连词。单字介连词（在/从/对/把/被/给/和/与/跟/或/而）已剔除：
# 它们是开放集误拆的来源（站在/坐在/放在/现在/对手…），而切开后 head 常只剩
# 一两个字，本身就是坏断点；标点优先与虚词回退已经覆盖了绝大多数自然切点。
_CONJ_HEAD = (
    "但是", "因为", "所以", "而且", "如果", "虽然", "不过", "于是", "然后",
    "并且", "或者", "以及", "可是", "因此",
)
_PUNCT = "，。！？；、："


def _safe_cut(text: str, max_chars: int) -> tuple[str, str]:
    """
    在 max_chars 附近找一个「不至于把词劈开」的断点，返回 (head, rest)。

    回退顺序（每类都先在「前 8 字窗口」里找，找不到再放宽到整段）：
      1. 标点之后（最自然）
      2. 多字连词之前（但是/因为/所以…；单字介连词已剔除，避免劈开「站在」「现在」）
      3. 虚词之后（的/地/得/了/着/过…），但放过「走过|去」这类动补
      4. 都找不到才硬切
    """
    if len(text) <= max_chars:
        return text, ""

    head = text[:max_chars]
    near = max(1, max_chars - 8)

    def search(lo: int) -> tuple[str, str] | None:
        for i in range(len(head) - 1, lo - 1, -1):
            if head[i] in _PUNCT:
                return head[: i + 1], text[i + 1:]
        for i in range(len(head) - 1, lo - 1, -1):
            if any(text.startswith(c, i) for c in _CONJ_HEAD):
                return head[:i], text[i:]
        bad_after = "去来过着了"
        for i in range(len(head) - 1, lo - 1, -1):
            if head[i] not in _SOFT_TAIL:
                continue
            if i + 1 < len(text) and text[i + 1] in bad_after:
                continue
            return head[: i + 1], text[i + 1:]
        return None

    found = search(near) or search(1)
    if found and found[0]:
        return found
    return head, text[max_chars:]


def _pack_pieces(pieces: Sequence[str], max_chars: int) -> list[str]:
    chunks: list[str] = []
    buf = ""
    for piece in pieces:
        if len(piece) > max_chars:
            if buf:
                chunks.append(buf)
                buf = ""
            rest = piece
            while len(rest) > max_chars:
                head, rest = _safe_cut(rest, max_chars)
                if not head:  # 理论上不会发生，兜底防死循环
                    head, rest = rest[:max_chars], rest[max_chars:]
                chunks.append(head)
            if rest:
                chunks.append(rest)
            continue
        if not buf:
            buf = piece
        elif len(buf) + len(piece) <= max_chars:
            buf += piece
        else:
            chunks.append(buf)
            buf = piece
    if buf:
        chunks.append(buf)
    return chunks


def split_long_text(text: str, max_chars: int = DEFAULT_MAX_CHUNK_CHARS) -> list[str]:
    """将超长无句号段落安全切分；避免在顿号「、」处产生碎片化停顿。"""
    s = text.strip()
    if not s:
        return []
    if len(s) <= max_chars:
        return [s]

    primary = [p.strip() for p in _SPLIT_PRIMARY_RE.findall(s) if p.strip()]
    expanded: list[str] = []
    for piece in primary:
        if len(piece) > max_chars and "、" in piece:
            sub = [p.strip() for p in _SPLIT_FALLBACK_RE.findall(piece) if p.strip()]
            expanded.extend(_pack_pieces(sub, max_chars))
        else:
            expanded.append(piece)

    return _pack_pieces(expanded, max_chars)


# -----------------------------
# Cast 角色音色表
# -----------------------------

@dataclass
class VoiceSpec:
    voice: str
    speed: float = 1.0
    gain_db: float | None = None
    # 预留：风格/情绪标签。当前后端会忽略，交给将来支持情感控制的模型。
    style: str | None = None
    # A-core 后端抽象：单角色可指定后端；为空则用命令行 --backend 的默认后端。
    backend: str | None = None
    # 参考音频（音色克隆）。当前只有声明 supports_ref_audio 的后端会真正使用。
    ref_audio: str | None = None
    # 音高偏移（如 "+12Hz" / "-10Hz"）。当前只有 edge 后端支持。
    pitch: str | None = None
    # 声线呈现：身份性别与声音不一致时用（如男娘/伪娘/中性）。缺省回落到 gender 语义。
    voice_presentation: str | None = None


@dataclass
class CastConfig:
    narrator: VoiceSpec = field(default_factory=lambda: VoiceSpec(DEFAULT_NARRATOR_VOICE, 1.0))
    characters: dict[str, VoiceSpec] = field(default_factory=dict)
    alias_to_canonical: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CastConfig":
        narr_raw = data.get("narrator") if isinstance(data.get("narrator"), Mapping) else {}
        narr_voice = str(narr_raw.get("voice") or DEFAULT_NARRATOR_VOICE).strip()
        narr_speed = float(narr_raw.get("speed") or 1.0)
        narr_gain = float(narr_raw["gain_db"]) if narr_raw.get("gain_db") is not None else None
        narr_style = (narr_raw.get("style") or None)
        narrator = VoiceSpec(
            voice=narr_voice,
            speed=narr_speed,
            gain_db=narr_gain,
            style=narr_style,
            backend=_str_or_none(narr_raw.get("backend")),
            ref_audio=_str_or_none(narr_raw.get("ref_audio")),
            pitch=_str_or_none(narr_raw.get("pitch")),
            voice_presentation=_str_or_none(
                narr_raw.get("voice_presentation") or narr_raw.get("presentation")
            ),
        )

        characters: dict[str, VoiceSpec] = {}
        alias_map: dict[str, str] = {}
        chars_raw = data.get("characters")
        if isinstance(chars_raw, Mapping):
            for name, meta in chars_raw.items():
                if not isinstance(meta, Mapping):
                    continue
                v = str(meta.get("voice") or "").strip()
                if not v:
                    continue
                spd = float(meta.get("speed") or narr_speed)
                g_db = float(meta["gain_db"]) if meta.get("gain_db") is not None else None
                canonical = str(name).strip()
                c_style = (meta.get("style") or None)
                characters[canonical] = VoiceSpec(
                    voice=v,
                    speed=spd,
                    gain_db=g_db,
                    style=c_style,
                    backend=_str_or_none(meta.get("backend")),
                    ref_audio=_str_or_none(meta.get("ref_audio")),
                    pitch=_str_or_none(meta.get("pitch")),
                    voice_presentation=_str_or_none(
                        meta.get("voice_presentation") or meta.get("presentation")
                    ),
                )
                aliases = meta.get("aliases")
                if isinstance(aliases, list):
                    for a in aliases:
                        if isinstance(a, str) and a.strip():
                            alias_map[a.strip()] = canonical

        return cls(narrator=narrator, characters=characters, alias_to_canonical=alias_map)

    @classmethod
    def load(cls, path: Path | None) -> "CastConfig":
        if path is None or not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, Mapping):
            return cls()
        return cls.from_dict(data)

    def resolve(self, record: Mapping[str, Any]) -> tuple[VoiceSpec, bool]:
        """返回 (VoiceSpec, is_fallback)。找不到角色或未标注时降级到 narrator。"""
        rtype = record.get("type")
        if rtype == "narration":
            return self.narrator, False

        speaker = record.get("speaker")
        if rtype == "unknown" or not isinstance(speaker, str):
            return self.narrator, True

        spk = speaker.strip()
        if not spk or spk == "unknown":
            return self.narrator, True

        if spk in self.characters:
            return self.characters[spk], False

        canonical = self.alias_to_canonical.get(spk)
        if canonical and canonical in self.characters:
            return self.characters[canonical], False

        return self.narrator, True


# -----------------------------
# 音频格式统一、全章中位增益 + 限幅、防爆音与 WAV I/O（纯标准库）
# -----------------------------

def to_standard_samples(audio: AudioData) -> array.array:
    """将任意 16-bit PCM 统一转换为 24kHz 单声道 array('h')。"""
    if audio.sample_width != TARGET_SAMPLE_WIDTH:
        raise TTSError(f"暂只支持 16-bit PCM（收到 {audio.sample_width * 8}-bit）")
    if not audio.pcm_bytes:
        return array.array("h")

    samples = array.array("h")
    samples.frombytes(audio.pcm_bytes)
    if sys.byteorder != "little":
        samples.byteswap()

    if audio.channels > 1:
        # channels 异常时按单声道处理，避免除零
        ch = max(1, int(audio.channels))
        mono = array.array("h")
        for i in range(0, len(samples) - (len(samples) % ch), ch):
            avg = sum(samples[i : i + ch]) // ch
            mono.append(max(-32768, min(32767, avg)))
        samples = mono

    if audio.sample_rate != TARGET_SAMPLE_RATE and len(samples) > 1:
        ratio = audio.sample_rate / TARGET_SAMPLE_RATE
        out_len = max(1, int(round(len(samples) / ratio)))
        resampled = array.array("h")
        last_idx = len(samples) - 1
        for i in range(out_len):
            src_pos = i * ratio
            idx = int(src_pos)
            frac = src_pos - idx
            if idx >= last_idx:
                val = samples[last_idx]
            else:
                val = int(round(samples[idx] * (1.0 - frac) + samples[idx + 1] * frac))
            resampled.append(max(-32768, min(32767, val)))
        samples = resampled

    return samples


def trim_edge_silence(
    samples: array.array,
    threshold: int = 200,
    pad_samples: int = 480,
) -> array.array:
    """去除首尾多余静音；纯静音（如 mock 后端）原样保留长度。"""
    n = len(samples)
    if n == 0:
        return samples

    first = -1
    for i in range(n):
        if abs(samples[i]) > threshold:
            first = i
            break
    if first == -1:
        return samples

    last = n - 1
    for i in range(n - 1, first - 1, -1):
        if abs(samples[i]) > threshold:
            last = i
            break

    start = max(0, first - pad_samples)
    end = min(n, last + 1 + pad_samples)
    return array.array("h", samples[start:end])


def compute_rms_and_peak(samples: array.array) -> tuple[float, int]:
    n = len(samples)
    if n == 0:
        return 0.0, 0
    sum_sq = 0.0
    peak = 0
    for s in samples:
        a = abs(s)
        if a > peak:
            peak = a
        sum_sq += s * s
    return math.sqrt(sum_sq / n), peak


# -----------------------------
# 单句声学体检（合成后、拼接前）：拖音与削波
# -----------------------------
QC_CLIP_THRESHOLD = 32000     # 接近 16-bit 满幅（正常限幅在 -1 dBFS ≈ 29205）
QC_CLIP_MIN_RUN = 8           # 连续 ≥8 个样本（≈0.33ms）才算削波，避免单点尖峰
QC_DRAG_SEC_PER_CHAR = 0.45   # 实测正常区间 p50=0.255 / p99=0.328 / max=0.378 s/字
QC_MIN_CHARS_FOR_DRAG = 4     # 太短的句子（「嗯。」）sec/char 天然偏高，不计


def count_clipping_runs(samples: array.array, *, threshold: int = QC_CLIP_THRESHOLD) -> tuple[int, int]:
    """返回 (削波样本总数, 最长连续削波样本数)。"""
    total = 0
    longest = 0
    run = 0
    for s in samples:
        if abs(s) >= threshold:
            run += 1
            total += 1
            if run > longest:
                longest = run
        else:
            run = 0
    return total, longest


def unit_audio_health(samples: array.array, text: str) -> dict[str, Any]:
    """
    单句体检（在 `trim_edge_silence` 之后、`apply_gain_with_limiter` 之前）：

    - 削波：连续 QC_CLIP_MIN_RUN 个样本达到 QC_CLIP_THRESHOLD；
    - 拖音：每字秒数超过 QC_DRAG_SEC_PER_CHAR（只对 ≥4 个可读字的句子判定）。

    只在单句上统计，**不把章头/章尾留白与转场静音算进来**（那些在拼接阶段才插入，
    按整章统计会把 B1 的 1.1s 转场误报成拖音）。
    """
    chars = len(_PUNCT_ONLY_RE.sub("", text))
    duration = len(samples) / TARGET_SAMPLE_RATE
    clip_samples, longest_run = count_clipping_runs(samples)
    sec_per_char = (duration / chars) if chars else 0.0
    return {
        "chars": chars,
        "duration_sec": round(duration, 3),
        "sec_per_char": round(sec_per_char, 3),
        "clip_samples": clip_samples,
        "clip_runs_longest": longest_run,
        "clipping": longest_run >= QC_CLIP_MIN_RUN,
        "drag": chars >= QC_MIN_CHARS_FOR_DRAG and sec_per_char > QC_DRAG_SEC_PER_CHAR,
    }


def compute_chapter_gain(
    segments: Sequence[array.array],
    target_dbfs: float = DEFAULT_TARGET_DBFS,
) -> float:
    """
    计算全章中位 RMS 增益：
    以所有非静音句子的 RMS 中位数对齐到 target_dbfs，保留轻声与大喊的相对动态。
    """
    rms_values: list[float] = []
    for seg in segments:
        rms, peak = compute_rms_and_peak(seg)
        if peak > 0 and rms >= 1.0:
            rms_values.append(rms)
    if not rms_values:
        return 1.0
    median_rms = statistics.median(rms_values)
    target_rms = 32767.0 * (10.0 ** (target_dbfs / 20.0))
    return target_rms / median_rms


def compute_voice_gains(
    voice_segments: Sequence[tuple[str, array.array]],
    target_dbfs: float = DEFAULT_TARGET_DBFS,
    *,
    min_duration_sec: float = 1.0,
    min_samples_for_voice: int = 3,
    fixed_gains_db: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """
    按音色（voice）分组计算中位 RMS 增益：
      - 若 cast.json 中为该音色显式配置了 gain_db，直接采用固定增益（彻底消除跨章漂移）；
      - 统计时过滤短于 min_duration_sec（默认 1.0s）的极短句，避免起音/尾音干扰；
      - 某音色有效长句不足 min_samples_for_voice（默认 3 句）时，回退到
        「其他音色增益的中位数」，而不是全章原始中位。

    为什么回退值不能取全章原始中位：
      全章中位混合了不同音色的固有电平，而「音色固有电平不同」正是本函数要解决的问题。
      用混合中位数去校正单个音色，等于把刚拆开的东西又混回去——实测会把偏响的
      角色推得比所有人都响 2 dB 以上。
    """
    min_len = int(round(min_duration_sec * TARGET_SAMPLE_RATE))
    grouped: dict[str, list[array.array]] = {}
    for voice, seg in voice_segments:
        grouped.setdefault(voice, []).append(seg)

    fixed = fixed_gains_db or {}
    gains: dict[str, float] = {}

    # 第一遍：只算样本充足的音色的增益
    reliable: dict[str, float] = {}
    for voice, segs in grouped.items():
        if voice in fixed:
            continue
        valid_segs = [s for s in segs if len(s) >= min_len]
        if len(valid_segs) >= min_samples_for_voice:
            reliable[voice] = compute_chapter_gain(valid_segs, target_dbfs=target_dbfs)

    # 回退值：优先取「已可靠音色的增益中位数」
    if reliable:
        fallback_gain = statistics.median(reliable.values())
    else:
        # 全章没有一个音色够样本量，只能退回原始中位（此时没有更好的参照）
        all_valid = [seg for _, seg in voice_segments if len(seg) >= min_len]
        fallback_gain = compute_chapter_gain(
            all_valid if all_valid else [seg for _, seg in voice_segments],
            target_dbfs=target_dbfs,
        )

    # 第二遍：分配
    for voice, segs in grouped.items():
        if voice in fixed:
            gains[voice] = 10.0 ** (float(fixed[voice]) / 20.0)
        elif voice in reliable:
            gains[voice] = reliable[voice]
        else:
            gains[voice] = fallback_gain
    return gains


def apply_gain_with_limiter(
    samples: array.array,
    gain: float,
    peak_limit_dbfs: float = DEFAULT_PEAK_LIMIT_DBFS,
) -> array.array:
    """对单句施加统一章节增益，同时用逐句峰值限幅防止大喊削波。"""
    if len(samples) == 0:
        return samples
    _rms, peak = compute_rms_and_peak(samples)
    if peak == 0:
        return samples

    peak_limit = 32767.0 * (10.0 ** (peak_limit_dbfs / 20.0))
    eff_gain = gain
    if peak * eff_gain > peak_limit:
        eff_gain = peak_limit / peak

    if abs(eff_gain - 1.0) < 1e-3:
        return samples

    out = array.array("h")
    for s in samples:
        v = int(round(s * eff_gain))
        out.append(max(-32768, min(32767, v)))
    return out


def apply_fade(
    samples: array.array,
    fade_ms: float = DEFAULT_FADE_MS,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> array.array:
    """在音频首尾施加微淡入淡出，消除拼接边界的咔哒/爆音。"""
    n = len(samples)
    if n < 4 or fade_ms <= 0:
        return samples

    fade_len = min(n // 2, int(round(sample_rate * fade_ms / 1000.0)))
    if fade_len <= 1:
        return samples

    out = array.array("h", samples)
    for i in range(fade_len):
        factor = i / fade_len
        out[i] = int(round(out[i] * factor))
        out[n - 1 - i] = int(round(out[n - 1 - i] * factor))
    return out


def make_silence(seconds: float, sample_rate: int = TARGET_SAMPLE_RATE) -> array.array:
    count = max(0, int(round(seconds * sample_rate)))
    return array.array("h", [0] * count)


def db_to_ratio(db: float) -> float:
    """分贝转线性倍数（0 dB -> 1.0，-1.2 dB -> 0.871）。"""
    return 10.0 ** (float(db) / 20.0)


def voice_gain_key(backend_name: str, voice: str, pitch: str | None = None) -> str:
    """增益分组键：`后端::音色`，有 pitch 时再带一段（同音色不同音高不能混组归一化）。"""
    base = f"{backend_name}::{voice}"
    return f"{base}::{pitch}" if pitch else base


def write_wav_atomic(path: Path, samples: array.array, sample_rate: int = TARGET_SAMPLE_RATE) -> None:
    """原子写入 24kHz / 16-bit / 单声道 WAV，避免中途崩溃留下半截损坏文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    raw = array.array("h", samples)
    if sys.byteorder != "little":
        raw.byteswap()
    with wave.open(str(tmp_path), "wb") as wf:
        wf.setnchannels(TARGET_CHANNELS)
        wf.setsampwidth(TARGET_SAMPLE_WIDTH)
        wf.setframerate(sample_rate)
        wf.writeframes(raw.tobytes())
    tmp_path.replace(path)


def read_wav_samples(path: Path) -> array.array:
    with wave.open(str(path), "rb") as wf:
        if wf.getsampwidth() != TARGET_SAMPLE_WIDTH:
            raise TTSError(f"缓存 WAV 位深异常: {path}")
        raw = wf.readframes(wf.getnframes())
        audio = AudioData(
            pcm_bytes=raw,
            sample_rate=wf.getframerate(),
            channels=wf.getnchannels(),
            sample_width=wf.getsampwidth(),
        )
    return to_standard_samples(audio)


# -----------------------------
# 纯内容寻址缓存键、章节清单与孤儿清理
# -----------------------------

def ref_audio_fingerprint(path: str | Path | None, *, log: Callable[[str], None] | None = None) -> str | None:
    """
    参考音频的内容指纹（SHA-256 前 12 位），用于缓存键。

    用内容而不是路径：把参考音频改名/挪目录不该让整本书缓存失效；
    但换了另一个人的音色就必须重合成，否则会静默复用错音色。
    文件不存在时退化成 `missing:<文件名>`（仍参与缓存键，文件补上后自然失效）。
    """
    if not path:
        return None
    target = Path(path)
    try:
        data = target.read_bytes()
    except OSError:
        if log:
            log(f"[参考音频缺失] {target}，缓存键按文件名占位（补上文件后会重合成）")
        return f"missing:{target.name}"
    # GPT-SoVITS 的 prompt_text 放在同名 .txt sidecar；转写变了也必须让缓存失效。
    # 没有 sidecar 时保持旧键不变（历史 cast 不重跑）。
    sidecar = target.with_suffix(".txt")
    if sidecar.exists():
        try:
            text = sidecar.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            text = "<unreadable>"
        data += b"\0sidecar:" + text.encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()[:12]
    return f"sha256:{digest}"


def compute_cache_key(
    *,
    norm_text: str,
    backend_name: str,
    model_version: str,
    voice: str,
    speed: float,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    norm_version: str = NORMALIZER_VERSION,
    emotion: str | None = None,
    style: str | None = None,
    ref_audio_fingerprint: str | None = None,
    pitch: str | None = None,
) -> str:
    """
    计算单句音频纯内容寻址缓存键（SHA-256 前 16 位）。
    纳入文本、后端、模型版本、音色、语速、分段字数上限；
    emotion / style / ref_audio 指纹非空时一并纳入（为空则不加，保持旧缓存键不变）。

    同文本+同音色+同参数在不同句子间自动共享，任一参数变化即失效。
    """
    # norm_text 已进入哈希，不再把 norm_version 纳入缓存键：
    # 以后微调文本规范化规则时，仅实际改到文字的句子会重合成，避免整本书缓存作废。
    _ = norm_version
    payload = {
        "text": norm_text,
        "backend": backend_name,
        "model_version": model_version,
        "voice": voice,
        "speed": round(float(speed), 3),
        "max_chunk_chars": int(max_chunk_chars),
    }
    # 情绪/风格一旦真的传给后端，就必须参与缓存键，否则换了情绪会静默复用旧音频。
    # 空值不写进 payload，保证与历史缓存键完全兼容（不需要重跑旧章节）。
    if emotion:
        payload["emotion"] = str(emotion)
    if style:
        payload["style"] = str(style)
    # 参考音频指纹同理：为空不加，保证没配 ref_audio 的书缓存键不变。
    if ref_audio_fingerprint:
        payload["ref_audio"] = str(ref_audio_fingerprint)
    # pitch 同理：为空不加，保证老 cast 的缓存键不变。
    if pitch:
        payload["pitch"] = str(pitch)
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


_PARA_ANCHOR_RE = re.compile(r"^(?P<chapter>.+?)-(?P<para>p\d+)-s\d+$")


def parse_chapter_and_para(record_id: str) -> tuple[str | None, str]:
    """从 `ch01-p0003-s02` 提取 `(chapter='ch01', para_anchor='ch01-p0003')`。"""
    m = _PARA_ANCHOR_RE.match(record_id)
    if m:
        ch = m.group("chapter")
        return ch, f"{ch}-{m.group('para')}"
    return None, record_id


def _manifest_path(cache_dir: Path, backend_name: str) -> Path:
    return cache_dir / f".manifest_{backend_name}.json"


def _load_manifest(cache_dir: Path, backend_name: str) -> dict[str, list[str]]:
    mp = _manifest_path(cache_dir, backend_name)
    if not mp.exists():
        return {}
    try:
        data = json.loads(mp.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            return {
                str(k): [str(x) for x in v]
                for k, v in data.items()
                if isinstance(v, list)
            }
    except (json.JSONDecodeError, OSError):
        pass
    return {}


def _save_manifest(cache_dir: Path, backend_name: str, manifest: Mapping[str, Sequence[str]]) -> None:
    mp = _manifest_path(cache_dir, backend_name)
    tmp = mp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(mp)


def update_manifest_and_prune(
    cache_dir: Path,
    backend_name: str,
    chapter_key: str,
    active_names: set[str],
    *,
    prune: bool,
    dry_run: bool,
    log: Callable[[str], None],
) -> list[str]:
    """
    通过章节清单精确追踪内容寻址缓存的归属：
      - 严格按完整 chapter_key 匹配（例如 `ch01` 绝不误匹配 `ch01-2`）；
      - 仅当某缓存文件不再被本章节 AND 不被其他任何章节引用时，才视为可清理孤儿；
      - dry_run 仅打印候选删除文件名，不实际删文件也不改清单；
      - 实际清理时显式打印每个被删除的文件名。
    """
    manifest = _load_manifest(cache_dir, backend_name)
    old_for_chapter = set(manifest.get(chapter_key, []))
    candidates = sorted(old_for_chapter - active_names)

    referenced_by_others: set[str] = set()
    for ch, names in manifest.items():
        if ch != chapter_key:
            referenced_by_others.update(names)

    orphans = [name for name in candidates if name not in referenced_by_others]
    deleted: list[str] = []

    if prune or dry_run:
        for name in orphans:
            target = cache_dir / name
            if not target.exists():
                continue
            if dry_run:
                log(f"[清理预览] 将删除孤儿缓存: {name}")
                deleted.append(name)
            else:
                try:
                    target.unlink(missing_ok=True)
                    log(f"[清理] 已删除孤儿缓存: {name}")
                    deleted.append(name)
                except OSError:
                    pass

    if not dry_run:
        manifest[chapter_key] = sorted(active_names)
        _save_manifest(cache_dir, backend_name, manifest)

    return deleted


# -----------------------------
# 核心渲染流程
# -----------------------------

def load_script_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _synthesize_line_chunks(
    backend: TTSBackend,
    norm_text: str,
    voice: str,
    speed: float,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    *,
    emotion: str | None = None,
    style: str | None = None,
    ref_audio: str | None = None,
    pitch: str | None = None,
) -> array.array:
    chunks = split_long_text(norm_text, max_chars=max_chunk_chars)
    combined = array.array("h")
    micro_gap = make_silence(0.08)
    for idx, chunk in enumerate(chunks):
        audio = backend.synthesize(
            chunk, voice=voice, speed=speed, emotion=emotion, style=style,
            ref_audio=ref_audio, pitch=pitch,
        )
        samples = to_standard_samples(audio)
        if idx > 0 and len(combined) > 0 and len(samples) > 0:
            combined.extend(micro_gap)
        combined.extend(samples)
    return combined


def _join_texts(texts: Sequence[str]) -> str:
    """把同一说话人的连续句子连成一段。上一句没有句末标点时补一个逗号。"""
    out = ""
    for raw in texts:
        t = raw.strip()
        if not t:
            continue
        if out and not out.endswith(("。", "！", "？", "…", "—", "，", "、", "；", "：")):
            out += "，"
        out += t
    return out


def build_units(
    records: Sequence[Mapping[str, Any]],
    cast: "CastConfig",
    *,
    inner_speed_factor: float = DEFAULT_INNER_SPEED_FACTOR,
) -> list[dict[str, Any]]:
    """
    把逐句记录合并成「合成单元」：

    同一角色连续说几句时，逐句合成会让语调每句重置一次，听起来像念稿。
    合并成一个单元后，模型能拿到完整语义，语调连贯；句子之间的停顿交给标点处理。

    旁白不参与合并（段落本身就是自然边界）。
    `inner`（内心独白）放慢 `inner_speed_factor`，语速不同即自动不参与合并。
    """
    units: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    speed_factor = float(inner_speed_factor)

    for rec in records:
        text = str(rec.get("text") or "").strip()
        if not text:
            continue

        rtype = str(rec.get("type") or "")
        voice_spec, fallback = cast.resolve(rec)
        is_narr = rtype == "narration"
        is_inner = rtype == "inner"
        # inner 的语速单独放慢：缓存键含 speed，所以独白不会误用台词的缓存音频。
        eff_speed = float(voice_spec.speed) * (speed_factor if is_inner else 1.0)
        _ch, para = parse_chapter_and_para(str(rec.get("id") or ""))

        joinable = (
            cur is not None
            and not is_narr
            and not cur["is_narr"]
            and cur["type"] == rtype
            and cur["voice"].voice == voice_spec.voice
            and abs(float(cur["speed"]) - eff_speed) < 1e-9
            # 同一音色不同音高是两把「嗓子」，不能合并
            and (cur["voice"].pitch or None) == (voice_spec.pitch or None)
            # 降级到旁白的句子一律不参与合并：连续两句 unknown 若是 A/B 在对话，
            # 合并会把两人的台词吞成一段无停顿的旁白（听审实测的「无停顿粘连」）。
            and not fallback
            and not cur["fallback"]
            # 同一 sid 可能被多个角色共用（如昴/小混混同为 sid:60），必须再比说话人
            and cur["speaker"] == rec.get("speaker")
        )

        if joinable:
            cur["texts"].append(text)
            cur["records"].append(rec)
            cur["text"] = _join_texts(cur["texts"])
        else:
            cur = {
                "records": [rec],
                "texts": [text],
                "text": text,
                "voice": voice_spec,
                "speed": eff_speed,
                "type": rtype,
                "is_narr": is_narr,
                "is_inner": is_inner,
                "fallback": fallback,
                "speaker": rec.get("speaker"),
                "para": para,
                "chapter": _ch,
                "is_cont": bool(rec.get("continuation", False)),
            }
            units.append(cur)

    return units


def _visible_length(text: str) -> int:
    """可读字数（去掉标点/空白），用于「短句快怼」判定。"""
    return len(_PUNCT_ONLY_RE.sub("", text))


def pause_tier(
    prev: Mapping[str, Any],
    cur: Mapping[str, Any],
    *,
    fast_max_chars: int = FAST_EXCHANGE_MAX_CHARS,
) -> str:
    """
    判定两个相邻合成单元之间属于哪一档气口：

      - `scene`：跨章，或换段后紧接一句场景转场旁白（「次日/与此同时/三天后…」）；
      - `fast`：两侧都是短台词且换了人（一来一往的「快怼」）；
      - `intra`：同段内（含跨段承接 continuation）；
      - `inter`：其余换段。

    只看结构（段锚点/类型/字数/说话人）与场景线索，不写死任何书名或角色。
    """
    same_para = (cur.get("para") == prev.get("para")) or bool(cur.get("is_cont"))

    prev_chapter = prev.get("chapter")
    cur_chapter = cur.get("chapter")
    if prev_chapter and cur_chapter and prev_chapter != cur_chapter:
        return PAUSE_TIER_SCENE

    if not same_para and cur.get("type") == "narration":
        if _SCENE_SHIFT_RE.match(str(cur.get("text") or "").strip()):
            return PAUSE_TIER_SCENE

    if (
        prev.get("type") == "dialogue"
        and cur.get("type") == "dialogue"
        and prev.get("speaker") != cur.get("speaker")
        and _visible_length(str(prev.get("text") or "")) <= fast_max_chars
        and _visible_length(str(cur.get("text") or "")) <= fast_max_chars
    ):
        return PAUSE_TIER_FAST

    return PAUSE_TIER_INTRA if same_para else PAUSE_TIER_INTER


def pause_seconds(
    prev_text: str,
    same_para: bool,
    default_intra: float,
    default_inter: float,
    *,
    tier: str | None = None,
    fast_pause: float = DEFAULT_FAST_PAUSE,
    scene_pause: float = DEFAULT_SCENE_PAUSE,
) -> float:
    """
    按上一段的结尾标点决定停顿长短，而不是所有句子都用同一个值。

    句号后停得久一点、逗号后停得短一点，朗读才会有呼吸感；
    固定停顿是「机械感」的主要来源之一。

    传入 `tier`（见 `pause_tier`）时按四档气口取值；不传则退回 v3.2 的
    「段内/换段」两档行为（`--no-adaptive-pause` 与旧测试走这条路）。
    """
    t = prev_text.rstrip()
    if not t:
        base = 0.30
    elif t.endswith(("。",)):
        base = 0.38
    elif t.endswith(("！", "？")):
        base = 0.36
    elif t.endswith(("…", "—")):
        base = 0.42
    elif t.endswith(("，", "、", "；", "：")):
        base = 0.16
    else:
        base = 0.28

    if tier == PAUSE_TIER_FAST:
        return fast_pause
    if tier == PAUSE_TIER_SCENE:
        # 转场留白不能比普通换段还短
        return max(scene_pause, default_inter)
    if tier == PAUSE_TIER_INTRA:
        return max(0.10, min(default_intra * 2.5, base))
    if tier == PAUSE_TIER_INTER:
        return max(base, default_inter)

    if same_para:
        return max(0.10, min(default_intra * 2.5, base))
    # 换段：在自适应值的基础上取换段停顿，但不低于自适应值
    return max(base, default_inter)


@dataclass
class _RenderedUnit:
    """一个已合成（或命中缓存）的合成单元，带着拼接阶段需要的全部结构信息。"""

    para: str
    chapter: str | None
    is_cont: bool
    backend: str
    voice: str
    gain_key: str
    samples: array.array
    text: str
    rtype: str
    speaker: Any
    is_narr: bool
    is_inner: bool
    ids: tuple[str, ...] = ()
    lines: tuple[int, ...] = ()

    def as_pause_meta(self) -> dict[str, Any]:
        """转成 `pause_tier` 需要的结构字段（不改动单元本身）。"""
        return {
            "para": self.para,
            "chapter": self.chapter,
            "type": self.rtype,
            "text": self.text,
            "speaker": self.speaker,
            "is_cont": self.is_cont,
        }


class _BackendPool:
    """
    按名字解析 TTS 后端实例（A-core）：

      - 默认后端 = 命令行 `--backend` 创建的那个实例，直接复用，不重复加载模型；
      - cast 里某角色写了 `backend` 时按名字取/建实例，同名只建一次（模型只加载一次）；
      - 未注册的名字交给 `create_backend`，失败即 TTSError（fail-fast，不静默降级）。

    `provided` 供测试注入假后端，键为 cast 里写的 backend 名。
    """

    def __init__(
        self,
        default: TTSBackend,
        *,
        provided: Mapping[str, TTSBackend] | None = None,
        factory: Callable[[str], TTSBackend] = create_backend,
        log: Callable[[str], None] | None = None,
    ):
        self.default = default
        self._factory = factory
        self._provided = dict(provided or {})
        self._instances: dict[str, TTSBackend] = {default.name: default}
        self._warmed: set[str] = set()
        self._log = log or (lambda _msg: None)

    @property
    def default_name(self) -> str:
        return self.default.name

    def get(self, name: str | None) -> TTSBackend:
        key = (name or "").strip()
        if not key:
            return self.default
        if key in self._instances:
            return self._instances[key]
        if key in self._provided:
            instance = self._provided[key]
        else:
            instance = self._factory(key)
            self._log(f"[后端] 按 cast 新建后端实例: {key}（{instance.model_version}）")
        self._instances[key] = instance
        return instance

    def warmup(self, backend: TTSBackend) -> None:
        key = backend.name
        if key in self._warmed:
            return
        backend.warmup()
        self._warmed.add(key)


def _manifest_backend_names(cache_dir: Path) -> set[str]:
    """缓存目录里出现过的所有后端清单名（`.manifest_<backend>.json`）。"""
    names: set[str] = set()
    for path in cache_dir.glob(".manifest_*.json"):
        name = path.stem[len(".manifest_") :]
        if name:
            names.add(name)
    return names




def render_records(
    records: Sequence[Mapping[str, Any]],
    cast: CastConfig,
    backend: TTSBackend,
    *,
    cache_dir: Path,
    output_path: Path,
    intra_pause: float = DEFAULT_INTRA_PAUSE,
    inter_pause: float = DEFAULT_INTER_PAUSE,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    strict: bool = False,
    prune_cache: bool = False,
    prune_dry_run: bool = False,
    adaptive_pause: bool = True,
    chapter_key: str | None = None,
    log: Callable[[str], None] | None = None,
    listen_polish: bool = True,
    narration_gain_db: float = DEFAULT_NARRATION_GAIN_DB,
    inner_speed_factor: float = DEFAULT_INNER_SPEED_FACTOR,
    inner_gain_db: float = DEFAULT_INNER_GAIN_DB,
    lead_in_sec: float = DEFAULT_LEAD_IN_SEC,
    tail_out_sec: float = DEFAULT_TAIL_OUT_SEC,
    fast_pause: float = DEFAULT_FAST_PAUSE,
    scene_pause: float = DEFAULT_SCENE_PAUSE,
    backends: Mapping[str, TTSBackend] | None = None,
) -> dict[str, Any]:
    """
    将 script.jsonl 记录渲染并拼接为单个章节 WAV。
    返回渲染统计信息（命中缓存数、新合成数、降级数、失败 ID 列表、清理缓存列表、总时长等）。

    B1 听感四件套默认开启；`listen_polish=False` 一次性回退到 v3.2 听感
    （旁白不降电平、独白不降速、章头尾不留白、气口回到两档自适应）。
    """
    say = log or (lambda _msg: None)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if not listen_polish:
        narration_gain_db = 0.0
        inner_speed_factor = 1.0
        inner_gain_db = 0.0
        lead_in_sec = 0.0
        tail_out_sec = 0.0

    if strict:
        unknown_type_ids = [str(r.get("id")) for r in records if r.get("type") == "unknown"]
        if unknown_type_ids:
            raise TTSError(
                f"严格模式下存在未确定类型的记录（共 {len(unknown_type_ids)} 条），"
                f"请先补标或复核: {', '.join(unknown_type_ids[:5])}"
            )

    stats: dict[str, Any] = {
        "total": len(records),
        "cache_hits": 0,
        "synthesized": 0,
        "fallbacks": 0,
        "ghost_speakers": {},
        "skipped_empty": 0,
        "failed_ids": [],
        "stale_output": None,
        "pruned_cache_files": 0,
        "pruned_cache_names": [],
        "duration_sec": 0.0,
        "output": str(output_path),
        "listen_polish": listen_polish,
        "narration_gain_db": narration_gain_db,
        "inner_speed_factor": inner_speed_factor,
        "inner_gain_db": inner_gain_db,
        "lead_in_sec": lead_in_sec,
        "tail_out_sec": tail_out_sec,
        "pause_tiers": {tier: 0 for tier in PAUSE_TIERS},
        # A-core：本章各后端承担了多少单元 / 多少单元带参考音频
        "backend_units": {},
        "ref_audio_units": 0,
        "ignored_ref_audio": [],
        # B2：单句级声学体检（拖音/削波），QC 报告里展示
        "audio_health": {"units": 0, "drag": [], "clipping": [], "max_sec_per_char": 0.0},
    }

    pool = _BackendPool(backend, provided=backends, log=say)

    units = build_units(records, cast, inner_speed_factor=inner_speed_factor)
    line_by_id = {
        str(rec.get("id")): line_no
        for line_no, rec in enumerate(records, start=1)
        if rec.get("id")
    }
    say(f"[合并] {len(records)} 条记录 -> {len(units)} 个合成单元（同角色连续句已合并）")

    trimmed_entries: list[_RenderedUnit] = []
    # 清单按后端分开维护：同一章节可能混用多个后端，缓存文件也分属各自的清单
    active_cache_names: dict[str, set[str]] = {}
    first_chapter: str | None = None
    fingerprint_cache: dict[str, str | None] = {}
    warned_ref_audio: set[tuple[str, str]] = set()
    warned_pitch: set[tuple[str, str]] = set()

    for unit in units:
        rec = unit["records"][0]
        rid = str(rec.get("id") or "")
        raw_text = unit["text"]
        norm_text = normalize_for_tts(raw_text)
        if not norm_text:
            stats["skipped_empty"] += 1
            say(f"[跳过空句] {rid} 原文={raw_text[:20]!r}")
            continue

        if _LATIN_RE.search(norm_text):
            say(
                f"[英文词/可能被吞] {rid} 仍含拉丁字母，sherpa 中文词典会静默丢弃："
                f"{norm_text[:40]}"
            )

        voice_spec = unit["voice"]
        is_fallback = unit["fallback"]
        if is_fallback:
            stats["fallbacks"] += len(unit["records"])
            spk = rec.get("speaker")
            if isinstance(spk, str) and spk.strip() not in ("", "unknown"):
                key = spk.strip()
                stats["ghost_speakers"][key] = stats["ghost_speakers"].get(key, 0) + len(
                    unit["records"]
                )
            say(
                f"[降级] {rid} (type={rec.get('type')}, speaker={rec.get('speaker')}) "
                f"-> 使用 narrator ({voice_spec.voice})"
            )

        unit_backend = pool.get(voice_spec.backend)
        backend_name = unit_backend.name
        stats["backend_units"][backend_name] = stats["backend_units"].get(backend_name, 0) + 1

        unit_pitch = voice_spec.pitch
        pitch_arg: str | None = None
        if unit_pitch:
            if getattr(unit_backend, "supports_pitch", False):
                pitch_arg = unit_pitch
            else:
                key = (backend_name, unit_pitch)
                if key not in warned_pitch:
                    warned_pitch.add(key)
                    say(
                        f"[忽略音高] 后端 {backend_name} 不支持 pitch，"
                        f"{rid} 仍按 voice={voice_spec.voice} 合成（缓存键已含 pitch）"
                    )

        ref_audio = voice_spec.ref_audio
        ref_fp: str | None = None
        if ref_audio:
            stats["ref_audio_units"] += 1
            if ref_audio not in fingerprint_cache:
                fingerprint_cache[ref_audio] = ref_audio_fingerprint(ref_audio, log=say)
            ref_fp = fingerprint_cache[ref_audio]
            if not getattr(unit_backend, "supports_ref_audio", False):
                key = (backend_name, ref_audio)
                if key not in warned_ref_audio:
                    warned_ref_audio.add(key)
                    stats["ignored_ref_audio"].append({"backend": backend_name, "ref_audio": ref_audio})
                    say(
                        f"[忽略参考音频] 后端 {backend_name} 不支持 ref_audio，"
                        f"{rid} 仍按 voice={voice_spec.voice} 合成（缓存键已含参考音频指纹）"
                    )
                ref_audio_arg = None
            else:
                ref_audio_arg = ref_audio
        else:
            ref_audio_arg = None

        cache_key = compute_cache_key(
            norm_text=norm_text,
            backend_name=backend_name,
            model_version=unit_backend.model_version,
            voice=voice_spec.voice,
            speed=float(unit["speed"]),
            max_chunk_chars=max_chunk_chars,
            emotion=(rec.get("emotion") or None),
            style=(voice_spec.style or None),
            ref_audio_fingerprint=ref_fp,
            pitch=unit_pitch,
        )
        cache_file = cache_dir / f"{backend_name}_{cache_key}.wav"
        active_cache_names.setdefault(backend_name, set()).add(cache_file.name)

        ch, para_anchor = parse_chapter_and_para(rid)
        if ch and first_chapter is None:
            first_chapter = ch

        if cache_file.exists():
            try:
                raw_samples = read_wav_samples(cache_file)
                stats["cache_hits"] += 1
            except Exception as exc:  # noqa: BLE001 - 缓存损坏则自动重合成
                say(f"[缓存损坏] {cache_file.name} ({exc})，重新合成。")
                cache_file.unlink(missing_ok=True)
                raw_samples = None
        else:
            raw_samples = None

        if raw_samples is None:
            pool.warmup(unit_backend)
            try:
                raw_samples = _synthesize_line_chunks(
                    unit_backend,
                    norm_text,
                    voice_spec.voice,
                    float(unit["speed"]),
                    max_chunk_chars=max_chunk_chars,
                    emotion=(rec.get("emotion") or None),
                    style=(voice_spec.style or None),
                    ref_audio=ref_audio_arg,
                    pitch=pitch_arg,
                )
                write_wav_atomic(cache_file, raw_samples)
                stats["synthesized"] += 1
            except TTSBackendUnavailableError:
                raise
            except Exception as exc:  # noqa: BLE001 - 单句失败不影响其余句子缓存
                stats["failed_ids"].append(rid)
                say(f"[失败] {rid} 合成失败（可稍后重试）：{exc}")
                continue

        trimmed = trim_edge_silence(raw_samples)
        _rms, _peak = compute_rms_and_peak(trimmed)
        if _peak > 0 and len(norm_text) >= 6:
            sec_per_char = (len(trimmed) / TARGET_SAMPLE_RATE) / len(norm_text)
            if sec_per_char < 0.08:
                say(
                    f"[疑似吞字/OOV] {rid} ({voice_spec.voice}) "
                    f"字数={len(norm_text)}，时长={len(trimmed) / TARGET_SAMPLE_RATE:.2f}s"
                )

        # B2 单句体检：只统计这一句本身（不含章头尾留白/转场静音）
        health = unit_audio_health(trimmed, norm_text)
        stats["audio_health"]["units"] += 1
        if health["chars"] >= QC_MIN_CHARS_FOR_DRAG:
            stats["audio_health"]["max_sec_per_char"] = max(
                float(stats["audio_health"]["max_sec_per_char"]), float(health["sec_per_char"])
            )
        if health["drag"]:
            stats["audio_health"]["drag"].append(
                {
                    "id": rid,
                    "chars": health["chars"],
                    "duration_sec": health["duration_sec"],
                    "sec_per_char": health["sec_per_char"],
                    "text": norm_text[:24],
                }
            )
            say(
                f"[拖音] {rid} {health['sec_per_char']:.2f}s/字（{health['chars']} 字 / "
                f"{health['duration_sec']:.2f}s）"
            )
        if health["clipping"]:
            stats["audio_health"]["clipping"].append(
                {
                    "id": rid,
                    "longest_run": health["clip_runs_longest"],
                    "clip_samples": health["clip_samples"],
                    "text": norm_text[:24],
                }
            )
            say(f"[削波] {rid} 最长连续 {health['clip_runs_longest']} 样本触顶")

        trimmed_entries.append(
            _RenderedUnit(
                para=para_anchor,
                chapter=unit.get("chapter") or ch,
                is_cont=bool(unit["is_cont"]),
                backend=backend_name,
                voice=voice_spec.voice,
                gain_key=voice_gain_key(backend_name, voice_spec.voice, unit_pitch),
                samples=trimmed,
                text=norm_text,
                rtype=str(unit.get("type") or ""),
                speaker=unit.get("speaker"),
                is_narr=bool(unit["is_narr"]),
                is_inner=bool(unit.get("is_inner")),
                ids=tuple(
                    str(rec.get("id"))
                    for rec in unit["records"]
                    if rec.get("id")
                ),
                lines=tuple(
                    line_by_id[str(rec.get("id"))]
                    for rec in unit["records"]
                    if rec.get("id") and str(rec.get("id")) in line_by_id
                ),
            )
        )

    if stats["failed_ids"]:
        say(
            f"[未拼接] 有 {len(stats['failed_ids'])} 句合成失败，"
            "已完成句子已写入缓存，修复后重跑即可仅补跑失败句。"
        )
        if output_path.exists():
            stale_path = output_path.with_suffix(output_path.suffix + ".stale")
            output_path.replace(stale_path)
            stats["stale_output"] = str(stale_path)
            say(f"[隔离] 上次成功渲染的旧文件已移至 {stale_path}，防止误当最新结果。")
        return stats

    fixed_gains_db: dict[str, float] = {}
    if cast.narrator.gain_db is not None:
        narr_backend = cast.narrator.backend or pool.default_name
        fixed_gains_db[voice_gain_key(narr_backend, cast.narrator.voice, cast.narrator.pitch)] = (
            cast.narrator.gain_db
        )
    for spec in cast.characters.values():
        if spec.gain_db is not None:
            spec_backend = spec.backend or pool.default_name
            fixed_gains_db[voice_gain_key(spec_backend, spec.voice, spec.pitch)] = spec.gain_db

    # 增益按「后端 + 音色」分组：不同后端的同一 voice 串其实不是同一个音色
    voice_gains = compute_voice_gains(
        [(u.gain_key, u.samples) for u in trimmed_entries],
        fixed_gains_db=fixed_gains_db,
    )

    chapter_pcm = array.array("h")
    timeline: list[dict[str, Any]] = []
    if trimmed_entries and lead_in_sec > 0:
        chapter_pcm.extend(make_silence(lead_in_sec))

    prev_unit: _RenderedUnit | None = None
    for unit_index, unit in enumerate(trimmed_entries, start=1):
        gain = voice_gains.get(unit.gain_key, 1.0)
        # 旁白整体压低 1.2 dB：角色对白相对更靠前，旁白退到背后
        if unit.is_narr:
            gain *= db_to_ratio(narration_gain_db)
        # inner 独白再轻 1 dB：内心活动比外放台词更「远」
        if unit.is_inner:
            gain *= db_to_ratio(inner_gain_db)
        mastered = apply_gain_with_limiter(unit.samples, gain)
        mastered = apply_fade(mastered)

        if prev_unit is not None:
            same_para = (unit.para == prev_unit.para) or unit.is_cont
            if adaptive_pause and listen_polish:
                tier = pause_tier(prev_unit.as_pause_meta(), unit.as_pause_meta())
                gap = pause_seconds(
                    prev_unit.text,
                    same_para,
                    intra_pause,
                    inter_pause,
                    tier=tier,
                    fast_pause=fast_pause,
                    scene_pause=scene_pause,
                )
                # 换人时稍慢一点；换场/快怼不额外加
                if unit.gain_key != prev_unit.gain_key and tier in (
                    PAUSE_TIER_INTRA,
                    PAUSE_TIER_INTER,
                ):
                    gap += 0.05
            elif adaptive_pause:
                # v3.2 两档自适应（--no-listen-polish 回退路径）
                tier = PAUSE_TIER_INTRA if same_para else PAUSE_TIER_INTER
                gap = pause_seconds(prev_unit.text, same_para, intra_pause, inter_pause)
                if unit.gain_key != prev_unit.gain_key:
                    gap += 0.05
            else:
                tier = None
                gap = intra_pause if same_para else inter_pause
            if tier is not None:
                stats["pause_tiers"][tier] = stats["pause_tiers"].get(tier, 0) + 1
            chapter_pcm.extend(make_silence(gap))

        chapter_pcm.extend(mastered)
        if os.environ.get("RENDER_TIMELINE"):
            start_sec = (len(chapter_pcm) - len(mastered)) / TARGET_SAMPLE_RATE
            end_sec = len(chapter_pcm) / TARGET_SAMPLE_RATE
            timeline.append(
                {
                    "unit": unit_index,
                    "id": unit.ids[0] if unit.ids else None,
                    "ids": list(unit.ids),
                    "line": unit.lines[0] if unit.lines else None,
                    "lines": list(unit.lines),
                    "start": round(start_sec, 3),
                    "end": round(end_sec, 3),
                    "speaker": unit.speaker,
                    "type": unit.rtype,
                    "backend": unit.backend,
                    "voice": unit.voice,
                    "text": unit.text,
                }
            )
        prev_unit = unit

    if trimmed_entries and tail_out_sec > 0:
        chapter_pcm.extend(make_silence(tail_out_sec))

    write_wav_atomic(output_path, chapter_pcm)
    if timeline:
        tl_path = output_path.with_name(output_path.name + ".timeline.json")
        tl_path.write_text(json.dumps(timeline, ensure_ascii=False), encoding="utf-8")
        say(f"[时间轴] {tl_path}")
    stats["duration_sec"] = round(len(chapter_pcm) / TARGET_SAMPLE_RATE, 2)

    effective_chapter = chapter_key or first_chapter or output_path.stem
    pruned_names: list[str] = []
    # 只更新「本章用到的后端」和「历史清单里记过本章的后端」，
    # 避免给没参与本章的后端也写一条空清单（清单会无限长胖）。
    manifest_backends = set(active_cache_names)
    for name in _manifest_backend_names(cache_dir):
        if name not in manifest_backends and effective_chapter in _load_manifest(cache_dir, name):
            manifest_backends.add(name)
    for name in sorted(manifest_backends):
        pruned_names.extend(
            update_manifest_and_prune(
                cache_dir,
                name,
                effective_chapter,
                active_cache_names.get(name, set()),
                prune=prune_cache,
                dry_run=prune_dry_run,
                log=say,
            )
        )
    stats["pruned_cache_names"] = pruned_names
    stats["pruned_cache_files"] = len(pruned_names)
    # 本章用到的后端（按单元数降序），供 CLI 汇报与后续 A2 插件排查
    stats["backends"] = sorted(
        stats["backend_units"], key=lambda n: -stats["backend_units"][n]
    )

    return stats


# -----------------------------
# CLI 入口
# -----------------------------

QC_SAMPLE_SIZE = 5


def _fmt_duration(seconds: float) -> str:
    total = int(round(seconds))
    return f"{total // 60}:{total % 60:02d}"


def pick_qc_samples(
    records: Sequence[Mapping[str, Any]],
    size: int = QC_SAMPLE_SIZE,
    seed: str = "",
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """
    抽 5 句对话 + 1 句 unknown 作为试听点。
    用 seed 固定随机，保证同一章每次生成的清单一致（便于对照复听）。
    """
    dialogues = [r for r in records if r.get("type") == "dialogue"]
    unknown_one = next(
        (r for r in dialogues if not r.get("speaker") or r.get("speaker") == "unknown"),
        None,
    )
    pool = [r for r in dialogues if r is not unknown_one]
    rng = random.Random(seed or "novel2audio")
    picked = rng.sample(pool, min(size, len(pool))) if pool else []
    picked.sort(key=lambda r: str(r.get("id")))
    return picked, unknown_one


def build_qc_report(
    records: Sequence[Mapping[str, Any]],
    stats: Mapping[str, Any],
    output_path: Path,
    *,
    size: int = QC_SAMPLE_SIZE,
    seed: str | None = None,
) -> str:
    """生成一章的听审清单（Markdown），供人工盲听打分。"""
    chapter = output_path.stem
    by_type: dict[str, int] = {}
    by_speaker: dict[str, int] = {}
    for rec in records:
        rtype = str(rec.get("type") or "unknown")
        by_type[rtype] = by_type.get(rtype, 0) + 1
        speaker = rec.get("speaker")
        if speaker:
            by_speaker[str(speaker)] = by_speaker.get(str(speaker), 0) + 1
    unknown_count = by_speaker.get("unknown", 0)
    speakers = sorted(
        ((k, v) for k, v in by_speaker.items() if k != "unknown"),
        key=lambda kv: -kv[1],
    )

    picked, unknown_one = pick_qc_samples(records, size=size, seed=seed or chapter)

    lines = [
        f"# 听审清单 · {chapter}",
        "",
        f"> 时长 {_fmt_duration(float(stats.get('duration_sec', 0)))} ｜ "
        f"共 {stats.get('total', len(records))} 句 ｜ "
        f"降级旁白 {stats.get('fallbacks', 0)} 句",
        "",
        "## 一、本章构成",
        "",
        "| 类型 | 条数 |",
        "| :--- | ---: |",
    ]
    for key, label in (("narration", "旁白"), ("dialogue", "对话"), ("inner", "独白")):
        lines.append(f"| {label} | {by_type.get(key, 0)} |")
    if by_type.get("unknown"):
        lines.append(f"| 未定类型 | {by_type['unknown']} |")

    lines.extend(["", "| 说话人 | 条数 |", "| :--- | ---: |"])
    for name, count in speakers:
        lines.append(f"| {name} | {count} |")
    if unknown_count:
        lines.append(f"| （未判出，按旁白读） | {unknown_count} |")

    lines.extend(
        [
            "",
            f"## 二、试听点（{len(picked)} 句对话 + "
            f"{1 if unknown_one else 0} 句未判出）",
            "",
            "| # | id | 文本 |",
            "| ---: | :--- | :--- |",
        ]
    )
    for i, rec in enumerate(picked, start=1):
        text = str(rec.get("text") or "").replace("|", "丨")
        lines.append(f"| {i} | `{rec.get('id')}` | {text} |")
    if unknown_one:
        text = str(unknown_one.get("text") or "").replace("|", "丨")
        lines.append(f"| U | `{unknown_one.get('id')}` | {text} |")

    # 软判定（needs_review）单列：这些句子的说话人置信度低或只有代词证据，
    # 听审时要优先确认，否则「已标待复核」等于没标。
    needs = [rec for rec in records if rec.get("needs_review")]
    lines.extend(["", f"## 三、待复核（软判定 {len(needs)} 句，建议先听）", ""])
    if needs:
        lines.extend(
            [
                "| # | id | 文本 | 判成 | 证据 | 置信 |",
                "| ---: | :--- | :--- | :--- | :--- | ---: |",
            ]
        )
        for i, rec in enumerate(needs[:10], start=1):
            text = str(rec.get("text") or "").replace("|", "丨")
            conf = rec.get("speaker_conf")
            conf_text = f"{float(conf):.2f}" if isinstance(conf, (int, float)) else "—"
            lines.append(
                f"| {i} | `{rec.get('id')}` | {text} | {rec.get('speaker') or 'unknown'} | "
                f"{rec.get('evidence') or '—'} | {conf_text} |"
            )
        if len(needs) > 10:
            lines.append(f"| … | 另有 {len(needs) - 10} 句，见 jsonl 的 needs_review 字段 | | | | |")
    else:
        lines.append("（本章没有软判定）")

    # B2 声学体检：单句级（拼接静音之前），不把章头尾留白/转场静音算成拖音
    health = stats.get("audio_health") if isinstance(stats, Mapping) else None
    lines.extend(["", "## 四、声学体检（单句级，不含停顿留白）", ""])
    if isinstance(health, Mapping) and health.get("units"):
        drag = health.get("drag") or []
        clipping = health.get("clipping") or []
        lines.extend(
            [
                "| 项 | 结果 |",
                "| :--- | :--- |",
                f"| 拖音（>{QC_DRAG_SEC_PER_CHAR:.2f} s/字） | {len(drag)} 句 |",
                f"| 削波（连续 ≥{QC_CLIP_MIN_RUN} 样本 ≥{QC_CLIP_THRESHOLD}） | {len(clipping)} 句 |",
                f"| 最长每字秒数 | {float(health.get('max_sec_per_char') or 0):.3f} s/字 |",
            ]
        )
        rows = []
        for item in drag[:10]:
            rows.append(
                f"| 拖音 | `{item.get('id')}` | {item.get('sec_per_char'):.2f} s/字 | "
                f"{item.get('chars')} 字 / {item.get('duration_sec'):.2f}s | {item.get('text', '')} |"
            )
        for item in clipping[:10]:
            rows.append(
                f"| 削波 | `{item.get('id')}` | {item.get('clip_samples')} 样本 | "
                f"最长连续 {item.get('longest_run')} | {item.get('text', '')} |"
            )
        if rows:
            lines.extend(
                [
                    "",
                    "| 类型 | id | 数值 | 详情 | 文本 |",
                    "| :--- | :--- | ---: | :--- | :--- |",
                ]
            )
            lines.extend(rows)
            if len(drag) + len(clipping) > 10:
                lines.append(f"| … | 另有 {len(drag) + len(clipping) - 10} 条，见渲染日志 | | | |")
        else:
            lines.append("")
            lines.append("（本章没有拖音或削波）")
    else:
        lines.append("（本次未统计声学体检）")

    lines.extend(
        [
            "",
            "## 五、打分（1 很差 ~ 5 很好）",
            "",
            "| 项 | 分数 | 说明 |",
            "| :--- | :---: | :--- |",
            "| 音色一致性（同一角色前后像不像同一人） |  |  |",
            "| 拼接与停顿（换人/换段是否自然） |  |  |",
            "| 吞字与数字读法 |  |  |",
            "| U 句降级效果（像不像旁白在念台词） |  |  |",
            "",
            "**备注**：",
            "",
            "- ",
            "",
            "> 三项里有任意一项 ≤2 分，先别继续批量生产，回来调 cast 或停顿参数。",
            "",
        ]
    )
    return "\n".join(lines)


def write_qc_report(
    records: Sequence[Mapping[str, Any]],
    stats: Mapping[str, Any],
    output_path: Path,
    *,
    size: int = QC_SAMPLE_SIZE,
) -> Path:
    qc_path = output_path.with_name(f"qc_{output_path.stem}.md")
    qc_path.parent.mkdir(parents=True, exist_ok=True)
    qc_path.write_text(build_qc_report(records, stats, output_path, size=size), encoding="utf-8")
    return qc_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="novel2audiobook · Stage 3 多角色 TTS 合成与章节拼接 (v3.7)"
    )
    parser.add_argument("script", type=Path, help="输入 script.jsonl 路径")
    parser.add_argument(
        "--cast", type=Path, default=Path("cast.json"),
        help="角色音色映射 cast.json 路径（不存在时自动全员用默认 narrator）",
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("out/ch01.wav"),
        help="输出章节 WAV 路径（默认: out/ch01.wav）",
    )
    parser.add_argument(
        "--backend", default="mock",
        choices=list(CLI_BACKEND_CHOICES),
        help=(
            "TTS 后端（默认: mock；纯 CPU 本地出声选 piper 或 sherpa_kokoro；"
            "edge 需外网+ffmpeg，http_tts 需本地 OpenAI 兼容服务）。"
            "PyTorch 版 kokoro 已停用，代码保留在 tts/kokoro.py 备查"
        ),
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("cache"),
        help="单句 WAV 缓存目录（默认: cache）",
    )
    parser.add_argument(
        "--intra-pause", type=float, default=DEFAULT_INTRA_PAUSE,
        help="段内切人/跨段承接停顿秒数（默认: 0.20）",
    )
    parser.add_argument(
        "--inter-pause", type=float, default=DEFAULT_INTER_PAUSE,
        help="换段停顿秒数（默认: 0.60）",
    )
    parser.add_argument(
        "--max-chunk-chars", type=int, default=DEFAULT_MAX_CHUNK_CHARS,
        help="超长无句号段落切分字数上限（默认: 80）",
    )
    parser.add_argument(
        "--strict", action="store_true",
        help="严格模式：存在 type=='unknown' 记录时拒绝渲染",
    )
    parser.add_argument(
        "--prune-cache", action="store_true",
        help="渲染完成后清理本章不再被任何章节引用的孤儿缓存文件（打印删除清单）",
    )
    parser.add_argument(
        "--prune-dry-run", action="store_true",
        help="仅预览将被清理的孤儿缓存文件名，不实际删除",
    )
    parser.add_argument(
        "--no-adaptive-pause", action="store_true",
        help="关闭按标点自适应的停顿（默认开启；关闭后回到固定的段内/换段停顿）",
    )
    parser.add_argument(
        "--narration-gain-db", type=float, default=DEFAULT_NARRATION_GAIN_DB,
        help=f"旁白相对角色的电平差 dB（默认 {DEFAULT_NARRATION_GAIN_DB}，负数=旁白更轻）",
    )
    parser.add_argument(
        "--inner-speed", type=float, default=DEFAULT_INNER_SPEED_FACTOR,
        help=f"inner 独白语速倍数（默认 {DEFAULT_INNER_SPEED_FACTOR}，<1 更慢）",
    )
    parser.add_argument(
        "--inner-gain-db", type=float, default=DEFAULT_INNER_GAIN_DB,
        help=f"inner 独白相对同角色的电平差 dB（默认 {DEFAULT_INNER_GAIN_DB}）",
    )
    parser.add_argument(
        "--lead-in", type=float, default=DEFAULT_LEAD_IN_SEC,
        help=f"章头留白秒数（默认 {DEFAULT_LEAD_IN_SEC}）",
    )
    parser.add_argument(
        "--tail-out", type=float, default=DEFAULT_TAIL_OUT_SEC,
        help=f"章尾留白秒数（默认 {DEFAULT_TAIL_OUT_SEC}）",
    )
    parser.add_argument(
        "--no-listen-polish", action="store_true",
        help="关闭 B1 听感四件套（旁白电平/独白语速/章头尾留白/四档气口），回退 v3.2 听感",
    )
    parser.add_argument(
        "--no-qc", action="store_true",
        help="不生成听审清单（默认在输出旁生成 qc_<章>.md）",
    )
    parser.add_argument(
        "--pronunciation", type=Path, default=None,
        help="专名/多音字纠偏表 JSON（默认读仓库根的 pronunciation.json，没有就跳过）",
    )

    args = parser.parse_args(argv)
    if not args.script.exists():
        print(f"错误：找不到输入文件 {args.script}", file=sys.stderr)
        return 1

    records = load_script_jsonl(args.script)
    cast = CastConfig.load(args.cast)
    pron_count = load_pronunciation(args.pronunciation)
    if pron_count:
        print(f"[发音纠偏] 已加载 {pron_count} 条规则")

    try:
        backend = create_backend(args.backend)
        stats = render_records(
            records,
            cast,
            backend,
            cache_dir=args.cache_dir,
            output_path=args.output,
            intra_pause=args.intra_pause,
            inter_pause=args.inter_pause,
            max_chunk_chars=args.max_chunk_chars,
            strict=args.strict,
            prune_cache=args.prune_cache,
            prune_dry_run=args.prune_dry_run,
            adaptive_pause=not args.no_adaptive_pause,
            log=print,
            listen_polish=not args.no_listen_polish,
            narration_gain_db=args.narration_gain_db,
            inner_speed_factor=args.inner_speed,
            inner_gain_db=args.inner_gain_db,
            lead_in_sec=args.lead_in,
            tail_out_sec=args.tail_out,
        )
    except TTSError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    if stats["failed_ids"]:
        print(f"[部分失败] 失败记录: {', '.join(stats['failed_ids'])}", file=sys.stderr)
        return 3

    prune_note = ""
    if args.prune_dry_run:
        prune_note = f"，预计清理孤儿缓存 {stats['pruned_cache_files']} 个"
    elif args.prune_cache:
        prune_note = f"，已清理孤儿缓存 {stats['pruned_cache_files']} 个"

    polish_note = ""
    if stats.get("listen_polish"):
        tiers = stats.get("pause_tiers") or {}
        tier_note = "，".join(
            f"{label}{tiers.get(tier, 0)}"
            for tier, label in (
                (PAUSE_TIER_FAST, "快怼"),
                (PAUSE_TIER_INTRA, "段内"),
                (PAUSE_TIER_INTER, "换段"),
                (PAUSE_TIER_SCENE, "转场"),
            )
        )
        polish_note = (
            f"，听感：旁白{stats['narration_gain_db']:+.1f}dB 独白×{stats['inner_speed_factor']:.2f}"
            f" 头{stats['lead_in_sec']:.1f}s 尾{stats['tail_out_sec']:.1f}s，气口 {tier_note}"
        )

    backend_note = ""
    backends_used = stats.get("backends") or []
    if len(backends_used) > 1 or (backends_used and backends_used[0] != args.backend):
        detail = "，".join(f"{name}×{stats['backend_units'][name]}" for name in backends_used)
        backend_note = f"，后端 {detail}"
    if stats.get("ref_audio_units"):
        backend_note += f"，参考音频 {stats['ref_audio_units']} 单元（忽略 {len(stats.get('ignored_ref_audio') or [])} 类）"

    print(
        f"[完成] 输出 {args.output}（时长 {stats['duration_sec']}s | "
        f"共 {stats['total']} 句：缓存命中 {stats['cache_hits']}，新合成 {stats['synthesized']}，"
        f"降级 narrator {stats['fallbacks']}{prune_note}{polish_note}{backend_note}）"
    )
    if not args.no_qc:
        qc_path = write_qc_report(records, stats, args.output)
        print(f"[听审] 生成 {qc_path}（5 句对话 + 1 句未判出，按表打分即可）")
    ghosts = stats.get("ghost_speakers") or {}
    if ghosts:
        detail = "，".join(
            f"{name}({count}句)" for name, count in sorted(ghosts.items(), key=lambda kv: -kv[1])
        )
        print(f"[幽灵名] 未匹配 cast 降级旁白：{detail}（建议补进 cast 别名/角色表）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

