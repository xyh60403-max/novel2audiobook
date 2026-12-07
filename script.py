#!/usr/bin/env python3
"""novel2audiobook · Stage 1: 纯规则文本切分与类型标注 (v3.0)

本版本相对 v2.2 的改动（重构说明）：

  保留：
    - 中文编码自动探测（UTF-8-SIG / UTF-8 / GB18030 / GBK / Big5）
    - 噪声行过滤（分隔线、作者 PS、求票求收藏）
    - 段落锚点 ID（ch01-p0001-s01）与 span 原文偏移
    - 段内混排切分（`他说：“……”说完就走。` → 3 条）
    - 跨段长对话承接（前段无闭引号）
    - 非对话引号过滤（所谓“黑暗森林”法则）
    - narration / dialogue 类型判断
    - 人工修订保护（confirmed / corrected 不被覆盖）

  移除：
    - 动作边界词表（ACTION_BOUNDARY_RE）
    - 说话人提取正则（前置/后置说话人、人名合法性校验、停用词表）

  移除原因：
    这些规则本质是穷举而非理解。实测在真实散文上覆盖率为 0%——
    「雪之下合上书」不在动作词表里、「心里却在想」插了一个「却」
    就整条失效。继续加词表只会让代码更长、命中率不升反降。

  因此 v3.0 把职责划清：
    - 本脚本只负责「能不能可靠地切分」和「是不是引语」；
    - 所有对话的 speaker 一律置为 "unknown"；
    - 说话人归属与 inner 识别交给 attribute.py（LLM 上下文补标）。

零外部依赖，仅使用 Python 标准库 (Python 3.10+)。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

# -----------------------------
# 常量
# -----------------------------

ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "gbk", "big5")

# 独立噪声行（常见网文分隔符、作者 PS）
NOISE_LINE_RE = re.compile(
    r"^\s*(?:"
    r"[\*\-=—_~～·•#]{3,}"
    r"|(?:PS|ps|Ps|附言|作者有话说|求月票|求推荐|求收藏)\s*[:：].*"
    r")\s*$"
)

# 引号前表示「专有名词 / 强调 / 引用」而非对话的线索
NON_DIALOGUE_PREFIX_RE = re.compile(
    r"(?:所谓|所谓的|叫做|叫作|称为|被称为|名为|号称|俗称|简称|代号|写着|印着|刻着|标着|挂着|题着|当作|视作|犹如|仿佛|就像|如同|宛如|这种|那种|这个|那个|一个)\s*$"
)
NON_DIALOGUE_SUFFIX_RE = re.compile(
    r"^\s*(?:二字|两字|三字|四字|几个字|一词|这个词|概念|模式|计划|法则|定律|理论|体系|协议|称号|之称|之名|的称呼|的字样|字样|似的|一般|一样|般)"
)

# 成对引号匹配（中文双引号 “...” 与直角引号 「...」）
PAIRED_QUOTE_RE = re.compile(r"“([^“”]*)”|「([^「」]*)」")
OPEN_CLOSE_PAIRS = (("“", "”"), ("「", "」"))

# 句末标点判断
SENTENCE_END_RE = re.compile(r"[。！？!?…]+$")


# -----------------------------
# 编码探测与文本清洗
# -----------------------------

def read_text_auto(path: Path) -> tuple[str, str]:
    """自动探测常见中文编码读取文本，返回 (文本内容, 检测到的编码)。"""
    raw = path.read_bytes()
    for enc in ENCODINGS:
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8(replace)"


def normalize_text(text: str) -> str:
    """统一换行与基础空白，保持段落结构。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u3000", " ")
    return text


def split_paragraphs(text: str) -> list[tuple[int, int, str]]:
    """
    按非空行切分段落，过滤独立噪声行。
    返回 [(start_offset, end_offset, cleaned_para), ...]
    偏移量对应 normalize_text 后的全文坐标，便于原文映射。
    """
    paragraphs: list[tuple[int, int, str]] = []
    pos = 0
    for line in text.split("\n"):
        line_len = len(line)
        stripped = line.strip()
        if stripped and not NOISE_LINE_RE.match(stripped):
            lead_spaces = len(line) - len(line.lstrip())
            start = pos + lead_spaces
            end = start + len(stripped)
            paragraphs.append((start, end, stripped))
        pos += line_len + 1
    return paragraphs


# -----------------------------
# 引语判断与类型分类
# -----------------------------

def _is_non_dialogue_quote(quote_text: str, prefix: str, suffix: str) -> bool:
    """
    判断引号内容是否更可能是专有名词、概念强调或引用，而非人物对话。
    只看上下文形态，不做语义推断。
    """
    q = quote_text.strip()
    if not q:
        return True
    if NON_DIALOGUE_PREFIX_RE.search(prefix) or NON_DIALOGUE_SUFFIX_RE.match(suffix):
        return True

    has_end_punct = bool(SENTENCE_END_RE.search(q))
    prefix_continues = bool(prefix.strip()) and not SENTENCE_END_RE.search(prefix.strip())
    suffix_continues = bool(suffix.strip()) and not suffix.lstrip().startswith(("“", "「"))

    # 短、无句末标点、且前后文都还在继续 -> 更像强调/术语而非一句台词
    if len(q) <= 6 and not has_end_punct and prefix_continues and suffix_continues:
        return True
    return False


# 跨段引号护栏：译本常有漏闭合引号，连续承接过多会吞掉后续正文，甚至吞掉残缺的章节标题行。
CONT_RUN_LIMIT = 3
_HEADING_LIKE_RE = re.compile(
    r"^\s*(?:第[一二三四五六七八九十百零〇0-9]+[章回节部]|序章|楔子|尾声|幕间|番外|Chapter\s+\d+)"
)


def _looks_like_heading(para: str) -> bool:
    """通用「疑似标题行」判定：显式章节号，或短行且无句末标点、不以引号开头。

    后者用于接住译制文本里常见的残缺标题（如「新探案(2)爬行人2)」少一个括号），
    不写死任何书名。
    """
    text = para.strip()
    if not text:
        return False
    if _HEADING_LIKE_RE.match(text):
        return True
    if len(text) > 30 or text.startswith(("「", "“")):
        return False
    return not re.search(r"[。！？]", text)


def _classify_quote(
    quote_text: str,
    is_standalone: bool,
) -> tuple[str, float]:
    """
    只判断「是不是一句人说的话」，不判断是谁说的。
    返回 (type, type_conf)。
    """
    q = quote_text.strip()
    if is_standalone or SENTENCE_END_RE.search(q) or len(q) >= 8:
        return "dialogue", 0.90
    # 缺乏对话线索的短引语：类型交云端补标
    return "unknown", 0.40


# -----------------------------
# 章节解析
# -----------------------------

def parse_chapter(
    text: str,
    chapter_id: str = "ch01",
) -> list[dict[str, Any]]:
    """
    将一章纯文本转换为符合 v2.2/v3.0 数据契约的记录列表。

    speaker 约定：
      - narration          -> None
      - dialogue / inner   -> "unknown"（等待 attribute.py 补标）
      - unknown            -> "unknown"
    """
    norm_text = normalize_text(text)
    paragraphs = split_paragraphs(norm_text)

    records: list[dict[str, Any]] = []
    open_quote_state: tuple[str, str] | None = None
    cont_run = 0

    for p_idx, (p_start, _p_end, para) in enumerate(paragraphs, start=1):
        seg_idx = 0

        def add_record(
            rec_type: str,
            seg_text: str,
            type_conf: float,
            local_start: int,
            local_end: int,
            continuation: bool = False,
        ) -> None:
            nonlocal seg_idx
            cleaned = seg_text.strip()
            if not cleaned:
                return
            seg_idx += 1
            is_narration = rec_type == "narration"
            record = {
                "id": f"{chapter_id}-p{p_idx:04d}-s{seg_idx:02d}",
                "type": rec_type,
                "text": cleaned,
                "speaker": None if is_narration else "unknown",
                "emotion": None,
                "type_conf": round(type_conf, 2),
                "speaker_conf": None if is_narration else 0.0,
                "source": "local_rule",
                "review_status": "pending",
                "span": [p_start + local_start, p_start + local_end],
            }
            # 跨段长对话的承接段：供 render.py 判断该处用段内停顿而非换段停顿
            if continuation:
                record["continuation"] = True
            records.append(record)

        # 护栏 1：未闭合引号遇到疑似章节标题时强制闭合，避免标题被吸进对话
        if open_quote_state is not None and _looks_like_heading(para):
            print(
                f"[告警] 第 {p_idx} 段疑似章节标题，强制闭合未闭合引号：{para[:24]}",
                file=sys.stderr,
            )
            open_quote_state = None
            cont_run = 0

        # 情况 A：承接上一段未闭合的跨段长对话
        if open_quote_state is not None:
            _open_ch, close_ch = open_quote_state
            close_pos = para.find(close_ch)
            if close_pos == -1:
                cont_run += 1
                # 护栏 2：连续承接超过阈值仍未闭合，强制按旁白处理并告警
                if cont_run > CONT_RUN_LIMIT:
                    print(
                        f"[告警] 第 {p_idx} 段连续承接 {cont_run} 段仍未闭合，强制按旁白处理",
                        file=sys.stderr,
                    )
                    open_quote_state = None
                    cont_run = 0
                    add_record("narration", para, 0.95, 0, len(para))
                    continue
                body = para.lstrip("“「")
                offset_shift = len(para) - len(body)
                add_record("dialogue", body, 0.85, offset_shift, len(para), continuation=True)
                continue

            body = para[:close_pos].lstrip("“「")
            offset_shift = len(para[:close_pos]) - len(body)
            rest = para[close_pos + 1 :]
            add_record("dialogue", body, 0.90, offset_shift, close_pos, continuation=True)
            open_quote_state = None
            cont_run = 0
            if rest.strip():
                add_record("narration", rest, 0.95, close_pos + 1, len(para))
            continue

        # 情况 B：检测本段末尾存在未闭合的前引号（跨段对话起始）
        matches = list(PAIRED_QUOTE_RE.finditer(para))
        last_match_end = matches[-1].end() if matches else 0
        tail_after_matches = para[last_match_end:]

        unclosed_pos = -1
        unclosed_pair: tuple[str, str] | None = None
        for op, cl in OPEN_CLOSE_PAIRS:
            idx = tail_after_matches.find(op)
            if idx != -1 and tail_after_matches.find(cl, idx + 1) == -1:
                unclosed_pos = last_match_end + idx
                unclosed_pair = (op, cl)
                break

        if not matches and unclosed_pos == -1:
            add_record("narration", para, 0.99, 0, len(para))
            continue

        valid_matches: list[re.Match[str]] = []
        for m in matches:
            q_text = m.group(1) if m.group(1) is not None else m.group(2)
            prefix = para[: m.start()]
            suffix = para[m.end() :]
            if not _is_non_dialogue_quote(q_text, prefix, suffix):
                valid_matches.append(m)

        if not valid_matches and unclosed_pos == -1:
            add_record("narration", para, 0.95, 0, len(para))
            continue

        cursor = 0
        for m in valid_matches:
            if m.start() > cursor:
                narr_chunk = para[cursor : m.start()]
                if narr_chunk.strip():
                    add_record("narration", narr_chunk, 0.97, cursor, m.start())

            q_text = m.group(1) if m.group(1) is not None else m.group(2)
            is_standalone = m.start() == 0 and m.end() == len(para)
            rec_type, t_conf = _classify_quote(q_text, is_standalone)
            add_record(rec_type, q_text, t_conf, m.start() + 1, m.end() - 1)
            cursor = m.end()

        if unclosed_pos != -1 and unclosed_pair is not None:
            if unclosed_pos > cursor:
                narr_chunk = para[cursor:unclosed_pos]
                if narr_chunk.strip():
                    add_record("narration", narr_chunk, 0.97, cursor, unclosed_pos)
            open_body = para[unclosed_pos + 1 :]
            rec_type, t_conf = _classify_quote(open_body, is_standalone=(unclosed_pos == 0))
            add_record(rec_type, open_body, t_conf, unclosed_pos + 1, len(para))
            open_quote_state = unclosed_pair
            cont_run = 0
        elif cursor < len(para):
            tail = para[cursor:]
            if tail.strip():
                add_record("narration", tail, 0.97, cursor, len(para))

    return records


# -----------------------------
# 文件读写、人工修订保护、统计
# -----------------------------

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def is_manual(record: dict[str, Any]) -> bool:
    """已人工确认/修正的记录，任何自动流程都不得覆盖。"""
    return record.get("review_status") in ("confirmed", "corrected")


def merge_manual_revisions(
    new_records: list[dict[str, Any]],
    existing_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """
    保护已人工确认/修正的记录 (review_status in {'confirmed', 'corrected'})。
    仅当 id 与 text 同时匹配时沿用人工结果，避免错配。
    """
    protected: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in existing_records:
        if is_manual(rec):
            key = (str(rec.get("id", "")), str(rec.get("text", "")))
            protected[key] = rec

    merged: list[dict[str, Any]] = []
    preserved_count = 0
    for rec in new_records:
        key = (str(rec.get("id", "")), str(rec.get("text", "")))
        if key in protected:
            merged.append(protected[key])
            preserved_count += 1
        else:
            merged.append(rec)
    return merged, preserved_count


def compute_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """按 v2.2 验收口径分别统计覆盖率与 unknown 比例。"""
    total = len(records)
    by_type = {"narration": 0, "dialogue": 0, "inner": 0, "unknown": 0}
    speech_total = 0
    speech_known = 0
    speaker_unknown = 0

    for r in records:
        t = r.get("type", "unknown")
        by_type[t] = by_type.get(t, 0) + 1
        if t in ("dialogue", "inner"):
            speech_total += 1
            spk = r.get("speaker")
            if spk and spk != "unknown":
                speech_known += 1
            else:
                speaker_unknown += 1

    type_unknown_ratio = (by_type["unknown"] / total) if total else 0.0
    speaker_coverage = (speech_known / speech_total) if speech_total else 1.0
    speaker_unknown_ratio = (speaker_unknown / speech_total) if speech_total else 0.0

    return {
        "total_records": total,
        "by_type": by_type,
        "speech_total": speech_total,
        "speech_speaker_known": speech_known,
        "speech_speaker_unknown": speaker_unknown,
        "type_unknown_ratio": round(type_unknown_ratio, 4),
        "local_speaker_coverage": round(speaker_coverage, 4),
        "speech_speaker_unknown_ratio": round(speaker_unknown_ratio, 4),
    }


def filter_needs_review(
    records: list[dict[str, Any]],
    threshold: float = 0.7,
) -> list[dict[str, Any]]:
    """筛出需要人工复核或送云端补标的记录（跳过已 confirmed/corrected）。"""
    flagged: list[dict[str, Any]] = []
    for r in records:
        if is_manual(r):
            continue
        t = r.get("type")
        spk = r.get("speaker")
        t_conf = r.get("type_conf")
        s_conf = r.get("speaker_conf")

        if (
            t == "unknown"
            or (t in ("dialogue", "inner") and (not spk or spk == "unknown"))
            or (t_conf is not None and t_conf < threshold)
            or (s_conf is not None and s_conf < threshold)
        ):
            flagged.append(r)
    return flagged


# -----------------------------
# CLI 入口
# -----------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="novel2audiobook · 纯规则文本切分与类型标注 (v3.0)"
    )
    parser.add_argument("input", type=Path, help="输入章节 .txt 文件路径")
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("out/script.jsonl"),
        help="输出 script.jsonl 路径（默认: out/script.jsonl）",
    )
    parser.add_argument("--chapter", default="ch01", help="章节编号前缀（默认: ch01）")
    parser.add_argument(
        "--no-preserve-manual", action="store_true",
        help="不保留已有输出文件中的人工 confirmed/corrected 记录",
    )
    parser.add_argument("--review", action="store_true", help="处理完成后列出待复核/待补标行")
    parser.add_argument(
        "--threshold", type=float, default=0.7, help="低置信度复核阈值（默认: 0.7）"
    )

    args = parser.parse_args(argv)
    if not args.input.exists():
        print(f"错误：找不到输入文件 {args.input}", file=sys.stderr)
        return 1

    text, enc = read_text_auto(args.input)
    records = parse_chapter(text, chapter_id=args.chapter)

    preserved = 0
    if not args.no_preserve_manual and args.output.exists():
        existing = load_jsonl(args.output)
        records, preserved = merge_manual_revisions(records, existing)

    save_jsonl(records, args.output)
    stats = compute_stats(records)

    print(
        f"[完成] 编码={enc} -> 输出 {args.output}"
        f"（共 {stats['total_records']} 条，保留人工修订 {preserved} 条）"
    )
    print(
        f"[统计] 旁白={stats['by_type']['narration']} | "
        f"对话={stats['by_type']['dialogue']} | "
        f"独白={stats['by_type']['inner']} | "
        f"类型待定={stats['by_type']['unknown']} ({stats['type_unknown_ratio']:.1%})"
    )
    print(
        f"[归属] 说话句共 {stats['speech_total']} 条，"
        f"全部待 attribute.py 补标（本地归属 0 条，按 v3.0 设计）"
    )

    if args.review:
        flagged = filter_needs_review(records, threshold=args.threshold)
        print(f"\n[待补标队列] 共 {len(flagged)} 条（阈值 < {args.threshold}）：")
        for item in flagged:
            print(
                f"  {item['id']} | type={item['type']}({item['type_conf']}) | "
                f"speaker={item['speaker']} | {item['text']}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
