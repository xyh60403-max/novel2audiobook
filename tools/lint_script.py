"""只读标注 Lint：6 条物理规则，输出高危行号，绝不修改输入文件。

规则：
1. ADJACENT_SAME_SPEAKER：同一说话人连续 >=3 句对话，中间没有旁白/动作；
2. VOCATIVE_SELF：对话里出现“自己名字/别名 + 大人/酱/小姐…”的呼语，疑似说话人被叫成对方；
3. UNSEEN_SUPPORTING：说话人不在 cast 正名/别名表里（幽灵名/未登场配角）；
4. LONG_NO_ACTION：连续 >=5 句对话，中间没有旁白/动作，疑似盲猜簇；
5. DEGRADED_WITH_NEARBY_CUE：unknown/None 的对话，前后 2 句内出现 cast 人名/别名；
   以及 inner 且 speaker 为 None/unknown（内心独白未标人）。
6. SELF_INTRO：第一人称自报家门（我的名字叫X / 我是X / 本人X），说话人未标或标错时告警。

用法：
    python tools/lint_script.py out/arc3/out/vol3_ch01_nothink.jsonl --cast cast/vol3_hybrid.json
    python tools/lint_script.py ... --strict   # 有告警时 exit 1
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VOCATIVE_SUFFIX = re.compile(r"(大人|酱|小姐|先生|君|前辈|姐姐|哥哥|妹妹|同学|殿下|女王)")
SHORT_EXCLAMATION_MAX = 4
UNKNOWN_SPEAKERS = {"", "unknown", "none", "null"}
SKIP_STATUSES = {"confirmed", "corrected"}
SELF_INTRO_RE = re.compile(
    r"(?:我的名字叫|我叫|我是|本人(?:叫|是)?|本大爷(?:叫|是)?)\s*"
    r"([^\s，。！？、…—\"'「」『』]{1,8})"
)


@dataclass(frozen=True)
class Issue:
    rule: str
    line: int
    record_id: str
    speaker: str
    text: str
    reason: str


def _speaker(record: dict) -> str:
    return str(record.get("speaker") or "").strip()


def _is_unknown(record: dict) -> bool:
    return _speaker(record).lower() in UNKNOWN_SPEAKERS


def _type(record: dict) -> str:
    return str(record.get("type") or "")


def load_cast(path: str | Path) -> tuple[set[str], dict[str, set[str]]]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    characters = data.get("characters") or {}
    roster: set[str] = set()
    by_canon: dict[str, set[str]] = {}
    for name, meta in characters.items():
        names = {str(name).strip()}
        if isinstance(meta, dict):
            names |= {str(a).strip() for a in (meta.get("aliases") or []) if str(a).strip()}
        names.discard("")
        by_canon[str(name)] = names
        roster |= names
    return roster, by_canon


def _canonical_of(speaker: str, by_canon: dict[str, set[str]]) -> str | None:
    for canon, names in by_canon.items():
        if speaker == canon or speaker in names:
            return canon
    return None


def _issue(rule: str, line: int, record: dict, reason: str) -> Issue:
    return Issue(
        rule=rule,
        line=line,
        record_id=str(record.get("id") or ""),
        speaker=_speaker(record) or "<none>",
        text=str(record.get("text") or "")[:80],
        reason=reason,
    )


def rule_adjacent_same_speaker(records: list[dict], roster: set[str]) -> list[Issue]:
    issues: list[Issue] = []
    start = None
    run_speaker = ""
    run_len = 0
    for i, record in enumerate(records):
        if _type(record) == "dialogue" and not _is_unknown(record) and _speaker(record) in roster:
            speaker = _speaker(record)
            if start is not None and speaker == run_speaker:
                run_len += 1
            else:
                if start is not None and run_len >= 3:
                    issues.append(_issue("ADJACENT_SAME_SPEAKER", start + 1, records[start], f"{run_speaker} 连续 {run_len} 句对话"))
                start, run_speaker, run_len = i, speaker, 1
        else:
            if start is not None and run_len >= 3:
                issues.append(_issue("ADJACENT_SAME_SPEAKER", start + 1, records[start], f"{run_speaker} 连续 {run_len} 句对话"))
            start, run_speaker, run_len = None, "", 0
    if start is not None and run_len >= 3:
        issues.append(_issue("ADJACENT_SAME_SPEAKER", start + 1, records[start], f"{run_speaker} 连续 {run_len} 句对话"))
    return issues


def rule_vocative_self(records: list[dict], by_canon: dict[str, set[str]]) -> list[Issue]:
    issues: list[Issue] = []
    for i, record in enumerate(records):
        if _type(record) != "dialogue" or _is_unknown(record):
            continue
        speaker = _speaker(record)
        canon = _canonical_of(speaker, by_canon)
        if not canon:
            continue
        text = str(record.get("text") or "")
        for name in by_canon.get(canon, set()):
            if len(name) < 2:
                continue
            if re.search(re.escape(name) + VOCATIVE_SUFFIX.pattern, text):
                issues.append(_issue("VOCATIVE_SELF", i + 1, record, f"说话人 {speaker} 的称呼 {name}+敬称 出现在自己台词里"))
                break
    return issues


def rule_unseen_supporting(records: list[dict], roster: set[str]) -> list[Issue]:
    issues: list[Issue] = []
    for i, record in enumerate(records):
        if _type(record) != "dialogue" or _is_unknown(record):
            continue
        if _speaker(record) not in roster:
            issues.append(_issue("UNSEEN_SUPPORTING", i + 1, record, f"说话人 {_speaker(record)} 不在 cast 正名/别名"))
    return issues


def rule_long_no_action(records: list[dict]) -> list[Issue]:
    issues: list[Issue] = []
    start = None
    run = 0
    for i, record in enumerate(records):
        if _type(record) == "dialogue":
            if start is None:
                start, run = i, 1
            else:
                run += 1
        else:
            if start is not None and run >= 5:
                issues.append(_issue("LONG_NO_ACTION", start + 1, records[start], f"连续 {run} 句对话无旁白/动作"))
            start, run = None, 0
    if start is not None and run >= 5:
        issues.append(_issue("LONG_NO_ACTION", start + 1, records[start], f"连续 {run} 句对话无旁白/动作"))
    return issues


def rule_degraded_nearby_cue(records: list[dict], roster: set[str]) -> list[Issue]:
    issues: list[Issue] = []
    names = {n for n in roster if len(n) >= 2}
    for i, record in enumerate(records):
        if not _is_unknown(record):
            continue
        kind = _type(record)
        if kind == "inner":
            issues.append(_issue("DEGRADED_WITH_NEARBY_CUE", i + 1, record, "inner 未标说话人"))
            continue
        if kind != "dialogue":
            continue
        text = str(record.get("text") or "").strip()
        if len(text) <= SHORT_EXCLAMATION_MAX:
            continue  # 咦？/啊！/懂，了。 这类短感叹放过
        context = " ".join(
            str(records[j].get("text") or "")
            for j in range(max(0, i - 2), min(len(records), i + 3))
        )
        matched = sorted({name for name in names if name in context})
        if matched:
            issues.append(
                _issue("DEGRADED_WITH_NEARBY_CUE", i + 1, record, "unknown 附近有 cast 线索：" + "、".join(matched[:3]))
            )
    return issues


def rule_self_intro(records: list[dict], roster: set[str], by_canon: dict[str, set[str]]) -> list[Issue]:
    """第一人称自报家门（我的名字叫X / 我是X），说话人未标或标错时告警。"""
    issues: list[Issue] = []
    for i, record in enumerate(records):
        if _type(record) != "dialogue":
            continue
        text = str(record.get("text") or "")
        speaker = _speaker(record)
        for match in SELF_INTRO_RE.finditer(text):
            raw = match.group(1).strip("，。！？、…—\"'「」『』")
            if len(raw) < 2:
                continue
            canon = _canonical_of(raw, by_canon)
            if not canon:
                continue
            names = by_canon.get(canon, set())
            if speaker and (speaker == canon or speaker in names):
                continue  # 已经标对，不告警
            issues.append(
                _issue("SELF_INTRO", i + 1, record, f"自报家门 {raw}；当前说话人={speaker or '<none>'}，建议确认")
            )
            break
    return issues


def lint_records(records: list[dict], roster: set[str], by_canon: dict[str, set[str]]) -> list[Issue]:
    issues: list[Issue] = []
    issues.extend(rule_adjacent_same_speaker(records, roster))
    issues.extend(rule_vocative_self(records, by_canon))
    issues.extend(rule_unseen_supporting(records, roster))
    issues.extend(rule_long_no_action(records))
    issues.extend(rule_degraded_nearby_cue(records, roster))
    issues.extend(rule_self_intro(records, roster, by_canon))
    # 同一行同一规则只留一条
    seen: set[tuple[str, int]] = set()
    unique: list[Issue] = []
    for issue in issues:
        key = (issue.rule, issue.line)
        if key not in seen:
            seen.add(key)
            unique.append(issue)
    # 已人工确认/修正的行不再重复告警（只跳过告警，不改数据）
    skip_lines = {
        i + 1
        for i, record in enumerate(records)
        if str(record.get("review_status") or "").strip().lower() in SKIP_STATUSES
    }
    return sorted(
        (issue for issue in unique if issue.line not in skip_lines),
        key=lambda x: (x.line, x.rule),
    )


def lint_file(script_path: str | Path, cast_path: str | Path) -> list[Issue]:
    records = [
        json.loads(line)
        for line in Path(script_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    roster, by_canon = load_cast(cast_path)
    return lint_records(records, roster, by_canon)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="只读标注 Lint（5 条规则，不改文件）")
    parser.add_argument("script", help="script.jsonl 或 *_ds.jsonl")
    parser.add_argument("--cast", required=True, help="cast JSON")
    parser.add_argument("--strict", action="store_true", help="有告警时 exit 1")
    args = parser.parse_args(argv)

    issues = lint_file(args.script, args.cast)
    print(f"[LINT] {args.script}  cast={args.cast}  高危 {len(issues)} 条")
    for n, issue in enumerate(issues, 1):
        print(
            f"[{n:02d}] line={issue.line} rule={issue.rule} id={issue.record_id} "
            f"speaker={issue.speaker} | {issue.reason} | {issue.text}"
        )
    counts: dict[str, int] = {}
    for issue in issues:
        counts[issue.rule] = counts.get(issue.rule, 0) + 1
    print("规则计数：" + ("、".join(f"{k}={v}" for k, v in sorted(counts.items())) or "无"))
    return 1 if args.strict and issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
