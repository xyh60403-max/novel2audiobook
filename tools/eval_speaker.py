#!/usr/bin/env python3
"""说话人归属评测：抽样建表 + 计算四项指标。

用法（在 VPrj 根目录）：

    # 1. 从一节 script.jsonl 抽 40 句对话，生成待人工确认的评测表
    python tools/eval_speaker.py build out/v01_第三章_v4.jsonl -n 40 -o eval/ch03.cases.jsonl

    # 2. 人工把每行 human 改成正确答案后（对的不动，只改错的），计算指标
    python tools/eval_speaker.py score eval/ch03.cases.jsonl

评测集是独立文件，不改动 pipeline 的 JSONL 数据契约。
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
UNKNOWN = ("", None, "unknown")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def save_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_cases(
    records: list[dict[str, Any]],
    n: int = 40,
    seed: str = "eval",
    context: int = 2,
) -> list[dict[str, Any]]:
    """抽 n 句对话，带上前后文与模型判断，human 留空等着人工填。"""
    dialogues = [
        (i, r) for i, r in enumerate(records) if r.get("type") in ("dialogue", "inner")
    ]
    rng = random.Random(seed)
    picked = rng.sample(dialogues, min(n, len(dialogues)))
    picked.sort(key=lambda pair: pair[0])

    cases: list[dict[str, Any]] = []
    for idx, rec in picked:
        before = "\n".join(
            str(records[j].get("text") or "") for j in range(max(0, idx - context), idx)
        )
        after = "\n".join(
            str(records[j].get("text") or "")
            for j in range(idx + 1, min(len(records), idx + 1 + context))
        )
        cases.append(
            {
                "id": rec.get("id"),
                "type": rec.get("type"),
                "text": rec.get("text"),
                "before": before,
                "after": after,
                "predicted": rec.get("speaker"),
                "evidence": rec.get("evidence") or rec.get("type"),
                "needs_review": bool(rec.get("needs_review")),
                "human": None,
                "note": "",
            }
        )
    return cases


def _is_known(value: Any) -> bool:
    return isinstance(value, str) and value.strip() not in UNKNOWN


def wilson_lower(k: int, n: int, z: float = 1.96) -> float:
    """二项比例的 Wilson 置信下限（保守口径用）。"""
    if n <= 0:
        return 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return round(max(0.0, (centre - margin) / denom), 4)


def canonical_map_from_cast(path: Path | None) -> dict[str, str]:
    """从 cast.json 读「别名 → 正式名」，避免「昴 / 菜月昴」被算成两个人。"""
    if path is None or not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, OSError):
        return {}
    mapping: dict[str, str] = {}
    chars = data.get("characters") if isinstance(data, dict) else None
    if isinstance(chars, dict):
        for name, meta in chars.items():
            if not isinstance(meta, dict):
                continue
            for alias in meta.get("aliases") or []:
                if isinstance(alias, str) and alias.strip():
                    mapping[alias.strip()] = str(name).strip()
    return mapping


def canon(value: Any, mapping: dict[str, str]) -> Any:
    if not isinstance(value, str):
        return value
    name = value.strip()
    return mapping.get(name, name)


def apply_run(cases: list[dict[str, Any]], run_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """用一次新运行的预测覆盖评测集里的 predicted，human 保持不变。"""
    by_id = {r.get("id"): r for r in run_records}
    out: list[dict[str, Any]] = []
    for case in cases:
        rec = by_id.get(case.get("id"))
        out.append({**case, "predicted": (rec or {}).get("speaker")})
    return out


def score(
    cases: list[dict[str, Any]],
    blank_means_agree: bool = False,
    canonical: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    四项指标 + 分子分母。两个口径分开算，避免「覆盖率」被标注数量污染：

      - 覆盖率 / unknown 比例：分母 = 全部样本（不需要人工标注就能算）
      - 准确率 / 错归属率：分母 = 「模型给了名字」里已经有人工答案的那些

    blank_means_agree=True 是省事口径：human 留空表示「同意模型判断」，
    只需要把判错的填上；模型判 unknown 的行留空只影响准确率分母，不影响覆盖率。
    """
    total_cases = len(cases)
    cmap = canonical or {}
    # 只对「模型」与「人工」两侧做同一套归一化：昴 / 菜月昴 视为同一人
    norm_cases = [
        {**c, "predicted": canon(c.get("predicted"), cmap), "human": canon(c.get("human"), cmap)}
        for c in cases
    ]
    cases = norm_cases
    predicted_known_all = [c for c in cases if _is_known(c.get("predicted"))]

    answered: list[dict[str, Any]] = []
    for case in predicted_known_all:
        human = case.get("human")
        if _is_known(human):
            answered.append(case)
        elif blank_means_agree:
            answered.append({**case, "human": case.get("predicted")})

    correct = [
        c for c in answered
        if str(c.get("predicted")).strip() == str(c.get("human")).strip()
    ]
    wrong = len(answered) - len(correct)

    def ratio(num: int, den: int) -> float:
        return round(num / den, 4) if den else 0.0

    return {
        "labeled": len(answered),
        "coverage": ratio(len(predicted_known_all), total_cases),
        "accuracy": ratio(len(correct), len(answered)),
        "error_rate": ratio(wrong, len(answered)),
        "unknown_ratio": ratio(total_cases - len(predicted_known_all), total_cases),
        "counts": {
            "predicted_known": len(predicted_known_all),
            "answered": len(answered),
            "correct": len(correct),
            "wrong": wrong,
            "unknown": total_cases - len(predicted_known_all),
            "total": total_cases,
        },
        "wrong_ids": [
            c.get("id") for c in answered
            if str(c.get("predicted")).strip() != str(c.get("human")).strip()
        ],
        "unlabeled": len(predicted_known_all) - len(answered),
        "accuracy_lower": wilson_lower(len(correct), len(answered)),
        "coverage_lower": wilson_lower(len(predicted_known_all), total_cases),
    }


def format_report(result: dict[str, Any], path: Path) -> str:
    c = result["counts"]
    lines = [
        f"评测集：{path}",
        f"样本：{c['total']} 条"
        + (f"（其中 {result['unlabeled']} 条模型给了名字但还没有人工答案）" if result["unlabeled"] else ""),
        "",
        f"自动判定覆盖率  {result['coverage']:.1%}   ({c['predicted_known']}/{c['total']})",
        f"unknown 比例    {result['unknown_ratio']:.1%}   ({c['unknown']}/{c['total']})",
        "",
        f"自动归属准确率  {result['accuracy']:.1%}   ({c['correct']}/{c['answered']}，分母=已有人工答案的自动判定)",
        f"  └ 95% 置信下限 {result['accuracy_lower']:.1%}（样本小时以这个为准）",
        f"错误归属率      {result['error_rate']:.1%}   ({c['wrong']}/{c['answered']}，同上)",
    ]
    if result["wrong_ids"]:
        lines.extend(["", "判错的句子：" + "、".join(str(i) for i in result["wrong_ids"][:20])])
    return "\n".join(lines)


def render_markdown(cases: list[dict[str, Any]], title: str) -> str:
    """把评测表渲染成给人看的 Markdown（含前后文，便于判断）。"""
    lines = [
        f"# {title}",
        "",
        f"共 {len(cases)} 条。**只看「模型判」列，判错的在「正确答案」列写上角色名；判对的留空。**",
        "",
        "| # | id | 上文 | 本句 | 下文 | 模型判 | 证据 | 待复核 | 正确答案 |",
        "| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- |",
    ]
    for i, case in enumerate(cases, start=1):
        cell = lambda s: str(s or "").replace("|", "丨").replace("\n", " ⏎ ")
        lines.append(
            "| {n} | `{id}` | {b} | **{t}** | {a} | {p} | {e} | {r} | |".format(
                n=i,
                id=case.get("id"),
                b=cell(case.get("before")),
                t=cell(case.get("text")),
                a=cell(case.get("after")),
                p=cell(case.get("predicted")),
                e=cell(case.get("evidence")),
                r="✓" if case.get("needs_review") else "",
            )
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="说话人归属评测：建表 / 打分")
    sub = parser.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="从 script.jsonl 抽样本生成评测表")
    b.add_argument("script", type=Path)
    b.add_argument("-o", "--output", type=Path, default=Path("eval/cases.jsonl"))
    b.add_argument("-n", type=int, default=40, help="抽样条数（默认 40）")
    b.add_argument("--seed", default="eval", help="随机种子，保证可复现")
    b.add_argument("--context", type=int, default=2, help="前后各带几句上下文")
    b.add_argument("--md", type=Path, default=None, help="另外输出一份给人看的 Markdown 表")

    s = sub.add_parser("score", help="计算覆盖率/准确率/错归属率")
    s.add_argument("cases", type=Path)
    s.add_argument(
        "--blank-means-agree", action="store_true",
        help="省事口径：human 留空=同意模型判断，只需要把判错的填上",
    )

    c = sub.add_parser("compare", help="用固定评测集评判一次新运行的结果")
    c.add_argument("cases", type=Path, help="已人工标注的评测集")
    c.add_argument("run", type=Path, help="新产生的 script.jsonl")
    c.add_argument("--cast", type=Path, default=None, help="cast.json，用于把别名并成同一角色")
    c.add_argument(
        "--blank-means-agree", action="store_true",
        help="省事口径：human 留空=同意该次运行的判断",
    )

    args = parser.parse_args(argv)

    if args.cmd == "build":
        if not args.script.exists():
            print(f"错误：找不到 {args.script}")
            return 1
        cases = build_cases(
            load_jsonl(args.script), n=args.n, seed=args.seed, context=args.context
        )
        save_jsonl(cases, args.output)
        if args.md:
            args.md.parent.mkdir(parents=True, exist_ok=True)
            args.md.write_text(
                render_markdown(cases, f"说话人归属评测 · {args.script.stem}"),
                encoding="utf-8",
            )
            print(f"[完成] 表格 -> {args.md}")
        print(f"[完成] {len(cases)} 条 -> {args.output}")
        print("下一步：把判错的行的 human 改成正确角色名；判对的留空即可（用 --blank-means-agree 计分）")
        return 0

    if not args.cases.exists():
        print(f"错误：找不到 {args.cases}")
        return 1
    cases = load_jsonl(args.cases)
    if args.cmd == "compare":
        if not args.run.exists():
            print(f"错误：找不到 {args.run}")
            return 1
        cases = apply_run(cases, load_jsonl(args.run))
        result = score(
            cases,
            blank_means_agree=args.blank_means_agree,
            canonical=canonical_map_from_cast(args.cast),
        )
        print(format_report(result, args.run))
        return 0
    result = score(cases, blank_means_agree=args.blank_means_agree)
    print(format_report(result, args.cases))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
