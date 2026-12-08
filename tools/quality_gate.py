"""85% 覆盖率门槛：单章对话数 <20 时走小样本例外，不亮红灯。

规则：
- 对话数 >= 20：降级数 > max_degraded（默认 30）→ FORCE_LISTEN（不强制重跑，但必须抽听）；
  coverage < threshold → RED；否则 OK。
- 对话数 < 20：SMALL_SAMPLE（不看百分比，改人工文本核对降级句）。

用法：
    python tools/quality_gate.py out/arc3/out/vol3_rest1_ds.jsonl
    python tools/quality_gate.py ... --threshold 85 --min-dialogue 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_THRESHOLD = 85.0
DEFAULT_MIN_DIALOGUE = 20
DEFAULT_MAX_DEGRADED = 30


def compute(records: list[dict]) -> tuple[int, int, float]:
    dialogue = [r for r in records if r.get("type") == "dialogue"]
    unknown = [
        r
        for r in dialogue
        if str(r.get("speaker") or "").strip().lower() in ("", "unknown", "none", "null")
    ]
    coverage = 100.0 * (1 - len(unknown) / len(dialogue)) if dialogue else 100.0
    return len(dialogue), len(unknown), coverage


def verdict(
    dialogue_count: int,
    coverage: float,
    *,
    degraded: int = 0,
    threshold: float = DEFAULT_THRESHOLD,
    min_dialogue: int = DEFAULT_MIN_DIALOGUE,
    max_degraded: int = DEFAULT_MAX_DEGRADED,
) -> str:
    if dialogue_count < min_dialogue:
        return "SMALL_SAMPLE"
    if degraded > max_degraded:
        return "FORCE_LISTEN"
    return "OK" if coverage >= threshold else "RED"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="85% 覆盖率门槛（含小样本例外）")
    parser.add_argument("ds_jsonl", help="*_ds.jsonl")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--min-dialogue", type=int, default=DEFAULT_MIN_DIALOGUE)
    parser.add_argument("--max-degraded", type=int, default=DEFAULT_MAX_DEGRADED)
    args = parser.parse_args(argv)

    path = Path(args.ds_jsonl)
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    n, unknown, coverage = compute(records)
    status = verdict(
        n, coverage, degraded=unknown,
        threshold=args.threshold, min_dialogue=args.min_dialogue,
        max_degraded=args.max_degraded,
    )
    print(
        f"[{status}] {path}  对话={n} 降级={unknown} 覆盖={coverage:.1f}% "
        f"（threshold={args.threshold:g}%, min_dialogue={args.min_dialogue}, max_degraded={args.max_degraded}）"
    )
    if status == "SMALL_SAMPLE":
        print("  小样本：跳过 85% 百分比判断，改为人工核对降级句原文/上下文。")
    elif status == "FORCE_LISTEN":
        print(f"  强制抽听：绝对降级数 {unknown} > {args.max_degraded}；不强制重跑，但必须听。")
    elif status == "RED":
        print("  红灯：建议抽听降级最密集段，必要时 --thinking 重跑。")
    return 1 if status == "RED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
