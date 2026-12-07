"""只读时间轴索引：把 render 的 `.timeline.json` 变成可查句表 + 漏标热区。

用法：
    python tools/timeline_index.py out/x.wav.timeline.json --at 35:00
    python tools/timeline_index.py out/x.wav.timeline.json -o out/x.index.md

约定：
- 不改 script.jsonl / cast / 渲染产物，只读；
- “漏标热区”= 连续 >= N 个 dialogue/inner 单元的 speaker 为空/unknown；
- --at 支持 mm:ss 或秒，打印该时间前后各 5 个单元。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_tc(text: str) -> float:
    text = text.strip()
    if ":" in text:
        m, s = text.split(":", 1)
        return int(m) * 60 + float(s)
    return float(text)


def fmt(t: float) -> str:
    t = int(round(t))
    return f"{t // 60:02d}:{t % 60:02d}"


def unit_text(u: dict) -> str:
    return str(u.get("text") or "").replace("\n", " ")


def is_unknown(u: dict) -> bool:
    spk = u.get("speaker")
    return not (isinstance(spk, str) and spk.strip() not in ("", "unknown"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("timeline", type=Path)
    ap.add_argument("--at", default=None, help="mm:ss 或秒；打印附近句表")
    ap.add_argument("--run", type=int, default=3, help="连续多少句 unknown 算热区")
    ap.add_argument("-o", "--out", type=Path, default=None)
    args = ap.parse_args(argv)

    entries = json.loads(args.timeline.read_text(encoding="utf-8"))
    lines: list[str] = []

    if args.at is not None:
        t = parse_tc(args.at)
        near = [i for i, u in enumerate(entries) if float(u["end"]) >= t - 8 and float(u["start"]) <= t + 8]
        if near:
            lo, hi = max(0, near[0] - 3), min(len(entries), near[-1] + 4)
        else:
            lo = hi = 0
        lines.append(f"## 时间点 {fmt(t)} 附近（{lo}–{hi}）")
        lines.append("")
        lines.append("| # | 起 | 止 | 说话人 | 类型 | 文本 |")
        lines.append("| ---: | ---: | ---: | :--- | :--- | :--- |")
        for i in range(lo, hi):
            u = entries[i]
            lines.append(
                f"| {i} | {fmt(float(u['start']))} | {fmt(float(u['end']))} | "
                f"{u.get('speaker') or '—'} | {u.get('type') or '—'} | {unit_text(u)[:70]} |"
            )
        print("\n".join(lines))
        if args.out:
            args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return 0

    hotspots: list[tuple[float, float, int]] = []
    run_start = None
    for i, u in enumerate(entries + [{"speaker": "END", "start": 0, "end": 0}]):
        bad = is_unknown(u) and (u.get("type") in ("dialogue", "inner"))
        if bad and run_start is None:
            run_start = i
        if not bad and run_start is not None:
            n = i - run_start
            if n >= args.run:
                hotspots.append((float(entries[run_start]["start"]), float(entries[i - 1]["end"]), n))
            run_start = None

    lines += [f"# {args.timeline.name} · 句表", ""]
    lines += ["| # | 起 | 止 | 说话人 | 后端 | 类型 | 文本 |", "| ---: | ---: | ---: | :--- | :--- | :--- | :--- |"]
    for i, u in enumerate(entries):
        lines.append(
            f"| {i} | {fmt(float(u['start']))} | {fmt(float(u['end']))} | {u.get('speaker') or '—'} | "
            f"{u.get('backend') or '—'} | {u.get('type') or '—'} | {unit_text(u)[:70]} |"
        )
    lines += ["", f"## 漏标热区（连续 ≥{args.run} 句 unknown）", ""]
    if hotspots:
        for start, end, n in hotspots:
            lines.append(f"- {fmt(start)}–{fmt(end)}：{n} 句")
    else:
        lines.append("- 无")
    text = "\n".join(lines) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"[索引] {args.out}  热区 {len(hotspots)} 段")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
