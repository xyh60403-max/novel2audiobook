"""新书抽样：一键跑 N 个窗口，出「覆盖率 + 证据构成 + 异常名」报告。

用途：接到一本新书时，10 分钟判断它能不能做（而不是只看开头一章）。

用法：
    python tools/run_with_key.py -- python tools/sample_coverage.py --book "book/我的青春恋爱物语果然有问题" --pattern "*.epub" --windows 5
    python tools/sample_coverage.py --book book/xxx --pattern "*.txt" --windows 4 --dry

流程：合并文本 → 等距取 N 个 3000 字窗口 → build_cast 一次 → 每个窗口 script+attribute
→ 统计覆盖率 / evidence 构成 / cast 外名字 / 失败批次。
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    return (proc.stdout or "") + (proc.stderr or "")


def load_text(book: Path, pattern: str) -> str:
    files = sorted(book.glob(pattern)) if book.is_dir() else [book]
    if not files:
        raise SystemExit(f"没有匹配的文件：{book}/{pattern}")
    parts = []
    for f in files:
        if f.suffix.lower() == ".epub":
            sys.path.insert(0, str(ROOT / "tools"))
            from epub2txt import extract  # noqa: E402

            text, _skipped = extract(f)
            parts.append(text)
        else:
            parts.append(f.read_text(encoding="utf-8", errors="replace"))
    return "\n\n".join(parts)


def windows_of(text: str, n: int, size: int) -> list[str]:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    total = sum(len(l) for l in lines)
    out: list[str] = []
    for i in range(n):
        frac = (i + 0.5) / n
        target = int(total * frac)
        acc, pos, started = [], 0, False
        for l in lines:
            if not started and pos + len(l) < target:
                pos += len(l)
                continue
            started = True
            acc.append(l)
            pos += len(l)
            if pos >= target + size:
                break
        out.append("\n".join(acc))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="新书多窗口覆盖率抽样")
    ap.add_argument("--book", required=True, type=Path)
    ap.add_argument("--pattern", default="*.txt")
    ap.add_argument("--windows", type=int, default=5)
    ap.add_argument("--chars", type=int, default=3000)
    ap.add_argument("--cast", type=Path, default=None, help="已有的 cast；缺省用 build_cast 现建")
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "_tmp_tests" / "sample")
    ap.add_argument("--tag", default="", help="输出文件前缀，默认用书名")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args(argv)

    tag = args.tag or args.book.name
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    text = load_text(args.book, args.pattern)
    wins = windows_of(text, args.windows, args.chars)
    cast = args.cast
    if cast is None:
        combined = out / f"{tag}_all.txt"
        combined.write_text("\n\n".join(wins), encoding="utf-8")
        cast = out / f"{tag}_cast.json"
        if not args.dry:
            out_txt = run([PY, "tools/build_cast.py", "--dir", str(out), "--pattern",
                           f"{tag}_all.txt", "--limit", "1", "-o", str(cast)])
            m = re.search(r"角色 (\d+) 个", out_txt)
            print(f"[cast] {m.group(1) if m else '?'} 角色 -> {cast}", flush=True)
    if args.dry:
        print(f"[dry] {len(wins)} 个窗口，cast={cast}，文本 {len(text)} 字")
        return 0

    rows = []
    for i, wtext in enumerate(wins, 1):
        txt = out / f"{tag}_w{i}.txt"
        txt.write_text(wtext, encoding="utf-8")
        sj = out / f"{tag}_w{i}.jsonl"
        ds = out / f"{tag}_w{i}_ds.jsonl"
        run([PY, "script.py", str(txt), "-o", str(sj), "--chapter", f"{tag}_w{i}"])
        out_txt = run([PY, "attribute.py", str(sj), "-o", str(ds), "--cast", str(cast),
                       "--narration-hint", "--build-aliases", "--aliases",
                       str(out / f"{tag}_w{i}.aliases.json")])
        m = re.search(r"说话人已知比例 = ([\d.]+)%", out_txt)
        recs = [json.loads(l) for l in ds.read_text(encoding="utf-8").splitlines() if l.strip()] if ds.exists() else []
        speech = [r for r in recs if r.get("type") in ("dialogue", "inner")]
        known = [r for r in speech if (r.get("speaker") or "unknown") not in ("unknown", "")]
        ev = Counter(r.get("evidence") or "none" for r in known)
        rows.append({
            "window": i,
            "speech": len(speech),
            "coverage": float(m.group(1)) if m else None,
            "label": ev.get("label", 0),
            "action": ev.get("action", 0),
            "pronoun": ev.get("pronoun", 0),
            "vocative": ev.get("vocative", 0),
        })
        print(f"  w{i}: 对白 {len(speech):3d} 覆盖 {rows[-1]['coverage']}% "
              f"label {ev.get('label',0)} action {ev.get('action',0)}", flush=True)

    covs = [r["coverage"] for r in rows if r["coverage"] is not None]
    print(f"\n=== {tag}: 均值 {sum(covs)/len(covs):.1f}%（{len(covs)} 窗口，"
          f"最低 {min(covs):.1f}%，最高 {max(covs):.1f}%）===")
    (out / f"{tag}_report.json").write_text(
        json.dumps({"tag": tag, "rows": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
