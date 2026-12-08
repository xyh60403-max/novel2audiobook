"""单句/单 unit 重跑正式 CLI（非破坏性默认，可选原地写回）。

流程：
1. 读取章节 `.timeline.json` 与源 WAV；
2. 只重渲目标 unit（可选替换文本）；
3. 8ms 淡入/淡出接缝，按原切片 RMS 对齐；
4. 替换 WAV 切片，后续 unit 的 start/end 按 Δt 顺移；
5. 默认输出 `*_patched.wav` / `*_patched.timeline.json`；`--in-place` 先备份再写回。

多 unit 一律按 unit 号从后往前处理，避免前面的 Δt 让后面的索引错位。

DSH 沙箱备注：`--m4b` 的 make_m4b 子进程在 DSH workspace-write 下可能因
tempfile DACL 失败；本机 PowerShell 正常。沙箱内可用
`out/_tmp_tests/_m4b_run.py` 验证同一组参数。
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import render  # noqa: E402
from tts import create_backend  # noqa: E402


def parse_units(spec: str) -> list[int]:
    """解析 `82,83,90-92`，去重后从大到小返回。"""
    units: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo <= 0 or hi < lo:
                raise ValueError(f"非法 unit 范围: {part}")
            units.update(range(lo, hi + 1))
        else:
            value = int(part)
            if value <= 0:
                raise ValueError(f"unit 必须 >=1: {part}")
            units.add(value)
    if not units:
        raise ValueError("没有选择任何 unit")
    return sorted(units, reverse=True)


def _fade_in(buf: array, n: int) -> None:
    n = min(n, len(buf))
    denom = max(1, n - 1)
    for i in range(n):
        buf[i] = int(buf[i] * (i / denom))


def _fade_out(buf: array, n: int) -> None:
    n = min(n, len(buf))
    denom = max(1, n - 1)
    total = len(buf)
    for i in range(n):
        idx = total - n + i
        buf[idx] = int(buf[idx] * ((n - 1 - i) / denom))


def _rms(buf: array) -> float:
    if not buf:
        return 0.0
    return math.sqrt(sum(x * x for x in buf) / len(buf))


def splice_unit(
    source: array,
    timeline: list[dict],
    unit: int,
    new_samples: array,
    *,
    sample_rate: int = render.TARGET_SAMPLE_RATE,
    fade_ms: float = 8.0,
) -> tuple[array, list[dict], float]:
    """返回 (patched_samples, patched_timeline, delta_sec)；不修改入参。"""
    if unit < 1 or unit > len(timeline):
        raise ValueError(f"unit 越界: {unit} / {len(timeline)}")
    idx = unit - 1
    target = timeline[idx]
    start_i = max(0, int(round(float(target["start"]) * sample_rate)))
    end_i = min(len(source), int(round(float(target["end"]) * sample_rate)))
    if end_i <= start_i:
        raise ValueError("目标 unit 的 start/end 无效")

    old = array("h", source[start_i:end_i])
    new = array("h", new_samples)
    fade_n = max(1, int(round(fade_ms * sample_rate / 1000)))

    old_rms, new_rms = _rms(old), _rms(new)
    if old_rms > 1.0 and new_rms > 1.0:
        scale = min(4.0, max(0.25, old_rms / new_rms))
        for i, value in enumerate(new):
            new[i] = max(-32768, min(32767, int(value * scale)))

    _fade_in(new, fade_n)
    _fade_out(new, fade_n)

    prefix = array("h", source[:start_i])
    suffix = array("h", source[end_i:])
    if prefix:
        _fade_out(prefix, fade_n)
    if suffix:
        _fade_in(suffix, fade_n)

    patched = array("h")
    patched.extend(prefix)
    patched.extend(new)
    patched.extend(suffix)

    old_sec = (end_i - start_i) / sample_rate
    new_sec = len(new) / sample_rate
    delta = new_sec - old_sec

    patched_tl = [dict(row) for row in timeline]
    patched_tl[idx]["end"] = round(float(target["start"]) + new_sec, 3)
    for row in patched_tl[idx + 1:]:
        row["start"] = round(float(row["start"]) + delta, 3)
        row["end"] = round(float(row["end"]) + delta, 3)
    return patched, patched_tl, delta


def _make_unit_record(timeline: dict, text: str | None, script_rec: dict | None) -> dict:
    ids = timeline.get("ids") or ([timeline["id"]] if timeline.get("id") else [])
    rec = {
        "id": ids[0] if ids else f"unit-{timeline['unit']}",
        "type": timeline.get("type") or "dialogue",
        "speaker": timeline.get("speaker"),
        "text": text or timeline.get("text") or "",
    }
    if script_rec:
        rec["emotion"] = script_rec.get("emotion")
        if not text:
            rec["text"] = script_rec.get("text") or rec["text"]
    return rec


def _render_unit(
    record: dict,
    cast: render.CastConfig,
    backend,
    cache_dir: Path,
    tmp_dir: Path,
    unit: int,
) -> array:
    unit_wav = tmp_dir / f"unit_{unit}.wav"
    render.render_records(
        [record],
        cast,
        backend,
        cache_dir=cache_dir,
        output_path=unit_wav,
        lead_in_sec=0.0,
        tail_out_sec=0.0,
    )
    return render.read_wav_samples(unit_wav)


def _load_script_index(path: Path | None) -> dict[str, dict]:
    if not path or not path.exists():
        return {}
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("id"):
                out[str(rec["id"])] = rec
    return out


def _repack_m4b(m4b: Path, manifest: Path) -> None:
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    chapters = data.get("chapters") or []
    if not chapters:
        raise ValueError("m4b manifest 缺少 chapters")
    inputs = [str((manifest.parent / ch["wav"]) if not Path(ch["wav"]).is_absolute() else ch["wav"]) for ch in chapters]
    titles = [str(ch.get("title") or Path(ch["wav"]).stem) for ch in chapters]
    cmd = [
        sys.executable,
        str(ROOT / "tools" / "make_m4b.py"),
        *inputs,
        "-o", str(m4b),
        "--title", str(data.get("title") or "audiobook"),
        "--titles", ",".join(titles),
    ]
    if data.get("artist"):
        cmd += ["--artist", str(data["artist"])]
    subprocess.run(cmd, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="单 unit 重跑（正式 CLI）")
    parser.add_argument("--timeline", type=Path, required=True)
    parser.add_argument("--units", required=True, help="逗号分隔，如 82,83,90-92")
    parser.add_argument("--cast", type=Path, required=True)
    parser.add_argument("--backend", default="edge")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache" / "edge_prod3")
    parser.add_argument("--script", type=Path, default=None, help="可选：用原始 text/emotion")
    parser.add_argument("--text", default=None, help="替换文本（仅单 unit）")
    parser.add_argument("--text-map", type=Path, default=None, help='JSON {"83":"新文本"}')
    parser.add_argument("--fade-ms", type=float, default=8.0)
    parser.add_argument("--out-prefix", type=Path, default=None)
    parser.add_argument("--in-place", action="store_true", help="先备份再写回源 WAV/timeline")
    parser.add_argument("--m4b", type=Path, default=None, help="可选：重封 m4b 输出路径（需 --in-place）")
    parser.add_argument("--m4b-manifest", type=Path, default=None, help="卷级 manifest JSON")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    units = parse_units(args.units)
    if args.text and len(units) > 1:
        parser.error("--text 只能配单个 unit；多 unit 用 --text-map")
    text_map: dict[str, str] = {}
    if args.text_map:
        text_map = {str(k): str(v) for k, v in json.loads(args.text_map.read_text(encoding="utf-8-sig")).items()}
    if args.m4b and not args.in_place:
        parser.error("--m4b 需要 --in-place（先写回章节 WAV 再重封）")
    if args.m4b and not args.m4b_manifest:
        parser.error("--m4b 需要 --m4b-manifest")
    if args.in_place and args.out_prefix:
        parser.error("--in-place 与 --out-prefix 不能同时使用")

    timeline = json.loads(args.timeline.read_text(encoding="utf-8"))
    bad = [u for u in units if u > len(timeline)]
    if bad:
        parser.error(f"unit 越界: {bad}（共 {len(timeline)} 个 unit）")

    source_path = args.timeline.with_name(args.timeline.name.removesuffix(".timeline.json"))
    if not source_path.exists():
        parser.error(f"找不到源 WAV: {source_path}")
    source = render.read_wav_samples(source_path)
    script_index = _load_script_index(args.script)
    cast = render.CastConfig.load(args.cast)
    backend = create_backend(args.backend)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = ROOT / "out" / "_patched" / "_tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    current = source
    current_tl = timeline
    for unit in units:
        target = current_tl[unit - 1]
        text = text_map.get(str(unit)) or (args.text if len(units) == 1 else None)
        ids = target.get("ids") or [target.get("id")]
        script_rec = script_index.get(str(ids[0])) if ids else None
        record = _make_unit_record(target, text, script_rec)
        if args.dry_run:
            print(f"[dry-run] unit={unit} text={record['text'][:40]!r}")
            continue
        new_samples = _render_unit(record, cast, backend, args.cache_dir, tmp_dir, unit)
        current, current_tl, delta = splice_unit(
            current, current_tl, unit, new_samples, fade_ms=args.fade_ms
        )
        print(
            f"[patch] unit={unit} {target['start']}s->{current_tl[unit-1]['end']}s "
            f"delta={delta:+.3f}s"
        )

    if args.dry_run:
        return 0

    if args.in_place:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        for path in (source_path, args.timeline):
            shutil.copy2(path, path.with_name(path.name + f".bak_{stamp}"))
        render.write_wav_atomic(source_path, current)
        args.timeline.write_text(json.dumps(current_tl, ensure_ascii=False), encoding="utf-8")
        out_wav, out_tl = source_path, args.timeline
    else:
        prefix = args.out_prefix or (ROOT / "out" / "_patched" / f"{source_path.stem}_patched")
        prefix.parent.mkdir(parents=True, exist_ok=True)
        out_wav = prefix.with_name(prefix.name + ".wav") if prefix.suffix != ".wav" else prefix
        out_tl = out_wav.with_name(out_wav.name + ".timeline.json")
        render.write_wav_atomic(out_wav, current)
        out_tl.write_text(json.dumps(current_tl, ensure_ascii=False), encoding="utf-8")

    print(f"[out] {out_wav}")
    print(f"[out] {out_tl}")
    if args.m4b:
        _repack_m4b(args.m4b, args.m4b_manifest)
        print(f"[m4b] {args.m4b}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
