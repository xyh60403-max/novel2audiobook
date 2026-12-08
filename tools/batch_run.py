"""批处理产线薄壳：按话跑 script.py → attribute.py → render.py，带断点续跑与仪表盘。

用法（VPrj 根目录）：
    # 跑 Arc 1 前 6 话（3 并发，缓存按篇章分桶）
    python tools/batch_run.py --dir book --pattern "web_ep*.txt" --limit 6 \
        --arc arc1 --cast cast/arc1.json --workers 3 --cache-dir cache/arc1

    # 只跑前两阶段（不渲染，省时间做链路验证）
    python tools/batch_run.py --dir book --pattern "web_ep*.txt" --limit 2 --skip-render

    # 新卷缺 cast：主线程串行建角草案（不覆盖已存在的 cast），并继承上一卷
    python tools/batch_run.py --dir book --pattern "web_ep*.txt" --arc arc2 \
        --cast cast/arc2.json --auto-cast --base-cast cast/arc1.json \
        --workers 3 --cache-dir cache/arc2

产物：
    out/<arc>/<话>.jsonl / <话>_ds.jsonl / <话>.wav
    out/<arc>/<话>.done        成功标记（含 metrics，重跑自动跳过）
    out/<arc>/failed.txt       失败清单（不阻塞整批）
    out/<arc>/warnings.log     continuation 连续段 >5 的告警
    out/<arc>/_summary.md      仪表盘

auto-cast 约定（重要）：
    - **只在线程池启动前**、由主线程串行执行；worker 只读 cast，绝不并发写；
    - 已存在且可解析的 cast **永不覆盖**（冻结的 cast/arc1.json 安全）；
    - 生成的草案带 `_meta`，需要人工核对音色后再放量。
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
CONT_WARN = 5
CAST_SCAN_CHAPTERS = 3

_USAGE_RE = re.compile(r"调用 (\d+) 次｜输入 (\d+) tokens｜输出 (\d+) tokens｜耗时 ([\d.]+)s")
_COV_RE = re.compile(r"说话人已知比例 = ([\d.]+)%")
_DEGRADE_RE = re.compile(r"降级 narrator (\d+)")
_DUR_RE = re.compile(r"时长 ([\d.]+)s")


def chapter_id(path: Path) -> str:
    m = re.search(r"web_ep(\d+)", path.name)
    return f"ep{m.group(1)}" if m else path.stem[:12]


def max_continuation(jsonl: Path) -> int:
    best = run = 0
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("continuation"):
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best


def parse_attr_output(text: str) -> dict:
    """从 attribute.py 的 stdout 抽覆盖率与 usage。"""
    out: dict = {}
    if m := _COV_RE.search(text):
        out["coverage"] = float(m.group(1))
    if m := _USAGE_RE.search(text):
        out.update(calls=int(m.group(1)), tokens_in=int(m.group(2)),
                   tokens_out=int(m.group(3)), llm_seconds=float(m.group(4)))
    return out


def run_stage(cmd: list[str], cwd: Path) -> str:
    proc = subprocess.run(
        cmd, cwd=cwd, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        tail = (proc.stdout or "")[-400:] + (proc.stderr or "")[-800:]
        raise RuntimeError(f"命令失败({' '.join(cmd[1:3])}): {tail.strip()[:900]}")
    return (proc.stdout or "") + (proc.stderr or "")


# -----------------------------
# Stage 0 接入：auto-cast / base-cast（主线程串行，不并发写 cast）
# -----------------------------

def abs_path(path: Path | str | None) -> Path | None:
    """命令行路径按仓库根解析（子进程 cwd=ROOT，与现有行为一致）。"""
    if path is None:
        return None
    p = Path(path)
    return p if p.is_absolute() else (ROOT / p)


def cast_is_usable(path: Path | None) -> bool:
    """cast 可用 = 文件存在 + JSON 可解析 + narrator.voice 非空 + characters 是对象。"""
    if path is None or not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict):
        return False
    narrator = data.get("narrator")
    if not isinstance(narrator, dict):
        return False
    voice = narrator.get("voice")
    if not isinstance(voice, str) or not voice.strip():
        return False
    return isinstance(data.get("characters"), dict)


def _cast_characters(path: Path) -> int:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return 0
    chars = data.get("characters") if isinstance(data, dict) else None
    return len(chars) if isinstance(chars, dict) else 0


def build_cast_draft(
    chapters: Sequence[Path],
    base_cast: Path | None,
    out_path: Path,
    *,
    scan: int = CAST_SCAN_CHAPTERS,
) -> dict[str, Any]:
    """调用 Stage 0（tools/build_cast.py）生成草案，并原子写入 out_path。

    懒加载 build_cast：只有真正需要建角时才 import（它会连带 import attribute/script）。
    """
    sys.path.insert(0, str(ROOT / "tools"))
    import build_cast  # noqa: PLC0415 - 懒加载，避免每次批处理都拉起 Stage 0 依赖

    picked = list(chapters)[: max(1, int(scan))]
    draft = build_cast.build_draft(picked, base_cast=base_cast)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(draft, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    return draft


def prepare_cast(
    args: Any,
    chapters: Sequence[Path],
    *,
    builder: Any = None,
    log: Any = print,
) -> dict[str, Any]:
    """
    auto-cast 的唯一入口：**必须在 ThreadPoolExecutor 启动之前调用**。

    返回 {"built": bool, "reason": exists|missing|invalid|error, "path": str,
          "characters": int, ["error": str]}。

    规则：
      - cast 已存在且可解析 → 永不覆盖（冻结的 cast 安全），base-cast 忽略并提示；
      - 缺 cast 且没开 --auto-cast → 返回 error（由 main 报错退出）；
      - 开了 --auto-cast → 主线程串行扫前 CAST_SCAN_CHAPTERS 章，生成草案写回 cast 路径；
      - 草案生成失败 → 返回 error，且不留下半截 cast 文件。
    """
    cast_path = abs_path(args.cast)
    base_path = abs_path(getattr(args, "base_cast", None))
    auto_cast = bool(getattr(args, "auto_cast", False))

    if cast_is_usable(cast_path):
        if auto_cast:
            extra = f"（忽略 --base-cast={base_path}）" if base_path is not None else ""
            log(f"[auto-cast] 已存在可用 cast，跳过自动建角{extra}")
        return {
            "built": False,
            "reason": "exists",
            "path": str(cast_path),
            "characters": _cast_characters(cast_path),
        }

    reason = "missing" if (cast_path is None or not cast_path.exists()) else "invalid"
    if not auto_cast:
        return {
            "built": False,
            "reason": reason,
            "path": str(cast_path),
            "error": (
                f"cast 不可用（{reason}）：{cast_path}；"
                "请用 --cast 指定已有 cast，或加 --auto-cast 自动生成草案"
            ),
        }

    if base_path is not None and not base_path.is_file():
        log(f"[auto-cast] 警告：--base-cast 不存在，忽略：{base_path}")
        base_path = None

    scan = max(1, min(CAST_SCAN_CHAPTERS, len(chapters)))
    log(
        f"[auto-cast] cast 不可用（{reason}），主线程串行扫描前 {scan} 章建角；"
        "workers 尚未启动，不会并发写 cast"
    )
    builder_fn = builder or build_cast_draft
    try:
        draft = builder_fn(list(chapters)[:scan], base_path, cast_path)
    except Exception as exc:  # noqa: BLE001 - 建角失败要给出可读原因，而不是整批崩溃
        return {
            "built": False,
            "reason": "error",
            "path": str(cast_path),
            "error": f"自动建角失败：{exc}",
        }

    count = len(draft.get("characters") or {}) if isinstance(draft, dict) else 0
    if not cast_is_usable(cast_path):
        return {
            "built": False,
            "reason": "error",
            "path": str(cast_path),
            "error": f"自动建角产物不可用（缺 narrator.voice 或 characters）：{cast_path}",
        }
    log(f"[auto-cast] 草案已写入 {cast_path}（{count} 个角色）；这是草案，建议核对音色后再放量")
    return {"built": True, "reason": reason, "path": str(cast_path), "characters": count}


def build_render_cmd(args: Any, ds_jsonl: Path, wav: Path, *, py: str | None = None) -> list[str]:
    """构造 render.py 命令（抽出来是为了单测能断言 --backend 真的传下去了）。"""
    return [
        py or sys.executable, "-X", "utf8", "render.py", str(ds_jsonl), "-o", str(wav),
        "--backend", str(getattr(args, "backend", "sherpa_kokoro")),
        "--cast", str(args.cast),
        "--cache-dir", str(args.cache_dir),
    ]


def _backend_choices() -> list[str]:
    """与 render.py 的 --backend 保持一致；懒加载，避免 batch_run 一启动就拉起所有后端依赖。"""
    sys.path.insert(0, str(ROOT))
    from tts import CLI_BACKEND_CHOICES  # noqa: PLC0415

    return list(CLI_BACKEND_CHOICES)


def postcheck(ds_jsonl: Path, cast_path: Path) -> dict:
    """attribute 后跑只读 lint + 覆盖率门禁；失败只记录，不阻断渲染。"""
    try:
        import lint_script  # noqa: PLC0415
        import quality_gate  # noqa: PLC0415

        issues = lint_script.lint_file(ds_jsonl, cast_path)
        records = [
            json.loads(line)
            for line in ds_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        dialogue, unknown, coverage = quality_gate.compute(records)
        counts: dict[str, int] = {}
        for issue in issues:
            counts[issue.rule] = counts.get(issue.rule, 0) + 1
        return {
            "lint_issues": len(issues),
            "lint_rules": counts,
            "gate": quality_gate.verdict(dialogue, coverage, degraded=unknown),
            "gate_dialogue": dialogue,
            "gate_unknown": unknown,
            "gate_coverage": round(coverage, 1),
        }
    except Exception as exc:  # noqa: BLE001 - 后检失败不阻断出片
        return {"postcheck_error": str(exc)[:200]}


def process_one(args, txt: Path) -> dict:
    cid = chapter_id(txt)
    out_dir: Path = args.out_dir
    done = out_dir / f"{cid}.done"
    if done.exists() and not args.force:
        return {"chapter": cid, "skipped": True}

    py = sys.executable
    t0 = time.monotonic()
    script_jsonl = out_dir / f"{cid}.jsonl"
    ds_jsonl = out_dir / f"{cid}_ds.jsonl"
    wav = out_dir / f"{cid}.wav"

    run_stage([py, "-X", "utf8", "script.py", str(txt), "-o", str(script_jsonl), "--chapter", cid], ROOT)
    attr_out = run_stage([
        py, "-X", "utf8", "attribute.py", str(script_jsonl), "-o", str(ds_jsonl),
        "--cast", str(args.cast), "--narration-hint",
        "--build-aliases", "--aliases", str(out_dir / f"{cid}.aliases.json"),
    ], ROOT)

    metrics = {"chapter": cid, "title": txt.stem, "continuation_max": max_continuation(ds_jsonl)}
    metrics.update(parse_attr_output(attr_out))
    metrics.update(postcheck(ds_jsonl, args.cast))

    if not args.skip_render:
        render_out = run_stage(build_render_cmd(args, ds_jsonl, wav), ROOT)
        if m := _DEGRADE_RE.search(render_out):
            metrics["degraded"] = int(m.group(1))
        if m := _DUR_RE.search(render_out):
            metrics["duration_s"] = float(m.group(1))

    metrics["seconds"] = round(time.monotonic() - t0, 1)
    done.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"chapter": cid, "skipped": False, **metrics}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="批量产线：script → attribute → render")
    p.add_argument("--dir", type=Path, default=Path("book"))
    p.add_argument("--pattern", default="web_ep*.txt")
    p.add_argument("--limit", type=int, default=0, help="最多处理几话（0=全部）")
    p.add_argument("--only", default="", help="只跑这些话次，逗号分隔，如 ep01,ep02")
    p.add_argument("--arc", default="arc1")
    p.add_argument("--cast", type=Path, default=Path("cast/arc1.json"))
    p.add_argument(
        "--backend",
        default="sherpa_kokoro",
        choices=_backend_choices(),
        help="渲染后端（默认 sherpa_kokoro；edge 需外网，http_tts 需本地服务）",
    )
    p.add_argument(
        "--auto-cast",
        action="store_true",
        help="cast 缺失/损坏时，主线程串行调 build_cast.py 生成草案（已存在的 cast 永不覆盖）",
    )
    p.add_argument(
        "--base-cast",
        type=Path,
        default=None,
        help="auto-cast 时继承的上一卷 cast（按卷滚雪球）；cast 已存在时忽略",
    )
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--max-consecutive-failures",
        type=int,
        default=3,
        help="连续失败 N 话即熔断、不再提交剩余话次（0=关闭；默认 3，防 edge 通道整体抽风）",
    )
    p.add_argument("--skip-render", action="store_true", help="只跑前两阶段（链路验证）")
    p.add_argument("--force", action="store_true", help="忽略 .done 重跑")
    args = p.parse_args(argv)

    args.out_dir = args.out_dir or (ROOT / "out" / args.arc)
    args.cache_dir = args.cache_dir or (ROOT / "cache" / args.arc)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.cast = abs_path(args.cast)

    files = sorted(f for f in args.dir.glob(args.pattern) if f.suffix == ".txt")
    files = [f for f in files if not re.search(r"_ep\d+_\d+", f.name)]  # 排除合并稿 web_ep02_03
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        files = [f for f in files if chapter_id(f) in wanted]
    if args.limit:
        files = files[: args.limit]
    if not files:
        print("[错误] 没有匹配到输入文件", file=sys.stderr)
        return 2

    # 关键：建角必须在任何 worker 启动之前完成（主线程串行写 cast）
    prep = prepare_cast(args, files)
    if prep.get("error"):
        print(f"[错误] {prep['error']}", file=sys.stderr)
        return 2
    if prep.get("built"):
        print(f"[auto-cast] 使用自动生成草案：{args.cast}（{prep.get('characters', 0)} 个角色）")

    print(f"[批量] {len(files)} 话 · workers={args.workers} · cast={args.cast} · cache={args.cache_dir}")
    t0 = time.monotonic()
    results: list[dict] = []
    max_fail = max(0, int(getattr(args, "max_consecutive_failures", 0) or 0))
    consec_fail = 0
    aborted = False
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(process_one, args, f): f for f in files}
        for fut in as_completed(futures):
            f = futures[fut]
            try:
                r = fut.result()
            except Exception as exc:  # noqa: BLE001 - 单话失败不阻塞整批
                r = {"chapter": chapter_id(f), "error": str(exc)[:400]}
                with (args.out_dir / "failed.txt").open("a", encoding="utf-8") as fh:
                    fh.write(f"{datetime.now():%Y-%m-%d %H:%M} {r['chapter']} {r['error']}\n")
            results.append(r)
            if r.get("skipped"):
                print(f"  [跳过] {r['chapter']}（已有 .done）")
            elif "error" in r:
                consec_fail += 1
                print(f"  [失败] {r['chapter']}: {r['error'][:120]}")
            else:
                consec_fail = 0
                extra = ""
                if "lint_issues" in r:
                    extra += f" lint={r['lint_issues']} gate={r.get('gate', '—')}"
                print(f"  [完成] {r['chapter']} 覆盖={r.get('coverage', '—')}% "
                      f"降级={r.get('degraded', '—')}{extra} 耗时={r.get('seconds')}s")
            if max_fail and consec_fail >= max_fail:
                aborted = True
                pending = sum(1 for x in futures if not x.done())
                for x in futures:
                    x.cancel()
                print(f"[熔断] 连续 {consec_fail} 话失败，停止提交剩余话次（约 {pending} 话未跑）")
                break

    remaining = len(files) - len(results)

    total_s = round(time.monotonic() - t0, 1)
    ok = [r for r in results if "error" not in r and not r.get("skipped")]
    bad = [r for r in results if "error" in r]
    tokens_in = sum(r.get("tokens_in", 0) for r in ok)
    tokens_out = sum(r.get("tokens_out", 0) for r in ok)
    calls = sum(r.get("calls", 0) for r in ok)
    covs = [r["coverage"] for r in ok if "coverage" in r]
    deg = sorted((r for r in ok if "degraded" in r), key=lambda r: -r["degraded"])[:5]
    warns = [r for r in ok if r.get("continuation_max", 0) > CONT_WARN]

    lines = [
        f"# 批量仪表盘 · {args.arc}",
        "",
        f"> 生成：{datetime.now():%Y-%m-%d %H:%M} ｜ workers={args.workers} ｜ 渲染={'否' if args.skip_render else '是'}",
        "",
        f"- 处理 {len(results)} 话：成功 {len(ok)}、失败 {len(bad)}、跳过 {len(results) - len(ok) - len(bad)}",
        f"- 总耗时 {total_s}s（{total_s / 60:.1f} 分钟）",
        f"- LLM：{calls} 次调用，输入 {tokens_in:,} tokens，输出 {tokens_out:,} tokens",
        f"- 平均覆盖率：{sum(covs) / len(covs):.1f}%（{len(covs)} 话）" if covs else "- 平均覆盖率：—",
        f"- 缓存目录：{args.cache_dir}",
        "",
        "## 旁白降级率 Top 5",
    ]
    for r in deg:
        rate = (r["degraded"] / (r.get("duration_s") or 1))
        lines.append(f"- `{r['chapter']}` 降级 {r['degraded']} 句（{r.get('duration_s', 0):.0f}s 音频）")
    lint_rows = [r for r in ok if "lint_issues" in r]
    lines += ["", "## Lint / 门禁"]
    if lint_rows:
        lines += ["| 章 | 告警 | 门禁 | 主要规则 |", "| :--- | ---: | :--- | :--- |"]
        for r in sorted(lint_rows, key=lambda x: -x.get("lint_issues", 0)):
            counts = r.get("lint_rules") or {}
            top = max(counts.items(), key=lambda kv: kv[1])[0] if counts else "—"
            lines.append(
                f"| `{r['chapter']}` | {r.get('lint_issues', 0)} | {r.get('gate', '—')} | {top} |"
            )
        small = [f"`{r['chapter']}`" for r in lint_rows if r.get("gate") == "SMALL_SAMPLE"]
        red = [f"`{r['chapter']}`" for r in lint_rows if r.get("gate") == "RED"]
        force = [f"`{r['chapter']}`" for r in lint_rows if r.get("gate") == "FORCE_LISTEN"]
        lines += ["", "- SMALL_SAMPLE：" + ("、".join(small) or "无")]
        lines += ["- RED：" + ("、".join(red) or "无")]
        lines += ["- FORCE_LISTEN：" + ("、".join(force) or "无")]
    else:
        lines.append("- 无（未跑后检或旧结果）")
    lines += ["", "## continuation > 5（疑漏闭引号）"]
    lines += [f"- `{r['chapter']}` 连续 {r['continuation_max']} 段" for r in warns] or ["- 无"]
    if aborted:
        lines.insert(5, f"- **熔断**：连续 {consec_fail} 话失败，剩余 {remaining} 话未跑"
                        f"（排查外部通道后重跑；已成功的话有 `.done` 会被跳过）")
    if bad:
        lines += ["", "## 失败"]
        lines += [f"- `{r['chapter']}`：{r['error'][:160]}" for r in bad]
    (args.out_dir / "_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    if aborted:
        return 4
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
