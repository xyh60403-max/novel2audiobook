"""B2 封装：把一章/多章 WAV 封成带章节书签的 `.m4b`（用 imageio-ffmpeg 内置 ffmpeg）。

用法（VPrj 根目录）：

    # 单章：整章一个书签
    python tools/make_m4b.py out/arc1/ep01.wav -o out/arc1/ep01.m4b --title "Re:Zero ep01"

    # 多章：按顺序拼成一册，每章一个书签（时长取 WAV 头）
    python tools/make_m4b.py out/arc1/ep01.wav out/arc1/ep02.wav out/arc1/ep03.wav \
        -o out/arc1/arc1_ep01-03.m4b --title "Arc 1" --titles "ep01,ep02,ep03"

    # 自带章节表（秒）：[{"title": "第一章", "start": 0, "end": 12.5}, ...]
    python tools/make_m4b.py out/ch01.wav -o out/ch01.m4b --chapters chapters.json

设计约定：
- **不改现有 `.wav` 产物契约**：本工具只读 WAV、只写 `.m4b`；
- 找不到 ffmpeg（PATH 与 imageio-ffmpeg 都没有）→ 退出码 2，不产生半成品；
- 章节书签用 ffmetadata（`;FFMETADATA1`），ffmpeg 一次成型（AAC 128 kbps）。
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BITRATE = "128k"


class M4BError(RuntimeError):
    """封装失败（ffmpeg 缺失或返回非 0）。"""


def find_ffmpeg() -> str | None:
    """PATH 里的 ffmpeg 优先，其次 imageio-ffmpeg 自带的 exe。"""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001 - 没装/装坏都按「没有 ffmpeg」处理
        return None


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def compute_chapters(
    inputs: Sequence[Path],
    titles: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """按 WAV 头时长依次排章节；titles 缺省时用文件名。"""
    chapters: list[dict[str, Any]] = []
    cursor = 0.0
    for idx, path in enumerate(inputs):
        duration = wav_duration(path)
        title = titles[idx] if titles and idx < len(titles) and titles[idx].strip() else path.stem
        chapters.append({"title": title.strip(), "start": round(cursor, 3), "end": round(cursor + duration, 3)})
        cursor += duration
    return chapters


def _escape(value: str) -> str:
    """ffmetadata 值转义：\\ = ; # 换行。"""
    text = str(value).replace("\r", " ").replace("\n", " ")
    for ch in ("\\", "=", ";", "#"):
        text = text.replace(ch, "\\" + ch)
    return text


def build_ffmetadata(
    chapters: Sequence[Mapping[str, Any]],
    *,
    title: str | None = None,
    artist: str | None = None,
) -> str:
    lines = [";FFMETADATA1"]
    if title:
        lines.append(f"title={_escape(title)}")
    if artist:
        lines.append(f"artist={_escape(artist)}")
    for chapter in chapters:
        start = float(chapter.get("start", 0.0))
        end = float(chapter.get("end", 0.0))
        if end <= start:
            continue
        lines.extend(
            [
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                f"START={int(round(start * 1000))}",
                f"END={int(round(end * 1000))}",
                f"title={_escape(str(chapter.get('title') or '章节'))}",
            ]
        )
    return "\n".join(lines) + "\n"


def make_m4b(
    inputs: Sequence[Path],
    output: Path,
    *,
    title: str | None = None,
    artist: str | None = None,
    chapters: Sequence[Mapping[str, Any]] | None = None,
    titles: Sequence[str] | None = None,
    bitrate: str = DEFAULT_BITRATE,
    log: Callable[[str], None] = print,
) -> Path:
    """把 1~N 个 WAV 封装成 .m4b；失败抛 M4BError（不留半成品）。"""
    if not inputs:
        raise M4BError("没有输入 WAV")
    missing = [str(p) for p in inputs if not p.is_file()]
    if missing:
        raise M4BError(f"输入 WAV 不存在: {', '.join(missing)}")
    exe = find_ffmpeg()
    if exe is None:
        raise M4BError(
            "找不到 ffmpeg：请装 imageio-ffmpeg 轮子（内置 ffmpeg.exe），或把 ffmpeg 放进 PATH"
        )

    chapter_list = list(chapters) if chapters else compute_chapters(inputs, titles)
    if not chapter_list:
        raise M4BError("章节表为空")
    total = wav_duration(inputs[-1]) if len(inputs) == 1 else sum(wav_duration(p) for p in inputs)
    log(f"[m4b] {len(inputs)} 个 WAV / {len(chapter_list)} 章 / 总时长 {total:.2f}s → {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output.with_suffix(output.suffix + ".tmp")
    with tempfile.TemporaryDirectory(dir=str(output.parent)) as tmp:
        tmp_dir = Path(tmp)
        meta = tmp_dir / "ffmetadata.txt"
        meta.write_text(build_ffmetadata(chapter_list, title=title, artist=artist), encoding="utf-8")

        cmd: list[str] = [exe, "-y", "-hide_banner", "-loglevel", "error"]
        if len(inputs) > 1:
            concat = tmp_dir / "concat.txt"
            concat.write_text(
                "\n".join(f"file '{p.resolve().as_posix()}'" for p in inputs) + "\n",
                encoding="utf-8",
            )
            cmd += ["-f", "concat", "-safe", "0", "-i", str(concat)]
        else:
            cmd += ["-i", str(inputs[0])]
        cmd += [
            "-i", str(meta),
            "-map", "0:a:0",
            "-map_metadata", "1",
            "-c:a", "aac",
            "-b:a", bitrate,
            "-movflags", "+faststart",
            "-f", "mp4",
            str(tmp_out),
        ]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0 or not tmp_out.exists():
            tail = (proc.stderr or b"")[-500:].decode("utf-8", errors="replace")
            tmp_out.unlink(missing_ok=True)
            raise M4BError(f"ffmpeg 封装失败（{exe}）：{tail}")
    tmp_out.replace(output)
    log(f"[m4b] 完成：{output}（{output.stat().st_size / 1024 / 1024:.1f} MB）")
    return output


def load_chapters(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list):
        raise M4BError(f"章节表格式错误（应为数组）：{path}")
    out: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, Mapping):
            continue
        out.append(
            {
                "title": str(item.get("title") or "章节"),
                "start": float(item.get("start") or 0.0),
                "end": float(item.get("end") or 0.0),
            }
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="把 WAV 封成带章节书签的 .m4b（B2）")
    parser.add_argument("inputs", nargs="+", type=Path, help="输入 WAV（多个则按顺序拼成一册）")
    parser.add_argument("-o", "--output", type=Path, required=True, help="输出 .m4b 路径")
    parser.add_argument("--title", default=None, help="书名/册名")
    parser.add_argument("--artist", default=None, help="作者/演播者")
    parser.add_argument("--titles", default="", help="各章标题，逗号分隔（默认用文件名）")
    parser.add_argument("--chapters", type=Path, default=None, help="章节表 JSON（仅单输入时用）")
    parser.add_argument("--bitrate", default=DEFAULT_BITRATE, help=f"AAC 码率（默认 {DEFAULT_BITRATE}）")
    args = parser.parse_args(argv)

    titles = [s.strip() for s in args.titles.split(",")] if args.titles else None
    chapters = load_chapters(args.chapters) if args.chapters else None
    try:
        make_m4b(
            args.inputs,
            args.output,
            title=args.title,
            artist=args.artist,
            chapters=chapters,
            titles=titles,
            bitrate=args.bitrate,
        )
    except M4BError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
