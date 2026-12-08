"""参考音频预检：WAV 可用性 + 同名 .txt 转写 sidecar。

约定（GPT-SoVITS 租卡用）：
- `ref_audio/rem.wav` 旁边必须有 UTF-8 纯文本 `ref_audio/rem.txt`，内容是该段干声的转写；
- 预检检查：WAV 存在/16-bit/可解析/非静音/时长 3–10 秒建议区间；sidecar 存在且非空；
- 不检查音色像不像、不联网、不依赖 GPT-SoVITS。

用法：
    python tools/check_ref_audio.py cast/vol3_hybrid.json
    python tools/check_ref_audio.py --wav ref_audio/rem.wav
"""

from __future__ import annotations

import argparse
import array
import json
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECOMMENDED_MIN_S = 3.0
RECOMMENDED_MAX_S = 10.0


@dataclass(frozen=True)
class Issue:
    level: str  # "error" | "warning"
    where: str
    message: str


def sidecar_path(wav: Path) -> Path:
    """同名 .txt 转写文件：rem.wav -> rem.txt。"""
    return wav.with_suffix(".txt")


def _check_sidecar(wav: Path, where: str, issues: list[Issue]) -> None:
    txt = sidecar_path(wav)
    if not txt.exists():
        issues.append(Issue("error", where, f"缺少同名转写 {txt.name}"))
        return
    try:
        text = txt.read_text(encoding="utf-8", errors="replace").strip()
    except OSError as exc:
        issues.append(Issue("error", where, f"{txt.name} 读取失败：{exc}"))
        return
    if not text:
        issues.append(Issue("error", where, f"{txt.name} 为空"))
    elif len(text) < 2:
        issues.append(Issue("warning", where, f"{txt.name} 过短（{len(text)} 字）"))


def check_wav(
    path: str | Path,
    *,
    min_s: float = RECOMMENDED_MIN_S,
    max_s: float = RECOMMENDED_MAX_S,
) -> list[Issue]:
    wav = Path(path)
    where = str(wav)
    if not wav.exists():
        return [Issue("error", where, "WAV 不存在")]
    try:
        with wave.open(str(wav), "rb") as wf:
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            rate = wf.getframerate()
            frames = wf.getnframes()
            raw = wf.readframes(frames)
    except Exception as exc:  # noqa: BLE001 - 预检把解析失败也变成一条 issue
        return [Issue("error", where, f"WAV 无法解析：{exc}")]

    issues: list[Issue] = []
    duration = frames / rate if rate else 0.0
    if width != 2:
        issues.append(Issue("error", where, f"需要 16-bit PCM，得到 {width * 8}-bit"))
    if channels != 1:
        issues.append(Issue("warning", where, f"{channels} 声道，建议单声道"))
    if rate < 16000:
        issues.append(Issue("warning", where, f"采样率 {rate}Hz 偏低，建议 32kHz+"))
    if duration < 0.5:
        issues.append(Issue("error", where, f"时长 {duration:.2f}s 太短"))
    elif duration < min_s or duration > max_s:
        issues.append(Issue("warning", where, f"时长 {duration:.2f}s 不在建议区间 {min_s:g}–{max_s:g}s"))
    if duration > 30:
        issues.append(Issue("error", where, f"时长 {duration:.1f}s 过长（>30s）"))

    if not raw:
        issues.append(Issue("error", where, "没有采样数据"))
    else:
        samples = array.array("h")
        samples.frombytes(raw[: len(raw) // 2 * 2])
        if samples:
            rms = (sum(s * s for s in samples) / len(samples)) ** 0.5
            if rms < 50:
                issues.append(Issue("error", where, f"近乎静音（RMS {rms:.0f}）"))
            elif rms < 200:
                issues.append(Issue("warning", where, f"音量偏低（RMS {rms:.0f}）"))

    _check_sidecar(wav, where, issues)
    return issues


def check_cast(cast_path: str | Path) -> list[Issue]:
    path = Path(cast_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:  # noqa: BLE001
        return [Issue("error", str(path), f"JSON 解析失败：{exc}")]
    if not isinstance(data, dict):
        return [Issue("error", str(path), "顶层必须是对象")]

    refs: list[tuple[str, str]] = []
    narrator = data.get("narrator")
    if isinstance(narrator, dict) and narrator.get("ref_audio"):
        refs.append(("narrator", str(narrator["ref_audio"])))
    for name, meta in (data.get("characters") or {}).items():
        if isinstance(meta, dict) and meta.get("ref_audio"):
            refs.append((str(name), str(meta["ref_audio"])))

    issues: list[Issue] = []
    for name, raw in refs:
        wav = Path(raw)
        if not wav.is_absolute():
            wav = ROOT / wav
        for issue in check_wav(wav):
            issues.append(Issue(issue.level, f"{name}:{raw}", issue.message))
    return issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="参考音频 + .txt 转写预检")
    parser.add_argument("cast", nargs="?", help="cast JSON 路径")
    parser.add_argument("--wav", action="append", default=[], help="直接检查 WAV（可重复）")
    parser.add_argument("--min-s", type=float, default=RECOMMENDED_MIN_S)
    parser.add_argument("--max-s", type=float, default=RECOMMENDED_MAX_S)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if not args.cast and not args.wav:
        parser.error("至少给一个 cast JSON 或 --wav")

    all_issues: list[Issue] = []
    checked = 0
    if args.cast:
        all_issues.extend(check_cast(args.cast))
        checked += 1
    for raw in args.wav:
        checked += 1
        all_issues.extend(check_wav(raw, min_s=args.min_s, max_s=args.max_s))

    errors = [i for i in all_issues if i.level == "error"]
    warnings = [i for i in all_issues if i.level == "warning"]
    if not args.quiet:
        for issue in all_issues:
            print(f"  {issue.level.upper():7s} {issue.where}: {issue.message}")
    print(f"\n检查 {checked} 个入口：{len(errors)} 个错误，{len(warnings)} 个警告")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
