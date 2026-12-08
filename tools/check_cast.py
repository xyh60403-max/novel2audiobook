"""cast 预检：在 render 之前抓配置炸弹（voice/backend 不兼容、别名冲突、ref_audio 缺失）。

用法：
    python tools/check_cast.py cast/vol3_hybrid.json
    python tools/check_cast.py cast/*.json --strict
    python tools/check_cast.py cast/arc1.json --default-backend sherpa_kokoro

规则：
- edge 只认 zh-CN-XXXNeural 这类音色名；sid:N 只对 sherpa_kokoro 有效；
- dashscope 不接受 edge 音色或 sid:N（多半是写错后端）；
- 1 字符别名默认只警告，--strict 时升级为错误；
- 同一别名被两个角色占用、别名与另一角色正名冲突，都是错误；
- ref_audio 不存在是错误；非 http_tts 后端配 ref_audio 会警告（render 会忽略）。
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EDGE_VOICE = re.compile(r"^[a-z]{2,3}-[A-Z]{2,3}-[A-Za-z0-9]+Neural$")
SID_VOICE = re.compile(r"^sid:\d+$")
PITCH = re.compile(r"^[+-]\d+(?:\.\d+)?Hz$")
PROD_BACKENDS = {"edge", "dashscope", "sherpa_kokoro", "http_tts"}
if importlib.util.find_spec("tts.gpt_sovits") is not None:
    PROD_BACKENDS.add("gpt_sovits")
OTHER_BACKENDS = {"mock", "piper"}


@dataclass(frozen=True)
class Issue:
    level: str  # "error" | "warning"
    where: str
    message: str


def _check_voice(backend: str, voice: object, where: str, issues: list[Issue]) -> None:
    if not isinstance(voice, str) or not voice.strip():
        issues.append(Issue("error", where, "voice 为空"))
        return
    voice = voice.strip()
    if backend == "edge":
        if SID_VOICE.match(voice):
            issues.append(
                Issue("error", where, f"edge 不接受 sid 音色 {voice!r}；请改用 zh-CN-*Neural")
            )
        elif not EDGE_VOICE.match(voice):
            issues.append(Issue("error", where, f"edge 音色格式可疑：{voice!r}"))
    elif backend == "sherpa_kokoro":
        if not SID_VOICE.match(voice):
            issues.append(Issue("error", where, f"sherpa_kokoro 需要 sid:N，得到 {voice!r}"))
    elif backend == "dashscope":
        if SID_VOICE.match(voice) or EDGE_VOICE.match(voice):
            issues.append(Issue("error", where, f"dashscope 音色 {voice!r} 疑似写错后端"))
    # http_tts / gpt_sovits：voice 由服务端或参考音频解释，只要求非空


def _check_speed(speed: object, where: str, issues: list[Issue]) -> None:
    if speed is None:
        return
    if not isinstance(speed, (int, float)) or isinstance(speed, bool):
        issues.append(Issue("error", where, f"speed 不是数字：{speed!r}"))
        return
    if not 0.5 <= float(speed) <= 2.0:
        issues.append(Issue("warning", where, f"speed={speed} 超出 0.5–2.0"))


def _check_pitch(pitch: object, where: str, issues: list[Issue]) -> None:
    if pitch is None:
        return
    if not isinstance(pitch, str) or not PITCH.match(pitch):
        issues.append(Issue("error", where, f"pitch 格式应为 +12Hz / -8Hz：{pitch!r}"))


def _check_gain(gain: object, where: str, issues: list[Issue]) -> None:
    if gain is None:
        return
    if not isinstance(gain, (int, float)) or isinstance(gain, bool):
        issues.append(Issue("error", where, f"gain_db 不是数字：{gain!r}"))
        return
    if abs(float(gain)) > 12:
        issues.append(Issue("warning", where, f"gain_db={gain} 绝对值偏大"))


def _check_ref_audio(ref: object, backend: str, where: str, issues: list[Issue]) -> None:
    if not ref:
        return
    if not isinstance(ref, str):
        issues.append(Issue("error", where, f"ref_audio 不是路径字符串：{ref!r}"))
        return
    path = Path(ref)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        issues.append(Issue("error", where, f"ref_audio 不存在：{ref}"))
    if backend != "http_tts":
        issues.append(Issue("warning", where, f"{backend} 不支持 ref_audio，渲染时会被忽略"))


def _check_common(meta: dict, backend: str, where: str, issues: list[Issue]) -> None:
    _check_voice(backend, meta.get("voice"), where, issues)
    _check_speed(meta.get("speed"), where, issues)
    _check_pitch(meta.get("pitch"), where, issues)
    _check_gain(meta.get("gain_db"), where, issues)
    _check_ref_audio(meta.get("ref_audio"), backend, where, issues)


def _check_aliases(
    name: str, meta: dict, chars: dict, alias_owner: dict[str, str], strict: bool, issues: list[Issue]
) -> None:
    aliases = meta.get("aliases") or []
    if not isinstance(aliases, list):
        issues.append(Issue("error", name, "aliases 必须是数组"))
        return
    seen: set[str] = set()
    for raw in aliases:
        if not isinstance(raw, str) or not raw.strip():
            issues.append(Issue("error", name, f"别名非法：{raw!r}"))
            continue
        alias = raw.strip()
        if len(alias) == 1:
            issues.append(
                Issue("error" if strict else "warning", name, f"1 字符别名 {alias!r} 误配风险高")
            )
        if alias in seen:
            issues.append(Issue("warning", name, f"同一角色重复别名 {alias!r}"))
        seen.add(alias)
        if alias in chars and alias != name:
            issues.append(Issue("error", name, f"别名 {alias!r} 与另一角色正名冲突"))
        owner = alias_owner.get(alias)
        if owner and owner != name:
            issues.append(Issue("error", name, f"别名 {alias!r} 已被 {owner} 占用"))
        else:
            alias_owner[alias] = name


def check_cast(
    path: str | Path, *, strict: bool = False, default_backend: str = "edge"
) -> list[Issue]:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:  # noqa: BLE001 - 预检要把解析失败也变成一条 issue
        return [Issue("error", str(path), f"JSON 解析失败：{exc}")]
    if not isinstance(data, dict):
        return [Issue("error", str(path), "顶层必须是对象")]

    issues: list[Issue] = []
    chars = data.get("characters")
    if not isinstance(chars, dict) or not chars:
        issues.append(Issue("error", str(path), "characters 缺失或为空"))
        chars = {}

    narrator = data.get("narrator")
    if narrator is not None:
        if not isinstance(narrator, dict):
            issues.append(Issue("error", "narrator", "必须是对象"))
        else:
            backend = narrator.get("backend") or default_backend
            if backend not in PROD_BACKENDS | OTHER_BACKENDS:
                issues.append(Issue("error", "narrator", f"未知 backend {backend!r}"))
            if backend in OTHER_BACKENDS:
                issues.append(Issue("warning", "narrator", f"backend {backend!r} 仅测试用"))
            _check_common(narrator, backend, "narrator", issues)

    alias_owner: dict[str, str] = {}
    for name, meta in chars.items():
        if not isinstance(meta, dict):
            issues.append(Issue("error", str(name), "角色条目必须是对象"))
            continue
        backend = meta.get("backend") or default_backend
        if backend not in PROD_BACKENDS | OTHER_BACKENDS:
            issues.append(Issue("error", str(name), f"未知 backend {backend!r}"))
        if backend in OTHER_BACKENDS:
            issues.append(Issue("warning", str(name), f"backend {backend!r} 仅测试用"))
        _check_common(meta, backend, str(name), issues)
        _check_aliases(str(name), meta, chars, alias_owner, strict, issues)

    return issues


def _expand(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for token in paths:
        if any(ch in token for ch in "*?["):
            out.extend(Path(p) for p in sorted(glob.glob(token, recursive=True)))
        else:
            out.append(Path(token))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="render 前的 cast 静态预检")
    parser.add_argument("casts", nargs="+", help="cast JSON 路径，支持通配符")
    parser.add_argument(
        "--default-backend",
        default="edge",
        choices=sorted(PROD_BACKENDS | OTHER_BACKENDS),
        help="角色未写 backend 时按哪个后端检查（默认 edge）",
    )
    parser.add_argument("--strict", action="store_true", help="1 字符别名也算错误")
    parser.add_argument("--quiet", action="store_true", help="只打印每文件汇总")
    args = parser.parse_args(argv)

    total_errors = 0
    total_warnings = 0
    for path in _expand(args.casts):
        issues = check_cast(path, strict=args.strict, default_backend=args.default_backend)
        errors = [i for i in issues if i.level == "error"]
        warnings = [i for i in issues if i.level == "warning"]
        total_errors += len(errors)
        total_warnings += len(warnings)
        status = "OK" if not errors else "FAIL"
        print(f"[{status}] {path}  errors={len(errors)} warnings={len(warnings)}")
        if not args.quiet:
            for issue in issues:
                print(f"  {issue.level.upper():7s} {issue.where}: {issue.message}")

    print(f"\n合计：{total_errors} 个错误，{total_warnings} 个警告")
    return 1 if total_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
