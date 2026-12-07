"""用 DSH 凭据库里的 DeepSeek key 跑任意命令（给子进程注入 OPENAI_*）。

背景：本机 key 一直在 `~/.dsh/.credentials.yaml`（DSH 自己用），
项目只认 `OPENAI_*`，所以看起来"没配 key"。

用法：
    python tools/run_with_key.py -- python tools/_run_c2_ab.py --dry
    python tools/run_with_key.py -- python tools/batch_run.py --only ep07 ...
    python tools/run_with_key.py --model deepseek-v4-pro -- python attribute.py ...

规则：
- 已存在的 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL 优先，不覆盖；
- key 只在子进程环境里，不落盘、不打印明文（只打掩码）。
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-flash"


def _cred_path() -> Path:
    override = os.environ.get("DSH_CREDENTIALS")
    if override:
        return Path(override)
    return Path(os.environ.get("USERPROFILE") or Path.home()) / ".dsh" / ".credentials.yaml"


def load_ref(name: str, path: Path | None = None) -> str | None:
    """从凭据库读任意 refs 项；不存在返回 None。"""
    path = path or _cred_path()
    if not path.exists():
        return None
    raw = path.read_text(encoding="utf-8", errors="replace")
    m = re.search(rf"{name}:\s*['\"]?([^\s'\"]+)", raw)
    return m.group(1) if m else None


def load_deepseek_key(path: Path | None = None) -> str:
    key = load_ref("DEEPSEEK_API_KEY", path)
    if not key:
        raise SystemExit(f"凭据里没有 DEEPSEEK_API_KEY：{path or _cred_path()}")
    return key


def _mask(key: str) -> str:
    return key[:5] + "…" + key[-4:] if len(key) > 8 else "<short>"


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    model = DEFAULT_MODEL
    if argv and argv[0] == "--model":
        model = argv[1]
        argv = argv[2:]
    if "--" in argv:
        i = argv.index("--")
        argv = argv[i + 1 :]
    if not argv:
        print("用法：python tools/run_with_key.py [--model NAME] -- <命令...>", file=sys.stderr)
        return 2

    os.environ.setdefault("OPENAI_API_KEY", load_deepseek_key())
    os.environ.setdefault("OPENAI_BASE_URL", DEFAULT_BASE_URL)
    os.environ.setdefault("OPENAI_MODEL", model)
    # 顺手注入百炼（dashscope）凭据，方便混合渲染；没有就跳过
    for name in ("DASHSCOPE_API_KEY", "DASHSCOPE_WORKSPACE_ID"):
        if name not in os.environ:
            val = load_ref(name)
            if val:
                os.environ[name] = val
    dashscope_note = (
        f"  DASHSCOPE={'on' if os.environ.get('DASHSCOPE_API_KEY') and os.environ.get('DASHSCOPE_WORKSPACE_ID') else 'off'}"
    )
    print(
        f"[env] OPENAI_API_KEY={_mask(os.environ['OPENAI_API_KEY'])}  "
        f"BASE_URL={os.environ['OPENAI_BASE_URL']}  MODEL={os.environ['OPENAI_MODEL']}"
        f"{dashscope_note}",
        file=sys.stderr,
    )
    return subprocess.call(argv)


if __name__ == "__main__":
    raise SystemExit(main())
