"""在 DSH 沙箱（workspace-write）下跑全量单元测试。

背景：Windows 沙箱 + CPython 3.12 的 tempfile.mkdtemp 会生成「不可写」的目录
（0o700 的受保护 DACL 丢了继承 ACE），导致 12 个用到 TemporaryDirectory 的测试报
PermissionError。这里把 mkdtemp 指到工作区内的临时目录并放宽权限，仅用于测试。

用法：
    .\.venv\Scripts\python.exe tools\run_tests.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / "out" / "_tmp_tests"
TMP.mkdir(parents=True, exist_ok=True)

_orig_mkdtemp = tempfile.mkdtemp


def _mkdtemp(suffix=None, prefix=None, dir=None):
    """绕过 CPython 3.12 的 0o700 受保护 DACL：直接以 0o777 建目录。"""
    base = dir or tempfile.tempdir or str(TMP)
    name = (prefix or "tmp") + next(tempfile._get_candidate_names()) + (suffix or "")
    path = os.path.join(base, name)
    os.mkdir(path, 0o777)
    return path


tempfile.mkdtemp = _mkdtemp
tempfile.tempdir = str(TMP)


def main(argv: list[str] | None = None) -> int:
    pattern = "test_*.py"
    if argv:
        pattern = argv[0]
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT), pattern=pattern, top_level_dir=str(ROOT))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
