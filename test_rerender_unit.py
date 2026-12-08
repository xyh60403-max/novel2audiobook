"""rerender_unit.py 的拼接/多 unit 顺序测试。"""

from __future__ import annotations

import sys
import unittest
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))

import rerender_unit as ru  # noqa: E402

SR = 24000


def _timeline() -> list[dict]:
    return [
        {"unit": 1, "start": 0.0, "end": 0.1, "ids": ["a"], "text": "a"},
        {"unit": 2, "start": 0.1, "end": 0.2, "ids": ["b"], "text": "b"},
        {"unit": 3, "start": 0.2, "end": 0.3, "ids": ["c"], "text": "c"},
    ]


class TestSpliceUnit(unittest.TestCase):
    def test_variable_length_shifts_following_units(self):
        source = array("h", [1000] * (SR // 10) * 3)
        original = array("h", source)
        new = array("h", [800] * int(SR * 0.15))
        patched, tl, delta = ru.splice_unit(source, _timeline(), 1, new)
        self.assertAlmostEqual(delta, 0.05, places=3)
        self.assertEqual(len(patched), len(source) + int(SR * 0.05))
        self.assertAlmostEqual(tl[0]["end"], 0.15, places=3)
        self.assertAlmostEqual(tl[1]["start"], 0.15, places=3)
        self.assertAlmostEqual(tl[2]["start"], 0.25, places=3)
        self.assertEqual(source, original)
        self.assertEqual(_timeline()[0]["end"], 0.1)

    def test_boundaries_are_faded_to_zero(self):
        source = array("h", [1000] * (SR // 10) * 3)
        new = array("h", [800] * (SR // 10))
        patched, _, _ = ru.splice_unit(source, _timeline(), 2, new, fade_ms=8)
        start = SR // 10
        end = start + len(new)
        self.assertEqual(patched[start - 1], 0)
        self.assertEqual(patched[start], 0)
        self.assertEqual(patched[end - 1], 0)
        self.assertEqual(patched[end], 0)

    def test_multi_unit_cumulative_offsets_descending(self):
        # 先 patch 后一个 unit，再 patch 前一个；累计 Δt 不能错位
        source = array("h", [1000] * (SR // 10) * 3)
        tl = _timeline()
        source, tl, d2 = ru.splice_unit(source, tl, 2, array("h", [800] * int(SR * 0.15)))
        source, tl, d1 = ru.splice_unit(source, tl, 1, array("h", [800] * int(SR * 0.15)))
        self.assertAlmostEqual(d2, 0.05, places=3)
        self.assertAlmostEqual(d1, 0.05, places=3)
        self.assertAlmostEqual(tl[0]["end"], 0.15, places=3)
        self.assertAlmostEqual(tl[1]["start"], 0.15, places=3)
        self.assertAlmostEqual(tl[1]["end"], 0.30, places=3)
        self.assertAlmostEqual(tl[2]["start"], 0.30, places=3)
        self.assertAlmostEqual(tl[2]["end"], 0.40, places=3)


class TestParseUnits(unittest.TestCase):
    def test_parse_and_sort_descending(self):
        self.assertEqual(ru.parse_units("90-92,82,83,82"), [92, 91, 90, 83, 82])

    def test_reject_zero(self):
        with self.assertRaises(ValueError):
            ru.parse_units("0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
