"""tools/quality_gate.py 的单元测试。"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))

import quality_gate  # noqa: E402


class TestQualityGate(unittest.TestCase):
    def test_small_sample_skips_percentage_gate(self):
        # rest1 实况：6 句对话、66.7%，应判 SMALL_SAMPLE 而不是 RED
        self.assertEqual(quality_gate.verdict(6, 66.7), "SMALL_SAMPLE")

    def test_normal_sample_below_threshold_is_red(self):
        self.assertEqual(quality_gate.verdict(30, 80.0), "RED")

    def test_normal_sample_above_threshold_is_ok(self):
        self.assertEqual(quality_gate.verdict(30, 90.0), "OK")

    def test_absolute_degraded_forces_listen_not_rerun(self):
        self.assertEqual(quality_gate.verdict(100, 90.0, degraded=31), "FORCE_LISTEN")
        self.assertEqual(quality_gate.verdict(100, 90.0, degraded=30), "OK")
        # ch03 实况：87.9% 过线，但 42 句降级 >30，仍应强制抽听
        self.assertEqual(quality_gate.verdict(347, 87.9, degraded=42), "FORCE_LISTEN")

    def test_compute_counts_unknown_dialogue_only(self):
        records = [
            {"type": "dialogue", "speaker": "甲"},
            {"type": "dialogue", "speaker": "unknown"},
            {"type": "narration", "speaker": None},
            {"type": "inner", "speaker": None},
        ]
        self.assertEqual(quality_gate.compute(records), (2, 1, 50.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
