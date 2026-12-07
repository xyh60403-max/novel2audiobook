#!/usr/bin/env python3
"""tools/eval_speaker.py 的单元测试：抽样、打分口径、报告格式。"""

import sys
import unittest
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKSPACE / "tools"))

import eval_speaker  # noqa: E402


def rec(rid, rtype="dialogue", text="台词。", speaker="unknown"):
    return {"id": rid, "type": rtype, "text": text, "speaker": speaker}


class TestBuildCases(unittest.TestCase):
    def test_build_samples_dialogues_with_context(self):
        records = [rec(f"p{i:02d}", text=f"第{i}句") for i in range(10)]
        cases = eval_speaker.build_cases(records, n=4, seed="t", context=2)
        self.assertEqual(len(cases), 4)
        for case in cases:
            self.assertEqual(case["human"], None)
            self.assertIn("predicted", case)
            self.assertIn("before", case)
        self.assertTrue(all(c["type"] == "dialogue" for c in cases))

    def test_build_skips_narration(self):
        records = [
            rec("a", "narration", "旁白", None),
            rec("b", "dialogue", "对话", "昴"),
            rec("c", "inner", "独白", "昴"),
        ]
        cases = eval_speaker.build_cases(records, n=5, seed="t")
        self.assertEqual([c["id"] for c in cases], ["b", "c"])

    def test_build_is_reproducible(self):
        records = [rec(f"p{i:02d}") for i in range(20)]
        a = eval_speaker.build_cases(records, n=6, seed="same")
        b = eval_speaker.build_cases(records, n=6, seed="same")
        self.assertEqual([c["id"] for c in a], [c["id"] for c in b])


class TestScore(unittest.TestCase):
    def _cases(self):
        return [
            {"id": "1", "predicted": "昴", "human": "昴"},
            {"id": "2", "predicted": "昴", "human": "帕克"},
            {"id": "3", "predicted": "帕克", "human": "帕克"},
            {"id": "4", "predicted": "unknown", "human": "雷姆"},
            {"id": "5", "predicted": "unknown", "human": None},
        ]

    def test_metrics_and_denominators(self):
        result = eval_speaker.score(self._cases())
        c = result["counts"]
        self.assertEqual(c["total"], 5)          # 覆盖率分母 = 全部样本
        self.assertEqual(c["predicted_known"], 3)
        self.assertEqual(c["answered"], 3)       # 准确率分母 = 有人工答案的自动判定
        self.assertEqual(c["correct"], 2)
        self.assertEqual(c["wrong"], 1)
        self.assertEqual(c["unknown"], 2)
        self.assertAlmostEqual(result["coverage"], 0.6, places=3)
        self.assertAlmostEqual(result["accuracy"], round(2 / 3, 4), places=4)
        self.assertAlmostEqual(result["error_rate"], round(1 / 3, 4), places=4)
        self.assertAlmostEqual(result["unknown_ratio"], 0.4, places=3)
        self.assertEqual(result["wrong_ids"], ["2"])

    def test_blank_means_agree_counts_correct_prediction(self):
        cases = [
            {"id": "1", "predicted": "昴", "human": None},
            {"id": "2", "predicted": "unknown", "human": None},
            {"id": "3", "predicted": "帕克", "human": "雷姆"},
        ]
        result = eval_speaker.score(cases, blank_means_agree=True)
        c = result["counts"]
        self.assertEqual(c["total"], 3)
        self.assertEqual(c["predicted_known"], 2)
        self.assertEqual(c["answered"], 2)
        self.assertEqual(c["correct"], 1)
        self.assertEqual(c["wrong"], 1)
        self.assertAlmostEqual(result["coverage"], round(2 / 3, 4), places=4)

    def test_report_has_numerators(self):
        result = eval_speaker.score(self._cases())
        text = eval_speaker.format_report(result, Path("eval/x.jsonl"))
        self.assertIn("自动判定覆盖率", text)
        self.assertIn("错误归属率", text)
        self.assertIn("(3/5)", text)

    def test_is_known(self):
        self.assertTrue(eval_speaker._is_known("昴"))
        self.assertFalse(eval_speaker._is_known("unknown"))
        self.assertFalse(eval_speaker._is_known(""))
        self.assertFalse(eval_speaker._is_known(None))


class TestCompareAndCI(unittest.TestCase):
    def test_apply_run_replaces_predictions_keeps_human(self):
        cases = [
            {"id": "a", "predicted": "unknown", "human": "昴"},
            {"id": "b", "predicted": "帕克", "human": "帕克"},
        ]
        run = [{"id": "a", "speaker": "昴"}, {"id": "b", "speaker": "昴"}]
        out = eval_speaker.apply_run(cases, run)
        self.assertEqual([c["predicted"] for c in out], ["昴", "昴"])
        self.assertEqual([c["human"] for c in out], ["昴", "帕克"])

    def test_apply_run_missing_id_becomes_unknown(self):
        cases = [{"id": "a", "predicted": "帕克", "human": "帕克"}]
        out = eval_speaker.apply_run(cases, [])
        self.assertIsNone(out[0]["predicted"])
        result = eval_speaker.score(out)
        self.assertEqual(result["counts"]["predicted_known"], 0)

    def test_wilson_lower_is_conservative(self):
        self.assertEqual(eval_speaker.wilson_lower(0, 0), 0.0)
        lower = eval_speaker.wilson_lower(25, 25)
        self.assertLess(lower, 1.0)
        self.assertGreater(lower, 0.85)
        self.assertLess(eval_speaker.wilson_lower(1, 2), 0.5)

    def test_report_shows_confidence_lower_bound(self):
        result = eval_speaker.score([
            {"id": "1", "predicted": "昴", "human": "昴"},
            {"id": "2", "predicted": "帕克", "human": "帕克"},
        ])
        text = eval_speaker.format_report(result, Path("x"))
        self.assertIn("置信下限", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
