"""tools/lint_script.py 的单元测试（纯本地，不联网）。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))

import lint_script  # noqa: E402

CAST = {
    "characters": {
        "张三": {"aliases": ["阿三"]},
        "李四": {"aliases": []},
        "王五": {"aliases": ["小五"]},
    }
}


def _rec(rid: str, kind: str, text: str, speaker=None) -> dict:
    return {"id": rid, "type": kind, "text": text, "speaker": speaker}


def _write_cast() -> Path:
    path = Path(tempfile.mkdtemp()) / "cast.json"
    path.write_text(json.dumps(CAST, ensure_ascii=False), encoding="utf-8")
    return path


def _run(records):
    roster, by_canon = lint_script.load_cast(_write_cast())
    return lint_script.lint_records(records, roster, by_canon)


class TestLintRules(unittest.TestCase):
    def rules(self, records):
        return {i.rule for i in _run(records)}

    def test_adjacent_same_speaker(self):
        records = [_rec(f"p{i}", "dialogue", "同一人连说。", "张三") for i in range(3)]
        self.assertIn("ADJACENT_SAME_SPEAKER", self.rules(records))

    def test_vocative_self(self):
        records = [_rec("p1", "dialogue", "张三大人，请听我说。", "张三")]
        self.assertIn("VOCATIVE_SELF", self.rules(records))

    def test_unseen_supporting(self):
        records = [_rec("p1", "dialogue", "我是谁？", "赵六")]
        self.assertIn("UNSEEN_SUPPORTING", self.rules(records))

    def test_long_no_action(self):
        records = [
            _rec("p1", "dialogue", "一。", "张三"),
            _rec("p2", "dialogue", "二。", "李四"),
            _rec("p3", "dialogue", "三。", "张三"),
            _rec("p4", "dialogue", "四。", "李四"),
            _rec("p5", "dialogue", "五。", "张三"),
        ]
        self.assertIn("LONG_NO_ACTION", self.rules(records))

    def test_degraded_with_nearby_cue(self):
        records = [
            _rec("p1", "narration", "张三看了他一眼。"),
            _rec("p2", "dialogue", "这到底是怎么回事呢。", "unknown"),
        ]
        self.assertIn("DEGRADED_WITH_NEARBY_CUE", self.rules(records))

    def test_short_exclamation_is_suppressed(self):
        records = [
            _rec("p1", "narration", "张三看了他一眼。"),
            _rec("p2", "dialogue", "咦？", "unknown"),
        ]
        self.assertNotIn("DEGRADED_WITH_NEARBY_CUE", self.rules(records))

    def test_inner_unknown_is_flagged(self):
        records = [_rec("p1", "inner", "这是很长的一段内心独白。", None)]
        self.assertIn("DEGRADED_WITH_NEARBY_CUE", self.rules(records))

    def test_clean_records_have_no_issues(self):
        records = [
            _rec("p1", "narration", "张三走了进来。"),
            _rec("p2", "dialogue", "你好。", "张三"),
        ]
        self.assertEqual(_run(records), [])

    def test_corrected_line_is_skipped(self):
        rec = _rec("p1", "dialogue", "张三大人，请听我说。", "张三")
        rec["review_status"] = "corrected"
        self.assertNotIn("VOCATIVE_SELF", self.rules([rec]))

    def test_self_intro_unknown_is_flagged(self):
        records = [_rec("p1", "dialogue", "我的名字叫张三！请多指教。", "unknown")]
        self.assertIn("SELF_INTRO", self.rules(records))

    def test_self_intro_correct_speaker_not_flagged(self):
        records = [_rec("p1", "dialogue", "我的名字叫张三！请多指教。", "张三")]
        self.assertNotIn("SELF_INTRO", self.rules(records))

    def test_integration_with_real_cast_structure(self):
        records = [
            _rec("p1", "dialogue", "张三大人，请听我说。", "张三"),
            _rec("p2", "narration", "张三看了他一眼。"),
            _rec("p3", "dialogue", "这到底是怎么回事呢。", "unknown"),
            _rec("p4", "inner", "这是很长的一段内心独白。", None),
        ]
        rules = {i.rule for i in _run(records)}
        self.assertIn("VOCATIVE_SELF", rules)
        self.assertIn("DEGRADED_WITH_NEARBY_CUE", rules)

    def test_lint_file_reads_jsonl_and_cast(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "s.jsonl"
            script.write_text(
                "\n".join(
                    json.dumps(r, ensure_ascii=False)
                    for r in [_rec("p1", "dialogue", "张三大人，请听我说。", "张三")]
                )
                + "\n",
                encoding="utf-8",
            )
            cast = Path(tmp) / "c.json"
            cast.write_text(json.dumps(CAST, ensure_ascii=False), encoding="utf-8")
            issues = lint_script.lint_file(script, cast)
        self.assertTrue(any(i.rule == "VOCATIVE_SELF" for i in issues))


class TestCh01GoldenStructures(unittest.TestCase):
    """ch01 的 3 类结构（脱敏、无原文）：会议问答 / 自嘲+旁白点名 / inner 未标人。"""

    def test_three_structures_are_flagged(self):
        records = [
            _rec("g1", "dialogue", "张三大人，王都的事可是他的功绩啊……", "unknown"),
            _rec("g2", "narration", "张三看了他一眼。"),
            _rec("g3", "dialogue", "既然要撒娇，当然就要撒娇到最后呀。", "unknown"),
            _rec("g4", "narration", "张三缩起身子垂下脑袋。"),
            _rec("g5", "inner", "李四真是的，不要每次相见就扰乱我的心啦。", None),
        ]
        issues = _run(records)
        hits = [i for i in issues if i.rule == "DEGRADED_WITH_NEARBY_CUE"]
        self.assertGreaterEqual(len(hits), 3, [i.record_id for i in hits])


class TestRest1SelfIntroGolden(unittest.TestCase):
    """rest1 p0132 的脱敏结构：第一人称自报家门 + 说话人未标。"""

    def test_self_intro_unknown_is_flagged(self):
        records = [_rec("rest1-golden", "dialogue", "我的名字叫张三！请多指教。", "unknown")]
        self.assertIn("SELF_INTRO", {i.rule for i in _run(records)})


if __name__ == "__main__":
    unittest.main(verbosity=2)
