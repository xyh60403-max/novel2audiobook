#!/usr/bin/env python3
"""novel2audiobook · script.py 自动化单元测试（v3.0 规范）

v3.0 起 script.py 不再做说话人归属，因此断言改为：
  - 对话/独白的 speaker 一律为 "unknown"
  - 旁白的 speaker 一律为 None
  - inner 识别推迟到 attribute.py，本轮只保证类型不会误判为 inner
"""

import tempfile
import unittest
from pathlib import Path

import script

WORKSPACE = Path(__file__).resolve().parent


class TestScriptParser(unittest.TestCase):
    # ---- 段内混排 ----

    def test_mixed_narration_and_dialogue_split_into_three(self):
        text = "他推开门，雪之下冷冷地说：“你迟到了。”说完转身就走。"
        recs = script.parse_chapter(text, chapter_id="ch01")
        self.assertEqual(len(recs), 3)
        self.assertEqual(recs[0]["type"], "narration")
        self.assertIsNone(recs[0]["speaker"])
        self.assertEqual(recs[1]["type"], "dialogue")
        self.assertEqual(recs[1]["text"], "你迟到了。")
        self.assertEqual(recs[1]["speaker"], "unknown")
        self.assertEqual(recs[1]["speaker_conf"], 0.0)
        self.assertEqual(recs[2]["type"], "narration")
        self.assertEqual(recs[0]["id"], "ch01-p0001-s01")
        self.assertEqual(recs[1]["id"], "ch01-p0001-s02")
        self.assertEqual(recs[2]["id"], "ch01-p0001-s03")

    def test_span_tracks_original_text(self):
        text = "他推开门，雪之下冷冷地说：“你迟到了。”"
        recs = script.parse_chapter(text)
        for rec in recs:
            start, end = rec["span"]
            if rec["type"] == "dialogue":
                # 引号内的文本，不含引号
                self.assertEqual(text[start:end], "你迟到了。")
            else:
                self.assertEqual(text[start:end], rec["text"])

    # ---- 说话人归属已移除 ----

    def test_post_speaker_is_not_attributed_locally(self):
        text = "“真的吗？”林冲问道。"
        recs = script.parse_chapter(text, chapter_id="ch02")
        self.assertEqual(recs[0]["type"], "dialogue")
        self.assertEqual(recs[0]["text"], "真的吗？")
        self.assertEqual(recs[0]["speaker"], "unknown")
        self.assertEqual(recs[1]["type"], "narration")

    def test_pre_speaker_is_not_attributed_locally(self):
        text = "雪之下冷冷地说：“你迟到了。”"
        recs = script.parse_chapter(text)
        dlg = [r for r in recs if r["type"] == "dialogue"][0]
        self.assertEqual(dlg["speaker"], "unknown")

    def test_inner_monologue_is_deferred_to_llm(self):
        """v3.0：本地不再猜 inner，先按 dialogue 记录，交给 attribute.py 判定。"""
        text = "八幡心想：“又是这样。”"
        recs = script.parse_chapter(text)
        inner = [r for r in recs if r["type"] == "inner"]
        self.assertEqual(inner, [])
        dlg = [r for r in recs if r["type"] == "dialogue"]
        self.assertEqual(len(dlg), 1)
        self.assertEqual(dlg[0]["speaker"], "unknown")
        self.assertEqual(dlg[0]["text"], "又是这样。")

    # ---- 非对话引号 ----

    def test_non_dialogue_emphasis_quote_stays_narration(self):
        text = "这就是所谓的“黑暗森林”法则，没有人能轻易打破。"
        recs = script.parse_chapter(text)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["type"], "narration")
        self.assertIsNone(recs[0]["speaker"])

    def test_short_quote_without_punctuation_is_not_dialogue(self):
        text = "他低声骂了一句“蠢货”，转过身去。"
        recs = script.parse_chapter(text)
        self.assertTrue(all(r["type"] == "narration" for r in recs))

    # ---- 跨段对话 ----

    def test_cross_paragraph_dialogue(self):
        text = (
            "张三叹了口气说：“第一段话很长，还没有说完。\n"
            "第二段话接着说下去，现在才终于说完。”"
        )
        recs = script.parse_chapter(text)
        dlgs = [r for r in recs if r["type"] == "dialogue"]
        self.assertEqual(len(dlgs), 2)
        self.assertEqual(dlgs[0]["speaker"], "unknown")
        self.assertEqual(dlgs[1]["speaker"], "unknown")
        self.assertEqual(dlgs[0]["text"], "第一段话很长，还没有说完。")
        self.assertEqual(dlgs[1]["text"], "第二段话接着说下去，现在才终于说完。")

    def test_corner_quotes_supported(self):
        text = "雪乃轻声道：「明天见。」"
        recs = script.parse_chapter(text)
        dlg = [r for r in recs if r["type"] == "dialogue"][0]
        self.assertEqual(dlg["text"], "明天见。")
        self.assertEqual(dlg["speaker"], "unknown")

    def test_cross_paragraph_marks_continuation(self):
        """跨段对话的承接段必须带 continuation=True，供 render.py 用段内停顿。"""
        text = (
            "张三说：“第一段还没说完。\n"
            "第二段接着说完了。”"
        )
        dlgs = [r for r in script.parse_chapter(text) if r["type"] == "dialogue"]
        self.assertEqual(len(dlgs), 2)

        # 起始段：正常记录，不带标记
        self.assertNotIn("continuation", dlgs[0])
        # 承接段：必须带标记
        self.assertIs(dlgs[1].get("continuation"), True)

    def test_continuation_persists_across_three_paragraphs(self):
        """连续三段都没闭合时，第二、三段都应带 continuation。"""
        text = (
            "“第一段。\n"
            "第二段。\n"
            "第三段结束。”"
        )
        dlgs = [r for r in script.parse_chapter(text) if r["type"] == "dialogue"]
        self.assertEqual(len(dlgs), 3)
        self.assertNotIn("continuation", dlgs[0])
        self.assertIs(dlgs[1].get("continuation"), True)
        self.assertIs(dlgs[2].get("continuation"), True)

    def test_continuation_absent_on_normal_records(self):
        """普通记录不应带 continuation 字段，避免契约被污染。"""
        recs = script.parse_chapter("他推开门，雪之下说：“你迟到了。”")
        self.assertTrue(all("continuation" not in r for r in recs))
    # ---- 编码与噪声 ----

    def test_noise_line_filtering(self):
        text = "正文第一段。\n***\nPS：求月票求收藏！\n正文第二段。"
        recs = script.parse_chapter(text)
        self.assertEqual(len(recs), 2)
        self.assertEqual([r["text"] for r in recs], ["正文第一段。", "正文第二段。"])

    def test_gbk_encoding_auto_detection(self):
        # 直接在工作区写文件再清理：受限环境下系统临时目录不可用
        p = WORKSPACE / "_test_gbk_sample.txt"
        sample = "鲁镇的酒店的格局，是和别处不同的。"
        try:
            p.write_bytes(sample.encode("gb18030"))
            content, enc = script.read_text_auto(p)
            self.assertEqual(content, sample)
            self.assertIn(enc, ("gb18030", "gbk"))
        finally:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    # ---- 人工修订保护 ----

    def test_manual_revision_protection(self):
        text = "“抱歉抱歉！”"
        new_recs = script.parse_chapter(text, chapter_id="ch01")
        self.assertEqual(new_recs[0]["speaker"], "unknown")

        edited = [dict(new_recs[0], speaker="结衣", source="manual", review_status="corrected")]
        merged, preserved = script.merge_manual_revisions(new_recs, edited)
        self.assertEqual(preserved, 1)
        self.assertEqual(merged[0]["speaker"], "结衣")
        self.assertEqual(merged[0]["review_status"], "corrected")

    def test_manual_merge_requires_id_and_text_match(self):
        text = "“第一句。”"
        recs = script.parse_chapter(text)
        edited = [dict(recs[0], text="完全不同的文本", speaker="结衣", review_status="confirmed")]
        merged, preserved = script.merge_manual_revisions(recs, edited)
        self.assertEqual(preserved, 0)
        self.assertEqual(merged[0]["speaker"], "unknown")

    def test_is_manual_helper(self):
        self.assertTrue(script.is_manual({"review_status": "confirmed"}))
        self.assertTrue(script.is_manual({"review_status": "corrected"}))
        self.assertFalse(script.is_manual({"review_status": "pending"}))

    # ---- 统计与筛选 ----

    def test_stats_and_review_filter(self):
        text = (
            "四月，樱花落了一地。\n"
            "雪之下说：“你迟到了。”\n"
            "“抱歉抱歉！”"
        )
        recs = script.parse_chapter(text)
        stats = script.compute_stats(recs)
        self.assertEqual(stats["speech_total"], 2)
        self.assertEqual(stats["speech_speaker_known"], 0)
        self.assertEqual(stats["speech_speaker_unknown"], 2)
        self.assertAlmostEqual(stats["local_speaker_coverage"], 0.0)

        flagged = script.filter_needs_review(recs, threshold=0.7)
        self.assertEqual(len(flagged), 2)
        self.assertTrue(all(r["type"] == "dialogue" for r in flagged))

    def test_review_filter_skips_manual(self):
        recs = script.parse_chapter("“抱歉抱歉！”")
        recs[0]["review_status"] = "confirmed"
        self.assertEqual(script.filter_needs_review(recs), [])

    # ---- 契约完整性 ----

    def test_record_has_all_contract_fields(self):
        recs = script.parse_chapter("“走吧。”")
        expected = {
            "id", "type", "text", "speaker", "emotion",
            "type_conf", "speaker_conf", "source", "review_status", "span",
        }
        self.assertEqual(set(recs[0].keys()), expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
