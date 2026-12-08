"""tools/build_cast.py 的单元测试（不调 API）。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))

import build_cast  # noqa: E402

# 版权样例：只在本地开发库存在；干净开源库缺文件时自动 skip（B 方案）
BOOK_FIXTURE = ROOT / "book" / "hp_test.txt"
HAS_BOOK_FIXTURE = BOOK_FIXTURE.exists()


class TestBuildCast(unittest.TestCase):
    def test_truncate_head_tail(self):
        text = "甲" * 20000
        out = build_cast.truncate_head_tail(text, max_chars=12000)
        self.assertLessEqual(len(out), 12000 + 8)
        self.assertTrue(out.startswith("甲" * 100))
        self.assertTrue(out.endswith("甲" * 100))
        self.assertIn("……", out)

    def test_truncate_keeps_short_text(self):
        self.assertEqual(build_cast.truncate_head_tail("短文本", 12000), "短文本")

    def test_truncate_includes_middle_characters(self):
        text = "甲" * 4000 + "【关键角色】菲莉丝" + "乙" * 4000
        out = build_cast.truncate_head_tail(text, max_chars=3000)
        self.assertIn("菲莉丝", out)
        self.assertLessEqual(len(out), 3000 + 20)

    def test_assign_voices_distinct_females(self):
        chars = {
            "甲": {"gender": "female", "age": "young", "aliases": [], "traits": "a"},
            "乙": {"gender": "female", "age": "young", "aliases": [], "traits": "b"},
            "丙": {"gender": "male", "age": "adult", "aliases": [], "traits": "c"},
        }
        out = build_cast.assign_voices(chars)
        self.assertNotEqual(out["甲"]["voice"], out["乙"]["voice"])
        self.assertEqual(out["丙"]["voice"], "sid:102")
        self.assertEqual(out["甲"]["voice"], "sid:12")
        self.assertEqual(out["乙"]["voice"], "sid:13")

    def test_assign_voices_respects_base(self):
        base = {"characters": {"甲": {"voice": "sid:80", "speed": 1.1, "gain_db": 5, "traits": "旧"}}}
        out = build_cast.assign_voices({"甲": {"gender": "female", "age": "young", "aliases": []}, "乙": {"gender": "female", "age": "adult", "aliases": []}}, base)
        self.assertEqual(out["甲"]["voice"], "sid:80")
        self.assertEqual(out["乙"]["voice"], "sid:20")

    def test_assign_voices_voice_presentation_override(self):
        out = build_cast.assign_voices(
            {
                "甲": {
                    "gender": "male",
                    "age": "adult",
                    "aliases": [],
                    "traits": "",
                    "voice_presentation": "female",
                }
            }
        )
        self.assertNotEqual(out["甲"]["voice"], "sid:102")
        self.assertEqual(out["甲"]["voice_presentation"], "female")

    def test_assign_voices_infers_female_presentation_from_traits(self):
        out = build_cast.assign_voices(
            {
                "甲": {
                    "gender": "male",
                    "age": "adult",
                    "aliases": [],
                    "traits": "男娘，外表少女，语气可爱",
                }
            }
        )
        self.assertNotEqual(out["甲"]["voice"], "sid:102")
        self.assertEqual(out["甲"]["voice_presentation"], "female")

    def test_merge_characters(self):
        groups = [
            [{"name": "甲", "aliases": ["阿甲"], "gender": "male", "age": "unknown", "importance": "supporting", "traits": "短"}],
            [{"name": "甲", "aliases": ["甲哥"], "gender": "unknown", "age": "young", "importance": "main", "traits": "更长一点的描述"}],
        ]
        merged = build_cast.merge_characters(groups)
        self.assertEqual(merged["甲"]["aliases"], ["阿甲", "甲哥"])
        self.assertEqual(merged["甲"]["importance"], "main")
        self.assertEqual(merged["甲"]["age"], "young")
        self.assertEqual(merged["甲"]["traits"], "更长一点的描述")

    @unittest.skipUnless(HAS_BOOK_FIXTURE, "需要本地 book/hp_test.txt（版权样例，不随仓库发布）")
    def test_build_draft_with_fake_client(self):
        class Fake:
            usage = {}
            def __init__(self):
                self.calls = 0
            def complete(self, messages):
                self.calls += 1
                return json.dumps(
                    [
                        {"name": "张三", "aliases": ["老张"], "gender": "male", "age": "adult",
                         "importance": "main", "traits": "爱喝酒"},
                        {"name": "李四", "aliases": [], "gender": "female", "age": "young",
                         "importance": "supporting", "traits": "话少"},
                    ],
                    ensure_ascii=False,
                )
        draft = build_cast.build_draft([Path("book/hp_test.txt")], client=Fake())
        self.assertEqual(draft["narrator"]["voice"], "sid:50")
        self.assertEqual(draft["characters"]["张三"]["voice"], "sid:102")
        self.assertTrue(draft["characters"]["李四"]["voice"].startswith("sid:"))
        self.assertIn("_meta", draft)


    @unittest.skipUnless(HAS_BOOK_FIXTURE, "需要本地 book/hp_test.txt（版权样例，不随仓库发布）")
    def test_build_draft_preserves_base_extensions_and_narrator(self):
        base = {
            "narrator": {
                "voice": "zh-CN-YunyangNeural",
                "speed": 0.98,
                "backend": "",
                "gain_db": -1.2,
            },
            "characters": {
                "甲": {
                    "aliases": ["阿甲"],
                    "voice": "xuyuyuan_v3.1",
                    "speed": 1.0,
                    "backend": "dashscope",
                    "style": "冷淡、毒舌",
                    "pitch": "+3Hz",
                    "ref_audio": "voices/甲.wav",
                    "traits": "旧 traits",
                },
                "丙": {
                    "aliases": [],
                    "voice": "sid:80",
                    "speed": 1.05,
                    "gain_db": 2.5,
                    "traits": "已定稿",
                },
            },
        }

        class Fake:
            usage = {}

            def complete(self, messages):
                return json.dumps(
                    [
                        {
                            "name": "甲",
                            "aliases": ["新别名"],
                            "gender": "male",
                            "age": "adult",
                            "importance": "main",
                            "traits": "更长的描述",
                        },
                        {
                            "name": "乙",
                            "aliases": [],
                            "gender": "female",
                            "age": "young",
                            "importance": "supporting",
                            "traits": "话少",
                        },
                    ],
                    ensure_ascii=False,
                )

        with tempfile.TemporaryDirectory() as tmp:
            base_path = Path(tmp) / "base.json"
            base_path.write_text(json.dumps(base, ensure_ascii=False), encoding="utf-8")
            draft = build_cast.build_draft(
                [Path("book/hp_test.txt")], base_cast=base_path, client=Fake()
            )

        jia = draft["characters"]["甲"]
        self.assertEqual(jia["backend"], "dashscope")
        self.assertEqual(jia["style"], "冷淡、毒舌")
        self.assertEqual(jia["pitch"], "+3Hz")
        self.assertEqual(jia["ref_audio"], "voices/甲.wav")
        self.assertEqual(jia["voice"], "xuyuyuan_v3.1")
        self.assertNotIn("gain_db", jia)
        self.assertIn("阿甲", jia["aliases"])
        self.assertIn("新别名", jia["aliases"])
        self.assertEqual(draft["characters"]["丙"]["gain_db"], 2.5)
        self.assertEqual(draft["narrator"], base["narrator"])
        self.assertEqual(draft["characters"]["乙"]["voice"], "sid:12")

    def test_format_summary_handles_inherited_without_hint(self):
        draft = {"characters": {"昴": {"voice": "sid:1", "speed": 1.0}}}
        text = "\n".join(build_cast.format_summary(draft))
        self.assertIn("昴", text)
        self.assertIn("sid:1", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
