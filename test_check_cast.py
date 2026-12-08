"""tools/check_cast.py 的单元测试（纯静态，不联网）。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))

import check_cast  # noqa: E402


def _write(tmp: str, data: dict) -> Path:
    path = Path(tmp) / "cast.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


class TestCheckCast(unittest.TestCase):
    def _issues(self, data: dict, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            return check_cast.check_cast(_write(tmp, data), **kwargs)

    def test_valid_edge_cast_passes(self):
        issues = self._issues(
            {
                "narrator": {"voice": "zh-CN-YunyangNeural"},
                "characters": {
                    "小明": {"aliases": ["阿明"], "voice": "zh-CN-YunxiNeural", "speed": 1.0}
                },
            }
        )
        self.assertEqual([i for i in issues if i.level == "error"], [])

    def test_edge_rejects_sid_voice(self):
        issues = self._issues({"characters": {"佩特拉": {"voice": "sid:17", "speed": 1.06}}})
        self.assertTrue(any("sid" in i.message for i in issues if i.level == "error"))

    def test_sherpa_accepts_sid_voice(self):
        issues = self._issues(
            {"characters": {"甲": {"voice": "sid:17"}}}, default_backend="sherpa_kokoro"
        )
        self.assertEqual([i for i in issues if i.level == "error"], [])

    def test_dashscope_accepts_custom_voice(self):
        issues = self._issues(
            {"characters": {"拉姆": {"voice": "xuyuyuan_v3.1", "backend": "dashscope"}}}
        )
        self.assertEqual([i for i in issues if i.level == "error"], [])

    def test_dashscope_rejects_edge_voice(self):
        issues = self._issues(
            {"characters": {"拉姆": {"voice": "zh-CN-XiaoyiNeural", "backend": "dashscope"}}}
        )
        self.assertTrue(any(i.level == "error" for i in issues))

    def test_duplicate_alias_across_characters(self):
        issues = self._issues(
            {
                "characters": {
                    "甲": {"voice": "zh-CN-YunxiNeural", "aliases": ["小明"]},
                    "小明": {"voice": "zh-CN-YunxiNeural"},
                }
            }
        )
        self.assertTrue(
            any(("已被" in i.message or "冲突" in i.message) and i.level == "error" for i in issues)
        )

    def test_one_char_alias_warns(self):
        issues = self._issues(
            {"characters": {"帕克": {"voice": "zh-CN-YunxiaNeural", "aliases": ["猫"]}}}
        )
        self.assertTrue(any(i.level == "warning" and "1 字符" in i.message for i in issues))
        self.assertFalse(any(i.level == "error" for i in issues))

    def test_one_char_alias_strict_errors(self):
        issues = self._issues(
            {"characters": {"帕克": {"voice": "zh-CN-YunxiaNeural", "aliases": ["猫"]}}},
            strict=True,
        )
        self.assertTrue(any(i.level == "error" and "1 字符" in i.message for i in issues))

    def test_missing_voice(self):
        issues = self._issues({"characters": {"甲": {"speed": 1.0}}})
        self.assertTrue(any("voice 为空" in i.message for i in issues if i.level == "error"))

    def test_bad_pitch(self):
        issues = self._issues(
            {"characters": {"甲": {"voice": "zh-CN-YunxiNeural", "pitch": "12"}}}
        )
        self.assertTrue(any("pitch" in i.message for i in issues if i.level == "error"))

    def test_missing_ref_audio(self):
        issues = self._issues(
            {
                "characters": {
                    "甲": {
                        "voice": "qwen",
                        "backend": "http_tts",
                        "ref_audio": "voices/nope.wav",
                    }
                }
            }
        )
        self.assertTrue(
            any("ref_audio 不存在" in i.message for i in issues if i.level == "error")
        )

    def test_narrator_sid_with_edge(self):
        issues = self._issues(
            {
                "narrator": {"voice": "sid:1"},
                "characters": {"甲": {"voice": "zh-CN-YunxiNeural"}},
            }
        )
        self.assertTrue(any(i.where == "narrator" and i.level == "error" for i in issues))


if __name__ == "__main__":
    unittest.main(verbosity=2)
