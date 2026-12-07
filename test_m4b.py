#!/usr/bin/env python3
"""tools/make_m4b.py 的单元测试（真实调用内置 ffmpeg，缺 ffmpeg 时跳过）。"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))

import make_m4b  # noqa: E402


def write_wav(path: Path, seconds: float = 0.4, rate: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x01\x00" * int(rate * seconds))
    return path


class TestMetadata(unittest.TestCase):
    def test_build_ffmetadata(self):
        meta = make_m4b.build_ffmetadata(
            [
                {"title": "第一章", "start": 0.0, "end": 12.345},
                {"title": "第二章", "start": 12.345, "end": 20.0},
            ],
            title="Arc 1",
            artist="作者",
        )
        self.assertTrue(meta.startswith(";FFMETADATA1\n"))
        self.assertIn("title=Arc 1", meta)
        self.assertIn("artist=作者", meta)
        self.assertIn("START=0", meta)
        self.assertIn("END=12345", meta)
        self.assertIn("title=第一章", meta)

    def test_escape_special_characters(self):
        meta = make_m4b.build_ffmetadata([{"title": "a=b;c#d\\e", "start": 0, "end": 1}])
        self.assertIn("title=a\\=b\\;c\\#d\\\\e", meta)

    def test_invalid_chapter_skipped(self):
        meta = make_m4b.build_ffmetadata([{"title": "坏", "start": 5, "end": 5}])
        self.assertNotIn("[CHAPTER]", meta)

    def test_compute_chapters_cumulative(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = write_wav(Path(tmp) / "ep01.wav", 0.5)
            b = write_wav(Path(tmp) / "ep02.wav", 0.3)
            chapters = make_m4b.compute_chapters([a, b], ["第一话", ""])
            self.assertEqual(len(chapters), 2)
            self.assertEqual(chapters[0]["title"], "第一话")
            self.assertEqual(chapters[1]["title"], "ep02")
            self.assertAlmostEqual(chapters[0]["start"], 0.0, places=3)
            self.assertAlmostEqual(chapters[0]["end"], 0.5, places=3)
            self.assertAlmostEqual(chapters[1]["start"], 0.5, places=3)
            self.assertAlmostEqual(chapters[1]["end"], 0.8, places=3)


class TestMakeM4B(unittest.TestCase):
    def setUp(self):
        self.ffmpeg = make_m4b.find_ffmpeg()
        if self.ffmpeg is None:
            self.skipTest("没有 ffmpeg（也不该在 B2 之后出现）")

    def test_single_wav_with_chapters(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = write_wav(Path(tmp) / "ch01.wav", 0.6)
            out = Path(tmp) / "ch01.m4b"
            make_m4b.make_m4b(
                [wav],
                out,
                title="第一章",
                chapters=[
                    {"title": "上半", "start": 0.0, "end": 0.3},
                    {"title": "下半", "start": 0.3, "end": 0.6},
                ],
                log=lambda _m: None,
            )
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 0)
            self.assertEqual(out.read_bytes()[4:8], b"ftyp")
            probe = subprocess.run(
                [self.ffmpeg, "-hide_banner", "-i", str(out)],
                capture_output=True, text=True,
            )
            self.assertIn("Chapter", probe.stderr)
            self.assertIn("上半", probe.stderr)

    def test_multi_wav_concat_with_titles(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = write_wav(Path(tmp) / "ep01.wav", 0.4)
            b = write_wav(Path(tmp) / "ep02.wav", 0.4)
            out = Path(tmp) / "arc1.m4b"
            make_m4b.make_m4b([a, b], out, title="Arc 1", titles=["ep01", "ep02"], log=lambda _m: None)
            self.assertTrue(out.exists())
            probe = subprocess.run(
                [self.ffmpeg, "-hide_banner", "-i", str(out)],
                capture_output=True, text=True,
            )
            self.assertIn("Chapter", probe.stderr)

    def test_chapters_json_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = write_wav(Path(tmp) / "ch01.wav", 0.6)
            meta = Path(tmp) / "chapters.json"
            meta.write_text(
                json.dumps([{"title": "唯一章", "start": 0, "end": 0.6}], ensure_ascii=False),
                encoding="utf-8",
            )
            chapters = make_m4b.load_chapters(meta)
            out = Path(tmp) / "ch01.m4b"
            make_m4b.make_m4b([wav], out, chapters=chapters, log=lambda _m: None)
            self.assertTrue(out.exists())

    def test_missing_ffmpeg_raises_without_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = write_wav(Path(tmp) / "ch01.wav", 0.3)
            out = Path(tmp) / "ch01.m4b"
            with mock.patch.object(make_m4b, "find_ffmpeg", return_value=None):
                with self.assertRaises(make_m4b.M4BError):
                    make_m4b.make_m4b([wav], out, log=lambda _m: None)
            self.assertFalse(out.exists())

    def test_missing_input_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(make_m4b.M4BError):
                make_m4b.make_m4b([Path(tmp) / "nope.wav"], Path(tmp) / "x.m4b", log=lambda _m: None)

    def test_cli_returns_2_on_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = make_m4b.main([str(Path(tmp) / "nope.wav"), "-o", str(Path(tmp) / "x.m4b")])
            self.assertEqual(code, 2)

    def test_cli_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = write_wav(Path(tmp) / "ch01.wav", 0.4)
            out = Path(tmp) / "ch01.m4b"
            code = make_m4b.main([str(wav), "-o", str(out), "--title", "测试"])
            self.assertEqual(code, 0)
            self.assertTrue(out.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
