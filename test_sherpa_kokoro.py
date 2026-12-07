#!/usr/bin/env python3
"""novel2audiobook · SherpaKokoroBackend 单元测试（mock，不依赖真实模型文件）。"""

from __future__ import annotations

import shutil
import unittest
from dataclasses import dataclass
from pathlib import Path

from tts.base import TTSBackendUnavailableError, TTSError
from tts.sherpa_kokoro import SherpaKokoroBackend

WORKSPACE = Path(__file__).resolve().parent


@dataclass
class _FakeGeneratedAudio:
    samples: list[float]
    sample_rate: int = 24000


class _FakeOfflineTts:
    def __init__(self, num_speakers: int = 103, fail_on_text: str | None = None):
        self.num_speakers = num_speakers
        self.fail_on_text = fail_on_text
        self.speaker_names = {0: "zf_001", 1: "zf_002", 12: "zm_009"}
        self.calls: list[tuple[str, int, float]] = []

    def generate(self, text: str, sid: int = 0, speed: float = 1.0) -> _FakeGeneratedAudio:
        self.calls.append((text, sid, speed))
        if self.fail_on_text and self.fail_on_text in text:
            raise RuntimeError("模拟单句推理异常")
        return _FakeGeneratedAudio(samples=[0.0, 0.25, -0.25, 0.5, -0.5] * 20, sample_rate=24000)


class TestSherpaKokoroBackend(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = WORKSPACE / "_test_sherpa_tmp"
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_missing_model_dir_raises_unavailable_on_warmup(self):
        missing_dir = self.tmp_dir / "not_exist_model"
        backend = SherpaKokoroBackend(model_dir=missing_dir)
        with self.assertRaises(TTSBackendUnavailableError):
            backend.warmup()

    def test_sid_and_name_prefix_resolution(self):
        fake = _FakeOfflineTts(num_speakers=103)
        backend = SherpaKokoroBackend(model_dir=self.tmp_dir, _tts_factory=lambda _d: fake)
        backend.warmup()

        # sid:N 显式前缀
        audio1 = backend.synthesize("你好。", voice="sid:12", speed=1.1)
        self.assertEqual(audio1.sample_width, 2)
        self.assertEqual(audio1.sample_rate, 24000)
        self.assertEqual(fake.calls[-1][1], 12)

        # name:XXX 显式前缀
        backend.synthesize("再见。", voice="name:zf_002", speed=1.0)
        self.assertEqual(fake.calls[-1][1], 1)

        # 无前缀名字 & 纯数字
        backend.synthesize("测试一。", voice="zm_009")
        self.assertEqual(fake.calls[-1][1], 12)
        backend.synthesize("测试二。", voice="5")
        self.assertEqual(fake.calls[-1][1], 5)

    def test_unknown_or_out_of_range_voice_falls_back_to_default_sid(self):
        fake = _FakeOfflineTts(num_speakers=10)
        logs: list[str] = []
        backend = SherpaKokoroBackend(
            model_dir=self.tmp_dir, default_sid=0, log=logs.append, _tts_factory=lambda _d: fake
        )
        backend.warmup()

        backend.synthesize("未知名字。", voice="narrator_unknown")
        self.assertEqual(fake.calls[-1][1], 0)

        backend.synthesize("越界编号。", voice="sid:999")
        self.assertEqual(fake.calls[-1][1], 0)

        self.assertGreaterEqual(len(logs), 2)

    def test_synthesize_runtime_error_raises_ttserror_not_unavailable(self):
        fake = _FakeOfflineTts(fail_on_text="坏句")
        backend = SherpaKokoroBackend(model_dir=self.tmp_dir, _tts_factory=lambda _d: fake)
        backend.warmup()

        with self.assertRaises(TTSError) as ctx:
            backend.synthesize("这是一条坏句。", voice="sid:0")
        self.assertNotIsInstance(ctx.exception, TTSBackendUnavailableError)


if __name__ == "__main__":
    unittest.main(verbosity=2)
