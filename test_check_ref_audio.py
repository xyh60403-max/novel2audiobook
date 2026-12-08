"""tools/check_ref_audio.py 的单元测试（纯本地 WAV，不联网）。"""

import array
import json
import math
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))

import check_ref_audio  # noqa: E402


def _make_wav(
    path: Path, seconds: float = 5.0, rate: int = 32000, channels: int = 1, amp: int = 3000
) -> None:
    frames = array.array("h")
    total = int(seconds * rate)
    for i in range(total):
        value = int(amp * math.sin(2 * math.pi * 220 * i / rate)) if amp else 0
        for _ in range(channels):
            frames.append(value)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(frames.tobytes())


def _make_txt(wav: Path, text: str = "如果从这里开始的话") -> Path:
    txt = wav.with_suffix(".txt")
    txt.write_text(text, encoding="utf-8")
    return txt


class TestCheckRefAudio(unittest.TestCase):
    def test_valid_wav_and_sidecar_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "rem.wav"
            _make_wav(wav)
            _make_txt(wav)
            issues = check_ref_audio.check_wav(wav)
        self.assertEqual([i for i in issues if i.level == "error"], [])

    def test_missing_wav(self):
        issues = check_ref_audio.check_wav("nope/rem.wav")
        self.assertTrue(any("WAV 不存在" in i.message for i in issues))

    def test_missing_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "rem.wav"
            _make_wav(wav)
            issues = check_ref_audio.check_wav(wav)
        self.assertTrue(any("缺少同名转写" in i.message for i in issues if i.level == "error"))

    def test_empty_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "rem.wav"
            _make_wav(wav)
            _make_txt(wav, "   ")
            issues = check_ref_audio.check_wav(wav)
        self.assertTrue(any("为空" in i.message for i in issues if i.level == "error"))

    def test_too_short_is_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "rem.wav"
            _make_wav(wav, seconds=0.4)
            _make_txt(wav)
            issues = check_ref_audio.check_wav(wav)
        self.assertTrue(any("太短" in i.message for i in issues if i.level == "error"))

    def test_silence_is_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "rem.wav"
            _make_wav(wav, amp=0)
            _make_txt(wav)
            issues = check_ref_audio.check_wav(wav)
        self.assertTrue(any("静音" in i.message for i in issues if i.level == "error"))

    def test_long_duration_is_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "rem.wav"
            _make_wav(wav, seconds=15.0)
            _make_txt(wav)
            issues = check_ref_audio.check_wav(wav)
        self.assertTrue(any("建议区间" in i.message for i in issues if i.level == "warning"))
        self.assertFalse(any(i.level == "error" for i in issues))

    def test_stereo_is_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "rem.wav"
            _make_wav(wav, channels=2)
            _make_txt(wav)
            issues = check_ref_audio.check_wav(wav)
        self.assertTrue(any("单声道" in i.message for i in issues if i.level == "warning"))

    def test_low_sample_rate_is_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "rem.wav"
            _make_wav(wav, rate=8000)
            _make_txt(wav)
            issues = check_ref_audio.check_wav(wav)
        self.assertTrue(any("采样率" in i.message for i in issues if i.level == "warning"))

    def test_cast_mode_checks_ref_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "rem.wav"
            _make_wav(wav)
            _make_txt(wav)
            cast = Path(tmp) / "cast.json"
            cast.write_text(
                json.dumps(
                    {"characters": {"雷姆": {"voice": "anxiaolan_v3.1", "ref_audio": str(wav)}}},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            issues = check_ref_audio.check_cast(cast)
        self.assertEqual([i for i in issues if i.level == "error"], [])

    def test_cast_without_refs_is_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            cast = Path(tmp) / "cast.json"
            cast.write_text(
                json.dumps({"characters": {"甲": {"voice": "zh-CN-YunxiNeural"}}}, ensure_ascii=False),
                encoding="utf-8",
            )
            issues = check_ref_audio.check_cast(cast)
        self.assertEqual(issues, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
