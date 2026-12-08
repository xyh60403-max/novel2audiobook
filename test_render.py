#!/usr/bin/env python3
"""novel2audiobook · render.py 与 tts/ 自动化单元测试（v3.2）

遵循 v3.0 测试约定：不使用系统临时目录，临时文件写在工程目录内并在 tearDown 清理。
"""

from __future__ import annotations

import array
import io
import json
import math
import os
import shutil
import statistics
import tempfile
import unittest
import wave
from pathlib import Path
from typing import Any

import render
from tts import AudioData, MockBackend, TTSBackend, TTSBackendUnavailableError, TTSError, create_backend
from tts.base import TARGET_SAMPLE_RATE

WORKSPACE = Path(__file__).resolve().parent


def make_rec(
    rid: str,
    rtype: str = "dialogue",
    text: str = "测试台词。",
    speaker: Any = "雪之下",
    continuation: bool = False,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "id": rid,
        "type": rtype,
        "text": text,
        "speaker": None if rtype == "narration" else speaker,
        "emotion": None,
        "type_conf": 0.95,
        "speaker_conf": None if rtype == "narration" else 0.90,
        "source": "llm" if rtype != "narration" else "local_rule",
        "review_status": "pending",
        "span": [0, len(text)],
    }
    if continuation:
        rec["continuation"] = True
    return rec


def make_sine_audio(
    freq: float = 440.0,
    duration: float = 0.25,
    amplitude: int = 8000,
    sample_rate: int = TARGET_SAMPLE_RATE,
    channels: int = 1,
) -> AudioData:
    n = int(round(duration * sample_rate))
    samples = array.array("h")
    for i in range(n):
        val = int(round(amplitude * math.sin(2.0 * math.pi * freq * i / sample_rate)))
        for _ in range(channels):
            samples.append(val)
    return AudioData(samples.tobytes(), sample_rate=sample_rate, channels=channels, sample_width=2)


class FlakyBackend(TTSBackend):
    """在指定文本上故意抛错，用于验证失败隔离与断点续跑。"""

    name = "flaky"
    model_version = "v1"

    def __init__(self, fail_on_substring: str | None = None):
        self.fail_on_substring = fail_on_substring
        self.calls: list[str] = []

    def synthesize(self, text: str, voice: str, speed: float = 1.0, **kwargs) -> AudioData:
        self.calls.append(text)
        if self.fail_on_substring and self.fail_on_substring in text:
            raise TTSError("模拟单句合成失败")
        return make_sine_audio(duration=0.20, amplitude=6000)


class TestTextNormalization(unittest.TestCase):
    def test_normalizes_symbols_years_percentages_and_numbers(self):
        raw = "2026年，进度达到80%……其实——还有12.5天。"
        norm = render.normalize_for_tts(raw)
        self.assertIn("二零二六年", norm)
        self.assertIn("百分之八十", norm)
        self.assertIn("十二点五天", norm)
        self.assertNotIn("……", norm)
        self.assertNotIn("——", norm)

    def test_fullwidth_percent_and_standalone_letters(self):
        """全角 ％ 也要转中文读法；单独大写字母（是M）不要生硬英文腔。"""
        self.assertEqual(render.normalize_for_tts("体重占8％"), "体重占百分之八")
        self.assertEqual(render.normalize_for_tts("是M……？"), "是艾姆？")

    def test_phone_and_emergency_numbers_read_digit_by_digit(self):
        raw = "快打110报警，或者拨打13800138000，房号302。"
        norm = render.normalize_for_tts(raw)
        self.assertIn("一一零", norm)
        self.assertIn("一三八零零一三八零零零", norm)
        self.assertIn("房号三零二", norm)
        self.assertNotIn("一百一十", norm)

    def test_split_long_text_does_not_fragment_on_enumeration_comma(self):
        text = "桌上放着苹果、香蕉、橘子、葡萄和梨，旁边还有一杯刚泡好的红茶。"
        chunks = render.split_long_text(text, max_chars=25)
        self.assertEqual(len(chunks), 2)
        self.assertIn("苹果、香蕉、橘子、葡萄和梨", chunks[0])
        self.assertEqual("".join(chunks), text)

    def test_split_long_text_respects_max_chars(self):
        long_text = "这是一段非常长没有句号的话，" * 10
        chunks = render.split_long_text(long_text, max_chars=40)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(len(c) <= 40 for c in chunks))
        self.assertEqual("".join(chunks), long_text)


class TestCacheKeyAndCast(unittest.TestCase):
    def test_cache_key_changes_on_any_parameter_change(self):
        base = dict(
            norm_text="你迟到了。",
            backend_name="kokoro",
            model_version="v1.1-zh",
            voice="zf_xiaobei",
            speed=1.0,
            max_chunk_chars=80,
            norm_version="v2",
        )
        k0 = render.compute_cache_key(**base)
        for field, alt in [
            ("norm_text", "你迟到了！"),
            ("backend_name", "mock"),
            ("model_version", "v1.2-zh"),
            ("voice", "zf_xiaoyi"),
            ("speed", 1.1),
            ("max_chunk_chars", 40),
        ]:
            mod = dict(base)
            mod[field] = alt
            self.assertNotEqual(k0, render.compute_cache_key(**mod), f"字段 {field} 变更未使缓存失效")
        # norm_text 未变时，仅升级 norm_version 不应导致全书缓存失效
        self.assertEqual(k0, render.compute_cache_key(**dict(base, norm_version="v99")))

    def test_cast_alias_and_fallback_resolution(self):
        cast = render.CastConfig.from_dict(
            {
                "narrator": {"voice": "zf_xiaoyi", "speed": 1.0},
                "characters": {
                    "雪之下": {"aliases": ["雪之下雪乃", "雪乃"], "voice": "zf_xiaobei", "speed": 0.95}
                },
            }
        )
        spec, fb = cast.resolve(make_rec("ch01-p0001-s01", rtype="narration"))
        self.assertEqual(spec.voice, "zf_xiaoyi")
        self.assertFalse(fb)

        spec, fb = cast.resolve(make_rec("ch01-p0001-s02", rtype="dialogue", speaker="雪乃"))
        self.assertEqual(spec.voice, "zf_xiaobei")
        self.assertAlmostEqual(spec.speed, 0.95)
        self.assertFalse(fb)

        for rec in [
            make_rec("ch01-p0001-s03", rtype="dialogue", speaker="unknown"),
            make_rec("ch01-p0001-s04", rtype="unknown", speaker="unknown"),
            make_rec("ch01-p0001-s05", rtype="dialogue", speaker="路人甲"),
        ]:
            spec, fb = cast.resolve(rec)
            self.assertEqual(spec.voice, "zf_xiaoyi")
            self.assertTrue(fb)


class TestAudioMastering(unittest.TestCase):
    def test_resample_and_stereo_to_mono(self):
        stereo_16k = make_sine_audio(duration=0.25, sample_rate=16000, channels=2)
        std = render.to_standard_samples(stereo_16k)
        self.assertAlmostEqual(len(std), 6000, delta=5)

    def test_chapter_median_gain_preserves_dynamic_range_and_limits_peak(self):
        whisper = render.to_standard_samples(make_sine_audio(amplitude=1500))
        normal = render.to_standard_samples(make_sine_audio(amplitude=6000))
        shout = render.to_standard_samples(make_sine_audio(amplitude=24000))

        gain = render.compute_chapter_gain([whisper, normal, shout])
        w_out = render.apply_gain_with_limiter(whisper, gain)
        n_out = render.apply_gain_with_limiter(normal, gain)
        s_out = render.apply_gain_with_limiter(shout, gain)

        w_rms, _ = render.compute_rms_and_peak(w_out)
        n_rms, _ = render.compute_rms_and_peak(n_out)
        s_rms, s_peak = render.compute_rms_and_peak(s_out)

        self.assertLess(w_rms, n_rms)
        self.assertLess(n_rms, s_rms)
        self.assertLessEqual(s_peak, 29300)

        faded = render.apply_fade(s_out, fade_ms=8.0)
        self.assertEqual(faded[0], 0)
        self.assertEqual(faded[-1], 0)

    def test_per_voice_median_gain_balances_different_speakers(self):
        """不同音色固有音量差 4 dB 以上时，按音色分组增益应将其拉平到同一目标电平。"""
        quiet_narr = render.to_standard_samples(make_sine_audio(duration=1.2, amplitude=2500))
        loud_char = render.to_standard_samples(make_sine_audio(duration=1.2, amplitude=6000))
        segs = [("sid:50", quiet_narr)] * 3 + [("sid:60", loud_char)] * 3
        gains = render.compute_voice_gains(segs)
        n_rms, _ = render.compute_rms_and_peak(render.apply_gain_with_limiter(quiet_narr, gains["sid:50"]))
        c_rms, _ = render.compute_rms_and_peak(render.apply_gain_with_limiter(loud_char, gains["sid:60"]))
        self.assertAlmostEqual(n_rms, c_rms, delta=200)

    def test_voice_gain_short_line_and_cameo_fallback_and_fixed_gain(self):
        """极短句不参与统计、少于 3 句的龙套回退全章中位增益、cast.json 固定 gain_db 优先。"""
        narr = render.to_standard_samples(make_sine_audio(duration=1.2, amplitude=2500))
        cameo_short = render.to_standard_samples(make_sine_audio(duration=0.4, amplitude=9000))
        segs = [("sid:50", narr)] * 3 + [("sid:9", cameo_short)]
        gains = render.compute_voice_gains(segs, fixed_gains_db={"sid:50": 6.0})
        self.assertAlmostEqual(gains["sid:50"], 10.0 ** (6.0 / 20.0), places=4)
        # 龙套仅 1 句且短于 1.0s，应回退全章有效长句中位增益
        expected_fallback = render.compute_chapter_gain([narr] * 3)
        self.assertAlmostEqual(gains["sid:9"], expected_fallback, places=4)

    def test_cameo_falls_back_to_median_of_reliable_voice_gains(self):
        """有多个可靠音色时，龙套应回退到「这些音色增益的中位数」，而不是全章原始中位。

        回归背景：v3.6 用全章原始中位做回退，把只有 1~2 句的角色推得比所有人都响 2 dB。
        """
        quiet = render.to_standard_samples(make_sine_audio(duration=1.2, amplitude=2500))
        mid = render.to_standard_samples(make_sine_audio(duration=1.2, amplitude=4500))
        cameo = render.to_standard_samples(make_sine_audio(duration=1.2, amplitude=9000))

        segs = [("a", quiet)] * 3 + [("b", mid)] * 3 + [("c", cameo)]
        gains = render.compute_voice_gains(segs)

        expected = statistics.median([gains["a"], gains["b"]])
        self.assertAlmostEqual(gains["c"], expected, places=6)

        # 不能等于旧逻辑的全章原始中位增益（两者应有可见差异）
        legacy = render.compute_chapter_gain([quiet] * 3 + [mid] * 3 + [cameo])
        self.assertNotAlmostEqual(gains["c"], legacy, places=3)

    def _demo_cast(self):
        from render import CastConfig, VoiceSpec

        return CastConfig(
            narrator=VoiceSpec("sid:50"),
            characters={"雪之下": VoiceSpec("sid:8"), "八幡": VoiceSpec("sid:60")},
        )

    def test_merge_consecutive_same_speaker_lines(self):
        """同角色连续说几句要合并成一个合成单元，避免每句都重置语调。"""
        records = [
            make_rec("ch01-p0001-s01", rtype="dialogue", text="你迟到了。", speaker="雪之下"),
            make_rec("ch01-p0001-s02", rtype="dialogue", text="我等了很久。", speaker="雪之下"),
            make_rec("ch01-p0001-s03", rtype="dialogue", text="算了。", speaker="八幡"),
        ]
        units = render.build_units(records, self._demo_cast())
        self.assertEqual(len(units), 2)
        self.assertEqual(units[0]["text"], "你迟到了。我等了很久。")
        self.assertEqual(len(units[0]["records"]), 2)
        self.assertEqual(units[1]["text"], "算了。")

    def test_merge_does_not_cross_narration(self):
        """中间夹旁白就不合并（旁白本身是自然边界）。"""
        records = [
            make_rec("ch01-p0001-s01", rtype="dialogue", text="你迟到了。", speaker="雪之下"),
            make_rec("ch01-p0002-s01", rtype="narration", text="她合上书。"),
            make_rec("ch01-p0003-s01", rtype="dialogue", text="我等了很久。", speaker="雪之下"),
        ]
        units = render.build_units(records, self._demo_cast())
        self.assertEqual(len(units), 3)

    def test_merge_adds_comma_when_previous_has_no_end_punctuation(self):
        records = [
            make_rec("ch01-p0001-s01", rtype="dialogue", text="你迟到了", speaker="雪之下"),
            make_rec("ch01-p0001-s02", rtype="dialogue", text="我等了很久", speaker="雪之下"),
        ]
        units = render.build_units(records, self._demo_cast())
        self.assertEqual(units[0]["text"], "你迟到了，我等了很久")

    def test_consecutive_unknown_not_merged(self):
        """两句 unknown 都降级旁白时不许合并：它们可能是 A/B 两个人在对话。"""
        records = [
            make_rec("ch01-p0001-s01", rtype="dialogue", text="你是谁？", speaker="unknown"),
            make_rec("ch01-p0002-s01", rtype="dialogue", text="别管我。", speaker="unknown"),
        ]
        units = render.build_units(records, self._demo_cast())
        self.assertEqual(len(units), 2)
        self.assertTrue(all(u["fallback"] for u in units))

    def test_same_sid_different_speakers_not_merged(self):
        """共用同一 sid 的两个角色连续说话，不能被合并成一个单元。"""
        from render import CastConfig, VoiceSpec

        cast = CastConfig(
            narrator=VoiceSpec("sid:0"),
            characters={"昴": VoiceSpec("sid:60"), "小混混": VoiceSpec("sid:60")},
        )
        records = [
            make_rec("ch01-p0001-s01", rtype="dialogue", text="走吧。", speaker="昴"),
            make_rec("ch01-p0002-s01", rtype="dialogue", text="站住。", speaker="小混混"),
        ]
        units = render.build_units(records, cast)
        self.assertEqual(len(units), 2)

    def test_same_speaker_still_merged(self):
        records = [
            make_rec("ch01-p0001-s01", rtype="dialogue", text="第一句。", speaker="雪之下"),
            make_rec("ch01-p0002-s01", rtype="dialogue", text="第二句。", speaker="雪之下"),
        ]
        units = render.build_units(records, self._demo_cast())
        self.assertEqual(len(units), 1)

    def test_adaptive_pause_by_punctuation(self):
        """句号/感叹号/省略号/逗号后的停顿应该有区分。"""
        p_period = render.pause_seconds("说完了。", True, 0.20, 0.60)
        p_excl = render.pause_seconds("快走！", True, 0.20, 0.60)
        p_ellipsis = render.pause_seconds("算了……", True, 0.20, 0.60)
        p_comma = render.pause_seconds("他说，", True, 0.20, 0.60)
        self.assertGreater(p_period, p_comma)
        self.assertGreater(p_ellipsis, p_comma)
        self.assertAlmostEqual(p_comma, 0.16, places=2)
        # 换段时不会低于 inter_pause
        p_para = render.pause_seconds("说完了。", False, 0.20, 0.60)
        self.assertGreaterEqual(p_para, 0.60)

    def test_normalize_strips_oov_brackets(self):
        self.assertEqual(render.normalize_for_tts("（轻声）《三体》【注】"), "轻声三体注")


class TestRenderPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = WORKSPACE / "_test_render_tmp"
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = self.tmp_dir / "cache"
        self.out_wav = self.tmp_dir / "out" / "ch01.wav"
        self.cast = render.CastConfig.from_dict(
            {
                "narrator": {"voice": "zf_xiaoyi", "speed": 1.0},
                "characters": {
                    "雪之下": {"aliases": ["雪乃"], "voice": "zf_xiaobei"},
                    "八幡": {"voice": "zm_yunxi"},
                },
            }
        )

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_ghost_speaker_audit(self):
        records = [make_rec("ch01-p0001-s01", speaker="菲莉丝")]
        stats = render.render_records(
            records, self.cast, MockBackend(), cache_dir=self.cache_dir, output_path=self.out_wav
        )
        self.assertEqual(stats["fallbacks"], 1)
        self.assertEqual(stats["ghost_speakers"], {"菲莉丝": 1})

    def test_edit_one_line_only_resynthesizes_that_line_and_prunes_orphan(self):
        records = [
            make_rec("ch01-p0001-s01", rtype="narration", text="第一句旁白。"),
            make_rec("ch01-p0001-s02", rtype="dialogue", text="你迟到了。", speaker="雪之下"),
            make_rec("ch01-p0002-s01", rtype="dialogue", text="抱歉抱歉！", speaker="八幡"),
        ]
        backend = MockBackend()
        st1 = render.render_records(records, self.cast, backend, cache_dir=self.cache_dir, output_path=self.out_wav)
        self.assertEqual(st1["synthesized"], 3)
        self.assertEqual(len(list(self.cache_dir.glob("*.wav"))), 3)

        records[1]["text"] = "你又迟到了。"
        logs: list[str] = []
        # 先 dry-run 预览，不实际删除
        st_dry = render.render_records(
            records,
            self.cast,
            backend,
            cache_dir=self.cache_dir,
            output_path=self.out_wav,
            prune_dry_run=True,
            log=logs.append,
        )
        self.assertEqual(st_dry["pruned_cache_files"], 1)
        self.assertEqual(len(list(self.cache_dir.glob("*.wav"))), 4)
        self.assertTrue(any("清理预览" in line for line in logs))

        # 正式 prune-cache：删除 1 个孤儿并打印文件名
        logs.clear()
        st2 = render.render_records(
            records,
            self.cast,
            backend,
            cache_dir=self.cache_dir,
            output_path=self.out_wav,
            prune_cache=True,
            log=logs.append,
        )
        self.assertEqual(st2["synthesized"], 0)
        self.assertEqual(st2["cache_hits"], 3)
        self.assertEqual(st2["pruned_cache_files"], 1)
        self.assertEqual(len(list(self.cache_dir.glob("*.wav"))), 3)
        self.assertTrue(any(st2["pruned_cache_names"][0] in line for line in logs))

    def test_content_addressed_cache_deduplicates_identical_lines(self):
        # 中间隔一句旁白，避免被「同角色连续句合并」吃掉，专门验证内容寻址去重
        records = [
            make_rec("ch01-p0001-s01", rtype="dialogue", text="嗯。", speaker="雪之下"),
            make_rec("ch01-p0002-s01", rtype="narration", text="她沉默了一会儿。"),
            make_rec("ch01-p0005-s01", rtype="dialogue", text="嗯。", speaker="雪之下"),
        ]
        backend = MockBackend()
        st = render.render_records(records, self.cast, backend, cache_dir=self.cache_dir, output_path=self.out_wav)
        self.assertEqual(st["synthesized"], 2)   # 「嗯。」1 次 + 旁白 1 次
        self.assertEqual(st["cache_hits"], 1)    # 第二个「嗯。」命中
        self.assertEqual(len(list(self.cache_dir.glob("*.wav"))), 2)

    def test_prune_does_not_delete_other_chapter_prefix_match(self):
        # 验证 ch01 清理不会误删 ch01-2 的缓存（哪怕两者共享/不共享文本）
        ch01 = [make_rec("ch01-p0001-s01", rtype="narration", text="第一章。")]
        ch01_2 = [make_rec("ch01-2-p0001-s01", rtype="narration", text="第一章番外。")]
        backend = MockBackend()

        render.render_records(ch01, self.cast, backend, cache_dir=self.cache_dir, output_path=self.out_wav)
        out2 = self.tmp_dir / "out" / "ch01-2.wav"
        render.render_records(ch01_2, self.cast, backend, cache_dir=self.cache_dir, output_path=out2)
        self.assertEqual(len(list(self.cache_dir.glob("*.wav"))), 2)

        ch01[0]["text"] = "第一章修改版。"
        st = render.render_records(
            ch01, self.cast, backend, cache_dir=self.cache_dir, output_path=self.out_wav, prune_cache=True
        )
        self.assertEqual(st["pruned_cache_files"], 1)
        # ch01-2 的缓存完好保留，加上 ch01 修改版，共 2 个
        self.assertEqual(len(list(self.cache_dir.glob("*.wav"))), 2)

    def test_differentiated_pauses_and_continuation_dialogue(self):
        records = [
            make_rec("ch01-p0001-s01", rtype="narration", text="推开门"),
            make_rec("ch01-p0001-s02", rtype="dialogue", text="上半句", speaker="雪之下"),
            make_rec("ch01-p0002-s01", rtype="dialogue", text="下半句", speaker="雪之下", continuation=True),
            make_rec("ch01-p0003-s01", rtype="narration", text="关上门"),
        ]
        backend = MockBackend(sec_per_char=0.01, min_sec=0.25)
        stats = render.render_records(
            records,
            self.cast,
            backend,
            cache_dir=self.cache_dir,
            output_path=self.out_wav,
            intra_pause=0.20,
            inter_pause=0.60,
            adaptive_pause=False,   # 关掉自适应，退回固定停顿
            lead_in_sec=0.0,        # 本用例只验证停顿，章头尾留白另有用例
            tail_out_sec=0.0,
        )
        # 同一角色的「上半句/下半句」会被合并成一个单元，所以是 3 个单元：
        # 3 × 0.25s + 0.20(段内) + 0.60(换段) = 1.55s
        self.assertAlmostEqual(stats["duration_sec"], 1.55, delta=0.02)

        # 开启自适应后，停顿按标点调整：换段那处仍是 0.60，段内降到 0.28
        stats2 = render.render_records(
            records,
            self.cast,
            backend,
            cache_dir=self.cache_dir,
            output_path=self.out_wav,
            intra_pause=0.20,
            inter_pause=0.60,
            adaptive_pause=True,
            lead_in_sec=0.0,
            tail_out_sec=0.0,
        )
        self.assertGreater(stats2["duration_sec"], 1.55)
        self.assertLess(stats2["duration_sec"], 2.40)

        with wave.open(str(self.out_wav), "rb") as wf:
            self.assertEqual(wf.getframerate(), 24000)
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)

    def test_strict_mode_rejects_unknown_type(self):
        records = [make_rec("ch01-p0001-s01", rtype="unknown", text="什么", speaker="unknown")]
        with self.assertRaises(TTSError):
            render.render_records(
                records,
                self.cast,
                MockBackend(),
                cache_dir=self.cache_dir,
                output_path=self.out_wav,
                strict=True,
            )

    def test_failure_quarantines_stale_output_and_retry_uses_cache(self):
        records = [
            make_rec("ch01-p0001-s01", rtype="narration", text="正常第一句。"),
            make_rec("ch01-p0001-s02", rtype="dialogue", text="触发失败的句子。", speaker="雪之下"),
            make_rec("ch01-p0002-s01", rtype="narration", text="正常第三句。"),
        ]
        # 先成功生成一版旧 WAV
        ok_backend = FlakyBackend(fail_on_substring=None)
        render.render_records(records, self.cast, ok_backend, cache_dir=self.cache_dir, output_path=self.out_wav)
        self.assertTrue(self.out_wav.exists())

        # 修改第二句触发失败：旧 WAV 应被重命名为 .stale，避免被误认为最新产物
        records[1]["text"] = "触发失败的新句子。"
        flaky = FlakyBackend(fail_on_substring="触发失败的新句子")
        st1 = render.render_records(records, self.cast, flaky, cache_dir=self.cache_dir, output_path=self.out_wav)
        self.assertEqual(st1["failed_ids"], ["ch01-p0001-s02"])
        self.assertFalse(self.out_wav.exists())
        self.assertTrue(self.out_wav.with_suffix(".wav.stale").exists())

        # 修复后重试：前两句命中缓存，仅补跑失败句并产出新 WAV
        recovered = FlakyBackend(fail_on_substring=None)
        st2 = render.render_records(records, self.cast, recovered, cache_dir=self.cache_dir, output_path=self.out_wav)
        self.assertEqual(st2["failed_ids"], [])
        self.assertEqual(st2["cache_hits"], 2)
        self.assertEqual(st2["synthesized"], 1)
        self.assertTrue(self.out_wav.exists())

    def test_cli_end_to_end_with_mock_backend(self):
        script_file = self.tmp_dir / "ch01.jsonl"
        cast_file = self.tmp_dir / "cast.json"
        records = [
            make_rec("ch01-p0001-s01", rtype="narration", text="四月，樱花落了一地。"),
            make_rec("ch01-p0002-s01", rtype="dialogue", text="你迟到了。", speaker="雪之下"),
            make_rec("ch01-p0003-s01", rtype="dialogue", text="抱歉！", speaker="unknown"),
        ]
        script_file.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )
        cast_file.write_text(
            json.dumps({"narrator": {"voice": "zf_xiaoyi", "speed": 1.0}, "characters": {}}, ensure_ascii=False),
            encoding="utf-8",
        )

        code = render.main(
            [
                str(script_file),
                "--cast", str(cast_file),
                "-o", str(self.out_wav),
                "--backend", "mock",
                "--cache-dir", str(self.cache_dir),
                "--max-chunk-chars", "60",
                "--prune-cache",
            ]
        )
        self.assertEqual(code, 0)
        self.assertTrue(self.out_wav.exists())

    def test_backend_unavailable_fails_fast_without_looping(self):
        class MissingRuntimeBackend(TTSBackend):
            name = "broken"
            model_version = "v1"
            def __init__(self):
                self.warmup_calls = 0
                self.synth_calls = 0
            def warmup(self):
                self.warmup_calls += 1
                raise TTSBackendUnavailableError("运行时缺失")
            def synthesize(self, text, voice, speed=1.0, **kwargs):
                self.synth_calls += 1
                raise AssertionError("warmup 失败后不应再调用 synthesize")

        records = [make_rec(f"ch01-p000{i}-s01", text=f"第{i}句。") for i in range(1, 6)]
        broken = MissingRuntimeBackend()
        with self.assertRaises(TTSBackendUnavailableError):
            render.render_records(records, self.cast, broken, cache_dir=self.cache_dir, output_path=self.out_wav)
        self.assertEqual(broken.warmup_calls, 1)
        self.assertEqual(broken.synth_calls, 0)

    def test_create_backend_unknown_raises(self):
        with self.assertRaises(TTSError):
            create_backend("nonexistent")


class TestCacheKey(unittest.TestCase):
    """缓存键必须覆盖所有会改变音频的参数，否则会静默复用错音频。"""

    def _key(self, **kw):
        base = dict(
            norm_text="你好",
            backend_name="sherpa_kokoro",
            model_version="m1",
            voice="sid:1",
            speed=1.0,
        )
        base.update(kw)
        return render.compute_cache_key(**base)

    def test_empty_emotion_keeps_legacy_key(self):
        # 空值不进 payload：历史缓存不需要重跑
        self.assertEqual(self._key(), self._key(emotion=None, style=None))
        self.assertEqual(self._key(), self._key(emotion="", style=""))

    def test_emotion_changes_key(self):
        self.assertNotEqual(self._key(), self._key(emotion="悲伤"))

    def test_style_changes_key(self):
        self.assertNotEqual(self._key(), self._key(style="whisper"))

    def test_speed_changes_key(self):
        self.assertNotEqual(self._key(), self._key(speed=1.2))


class TestPronunciation(unittest.TestCase):
    """专名/多音字纠偏：只作用于送进 TTS 的文本，不改原文。"""

    def tearDown(self):
        render.set_pronunciation()

    def test_replace_applied(self):
        render.set_pronunciation({"莎缇拉": "沙提拉"})
        self.assertEqual(render.normalize_for_tts("莎缇拉转过头。"), "沙提拉转过头。")

    def test_longest_match_first(self):
        render.set_pronunciation({"莎": "X", "莎缇拉": "沙提拉"})
        self.assertEqual(render.normalize_for_tts("莎缇拉"), "沙提拉")

    def test_regex_rule(self):
        render.set_pronunciation(None, [{"pattern": "还给", "replace": "换给"}])
        self.assertEqual(render.normalize_for_tts("他还给我了。"), "他换给我了。")

    def test_bad_regex_is_skipped(self):
        render.set_pronunciation(None, [{"pattern": "([", "replace": "x"}])
        self.assertEqual(render.normalize_for_tts("正常文本。"), "正常文本。")

    def test_missing_file_is_noop(self):
        count = render.load_pronunciation(WORKSPACE / "no_such_pron.json")
        self.assertEqual(count, 0)
        self.assertEqual(render.normalize_for_tts("莎缇拉"), "莎缇拉")

    def test_default_file_loads(self):
        path = WORKSPACE / "pronunciation.json"
        if not path.exists():
            self.skipTest("没有 pronunciation.json")
        # 词表可能是空的（当前三组替换实测无效已撤销），只要不抛异常即可
        self.assertGreaterEqual(render.load_pronunciation(path), 0)

    def test_sister_normalized_to_mainland(self):
        path = WORKSPACE / "pronunciation.json"
        if not path.exists():
            self.skipTest("没有 pronunciation.json")
        render.load_pronunciation(path)
        self.assertEqual(render.normalize_for_tts("姊姊"), "姐姐。")


class TestShortLineNormalize(unittest.TestCase):
    """极短句：句首长停顿符号要剥掉，句末要有收束点。"""

    def test_leading_dash_stripped(self):
        self.assertEqual(render.normalize_for_tts("——啊！"), "啊！")

    def test_leading_ellipsis_stripped(self):
        self.assertEqual(render.normalize_for_tts("……嗯。"), "嗯。")

    def test_pure_pause_marker_becomes_empty(self):
        self.assertEqual(render.normalize_for_tts("——"), "")

    def test_short_line_gets_period(self):
        self.assertEqual(render.normalize_for_tts("咿……"), "咿。")
        self.assertEqual(render.normalize_for_tts("嗯，"), "嗯。")

    def test_comma_before_terminal_removed(self):
        self.assertEqual(render.normalize_for_tts("咦……？"), "咦？")

    def test_normal_sentence_untouched(self):
        self.assertEqual(render.normalize_for_tts("他说，走吧。"), "他说，走吧。")

    def test_pure_punctuation_after_cleanup_becomes_empty(self):
        """「……？」「——！」清洗后只剩标点，不能把孤立的「？」「！」送进 TTS。"""
        for raw in ("……？", "——！", "？", "。", "！！", "……，。"):
            self.assertEqual(render.normalize_for_tts(raw), "", raw)

    def test_halfwidth_terminal_not_getting_extra_period(self):
        """半角 !? 也是收束点，不能再补一个「。」。"""
        self.assertEqual(render.normalize_for_tts("喂!"), "喂!")
        self.assertEqual(render.normalize_for_tts("好!"), "好!")
        self.assertEqual(render.normalize_for_tts("啊?"), "啊?")

    def test_readable_content_survives_pure_punct_filter(self):
        """含数字/拉丁字母的句子不能被纯标点过滤误杀。"""
        self.assertEqual(render.normalize_for_tts("110"), "一一零")
        # 单独大写字母会转中文读法（「诶」），但仍属于可朗读内容，不能被纯标点过滤误杀
        self.assertTrue(render.normalize_for_tts("A"))
        self.assertIn("诶", render.normalize_for_tts("A"))
        self.assertEqual(render.normalize_for_tts("好。"), "好。")



class TestSafeSplit(unittest.TestCase):
    """长句硬切时的边界回退。"""

    def test_short_text_untouched(self):
        self.assertEqual(render.split_long_text("短句。"), ["短句。"])

    def test_prefers_punctuation(self):
        text = "第一句话在这里，第二句话在那里，第三句话在更远的对方。"
        chunks = render.split_long_text(text, 12)
        for c in chunks[:-1]:
            self.assertTrue(c.endswith(("，", "。")), c)

    def test_avoids_splitting_verb_complement(self):
        text = "远处那个人慢慢地走过来又走过去最后消失在黑暗里面"
        chunks = render.split_long_text(text, 20)
        for c in chunks[:-1]:
            self.assertFalse(c.endswith("走过"), [c for c in chunks])

    def test_avoids_cutting_before_conjunction(self):
        text = "比起只有一只手的毛拉姆还比较有力气但是这种事情谁都说不准所以还是小心为妙比较好"
        chunks = render.split_long_text(text, 20)
        self.assertTrue(any(c.startswith("但是") for c in chunks), chunks)

    def test_no_infinite_loop_on_repetition(self):
        text = "的" * 50
        chunks = render.split_long_text(text, 20)
        self.assertEqual("".join(chunks), text)
        self.assertGreater(len(chunks), 1)

    def test_does_not_split_open_set_verb_plus_zai(self):
        """单字介连词已剔除：「站在/现在」这类开放集组合不能被劈开。"""
        for text, limit in (
            ("他站在门口想着现在该去哪里才好呢", 8),
            ("我看着他站在门口发呆，不知道该不该上前打招呼", 12),
        ):
            chunks = render.split_long_text(text, limit)
            self.assertEqual("".join(chunks), text)
            self.assertTrue(all(len(c) <= limit for c in chunks), chunks)
            for c in chunks[:-1]:
                self.assertFalse(c.endswith(("站", "现", "坐", "放")), chunks)

    def test_hard_cut_keeps_preposition_with_verb(self):
        """旧实现在 8 字处切出「他站 | 在门口…」，这里守住回归。"""
        head, rest = render._safe_cut("他站在门口想着现在该去哪里才好呢", 8)
        self.assertNotEqual(head, "他站")
        self.assertFalse(rest.startswith("在门口"), rest)


class TestAudioHealth(unittest.TestCase):
    """B2 单句声学体检：拖音与削波（在拼接静音之前统计）。"""

    def setUp(self):
        self.tmp_dir = WORKSPACE / "_test_audio_health_tmp"
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = self.tmp_dir / "cache"
        self.out_wav = self.tmp_dir / "out" / "ch01.wav"
        self.cast = render.CastConfig.from_dict(
            {"narrator": {"voice": "sid:50"}, "characters": {"雪之下": {"voice": "sid:51"}}}
        )

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_count_clipping_runs(self):
        clean = array.array("h", [0, 100, -200] * 10)
        self.assertEqual(render.count_clipping_runs(clean), (0, 0))
        clipped = array.array("h", [0, 32000, 32767, 32767, 32001, 0, 32100, 0])
        total, longest = render.count_clipping_runs(clipped)
        self.assertEqual(total, 5)
        self.assertEqual(longest, 4)

    def test_unit_audio_health_flags(self):
        normal = render.unit_audio_health(array.array("h", [500] * 2400), "月光落在窗台上。")
        self.assertFalse(normal["drag"])
        self.assertFalse(normal["clipping"])

        slow = render.unit_audio_health(array.array("h", [500] * 72000), "短短五个字。")
        self.assertTrue(slow["drag"])
        self.assertGreater(slow["sec_per_char"], render.QC_DRAG_SEC_PER_CHAR)

        clipped = render.unit_audio_health(array.array("h", [32767] * 20 + [0] * 100), "很响。")
        self.assertTrue(clipped["clipping"])
        self.assertGreaterEqual(clipped["clip_runs_longest"], render.QC_CLIP_MIN_RUN)

        # 太短的句子不判拖音（「嗯。」sec/char 天然高）
        tiny = render.unit_audio_health(array.array("h", [500] * 12000), "嗯。")
        self.assertFalse(tiny["drag"])

    def test_qc_report_contains_health_section(self):
        stats = {
            "duration_sec": 10,
            "total": 3,
            "fallbacks": 0,
            "audio_health": {
                "units": 3,
                "max_sec_per_char": 0.61,
                "drag": [
                    {"id": "ch01-p0001-s01", "chars": 5, "duration_sec": 3.0,
                     "sec_per_char": 0.6, "text": "慢得很离谱。"}
                ],
                "clipping": [],
            },
        }
        text = render.build_qc_report([], stats, Path("out/ch01.wav"))
        self.assertIn("## 四、声学体检（单句级，不含停顿留白）", text)
        self.assertIn("拖音（>0.45 s/字） | 1 句", text)
        self.assertIn("ch01-p0001-s01", text)
        self.assertIn("## 五、打分", text)

    def test_render_flags_drag_and_writes_qc(self):
        records = [make_rec("ch01-p0001-s01", rtype="narration", text="慢得很离谱。")]
        stats = render.render_records(
            records,
            self.cast,
            MockBackend(sec_per_char=0.6, min_sec=1.0),
            cache_dir=self.cache_dir,
            output_path=self.out_wav,
            lead_in_sec=0.0,
            tail_out_sec=0.0,
        )
        self.assertEqual(len(stats["audio_health"]["drag"]), 1)
        self.assertEqual(stats["audio_health"]["drag"][0]["id"], "ch01-p0001-s01")
        path = render.write_qc_report(records, stats, self.out_wav)
        text = path.read_text(encoding="utf-8")
        self.assertIn("拖音", text)
        self.assertIn("慢得很离谱", text)

    def test_render_flags_clipping_from_backend(self):
        class ClipBackend(TTSBackend):
            name = "clip"
            model_version = "v1"

            def synthesize(self, text, voice, speed=1.0, *, emotion=None, style=None, ref_audio=None, pitch=None):
                return AudioData(b"\xff\x7f" * 400, 24000, 1, 2)

        records = [make_rec("ch01-p0001-s01", rtype="narration", text="一声巨响。")]
        stats = render.render_records(
            records,
            self.cast,
            ClipBackend(),
            cache_dir=self.cache_dir,
            output_path=self.out_wav,
            lead_in_sec=0.0,
            tail_out_sec=0.0,
        )
        self.assertEqual(len(stats["audio_health"]["clipping"]), 1)
        path = render.write_qc_report(records, stats, self.out_wav)
        self.assertIn("削波", path.read_text(encoding="utf-8"))


class TestQcReport(unittest.TestCase):
    """v3.3：渲染后自动生成听审清单。"""

    def _records(self, n: int = 12) -> list[dict[str, Any]]:
        recs = []
        for i in range(n):
            rtype = "dialogue" if i % 3 else "narration"
            recs.append({
                "id": f"ch01-p{i:04d}-s01",
                "type": rtype,
                "text": f"第{i}句台词。",
                "speaker": None if rtype == "narration" else ("昴" if i % 2 else "unknown"),
                "emotion": None,
            })
        return recs

    def test_report_contains_sections_and_samples(self):
        recs = self._records()
        stats = {"duration_sec": 123.4, "total": len(recs), "fallbacks": 2}
        text = render.build_qc_report(recs, stats, Path("out/ch01.wav"))
        self.assertIn("听审清单 · ch01", text)
        self.assertIn("2:03", text)
        self.assertIn("音色一致性", text)
        self.assertIn("拼接与停顿", text)
        self.assertIn("吞字与数字读法", text)
        # 5 句对话 + 1 句 unknown
        sample_rows = [ln for ln in text.splitlines() if ln.startswith("| ") and "`ch01-p" in ln]
        self.assertEqual(len(sample_rows), 6)

    def test_samples_are_stable_for_same_chapter(self):
        recs = self._records()
        stats = {"duration_sec": 10, "total": len(recs), "fallbacks": 0}
        a = render.build_qc_report(recs, stats, Path("out/ch07.wav"))
        b = render.build_qc_report(recs, stats, Path("out/ch07.wav"))
        self.assertEqual(a, b)

    def test_write_qc_report_creates_file(self):
        recs = self._records()
        stats = {"duration_sec": 10, "total": len(recs), "fallbacks": 0}
        with tempfile.TemporaryDirectory(dir=WORKSPACE, ignore_cleanup_errors=True) as tmp:
            out = Path(tmp) / "ch01.wav"
            path = render.write_qc_report(recs, stats, out)
            self.assertTrue(path.exists())
            self.assertEqual(path.name, "qc_ch01.md")
            self.assertIn("打分", path.read_text(encoding="utf-8"))

    def test_needs_review_section_lists_soft_rows(self):
        recs = self._records()
        recs[1]["needs_review"] = True
        recs[1]["speaker"] = "帕克"
        recs[1]["evidence"] = "pronoun"
        recs[1]["speaker_conf"] = 0.7
        stats = {"duration_sec": 10, "total": len(recs), "fallbacks": 0}
        text = render.build_qc_report(recs, stats, Path("out/ch01.wav"))
        self.assertIn("## 三、待复核（软判定 1 句，建议先听）", text)
        self.assertIn("| 帕克 | pronoun | 0.70 |", text)

    def test_needs_review_section_says_none_when_absent(self):
        recs = self._records()
        stats = {"duration_sec": 10, "total": len(recs), "fallbacks": 0}
        text = render.build_qc_report(recs, stats, Path("out/ch01.wav"))
        self.assertIn("（本章没有软判定）", text)



class TestCutRegression(unittest.TestCase):
    """听审判定的词内硬断：切点不允许落在禁用词内部（生产上限 80，另测 20/30/40）。"""

    @unittest.skipUnless(
        Path("eval/cut_cases.json").exists(),
        "需要本地 eval/cut_cases.json（回归资产，不随仓库发布）",
    )
    def test_forbidden_boundaries(self):
        data = json.loads(Path("eval/cut_cases.json").read_text(encoding="utf-8"))
        for case in data["cases"]:
            text = case["text"]
            spans = []
            for bad in case["forbidden"]:
                start = text.find(bad)
                if start >= 0:
                    spans.append((start, start + len(bad), bad))
            for limit in (20, 30, 40, 80):
                chunks = render.split_long_text(text, max_chars=limit)
                self.assertEqual("".join(chunks), text, case["id"])
                pos = 0
                for chunk in chunks[:-1]:
                    pos += len(chunk)
                    for start, end, bad in spans:
                        self.assertFalse(start < pos < end,
                                         f"{case['id']} limit={limit} 在 {bad!r} 内部切断（位置 {pos}）: {chunks}")


class ToneBackend(TTSBackend):
    """固定时长/幅度的正弦音：用来量气口长度与电平差（MockBackend 是纯静音，量不了）。"""

    name = "tone"
    model_version = "tone-v1"

    def __init__(self, duration: float = 0.20, amplitude: int = 6000):
        self.duration = duration
        self.amplitude = amplitude
        self.calls: list[dict[str, object]] = []

    def synthesize(self, text, voice, speed=1.0, *, emotion=None, style=None, ref_audio=None, pitch=None) -> AudioData:
        self.calls.append({"text": text, "voice": voice, "speed": speed, "ref_audio": ref_audio, "pitch": pitch})
        return make_sine_audio(duration=self.duration, amplitude=self.amplitude)


class AltToneBackend(ToneBackend):
    """第二个后端实例：用来验证「同一章混用多后端」的路由与缓存隔离。"""

    name = "tone_alt"
    model_version = "tone-v1"


class TestBackendAbstraction(unittest.TestCase):
    """Step 2 · A-core：cast 单角色 backend / ref_audio，缓存键必须带指纹。"""

    def setUp(self):
        self.tmp_dir = WORKSPACE / "_test_backend_abstraction_tmp"
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = self.tmp_dir / "cache"
        self.out_wav = self.tmp_dir / "out" / "ch01.wav"
        self.ref_a = self.tmp_dir / "ref_a.wav"
        self.ref_a.write_bytes(b"RIFF-ref-a-0001")
        self.ref_a_copy = self.tmp_dir / "ref_a_renamed.wav"
        self.ref_a_copy.write_bytes(b"RIFF-ref-a-0001")
        self.ref_b = self.tmp_dir / "ref_b.wav"
        self.ref_b.write_bytes(b"RIFF-ref-b-0002")

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _cast(self, characters: dict[str, Any], narrator: dict[str, Any] | None = None):
        return render.CastConfig.from_dict(
            {
                "narrator": narrator or {"voice": "sid:50"},
                "characters": characters,
            }
        )

    # ---------- cast 解析 ----------

    def test_cast_parses_backend_and_ref_audio(self):
        cast = self._cast(
            {
                "雪之下": {"voice": "sid:51", "backend": "tone_alt", "ref_audio": "voices/xue.wav"},
                "八幡": {"voice": "sid:52", "backend": "", "ref_audio": "  "},
            },
            narrator={"voice": "sid:50", "backend": "sherpa_kokoro", "ref_audio": "voices/narr.wav"},
        )
        self.assertEqual(cast.narrator.backend, "sherpa_kokoro")
        self.assertEqual(cast.narrator.ref_audio, "voices/narr.wav")
        self.assertEqual(cast.characters["雪之下"].backend, "tone_alt")
        self.assertEqual(cast.characters["雪之下"].ref_audio, "voices/xue.wav")
        # 空串归一成 None：等价于「用默认后端 / 不用参考音频」
        self.assertIsNone(cast.characters["八幡"].backend)
        self.assertIsNone(cast.characters["八幡"].ref_audio)

        spec, fallback = cast.resolve(make_rec("ch01-p0001-s01", speaker="雪之下"))
        self.assertFalse(fallback)
        self.assertEqual(spec.backend, "tone_alt")
        self.assertEqual(spec.ref_audio, "voices/xue.wav")

    def test_cast_without_backend_fields_keeps_old_cache_keys(self):
        """老 cast 不写 backend 时，缓存键必须与 v3.3 完全一致（不能整本重渲）。"""
        key = render.compute_cache_key(
            norm_text="你好",
            backend_name="mock",
            model_version="mock-v1",
            voice="sid:1",
            speed=1.0,
        )
        legacy_payload = {
            "text": "你好",
            "backend": "mock",
            "model_version": "mock-v1",
            "voice": "sid:1",
            "speed": 1.0,
            "max_chunk_chars": 80,
        }
        import hashlib

        blob = json.dumps(legacy_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.assertEqual(key, hashlib.sha256(blob).hexdigest()[:16])

    # ---------- 路由 ----------

    def test_per_character_backend_routing(self):
        cast = self._cast(
            {
                "雪之下": {"voice": "sid:51", "backend": "tone_alt"},
                "八幡": {"voice": "sid:52"},
            }
        )
        records = [
            make_rec("ch01-p0001-s01", text="旁白照常默认后端。", rtype="narration"),
            make_rec("ch01-p0002-s01", text="我走另一条后端。", speaker="雪之下"),
            make_rec("ch01-p0003-s01", text="我走默认后端。", speaker="八幡"),
        ]
        default = ToneBackend(duration=0.2)
        alt = AltToneBackend(duration=0.2)
        stats = render.render_records(
            records,
            cast,
            default,
            cache_dir=self.cache_dir,
            output_path=self.out_wav,
            lead_in_sec=0.0,
            tail_out_sec=0.0,
            backends={"tone_alt": alt},
        )
        self.assertEqual(len(default.calls), 2)  # 旁白 + 八幡
        self.assertEqual(len(alt.calls), 1)      # 雪之下
        self.assertIn("我走另一条后端。", alt.calls[0]["text"])
        self.assertEqual(stats["backend_units"], {"tone": 2, "tone_alt": 1})
        self.assertEqual(stats["backends"], ["tone", "tone_alt"])
        names = {p.name for p in self.cache_dir.glob("*.wav")}
        self.assertTrue(any(n.startswith("tone_") for n in names))
        self.assertTrue(any(n.startswith("tone_alt_") for n in names))

    def test_unknown_backend_name_fails_fast(self):
        cast = self._cast({"雪之下": {"voice": "sid:51", "backend": "no_such_backend"}})
        records = [make_rec("ch01-p0001-s01", text="这句要报错。", speaker="雪之下")]
        with self.assertRaises(TTSError):
            render.render_records(
                records,
                cast,
                ToneBackend(),
                cache_dir=self.cache_dir,
                output_path=self.out_wav,
            )

    def test_same_character_backend_as_default_reuses_default_instance(self):
        """cast 写 `backend` 且与 --backend 同名时，不能重复加载模型。"""
        cast = self._cast({"雪之下": {"voice": "sid:51", "backend": "tone"}})
        records = [make_rec("ch01-p0001-s01", text="同一后端。", speaker="雪之下")]
        default = ToneBackend()
        stats = render.render_records(
            records,
            cast,
            default,
            cache_dir=self.cache_dir,
            output_path=self.out_wav,
            lead_in_sec=0.0,
            tail_out_sec=0.0,
        )
        self.assertEqual(len(default.calls), 1)
        self.assertEqual(stats["backend_units"], {"tone": 1})

    # ---------- 缓存键：backend ----------

    def test_cache_key_separates_backends(self):
        common = dict(
            norm_text="同一句话。",
            model_version="tone-v1",
            voice="sid:51",
            speed=1.0,
        )
        key_a = render.compute_cache_key(backend_name="tone", **common)
        key_b = render.compute_cache_key(backend_name="tone_alt", **common)
        self.assertNotEqual(key_a, key_b)

        # 同一角色换后端 → 必须重新合成，而不是复用旧后端音频
        records = [make_rec("ch01-p0001-s01", text="同一句话。", speaker="雪之下")]
        cast_a = self._cast({"雪之下": {"voice": "sid:51"}})
        cast_b = self._cast({"雪之下": {"voice": "sid:51", "backend": "tone_alt"}})
        st1 = render.render_records(
            records, cast_a, ToneBackend(), cache_dir=self.cache_dir,
            output_path=self.out_wav, lead_in_sec=0.0, tail_out_sec=0.0,
        )
        self.assertEqual(st1["synthesized"], 1)
        st2 = render.render_records(
            records, cast_b, ToneBackend(), cache_dir=self.cache_dir,
            output_path=self.out_wav, lead_in_sec=0.0, tail_out_sec=0.0,
            backends={"tone_alt": AltToneBackend()},
        )
        self.assertEqual(st2["synthesized"], 1)
        self.assertEqual(st2["cache_hits"], 0)
        self.assertEqual(len(list(self.cache_dir.glob("*.wav"))), 2)

    # ---------- 缓存键：ref_audio 指纹 ----------

    def test_ref_audio_fingerprint_is_content_addressed(self):
        fp = render.ref_audio_fingerprint(self.ref_a)
        self.assertTrue(fp.startswith("sha256:"))
        # 改名不改变指纹（挪目录/改文件名不该整本重渲染）
        self.assertEqual(fp, render.ref_audio_fingerprint(self.ref_a_copy))
        self.assertNotEqual(fp, render.ref_audio_fingerprint(self.ref_b))
        # 文件缺失时退化为文件名占位，而不是抛异常
        missing = render.ref_audio_fingerprint(self.tmp_dir / "nope.wav")
        self.assertEqual(missing, "missing:nope.wav")
        self.assertIsNone(render.ref_audio_fingerprint(None))

    def test_ref_audio_fingerprint_includes_sidecar_text(self):
        sidecar = self.ref_a.with_suffix(".txt")
        base = render.ref_audio_fingerprint(self.ref_a)
        sidecar.write_text("如果从这里开始的话", encoding="utf-8")
        changed = render.ref_audio_fingerprint(self.ref_a)
        self.assertNotEqual(base, changed)
        sidecar.write_text("换一句转写", encoding="utf-8")
        self.assertNotEqual(changed, render.ref_audio_fingerprint(self.ref_a))
        sidecar.unlink()
        self.assertEqual(base, render.ref_audio_fingerprint(self.ref_a))

    def test_ref_audio_fingerprint_changes_cache_key(self):
        common = dict(
            norm_text="同一句话。",
            backend_name="mock",
            model_version="mock-v1",
            voice="sid:51",
            speed=1.0,
        )
        no_ref = render.compute_cache_key(**common)
        ref_a = render.compute_cache_key(
            ref_audio_fingerprint=render.ref_audio_fingerprint(self.ref_a), **common
        )
        ref_b = render.compute_cache_key(
            ref_audio_fingerprint=render.ref_audio_fingerprint(self.ref_b), **common
        )
        # 空指纹不能改变历史缓存键，否则整本书白跑
        self.assertEqual(no_ref, render.compute_cache_key(ref_audio_fingerprint=None, **common))
        self.assertNotEqual(no_ref, ref_a)
        self.assertNotEqual(ref_a, ref_b)

    def test_ref_audio_passed_to_supporting_backend_and_cached_by_content(self):
        cast = self._cast({"雪之下": {"voice": "sid:51", "ref_audio": str(self.ref_a)}})
        records = [make_rec("ch01-p0001-s01", text="用参考音频合成。", speaker="雪之下")]
        backend = MockBackend()
        st1 = render.render_records(
            records, cast, backend, cache_dir=self.cache_dir,
            output_path=self.out_wav, lead_in_sec=0.0, tail_out_sec=0.0,
        )
        self.assertEqual(st1["synthesized"], 1)
        self.assertEqual(st1["ref_audio_units"], 1)
        self.assertEqual(st1["ignored_ref_audio"], [])
        self.assertEqual(backend.calls[0]["ref_audio"], str(self.ref_a))

        # 换成同内容不同文件名：指纹相同 → 命中缓存，不再合成
        cast_renamed = self._cast(
            {"雪之下": {"voice": "sid:51", "ref_audio": str(self.ref_a_copy)}}
        )
        backend2 = MockBackend()
        st2 = render.render_records(
            records, cast_renamed, backend2, cache_dir=self.cache_dir,
            output_path=self.out_wav, lead_in_sec=0.0, tail_out_sec=0.0,
        )
        self.assertEqual(st2["cache_hits"], 1)
        self.assertEqual(st2["synthesized"], 0)

        # 换内容 → 缓存键变化，必须重合成
        cast_b = self._cast({"雪之下": {"voice": "sid:51", "ref_audio": str(self.ref_b)}})
        st3 = render.render_records(
            records, cast_b, MockBackend(), cache_dir=self.cache_dir,
            output_path=self.out_wav, lead_in_sec=0.0, tail_out_sec=0.0,
        )
        self.assertEqual(st3["synthesized"], 1)

    def test_unsupported_ref_audio_warns_but_still_renders(self):
        cast = self._cast({"雪之下": {"voice": "sid:51", "ref_audio": str(self.ref_a)}})
        records = [make_rec("ch01-p0001-s01", text="后端不支持参考音频。", speaker="雪之下")]
        logs: list[str] = []
        backend = ToneBackend()  # supports_ref_audio 默认 False
        st = render.render_records(
            records, cast, backend, cache_dir=self.cache_dir,
            output_path=self.out_wav, lead_in_sec=0.0, tail_out_sec=0.0,
            log=logs.append,
        )
        self.assertTrue(self.out_wav.exists())
        self.assertEqual(st["ref_audio_units"], 1)
        self.assertEqual(len(st["ignored_ref_audio"]), 1)
        self.assertTrue(any("忽略参考音频" in line for line in logs))
        self.assertIsNone(backend.calls[0]["ref_audio"])

        # 即便被忽略，缓存键仍含指纹：换参考音频不会静默复用旧音频
        cast_b = self._cast({"雪之下": {"voice": "sid:51", "ref_audio": str(self.ref_b)}})
        st2 = render.render_records(
            records, cast_b, ToneBackend(), cache_dir=self.cache_dir,
            output_path=self.out_wav, lead_in_sec=0.0, tail_out_sec=0.0,
        )
        self.assertEqual(st2["synthesized"], 1)
        self.assertEqual(st2["cache_hits"], 0)

    # ---------- 增益按「后端 + 音色」分组 ----------

    def test_voice_gains_are_grouped_per_backend(self):
        loud = render.to_standard_samples(make_sine_audio(duration=1.2, amplitude=16000))
        quiet = render.to_standard_samples(make_sine_audio(duration=1.2, amplitude=3000))
        # 每个 key 至少 3 句长音，才会走「按音色独立归一」而不是回退中位
        segs = [("tone::sid:1", loud)] * 3 + [("tone_alt::sid:1", quiet)] * 3
        gains = render.compute_voice_gains(segs)
        self.assertEqual(set(gains), {"tone::sid:1", "tone_alt::sid:1"})
        # 同一个 sid 串在不同后端下要各自归一化，不能共用一个增益
        self.assertNotAlmostEqual(gains["tone::sid:1"], gains["tone_alt::sid:1"], places=3)

        fixed = render.compute_voice_gains(segs, fixed_gains_db={"tone_alt::sid:1": -6.0})
        self.assertAlmostEqual(fixed["tone_alt::sid:1"], 10 ** (-6.0 / 20.0), places=5)

    def test_cast_parses_pitch_and_empty_keeps_legacy_key(self):
        cast = render.CastConfig.from_dict(
            {
                "narrator": {"voice": "zh-CN-YunyangNeural", "pitch": "-8Hz"},
                "characters": {
                    "甲": {"voice": "zh-CN-XiaoyiNeural", "pitch": "+15Hz"},
                    "乙": {"voice": "zh-CN-XiaoxiaoNeural", "pitch": ""},
                },
            }
        )
        self.assertEqual(cast.narrator.pitch, "-8Hz")
        self.assertEqual(cast.characters["甲"].pitch, "+15Hz")
        self.assertIsNone(cast.characters["乙"].pitch)

        common = dict(norm_text="同一句话。", backend_name="edge", model_version="v", voice="v", speed=1.0)
        plain = render.compute_cache_key(**common)
        self.assertEqual(plain, render.compute_cache_key(pitch=None, **common))
        self.assertEqual(plain, render.compute_cache_key(pitch="", **common))
        self.assertNotEqual(plain, render.compute_cache_key(pitch="+12Hz", **common))

    def test_merge_does_not_cross_pitch(self):
        """同一说话人、同音色同语速，但 pitch 不同 → 不能合并成一个单元。"""
        records = [
            make_rec("ch01-p0001-s01", text="第一句。", speaker="甲"),
            make_rec("ch01-p0002-s01", text="第二句。", speaker="甲"),
        ]

        class AlternatingCast:
            def __init__(self, specs):
                self.specs = specs
                self.i = 0

            def resolve(self, rec):
                spec = self.specs[min(self.i, len(self.specs) - 1)]
                self.i += 1
                return spec, False

        different = render.build_units(
            records,
            AlternatingCast([
                render.VoiceSpec("sid:1", 1.0, pitch="+12Hz"),
                render.VoiceSpec("sid:1", 1.0, pitch="-12Hz"),
            ]),
        )
        self.assertEqual(len(different), 2)
        same = render.build_units(
            records,
            AlternatingCast([
                render.VoiceSpec("sid:1", 1.0, pitch="+12Hz"),
                render.VoiceSpec("sid:1", 1.0, pitch="+12Hz"),
            ]),
        )
        self.assertEqual(len(same), 1)

    def test_voice_gain_key_differs_by_pitch(self):
        self.assertEqual(render.voice_gain_key("edge", "sid:1"), "edge::sid:1")
        self.assertEqual(render.voice_gain_key("edge", "sid:1", ""), "edge::sid:1")
        self.assertEqual(render.voice_gain_key("edge", "sid:1", "+12Hz"), "edge::sid:1::+12Hz")

        loud = render.to_standard_samples(make_sine_audio(duration=1.2, amplitude=16000))
        quiet = render.to_standard_samples(make_sine_audio(duration=1.2, amplitude=3000))
        segs = [("edge::sid:1::+12Hz", loud)] * 3 + [("edge::sid:1::-12Hz", quiet)] * 3
        gains = render.compute_voice_gains(segs)
        self.assertEqual(set(gains), {"edge::sid:1::+12Hz", "edge::sid:1::-12Hz"})
        self.assertNotAlmostEqual(gains["edge::sid:1::+12Hz"], gains["edge::sid:1::-12Hz"], places=3)

    def test_pitch_on_supported_backend_is_passed_and_cached(self):
        class PitchBackend(ToneBackend):
            name = "tone_pitch"
            supports_pitch = True

        cast = self._cast({"雪之下": {"voice": "sid:51", "pitch": "+12Hz"}})
        records = [make_rec("ch01-p0001-s01", text="带音高的一句。", speaker="雪之下")]
        backend = PitchBackend(duration=0.2)
        st = render.render_records(
            records, cast, backend, cache_dir=self.cache_dir,
            output_path=self.out_wav, lead_in_sec=0.0, tail_out_sec=0.0,
        )
        self.assertEqual(backend.calls[0]["pitch"], "+12Hz")
        self.assertEqual(st["synthesized"], 1)
        # 换一个 pitch 必须重合成（缓存键含 pitch）
        cast2 = self._cast({"雪之下": {"voice": "sid:51", "pitch": "+8Hz"}})
        st2 = render.render_records(
            records, cast2, PitchBackend(duration=0.2), cache_dir=self.cache_dir,
            output_path=self.out_wav, lead_in_sec=0.0, tail_out_sec=0.0,
        )
        self.assertEqual(st2["synthesized"], 1)
        self.assertEqual(st2["cache_hits"], 0)

    def test_pitch_on_unsupported_backend_warns_and_still_renders(self):
        cast = self._cast({"雪之下": {"voice": "sid:51", "pitch": "+12Hz"}})
        records = [make_rec("ch01-p0001-s01", text="不支持音高的后端。", speaker="雪之下")]
        logs: list[str] = []
        backend = ToneBackend(duration=0.2)
        st = render.render_records(
            records, cast, backend, cache_dir=self.cache_dir,
            output_path=self.out_wav, lead_in_sec=0.0, tail_out_sec=0.0,
            log=logs.append,
        )
        self.assertTrue(self.out_wav.exists())
        self.assertEqual(st["synthesized"], 1)
        self.assertIsNone(backend.calls[0]["pitch"])
        self.assertTrue(any("忽略音高" in line for line in logs))
        # 即便被忽略，键仍含 pitch：换 pitch 不会静默复用旧音频
        cast2 = self._cast({"雪之下": {"voice": "sid:51", "pitch": "+8Hz"}})
        st2 = render.render_records(
            records, cast2, ToneBackend(duration=0.2), cache_dir=self.cache_dir,
            output_path=self.out_wav, lead_in_sec=0.0, tail_out_sec=0.0,
        )
        self.assertEqual(st2["synthesized"], 1)
        self.assertEqual(st2["cache_hits"], 0)

    def test_fixed_gain_db_lookup_uses_backend_voice_key(self):
        """固定增益必须按 `后端::音色` 查到；否则带 gain_db 的角色会退回中位归一化。

        构造两版 cast：gain_db=-6 与 0，都绕过按音色归一（固定增益）。
        若键写错（只按 voice），两版都会走归一化 → 电平相同（0 dB）；
        键正确时两版差 6 dB。
        """
        def render_rms(gain_db: float, rtype: str, name: str) -> float:
            if rtype == "narration":
                cast = self._cast({}, narrator={
                    "voice": "sid:50", "backend": "tone_alt", "gain_db": gain_db,
                })
                records = [make_rec("ch01-p0001-s01", rtype="narration", text="固定增益旁白。")]
            else:
                cast = self._cast({
                    "雪之下": {"voice": "sid:51", "backend": "tone_alt", "gain_db": gain_db},
                })
                records = [make_rec("ch01-p0001-s01", text="固定增益台词。", speaker="雪之下")]
            out = self.tmp_dir / "out" / name
            render.render_records(
                records, cast, ToneBackend(duration=0.30), cache_dir=self.cache_dir,
                output_path=out, lead_in_sec=0.0, tail_out_sec=0.0,
                backends={"tone_alt": AltToneBackend(duration=0.30)},
            )
            samples = _read_samples(out)
            segs = _speech_segments(samples)
            return _rms(samples, *segs[0])

        for rtype in ("dialogue", "narration"):
            loud = render_rms(0.0, rtype, f"{rtype}_0.wav")
            quiet = render_rms(-6.0, rtype, f"{rtype}_-6.wav")
            self.assertAlmostEqual(_db_ratio(quiet, loud), -6.0, delta=0.3, msg=rtype)

    def test_prune_only_touches_manifest_backends(self):
        """混用后端时清理缓存不能误删另一后端的文件。"""
        cast = self._cast(
            {
                "雪之下": {"voice": "sid:51"},
                "八幡": {"voice": "sid:52", "backend": "tone_alt"},
            }
        )
        records = [
            make_rec("ch01-p0001-s01", text="默认后端一句。", speaker="雪之下"),
            make_rec("ch01-p0002-s01", text="另一后端一句。", speaker="八幡"),
        ]
        st = render.render_records(
            records, cast, ToneBackend(), cache_dir=self.cache_dir,
            output_path=self.out_wav, lead_in_sec=0.0, tail_out_sec=0.0,
            backends={"tone_alt": AltToneBackend()}, prune_cache=True,
        )
        self.assertEqual(st["pruned_cache_files"], 0)
        self.assertEqual(len(list(self.cache_dir.glob("*.wav"))), 2)
        self.assertTrue((self.cache_dir / ".manifest_tone.json").exists())
        self.assertTrue((self.cache_dir / ".manifest_tone_alt.json").exists())




def _read_samples(path: Path) -> array.array:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    samples = array.array("h")
    samples.frombytes(raw)
    return samples


def _speech_segments(
    samples: array.array,
    threshold: int = 100,
    min_gap: int = 480,
) -> list[tuple[int, int]]:
    """按「超过阈值的连续段」切出每句话，返回 [(start, end), ...]（闭区间）。"""
    segs: list[tuple[int, int]] = []
    start: int | None = None
    last = 0
    for i, v in enumerate(samples):
        if abs(v) > threshold:
            if start is None:
                start = i
            elif i - last > min_gap:
                segs.append((start, last))
                start = i
            last = i
    if start is not None:
        segs.append((start, last))
    return segs


def _rms(samples: array.array, lo: int, hi: int) -> float:
    chunk = samples[lo : hi + 1]
    if not chunk:
        return 0.0
    return math.sqrt(sum(float(v) * float(v) for v in chunk) / len(chunk))


def _db_ratio(rms_a: float, rms_b: float) -> float:
    return 20.0 * math.log10(rms_a / rms_b)


def _pause_meta(
    para: str,
    rtype: str = "dialogue",
    text: str = "普通一句台词。",
    speaker: str = "甲",
    chapter: str = "ch01",
    is_cont: bool = False,
) -> dict[str, Any]:
    return {
        "para": para,
        "chapter": chapter,
        "type": rtype,
        "text": text,
        "speaker": speaker,
        "is_cont": is_cont,
    }


class TestListenPolish(unittest.TestCase):
    """B1 听感四件套：四档气口 / 旁白 -1.2 dB / inner 降速降增益 / 章头尾留白。"""

    def setUp(self):
        self.tmp_dir = WORKSPACE / "_test_render_polish_tmp"
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = self.tmp_dir / "cache"
        self.out_wav = self.tmp_dir / "out" / "ch01.wav"
        self.cast = render.CastConfig.from_dict(
            {
                "narrator": {"voice": "sid:50", "speed": 1.0},
                "characters": {
                    "雪之下": {"voice": "sid:51"},
                    "八幡": {"voice": "sid:52"},
                    "旁白读者": {"voice": "sid:53"},
                },
            }
        )

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # ---------- 1) 四档气口 ----------

    def test_db_to_ratio_helper(self):
        self.assertAlmostEqual(render.db_to_ratio(0.0), 1.0, places=6)
        self.assertAlmostEqual(render.db_to_ratio(-1.2), 0.870964, places=5)
        self.assertAlmostEqual(render.db_to_ratio(-1.0), 0.891251, places=5)

    def test_pause_tier_classifies_four_kinds(self):
        fast = render.pause_tier(
            _pause_meta("ch01-p0001", text="走。", speaker="甲"),
            _pause_meta("ch01-p0002", text="不。", speaker="乙"),
        )
        intra = render.pause_tier(
            _pause_meta("ch01-p0001", text="这句话确实稍微长一点。", speaker="甲"),
            _pause_meta("ch01-p0001", text="同一段里换人说话。", speaker="乙"),
        )
        inter = render.pause_tier(
            _pause_meta("ch01-p0001", text="这句话确实稍微长一点。", speaker="甲"),
            _pause_meta("ch01-p0002", text="换段了换段了换段。", speaker="乙"),
        )
        scene_chapter = render.pause_tier(
            _pause_meta("ch01-p0001", text="上一章最后一句。", speaker="甲"),
            _pause_meta("ch02-p0001", text="新章第一句。", speaker="甲", chapter="ch02"),
        )
        scene_cue = render.pause_tier(
            _pause_meta("ch01-p0001", text="那天之后他走了。", speaker="甲"),
            _pause_meta(
                "ch01-p0002",
                rtype="narration",
                text="第二天，雨停了。",
                speaker=None,
            ),
        )
        self.assertEqual(fast, render.PAUSE_TIER_FAST)
        self.assertEqual(intra, render.PAUSE_TIER_INTRA)
        self.assertEqual(inter, render.PAUSE_TIER_INTER)
        self.assertEqual(scene_chapter, render.PAUSE_TIER_SCENE)
        self.assertEqual(scene_cue, render.PAUSE_TIER_SCENE)

    def test_pause_tier_priority_and_guards(self):
        # 跨章 > 快怼：换章时哪怕两侧都是超短台词，也要给转场留白
        self.assertEqual(
            render.pause_tier(
                _pause_meta("ch01-p0001", text="走。", speaker="甲"),
                _pause_meta("ch02-p0001", text="好。", speaker="乙", chapter="ch02"),
            ),
            render.PAUSE_TIER_SCENE,
        )
        # 快怼必须换人：同一人连续两句短台词（欠合并）不算快怼
        self.assertNotEqual(
            render.pause_tier(
                _pause_meta("ch01-p0001", text="走。", speaker="甲"),
                _pause_meta("ch01-p0002", text="好。", speaker="甲"),
            ),
            render.PAUSE_TIER_FAST,
        )
        # 旁白不参与快怼
        self.assertNotEqual(
            render.pause_tier(
                _pause_meta("ch01-p0001", rtype="narration", text="他走。", speaker=None),
                _pause_meta("ch01-p0002", text="好。", speaker="乙"),
            ),
            render.PAUSE_TIER_FAST,
        )
        # continuation（跨段承接）按段内处理
        self.assertEqual(
            render.pause_tier(
                _pause_meta("ch01-p0001", text="这句稍长一点点。", speaker="甲"),
                _pause_meta("ch01-p0002", text="承接上一段。", speaker="甲", is_cont=True),
            ),
            render.PAUSE_TIER_INTRA,
        )
        # 普通换段旁白（无转场词）不能误判成转场
        self.assertEqual(
            render.pause_tier(
                _pause_meta("ch01-p0001", text="他把杯子放下。", speaker=None, rtype="narration"),
                _pause_meta("ch01-p0002", text="窗外有风。", speaker=None, rtype="narration"),
            ),
            render.PAUSE_TIER_INTER,
        )

    def test_pause_seconds_four_tiers_are_ordered(self):
        fast = render.pause_seconds("走。", False, 0.20, 0.60, tier=render.PAUSE_TIER_FAST)
        intra = render.pause_seconds("还是走。", True, 0.20, 0.60, tier=render.PAUSE_TIER_INTRA)
        inter = render.pause_seconds("还是走。", False, 0.20, 0.60, tier=render.PAUSE_TIER_INTER)
        scene = render.pause_seconds("还是走。", False, 0.20, 0.60, tier=render.PAUSE_TIER_SCENE)
        self.assertLess(fast, intra)
        self.assertLess(intra, inter)
        self.assertLess(inter, scene)
        self.assertAlmostEqual(fast, render.DEFAULT_FAST_PAUSE, places=3)
        self.assertAlmostEqual(scene, render.DEFAULT_SCENE_PAUSE, places=3)

    def test_rendered_gaps_follow_four_tiers(self):
        """真渲染一遍：三段式以上，量出来的气口长度必须按 快怼<段内<换段<转场 排列。"""
        records = [
            make_rec("ch01-p0001-s01", rtype="narration", text="推开门。"),
            make_rec("ch01-p0001-s02", rtype="dialogue", text="你是谁？", speaker="雪之下"),
            make_rec("ch01-p0002-s01", rtype="dialogue", text="关你什么事。", speaker="八幡"),
            make_rec("ch01-p0003-s01", rtype="dialogue", text="我只是路过。", speaker="雪之下"),
            make_rec("ch01-p0004-s01", rtype="narration", text="第二天，他离开了。"),
            make_rec("ch01-p0006-s01", rtype="narration", text="雨还在下。"),
        ]
        stats = render.render_records(
            records,
            self.cast,
            ToneBackend(duration=0.20),
            cache_dir=self.cache_dir,
            output_path=self.out_wav,
        )
        # 段内 1 处、快怼 2 处、转场 1 处、普通换段 1 处
        self.assertEqual(
            stats["pause_tiers"],
            {
                render.PAUSE_TIER_FAST: 2,
                render.PAUSE_TIER_INTRA: 1,
                render.PAUSE_TIER_INTER: 1,
                render.PAUSE_TIER_SCENE: 1,
            },
        )

        segs = _speech_segments(_read_samples(self.out_wav))
        self.assertEqual(len(segs), 6, segs)
        gaps = [
            (segs[i + 1][0] - segs[i][1]) / TARGET_SAMPLE_RATE
            for i in range(len(segs) - 1)
        ]
        intra, fast1, fast2, scene, inter = gaps
        # 量的是两句话首尾的间距；trim_edge_silence 不额外补静音，气口即停顿本身
        self.assertAlmostEqual(intra, 0.38 + 0.05, delta=0.02)  # 段内：句号 + 换人
        self.assertAlmostEqual(fast1, 0.12, delta=0.02)
        self.assertAlmostEqual(fast2, 0.12, delta=0.02)
        self.assertAlmostEqual(scene, 1.10, delta=0.02)
        self.assertAlmostEqual(inter, 0.60, delta=0.02)

    # ---------- 2) 旁白 -1.2 dB ----------

    def test_narration_is_1_2db_below_character(self):
        records = [
            make_rec("ch01-p0001-s01", rtype="narration", text="月光落在窗台上。"),
            make_rec("ch01-p0002-s01", rtype="dialogue", text="谁在那边？", speaker="雪之下"),
        ]
        stats = render.render_records(
            records,
            self.cast,
            ToneBackend(duration=0.30),
            cache_dir=self.cache_dir,
            output_path=self.out_wav,
            lead_in_sec=0.0,
            tail_out_sec=0.0,
        )
        self.assertAlmostEqual(stats["narration_gain_db"], -1.2, places=3)
        segs = _speech_segments(_read_samples(self.out_wav))
        self.assertEqual(len(segs), 2, segs)
        narration_rms = _rms(_read_samples(self.out_wav), *segs[0])
        character_rms = _rms(_read_samples(self.out_wav), *segs[1])
        self.assertAlmostEqual(_db_ratio(narration_rms, character_rms), -1.2, delta=0.15)

    def test_narration_gain_not_applied_to_fallback_dialogue(self):
        """降级到旁白朗读的台词仍算对白内容，不能跟着旁白一起压低（会伤可懂度）。"""
        records = [
            make_rec("ch01-p0001-s01", rtype="dialogue", text="没判出是谁说的。", speaker="unknown"),
            make_rec("ch01-p0002-s01", rtype="dialogue", text="这句判出来了。", speaker="雪之下"),
        ]
        render.render_records(
            records,
            self.cast,
            ToneBackend(duration=0.30),
            cache_dir=self.cache_dir,
            output_path=self.out_wav,
            lead_in_sec=0.0,
            tail_out_sec=0.0,
        )
        samples = _read_samples(self.out_wav)
        segs = _speech_segments(samples)
        self.assertEqual(len(segs), 2, segs)
        self.assertAlmostEqual(_db_ratio(_rms(samples, *segs[0]), _rms(samples, *segs[1])), 0.0, delta=0.2)

    # ---------- 3) inner 独白降速降增益 ----------

    def test_inner_gets_slower_speed_and_separate_cache(self):
        records = [
            make_rec("ch01-p0001-s01", rtype="dialogue", text="这是同一句台词。", speaker="雪之下"),
            make_rec("ch01-p0002-s01", rtype="inner", text="这是同一句台词。", speaker="雪之下"),
        ]
        units = render.build_units(records, self.cast)
        self.assertEqual(len(units), 2)
        self.assertAlmostEqual(float(units[1]["speed"]), render.DEFAULT_INNER_SPEED_FACTOR, places=3)
        self.assertTrue(units[1]["is_inner"])
        self.assertFalse(units[0]["is_inner"])

        stats = render.render_records(
            records,
            self.cast,
            MockBackend(sec_per_char=0.05, min_sec=0.10),
            cache_dir=self.cache_dir,
            output_path=self.out_wav,
            lead_in_sec=0.0,
            tail_out_sec=0.0,
        )
        # 语速进缓存键：同一句话的台词与独白必须是两份缓存，不能互相复用
        self.assertEqual(stats["synthesized"], 2)
        self.assertEqual(stats["cache_hits"], 0)
        lengths = sorted(len(_read_samples(p)) for p in self.cache_dir.glob("*.wav"))
        self.assertEqual(len(lengths), 2)
        self.assertAlmostEqual(lengths[1] / lengths[0], 1 / render.DEFAULT_INNER_SPEED_FACTOR, delta=0.002)

    def test_inner_is_1db_quieter(self):
        records = [
            make_rec("ch01-p0001-s01", rtype="dialogue", text="外面很吵。", speaker="雪之下"),
            make_rec("ch01-p0002-s01", rtype="inner", text="他们不会发现的。", speaker="雪之下"),
        ]
        stats = render.render_records(
            records,
            self.cast,
            ToneBackend(duration=0.30),
            cache_dir=self.cache_dir,
            output_path=self.out_wav,
            lead_in_sec=0.0,
            tail_out_sec=0.0,
        )
        self.assertAlmostEqual(stats["inner_gain_db"], -1.0, places=3)
        samples = _read_samples(self.out_wav)
        segs = _speech_segments(samples)
        self.assertEqual(len(segs), 2, segs)
        self.assertAlmostEqual(_db_ratio(_rms(samples, *segs[1]), _rms(samples, *segs[0])), -1.0, delta=0.15)

    def test_timeline_has_sentence_ids_and_units(self):
        records = [
            make_rec("ch01-p0001-s01", rtype="dialogue", text="第一句。", speaker="雪之下"),
            make_rec("ch01-p0002-s01", rtype="dialogue", text="第二句。", speaker="雪之下"),
            make_rec("ch01-p0003-s01", rtype="narration", text="旁白。", speaker=None),
        ]
        self.out_wav.parent.mkdir(parents=True, exist_ok=True)
        old = os.environ.get("RENDER_TIMELINE")
        os.environ["RENDER_TIMELINE"] = "1"
        try:
            render.render_records(
                records,
                self.cast,
                MockBackend(sec_per_char=0.05, min_sec=0.10),
                cache_dir=self.cache_dir,
                output_path=self.out_wav,
                lead_in_sec=0.0,
                tail_out_sec=0.0,
            )
        finally:
            if old is None:
                os.environ.pop("RENDER_TIMELINE", None)
            else:
                os.environ["RENDER_TIMELINE"] = old
        tl_path = self.out_wav.with_name(self.out_wav.name + ".timeline.json")
        timeline = json.loads(tl_path.read_text(encoding="utf-8"))
        self.assertEqual(timeline[0]["unit"], 1)
        self.assertEqual(timeline[0]["id"], "ch01-p0001-s01")
        self.assertEqual(timeline[0]["ids"], ["ch01-p0001-s01", "ch01-p0002-s01"])
        self.assertEqual(timeline[0]["line"], 1)
        self.assertEqual(timeline[0]["lines"], [1, 2])
        self.assertEqual(timeline[1]["unit"], 2)
        self.assertEqual(timeline[1]["id"], "ch01-p0003-s01")
        self.assertEqual(timeline[1]["lines"], [3])

    # ---------- 4) 章头/章尾留白 ----------

    def test_chapter_head_and_tail_padding(self):
        records = [make_rec("ch01-p0001-s01", rtype="narration", text="月光落在窗台上。")]
        stats = render.render_records(
            records,
            self.cast,
            ToneBackend(duration=0.20),
            cache_dir=self.cache_dir,
            output_path=self.out_wav,
        )
        samples = _read_samples(self.out_wav)
        seg = _speech_segments(samples)
        self.assertEqual(len(seg), 1, seg)
        lead_silence = seg[0][0] / TARGET_SAMPLE_RATE
        tail_silence = (len(samples) - 1 - seg[0][1]) / TARGET_SAMPLE_RATE
        self.assertAlmostEqual(lead_silence, render.DEFAULT_LEAD_IN_SEC, delta=0.02)
        self.assertAlmostEqual(tail_silence, render.DEFAULT_TAIL_OUT_SEC, delta=0.02)
        self.assertAlmostEqual(
            stats["duration_sec"],
            render.DEFAULT_LEAD_IN_SEC + render.DEFAULT_TAIL_OUT_SEC + 0.20,
            delta=0.02,
        )

    def test_custom_and_zero_padding(self):
        records = [make_rec("ch01-p0001-s01", rtype="narration", text="月光落在窗台上。")]
        st = render.render_records(
            records,
            self.cast,
            ToneBackend(duration=0.20),
            cache_dir=self.cache_dir,
            output_path=self.out_wav,
            lead_in_sec=0.3,
            tail_out_sec=0.5,
        )
        self.assertAlmostEqual(st["duration_sec"], 0.3 + 0.5 + 0.20, delta=0.02)
        st0 = render.render_records(
            records,
            self.cast,
            ToneBackend(duration=0.20),
            cache_dir=self.cache_dir,
            output_path=self.out_wav,
            lead_in_sec=0.0,
            tail_out_sec=0.0,
        )
        self.assertAlmostEqual(st0["duration_sec"], 0.20, delta=0.02)

    # ---------- 一键回退 ----------

    def test_no_listen_polish_restores_v32(self):
        records = [
            make_rec("ch01-p0001-s01", rtype="narration", text="月光落在窗台上。"),
            make_rec("ch01-p0002-s01", rtype="dialogue", text="谁在那边？", speaker="雪之下"),
        ]
        stats = render.render_records(
            records,
            self.cast,
            ToneBackend(duration=0.30),
            cache_dir=self.cache_dir,
            output_path=self.out_wav,
            listen_polish=False,
        )
        self.assertFalse(stats["listen_polish"])
        self.assertEqual(stats["narration_gain_db"], 0.0)
        self.assertEqual(stats["lead_in_sec"], 0.0)
        self.assertEqual(stats["tail_out_sec"], 0.0)
        self.assertEqual(stats["pause_tiers"][render.PAUSE_TIER_FAST], 0)
        samples = _read_samples(self.out_wav)
        segs = _speech_segments(samples)
        self.assertEqual(len(segs), 2, segs)
        # 无章头尾留白：第一句从 0 附近开始
        self.assertLess(segs[0][0] / TARGET_SAMPLE_RATE, 0.03)
        self.assertAlmostEqual(_db_ratio(_rms(samples, *segs[0]), _rms(samples, *segs[1])), 0.0, delta=0.2)

    def test_cli_passes_listen_polish_flags(self):
        records = [make_rec("ch01-p0001-s01", rtype="narration", text="月光落在窗台上。")]
        script_file = self.tmp_dir / "ch01.jsonl"
        cast_file = self.tmp_dir / "cast.json"
        script_file.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )
        cast_file.write_text(
            json.dumps({"narrator": {"voice": "sid:50"}, "characters": {}}, ensure_ascii=False),
            encoding="utf-8",
        )
        code = render.main(
            [
                str(script_file),
                "--cast", str(cast_file),
                "-o", str(self.out_wav),
                "--backend", "mock",
                "--cache-dir", str(self.cache_dir),
                "--lead-in", "0.2",
                "--tail-out", "0.4",
                "--narration-gain-db", "-2.0",
                "--inner-speed", "0.9",
                "--no-qc",
            ]
        )
        self.assertEqual(code, 0)
        # mock：8 字 × 0.08 = 0.64s + 章头 0.2 + 章尾 0.4 = 1.24s
        with wave.open(str(self.out_wav), "rb") as wf:
            duration = wf.getnframes() / wf.getframerate()
        self.assertAlmostEqual(duration, 1.24, delta=0.02)


if __name__ == "__main__":
    unittest.main(verbosity=2)
