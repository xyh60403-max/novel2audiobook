"""静音占位后端，用于无模型离线验证全链路与缓存逻辑。"""

from __future__ import annotations

from tts.base import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    TARGET_SAMPLE_WIDTH,
    AudioData,
    TTSBackend,
)


class MockBackend(TTSBackend):
    """返回与文本长度成比例的静音 PCM，零外部依赖。"""

    name = "mock"
    model_version = "mock-v1"
    # 测试用：接受 ref_audio 并记录，方便验证「参考音频透传到后端」这条链路
    supports_ref_audio = True

    def __init__(self, sec_per_char: float = 0.08, min_sec: float = 0.25, max_sec: float = 10.0):
        self.sec_per_char = sec_per_char
        self.min_sec = min_sec
        self.max_sec = max_sec
        self.calls: list[dict[str, object]] = []

    def synthesize(
        self,
        text: str,
        voice: str,
        speed: float = 1.0,
        *,
        emotion: str | None = None,
        style: str | None = None,
        ref_audio: str | None = None,
        pitch: str | None = None,
    ) -> AudioData:
        safe_speed = max(0.25, min(4.0, float(speed)))
        self.calls.append(
            {"text": text, "voice": voice, "speed": safe_speed, "ref_audio": ref_audio, "pitch": pitch}
        )

        char_count = max(1, len(text.strip()))
        duration = (char_count * self.sec_per_char) / safe_speed
        duration = max(self.min_sec, min(self.max_sec, duration))

        num_samples = int(round(duration * TARGET_SAMPLE_RATE))
        pcm_bytes = b"\x00\x00" * num_samples
        return AudioData(
            pcm_bytes=pcm_bytes,
            sample_rate=TARGET_SAMPLE_RATE,
            channels=TARGET_CHANNELS,
            sample_width=TARGET_SAMPLE_WIDTH,
        )
