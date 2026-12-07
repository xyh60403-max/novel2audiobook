"""TTS 后端抽象接口与统一音频数据结构。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

TARGET_SAMPLE_RATE = 24000
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH = 2  # 16-bit signed PCM


class TTSError(RuntimeError):
    """单句 TTS 合成失败（可隔离并重试）。"""


class TTSBackendUnavailableError(TTSError):
    """TTS 后端运行时缺失或模型加载失败（致命错误，必须立即 fail-fast）。"""


@dataclass(frozen=True)
class AudioData:
    """原始 PCM 音频数据（16-bit 有符号小端）。"""

    pcm_bytes: bytes
    sample_rate: int = TARGET_SAMPLE_RATE
    channels: int = TARGET_CHANNELS
    sample_width: int = TARGET_SAMPLE_WIDTH


class TTSBackend(ABC):
    """所有 TTS 后端必须实现的抽象基类。"""

    name: str = "base"
    model_version: str = "0"
    # 是否支持音色克隆/参考音频。不支持的 backend 收到 ref_audio 时由 render 层告警忽略。
    supports_ref_audio: bool = False
    # 是否支持音高偏移（如 edge-tts 的 "+12Hz"）。不支持的 backend 收到 pitch 时告警忽略。
    supports_pitch: bool = False

    def warmup(self) -> None:
        """可选的懒加载校验钩子，在首次真正需要合成前触发。"""

    @abstractmethod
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
        """
        将单段规范化后的文本合成为 PCM 音频。

        emotion / style 是**预留参数**：当前所有后端都忽略它们，
        留给将来支持情感控制的模型（CosyVoice2 / Index-TTS / 付费 TTS 等）使用。
        ref_audio 同理：只有 `supports_ref_audio = True` 的后端会真正使用，
        其余后端接收后忽略（render 层会打印一次告警）。
        pitch 是音高偏移字符串（如 "+12Hz" / "-10Hz"），只有 `supports_pitch = True` 的后端使用。
        新增后端只需在自己的 synthesize 里接收同名关键字参数即可，
        调用方（render.py）不需要改。
        """
        raise NotImplementedError
