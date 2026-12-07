"""TTS 后端包入口与工厂函数。"""

from __future__ import annotations

from typing import Any

from tts.base import AudioData, TTSBackend, TTSBackendUnavailableError, TTSError
from tts.dashscope_tts import DashScopeTTSBackend
from tts.edge import EdgeTTSBackend
from tts.http_tts import HTTPTTSBackend
from tts.kokoro import KokoroBackend
from tts.mock import MockBackend
from tts.piper import PiperBackend
from tts.sherpa_kokoro import SherpaKokoroBackend

__all__ = [
    "AudioData",
    "TTSBackend",
    "TTSError",
    "TTSBackendUnavailableError",
    "MockBackend",
    "KokoroBackend",
    "PiperBackend",
    "SherpaKokoroBackend",
    "EdgeTTSBackend",
    "HTTPTTSBackend",
    "DashScopeTTSBackend",
    "create_backend",
]

# 供 CLI 的 --backend choices 使用：这里列出的都能 create_backend；
# kokoro（PyTorch）已停用，故意不列，避免用户误选一个必然失败的档。
CLI_BACKEND_CHOICES = ("mock", "piper", "sherpa_kokoro", "edge", "http_tts", "dashscope")


def create_backend(name: str, **kwargs: Any) -> TTSBackend:
    """按名称创建 TTS 后端实例。"""
    key = name.strip().lower()
    if key == "mock":
        return MockBackend(**kwargs)
    if key == "kokoro":
        return KokoroBackend(**kwargs)
    if key == "piper":
        return PiperBackend(**kwargs)
    if key == "sherpa_kokoro":
        return SherpaKokoroBackend(**kwargs)
    if key == "edge":
        return EdgeTTSBackend(**kwargs)
    if key in ("http_tts", "http", "openai_tts"):
        return HTTPTTSBackend(**kwargs)
    if key in ("dashscope", "dashscope_tts", "bailian"):
        return DashScopeTTSBackend(**kwargs)
    raise TTSError(
        f"不支持的 TTS 后端: {name!r}"
        f"（当前可用: mock, kokoro, piper, sherpa_kokoro, edge, http_tts, dashscope）"
    )
