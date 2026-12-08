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

try:
    from tts.gpt_sovits import GPTSoVITSBackend
    _HAS_GPT_SOVITS = True
except ImportError:  # 公开库不含 gpt_sovits.py；本地开发库才提供
    _HAS_GPT_SOVITS = False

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
if _HAS_GPT_SOVITS:
    __all__.append("GPTSoVITSBackend")

# 供 CLI 的 --backend choices 使用：这里列出的都能 create_backend；
# kokoro（PyTorch）已停用，故意不列，避免用户误选一个必然失败的档。
CLI_BACKEND_CHOICES = (
    "mock", "piper", "sherpa_kokoro", "edge", "http_tts",
    *(("gpt_sovits",) if _HAS_GPT_SOVITS else ()),
    "dashscope",
)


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
    if key in ("gpt_sovits", "gpt-sovits", "gptsovits"):
        if not _HAS_GPT_SOVITS:
            raise TTSBackendUnavailableError(
                "TTS 后端 gpt_sovits 不可用：当前发行版未包含 tts/gpt_sovits.py"
            )
        return GPTSoVITSBackend(**kwargs)
    if key in ("dashscope", "dashscope_tts", "bailian"):
        return DashScopeTTSBackend(**kwargs)
    available = ", ".join(CLI_BACKEND_CHOICES)
    raise TTSError(f"不支持的 TTS 后端: {name!r}（当前可用: {available}）")
