"""Kokoro-82M 本地 CPU TTS 后端（优先适配 Kokoro-82M-v1.1-zh）。

设计原则：
  - 惰性导入第三方库，未安装 Kokoro 时不影响 mock 后端与单元测试运行。
  - 优先尝试 kokoro-onnx（Windows 轻薄本 CPU 友好），其次回退到 PyTorch 版 kokoro。
  - 模型路径与版本通过参数或环境变量传入，不在代码里写死绝对路径。

环境变量（使用 kokoro-onnx 时）：
  - KOKORO_MODEL_PATH:  ONNX 模型路径（例如 models/kokoro-v1.1-zh.onnx）
  - KOKORO_VOICES_PATH: 音色包路径（例如 models/voices-v1.1-zh.bin）
  - KOKORO_MODEL_VERSION: 写入缓存键的版本标识（默认 v1.1-zh）
"""

from __future__ import annotations

import array
import os
from typing import Any, Iterable

from tts.base import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    TARGET_SAMPLE_WIDTH,
    AudioData,
    TTSBackend,
    TTSBackendUnavailableError,
    TTSError,
)


def _float_samples_to_pcm16(samples: Iterable[float]) -> bytes:
    """将 [-1.0, 1.0] 浮点波形安全转换为 16-bit 有符号 PCM 字节流。"""
    pcm = array.array("h")
    for s in samples:
        val = float(s)
        if val > 1.0:
            val = 1.0
        elif val < -1.0:
            val = -1.0
        pcm.append(int(round(val * 32767.0)))
    return pcm.tobytes()


class KokoroBackend(TTSBackend):
    """Kokoro-82M 本地推理后端（支持 kokoro-onnx 与 PyTorch kokoro）。"""

    name = "kokoro"

    def __init__(
        self,
        model_path: str | None = None,
        voices_path: str | None = None,
        model_version: str | None = None,
        lang_code: str = "z",
        repo_id: str | None = None,
    ):
        self.model_path = (model_path or os.environ.get("KOKORO_MODEL_PATH") or "").strip()
        self.voices_path = (voices_path or os.environ.get("KOKORO_VOICES_PATH") or "").strip()
        self.model_version = (
            model_version or os.environ.get("KOKORO_MODEL_VERSION") or "v1.1-zh"
        ).strip()
        self.lang_code = lang_code
        self.repo_id = (repo_id or os.environ.get("KOKORO_REPO_ID") or "").strip() or None
        self._engine: Any = None
        self._engine_kind: str | None = None

    def warmup(self) -> None:
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._engine is not None:
            return

        # 路径 1：优先使用 kokoro-onnx（轻量、无需 PyTorch）
        if self.model_path and self.voices_path:
            try:
                from kokoro_onnx import Kokoro  # type: ignore[import-not-found]
            except ImportError as exc:
                raise TTSBackendUnavailableError(
                    "检测到 KOKORO_MODEL_PATH，但未安装 kokoro-onnx。"
                    "请运行: pip install kokoro-onnx"
                ) from exc
            try:
                self._engine = Kokoro(self.model_path, self.voices_path)
                self._engine_kind = "onnx"
                return
            except Exception as exc:  # noqa: BLE001
                raise TTSBackendUnavailableError(f"加载 Kokoro ONNX 模型失败: {exc}") from exc

        # 路径 2：回退到官方 kokoro (PyTorch)
        try:
            from kokoro import KPipeline  # type: ignore[import-not-found]
        except ImportError as exc:
            raise TTSBackendUnavailableError(
                "未找到可用的 Kokoro 运行时。\n"
                "方案 A（推荐 CPU）：pip install kokoro-onnx，并设置 KOKORO_MODEL_PATH 与 KOKORO_VOICES_PATH。\n"
                "方案 B（PyTorch）：pip install kokoro misaki[zh] soundfile。"
            ) from exc

        try:
            kwargs = {"lang_code": self.lang_code}
            if self.repo_id:
                kwargs["repo_id"] = self.repo_id
            self._engine = KPipeline(**kwargs)
            self._engine_kind = "pytorch"
        except Exception as exc:  # noqa: BLE001
            raise TTSBackendUnavailableError(f"初始化 Kokoro KPipeline 失败: {exc}") from exc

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
        _ = ref_audio  # 该后端不支持音色克隆，参数保留以统一调用口径
        cleaned = text.strip()
        if not cleaned:
            return AudioData(b"", TARGET_SAMPLE_RATE, TARGET_CHANNELS, TARGET_SAMPLE_WIDTH)

        self._ensure_loaded()
        safe_speed = max(0.5, min(2.0, float(speed)))

        if self._engine_kind == "onnx":
            try:
                samples, sample_rate = self._engine.create(
                    cleaned, voice=voice, speed=safe_speed, lang="cmn"
                )
            except Exception as exc:  # noqa: BLE001
                raise TTSError(f"Kokoro ONNX 合成失败 (voice={voice}): {exc}") from exc
            pcm_bytes = _float_samples_to_pcm16(samples)
            return AudioData(pcm_bytes, int(sample_rate), TARGET_CHANNELS, TARGET_SAMPLE_WIDTH)

        # PyTorch KPipeline 模式
        chunks: list[bytes] = []
        try:
            for _gs, _ps, audio in self._engine(cleaned, voice=voice, speed=safe_speed):
                if audio is not None:
                    chunks.append(_float_samples_to_pcm16(audio))
        except Exception as exc:  # noqa: BLE001
            raise TTSError(f"Kokoro PyTorch 合成失败 (voice={voice}): {exc}") from exc

        return AudioData(b"".join(chunks), TARGET_SAMPLE_RATE, TARGET_CHANNELS, TARGET_SAMPLE_WIDTH)
