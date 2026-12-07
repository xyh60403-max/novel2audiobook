"""Piper 本地 CPU TTS 后端（onnxruntime，无需 torch）。

为什么存在这个后端：
  Kokoro 的 PyTorch 版硬依赖 misaki[en] → spacy → transformers → torch（约 800MB），
  只为了中文音素化。Piper 走 onnxruntime（约 16MB），模型 60MB，中文可用，
  在轻薄本上装得快、跑得快。

音色约定：
  Piper 每个音色是一个独立模型文件。查找顺序：
    1. $PIPER_VOICE_DIR/{voice}.onnx
    2. $PIPER_VOICE_PATH（单个默认模型）
    3. models/ 下任意一个 *.onnx（兜底，并打印提示）
  找不到时降级到默认模型，而不是报错退出——和 cast.json 的降级策略保持一致。

环境变量：
  PIPER_VOICE_DIR   音色模型目录（默认 models/）
  PIPER_VOICE_PATH  默认模型完整路径（可选）
  PIPER_MODEL_VERSION  写入缓存键的版本标识（默认取模型文件大小+修改时间）
"""

from __future__ import annotations

import array
import os
from pathlib import Path
from typing import Any

from tts.base import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    TARGET_SAMPLE_WIDTH,
    AudioData,
    TTSBackend,
    TTSBackendUnavailableError,
    TTSError,
)

DEFAULT_VOICE = "zh_CN-huayan-medium"


def _default_model_dir() -> Path:
    return Path(os.environ.get("PIPER_VOICE_DIR") or "models")


def _find_model(voice: str) -> Path | None:
    explicit = (os.environ.get("PIPER_VOICE_PATH") or "").strip()
    if explicit and Path(explicit).exists():
        return Path(explicit)

    model_dir = _default_model_dir()
    candidate = model_dir / f"{voice}.onnx"
    if candidate.exists():
        return candidate

    fallback = model_dir / f"{DEFAULT_VOICE}.onnx"
    if fallback.exists():
        return fallback

    if model_dir.is_dir():
        found = sorted(model_dir.glob("*.onnx"))
        if found:
            return found[0]
    return None


def _float_to_pcm16(samples: Any) -> bytes:
    pcm = array.array("h")
    for s in samples:
        val = float(s)
        if val > 1.0:
            val = 1.0
        elif val < -1.0:
            val = -1.0
        pcm.append(int(round(val * 32767.0)))
    return pcm.tobytes()


class PiperBackend(TTSBackend):
    """Piper（onnxruntime）本地推理后端。"""

    name = "piper"

    def __init__(self, voice_dir: str | None = None, model_version: str | None = None):
        self.voice_dir = Path(voice_dir) if voice_dir else _default_model_dir()
        self.model_version = (
            model_version or os.environ.get("PIPER_MODEL_VERSION") or ""
        ).strip()
        self._voice: Any = None
        self._voice_model_name: str | None = None
        self._sample_rate: int = TARGET_SAMPLE_RATE

    # -- 内部 -------------------------------------------------------------

    def _load(self, voice: str) -> Any:
        path = _find_model_for_dir(self.voice_dir, voice)
        if path is None:
            raise TTSBackendUnavailableError(
                f"找不到 Piper 音色模型。请在 {self.voice_dir} 下放置 "
                f"{DEFAULT_VOICE}.onnx，或设置 PIPER_VOICE_PATH。"
            )

        if self._voice is not None and self._voice_model_name == path.name:
            return self._voice

        try:
            from piper import PiperVoice  # type: ignore[import-not-found]
        except ImportError as exc:
            raise TTSBackendUnavailableError(
                "未安装 piper-tts。请运行: pip install piper-tts"
            ) from exc

        try:
            self._voice = PiperVoice.load(str(path))
        except Exception as exc:  # noqa: BLE001
            raise TTSBackendUnavailableError(f"加载 Piper 模型失败 ({path}): {exc}") from exc

        self._voice_model_name = path.name
        if not self.model_version:
            st = path.stat()
            self.model_version = f"piper-{path.stem}-{st.st_size:x}"
        # 采样率从配置里读（huayan-medium 是 22050）
        config = getattr(self._voice, "config", None)
        sr = getattr(config, "sample_rate", None)
        self._sample_rate = int(sr) if sr else TARGET_SAMPLE_RATE
        return self._voice

    # -- 接口 -------------------------------------------------------------

    def warmup(self) -> None:
        """首句合成前校验运行时与模型，缺失即 fail-fast。"""
        self._load(DEFAULT_VOICE)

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

        model = self._load(voice)
        try:
            # speed 通过 length_scale 实现（越大越慢），需要包在 SynthesisConfig 里
            length_scale = 1.0 / max(0.5, min(2.0, float(speed)))
            try:
                from piper import SynthesisConfig  # type: ignore[import-not-found]

                syn_config = SynthesisConfig(length_scale=length_scale)
            except ImportError:  # 老版本 piper 没有 SynthesisConfig
                syn_config = None
            if syn_config is None:
                chunks = list(model.synthesize(cleaned))
            else:
                chunks = list(model.synthesize(cleaned, syn_config=syn_config))
        except Exception as exc:  # noqa: BLE001
            raise TTSError(f"Piper 合成失败 (voice={voice}): {exc}") from exc

        pcm_parts = [_float_to_pcm16(chunk.audio_float_array) for chunk in chunks]
        return AudioData(
            b"".join(pcm_parts),
            self._sample_rate,
            TARGET_CHANNELS,
            TARGET_SAMPLE_WIDTH,
        )


def _find_model_for_dir(model_dir: Path, voice: str) -> Path | None:
    explicit = (os.environ.get("PIPER_VOICE_PATH") or "").strip()
    if explicit and Path(explicit).exists():
        return Path(explicit)

    candidate = model_dir / f"{voice}.onnx"
    if candidate.exists():
        return candidate

    fallback = model_dir / f"{DEFAULT_VOICE}.onnx"
    if fallback.exists():
        return fallback

    if model_dir.is_dir():
        found = sorted(model_dir.glob("*.onnx"))
        if found:
            return found[0]
    return None
