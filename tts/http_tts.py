"""OpenAI 兼容的 `/v1/audio/speech` 后端（A2，优先对齐 Qwen3-TTS）。

零外部依赖：HTTP 用 `urllib`，WAV 用标准库 `wave` 解析。

环境变量（全部可选，缺一不可的是 BASE_URL / MODEL）：

    HTTP_TTS_BASE_URL   http://127.0.0.1:8000/v1      服务端根地址（也可直接写到 /audio/speech）
    HTTP_TTS_MODEL      qwen3-tts                    服务端模型名（变化会让缓存键失效）
    HTTP_TTS_API_KEY    可选；非空时加 `Authorization: Bearer ...`
    HTTP_TTS_TIMEOUT    可选；单次请求超时秒数（默认 120）
    HTTP_TTS_SAMPLE_RATE 可选；服务端返回 raw PCM 时的采样率（默认 24000）

协议假设（按 OpenAI `audio/speech`，Qwen3-TTS 兼容层通常照此实现）：

    POST {base}/audio/speech
    {"model": ..., "input": ..., "voice": ..., "response_format": "wav", "speed": 1.0,
     "ref_audio": "data:audio/wav;base64,..."}   # 仅当 cast 配了 ref_audio

`ref_audio` 的字段名与编码方式**是按 Qwen3-TTS 兼容层推测的**：真正接服务端时请以服务端文档为准；
不改协议的前提下，错误信息会把服务端返回体带出来，方便定位。

错误分类：
- 配置缺失（BASE_URL/MODEL 为空）→ `TTSBackendUnavailableError`（fail-fast）；
- ref_audio 文件不存在 → `TTSError`（数据问题，不重试也一样）；
- HTTP 非 200 / 超时 / 连接失败 / 响应无法解析 → `TTSError`（可重试或换端点）。
"""

from __future__ import annotations

import base64
import io
import json
import os
import socket
import sys
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

from tts.base import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    TARGET_SAMPLE_WIDTH,
    AudioData,
    TTSBackend,
    TTSError,
    TTSBackendUnavailableError,
)

DEFAULT_TIMEOUT = 120.0
DEFAULT_SAMPLE_RATE = TARGET_SAMPLE_RATE


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def _endpoint_url(base_url: str) -> str:
    base = base_url.strip().rstrip("/")
    if base.endswith("/audio/speech"):
        return base
    return base + "/audio/speech"


def _endpoint_id(base_url: str) -> str:
    parts = urlsplit(base_url.strip())
    host = parts.netloc or parts.path or base_url.strip()
    return host + parts.path.rstrip("/")


class HTTPTTSBackend(TTSBackend):
    """调用远端 OpenAI 兼容 TTS 服务；支持参考音频（音色克隆）。"""

    name = "http_tts"
    supports_ref_audio = True

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        sample_rate: int | None = None,
        *,
        log: Callable[[str], None] | None = None,
        opener: Callable[..., Any] | None = None,
    ):
        self.base_url = (base_url if base_url is not None else _env("HTTP_TTS_BASE_URL")).strip()
        self.model = (model if model is not None else _env("HTTP_TTS_MODEL")).strip()
        self.api_key = (api_key if api_key is not None else _env("HTTP_TTS_API_KEY")).strip()
        self.timeout = float(timeout) if timeout is not None else _env_float("HTTP_TTS_TIMEOUT", DEFAULT_TIMEOUT)
        self.sample_rate = int(sample_rate) if sample_rate is not None else int(
            _env_float("HTTP_TTS_SAMPLE_RATE", DEFAULT_SAMPLE_RATE)
        )
        self._opener = opener or urllib.request.urlopen
        self._log = log or (lambda msg: print(msg, file=sys.stderr))
        # 服务端模型名 + 端点标识一起进缓存键：换模型/换服务端都必须重合成
        if self.model and self.base_url:
            self.model_version = f"{self.model}@{_endpoint_id(self.base_url)}"
        else:
            self.model_version = "unconfigured"

    # -- 内部 ---------------------------------------------------------------

    def _require_config(self) -> None:
        if not self.base_url:
            raise TTSBackendUnavailableError(
                "http_tts 未配置服务端：请设置 HTTP_TTS_BASE_URL（如 http://127.0.0.1:8000/v1）"
            )
        if not self.model:
            raise TTSBackendUnavailableError(
                "http_tts 未配置模型名：请设置 HTTP_TTS_MODEL（如 qwen3-tts）"
            )

    @staticmethod
    def _ref_audio_data_uri(path: Path) -> str:
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise TTSError(f"参考音频不可读: {path}（{exc}）") from exc
        suffix = path.suffix.lower().lstrip(".") or "wav"
        mime = {"mp3": "mpeg", "wav": "wav", "flac": "flac", "ogg": "ogg", "m4a": "mp4"}.get(suffix, "wav")
        return f"data:audio/{mime};base64,{base64.b64encode(raw).decode('ascii')}"

    def _build_payload(
        self,
        text: str,
        voice: str,
        speed: float,
        ref_audio: str | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "input": text,
            "voice": voice,
            "response_format": "wav",
        }
        safe_speed = max(0.25, min(4.0, float(speed)))
        if abs(safe_speed - 1.0) > 1e-6:
            payload["speed"] = round(safe_speed, 3)
        if ref_audio:
            path = Path(ref_audio)
            if not path.is_file():
                # 数据问题：换端点/重试都不会好，直接失败，不要静默退回默认音色
                raise TTSError(f"参考音频不存在: {ref_audio}")
            payload["ref_audio"] = self._ref_audio_data_uri(path)
        return payload

    def _decode_response(self, body: bytes, content_type: str) -> AudioData:
        ctype = (content_type or "").lower()
        if body[:4] == b"RIFF" or "wav" in ctype:
            try:
                with wave.open(io.BytesIO(body), "rb") as wf:
                    if wf.getsampwidth() != TARGET_SAMPLE_WIDTH:
                        raise TTSError(
                            f"http_tts 返回 {wf.getsampwidth() * 8}-bit，暂只支持 16-bit PCM"
                        )
                    return AudioData(
                        wf.readframes(wf.getnframes()),
                        wf.getframerate(),
                        wf.getnchannels(),
                        wf.getsampwidth(),
                    )
            except wave.Error as exc:
                raise TTSError(f"http_tts 返回的 WAV 无法解析: {exc}") from exc
        if "pcm" in ctype or "octet-stream" in ctype:
            return AudioData(body, self.sample_rate, 1, TARGET_SAMPLE_WIDTH)
        raise TTSError(
            f"http_tts 无法识别的响应格式: Content-Type={content_type!r}，"
            f"前 16 字节={body[:16]!r}（期望 wav 或 pcm）"
        )

    # -- 接口 ---------------------------------------------------------------

    def warmup(self) -> None:
        """首句合成前校验配置，缺失即 fail-fast。"""
        self._require_config()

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
        _ = (emotion, style)  # 协议暂未使用；保留统一调用口径
        self._require_config()
        cleaned = text.strip()
        if not cleaned:
            return AudioData(b"", TARGET_SAMPLE_RATE, TARGET_CHANNELS, TARGET_SAMPLE_WIDTH)

        voice_name = (voice or "").strip()
        if not voice_name:
            raise TTSError("http_tts 需要 voice（cast.json 里的音色/说话人标识不能为空）")

        payload = self._build_payload(cleaned, voice_name, speed, ref_audio)
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            _endpoint_url(self.base_url), data=data, headers=headers, method="POST"
        )

        try:
            with self._opener(request, timeout=self.timeout) as response:
                body = response.read()
                content_type = response.headers.get("Content-Type", "")
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read()[:300].decode("utf-8", errors="replace")
            except Exception:  # noqa: BLE001 - 读取错误体本身失败时不再掩盖原始错误
                detail = ""
            raise TTSError(f"http_tts 服务端返回 HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError) as exc:
            raise TTSError(
                f"http_tts 连接失败/超时（{self.timeout:.0f}s，{_endpoint_id(self.base_url)}）: {exc}"
            ) from exc
        except OSError as exc:
            raise TTSError(f"http_tts 请求失败（{_endpoint_id(self.base_url)}）: {exc}") from exc

        if not body:
            raise TTSError("http_tts 返回空音频")
        return self._decode_response(body, content_type)


__all__ = ["HTTPTTSBackend"]
