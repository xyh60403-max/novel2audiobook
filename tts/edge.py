"""Microsoft Edge 朗读（edge-tts）后端：可选的高自然度档（A2）。

定位：**可选插件**。默认底座仍是 `sherpa_kokoro`；只有 `--backend edge` 或 cast 里
显式写 `"backend": "edge"` 时才会用到。

运行前提（缺一即 fail-fast 抛 `TTSBackendUnavailableError`）：

1. `pip install edge-tts`（离线环境按 SETUP.md：curl 轮子 + `pip install --no-index`）；
2. 一个能解 MP3 的 ffmpeg：
   - 优先系统 `ffmpeg`（PATH 里能找到）；
   - 否则用 `imageio-ffmpeg` 轮子（Step 5/B2 会装，内置 ffmpeg.exe）。
   **edge-tts 只返回 MP3 字节流**（Python 版把 outputFormat 固定成
   `audio-24khz-48kbitrate-mono-mp3`），所以没有 ffmpeg 就没法变成 16-bit PCM。

错误分类：
- edge-tts 未安装 / 找不到 ffmpeg → `TTSBackendUnavailableError`（环境问题，fail-fast）；
- 没网 / 超时 / 服务端异常 / 解码失败 → `TTSError`（可重试或换后端）。

测试不联网：通过 `module=` 注入假的 edge_tts 模块、`decoder=` 注入假的 MP3→PCM 解码器。
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from typing import Any, Callable

from tts.base import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    TARGET_SAMPLE_WIDTH,
    AudioData,
    TTSBackend,
    TTSError,
    TTSBackendUnavailableError,
)

DEFAULT_VOICE = "zh-CN-XiaoxiaoNeural"
SAMPLE_RATE = TARGET_SAMPLE_RATE


def _import_edge_tts() -> Any:
    """独立成函数，方便测试里打桩成 ImportError。"""
    import edge_tts  # type: ignore[import-not-found]

    return edge_tts


def rate_string(speed: float) -> str:
    """把倍速转成 edge-tts 的 `+10%` / `-8%` 形式（限制在 -50% ~ +100%）。"""
    pct = int(round((max(0.25, min(4.0, float(speed))) - 1.0) * 100))
    pct = max(-50, min(100, pct))
    return f"{pct:+d}%"


_PITCH_RE = re.compile(r"^[+-]\d+(?:Hz|%)$")


def _exc_text(exc: BaseException | None) -> str:
    """异常串里常是空消息（如裸 ConnectionError），补上类型名方便定位 429/断连。"""
    if exc is None:
        return "unknown"
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def normalize_pitch(pitch: str | None) -> str | None:
    """校验 edge 的 pitch 写法（`+12Hz` / `-10Hz` / `+5%`）；空值返回 None。"""
    if pitch is None:
        return None
    text = str(pitch).strip()
    if not text:
        return None
    if not _PITCH_RE.match(text):
        raise TTSError(f"pitch 格式不对：{pitch!r}（应形如 +12Hz / -10Hz / +5%）")
    return text


class EdgeTTSBackend(TTSBackend):
    """调用 edge-tts 合成 MP3，再用 ffmpeg 解码为 PCM。"""

    name = "edge"
    supports_ref_audio = False
    supports_pitch = True

    def __init__(
        self,
        voice: str | None = None,
        *,
        module: Any | None = None,
        decoder: Callable[[bytes], bytes] | None = None,
        connect_timeout: float = 10.0,
        receive_timeout: float = 60.0,
        attempts: int = 3,
        retry_backoff: float = 0.8,
        log: Callable[[str], None] | None = None,
    ):
        self.default_voice = (
            voice or (os.environ.get("EDGE_TTS_VOICE") or "").strip() or DEFAULT_VOICE
        )
        self._module = module
        self._decoder = decoder
        self._connect_timeout = float(connect_timeout)
        self._receive_timeout = float(receive_timeout)
        # 长批量时微软接口偶发 429/断连/空包：单句失败按指数退避重试，
        # 成功一句就落盘（render 侧 write_wav_atomic），重跑可断点续传。
        self._attempts = max(1, int(attempts))
        self._retry_backoff = max(0.0, float(retry_backoff))
        self._log = log or (lambda msg: print(msg, file=sys.stderr))
        self._ffmpeg_exe: str | None = None
        self._ffmpeg_checked = False

        mod = module
        if mod is None:
            try:
                mod = _import_edge_tts()
            except ImportError:
                mod = None
        version = getattr(mod, "__version__", "unknown") if mod is not None else "missing"
        self.model_version = f"edge-tts@{version}"

    # -- 环境检查 -----------------------------------------------------------

    def _resolve_module(self) -> Any:
        if self._module is not None:
            return self._module
        try:
            self._module = _import_edge_tts()
        except ImportError as exc:
            raise TTSBackendUnavailableError(
                "未安装 edge-tts（可选后端）。离线装法见 SETUP.md："
                "curl 轮子 → pip install --no-index --no-deps <edge_tts.whl>"
            ) from exc
        return self._module

    def resolve_ffmpeg(self) -> str | None:
        """PATH 里的 ffmpeg 优先，其次 imageio-ffmpeg 自带的 exe。"""
        if self._ffmpeg_checked:
            return self._ffmpeg_exe
        self._ffmpeg_checked = True
        exe = shutil.which("ffmpeg")
        if exe:
            self._ffmpeg_exe = exe
            return exe
        try:
            import imageio_ffmpeg  # type: ignore[import-not-found]

            self._ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:  # noqa: BLE001 - 没装/装坏都按「没有 ffmpeg」处理
            self._ffmpeg_exe = None
        return self._ffmpeg_exe

    def _require_runtime(self) -> Any:
        mod = self._resolve_module()
        # 注入了 decoder（测试或自定义解码器）就不需要 ffmpeg
        if self._decoder is None and self.resolve_ffmpeg() is None:
            raise TTSBackendUnavailableError(
                "edge-tts 需要 ffmpeg 解码 MP3，但 PATH 里没有 ffmpeg、也没装 imageio-ffmpeg。"
                "处理：装 imageio-ffmpeg 轮子（Step 5/B2 计划内），或把 ffmpeg.exe 放进 PATH。"
            )
        return mod

    # -- MP3 解码 -----------------------------------------------------------

    def _ffmpeg_decode(self, mp3_bytes: bytes) -> bytes:
        exe = self.resolve_ffmpeg()
        if not exe:
            raise TTSBackendUnavailableError("找不到 ffmpeg，无法把 edge-tts 的 MP3 解码成 PCM")
        cmd = [
            exe, "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE),
            "pipe:1",
        ]
        proc = subprocess.run(cmd, input=mp3_bytes, capture_output=True)
        if proc.returncode != 0 or not proc.stdout:
            tail = (proc.stderr or b"")[-300:].decode("utf-8", errors="replace")
            raise TTSError(f"ffmpeg 解码 edge-tts 音频失败（{exe}）：{tail}")
        return proc.stdout

    # -- 合成 ---------------------------------------------------------------

    def _make_communicate(
        self, mod: Any, text: str, voice: str, speed: float, pitch: str | None = None
    ) -> Any:
        rate = rate_string(speed)
        pitch = normalize_pitch(pitch)
        kwargs: dict[str, Any] = {"rate": rate}
        if pitch:
            kwargs["pitch"] = pitch
        try:
            return mod.Communicate(
                text,
                voice,
                **kwargs,
                connect_timeout=self._connect_timeout,
                receive_timeout=self._receive_timeout,
            )
        except TypeError:
            pass
        try:
            # 老版本 edge-tts 没有超时参数
            return mod.Communicate(text, voice, **kwargs)
        except TypeError:
            if pitch:
                self._log("[edge] 当前 edge-tts 版本不支持 pitch，已忽略")
            return mod.Communicate(text, voice, rate=rate)

    @staticmethod
    async def _collect_audio(communicate: Any) -> bytes:
        chunks: list[bytes] = []
        async for chunk in communicate.stream():
            if isinstance(chunk, Mapping) and chunk.get("type") == "audio":
                data = chunk.get("data")
                if isinstance(data, (bytes, bytearray)) and data:
                    chunks.append(bytes(data))
        return b"".join(chunks)

    def warmup(self) -> None:
        """首句合成前校验 edge-tts 与 ffmpeg，缺失即 fail-fast。"""
        self._require_runtime()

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
        _ = (emotion, style)  # edge-tts 不支持情感/风格参数
        if ref_audio:
            self._log("[edge] 当前后端不支持参考音频，ref_audio 已忽略")
        cleaned = text.strip()
        if not cleaned:
            return AudioData(b"", SAMPLE_RATE, TARGET_CHANNELS, TARGET_SAMPLE_WIDTH)

        mod = self._require_runtime()
        voice_name = (voice or "").strip() or self.default_voice
        mp3 = b""
        last_exc: Exception | None = None
        for attempt in range(1, self._attempts + 1):
            # 每次重试都新建 Communicate，避免复用已断开的 WebSocket
            communicate = self._make_communicate(mod, cleaned, voice_name, speed, pitch)
            try:
                mp3 = asyncio.run(self._collect_audio(communicate))
                if mp3:
                    break
                last_exc = TTSError("edge-tts 返回空音频")
            except Exception as exc:  # noqa: BLE001 - 网络/协议异常统一成可重试错误
                last_exc = exc
            if attempt < self._attempts:
                delay = self._retry_backoff * (2 ** (attempt - 1))
                self._log(
                    f"[edge] 第 {attempt}/{self._attempts} 次合成失败（voice={voice_name}）"
                    f"：{_exc_text(last_exc)}；{delay:.1f}s 后重试"
                )
                if delay > 0:
                    time.sleep(delay)
        if not mp3:
            raise TTSError(
                f"edge-tts 合成失败（voice={voice_name}，已重试 {self._attempts} 次）"
                f": {_exc_text(last_exc)}"
            )

        decoder = self._decoder or self._ffmpeg_decode
        try:
            pcm = decoder(mp3)
        except TTSError:
            raise
        except Exception as exc:  # noqa: BLE001 - 解码器异常统一成可重试错误
            raise TTSError(f"edge-tts 音频解码失败: {exc}") from exc
        if not pcm:
            raise TTSError("edge-tts 音频解码后为空")
        return AudioData(pcm, SAMPLE_RATE, TARGET_CHANNELS, TARGET_SAMPLE_WIDTH)


__all__ = ["EdgeTTSBackend", "rate_string"]
