"""阿里云百炼（DashScope）非实时语音合成后端（A3，零显卡云端音色）。

定位：**可选插件**。默认底座仍是 `sherpa_kokoro`；只有 `--backend dashscope` 或 cast 里
显式写 `"backend": "dashscope"` 时才用到。

零外部依赖：HTTP 用标准库 `urllib`，WAV 用标准库 `wave` 解析，全程不经 ffmpeg。

环境变量（`DASHSCOPE_API_KEY` 与端点二选一必填）：

    DASHSCOPE_API_KEY       必填；请求头 `Authorization: Bearer <KEY>`
    DASHSCOPE_WORKSPACE_ID  必填（除非给了 DASHSCOPE_TTS_URL）；业务空间 ID，
                            拼成 `https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/
                            api/v1/services/audio/tts/SpeechSynthesizer`
    DASHSCOPE_TTS_URL       可选；覆盖完整端点（自建代理 / 换地域）
    DASHSCOPE_TTS_MODEL     可选；默认 `qwen-audio-3.1-tts-flash`
    DASHSCOPE_TTS_TIMEOUT   可选；单次 HTTP 超时秒数（默认 60）

协议（两步，非流式）：

    1) POST {endpoint}
       {"model": ..., "input": {"text": ..., "voice": ..., "format": "wav",
        "sample_rate": 24000, "rate": 1.0, "pitch": 1.0}}
       → {"output": {"audio": {"url": "https://.../tts-xxx.wav", ...}}}
    2) GET 该 URL → WAV 字节 → 解析为 24kHz / 16-bit / 单声道 PCM

`pitch` 是百炼的倍率（0.5–2.0）：cast 里写 `1.08` 这类数字透传；写 edge 风格的
`+12Hz` / `+10%` 时按「200Hz 基频」近似换算并告警（`+12Hz ≈ 1.06`），无法识别则忽略。

错误分类：
- 缺 Key / 缺 WorkspaceId 且没给 URL → `TTSBackendUnavailableError`（fail-fast）；
- 401/403 → `TTSBackendUnavailableError`（认证问题，不重试）；
- 429/5xx/超时/断连 → 指数退避重试 3 次，仍失败抛 `TTSError`；
- 其他 4xx / 响应缺 URL / WAV 解析失败 → `TTSError`（重试也没用）。

测试不联网：注入本地 `http.server` 做真实 HTTP 往返（见 test_tts_backends.py）。
"""

from __future__ import annotations

import io
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.request
import wave
from array import array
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

DEFAULT_ENDPOINT_TEMPLATE = (
    "https://{workspace_id}.cn-beijing.maas.aliyuncs.com"
    "/api/v1/services/audio/tts/SpeechSynthesizer"
)
DEFAULT_MODEL = "qwen-audio-3.1-tts-flash"
DEFAULT_TIMEOUT = 60.0
DEFAULT_ATTEMPTS = 3
DEFAULT_RETRY_BACKOFF = 0.8

# 语音合成服务端返回的合法采样率（我们只请求 24000，其他值做重采样兜底）
_MIN_RATE = 8000
_MAX_RATE = 48000

_PITCH_HZ_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)\s*Hz$", re.IGNORECASE)
_PITCH_PCT_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)\s*%$")
# cast 里的 ±Hz 本来是给 edge-tts 的，百炼只收倍率；以 200Hz 基频近似换算。
_PITCH_HZ_BASE = 200.0


class _RetryableError(Exception):
    """内部用：429 / 5xx / 超时 / 断连等可安全重试的失败。"""


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def _exc_text(exc: BaseException | None) -> str:
    """异常串常是空消息（裸 ConnectionError），补类型名方便定位。"""
    if exc is None:
        return "unknown"
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def pitch_ratio(
    pitch: str | float | None, log: Callable[[str], None] | None = None
) -> float | None:
    """把 cast 的 pitch 归一成百炼的倍率（0.5–2.0）。

    - 数字 / 数字字符串：当作倍率透传；
    - `+10%` / `-8%`：按百分比换算；
    - `+12Hz` / `-10Hz`：按 200Hz 基频近似换算（并告警，因为不是精确等价）；
    - 其他：告警后忽略。
    """
    if pitch is None:
        return None
    text = str(pitch).strip()
    if not text:
        return None
    warn = log or (lambda msg: print(msg, file=sys.stderr))

    value: float | None = None
    try:
        value = float(text)
    except ValueError:
        m = _PITCH_PCT_RE.match(text)
        if m:
            value = 1.0 + float(m.group(1)) / 100.0
        else:
            m = _PITCH_HZ_RE.match(text)
            if m:
                hz = float(m.group(1))
                value = 1.0 + hz / _PITCH_HZ_BASE
                warn(
                    f"[dashscope] pitch={text!r} 是 edge-tts 的 Hz 写法，"
                    f"已按 {_PITCH_HZ_BASE:.0f}Hz 基频近似换算为 {value:.3f}；"
                    "如需精确控制请在 cast 里直接写倍率（0.5–2.0）"
                )
            else:
                warn(f"[dashscope] 不认识的 pitch={text!r}，已忽略（应为倍率 / ±% / ±Hz）")
                return None

    clamped = _clamp(value, 0.5, 2.0)
    if abs(clamped - value) > 1e-9:
        warn(f"[dashscope] pitch={text!r} 超出 [0.5, 2.0]，已夹到 {clamped:.3f}")
    return round(clamped, 3)


def _normalize_pcm(pcm: bytes, rate: int, channels: int, width: int) -> AudioData:
    """把 WAV 的 PCM 归一成 24kHz / 16-bit / 单声道。"""
    if width != 2:
        raise TTSError(f"dashscope 返回 {width * 8}-bit PCM，暂只支持 16-bit")
    if channels not in (1, 2):
        raise TTSError(f"dashscope 返回 {channels} 声道，暂只支持 1/2 声道")
    if not _MIN_RATE <= int(rate) <= _MAX_RATE:
        raise TTSError(f"dashscope 返回不支持的采样率 {rate}Hz")

    samples = array("h")
    samples.frombytes(pcm)
    if sys.byteorder == "big":
        samples.byteswap()

    if channels == 2:
        samples = array(
            "h",
            ((samples[i] + samples[i + 1]) // 2 for i in range(0, len(samples) - 1, 2)),
        )

    if not samples:
        raise TTSError("dashscope 返回的 WAV 没有音频帧")

    if int(rate) != TARGET_SAMPLE_RATE:
        src_n = len(samples)
        out_n = max(1, round(src_n * TARGET_SAMPLE_RATE / int(rate)))
        step = int(rate) / TARGET_SAMPLE_RATE
        out = array("h")
        for i in range(out_n):
            pos = i * step
            i0 = int(pos)
            if i0 >= src_n - 1:
                out.append(samples[-1])
                continue
            frac = pos - i0
            mixed = samples[i0] * (1.0 - frac) + samples[i0 + 1] * frac
            out.append(max(-32768, min(32767, int(round(mixed)))))
        samples = out

    if sys.byteorder == "big":
        samples.byteswap()
    return AudioData(
        samples.tobytes(), TARGET_SAMPLE_RATE, TARGET_CHANNELS, TARGET_SAMPLE_WIDTH
    )


def decode_wav(body: bytes) -> AudioData:
    """解析百炼下载到的 WAV 字节；非 RIFF / 解析失败抛 `TTSError`。"""
    if body[:4] != b"RIFF":
        raise TTSError(
            f"dashscope 下载到的不是 WAV（前 16 字节={body[:16]!r}，"
            "检查 format/sample_rate 参数或下载 URL 是否过期）"
        )
    try:
        with wave.open(io.BytesIO(body), "rb") as wf:
            if wf.getcomptype() != "NONE":
                raise TTSError(f"dashscope 返回压缩 WAV（{wf.getcomptype()}），不支持")
            rate = wf.getframerate()
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
    except TTSError:
        raise
    except (wave.Error, EOFError) as exc:
        raise TTSError(f"dashscope 返回的 WAV 无法解析: {exc}") from exc
    return _normalize_pcm(frames, rate, channels, width)


class DashScopeTTSBackend(TTSBackend):
    """调用阿里云百炼非实时语音合成 HTTP API（Qwen-Audio-TTS / CosyVoice）。"""

    name = "dashscope"
    supports_ref_audio = False
    supports_pitch = True

    def __init__(
        self,
        api_key: str | None = None,
        workspace_id: str | None = None,
        endpoint: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        *,
        attempts: int = DEFAULT_ATTEMPTS,
        retry_backoff: float = DEFAULT_RETRY_BACKOFF,
        log: Callable[[str], None] | None = None,
        opener: Callable[..., Any] | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ):
        self.api_key = (api_key if api_key is not None else _env("DASHSCOPE_API_KEY")).strip()
        workspace = workspace_id if workspace_id is not None else _env("DASHSCOPE_WORKSPACE_ID")
        self.workspace_id = workspace.strip()
        override = endpoint if endpoint is not None else _env("DASHSCOPE_TTS_URL")
        self._endpoint_override = override.strip()
        model_name = model if model is not None else _env("DASHSCOPE_TTS_MODEL")
        self.model = (model_name or "").strip() or DEFAULT_MODEL
        self.timeout = (
            float(timeout) if timeout is not None else _env_float("DASHSCOPE_TTS_TIMEOUT", DEFAULT_TIMEOUT)
        )
        self._attempts = max(1, int(attempts))
        self._retry_backoff = max(0.0, float(retry_backoff))
        self._log = log or (lambda msg: print(msg, file=sys.stderr))
        self._opener = opener or urllib.request.urlopen
        self._sleeper = sleeper
        # 换模型（flash→plus、Qwen→CosyVoice）必须让缓存失效
        self.model_version = f"dashscope-{self.model}"
        # 用量累计：给成本摸底用（设置 DASHSCOPE_USAGE_LOG=1 时逐次打到 stderr）
        self.usage_input = 0
        self.usage_output = 0
        self.usage_calls = 0

    # -- 配置 ---------------------------------------------------------------

    @property
    def endpoint(self) -> str:
        if self._endpoint_override:
            return self._endpoint_override
        if not self.workspace_id:
            raise TTSBackendUnavailableError(
                "dashscope 未配置业务空间：请设置 DASHSCOPE_WORKSPACE_ID（百炼控制台 "
                "「业务空间管理」里复制），或用 DASHSCOPE_TTS_URL 直接给完整端点"
            )
        return DEFAULT_ENDPOINT_TEMPLATE.format(workspace_id=self.workspace_id)

    def _require_config(self) -> None:
        if not self.api_key:
            raise TTSBackendUnavailableError(
                "dashscope 未配置 API Key：请设置 DASHSCOPE_API_KEY（百炼控制台 API-KEY 管理里创建）"
            )
        _ = self.endpoint  # 没给 URL 时校验 WorkspaceId

    def warmup(self) -> None:
        """首句合成前校验 Key/端点，缺失即 fail-fast。"""
        self._require_config()

    # -- HTTP ---------------------------------------------------------------

    @staticmethod
    def _read_error_body(exc: urllib.error.HTTPError) -> str:
        try:
            return exc.read()[:300].decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001 - 读错误体失败时不掩盖原始 HTTP 错误
            return ""

    def _post_once(self, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        request = urllib.request.Request(self.endpoint, data=data, headers=headers, method="POST")
        try:
            with self._opener(request, timeout=self.timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            detail = self._read_error_body(exc)
            if exc.code in (401, 403):
                raise TTSBackendUnavailableError(
                    f"dashscope 鉴权失败（HTTP {exc.code}）：检查 DASHSCOPE_API_KEY 是否属于该业务空间"
                    f" / 是否已开通百炼。服务端返回：{detail}"
                ) from exc
            if exc.code == 429 or exc.code >= 500:
                raise _RetryableError(f"HTTP {exc.code}: {detail}") from exc
            raise TTSError(f"dashscope 请求被拒（HTTP {exc.code}）：{detail}") from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as exc:
            raise _RetryableError(_exc_text(exc)) from exc
        except OSError as exc:
            raise _RetryableError(_exc_text(exc)) from exc

        if not body:
            raise _RetryableError("服务端返回空响应")
        try:
            decoded = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TTSError(f"dashscope 返回的不是 JSON（前 200 字节={body[:200]!r}）") from exc
        if not isinstance(decoded, dict):
            raise TTSError(f"dashscope 返回的 JSON 顶层不是对象：{body[:200]!r}")
        usage = decoded.get("usage")
        if isinstance(usage, dict):
            try:
                self.usage_input += int(usage.get("input_tokens") or 0)
                self.usage_output += int(usage.get("output_tokens") or 0)
            except (TypeError, ValueError):
                pass
        self.usage_calls += 1
        if os.environ.get("DASHSCOPE_USAGE_LOG"):
            self._log(
                f"[dashscope][usage] calls={self.usage_calls} "
                f"in={self.usage_input} out={self.usage_output}"
            )
        return decoded

    def usage_snapshot(self) -> dict[str, int]:
        """累计用量（input/output tokens 与请求次数）。"""
        return {
            "calls": self.usage_calls,
            "input_tokens": self.usage_input,
            "output_tokens": self.usage_output,
        }

    def _post(self, payload: dict[str, Any], voice: str) -> dict[str, Any]:
        last: BaseException | None = None
        for attempt in range(1, self._attempts + 1):
            try:
                return self._post_once(payload)
            except _RetryableError as exc:
                last = exc
                if attempt < self._attempts:
                    delay = self._retry_backoff * (2 ** (attempt - 1))
                    self._log(
                        f"[dashscope] 第 {attempt}/{self._attempts} 次请求失败"
                        f"（voice={voice}）：{_exc_text(exc)}；{delay:.1f}s 后重试"
                    )
                    if delay > 0:
                        self._sleeper(delay)
        raise TTSError(
            f"dashscope 合成请求失败（voice={voice}，已重试 {self._attempts} 次）"
            f": {_exc_text(last)}"
        )

    def _download_once(self, url: str) -> bytes:
        try:
            with self._opener(url, timeout=self.timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            detail = self._read_error_body(exc)
            if exc.code == 429 or exc.code >= 500:
                raise _RetryableError(f"HTTP {exc.code}: {detail}") from exc
            raise TTSError(
                f"dashscope 音频下载失败（HTTP {exc.code}）：{detail}（URL 可能已过期，有效期 24h）"
            ) from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as exc:
            raise _RetryableError(_exc_text(exc)) from exc
        except OSError as exc:
            raise _RetryableError(_exc_text(exc)) from exc
        if not body:
            raise _RetryableError("下载到空音频")
        return body

    def _download(self, url: str) -> bytes:
        last: BaseException | None = None
        for attempt in range(1, self._attempts + 1):
            try:
                return self._download_once(url)
            except _RetryableError as exc:
                last = exc
                if attempt < self._attempts:
                    delay = self._retry_backoff * (2 ** (attempt - 1))
                    self._log(
                        f"[dashscope] 第 {attempt}/{self._attempts} 次音频下载失败"
                        f"：{_exc_text(exc)}；{delay:.1f}s 后重试"
                    )
                    if delay > 0:
                        self._sleeper(delay)
        raise TTSError(
            f"dashscope 音频下载失败（已重试 {self._attempts} 次）: {_exc_text(last)}"
        )

    # -- 协议 ---------------------------------------------------------------

    def _build_payload(
        self,
        text: str,
        voice: str,
        speed: float,
        pitch: str | float | None,
        instruction: str | None = None,
    ) -> dict[str, Any]:
        safe_speed = _clamp(speed, 0.5, 2.0)
        input_obj: dict[str, Any] = {
            "text": text,
            "voice": voice,
            "format": "wav",
            "sample_rate": TARGET_SAMPLE_RATE,
            "rate": round(safe_speed, 3),
        }
        ratio = pitch_ratio(pitch, self._log)
        if ratio is not None:
            input_obj["pitch"] = ratio
        if instruction:
            # 百炼的指令控制：情绪/语气/角色/方言，例如「冷淡、毒舌，语气干脆」
            input_obj["instruction"] = instruction
        return {"model": self.model, "input": input_obj}

    @staticmethod
    def _extract_url(result: dict[str, Any]) -> str:
        try:
            url = result["output"]["audio"]["url"]
        except (KeyError, TypeError) as exc:
            snippet = json.dumps(result, ensure_ascii=False)[:300]
            raise TTSError(f"dashscope 响应缺少 output.audio.url：{snippet}") from exc
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise TTSError(f"dashscope 返回的音频 URL 不合法：{url!r}")
        return url

    # -- 接口 ---------------------------------------------------------------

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
        self._require_config()
        if ref_audio:
            self._log("[dashscope] 当前后端不支持参考音频，ref_audio 已忽略")
        cleaned = text.strip()
        if not cleaned:
            return AudioData(b"", TARGET_SAMPLE_RATE, TARGET_CHANNELS, TARGET_SAMPLE_WIDTH)

        voice_name = (voice or "").strip()
        if not voice_name:
            raise TTSError("dashscope 需要 voice（cast.json 里的音色 ID 不能为空）")

        # cast 的 style 优先；没有就用 script.jsonl 记录的 emotion
        instruction = (style or "").strip() or (emotion or "").strip() or None
        payload = self._build_payload(cleaned, voice_name, speed, pitch, instruction)
        result = self._post(payload, voice_name)
        url = self._extract_url(result)
        body = self._download(url)
        return decode_wav(body)


__all__ = ["DashScopeTTSBackend", "decode_wav", "pitch_ratio"]
