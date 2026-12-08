#!/usr/bin/env python3
"""A2 新增后端（http_tts / edge）的单元测试：全程本地，不联网、不需要 ffmpeg。"""

from __future__ import annotations

import base64
import http.server
import io
import json
import socket
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest import mock

import tts
import tts.edge as edge_mod
from tts.edge import EdgeTTSBackend, rate_string
from tts.http_tts import HTTPTTSBackend, _endpoint_url
from tts.dashscope_tts import DashScopeTTSBackend, decode_wav
try:
    from tts.gpt_sovits import GPTSoVITSBackend
    _HAS_GPT_SOVITS = True
except ImportError:  # 公开库不含 gpt_sovits.py
    GPTSoVITSBackend = None  # type: ignore[assignment]
    _HAS_GPT_SOVITS = False
from tts.base import TTSBackendUnavailableError, TTSError


def make_wav_bytes(seconds: float = 0.2, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * int(rate * seconds))
    return buf.getvalue()


class _Server(http.server.ThreadingHTTPServer):
    requests: list[dict]
    gets: list[str]
    responder: object
    get_responder: object


def _make_handler():
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)
            self.server.requests.append(
                {
                    "path": self.path,
                    "headers": dict(self.headers),
                    "body": json.loads(raw.decode("utf-8")),
                }
            )
            status, ctype, payload = self.server.responder(self.server.requests[-1])
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            self.server.gets.append(self.path)
            status, ctype, payload = self.server.get_responder(self.path)
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):  # 静音
            pass

    return Handler


class TestHTTPTTS(unittest.TestCase):
    """OpenAI 兼容 /v1/audio/speech 后端：本地起一个假服务端验证协议。"""

    def setUp(self):
        self.server = _Server(("127.0.0.1", 0), _make_handler())
        self.server.requests = []
        self.server.gets = []
        self.server.responder = lambda req: (200, "audio/wav", make_wav_bytes(0.2))
        self.server.get_responder = lambda path: (200, "audio/wav", make_wav_bytes(0.2))
        self.thread = threading.Thread(
            target=lambda: self.server.serve_forever(poll_interval=0.02), daemon=True
        )
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)

    def _backend(self, **kw):
        params = dict(base_url=self.base, model="qwen3-tts", api_key="k-test", timeout=5)
        params.update(kw)
        return HTTPTTSBackend(**params)

    def test_wav_response_roundtrip_and_request_shape(self):
        audio = self._backend().synthesize("你好，世界。", "sid:8", speed=1.2)
        self.assertEqual(audio.sample_rate, 24000)
        self.assertEqual(audio.channels, 1)
        self.assertEqual(audio.sample_width, 2)
        self.assertEqual(len(audio.pcm_bytes), int(24000 * 0.2) * 2)

        req = self.server.requests[-1]
        self.assertEqual(req["path"], "/v1/audio/speech")
        self.assertEqual(req["body"]["model"], "qwen3-tts")
        self.assertEqual(req["body"]["input"], "你好，世界。")
        self.assertEqual(req["body"]["voice"], "sid:8")
        self.assertEqual(req["body"]["response_format"], "wav")
        self.assertAlmostEqual(req["body"]["speed"], 1.2, places=3)
        self.assertEqual(req["headers"].get("Authorization"), "Bearer k-test")

    def test_pcm_response_uses_configured_sample_rate(self):
        payload = b"\x01\x00" * 480
        self.server.responder = lambda req: (200, "audio/pcm", payload)
        audio = self._backend(sample_rate=22050).synthesize("测试", "v1", speed=1.0)
        self.assertEqual(audio.sample_rate, 22050)
        self.assertEqual(audio.pcm_bytes, payload)

    def test_ref_audio_sent_as_data_uri(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.wav"
            ref.write_bytes(make_wav_bytes(0.1))
            self._backend().synthesize("带参考音频", "v2", ref_audio=str(ref))
            body = self.server.requests[-1]["body"]
            self.assertIn("ref_audio", body)
            prefix = "data:audio/wav;base64,"
            self.assertTrue(body["ref_audio"].startswith(prefix))
            decoded = base64.b64decode(body["ref_audio"][len(prefix):])
            self.assertEqual(decoded, ref.read_bytes())

    def test_missing_ref_audio_fails_before_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "nope.wav"
            with self.assertRaises(TTSError) as ctx:
                self._backend().synthesize("x", "v1", ref_audio=str(missing))
            self.assertIn("参考音频不存在", str(ctx.exception))
            self.assertEqual(self.server.requests, [])

    def test_http_error_becomes_tts_error(self):
        self.server.responder = lambda req: (500, "text/plain", b"model not loaded")
        with self.assertRaises(TTSError) as ctx:
            self._backend().synthesize("x", "v1")
        self.assertIn("HTTP 500", str(ctx.exception))
        self.assertIn("model not loaded", str(ctx.exception))

    def test_missing_config_raises_unavailable(self):
        for backend in (
            HTTPTTSBackend(base_url="", model="m"),
            HTTPTTSBackend(base_url=self.base, model=""),
            HTTPTTSBackend(base_url="", model=""),
        ):
            with self.assertRaises(TTSBackendUnavailableError):
                backend.warmup()

    def test_unrecognized_response_raises(self):
        self.server.responder = lambda req: (200, "text/html", b"<html>oops</html>")
        with self.assertRaises(TTSError) as ctx:
            self._backend().synthesize("x", "v1")
        self.assertIn("无法识别的响应格式", str(ctx.exception))

    def test_timeout_becomes_tts_error(self):
        def boom(*_args, **_kw):
            raise socket.timeout("timed out")

        backend = HTTPTTSBackend(
            base_url=self.base, model="qwen3-tts", timeout=1.0, opener=boom
        )
        with self.assertRaises(TTSError) as ctx:
            backend.synthesize("x", "v1")
        self.assertIn("超时", str(ctx.exception))

    def test_model_version_includes_model_and_endpoint(self):
        backend = self._backend(base_url=self.base + "/", model="qwen3-tts-v2")
        self.assertIn("qwen3-tts-v2", backend.model_version)
        self.assertIn(f"127.0.0.1:{self.server.server_address[1]}", backend.model_version)

    def test_endpoint_url_variants(self):
        self.assertEqual(_endpoint_url("http://h/v1"), "http://h/v1/audio/speech")
        self.assertEqual(_endpoint_url("http://h/v1/audio/speech"), "http://h/v1/audio/speech")
        self.assertEqual(_endpoint_url("http://h/v1/"), "http://h/v1/audio/speech")

    def test_registered_in_factory_and_cli_choices(self):
        self.assertIsInstance(tts.create_backend("http_tts"), HTTPTTSBackend)
        self.assertIn("http_tts", tts.CLI_BACKEND_CHOICES)


class _FakeCommunicate:
    def __init__(self, text, voice, rate=None, connect_timeout=None, receive_timeout=None, pitch=None):
        self.text = text
        self.voice = voice
        self.rate = rate
        self.connect_timeout = connect_timeout
        self.receive_timeout = receive_timeout
        self.pitch = pitch
        type(self).last = self

    async def stream(self):
        yield {"type": "audio", "data": b"MP3PART1"}
        yield {"type": "WordBoundary", "offset": 1}
        yield {"type": "audio", "data": b"MP3PART2"}


class _FakeEdgeModule:
    __version__ = "6.1.0"
    Communicate = _FakeCommunicate


class TestEdgeTTS(unittest.TestCase):
    """edge-tts 后端：注入假模块与假解码器，不联网、不需要 ffmpeg。"""

    def _backend(self, *, decoder=None, module=None, attempts=3, retry_backoff=0.0):
        return EdgeTTSBackend(
            module=module if module is not None else _FakeEdgeModule(),
            decoder=decoder or (lambda mp3: b"\x00\x00" * 240),
            attempts=attempts,
            retry_backoff=retry_backoff,
        )

    def test_rate_string_mapping(self):
        self.assertEqual(rate_string(1.0), "+0%")
        self.assertEqual(rate_string(0.92), "-8%")
        self.assertEqual(rate_string(1.1), "+10%")
        self.assertEqual(rate_string(2.0), "+100%")
        self.assertEqual(rate_string(0.2), "-50%")

    def test_synthesize_collects_audio_and_decodes(self):
        seen: list[bytes] = []

        def decoder(mp3: bytes) -> bytes:
            seen.append(mp3)
            return b"\x00\x00" * 300

        audio = self._backend(decoder=decoder).synthesize("你好", "zh-CN-XiaoxiaoNeural", speed=0.92)
        self.assertEqual(audio.sample_rate, 24000)
        self.assertEqual(len(audio.pcm_bytes), 600)
        self.assertEqual(seen, [b"MP3PART1MP3PART2"])

        call = _FakeCommunicate.last
        self.assertEqual(call.text, "你好")
        self.assertEqual(call.voice, "zh-CN-XiaoxiaoNeural")
        self.assertEqual(call.rate, "-8%")
        self.assertEqual(call.connect_timeout, 10.0)
        self.assertEqual(call.receive_timeout, 60.0)

    def test_pitch_passed_to_edge_communicate(self):
        self._backend().synthesize("你好", "v", speed=1.0, pitch="+12Hz")
        self.assertEqual(_FakeCommunicate.last.pitch, "+12Hz")

    def test_invalid_pitch_raises_tts_error(self):
        with self.assertRaises(TTSError) as ctx:
            self._backend().synthesize("你好", "v", pitch="12Hz")
        self.assertIn("pitch 格式", str(ctx.exception))

    def test_empty_audio_raises(self):
        class EmptyCommunicate:
            def __init__(self, *a, **kw):
                pass

            async def stream(self):
                yield {"type": "WordBoundary", "offset": 0}

        class EmptyModule:
            __version__ = "x"
            Communicate = EmptyCommunicate

        with self.assertRaises(TTSError):
            self._backend(module=EmptyModule()).synthesize("x", "v")

    def test_transient_network_failure_is_retried(self):
        """429/断连这类瞬时失败要退避重试：前两次抛错、第三次成功。"""

        class FlakyCommunicate:
            attempts = 0

            def __init__(self, *args, **kwargs):
                type(self).attempts += 1
                self._n = type(self).attempts

            async def stream(self):
                if self._n < 3:
                    raise ConnectionError("模拟 429/断连")
                yield {"type": "audio", "data": b"MP3"}

        class FlakyModule:
            __version__ = "x"
            Communicate = FlakyCommunicate

        logs: list[str] = []
        backend = EdgeTTSBackend(
            module=FlakyModule(),
            decoder=lambda mp3: b"\x00\x00" * 120,
            retry_backoff=0.0,
            log=logs.append,
        )
        audio = backend.synthesize("你好", "zh-CN-XiaoxiaoNeural")
        self.assertEqual(len(audio.pcm_bytes), 240)
        self.assertEqual(FlakyCommunicate.attempts, 3)
        self.assertTrue(any("重试" in line for line in logs))

    def test_retries_exhausted_raises_tts_error(self):
        class DeadCommunicate:
            attempts = 0

            def __init__(self, *args, **kwargs):
                type(self).attempts += 1

            async def stream(self):
                raise TimeoutError("模拟超时")
                yield  # pragma: no cover - 仅为让函数成为异步生成器

        class DeadModule:
            __version__ = "x"
            Communicate = DeadCommunicate

        backend = EdgeTTSBackend(
            module=DeadModule(), decoder=lambda mp3: b"\x00", retry_backoff=0.0
        )
        with self.assertRaises(TTSError) as ctx:
            backend.synthesize("x", "v")
        self.assertIn("已重试 3 次", str(ctx.exception))
        self.assertEqual(DeadCommunicate.attempts, 3)

    def test_missing_edge_tts_raises_unavailable(self):
        with mock.patch.object(edge_mod, "_import_edge_tts", side_effect=ImportError("no module")):
            backend = EdgeTTSBackend()
            self.assertEqual(backend.model_version, "edge-tts@missing")
            with self.assertRaises(TTSBackendUnavailableError) as ctx:
                backend.warmup()
        self.assertIn("edge-tts", str(ctx.exception))

    def test_missing_ffmpeg_raises_unavailable(self):
        with mock.patch.object(EdgeTTSBackend, "resolve_ffmpeg", return_value=None):
            backend = EdgeTTSBackend(module=_FakeEdgeModule())  # 不注入 decoder
            with self.assertRaises(TTSBackendUnavailableError) as ctx:
                backend.warmup()
        self.assertIn("ffmpeg", str(ctx.exception))

    def test_decoder_failure_becomes_tts_error(self):
        def bad_decoder(_mp3: bytes) -> bytes:
            raise ValueError("bad mp3")

        with self.assertRaises(TTSError) as ctx:
            self._backend(decoder=bad_decoder).synthesize("x", "v")
        self.assertIn("解码失败", str(ctx.exception))

    def test_ref_audio_is_ignored_with_warning(self):
        logs: list[str] = []
        backend = EdgeTTSBackend(
            module=_FakeEdgeModule(),
            decoder=lambda m: b"\x00\x00" * 10,
            log=logs.append,
        )
        backend.synthesize("x", "v", ref_audio="voices/a.wav")
        self.assertTrue(any("ref_audio" in line for line in logs))

    def test_registered_in_factory_and_cli_choices(self):
        self.assertIsInstance(tts.create_backend("edge"), EdgeTTSBackend)
        self.assertIn("edge", tts.CLI_BACKEND_CHOICES)
        # 默认 CLI 选项里不应出现已停用的 kokoro
        self.assertNotIn("kokoro", tts.CLI_BACKEND_CHOICES)


class TestDashScopeTTS(unittest.TestCase):
    """阿里云百炼两步 HTTP 协议（POST 拿 URL → GET 下载 WAV）：本地假服务端，不联网。"""

    def setUp(self):
        self.server = _Server(("127.0.0.1", 0), _make_handler())
        self.server.requests = []
        self.server.gets = []
        self.server.get_responder = lambda path: (200, "audio/wav", make_wav_bytes(0.2))
        port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{port}"
        self.wav_url = f"{self.base}/audio/out.wav"
        self.server.responder = lambda req: (
            200,
            "application/json",
            json.dumps({"output": {"audio": {"url": self.wav_url}}}).encode("utf-8"),
        )
        self.thread = threading.Thread(
            target=lambda: self.server.serve_forever(poll_interval=0.02), daemon=True
        )
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)

    def _backend(self, **kw):
        params = dict(
            api_key="sk-test",
            workspace_id="",
            endpoint=self.base + "/tts",
            model="qwen-audio-3.1-tts-flash",
            timeout=5,
            attempts=3,
            retry_backoff=0,
        )
        params.update(kw)
        return DashScopeTTSBackend(**params)

    def test_two_step_roundtrip_and_request_shape(self):
        audio = self._backend().synthesize(
            "你好，世界。", "longanhuan_v3.1", speed=1.2, pitch="1.05"
        )
        self.assertEqual(audio.sample_rate, 24000)
        self.assertEqual(audio.channels, 1)
        self.assertEqual(audio.sample_width, 2)
        self.assertEqual(len(audio.pcm_bytes), int(24000 * 0.2) * 2)

        req = self.server.requests[-1]
        self.assertEqual(req["path"], "/tts")
        self.assertEqual(req["body"]["model"], "qwen-audio-3.1-tts-flash")
        inp = req["body"]["input"]
        self.assertEqual(inp["text"], "你好，世界。")
        self.assertEqual(inp["voice"], "longanhuan_v3.1")
        self.assertEqual(inp["format"], "wav")
        self.assertEqual(inp["sample_rate"], 24000)
        self.assertAlmostEqual(inp["rate"], 1.2, places=3)
        self.assertAlmostEqual(inp["pitch"], 1.05, places=3)
        self.assertEqual(req["headers"].get("Authorization"), "Bearer sk-test")
        self.assertEqual(self.server.gets, ["/audio/out.wav"])

    def test_speed_is_clamped_to_api_range(self):
        self._backend().synthesize("a", "v", speed=3.0)
        self.assertAlmostEqual(self.server.requests[-1]["body"]["input"]["rate"], 2.0, places=3)
        self._backend().synthesize("b", "v", speed=0.1)
        self.assertAlmostEqual(self.server.requests[-1]["body"]["input"]["rate"], 0.5, places=3)

    def test_pitch_formats_and_warnings(self):
        logs: list[str] = []
        backend = self._backend(log=logs.append)

        backend.synthesize("a", "v", pitch="+10%")
        self.assertAlmostEqual(self.server.requests[-1]["body"]["input"]["pitch"], 1.1, places=3)

        backend.synthesize("b", "v", pitch="+20Hz")
        self.assertAlmostEqual(self.server.requests[-1]["body"]["input"]["pitch"], 1.1, places=3)
        self.assertTrue(any("近似换算" in line for line in logs))

        backend.synthesize("c", "v", pitch="0.92")
        self.assertAlmostEqual(self.server.requests[-1]["body"]["input"]["pitch"], 0.92, places=3)

        backend.synthesize("d", "v", pitch="loud")
        self.assertNotIn("pitch", self.server.requests[-1]["body"]["input"])
        self.assertTrue(any("已忽略" in line for line in logs))

    def test_style_becomes_instruction(self):
        self._backend().synthesize("x", "v", style="冷淡、毒舌，语气干脆")
        self.assertEqual(
            self.server.requests[-1]["body"]["input"]["instruction"], "冷淡、毒舌，语气干脆"
        )
        self._backend().synthesize("y", "v")
        self.assertNotIn("instruction", self.server.requests[-1]["body"]["input"])

    def test_missing_api_key_fail_fast(self):
        backend = DashScopeTTSBackend(api_key="", endpoint=self.base + "/tts")
        with self.assertRaises(TTSBackendUnavailableError) as ctx:
            backend.warmup()
        self.assertIn("DASHSCOPE_API_KEY", str(ctx.exception))

    def test_missing_workspace_without_url_fail_fast(self):
        backend = DashScopeTTSBackend(api_key="sk-x", workspace_id="", endpoint="")
        with self.assertRaises(TTSBackendUnavailableError) as ctx:
            backend.warmup()
        self.assertIn("DASHSCOPE_WORKSPACE_ID", str(ctx.exception))

    def test_default_endpoint_uses_workspace(self):
        backend = DashScopeTTSBackend(
            api_key="sk-x", workspace_id="llm-demo123", endpoint=""
        )
        self.assertEqual(
            backend.endpoint,
            "https://llm-demo123.cn-beijing.maas.aliyuncs.com"
            "/api/v1/services/audio/tts/SpeechSynthesizer",
        )

    def test_401_is_not_retried(self):
        self.server.responder = lambda req: (401, "application/json", b'{"message":"invalid key"}')
        with self.assertRaises(TTSBackendUnavailableError) as ctx:
            self._backend().synthesize("x", "v")
        self.assertIn("鉴权失败", str(ctx.exception))
        self.assertEqual(len(self.server.requests), 1)

    def test_500_is_retried_then_raises(self):
        self.server.responder = lambda req: (500, "text/plain", b"boom")
        with self.assertRaises(TTSError) as ctx:
            self._backend().synthesize("x", "v")
        self.assertIn("已重试 3 次", str(ctx.exception))
        self.assertEqual(len(self.server.requests), 3)

    def test_429_then_success(self):
        state = {"n": 0}
        ok = json.dumps({"output": {"audio": {"url": self.wav_url}}}).encode("utf-8")

        def responder(req):
            state["n"] += 1
            if state["n"] < 3:
                return (429, "text/plain", b"slow down")
            return (200, "application/json", ok)

        self.server.responder = responder
        audio = self._backend().synthesize("x", "v")
        self.assertEqual(state["n"], 3)
        self.assertEqual(len(audio.pcm_bytes), int(24000 * 0.2) * 2)

    def test_400_is_not_retried(self):
        self.server.responder = lambda req: (400, "application/json", b'{"code":"InvalidParameter"}')
        with self.assertRaises(TTSError) as ctx:
            self._backend().synthesize("x", "v")
        self.assertIn("HTTP 400", str(ctx.exception))
        self.assertEqual(len(self.server.requests), 1)

    def test_timeout_is_retried(self):
        calls = {"n": 0}

        def opener(*args, **kwargs):
            calls["n"] += 1
            raise socket.timeout("timed out")

        backend = self._backend(opener=opener, attempts=2)
        with self.assertRaises(TTSError) as ctx:
            backend.synthesize("x", "v")
        self.assertIn("已重试 2 次", str(ctx.exception))
        self.assertEqual(calls["n"], 2)

    def test_download_5xx_is_retried(self):
        state = {"n": 0}

        def getter(path):
            state["n"] += 1
            if state["n"] == 1:
                return (500, "text/plain", b"storage hiccup")
            return (200, "audio/wav", make_wav_bytes(0.1))

        self.server.get_responder = getter
        audio = self._backend().synthesize("x", "v")
        self.assertEqual(state["n"], 2)
        self.assertEqual(len(audio.pcm_bytes), int(24000 * 0.1) * 2)

    def test_response_missing_url_raises(self):
        self.server.responder = lambda req: (200, "application/json", b'{"output": {}}')
        with self.assertRaises(TTSError) as ctx:
            self._backend().synthesize("x", "v")
        self.assertIn("output.audio.url", str(ctx.exception))
        self.assertEqual(self.server.gets, [])

    def test_wav_is_resampled_to_24k(self):
        self.server.get_responder = lambda path: (200, "audio/wav", make_wav_bytes(0.2, rate=16000))
        audio = self._backend().synthesize("x", "v")
        self.assertEqual(audio.sample_rate, 24000)
        # 0.2s @16k → 0.2s @24k
        self.assertEqual(len(audio.pcm_bytes), int(24000 * 0.2) * 2)

    def test_model_version_tracks_model_switch(self):
        a = self._backend(model="qwen-audio-3.1-tts-flash").model_version
        b = self._backend(model="qwen-audio-3.1-tts-plus").model_version
        c = self._backend(model="cosyvoice-v2").model_version
        self.assertTrue(a.startswith("dashscope-"))
        self.assertEqual(len({a, b, c}), 3)

    def test_empty_text_makes_no_request(self):
        audio = self._backend().synthesize("   ", "v")
        self.assertEqual(audio.pcm_bytes, b"")
        self.assertEqual(self.server.requests, [])

    def test_non_riff_body_raises(self):
        with self.assertRaises(TTSError) as ctx:
            decode_wav(b"<html>expired</html>")
        self.assertIn("不是 WAV", str(ctx.exception))

    def test_registered_in_factory_and_cli_choices(self):
        self.assertIsInstance(tts.create_backend("dashscope"), DashScopeTTSBackend)
        self.assertIn("dashscope", tts.CLI_BACKEND_CHOICES)


@unittest.skipUnless(_HAS_GPT_SOVITS, "gpt_sovits 未包含在当前发行版")
class TestGPTSoVITS(unittest.TestCase):
    """GPT-SoVITS 原生 /tts：本地假服务端验证协议、sidecar、前缀映射与重试。"""

    def setUp(self):
        self.server = _Server(("127.0.0.1", 0), _make_handler())
        self.server.requests = []
        self.server.gets = []
        self.server.responder = lambda req: (200, "audio/wav", make_wav_bytes(0.2, rate=32000))
        self.server.get_responder = lambda path: (200, "audio/wav", make_wav_bytes(0.2, rate=32000))
        self.thread = threading.Thread(
            target=lambda: self.server.serve_forever(poll_interval=0.02), daemon=True
        )
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ref = Path(self.tmp.name) / "rem.wav"
        self.ref.write_bytes(make_wav_bytes(0.5, rate=32000))
        self.txt = self.ref.with_suffix(".txt")
        self.txt.write_text("如果从这里开始的话", encoding="utf-8")

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)

    def _backend(self, **kw):
        params = dict(
            base_url=self.base,
            remote_ref_prefix="/root/GPT-SoVITS/ref_audio",
            retry_backoff=0.0,
            timeout=5,
        )
        params.update(kw)
        return GPTSoVITSBackend(**params)

    def test_request_shape_and_remote_prefix(self):
        audio = self._backend().synthesize("你好。", "rem", ref_audio=str(self.ref))
        self.assertEqual(audio.sample_rate, 32000)
        self.assertEqual(audio.channels, 1)
        body = self.server.requests[-1]["body"]
        self.assertEqual(self.server.requests[-1]["path"], "/tts")
        self.assertEqual(body["text"], "你好。")
        self.assertEqual(body["text_lang"], "zh")
        self.assertEqual(body["prompt_lang"], "zh")
        self.assertEqual(body["prompt_text"], "如果从这里开始的话")
        self.assertEqual(body["ref_audio_path"], "/root/GPT-SoVITS/ref_audio/rem.wav")
        self.assertFalse(body["streaming_mode"])
        self.assertEqual(body["media_type"], "wav")
        self.assertNotIn("speed_factor", body)

    def test_without_remote_prefix_uses_local_path(self):
        self._backend(remote_ref_prefix="").synthesize("你好。", "rem", ref_audio=str(self.ref))
        body = self.server.requests[-1]["body"]
        self.assertEqual(body["ref_audio_path"], str(self.ref))

    def test_speed_factor_only_when_not_one(self):
        self._backend().synthesize("你好。", "rem", speed=1.2, ref_audio=str(self.ref))
        self.assertAlmostEqual(self.server.requests[-1]["body"]["speed_factor"], 1.2, places=3)

    def test_missing_sidecar_makes_no_request(self):
        self.txt.unlink()
        with self.assertRaises(TTSError) as ctx:
            self._backend().synthesize("你好。", "rem", ref_audio=str(self.ref))
        self.assertIn("缺少参考音频转写", str(ctx.exception))
        self.assertEqual(self.server.requests, [])

    def test_empty_sidecar_makes_no_request(self):
        self.txt.write_text("   ", encoding="utf-8")
        with self.assertRaises(TTSError) as ctx:
            self._backend().synthesize("你好。", "rem", ref_audio=str(self.ref))
        self.assertIn("为空", str(ctx.exception))
        self.assertEqual(self.server.requests, [])

    def test_missing_base_url_fails_fast(self):
        backend = GPTSoVITSBackend(base_url="")
        with self.assertRaises(TTSBackendUnavailableError):
            backend.synthesize("你好。", "rem", ref_audio=str(self.ref))

    def test_500_retries_then_raises(self):
        self.server.responder = lambda req: (500, "text/plain", b"server down")
        with self.assertRaises(TTSError):
            self._backend(retries=2).synthesize("你好。", "rem", ref_audio=str(self.ref))
        self.assertEqual(len(self.server.requests), 3)

    def test_400_is_not_retried(self):
        self.server.responder = lambda req: (400, "text/plain", b"bad request")
        with self.assertRaises(TTSError):
            self._backend(retries=2).synthesize("你好。", "rem", ref_audio=str(self.ref))
        self.assertEqual(len(self.server.requests), 1)

    def test_non_wav_content_type_raises(self):
        self.server.responder = lambda req: (200, "text/html", b"<html>bad</html>")
        with self.assertRaises(TTSError) as ctx:
            self._backend().synthesize("你好。", "rem", ref_audio=str(self.ref))
        self.assertIn("非 WAV", str(ctx.exception))

    def test_timeout_is_retried(self):
        calls = {"n": 0}

        def opener(*args, **kwargs):
            calls["n"] += 1
            raise TimeoutError("timed out")

        with self.assertRaises(TTSError):
            self._backend(opener=opener, retries=2).synthesize(
                "你好。", "rem", ref_audio=str(self.ref)
            )
        self.assertEqual(calls["n"], 3)

    def test_factory_and_cli_choices(self):
        backend = tts.create_backend("gpt_sovits", base_url=self.base)
        self.assertIsInstance(backend, GPTSoVITSBackend)
        self.assertIn("gpt_sovits", tts.CLI_BACKEND_CHOICES)

    def test_model_version_tracks_endpoint(self):
        self.assertTrue(self._backend().model_version.startswith("gpt_sovits@"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
