"""tools/webui.py 的安全与烟雾测试。"""
from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import webui  # noqa: E402


class TestWebUI(unittest.TestCase):
    def setUp(self):
        self._keys = dict(webui.STATE.get("keys") or {})
        webui.STATE["keys"] = {}

    def tearDown(self):
        webui.STATE["keys"] = self._keys

    def test_default_binds_localhost(self):
        self.assertEqual(webui.DEFAULT_HOST, "127.0.0.1")

    def test_safe_path_rejects_traversal(self):
        for bad in ("../secret.txt", "C:/Windows/win.ini", "/etc/passwd", ""):
            with self.assertRaises(ValueError):
                webui.safe_path(bad)
        self.assertTrue(str(webui.safe_path("cast/arc2_edge.json")).endswith("arc2_edge.json"))

    def test_public_config_never_contains_plain_keys(self):
        webui.STATE["keys"] = {"deepseek": "sk-secret", "dashscope_key": "sk-ws-x", "dashscope_ws": "ws-y"}
        text = json.dumps(webui.public_config(), ensure_ascii=False)
        self.assertNotIn("sk-secret", text)
        self.assertNotIn("sk-ws-x", text)
        self.assertTrue(webui.public_config()["has_deepseek"])

    def test_http_smoke_and_banner(self):
        webui.Handler.log_message = lambda *a, **k: None
        server = ThreadingHTTPServer(("127.0.0.1", 0), webui.Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            cfg = json.loads(urllib.request.urlopen(base + "/api/config", timeout=5).read())
            self.assertIn("project_url", cfg)
            html = urllib.request.urlopen(base + "/", timeout=5).read().decode("utf-8")
            self.assertIn("申请退款", html)
            self.assertIn("官方仓库", html)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

    def test_cast_api_blocks_traversal(self):
        webui.Handler.log_message = lambda *a, **k: None
        server = ThreadingHTTPServer(("127.0.0.1", 0), webui.Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(base + "/api/cast?path=../x", timeout=5)
            self.assertEqual(ctx.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
