"""novel2audiobook 单文件 Web UI（stdlib http.server + 单页 HTML）。

边界（v1.0）：
- 默认只绑定 127.0.0.1；局域网需显式 --host 0.0.0.0。
- 只调用现有 script.py / attribute.py / render.py / make_m4b.py，不改核心三阶段。
- Key 只存在内存，不进日志、不落盘、不通过接口回显。
- 免费开源；页眉固定官方仓库与“付费购买请退款”提示。

用法：
    .\\.venv\\Scripts\\python.exe tools\\webui.py
    # http://127.0.0.1:8765
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import threading
import time
import uuid
import wave
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tts import create_backend  # noqa: E402

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
PROJECT_URL = os.environ.get("N2A_PROJECT_URL", "https://github.com/xyh60403-max/novel2audiobook")
BANNER = (
    f"novel2audiobook · 完全免费开源 · 官方仓库 {PROJECT_URL} · "
    "如果你是通过付费渠道购买的，请立即申请退款"
)

STATE: dict[str, Any] = {
    "backend": "edge",
    "cast": "cast/example.json",
    "chapter": "",
    "deep_thinking": False,
    "keys": {},  # 仅内存：deepseek / dashscope_key / dashscope_ws
}
RUNS: dict[str, dict[str, Any]] = {}
LOCK = threading.Lock()


def safe_path(rel: str) -> Path:
    """只允许项目目录内的相对路径；拦截 ../ 与绝对路径。"""
    text = (rel or "").strip().replace("\\", "/")
    if not text or text.startswith("/") or ".." in text.split("/"):
        raise ValueError("非法路径")
    path = (ROOT / text).resolve()
    if path != ROOT and ROOT not in path.parents:
        raise ValueError("路径越界")
    return path


def public_config() -> dict[str, Any]:
    keys = STATE.get("keys") or {}
    return {
        "backend": STATE["backend"],
        "cast": STATE["cast"],
        "chapter": STATE["chapter"],
        "deep_thinking": STATE["deep_thinking"],
        "has_deepseek": bool(keys.get("deepseek")),
        "has_dashscope": bool(keys.get("dashscope_key") and keys.get("dashscope_ws")),
        "project_url": PROJECT_URL,
        "banner": BANNER,
    }


def _env_for_run() -> dict[str, str]:
    env = os.environ.copy()
    keys = STATE.get("keys") or {}
    if keys.get("deepseek"):
        env["OPENAI_API_KEY"] = keys["deepseek"]
    env.setdefault("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
    env.setdefault("OPENAI_MODEL", "deepseek-flash")
    if keys.get("dashscope_key"):
        env["DASHSCOPE_API_KEY"] = keys["dashscope_key"]
    if keys.get("dashscope_ws"):
        env["DASHSCOPE_WORKSPACE_ID"] = keys["dashscope_ws"]
    return env


def _run_pipeline(run_id: str, chapter: str, backend: str, cast: str, deep: bool) -> None:
    run = RUNS[run_id]
    log_path = Path(run["log"])
    work = ROOT / "out" / "webui_work"
    work.mkdir(parents=True, exist_ok=True)
    stem = Path(chapter).stem
    env = _env_for_run()
    py = sys.executable

    def step(name: str, args: list[str]) -> None:
        run["step"] = name
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n$ {name}: {' '.join(args)}\n")
            log.flush()
            proc = subprocess.Popen(
                args, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                log.write(line)
            proc.wait()
            if proc.returncode != 0:
                raise RuntimeError(f"{name} 失败，退出码 {proc.returncode}")

    try:
        src = safe_path(chapter)
        if src.suffix.lower() == ".epub":
            txt = work / f"{stem}.txt"
            step("epub2txt", [py, "tools/epub2txt.py", str(src), str(txt)])
            src = txt
        jsonl = work / f"{stem}.jsonl"
        ds = work / f"{stem}_ds.jsonl"
        wav = work / f"{stem}.wav"
        m4b = ROOT / "out" / f"{stem}.m4b"
        aliases = work / f"{stem}.aliases.json"
        step("script", [py, "script.py", str(src), "-o", str(jsonl), "--chapter", stem])
        attr = [
            py, "attribute.py", str(jsonl), "-o", str(ds), "--cast", cast,
            "--narration-hint", "--build-aliases", "--aliases", str(aliases),
        ]
        attr.append("--thinking" if deep else "--no-thinking")
        step("attribute", attr)
        step(
            "render",
            [py, "render.py", str(ds), "-o", str(wav), "--backend", backend,
             "--cast", cast, "--cache-dir", "cache/webui"],
        )
        step(
            "m4b",
            [py, "tools/make_m4b.py", str(wav), "-o", str(m4b), "--title", stem],
        )
        run["status"] = "done"
        run["output"] = str(m4b.relative_to(ROOT))
    except Exception as exc:  # noqa: BLE001
        run["status"] = "error"
        run["error"] = str(exc)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n[ERROR] {exc}\n")


PAGE = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>novel2audiobook</title>
<style>
body{font-family:system-ui,-apple-system,"Microsoft YaHei",sans-serif;margin:0;background:#111;color:#eee}
header{background:#1b1b1b;border-bottom:1px solid #333;padding:10px 16px}
header b{color:#7ee787}
main{max-width:1100px;margin:16px auto;padding:0 16px}
nav button{margin-right:6px;background:#222;color:#ddd;border:1px solid #444;padding:6px 12px;border-radius:6px;cursor:pointer}
nav button.on{background:#2d6cdf;border-color:#2d6cdf}
section{display:none;background:#191919;border:1px solid #333;border-radius:8px;padding:14px;margin-top:12px}
section.on{display:block}
label{display:block;margin:8px 0 4px;color:#aaa;font-size:13px}
input,select,textarea{width:100%;box-sizing:border-box;background:#0f0f0f;color:#eee;border:1px solid #444;border-radius:5px;padding:7px}
table{width:100%;border-collapse:collapse;font-size:13px;margin-top:8px}
th,td{border-bottom:1px solid #333;padding:4px;text-align:left}
td input{padding:3px}
button.act{background:#2d6cdf;color:#fff;border:0;border-radius:5px;padding:7px 12px;cursor:pointer;margin-top:8px}
pre{background:#0b0b0b;border:1px solid #333;padding:10px;height:260px;overflow:auto;font-size:12px}
.hint{color:#888;font-size:12px}
</style></head><body>
<header><b>novel2audiobook</b> · 完全免费开源 ·
<a href="__URL__" target="_blank" style="color:#7ee787">官方仓库</a> ·
<span style="color:#ffb86b">如通过付费渠道购买，请立即申请退款</span></header>
<main>
<nav><button data-tab="cfg" class="on">配置</button><button data-tab="cast">Cast 编辑</button><button data-tab="run">运行</button></nav>

<section id="cfg" class="on">
  <label>章节文件（.txt / .epub，相对项目目录）</label><input id="chapter" placeholder="book/ch01.txt">
  <label>默认后端</label><select id="backend"><option>edge</option><option>sherpa_kokoro</option><option>dashscope</option><option>http_tts</option></select>
  <label>Cast 路径</label><input id="cast" placeholder="cast/example.json">
  <label>DeepSeek Key（仅内存，不落盘）</label><input id="deepseek" type="password" placeholder="sk-...">
  <label>百炼 Key / Workspace（仅内存）</label><input id="dashscope_key" type="password" placeholder="sk-ws-...">
  <input id="dashscope_ws" placeholder="ws-...">
  <label><input type="checkbox" id="deep" style="width:auto"> 深度思考模式（更慢更贵，专治超难群戏）</label>
  <button class="act" onclick="saveCfg()">保存配置</button>
  <p class="hint" id="cfgmsg"></p>
</section>

<section id="cast">
  <label>Cast JSON 路径</label><input id="castpath" placeholder="cast/example.json">
  <button class="act" onclick="loadCast()">加载</button>
  <button class="act" onclick="saveCast()">保存</button>
  <p class="hint" id="castmsg"></p>
  <table><thead><tr><th>角色</th><th>voice</th><th>speed</th><th>style</th><th>voice_presentation</th><th>aliases（逗号）</th><th>试听</th></tr></thead>
  <tbody id="castbody"></tbody></table>
  <audio id="player" controls style="width:100%;margin-top:10px"></audio>
</section>

<section id="run">
  <label>章节文件</label><input id="runchapter" placeholder="book/ch01.txt">
  <label>后端</label><select id="runbackend"><option>edge</option><option>sherpa_kokoro</option><option>dashscope</option><option>http_tts</option></select>
  <label><input type="checkbox" id="rundeep" style="width:auto"> 深度思考模式</label>
  <button class="act" onclick="runPipeline()">一键运行</button>
  <p class="hint" id="runmsg"></p>
  <pre id="log"></pre>
</section>
</main>
<script>
let CAST=null, CASTPATH="cast/arc2_hybrid.json", TIMER=null;
document.querySelectorAll("nav button").forEach(b=>b.onclick=()=>{
  document.querySelectorAll("nav button").forEach(x=>x.classList.remove("on"));
  document.querySelectorAll("section").forEach(x=>x.classList.remove("on"));
  b.classList.add("on"); document.getElementById(b.dataset.tab).classList.add("on");
  if(b.dataset.tab==="cast"){document.getElementById("castpath").value=CASTPATH;loadCast();}
});
async function j(url,opt){const r=await fetch(url,opt);return await r.json();}
async function init(){const c=await j("/api/config");
  chapter.value=c.chapter||""; backend.value=c.backend; cast.value=c.cast;
  document.getElementById("deep").checked=!!c.deep_thinking;
  document.getElementById("castpath").value=CASTPATH=c.cast;
  document.getElementById("castpath").onchange=()=>{CASTPATH=document.getElementById("castpath").value};
  document.getElementById("cfgmsg").textContent=(c.has_deepseek?"DeepSeek Key 已设置｜":"")+(c.has_dashscope?"百炼 Key 已设置":"");
}
async function saveCfg(){const body={chapter:chapter.value,backend:backend.value,cast:cast.value,
  deep_thinking:document.getElementById("deep").checked,
  keys:{}};
  if(document.getElementById("deepseek").value) body.keys.deepseek=document.getElementById("deepseek").value;
  if(document.getElementById("dashscope_key").value) body.keys.dashscope_key=document.getElementById("dashscope_key").value;
  if(document.getElementById("dashscope_ws").value) body.keys.dashscope_ws=document.getElementById("dashscope_ws").value;
  const r=await j("/api/config",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  document.getElementById("cfgmsg").textContent=r.ok?"已保存（Key 只在内存）":"保存失败";
  CASTPATH=cast.value; document.getElementById("castpath").value=CASTPATH;
}
async function loadCast(){try{const r=await j("/api/cast?path="+encodeURIComponent(CASTPATH));
  CAST=r.data; const tb=document.getElementById("castbody"); tb.innerHTML="";
  for(const [name,m] of Object.entries(CAST.characters||{})){
    const tr=document.createElement("tr");
    tr.innerHTML=`<td>${name}</td>
      <td><input value="${m.voice||""}" data-k="voice"></td>
      <td><input value="${m.speed??1}" data-k="speed" style="width:60px"></td>
      <td><input value="${m.style||""}" data-k="style"></td>
      <td><input value="${m.voice_presentation||""}" data-k="voice_presentation" style="width:80px"></td>
      <td><input value="${(m.aliases||[]).join(",")}" data-k="aliases"></td>
      <td><button onclick="preview('${name}')">3s</button></td>`;
    tr.dataset.name=name; tb.appendChild(tr);
  }
  document.getElementById("castmsg").textContent="已加载 "+Object.keys(CAST.characters||{}).length+" 个角色";
}catch(e){document.getElementById("castmsg").textContent="加载失败："+e}}
function collectCast(){const out={...CAST,characters:{}};
  document.querySelectorAll("#castbody tr").forEach(tr=>{
    const name=tr.dataset.name, m={...CAST.characters[name]};
    tr.querySelectorAll("input").forEach(inp=>{const k=inp.dataset.k;
      if(k==="aliases") m.aliases=inp.value.split(",").map(s=>s.trim()).filter(Boolean);
      else if(k==="speed") m.speed=parseFloat(inp.value)||1;
      else m[k]=inp.value;});
    out.characters[name]=m;});
  return out;}
async function saveCast(){const r=await j("/api/cast",{method:"POST",headers:{"Content-Type":"application/json"},
  body:JSON.stringify({path:CASTPATH,data:collectCast()})});
  document.getElementById("castmsg").textContent=r.ok?"已保存":"保存失败："+(r.error||"");}
async function preview(name){const m=CAST.characters[name];
  const r=await fetch("/api/preview",{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({voice:m.voice,backend:m.backend||backend.value,style:m.style,speed:m.speed,text:"你好，我是"+name+"。"})});
  if(!r.ok){document.getElementById("castmsg").textContent="试听失败";return;}
  const b=await r.blob(); player.src=URL.createObjectURL(b); player.play();}
async function runPipeline(){const body={chapter:document.getElementById("runchapter").value||chapter.value,
  backend:document.getElementById("runbackend").value,deep_thinking:document.getElementById("rundeep").checked};
  const r=await j("/api/run",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  if(!r.ok){document.getElementById("runmsg").textContent="启动失败";return;}
  document.getElementById("runmsg").textContent="运行中 "+r.id;
  if(TIMER)clearInterval(TIMER);
  TIMER=setInterval(async()=>{const s=await j("/api/run?id="+r.id);
    document.getElementById("log").textContent=s.log||"";
    if(s.status!=="running"){document.getElementById("runmsg").textContent=s.status+(s.output?" → "+s.output:"")+(s.error?"："+s.error:"");clearInterval(TIMER);}
  },1500);}
init();
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "novel2audiobook-webui/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:  # 不打印 query（可能含路径，但不含 Key）
        sys.stderr.write("[webui] " + (fmt % args) + "\n")

    def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, data: Any) -> None:
        self._send(code, json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        data = json.loads(raw.decode("utf-8") or "{}")
        return data if isinstance(data, dict) else {}

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/":
            html = PAGE.replace("__URL__", PROJECT_URL).encode("utf-8")
            self._send(200, html, "text/html; charset=utf-8")
            return
        if path == "/api/config":
            self._json(200, public_config())
            return
        if path == "/api/files":
            qs = parse_qs(parsed.query)
            try:
                base = safe_path(qs.get("dir", ["book"])[0])
                files = sorted(
                    str(p.relative_to(ROOT)).replace("\\", "/")
                    for p in base.rglob("*")
                    if p.suffix.lower() in (".txt", ".epub") and p.is_file()
                )[:500]
                self._json(200, {"files": files})
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
            return
        if path == "/api/cast":
            qs = parse_qs(parsed.query)
            try:
                target = safe_path(qs.get("path", [STATE["cast"]])[0])
                self._json(200, {"ok": True, "data": json.loads(target.read_text(encoding="utf-8-sig"))})
            except (ValueError, OSError, json.JSONDecodeError) as exc:
                self._json(400, {"ok": False, "error": str(exc)})
            return
        if path == "/api/run":
            qs = parse_qs(parsed.query)
            rid = (qs.get("id") or [""])[0]
            run = RUNS.get(rid)
            if not run:
                self._json(404, {"error": "not found"})
                return
            log = ""
            try:
                log = Path(run["log"]).read_text(encoding="utf-8", errors="replace")[-12000:]
            except OSError:
                pass
            self._json(200, {**run, "log": log})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            body = self._read_json()
        except (ValueError, json.JSONDecodeError) as exc:
            self._json(400, {"ok": False, "error": f"bad json: {exc}"})
            return
        if path == "/api/config":
            with LOCK:
                for key in ("backend", "cast", "chapter"):
                    if isinstance(body.get(key), str):
                        STATE[key] = body[key].strip()
                if "deep_thinking" in body:
                    STATE["deep_thinking"] = bool(body["deep_thinking"])
                keys = body.get("keys") if isinstance(body.get("keys"), dict) else {}
                for key in ("deepseek", "dashscope_key", "dashscope_ws"):
                    if isinstance(keys.get(key), str) and keys[key]:
                        STATE["keys"][key] = keys[key]
            self._json(200, {"ok": True})
            return
        if path == "/api/cast":
            try:
                target = safe_path(str(body.get("path") or STATE["cast"]))
                data = body.get("data")
                if not isinstance(data, dict) or not isinstance(data.get("characters"), dict):
                    raise ValueError("cast 结构不对：需要 characters 对象")
                tmp = target.with_suffix(target.suffix + ".tmp")
                tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                tmp.replace(target)
                self._json(200, {"ok": True})
            except (ValueError, OSError) as exc:
                self._json(400, {"ok": False, "error": str(exc)})
            return
        if path == "/api/preview":
            try:
                text = str(body.get("text") or "你好。")[:60]
                backend_name = str(body.get("backend") or STATE["backend"])
                env = _env_for_run()
                old = {k: os.environ.get(k) for k in ("OPENAI_API_KEY", "DASHSCOPE_API_KEY", "DASHSCOPE_WORKSPACE_ID")}
                os.environ.update({k: v for k, v in env.items() if k in old and v})
                try:
                    backend = create_backend(backend_name)
                    audio = backend.synthesize(
                        text, str(body.get("voice") or ""), speed=float(body.get("speed") or 1.0),
                        style=(str(body.get("style") or "") or None),
                    )
                finally:
                    for k, v in old.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    wf.setnchannels(audio.channels)
                    wf.setsampwidth(audio.sample_width)
                    wf.setframerate(audio.sample_rate)
                    wf.writeframes(audio.pcm_bytes)
                self._send(200, buf.getvalue(), "audio/wav")
            except Exception as exc:  # noqa: BLE001
                self._json(400, {"ok": False, "error": str(exc)})
            return
        if path == "/api/run":
            chapter = str(body.get("chapter") or STATE["chapter"] or "").strip()
            if not chapter:
                self._json(400, {"ok": False, "error": "缺少章节文件"})
                return
            with LOCK:
                rid = uuid.uuid4().hex[:10]
                log_path = ROOT / "out" / "webui_runs" / f"{rid}.log"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                RUNS[rid] = {"id": rid, "status": "running", "step": "queued", "log": str(log_path)}
            threading.Thread(
                target=_run_pipeline,
                args=(rid, chapter, str(body.get("backend") or STATE["backend"]),
                      str(body.get("cast") or STATE["cast"]), bool(body.get("deep_thinking"))),
                daemon=True,
            ).start()
            self._json(200, {"ok": True, "id": rid})
            return
        self._json(404, {"error": "not found"})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="novel2audiobook 单文件 Web UI")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"[警告] 绑定 {args.host} 会暴露到局域网；Key 仅内存但仍请谨慎。", file=sys.stderr)
    print(BANNER)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"[webui] {url}  （Ctrl+C 退出）")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
