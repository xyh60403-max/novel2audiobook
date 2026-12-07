# novel2audiobook

> 中文小说 → 多角色有声书的本地工具。纯 Python + 标准库优先，零显卡可跑。

**免费开源，禁止商业倒卖。** 如果你是在付费渠道买到这份代码，请立即申请退款。
官方仓库：`https://github.com/xyh60403-max/novel2audiobook`（发布前替换为真实地址）

## 这是什么

三阶段流水线：

1. **切分** `script.py`：章节 → `script.jsonl`（旁白/对话/独白，保留人工修订）
2. **归属** `attribute.py`：LLM 判断每句说话人；支持 3 轮 A/B、证据闸门、二审
3. **渲染** `render.py`：按 cast 逐角色合成、自动 RMS 对齐、气口/留白、`.m4b` 封装

语音后端（A-core 抽象，可单章混用）：

| 后端 | 说明 |
| :--- | :--- |
| `sherpa_kokoro` | 纯离线兜底，103 说话人，零网络零 Key |
| `edge` | 微软 Edge 免费在线，需外网；MP3 由内置 ffmpeg 解码 |
| `dashscope` | 阿里云百炼 Qwen-Audio-TTS，`style` 指令控制，24kHz WAV |
| `http_tts` | OpenAI 兼容 `/v1/audio/speech`，可接本地 GPT-SoVITS 等 |

## 快速开始（Windows）

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-index --no-deps _wheels\*.whl  # 离线轮子
.\.venv\Scripts\python.exe tools\run_tests.py                                 # 350 项
```

```powershell
# 1) 切分
.\.venv\Scripts\python.exe script.py book\chapter.txt -o out\ch01.jsonl --chapter ch01

# 2) 归属（默认关思考；极难群戏可加 --thinking）
.\.venv\Scripts\python.exe attribute.py out\ch01.jsonl -o out\ch01_ds.jsonl `
    --cast cast\example.json --narration-hint --build-aliases `
    --aliases out\ch01.aliases.json

# 3) 渲染 + 封装
.\.venv\Scripts\python.exe render.py out\ch01_ds.jsonl -o out\ch01.wav `
    --backend edge --cast cast\example.json --cache-dir cache\edge
.\.venv\Scripts\python.exe tools\make_m4b.py out\ch01.wav -o out\ch01.m4b --title "ch01"
```

Web UI（单文件，默认只绑本机）：

```powershell
.\.venv\Scripts\python.exe tools\webui.py
# 打开 http://127.0.0.1:8765
```

## 成本参考

- `dashscope` flash 混合（仅核心女角走云端，其余 edge）：**约 0.5 元/卷 TTS**
- LLM 归属：默认关思考后 output token 降 80–90%，约 **30–50 元/37 卷**
- 免费额度：百炼 flash 100 万 token（够 60+ 卷混合）

## 版权与免责

- 本仓库**不包含任何版权书籍正文**；请使用你合法拥有的文本。
- 示例 `demo/alice_1min.wav` 使用公版《Alice's Adventures in Wonderland》片段。
- 生成音频的商用权利与素材授权由使用者自行负责。

## 许可

[PolyForm Noncommercial License 1.0.0](LICENSE)：仅限非商业用途。
禁止二次倒卖、付费墙转售或商业打包；个人听书、研究、教学免费。

## 赞助

纯自愿赞助，与书源、功能、更新无关；不赞助也完整可用。

## 致谢

- `huashuo` 及所有早期测试、听审与反馈的朋友
- 阿里云百炼 Qwen-Audio-TTS、Microsoft Edge TTS、sherpa-onnx、Kokoro
