# novel2audiobook

> 中文小说 → 多角色有声书的本地工具。纯 Python + 标准库优先，零显卡可跑。

**免费开源，禁止商业倒卖。** 如果你是在付费渠道买到这份代码，请立即申请退款。
官方仓库：`https://github.com/xyh60403-max/novel2audiobook`

## 先听 1 分钟

[▶ demo/alice_1min.wav](demo/alice_1min.wav)

公版《Alice's Adventures in Wonderland》片段，用来听多角色切换、旁白/对话音色和停顿；**不含版权小说正文**。

## 这是什么

三阶段流水线：

1. **切分** `script.py`：章节 → `script.jsonl`（旁白/对话/独白，保留人工修订）
2. **归属** `attribute.py`：LLM 判断每句说话人；证据闸门 + `confirmed/corrected` 防覆盖
3. **渲染** `render.py`：按 cast 逐角色合成、RMS 对齐、气口/留白、`.m4b` 封装

语音后端（A-core 抽象，可单章混用）：

| 后端 | 说明 |
| :--- | :--- |
| `sherpa_kokoro` | 纯离线兜底，103 说话人，零网络零 Key |
| `edge` | 微软 Edge 免费在线，需外网；MP3 由内置 ffmpeg 解码 |
| `dashscope` | 阿里云百炼 Qwen-Audio-TTS，`style` 指令控制，24kHz WAV |
| `http_tts` | OpenAI 兼容 `/v1/audio/speech`，可自行对接本地推理服务 |

## 特色

- **本地优先**：不依赖显卡、不强制云端；默认底座可完全离线。
- **多角色**：cast 配置音色/语速/音高/风格；同一角色可配别名、状态变体。
- **听审闭环**：`lint_script.py` 只读告警 + `quality_gate.py` 覆盖率门禁 + 人工 `corrected` 补丁。
- **可复现**：内容寻址缓存；同一句/同一音色/同一参数命中缓存，改词只失效受影响句。
- **局部重跑**：按 `.timeline.json` 的 unit 只重渲一句/一个单元，非破坏性、自动顺移后续时间轴。
- **可脚本化**：三阶段全是非交互 CLI，`batch_run.py` 可批量跑并输出 `.done` 与仪表盘。

## 优点

- 成本低：混合 TTS 约 0.5 元/卷，LLM 归属约 1 元/章，37 卷约 110 元。
- 换书只换 `cast/*.json` 与专名表，不改内核。
- 失败可回退：`confirmed/corrected` 行不会被自动覆盖；改动前可备份/回滚。
- 自带预检：`check_cast.py` 抓音色/后端/别名炸弹，`check_ref_audio.py` 抓参考干声缺失。

## 缺点与主动妥协

- **不是 100% 自动**：仍需 10 分钟级人工抽听；85% 覆盖率是底线，不是“全对”。
- **不建逐卷人工真值**：37 卷不为每卷做全量人工标注，靠抽听 + lint + 门禁控制风险。
- **不做 CI / Web 真 API E2E**：本项目是本地生产工具，不是云服务；CI 与端到端自动化被主动冻结。
- **音色受免费档限制**：`edge` 只有少量普通话音色，多女角需混合 `dashscope`。
- **长文本成本仍在 LLM**：TTS 很便宜，归属 token 是大头；超长群戏章需要更多抽听。

## 明确边界（Non-Goals）

- **只做**：标准标点的现代白话、译制体中文小说（日轻、现代科幻/推理等）。
- **不做**：古文、意识流、无引号网文；不做全品类盲目兼容。
- **不是一键傻瓜软件**：需要配置 cast、跑三阶段、做听审；Web UI 只是薄封装。
- **不做商业授权**：PolyForm Noncommercial；禁止倒卖、付费墙转售或商业打包。
- **不做实时/流式**：面向整章/整卷离线生产，不追求低延迟。

## 工程护栏

- `lint_script.py`：6 条只读规则（同人连说、呼语自指、未登场配角、长对话簇、邻近线索降级、自报家门），只告警不改文件。
- `quality_gate.py`：85% 覆盖率门禁；`<20` 句对话走 `SMALL_SAMPLE` 人工核对；`>30` 句降级走 `FORCE_LISTEN` 强制抽听。
- `batch_run.py`：每章 `attribute` 后自动跑 lint + 门禁，`.done` 记录告警/门禁，`_summary.md` 汇总。
- 内容寻址缓存：改词只失效受影响句；`script.jsonl` 核心字段契约冻结。
- `confirmed/corrected` 防覆盖：人工修订不会被自动归属覆盖。
- `check_cast.py` / `check_ref_audio.py`：渲染前抓配置炸弹。

## 适用范围与定位

- **定位**：通用纯逻辑引擎 + 可插拔的专书配置包；TTS/克隆是可替换执行层，核心是上游剧本解析、角色调度与听审闭环。
- **专书模块**：`cast/*.json`、别名、声线呈现与 `corrected` 补丁按书配置；当前《Re:Zero》是首个重度示范模块，换书只换配置、不改内核。
- **发音替换**：`pronunciation.json` 可在送 TTS 前做固定替换（如台版用词→普通话用词），**不修改 `script.jsonl` 原文**。

## 快速开始（Windows）

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools\run_tests.py                                 # 418 项（本地与公开 main）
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
- LLM 归属：默认关思考后 output token 降 80–90%，约 **1 元/章、110 元/37 卷**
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
