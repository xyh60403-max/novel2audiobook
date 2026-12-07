#!/usr/bin/env python3
"""novel2audiobook · Stage 2: LLM 上下文补标 (v3.0)

读取 script.jsonl，把 speaker 为 "unknown" 的对话、以及 type 为 "unknown"
的记录，连同上下文一起送给 OpenAI 兼容接口，补标说话人并顺手修正
dialogue / inner 的类型。

硬约束：

  1. 配置只来自环境变量：OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL。
     代码里不写死任何模型名，也不内置任何默认 key。
  2. 要求模型输出结构化 JSON；解析失败则整批放弃，原记录保持不变。
  3. 模型不确定时必须返回 "unknown"；本脚本也不会把代词当成角色名。
  4. 单批 API 失败不覆盖原记录；连续失败达到阈值即停止，已处理批次照常保存。
  5. 严格跳过 review_status 为 "confirmed" / "corrected" 的记录，永不改写。
  6. 只改 type / speaker / speaker_conf / emotion / source，
     其余字段（id / text / span / review_status）原样保留。

零外部依赖，HTTP 用 urllib。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from script import compute_stats, is_manual, load_jsonl, save_jsonl

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_TIMEOUT = 60.0
DEFAULT_WINDOW_BEFORE = 12
DEFAULT_WINDOW_AFTER = 4
DEFAULT_WINDOW = 6  # 已弃用：对称窗口，仅保留向后兼容
DEFAULT_BATCH = 10
DEFAULT_MAX_GAP = 3
DEFAULT_MAX_CONSECUTIVE_FAILURES = 3
# 2026-12-03 定案：分层默认 = 全局 0.5 + pronoun 0.6（实测 ch03 85% 零错判、ch01q1 89%）。
# 需要保守档时显式传 --min-conf 0.7 --min-conf-pronoun 0.7。
DEFAULT_MIN_CONF = 0.5
DEFAULT_MIN_CONF_PRONOUN = 0.6
# C2：traits 动态过滤的触发阈值。<= 该值（小 cast）全量注入，零成本、零误杀。
TRAITS_FILTER_THRESHOLD = 15

ALLOWED_TYPES = {"narration", "dialogue", "inner", "unknown"}

# ---- 证据闸门（v4.0）----
# 模型自报的 speaker_conf 没有区分度（实测只有 0.85/0.90/0.95 三档），
# 改用「可校验的证据类型」：规则能验证的证据才算数，验不过就降级 unknown。
PROMPT_VERSION = "v4.0-evidence"
EVIDENCE_LEVELS = ("label", "vocative", "action", "pronoun", "none")
EVIDENCE_ALIASES = {
    "": "none", "unknown": "none", "无": "none", "没有": "none",
    "直接": "label", "标签": "label", "说话标签": "label",
    "称谓": "vocative", "称呼": "vocative", "对话称谓": "vocative",
    "动作": "action", "旁白": "action", "描写": "action",
    "代词": "pronoun", "指代": "pronoun",
}
EVIDENCE_GATE_MODES = ("off", "warn", "enforce")

_SPEECH_VERBS = (
    "说道|问道|答道|回答|反问|追问|补充|低语|嘟囔|呢喃|嘀咕|开口|插嘴|嚷道|喊道|吼道|叫道"
    "|说|道|问|答|喊|叫|吼|嚷|笑"
)

# 区分「模型没给判断」与「模型明确说不知道」用的哨兵
_MISSING = object()
UNKNOWN_TOKENS = {"", "unknown", "none", "null", "未知", "不确定", "?", "？", "-", "n/a"}
PRONOUN_SPEAKERS = {
    "我", "你", "您", "他", "她", "它", "咱们", "我们", "你们", "他们", "她们",
    "自己", "本人", "人家", "别人", "旁人", "有人", "众人", "大家", "大伙",
    "所有人", "没人", "无人", "谁", "对方", "来人", "那人", "此人", "这人",
}

SYSTEM_PROMPT = (
    "你是一名中文小说的对话归属标注器。你的唯一任务：判断给定句子的类型与说话人。\n"
    "规则：\n"
    "1. 只输出 JSON 对象，不要解释、不要 Markdown 代码块、不要前后缀文字。\n"
    "2. 无法可靠判断时，type 或 speaker 必须填 \"unknown\"。禁止猜测。\n"
    "3. speaker 必须是具体角色名，不能是代词（他/她/我/对方/众人 等）。\n"
    "4. 人物开口说出的话用 \"dialogue\"；人物心里想的内容用 \"inner\"；"
    "叙述与描写用 \"narration\"。\n"
    "5. 只标注我列出的 id，不得新增、遗漏或改写 id。\n"
    "6. 若【已知角色】中已有同一人的全称或简称，必须统一输出同一个规范名，避免角色名分裂。\n"
    "7. 允许用于判定说话人的可靠证据包括：直接说话标签（「XX说」）、对话称谓，"
    "以及紧邻的动作/代词锚点（如「他看了一眼表」且当前场景内同性别角色唯一）。\n"
    "8. 禁止纯轮次交替脑补：若某句是孤立引号、前后无动作/称谓/代词指向，"
    "仅凭「上一句是 A、这句该轮到 B」推测的，一律输出 \"unknown\"。\n"
    "9. 每条记录必须给出 evidence 字段，取值只能是下面五种之一：\n"
    "   - label：句外/句内有明确的说话标签，如「昴说」「帕克问道」「『……』他说」；\n"
    "   - vocative：本句里出现对听话人的称呼，据此反推说话人（如「雷姆，你……」是拉姆在说）；\n"
    "   - action：紧邻的旁白描写了这个角色的动作/神态，靠它定位（如「少女点头」后紧跟引号）；\n"
    "   - pronoun：只能靠「他/她」或轮次推断，没有名字锚点；\n"
    "   - none：没有任何可用证据。\n"
    "10. evidence 为 \"none\" 时 speaker 必须是 \"unknown\"；label/vocative/action 三种证据"
    "会被程序按原文核对，编不出来就会被退回 unknown。\n"
    "11. 拿不准就写 \"pronoun\" 或 \"none\"，不要为了显得确定而拔高证据等级。\n"
)


class ConfigError(RuntimeError):
    """配置缺失或非法。"""


class LLMError(RuntimeError):
    """接口调用或响应解析失败。"""


# -----------------------------
# 配置
# -----------------------------

@dataclass
class LLMConfig:
    base_url: str
    api_key: str
    model: str
    timeout: float = DEFAULT_TIMEOUT
    temperature: float = 0.0
    # 网络抖动护栏：超时/连接错误/429/5xx 自动退避重试（复核与归属共用）
    attempts: int = 3
    retry_backoff: float = 1.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "LLMConfig":
        env = os.environ if env is None else env
        model = (env.get("OPENAI_MODEL") or "").strip()
        api_key = (env.get("OPENAI_API_KEY") or "").strip()
        base_url = (env.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")

        if not model:
            raise ConfigError(
                "缺少环境变量 OPENAI_MODEL（例如 deepseek-chat / gpt-4o-mini / qwen-plus）"
            )
        if not api_key:
            raise ConfigError("缺少环境变量 OPENAI_API_KEY")

        extra: dict[str, Any] = {}
        attempts = (env.get("OPENAI_RETRY_ATTEMPTS") or "").strip()
        if attempts.isdigit():
            extra["attempts"] = max(1, int(attempts))
        backoff = (env.get("OPENAI_RETRY_BACKOFF") or "").strip()
        if backoff:
            try:
                extra["retry_backoff"] = max(0.0, float(backoff))
            except ValueError:
                pass

        return cls(base_url=base_url, api_key=api_key, model=model, **extra)


# -----------------------------
# HTTP 客户端（可被测试替换）
# -----------------------------

_RETRYABLE_HTTP_RE = re.compile(r"^HTTP (?:429|5\d\d):")


def _is_retryable(exc: Exception) -> bool:
    """只有网络抖动值得重试：超时/连接错误/429/5xx；4xx（鉴权、参数错）直接失败。"""
    text = str(exc)
    return text.startswith("网络错误") or bool(_RETRYABLE_HTTP_RE.match(text))


class ChatClient:
    """最小 OpenAI 兼容 /chat/completions 客户端。"""

    def __init__(self, config: LLMConfig, *, thinking: bool | None = None):
        self.config = config
        # thinking=None 走环境默认（默认关）；显式 True/False 用于二审/开关
        self.thinking = thinking
        # 用量打点：成本/耗时验收要靠它，否则「每章 ≤¥0.x」无法核对
        self.usage = {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "reasoning_tokens": 0,
        }
        # 最近一次响应的原始 usage（含 completion_tokens_details，供查“思考 token”）
        self.last_usage: dict[str, Any] = {}

    def _accumulate_usage(self, usage: Any) -> None:
        self.usage["calls"] += 1
        if not isinstance(usage, dict):
            return
        self.last_usage = dict(usage)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = usage.get(key)
            if isinstance(value, int):
                self.usage[key] += value
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict):
            reasoning = details.get("reasoning_tokens")
            if isinstance(reasoning, int):
                self.usage["reasoning_tokens"] += reasoning

    def _use_thinking(self) -> bool:
        """默认关思考；`ATTR_ENABLE_THINKING=1` 或显式 thinking=True 时打开。"""
        if self.thinking is not None:
            return self.thinking
        return (os.environ.get("ATTR_ENABLE_THINKING") or "").strip().lower() in (
            "1",
            "true",
            "yes",
        )

    def complete(self, messages: Sequence[Mapping[str, str]]) -> str:
        url = f"{self.config.base_url}/chat/completions"
        payload = {
            "model": self.config.model,
            "messages": list(messages),
            "temperature": self.config.temperature,
            "stream": False,
            "thinking": {"type": "enabled" if self._use_thinking() else "disabled"},
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
        )
        raw = ""
        for attempt in range(1, self.config.attempts + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.config.timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
                err = LLMError(f"HTTP {exc.code}: {detail}")
            except (urllib.error.URLError, TimeoutError) as exc:
                err = LLMError(f"网络错误: {exc}")
            if attempt >= self.config.attempts or not _is_retryable(err):
                raise err
            delay = self.config.retry_backoff * (2 ** (attempt - 1))
            if delay > 0:
                time.sleep(delay)

        try:
            data = json.loads(raw)
            content = data["choices"][0]["message"]["content"] or ""
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"响应结构异常: {raw[:300]}") from exc
        self._accumulate_usage(data.get("usage") if isinstance(data, dict) else None)
        return content


# -----------------------------
# JSON 抽取
# -----------------------------

_FENCE_RE = re.compile(r"^\s*```[a-zA-Z]*\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


def extract_json(text: str) -> Any:
    """从模型输出里抽取第一个可解析的 JSON 对象/数组；失败返回 None。"""
    if not isinstance(text, str) or not text.strip():
        return None

    candidates: list[str] = [text.strip()]
    fenced = _FENCE_RE.match(text)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())

    for chunk in candidates:
        try:
            return json.loads(chunk)
        except json.JSONDecodeError:
            pass

    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None


def extract_items(payload: Any) -> list[dict[str, Any]] | None:
    """兼容 {"items": [...]} 与顶层 [...] 两种返回形态。"""
    if isinstance(payload, dict):
        items = payload.get("items")
        if isinstance(items, list):
            return [it for it in items if isinstance(it, dict)]
        return None
    if isinstance(payload, list):
        return [it for it in payload if isinstance(it, dict)]
    return None


# -----------------------------
# Prompt 构造
# -----------------------------

def collect_roster(records: Iterable[Mapping[str, Any]], extra: Iterable[str] = ()) -> list[str]:
    names: set[str] = set()
    for rec in records:
        spk = rec.get("speaker")
        if isinstance(spk, str) and spk and spk != "unknown":
            names.add(spk)
    for name in extra:
        if isinstance(name, str) and name.strip():
            names.add(name.strip())
    return sorted(names)


def _format_context_line(rec: Mapping[str, Any]) -> str:
    rtype = rec.get("type", "unknown")
    label = {"narration": "旁白", "dialogue": "对话", "inner": "独白"}.get(str(rtype), "未定")
    speaker = rec.get("speaker")
    speaker_part = "" if rtype == "narration" or not speaker or speaker == "unknown" else f"（{speaker}）"
    return f"- [{rec.get('id')}] {label}{speaker_part}：{rec.get('text')}"


def _resolve_window(
    window_before: int | None,
    window_after: int | None,
    window: int | None,
) -> tuple[int, int]:
    """解析上下文窗口：优先非对称参数，其次旧对称参数，最后用默认值。"""
    if window is not None:
        if window_before is None:
            window_before = window
        if window_after is None:
            window_after = window
    if window_before is None:
        window_before = DEFAULT_WINDOW_BEFORE
    if window_after is None:
        window_after = DEFAULT_WINDOW_AFTER
    return max(0, window_before), max(0, window_after)


def build_user_prompt(
    records: Sequence[Mapping[str, Any]],
    batch_indices: Sequence[int],
    roster: Sequence[str],
    window_before: int | None = None,
    window_after: int | None = None,
    window: int | None = None,
    aliases: Mapping[str, str] | None = None,
    active: Sequence[str] = (),
    traits: Mapping[str, str] | None = None,
) -> str:
    """
    构造单批 prompt。

    上下文窗口默认「前长后短」（前 12 / 后 4）：连续无标签对话超过 6 句时，
    最开头是谁先开口的那句会滑出对称窗口，导致 LLM 分不清说话人轮次。
    多带几行上文几乎不增加 token，但能稳住长对话。

    aliases 是「本章称谓对照」（少女=爱蜜莉雅、小哥=昴 这类），
    由 scan_aliases 生成；有它的时候，代词/称谓句才有可靠锚点。
    """
    window_before, window_after = _resolve_window(window_before, window_after, window)
    first, last = batch_indices[0], batch_indices[-1]
    ctx_start = max(0, first - window_before)
    ctx_end = min(len(records), last + 1 + window_after)
    batch_set = set(batch_indices)

    if traits:
        roster_text = "、".join(
            f"{name}（{traits[name]}）" if name in traits else name for name in roster
        )
    else:
        roster_text = "、".join(roster) if roster else "（无，可自行从文本推断，但必须确定）"

    lines: list[str] = [f"【已知角色】{roster_text}"]
    if active:
        lines.append(
            "【近期活跃角色】" + "、".join(active)
            + "（仅供参考，用来排除已退场的人；本章可能还有其他人出场，不要硬套）"
        )
    if aliases:
        pairs = "，".join(f"{k}={v}" for k, v in sorted(aliases.items()))
        lines.append(f"【本章称谓对照】{pairs}（文中出现这些代称时，按此对照理解）")
    lines.extend(
        [
            "",
            "【剧情时间线】（带 >>> [待标注] 的行需要输出到 JSON，其余为上下文参考）",
        ]
    )
    for i in range(ctx_start, ctx_end):
        rec = records[i]
        if i in batch_set:
            cur_type = rec.get("type", "unknown")
            hint = ""
            if is_inner_candidate(rec):
                hint = "（疑似心理活动：无引号+第一人称，请判断 type 是否为 inner）"
            lines.append(
                f">>> [待标注] id={rec.get('id')} | 当前类型={cur_type} | "
                f"文本：{rec.get('text')}{hint}"
            )
        else:
            lines.append(_format_context_line(rec))

    include_reason = (os.environ.get("ATTR_NO_REASON") or "").strip().lower() not in (
        "1",
        "true",
        "yes",
    )
    reason_part = ',"reason":"一句话依据"' if include_reason else ""
    lines.extend(
        [
            "",
            "【输出格式】",
            '{"items":[{"id":"...","type":"dialogue|inner|narration|unknown",'
            '"speaker":"角色名或 unknown","evidence":"label|vocative|action|pronoun|none",'
            '"speaker_conf":0.0,"emotion":null'
            + reason_part
            + "}]}",
            "",
            "再次强调：判断不了就写 \"unknown\" 并把 evidence 写 \"none\"；只输出 JSON。",
        ]
    )
    return "\n".join(lines)


def build_messages(
    records: Sequence[Mapping[str, Any]],
    batch_indices: Sequence[int],
    roster: Sequence[str],
    window_before: int | None = None,
    window_after: int | None = None,
    window: int | None = None,
    aliases: Mapping[str, str] | None = None,
    active: Sequence[str] = (),
    traits: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_user_prompt(
                records,
                batch_indices,
                roster,
                window_before=window_before,
                window_after=window_after,
                window=window,
                aliases=aliases,
                active=active,
                traits=traits,
            ),
        },
    ]


# -----------------------------
# 结果应用
# -----------------------------

def _clamp_conf(value: Any, default: float = 0.5) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return round(min(1.0, max(0.0, num)), 2)


def clean_speaker(raw: Any) -> str | None:
    """把模型给的 speaker 归一化；不可靠时返回 None（表示保留 unknown）。"""
    if not isinstance(raw, str):
        return None
    name = raw.strip().strip("\"'“”「」『』【】")
    if not name or name.lower() in UNKNOWN_TOKENS:
        return None
    if name in PRONOUN_SPEAKERS:
        return None
    if len(name) > 20 or "\n" in name:
        return None
    return name


def normalize_evidence(raw: Any) -> str | None:
    """归一化模型给的 evidence；无法识别时返回 None（按旧版无证据处理）。"""
    if not isinstance(raw, str):
        return None
    key = raw.strip().lower()
    if key in EVIDENCE_LEVELS:
        return key
    return EVIDENCE_ALIASES.get(key)


def _verify_label(name: str, texts: Sequence[str]) -> bool:
    """label 证据必须能在原文里找到「名字 + 说话动词」或「名字：」这类痕迹。"""
    name_re = re.escape(name)
    verb_re = re.compile(rf"{name_re}[^。！？\n]{{0,20}}?(?:{_SPEECH_VERBS})")
    colon_re = re.compile(rf"{name_re}\s*[：:]")
    after_quote_re = re.compile(rf"[」』”\"']\s*{name_re}")
    for text in texts:
        if not text:
            continue
        if verb_re.search(text) or colon_re.search(text) or after_quote_re.search(text):
            return True
    return False


_ADDRESS_WORDS = {
    "小哥", "小姐", "先生", "大人", "少爷", "少女", "少年", "孩子", "姑娘",
    "大叔", "大婶", "爷爷", "奶奶", "你", "您", "诸位", "各位",
}


def _verify_vocative(name: str, text: str, roster: Sequence[str]) -> bool:
    """
    vocative 证据：句首是对听话人的称呼（称呼 + 逗号/冒号）。
    说话人自己在句首被称呼的情况极少，因此只要句首有称呼词就认为证据成立。
    """
    if not text:
        return False
    head = text.lstrip("—－-…· \u3000\"'“‘「」『』")
    if not head:
        return False
    if not re.match(r"^[^，,：:。！？\n]{1,10}[，,：:]", head):
        return False
    tokens = set(roster) | _ADDRESS_WORDS
    for tok in tokens:
        if tok and head.startswith(tok):
            return True
    return False


def _verify_action(name: str, neighbor_texts: Sequence[str]) -> bool:
    """action 证据：紧邻的旁白里出现过这个角色名（如「少女点头」）。"""
    return any(name and name in (t or "") for t in neighbor_texts)


def verify_evidence(
    evidence: str,
    name: str,
    *,
    own_text: str,
    neighbor_texts: Sequence[str],
    roster: Sequence[str],
    variants: Sequence[str] = (),
) -> tuple[bool, str]:
    """
    按证据类型核对原文。返回 (是否通过, 不通过的原因)。
    只核对 label / vocative / action 三种可验证证据；pronoun 与 none 不在这里判。

    variants 是同一角色的其它写法（「莎缇拉」与「爱蜜莉雅」），
    原文里出现任一写法都算数——否则别名一换，正确标注会被误杀。
    """
    names = [name, *[v for v in variants if v and v != name]]
    if evidence == "label":
        for candidate in names:
            if _verify_label(candidate, [own_text, *neighbor_texts]):
                return True, ""
        return False, "label 未在原文找到说话标签"
    if evidence == "vocative":
        for candidate in names:
            if _verify_vocative(candidate, own_text, roster):
                return True, ""
        return False, "vocative 未在句首找到称呼"
    if evidence == "action":
        for candidate in names:
            if _verify_action(candidate, neighbor_texts):
                return True, ""
        return False, "action 未在相邻旁白找到该角色名"
    return True, ""


def apply_item(
    record: dict[str, Any],
    item: Mapping[str, Any],
    *,
    allow_narration_change: bool = False,
    min_conf: float = DEFAULT_MIN_CONF,
    min_conf_pronoun: float | None = None,
    trust_high_conf_label: bool = False,
    evidence_gate: str = "enforce",
    aliases: Mapping[str, str] | None = None,
    neighbor_texts: Sequence[str] = (),
    roster: Sequence[str] = (),
    meta: Mapping[str, Any] | None = None,
) -> bool:
    """
    把一个模型返回项应用到记录上，返回是否发生实质修改。

    evidence_gate:
      - "off"     完全按旧版逻辑（只看 speaker_conf 闸门）
      - "warn"    记录证据问题但不降级（用于对比评测）
      - "enforce" 证据不成立就退回 unknown（默认，宁漏勿错）
    """
    if is_manual(record):
        return False

    changed = False
    old_type = record.get("type")

    new_type = item.get("type")
    if isinstance(new_type, str):
        new_type = new_type.strip()
        # 默认只允许在「类型未定」或「对话/独白互纠」时改动，绝不覆盖已判定的旁白；
        # 只有显式开启 include_narration 时才允许旁白被改判为对话/独白。
        allowed_old = {"unknown", "dialogue", "inner"}
        if allow_narration_change:
            allowed_old.add("narration")
        if (
            new_type in {"dialogue", "inner", "narration"}
            and new_type != old_type
            and old_type in allowed_old
        ):
            record["type"] = new_type
            record["type_conf"] = _clamp_conf(
                item.get("type_conf") if item.get("type_conf") is not None else item.get("confidence"),
                default=0.8,
            )
            changed = True

    if record.get("type") == "narration":
        if record.get("speaker") is not None:
            changed = True
        record["speaker"] = None
        record["speaker_conf"] = None
        record.pop("llm_speaker_unknown", None)
    else:
        raw_speaker = item.get("speaker", _MISSING)
        if raw_speaker is _MISSING:
            # 模型根本没给说话人判断（例如只补了 emotion）：
            # 不置「试过仍 unknown」标记，下一轮仍然会再次尝试。
            pass
        else:
            name = clean_speaker(raw_speaker)
            if name and aliases and name in aliases:
                name = aliases[name]
            conf = _clamp_conf(
                item.get("speaker_conf")
                if item.get("speaker_conf") is not None
                else item.get("confidence"),
                default=0.7,
            )
            evidence = normalize_evidence(item.get("evidence"))
            variants = [
                k for k, v in (aliases or {}).items() if v == name and k != name
            ]
            rejected = ""
            weak = ""
            if name is not None:
                if evidence == "none":
                    rejected = "evidence 自认为 none 却给了名字"
                elif evidence in ("label", "vocative", "action"):
                    ok, why = verify_evidence(
                        evidence,
                        name,
                        own_text=str(record.get("text") or ""),
                        neighbor_texts=neighbor_texts,
                        roster=roster,
                        variants=variants,
                    )
                    if not ok:
                        # label 是可精确核对的硬证据，编不出来就必须退回；
                        # vocative / action 依赖邻近上下文，启发式核对容易误杀，
                        # 只降级为「待复核」，不直接否掉说话人。
                        if evidence == "label":
                            # 降级阶梯：label 没找到「名字+说话动词」时，先按 action 复验
                            # （名字是否出现在相邻旁白）。英文腔「台词在前、他说在后」
                            # 与日轻「無標籤」都靠这一步回收，而不是整条丢弃。
                            ok2, _why2 = verify_evidence(
                                "action",
                                name,
                                own_text=str(record.get("text") or ""),
                                neighbor_texts=neighbor_texts,
                                roster=roster,
                                variants=variants,
                            )
                            if ok2:
                                evidence = "action"
                                weak = "label 未通过，按 action 采纳"
                                rejected = ""
                                record["evidence_downgraded"] = "label->action"
                            else:
                                rejected = why
                        else:
                            weak = why

            # 先留一份「模型原始候选」，下面无论被闸门还是置信度降级都要用到它
            candidate_name = name
            trusted_label = (
                trust_high_conf_label and rejected and evidence == "label" and conf >= 0.9
            )
            if rejected and evidence_gate == "enforce" and not trusted_label:
                name = None
            if rejected and evidence_gate != "off":
                record["evidence_rejected"] = rejected
            else:
                record.pop("evidence_rejected", None)
            # 分层阈值：pronoun 是最弱证据，可以单独卡得更严（min_conf_pronoun）。
            # 注意仍以 name 判定——闸门拒收时 name 已被清空，不能被候选绕过。
            threshold = float(min_conf)
            if evidence == "pronoun" and min_conf_pronoun is not None:
                threshold = float(min_conf_pronoun)

            if name is not None and conf >= threshold:
                if record.get("speaker") != name:
                    changed = True
                record["speaker"] = name
                record["speaker_conf"] = conf
                record.pop("llm_speaker_unknown", None)
                record.pop("attr_candidate", None)
                if evidence:
                    record["evidence"] = evidence
                if evidence == "pronoun" or (weak and evidence_gate != "off") or trusted_label:
                    record["needs_review"] = True
                    if trusted_label:
                        record["evidence_weak"] = rejected
                    elif weak:
                        record["evidence_weak"] = weak
                if meta:
                    record["attr_meta"] = dict(meta)
            else:
                # 模型明确表示判不出（unknown/代词/空串）、置信度低于 min_conf，
                # 或证据被规则核对推翻：
                # 记录该状态，避免下次不带 --redo 时反复烧 token，
                # 同时保留原 speaker 为 unknown，宁漏勿错防串台。
                record["llm_speaker_unknown"] = True
                record.pop("evidence", None)
                record.pop("needs_review", None)
                record.pop("evidence_weak", None)
                # v4.2：被降级的「原始候选」不再丢弃，存进 attr_candidate。
                # 顶层 speaker 契约不变（仍是 unknown），只供 T2 原文复核与失败分析使用。
                if candidate_name is not None:
                    reason = rejected or (
                        "low_conf" if conf < threshold else "evidence_weak"
                    )
                    record["attr_candidate"] = {
                        "speaker": candidate_name,
                        "evidence": evidence,
                        "speaker_conf": conf,
                        "reason": reason,
                    }
                elif rejected:
                    record.pop("attr_candidate", None)

    emotion = item.get("emotion")
    if isinstance(emotion, str):
        emotion = emotion.strip()
        if emotion and emotion.lower() not in UNKNOWN_TOKENS:
            record["emotion"] = emotion
            changed = True

    if changed:
        record["source"] = "llm"
    return changed


# -----------------------------
# 主流程
# -----------------------------

# 无引号内心独白的轻量线索词。
# 全量把旁白送去复核会让调用量翻倍，命中这些词的旁白才值得看一眼。
NARRATION_HINT_RE = re.compile(
    r"(?:心想|心里|心中|心道|暗想|暗道|觉得|难道|莫非|暗忖|思忖|嘀咕|默念|腹诽)"
)

# 无引号心理活动的轻量线索：第一人称 + 心理动词 + 不带引号。
# 只用来「提示模型看 type」，绝不直接改写类型——误判 inner 会把对话读成旁白。
INNER_CUE_RE = re.compile(
    r"(?:我想|我心想|我暗想|我觉得|我感觉|我猜|我该|心里|心中|心头|难道|莫非|"
    r"该不会|也许|或许|说不定|但愿|真是的)"
)
_QUOTE_CHARS = "「」『』“”\"'"

# 近期活跃角色：往前看多少条记录（约等于一个场景的跨度）
ACTIVE_LOOKBACK = 10
ACTIVE_MAX = 6


def is_inner_candidate(record: Mapping[str, Any]) -> bool:
    """疑似「无引号心理活动」：没有引号、含第一人称心理线索。"""
    text = str(record.get("text") or "")
    if not text or any(ch in text for ch in _QUOTE_CHARS):
        return False
    return bool(INNER_CUE_RE.search(text))


def recent_active_speakers(
    records: Sequence[Mapping[str, Any]],
    upto: int,
    lookback: int = ACTIVE_LOOKBACK,
    roster: Sequence[str] = (),
) -> list[str]:
    """
    从 upto 之前 lookback 条记录里收集「近期活跃角色」：
    已标注的说话人 + 旁白里被提到的角色名（按名册匹配）。最近的排在前面。
    """
    seen: list[str] = []
    start = max(0, upto - lookback)
    for idx in range(upto - 1, start - 1, -1):
        rec = records[idx]
        speaker = rec.get("speaker")
        if isinstance(speaker, str) and speaker and speaker != "unknown" and speaker not in seen:
            seen.append(speaker)
        text = str(rec.get("text") or "")
        for name in roster:
            if name and name in text and name not in seen:
                seen.append(name)
        if len(seen) >= ACTIVE_MAX:
            break
    return seen[:ACTIVE_MAX]


def propagate_continuation_speakers(records: Sequence[dict[str, Any]]) -> int:
    """
    跨段长对话承接段（continuation=True）确定性继承前一条记录的说话人，不进 LLM：
      - 严格跳过已人工确认/修正的记录；
      - 若前一条 speaker 已知，则继承之，并写 speaker_conf=1.0 / source="local_rule" / inherited_from；
      - 若前一条仍为 unknown，则保持 unknown。
    返回本次新继承的条数。
    """
    inherited = 0
    for idx in range(1, len(records)):
        rec = records[idx]
        if not rec.get("continuation") or is_manual(rec):
            continue
        if rec.get("type") not in ("dialogue", "inner"):
            continue
        prev = records[idx - 1]
        prev_spk = prev.get("speaker")
        if isinstance(prev_spk, str) and prev_spk and prev_spk != "unknown":
            if rec.get("speaker") != prev_spk or rec.get("inherited_from") != prev.get("id"):
                rec["speaker"] = prev_spk
                rec["speaker_conf"] = 1.0
                rec["source"] = "local_rule"
                rec["inherited_from"] = prev.get("id")
                rec.pop("llm_speaker_unknown", None)
                inherited += 1
    return inherited


def select_targets(
    records: Sequence[Mapping[str, Any]],
    redo: bool = False,
    include_narration: bool = False,
    narration_hint: bool = False,
) -> list[int]:
    """
    挑出需要补标的记录下标；严格排除人工确认/修正的记录。

    include_narration=True 会把**全部**旁白送检（贵，但最全）；
    narration_hint=True 只送含「心/想/觉/难道/莫非…」等线索词的旁白（便宜，覆盖常见独白）。
    两者可以只开一个；同时开会按 include_narration 处理。
    """
    targets: list[int] = []
    for idx, rec in enumerate(records):
        if is_manual(rec):
            continue
        rtype = rec.get("type")
        # 跨段承接段的说话人由前一句确定性继承，不送 LLM（避免触发轮次禁令误杀）
        if rec.get("continuation") and rtype in ("dialogue", "inner"):
            continue
        speaker = rec.get("speaker")
        needs = rtype == "unknown" or (
            rtype in ("dialogue", "inner") and (not speaker or speaker == "unknown")
        )
        if include_narration and rtype == "narration":
            needs = True
        elif narration_hint and rtype == "narration":
            if NARRATION_HINT_RE.search(str(rec.get("text") or "")):
                needs = True
        if not needs:
            continue
        # 只跳过「模型明确表示判不出」的记录；
        # 仅仅补过 emotion、或模型压根没给 speaker 字段的，仍然留在队列里。
        if not redo and rec.get("llm_speaker_unknown") is True:
            continue
        targets.append(idx)
    return targets


def build_batches(
    targets: Sequence[int],
    batch_size: int = DEFAULT_BATCH,
    max_gap: int = DEFAULT_MAX_GAP,
) -> list[list[int]]:
    """
    把目标下标切成批。允许中间夹着不需要补标的旁白行（max_gap 内的间隔合并），
    否则对着「一句对话 + 一句旁白」交替的小说，每批都只有一条，既费钱又丢上下文。
    """
    batches: list[list[int]] = []
    current: list[int] = []
    for idx in targets:
        if current and (len(current) >= batch_size or idx - current[-1] > max_gap):
            batches.append(current)
            current = []
        current.append(idx)
        if len(current) >= batch_size:
            batches.append(current)
            current = []
    if current:
        batches.append(current)
    return batches


# 场景转场词：出现在旁白里就说明换了场，对话块必须断开，不能跨场拼
SCENE_BREAK_RE = re.compile(
    r"(?:次日|第二天|翌日|隔天|当晚|次日清晨|与此同时|另一边|另一方面|"
    r"回到|回到家中|推开门|走出|走进|离开|数小时后|几小时后|片刻之后|"
    r"第[一二三四五六七八九十百零〇\d]+章|序章|终章)"
)


def find_unknown_blocks(
    records: Sequence[Mapping[str, Any]],
    min_len: int = 3,
    max_narration_gap: int = 2,
) -> list[list[int]]:
    """
    找「连续无名对话块」：一段连续对话里 speaker 全是 unknown，
    中间最多夹 max_narration_gap 条旁白；遇到下列任一情况立刻断开：
      - 出现已判出说话人的句子（换人了，硬拼会误导轮次）
      - 夹着的旁白含转场词（次日/与此同时/另一边/走出…，说明换场）
    """
    blocks: list[list[int]] = []
    current: list[int] = []
    gap = 0

    def speech(rec: Mapping[str, Any]) -> bool:
        return rec.get("type") in ("dialogue", "inner")

    def unknown(rec: Mapping[str, Any]) -> bool:
        spk = rec.get("speaker")
        return not isinstance(spk, str) or not spk or spk == "unknown"

    for idx, rec in enumerate(records):
        if speech(rec) and unknown(rec):
            if current and gap > max_narration_gap:
                blocks.append(current)
                current = []
            current.append(idx)
            gap = 0
        elif current and rec.get("type") == "narration" and gap < max_narration_gap:
            if SCENE_BREAK_RE.search(str(rec.get("text") or "")):
                if len(current) >= min_len:
                    blocks.append(current)
                current = []
                gap = 0
            else:
                gap += 1
        else:
            if len(current) >= min_len:
                blocks.append(current)
            current = []
            gap = 0
    if len(current) >= min_len:
        blocks.append(current)
    return blocks


def build_block_messages(
    records: Sequence[Mapping[str, Any]],
    block: Sequence[int],
    roster: Sequence[str],
    aliases: Mapping[str, str] | None = None,
    context: int = 3,
    active: Sequence[str] = (),
    traits: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    """把一整段连续无名对话拼出来做二次复核，重点给足轮次线索。"""
    first, last = block[0], block[-1]
    start = max(0, first - context)
    end = min(len(records), last + 1 + context)
    if traits:
        roster_text = "、".join(
            f"{name}（{traits[name]}）" if name in traits else name for name in roster
        )
    else:
        roster_text = "、".join(roster) if roster else "（无）"

    lines = [f"【已知角色】{roster_text}"]
    if active:
        lines.append("【这段对话前后活跃的人】" + "、".join(active))
    before_speaker = next(
        (
            records[j].get("speaker")
            for j in range(first - 1, max(-1, first - 4), -1)
            if isinstance(records[j].get("speaker"), str)
            and records[j].get("speaker") not in (None, "unknown")
        ),
        None,
    )
    after_speaker = next(
        (
            records[j].get("speaker")
            for j in range(last + 1, min(len(records), last + 4))
            if isinstance(records[j].get("speaker"), str)
            and records[j].get("speaker") not in (None, "unknown")
        ),
        None,
    )
    if before_speaker:
        lines.append(f"【紧接在这段之前的说话人】{before_speaker}")
    if after_speaker:
        lines.append(f"【紧接在这段之后的说话人】{after_speaker}")
    if aliases:
        pairs = "，".join(f"{k}={v}" for k, v in sorted(aliases.items()))
        lines.append(f"【本章称谓对照】{pairs}")
    lines.extend(
        [
            "",
            "下面是一段**连续对话**，其中标 >>> 的行说话人未知。请结合轮次、动作和称谓判断。",
            "注意：轮次只是辅助，若句子没有可指认的人，仍然写 unknown。",
            "",
        ]
    )
    block_set = set(block)
    for i in range(start, end):
        rec = records[i]
        mark = ">>> " if i in block_set else "    "
        known = ""
        spk = rec.get("speaker")
        if i not in block_set and isinstance(spk, str) and spk and spk != "unknown":
            known = f"（已定：{spk}）"
        lines.append(f"{mark}[{rec.get('id')}] {rec.get('text')}{known}")

    lines.extend(
        [
            "",
            "【输出格式】",
            '{"items":[{"id":"...","speaker":"角色名或 unknown","type":"dialogue|inner",'
            '"evidence":"label|vocative|action|pronoun|none"}]}',
            "只输出上面带 >>> 的行，不要输出其它 id。",
        ]
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]


def recheck_unknown_blocks(
    records: list[dict[str, Any]],
    client: Any,
    *,
    roster: Sequence[str],
    aliases: Mapping[str, str] | None = None,
    evidence_gate: str = "enforce",
    min_conf: float = DEFAULT_MIN_CONF,
    meta: Mapping[str, Any] | None = None,
    min_len: int = 3,
    max_blocks: int = 30,
    min_conf_pronoun: float | None = None,
    traits: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
) -> int:
    """对连续无名对话块做二次复核；返回新判出的条数。"""
    say = log or (lambda _msg: None)
    blocks = find_unknown_blocks(records, min_len=min_len)
    if not blocks:
        return 0
    applied = 0
    for num, block in enumerate(blocks[:max_blocks], start=1):
        try:
            active = recent_active_speakers(records, block[0], roster=roster)
            raw = client.complete(
                build_block_messages(
                    records, block, roster, aliases, active=active, traits=traits
                )
            )
        except Exception as exc:  # noqa: BLE001 - 复核失败不影响已标结果
            say(f"[复核] 第 {num} 段调用失败：{exc}")
            continue
        payload = extract_json(raw)
        items = extract_items(payload) if payload is not None else None
        if items is None:
            say(f"[复核] 第 {num} 段响应无法解析。")
            continue
        by_id = {records[i].get("id"): i for i in block}
        got = 0
        for item in items:
            idx = by_id.get(item.get("id"))
            if idx is None:
                continue
            neighbors = [
                str(records[j].get("text") or "")
                for j in range(max(0, idx - 6), min(len(records), idx + 7))
                if j != idx
            ]
            if apply_item(
                records[idx],
                item,
                allow_narration_change=False,
                min_conf=min_conf,
                min_conf_pronoun=min_conf_pronoun,
                evidence_gate=evidence_gate,
                aliases=aliases,
                neighbor_texts=neighbors,
                roster=roster,
                meta=meta,
            ):
                got += 1
        applied += got
        say(f"[复核] 第 {num}/{min(len(blocks), max_blocks)} 段（{len(block)} 句），判出 {got} 句。")
    return applied


def attribute_records(
    records: list[dict[str, Any]],
    client: Any,
    *,
    window_before: int | None = None,
    window_after: int | None = None,
    window: int | None = None,
    batch_size: int = DEFAULT_BATCH,
    redo: bool = False,
    include_narration: bool = False,
    narration_hint: bool = False,
    max_consecutive_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES,
    min_conf: float = DEFAULT_MIN_CONF,
    min_conf_pronoun: float | None = None,
    trust_high_conf_label: bool = False,
    roster_extra: Sequence[str] = (),
    aliases: Mapping[str, str] | None = None,
    traits: Mapping[str, str] | None = None,
    evidence_gate: str = "enforce",
    active_hint: bool = False,
    recheck_blocks: bool = False,
    block_min_len: int = 3,
    meta: Mapping[str, Any] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """
    就地补标 records，返回统计信息。
    client 只需实现 complete(messages) -> str，便于测试注入 mock。

    aliases：本章称谓对照（少女=爱蜜莉雅），进 prompt，也用于把模型返回的代称换成真名。
    evidence_gate：off / warn / enforce，见 apply_item。
    meta：写进记录的 attr_meta（模型名、prompt 版本等），用于重跑指纹。
    """
    say = log or (lambda _msg: None)
    if evidence_gate not in EVIDENCE_GATE_MODES:
        raise ValueError(f"evidence_gate 只能是 {EVIDENCE_GATE_MODES}")
    propagate_continuation_speakers(records)
    roster = collect_roster(records, roster_extra)
    targets = select_targets(
        records,
        redo=redo,
        include_narration=include_narration,
        narration_hint=narration_hint,
    )
    batches = build_batches(targets, batch_size=batch_size)

    stats = {
        "targets": len(targets),
        "batches": len(batches),
        "applied_records": 0,
        "failed_batches": 0,
        "evidence_rejected": 0,
        "needs_review": 0,
        "skipped_manual": sum(1 for r in records if is_manual(r)),
    }

    consecutive_failures = 0
    for num, batch in enumerate(batches, start=1):
        try:
            active = recent_active_speakers(records, batch[0], roster=roster) if active_hint else []
            messages = build_messages(
                records,
                batch,
                roster,
                window_before=window_before,
                window_after=window_after,
                window=window,
                aliases=aliases,
                active=active,
                traits=traits,
            )
            raw_text = client.complete(messages)
        except Exception as exc:  # noqa: BLE001 - 任何失败都不得覆盖原记录
            stats["failed_batches"] += 1
            consecutive_failures += 1
            say(f"[批 {num}/{len(batches)}] 调用失败，保留 unknown：{exc}")
            if consecutive_failures >= max_consecutive_failures:
                say(f"[中止] 连续失败 {consecutive_failures} 次，停止后续批次。")
                break
            continue

        consecutive_failures = 0
        payload = extract_json(raw_text)
        items = extract_items(payload) if payload is not None else None
        if items is None:
            stats["failed_batches"] += 1
            say(f"[批 {num}/{len(batches)}] 响应无法解析为 items，保留 unknown。")
            continue

        by_id = {records[i].get("id"): i for i in batch}
        applied = 0
        for item in items:
            idx = by_id.get(item.get("id"))
            if idx is None:
                continue
            neighbors = [
                str(records[j].get("text") or "")
                for j in range(max(0, idx - 6), min(len(records), idx + 7))
                if j != idx
            ]
            if apply_item(
                records[idx],
                item,
                allow_narration_change=(include_narration or narration_hint),
                min_conf=min_conf,
                min_conf_pronoun=min_conf_pronoun,
                trust_high_conf_label=trust_high_conf_label,
                evidence_gate=evidence_gate,
                aliases=aliases,
                neighbor_texts=neighbors,
                roster=roster,
                meta=meta,
            ):
                applied += 1
        stats["applied_records"] += applied
        stats["evidence_rejected"] = sum(1 for r in records if r.get("evidence_rejected"))
        stats["needs_review"] = sum(1 for r in records if r.get("needs_review"))

        # 本批标出前一句后，立即把说话人继承给紧随其后的 continuation 承接段，
        # 确保后续批次的上下文窗口也能看到完整说话人。
        propagate_continuation_speakers(records)

        # 批次间动态累加：本批新认出的角色要立刻进入下一批的已知角色表，
        # 否则长章前后批会出现「雪之下」与「雪之下雪乃」两个分裂的名字。
        roster = collect_roster(records, roster_extra)

        say(f"[批 {num}/{len(batches)}] 目标 {len(batch)} 条，实际改动 {applied} 条。")

    if recheck_blocks:
        before = stats["applied_records"]
        gained = recheck_unknown_blocks(
            records,
            client,
            roster=roster,
            aliases=aliases,
            evidence_gate=evidence_gate,
            min_conf=min_conf,
            min_conf_pronoun=min_conf_pronoun,
            meta=meta,
            min_len=block_min_len,
            traits=traits,
            log=say,
        )
        stats["rechecked_applied"] = gained
        stats["applied_records"] = before + gained

    stats["speaker_coverage"] = compute_stats(records)["local_speaker_coverage"]
    stats["usage"] = dict(getattr(client, "usage", {}) or {})
    return stats


# -----------------------------
# CLI
# -----------------------------

def load_roster_from_cast(path: Path | None) -> list[str]:
    if path is None or not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, OSError):
        return []
    names: list[str] = []
    characters = data.get("characters") if isinstance(data, dict) else None
    if isinstance(characters, dict):
        for name, meta in characters.items():
            names.append(str(name))
            if isinstance(meta, dict):
                names.extend(str(a) for a in meta.get("aliases", []) if isinstance(a, str))
    return names


def load_traits_from_cast(path: Path | None) -> dict[str, str]:
    """读 cast.json 里可选的 traits（角色小传/口癖），用于拼进【已知角色】。

    代码里不硬编码任何书名/角色名：先验只来自用户自己的 cast.json。
    """
    if path is None or not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, OSError):
        return {}
    characters = data.get("characters") if isinstance(data, dict) else None
    if not isinstance(characters, dict):
        return {}
    out: dict[str, str] = {}
    for name, meta in characters.items():
        if not isinstance(meta, dict):
            continue
        raw = meta.get("traits")
        if isinstance(raw, str) and raw.strip():
            out[str(name).strip()] = raw.strip()
    return out


def filter_traits_for_chapter(
    traits: Mapping[str, str] | None,
    records: Sequence[Mapping[str, Any]],
    *,
    cast_aliases: Mapping[str, str] | None = None,
    chapter_aliases: Mapping[str, str] | None = None,
    threshold: int = TRAITS_FILTER_THRESHOLD,
) -> dict[str, str]:
    """
    C2：只保留「本章可能出场」的角色的 traits。

    匹配口径（四合一，任何一条命中就保留）：
      1. 规范正名出现在本章正文；
      2. cast 里该角色的某个 alias 出现在正文；
      3. 本章 `--build-aliases` 抽出的代称（alias→该角色）出现在正文；
      4. 该角色已经是本章 `records` 里的说话人。

    只过滤 traits 文本，**不删角色名**（roster 仍完整），避免「名单缺人」导致归错。
    traits 数 <= threshold 时原样返回（小 cast 没有收益，也没有误杀风险）。

    注意：单字正名（如「顿」）用子串匹配可能误命中「停顿」——方向是「多保留」，
    比「误删」安全，故不额外做分词。
    """
    source = dict(traits or {})
    if len(source) <= max(0, int(threshold)):
        return source

    text = "\n".join(str(rec.get("text") or "") for rec in records)
    speakers = {
        str(rec.get("speaker")).strip()
        for rec in records
        if isinstance(rec.get("speaker"), str)
        and rec.get("speaker") not in ("", "unknown")
    }
    cast_aliases = cast_aliases or {}
    chapter_aliases = chapter_aliases or {}

    keep: set[str] = set()
    for name in source:
        if name in speakers or name in text:
            keep.add(name)
            continue
        if any(canon == name and alias in text for alias, canon in cast_aliases.items()):
            keep.add(name)
            continue
        if any(canon == name and alias in text for alias, canon in chapter_aliases.items()):
            keep.add(name)
    return {name: desc for name, desc in source.items() if name in keep}


# -----------------------------
# 章级称谓对照（v4.0）
# -----------------------------

ALIAS_SYSTEM_PROMPT = (
    "你是中文小说的称谓解析器。给定一章文本和已知角色表，找出文中用来指代角色的代称"
    "（例如「少女」「小哥」「店主」「那家伙」），判断它在**本章**实际指谁。\n"
    "规则：\n"
    "1. 只输出 JSON 对象，形如 {\"aliases\":{\"少女\":\"爱蜜莉雅\"}}，不要解释。\n"
    "2. 角色名优先用已知角色表里的写法；表里没有但文中明确的真名也可以用。\n"
    "3. 没有把握的不要写——错绑比不绑危害大得多。\n"
    "4. 代词（他/她/我/你）不要收录；只收具体称谓。\n"
)

# 2026-12-03 压测：全书 61% 的话 >8000 字，8000 上限会截掉后半段新角色的代称。
# 默认仍用 8000（A/B 未达覆盖率判据）；可用 --alias-max-chars 16000 启用整章扫描。
# 超长话按上限等比例切成「首 37.5% / 中 31.25% / 尾 31.25%」，4 万字话次也不会爆 prompt。
ALIAS_MAX_CHARS = 8000


def _chapter_text(records: Sequence[Mapping[str, Any]], max_chars: int = ALIAS_MAX_CHARS) -> str:
    """把整章正文拼成一段；超过 max_chars 时改为「首/中/尾」三段拼接。"""
    parts: list[str] = []
    for rec in records:
        text = str(rec.get("text") or "").strip()
        if text:
            parts.append(text)
    full = "\n".join(parts)
    if len(full) <= max_chars:
        return full
    head = int(max_chars * 0.375)
    middle = int(max_chars * 0.3125)
    tail = max_chars - head - middle
    mid_start = max(0, (len(full) - middle) // 2)
    return "\n…\n".join(
        (full[:head], full[mid_start:mid_start + middle], full[-tail:])
    )


def build_alias_messages(
    records: Sequence[Mapping[str, Any]],
    roster: Sequence[str],
    max_chars: int = ALIAS_MAX_CHARS,
) -> list[dict[str, str]]:
    roster_text = "、".join(roster) if roster else "（无）"
    user = (
        f"【已知角色】{roster_text}\n\n"
        f"【本章正文】\n{_chapter_text(records, max_chars)}\n\n"
        "【输出格式】\n"
        '{"aliases":{"代称":"角色名"}}'
    )
    return [
        {"role": "system", "content": ALIAS_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def scan_aliases(
    records: Sequence[Mapping[str, Any]],
    client: Any,
    roster: Sequence[str],
    max_chars: int = ALIAS_MAX_CHARS,
) -> dict[str, str]:
    """一次调用抽本章代称映射；失败返回空 dict（不影响主流程）。"""
    payload = extract_json(client.complete(build_alias_messages(records, roster, max_chars)))
    data = payload.get("aliases") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        return {}
    out: dict[str, str] = {}
    for key, value in data.items():
        if not isinstance(key, str) or not isinstance(value, str):
            continue
        alias = key.strip().strip("\"'“”「」『』")
        name = value.strip().strip("\"'“”「」『』")
        if not alias or not name:
            continue
        if alias in PRONOUN_SPEAKERS or alias == name:
            continue
        if len(alias) > 10 or len(name) > 20:
            continue
        out[alias] = name
    return out


def load_aliases(path: Path | None) -> dict[str, str]:
    if path is None or not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, OSError):
        return {}
    inner = data.get("aliases") if isinstance(data, dict) and "aliases" in data else data
    if not isinstance(inner, dict):
        return {}
    return {
        str(k).strip(): str(v).strip()
        for k, v in inner.items()
        if isinstance(k, str) and isinstance(v, str) and str(k).strip() and str(v).strip()
    }


def save_aliases(path: Path, aliases: Mapping[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"aliases": dict(sorted(aliases.items()))}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# -----------------------------
# T2：外语原文复核（v4.3，通用，不绑定语种/书目）
# -----------------------------

REF_SYSTEM_PROMPT = (
    "你是中文小说的说话人复核器。你会看到中文台词、它的上下文，以及一段外语原文"
    "（近似对齐，可能错位，可以忽略）。请独立判断标 >>> 的那句中文台词是谁说的。\n"
    "规则：\n"
    "1. 只能从【已知角色】里选名字；拿不准写 unknown。\n"
    "2. 必须给 ref_quote：从外语原文里**原样复制**一个支撑判断的短语——"
    "第一人称（我/俺/僕/私…）、句尾语气、性别词尾、或紧邻的发声描写；帮不上忙就写空串。\n"
    "3. 只出现别人名字（如「少女の…」）不算线索。\n"
    '4. 只输出 JSON：{"speaker":"...","evidence":"label|vocative|action|ref_cue|none",'
    '"ref_quote":"...","speaker_conf":0.0}'
)

# 说话人侧线索：第一人称 / 句尾语气 / 发声描写（多语种，取常见形态）
_REF_CUE_RE = re.compile(
    r"(?:俺|僕|私|わたし|あたし|我|吾|吾輩|"
    r"\bI\b|\bme\b|\bmy\b|\bmyself\b|"
    r"\bje\b|\bmoi\b|\bmon\b|\bma\b|"
    r"\bя\b|\bменя\b|\bмой\b|\bмоя\b|"
    r"だよ|だぜ|だな|だわ|ですわ|ですの|なの|のだ|のか|ねぇ|じゃない|"
    r"声|嗓音|聲音|口調|语气|聲音|"
    r"\bvoice\b|\bsaid\b|\bspoke\b|\bmuttered\b|\bwhispered\b|\bvoix\b|\bvois\b|"
    r"голос|сказал|произнёс)"
)

REF_PARAS_BEFORE = 3
REF_PARAS_AFTER = 1

# 叙述性的「…と彼女は言った」不能当说话人线索：它只是在转述，不是这句台词本身
_REF_NARRATION_RE = re.compile(
    r"(?:と|、)\s*(?:彼女|彼|少女|男|男たち|人物|声|誰か)[^。]{0,12}"
    r"(?:言った|叫んだ|呟いた|答えた|訊いた|口にした)"
)


def load_cast_aliases(path: Path | None) -> dict[str, str]:
    """cast.json 的「别名 → 正名」，用于把模型返回的昵称归一到角色键。"""
    if path is None or not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, OSError):
        return {}
    characters = data.get("characters") if isinstance(data, dict) else None
    if not isinstance(characters, dict):
        return {}
    out: dict[str, str] = {}
    for name, meta in characters.items():
        if not isinstance(meta, dict):
            continue
        for alias in meta.get("aliases") or []:
            if isinstance(alias, str) and alias.strip():
                out.setdefault(alias.strip(), str(name))
    return out


def load_ref_paragraphs(path: Path | None) -> list[str]:
    """读外语原文并切成段落；任何失败都返回空列表（调用方静默降级）。"""
    if path is None or not path.exists():
        return []
    for enc in ("utf-8-sig", "utf-8", "gb18030", "shift_jis"):
        try:
            raw = path.read_bytes().decode(enc)
            break
        except (UnicodeDecodeError, OSError):
            continue
    else:
        return []
    return [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]


def ref_window_for(
    paragraphs: Sequence[str],
    index: int,
    total: int,
) -> str:
    """按「章节进度比例」取近似原文窗口：本段 + 前 3 + 后 1（前重后轻）。"""
    if not paragraphs:
        return ""
    ratio = index / max(1, total - 1) if total > 1 else 0.0
    center = int(round(ratio * (len(paragraphs) - 1)))
    lo = max(0, center - REF_PARAS_BEFORE)
    hi = min(len(paragraphs), center + REF_PARAS_AFTER + 1)
    return "\n".join(paragraphs[lo:hi])


def verify_ref_quote(quote: str, window: str) -> bool:
    """原文摘句校验：必须原样出现在窗口里，且命中说话人侧线索。"""
    q = (quote or "").strip()
    if not q or len(q) < 2 or not window:
        return False
    if q not in window and q.replace(" ", "") not in window.replace(" ", ""):
        return False
    if _REF_NARRATION_RE.search(q):  # 「…と彼女は言った」只是转述，不算线索
        return False
    return bool(_REF_CUE_RE.search(q))


def _local_speakers(records: Sequence[Mapping[str, Any]], index: int, span: int = 4) -> int:
    names = set()
    for j in range(max(0, index - span), min(len(records), index + span + 1)):
        spk = records[j].get("speaker")
        if isinstance(spk, str) and spk not in ("", "unknown"):
            names.add(spk)
    return len(names)


def select_ref_targets(
    records: Sequence[Mapping[str, Any]],
    window: int = 4,
    max_targets: int = 30,
) -> list[int]:
    """
    T2 触发集：**只送 T1 残余 unknown 的说话句**。

    ref_cue 只能补空、不能改判，所以已判出的人送进 T2 是白花调用；
    unknown 里也不再区分 needs_review/置信度，按记录顺序截断到 max_targets。
    """
    targets: list[int] = []
    for i, rec in enumerate(records):
        if rec.get("type") not in ("dialogue", "inner"):
            continue
        if is_manual(rec):
            continue
        speaker = rec.get("speaker")
        if isinstance(speaker, str) and speaker not in ("", "unknown"):
            continue
        targets.append(i)
        if len(targets) >= max_targets:
            break
    return targets


def build_ref_messages(
    records: Sequence[Mapping[str, Any]],
    index: int,
    ref_window: str,
    roster: Sequence[str],
    aliases: Mapping[str, str] | None = None,
    context: int = 2,
    traits: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    rec = records[index]
    if traits:
        roster_text = "、".join(
            f"{name}（{traits[name]}）" if name in traits else name for name in roster
        )
    else:
        roster_text = "、".join(roster) if roster else "（无）"
    lines = [f"【已知角色】{roster_text}"]
    if aliases:
        lines.append("【本章称谓对照】" + "，".join(f"{k}={v}" for k, v in sorted(aliases.items())))
    lines += ["", "【中文上下文】"]
    for j in range(max(0, index - context), min(len(records), index + context + 1)):
        mark = ">>> " if j == index else "    "
        lines.append(f"{mark}{records[j].get('text')}")
    if ref_window:
        lines += ["", "【外语原文（近似对齐，可错位，可忽略）】", ref_window]
    lines += ["", "【输出格式】", '{"speaker":"角色名或 unknown","evidence":"...","ref_quote":"...","speaker_conf":0.0}']
    return [{"role": "system", "content": REF_SYSTEM_PROMPT}, {"role": "user", "content": "\n".join(lines)}]


def apply_ref_item(
    record: dict[str, Any],
    item: Mapping[str, Any],
    *,
    ref_window: str,
    roster: Sequence[str] = (),
    aliases: Mapping[str, str] | None = None,
    min_conf_hard: float = 0.8,
    min_conf_cue: float = 0.7,
) -> dict[str, Any]:
    """
    把 T2 结论写回记录；返回审计信息。

    规则（v4.4 收紧）：**只有通过说话人侧校验的 ref_cue 才能补空**。
    action / 模型自报的证据一律不落盘；已判出的说话人永不被改判。
    """
    info = {"applied": False, "reason": "", "speaker": None, "ref_quote": "", "quote_ok": False}
    if is_manual(record):
        info["reason"] = "manual_protected"
        return info
    old = record.get("speaker")
    if isinstance(old, str) and old not in ("", "unknown"):
        info["reason"] = "already_known"
        return info
    name = clean_speaker(item.get("speaker"))
    if not name:
        info["reason"] = "unknown"
        return info
    if aliases and name in aliases:
        name = aliases[name]
    quote = str(item.get("ref_quote") or "").strip()
    conf = _clamp_conf(item.get("speaker_conf"), default=0.6)
    quote_ok = verify_ref_quote(quote, ref_window)
    info.update({"speaker": name, "ref_quote": quote, "quote_ok": quote_ok})
    if not quote_ok:
        info["reason"] = "no_ref_cue"
        return info
    if conf < min_conf_cue:
        info["reason"] = f"low_conf({conf:.2f}<{min_conf_cue})"
        return info

    record["speaker"] = name
    record["speaker_conf"] = conf
    record["evidence"] = "ref_cue"
    record.pop("llm_speaker_unknown", None)
    record.pop("attr_candidate", None)
    record["ref_check"] = {"ref_quote": quote, "evidence": "ref_cue", "speaker_conf": conf}
    record["needs_review"] = True
    info["applied"] = True
    return info


def recheck_with_ref_text(
    records: list[dict[str, Any]],
    client: Any,
    paragraphs: Sequence[str],
    *,
    roster: Sequence[str] = (),
    aliases: Mapping[str, str] | None = None,
    traits: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """对触发集逐条做原文复核；缺原文时直接返回（静默降级）。"""
    say = log or (lambda _m: None)
    stats = {"candidates": 0, "calls": 0, "applied": 0, "filled": 0, "overrode": 0, "skipped": 0}
    if not paragraphs:
        return stats
    targets = select_ref_targets(records)
    stats["candidates"] = len(targets)
    for idx in targets:
        window = ref_window_for(paragraphs, idx, len(records))
        if not window:
            stats["skipped"] += 1
            continue
        try:
            raw = client.complete(build_ref_messages(records, idx, window, roster, aliases, traits=traits))
            stats["calls"] += 1
        except Exception as exc:  # noqa: BLE001 - 复核失败不影响已标结果
            stats["skipped"] += 1
            say(f"[T2] {records[idx].get('id')} 调用失败：{exc}")
            continue
        payload = extract_json(raw)
        if not isinstance(payload, dict):
            stats["skipped"] += 1
            continue
        was_known = isinstance(records[idx].get("speaker"), str) and records[idx]["speaker"] not in ("", "unknown")
        info = apply_ref_item(records[idx], payload, ref_window=window, roster=roster, aliases=aliases)
        if info["applied"]:
            stats["applied"] += 1
            if was_known:
                stats["overrode"] += 1
            else:
                stats["filled"] += 1
            say(f"[T2] {records[idx].get('id')} -> {info['speaker']}（quote={info['ref_quote'][:20]!r}）")
    return stats


ESCALATE_SYSTEM_PROMPT = (
    "你是中文小说的说话人仲裁员，负责复核一审拿不准的台词归属。\n"
    "你会看到较长的上下文（含旁白与已确定的说话人）、角色表与称谓对照。\n"
    "请独立推理：谁最可能是这句台词的说话人？只能从【已知角色】里选，判断不了写 unknown。\n"
    "必须给出依据：label（原文有说话标签）/ vocative（句中有称呼）/ action（相邻旁白有动作）/"
    "pronoun（只能靠人称或轮次）/ none。\n"
    '只输出 JSON：{"speaker":"角色名或 unknown","evidence":"...","reason":"不超过 40 字的依据",'
    '"speaker_conf":0.0}'
)

ESCALATE_CONTEXT = 15
ESCALATE_MAX_TARGETS = 40

ESCALATE_BATCH_SIZE = int(os.environ.get("ESCALATE_BATCH_SIZE", "2") or 2)
ESCALATE_BATCH_GAP = 8


def group_escalate_targets(
    targets: Sequence[int],
    batch_size: int = ESCALATE_BATCH_SIZE,
    gap: int = ESCALATE_BATCH_GAP,
) -> list[list[int]]:
    """把相邻的待审句打包成块：块内序号间隔不超过 gap，单块不超过 batch_size。"""
    blocks: list[list[int]] = []
    for idx in targets:
        if blocks and idx - blocks[-1][-1] <= gap and len(blocks[-1]) < batch_size:
            blocks[-1].append(idx)
        else:
            blocks.append([idx])
    return blocks


def _escalate_window(
    records: Sequence[Mapping[str, Any]], first: int, last: int, context: int
) -> tuple[int, int]:
    """二审上下文窗口：前后各 context 句；遇到转场旁白即截断（⑦）。

    否则上一场已退场的角色会以「（已定：X）」形式喂进 prompt，诱导模型把新场次
    的台词也判给旧角色。
    """
    start = max(0, first - context)
    end = min(len(records), last + context + 1)
    for j in range(first - 1, start - 1, -1):
        if SCENE_BREAK_RE.search(str(records[j].get("text") or "")):
            start = j + 1
            break
    for j in range(last + 1, end):
        if SCENE_BREAK_RE.search(str(records[j].get("text") or "")):
            end = j
            break
    return start, end


def build_escalate_batch_messages(
    records: Sequence[Mapping[str, Any]],
    indices: Sequence[int],
    roster: Sequence[str],
    aliases: Mapping[str, str] | None = None,
    traits: Mapping[str, str] | None = None,
    context: int = ESCALATE_CONTEXT,
    ref_text: str = "",
) -> list[dict[str, str]]:
    """一次请求复核多条台词：上下文取整块的并集，待审句用 >>> 标出。"""
    if traits:
        roster_text = "、".join(
            f"{name}（{traits[name]}）" if name in traits else name for name in roster
        )
    else:
        roster_text = "、".join(roster) if roster else "（无）"
    lines = [f"【已知角色】{roster_text}"]
    if aliases:
        lines.append("【本章称谓对照】" + "，".join(f"{k}={v}" for k, v in sorted(aliases.items())))

    first, last = indices[0], indices[-1]
    start, end = _escalate_window(records, first, last, context)
    want = set(indices)
    lines += ["", "【剧情上下文】带 >>> 的行是待复核台词（行首方括号是它的 id）："]
    for j in range(start, end):
        rec = records[j]
        spk = rec.get("speaker")
        tag = ""
        if j not in want and isinstance(spk, str) and spk not in ("", "unknown"):
            tag = f"（已定：{spk}）"
        mark = f">>> [{rec.get('id')}] " if j in want else "    "
        lines.append(f"{mark}{rec.get('text')}{tag}")

    if ref_text:
        lines += ["", "【外语原文参考】与上述剧情对应的原文片段（可作为佐证，不要求逐字引用）：", ref_text]

    lines += [
        "",
        "【输出格式】只输出 JSON 数组，每条对应一个 >>> 行：",
        '[{"id":"台词id","speaker":"角色名或 unknown","evidence":"label/vocative/action/pronoun/none",'
        '"reason":"不超过 40 字依据","speaker_conf":0.0}]',
    ]
    return [
        {
            "role": "system",
            "content": ESCALATE_SYSTEM_PROMPT
            + "\n本次会给你多条待复核台词，请逐条判断并一次性输出数组。",
        },
        {"role": "user", "content": "\n".join(lines)},
    ]


def recheck_with_escalate_batched(
    records: list[dict[str, Any]],
    client: Any,
    *,
    roster: Sequence[str] = (),
    aliases: Mapping[str, str] | None = None,
    traits: Mapping[str, str] | None = None,
    ref_paragraphs: Sequence[str] = (),
    max_targets: int = ESCALATE_MAX_TARGETS,
    batch_size: int = ESCALATE_BATCH_SIZE,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """批量版二审：一块一次请求，显著压缩调用次数与耗时。"""
    say = log or (lambda _m: None)
    stats = {"candidates": 0, "calls": 0, "filled": 0, "overrode": 0, "skipped": 0, "batches": 0}
    targets = select_escalate_targets(records, max_targets=max_targets)
    stats["candidates"] = len(targets)
    blocks = group_escalate_targets(targets, batch_size=batch_size)
    stats["batches"] = len(blocks)

    for block in blocks:
        ref_text = ""
        if ref_paragraphs:
            center = block[len(block) // 2]
            ref_text = ref_window_for(ref_paragraphs, center, len(records))
        try:
            raw = client.complete(
                build_escalate_batch_messages(records, block, roster, aliases, traits, ref_text=ref_text)
            )
            stats["calls"] += 1
        except Exception as exc:  # noqa: BLE001 - 二审失败不影响一审结果
            stats["skipped"] += len(block)
            say(f"[二审] 批量调用失败（{len(block)} 条）：{exc}")
            continue

        payload = extract_json(raw)
        items = payload if isinstance(payload, list) else payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            stats["skipped"] += len(block)
            continue

        by_id = {
            str(item.get("id")): item
            for item in items
            if isinstance(item, dict) and item.get("id") is not None
        }
        missing: list[int] = []
        for idx in block:
            rec = records[idx]
            item = by_id.get(str(rec.get("id")))
            if item is None:
                missing.append(idx)
                continue
            was_known = isinstance(rec.get("speaker"), str) and rec["speaker"] not in ("", "unknown")
            neighbors = [
                str(records[j].get("text") or "")
                for j in range(max(0, idx - 6), min(len(records), idx + 7))
                if j != idx
            ]
            info = apply_escalate_item(
                rec, item, aliases=aliases, roster=roster, neighbor_texts=neighbors
            )
            if info["applied"]:
                if was_known:
                    stats["overrode"] += 1
                else:
                    stats["filled"] += 1
                say(f"[二审] {rec.get('id')} -> {info['speaker']}（{str(item.get('reason'))[:24]}）")

        # 模型偶尔漏返个别 id：这些小批重试一次（仍一次请求），避免白丢
        if missing:
            try:
                raw2 = client.complete(
                    build_escalate_batch_messages(records, missing, roster, aliases, traits, ref_text=ref_text)
                )
                stats["calls"] += 1
                payload2 = extract_json(raw2)
                items2 = payload2 if isinstance(payload2, list) else (
                    payload2.get("results") if isinstance(payload2, dict) else None
                )
                by_id2 = {
                    str(it.get("id")): it
                    for it in (items2 or [])
                    if isinstance(it, dict) and it.get("id") is not None
                }
                for idx in missing:
                    rec = records[idx]
                    item = by_id2.get(str(rec.get("id")))
                    if item is None:
                        stats["skipped"] += 1
                        continue
                    was_known = isinstance(rec.get("speaker"), str) and rec["speaker"] not in ("", "unknown")
                    neighbors = [
                        str(records[j].get("text") or "")
                        for j in range(max(0, idx - 6), min(len(records), idx + 7))
                        if j != idx
                    ]
                    info = apply_escalate_item(
                        rec, item, aliases=aliases, roster=roster, neighbor_texts=neighbors
                    )
                    if info["applied"]:
                        stats["overrode" if was_known else "filled"] += 1
                        say(f"[二审/重试] {rec.get('id')} -> {info['speaker']}")
            except Exception:  # noqa: BLE001
                stats["skipped"] += len(missing)
    propagate_continuation_speakers(records)
    return stats


def escalate_configured() -> bool:
    return all((os.environ.get(k) or "").strip() for k in
               ("ESCALATE_BASE_URL", "ESCALATE_API_KEY", "ESCALATE_MODEL"))


def make_escalate_client() -> Any:
    """可选独立强模型：配了 ESCALATE_* 就用它，否则复用主模型配置。"""
    base = (os.environ.get("ESCALATE_BASE_URL") or "").strip()
    key = (os.environ.get("ESCALATE_API_KEY") or "").strip()
    model = (os.environ.get("ESCALATE_MODEL") or "").strip()
    if base and key and model:
        return ChatClient(
            LLMConfig(base_url=base.rstrip("/"), api_key=key, model=model, temperature=0.0, timeout=120),
            thinking=True,
        )
    return ChatClient(LLMConfig.from_env(), thinking=True)


# -----------------------------
# Phase 2：纯中文强模型二审（--escalate-review）
# -----------------------------




def select_escalate_targets(
    records: Sequence[Mapping[str, Any]],
    max_targets: int = ESCALATE_MAX_TARGETS,
) -> list[int]:
    """二审触发集：只挑残余 unknown 的说话句。

    2026-12-06 收紧（⑤）：不再送 needs_review —— 既然「只补不改」已禁止改判已知角色，
    送 needs_review 只会白烧 API 并占满 max_targets 名额。
    """
    out: list[int] = []
    for i, rec in enumerate(records):
        if rec.get("type") not in ("dialogue", "inner"):
            continue
        if is_manual(rec):
            continue
        speaker = rec.get("speaker")
        known = isinstance(speaker, str) and speaker not in ("", "unknown")
        if not known:
            out.append(i)
        if len(out) >= max_targets:
            break
    return out


def build_escalate_messages(
    records: Sequence[Mapping[str, Any]],
    index: int,
    roster: Sequence[str],
    aliases: Mapping[str, str] | None = None,
    traits: Mapping[str, str] | None = None,
    context: int = ESCALATE_CONTEXT,
) -> list[dict[str, str]]:
    if traits:
        roster_text = "、".join(
            f"{name}（{traits[name]}）" if name in traits else name for name in roster
        )
    else:
        roster_text = "、".join(roster) if roster else "（无）"
    lines = [f"【已知角色】{roster_text}"]
    if aliases:
        lines.append("【本章称谓对照】" + "，".join(f"{k}={v}" for k, v in sorted(aliases.items())))
    lines += ["", "【剧情上下文】带 >>> 的行是待复核台词："]
    start, end = _escalate_window(records, index, index, context)
    for j in range(start, end):
        rec = records[j]
        spk = rec.get("speaker")
        tag = ""
        if j != index and isinstance(spk, str) and spk not in ("", "unknown"):
            tag = f"（已定：{spk}）"
        mark = ">>> " if j == index else "    "
        lines.append(f"{mark}{rec.get('text')}{tag}")
    lines += [
        "",
        "【输出格式】",
        '{"speaker":"角色名或 unknown","evidence":"...","reason":"...","speaker_conf":0.0}',
    ]
    return [{"role": "system", "content": ESCALATE_SYSTEM_PROMPT}, {"role": "user", "content": "\n".join(lines)}]


def apply_escalate_item(
    record: dict[str, Any],
    item: Mapping[str, Any],
    *,
    aliases: Mapping[str, str] | None = None,
    roster: Sequence[str] = (),
    neighbor_texts: Sequence[str] = (),
    min_conf: float = 0.6,
) -> dict[str, Any]:
    """把二审结论写回；返回审计信息。人工记录永不覆盖。

    二审的定位是「只补 unknown 的安全救援」，因此比一审更严：
    1. name 白名单：roster 非空时，名字必须在正名/别名表里（防「金发男」幽灵角色）；
    2. 只补不改：已知说话人一律不动（不覆盖成别人，也不抹成 unknown）；
    3. 证据硬校验：label/vocative/action 必须能在一审原文/邻句里验证（不轻信自报）。
    """
    info = {"applied": False, "reason": "", "speaker": None}
    if is_manual(record):
        info["reason"] = "manual_protected"
        return info
    name = clean_speaker(item.get("speaker"))
    if not name:
        info["reason"] = "unknown"
        return info
    if aliases and name in aliases:
        name = aliases[name]
    variants = tuple(a for a, c in (aliases or {}).items() if c == name and a != name)
    if roster and name not in roster and name not in variants:
        info["reason"] = f"not_in_roster({name})"
        return info
    evidence = normalize_evidence(item.get("evidence"))
    conf = _clamp_conf(item.get("speaker_conf"), default=0.6)
    if evidence == "none":
        info["reason"] = "evidence_none"
        return info
    if conf < min_conf:
        info["reason"] = f"low_conf({conf:.2f})"
        return info
    old = record.get("speaker")
    if isinstance(old, str) and old not in ("", "unknown"):
        if old == name:
            info["reason"] = "agree"
        else:
            info["reason"] = f"would_override({old}->{name})"
        return info
    ok, why = verify_evidence(
        evidence or "pronoun",
        name,
        own_text=str(record.get("text") or ""),
        neighbor_texts=list(neighbor_texts),
        roster=list(roster),
        variants=variants,
    )
    if not ok:
        info["reason"] = f"evidence_failed({why})"
        return info
    record["speaker"] = name
    record["speaker_conf"] = conf
    record["evidence"] = evidence or "pronoun"
    record.pop("llm_speaker_unknown", None)
    record.pop("attr_candidate", None)
    record["escalate_reviewed"] = True
    record["escalate_reason"] = str(item.get("reason") or "")[:80]
    record["needs_review"] = True
    info["applied"] = True
    info["speaker"] = name
    return info


def recheck_with_escalate(
    records: list[dict[str, Any]],
    client: Any,
    *,
    roster: Sequence[str] = (),
    aliases: Mapping[str, str] | None = None,
    traits: Mapping[str, str] | None = None,
    max_targets: int = ESCALATE_MAX_TARGETS,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    say = log or (lambda _m: None)
    stats = {"candidates": 0, "calls": 0, "filled": 0, "overrode": 0, "skipped": 0}
    targets = select_escalate_targets(records, max_targets=max_targets)
    stats["candidates"] = len(targets)
    for idx in targets:
        try:
            raw = client.complete(build_escalate_messages(records, idx, roster, aliases, traits))
            stats["calls"] += 1
        except Exception as exc:  # noqa: BLE001 - 二审失败不影响一审结果
            stats["skipped"] += 1
            say(f"[二审] {records[idx].get('id')} 调用失败：{exc}")
            continue
        payload = extract_json(raw)
        if not isinstance(payload, dict):
            stats["skipped"] += 1
            continue
        was_known = isinstance(records[idx].get("speaker"), str) and records[idx]["speaker"] not in ("", "unknown")
        neighbors = [
            str(records[j].get("text") or "")
            for j in range(max(0, idx - 6), min(len(records), idx + 7))
            if j != idx
        ]
        info = apply_escalate_item(
            records[idx], payload, aliases=aliases, roster=roster, neighbor_texts=neighbors
        )
        if info["applied"]:
            if was_known:
                stats["overrode"] += 1
            else:
                stats["filled"] += 1
            say(f"[二审] {records[idx].get('id')} -> {info['speaker']}"
                f"（{records[idx].get('escalate_reason', '')[:24]}）")
    propagate_continuation_speakers(records)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="novel2audiobook · LLM 上下文补标（OpenAI 兼容接口）"
    )
    parser.add_argument("input", type=Path, help="输入 script.jsonl")
    parser.add_argument("-o", "--output", type=Path, default=None, help="输出路径（默认原地覆盖）")
    parser.add_argument("--cast", type=Path, default=None, help="可选 cast.json，用于补全角色名单")
    parser.add_argument(
        "--window-before", type=int, default=DEFAULT_WINDOW_BEFORE,
        help=f"上下文窗口：向前取多少行（默认 {DEFAULT_WINDOW_BEFORE}）",
    )
    parser.add_argument(
        "--window-after", type=int, default=DEFAULT_WINDOW_AFTER,
        help=f"上下文窗口：向后取多少行（默认 {DEFAULT_WINDOW_AFTER}）",
    )
    parser.add_argument(
        "--window", type=int, default=None,
        help="[已弃用] 对称窗口，等价于同时设置 before/after",
    )
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH, help="每批条数")
    parser.add_argument(
        "--aliases", type=Path, default=None,
        help="章级称谓对照 JSON（{\"aliases\":{\"少女\":\"爱蜜莉雅\"}}）；配合 --build-aliases 时是输出路径",
    )
    parser.add_argument(
        "--alias-max-chars", type=int, default=ALIAS_MAX_CHARS,
        help="别名扫描的正文上限（默认 16000，整章；超过则首/中/尾三段采样）",
    )
    parser.add_argument(
        "--build-aliases", action="store_true",
        help="先花一次调用抽出本章代称映射，写入 --aliases 指定的文件，再开始逐句补标",
    )
    parser.add_argument(
        "--evidence-gate", choices=EVIDENCE_GATE_MODES, default="enforce",
        help="证据闸门：enforce（默认，验不过退回 unknown）/ warn（只记录）/ off（旧逻辑）",
    )
    parser.add_argument(
        "--active-hint", action="store_true",
        help="注入「近期活跃角色」提示（默认关闭：实测会把新出场角色硬套进旧名单，错配上升）",
    )
    parser.add_argument(
        "--no-block-recheck", action="store_true",
        help="不对「连续无名对话块」做二次复核（默认会复核）",
    )
    parser.add_argument(
        "--block-min-len", type=int, default=3,
        help="对话块复核的最小块长（默认 3；设 2 会把双句对白也送复核，用于 A/B）",
    )
    parser.add_argument("--redo", action="store_true", help="重跑已由 LLM 处理过的记录")
    parser.add_argument(
        "--include-narration",
        action="store_true",
        help="把全部旁白送去核验（最全，但调用量翻倍）",
    )
    parser.add_argument(
        "--narration-hint",
        action="store_true",
        help="只把含「心里/暗道/觉得/难道/莫非」等线索词的旁白送去核验（便宜，覆盖常见无引号独白）",
    )
    parser.add_argument(
        "--min-conf-pronoun", type=float, default=DEFAULT_MIN_CONF_PRONOUN,
        help="只对 pronoun 证据生效的置信度阈值（默认 0.6；保守档建议与 --min-conf 同设 0.7）",
    )
    parser.add_argument(
        "--min-conf", type=float, default=DEFAULT_MIN_CONF,
        help=f"说话人置信度闸门：低于此值自动降级为 unknown（默认 {DEFAULT_MIN_CONF}，设 0 关闭）",
    )
    parser.add_argument(
        "--trust-high-conf-label", action="store_true",
        help="label 证据被规则否决但 conf>=0.9 时仍采纳（标 needs_review，实验性）",
    )
    parser.add_argument(
        "--traits-filter", action="store_true",
        help="C2：只注入本章可能出场的角色 traits（四合一匹配；traits<=阈值时自动跳过）",
    )
    parser.add_argument(
        "--traits-filter-threshold", type=int, default=TRAITS_FILTER_THRESHOLD,
        help=f"traits 数超过该值才启用动态过滤（默认 {TRAITS_FILTER_THRESHOLD}）",
    )
    parser.add_argument(
        "--escalate-review", action="store_true",
        help="纯中文强模型二审：对残余 unknown / needs_review 用 ESCALATE_* 独立复核（默认关）",
    )
    parser.add_argument(
        "--ref-text", type=Path, default=None,
        help="外语原文（任意语种，UTF-8/GBK/SJIS 自动探测）；给了才做 T2 复核，不给零影响",
    )
    parser.add_argument(
        "--no-thinking", action="store_true",
        help="关闭模型隐式思考（默认已关；保留兼容，等价于默认）",
    )
    parser.add_argument(
        "--thinking", action="store_true",
        help="打开模型隐式思考（更慢更贵；难例/调试用，默认关）",
    )
    parser.add_argument("--dry-run", action="store_true", help="只打印首批 prompt，不调用接口")
    args = parser.parse_args(argv)
    if args.thinking:
        os.environ["ATTR_ENABLE_THINKING"] = "1"
    elif args.no_thinking:
        os.environ["ATTR_ENABLE_THINKING"] = "0"

    if not args.input.exists():
        print(f"错误：找不到输入文件 {args.input}", file=sys.stderr)
        return 1

    records = load_jsonl(args.input)
    roster_extra = load_roster_from_cast(args.cast)

    if args.dry_run:
        targets = select_targets(
            records,
            redo=args.redo,
            include_narration=args.include_narration,
            narration_hint=args.narration_hint,
        )
        batches = build_batches(targets, batch_size=args.batch)
        if not batches:
            print("[dry-run] 没有需要补标的记录。")
            return 0
        dry_aliases = load_aliases(args.aliases)
        for _alias, _canon in load_cast_aliases(args.cast).items():
            dry_aliases.setdefault(_alias, _canon)
        dry_traits = load_traits_from_cast(args.cast)
        if args.traits_filter:
            before = len(dry_traits)
            dry_traits = filter_traits_for_chapter(
                dry_traits,
                records,
                cast_aliases=load_cast_aliases(args.cast),
                chapter_aliases=dry_aliases,
                threshold=args.traits_filter_threshold,
            )
            print(f"[dry-run][traits] 注入 {len(dry_traits)}/{before} 条")
        print(
            build_user_prompt(
                records,
                batches[0],
                collect_roster(records, roster_extra),
                window_before=args.window_before,
                window_after=args.window_after,
                window=args.window,
                aliases=dry_aliases or None,
                traits=dry_traits or None,
            )
        )
        return 0

    try:
        config = LLMConfig.from_env()
    except ConfigError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    client = ChatClient(config)
    started = time.monotonic()
    traits = load_traits_from_cast(args.cast)
    aliases = load_aliases(args.aliases)
    # 把 cast.json 的别名并进来（不覆盖本章已抽出的映射），避免模型返回「小哥」这类昵称
    for _alias, _canon in load_cast_aliases(args.cast).items():
        aliases.setdefault(_alias, _canon)
    if args.build_aliases:
        alias_path = args.aliases or (args.output or args.input).with_suffix(".aliases.json")
        roster_for_scan = collect_roster(records, roster_extra)
        found = scan_aliases(records, client, roster_for_scan, max_chars=args.alias_max_chars)
        if found:
            aliases.update(found)
            save_aliases(alias_path, aliases)
            print(f"[称谓] 抽取 {len(found)} 条代称 -> {alias_path}")
        else:
            print("[称谓] 本章没抽出代称映射，跳过。")

    if args.traits_filter:
        before = len(traits)
        traits = filter_traits_for_chapter(
            traits,
            records,
            cast_aliases=load_cast_aliases(args.cast),
            chapter_aliases=aliases,
            threshold=args.traits_filter_threshold,
        )
        print(
            f"[traits] 注入 {len(traits)}/{before} 条"
            f"（阈值 {args.traits_filter_threshold}，过滤掉 {before - len(traits)} 条）"
        )

    stats = attribute_records(
        records,
        client,
        window_before=args.window_before,
        window_after=args.window_after,
        window=args.window,
        batch_size=args.batch,
        redo=args.redo,
        include_narration=args.include_narration,
        narration_hint=args.narration_hint,
        min_conf=args.min_conf,
        min_conf_pronoun=args.min_conf_pronoun,
        trust_high_conf_label=args.trust_high_conf_label,
        roster_extra=roster_extra,
        aliases=aliases,
        traits=traits,
        evidence_gate=args.evidence_gate,
        active_hint=args.active_hint,
        recheck_blocks=not args.no_block_recheck,
        block_min_len=args.block_min_len,
        meta={
            "prompt_ver": PROMPT_VERSION,
            "model": config.model,
            "temperature": config.temperature,
            "evidence_gate": args.evidence_gate,
        },
        log=print,
    )

    # 二审：纯中文强模型仲裁（需要 ESCALATE_*；默认关，不破坏封板基线）
    if args.escalate_review:
        if not escalate_configured():
            print("[二审] 未配置 ESCALATE_*，跳过。")
        else:
            esc_client = make_escalate_client()
            ref_paras = load_ref_paragraphs(args.ref_text) if args.ref_text else []
            esc = recheck_with_escalate_batched(
                records, esc_client,
                roster=collect_roster(records, roster_extra),
                aliases=aliases, traits=traits, log=print,
                ref_paragraphs=ref_paras,
            )
            if esc_client is not client:
                for key in ("calls", "prompt_tokens", "completion_tokens", "total_tokens"):
                    client.usage[key] = client.usage.get(key, 0) + esc_client.usage.get(key, 0)
            print(f"[二审] 候选 {esc['candidates']}｜批次 {esc['batches']}｜调用 {esc['calls']}｜"
                  f"补出 {esc['filled']}｜改判 {esc['overrode']}｜跳过 {esc['skipped']}")

    # T2：给了原文才做，缺原文/读不出就静默跳过（纯中文结果照常保存）
    if args.ref_text:
        paragraphs = load_ref_paragraphs(args.ref_text)
        if not paragraphs:
            print(f"[T2] 原文读不出或为空（{args.ref_text}），跳过复核。")
        else:
            ref_client = make_escalate_client()
            t2 = recheck_with_ref_text(
                records,
                ref_client,
                paragraphs,
                roster=collect_roster(records, roster_extra),
                aliases=aliases,
                traits=traits,
                log=print,
            )
            if ref_client is not client:
                for key in ("calls", "prompt_tokens", "completion_tokens", "total_tokens"):
                    client.usage[key] = client.usage.get(key, 0) + ref_client.usage.get(key, 0)
            print(
                f"[T2] 候选 {t2['candidates']} 条｜调用 {t2['calls']}｜"
                f"补出 {t2['filled']}｜改判 {t2['overrode']}｜跳过 {t2['skipped']}"
            )

    output = args.output or args.input
    # 二审/T2 用的是独立客户端，其 usage 已合并进 client.usage；这里取最终值
    usage = dict(client.usage) or (stats.get("usage") or {})
    if usage.get("calls"):
        for rec in records:
            meta_obj = rec.get("attr_meta")
            if isinstance(meta_obj, dict):
                meta_obj["usage"] = dict(usage)
    save_jsonl(records, output)

    print(
        f"[完成] 目标 {stats['targets']} 条 / {stats['batches']} 批，"
        f"实际改动 {stats['applied_records']} 条，失败批次 {stats['failed_batches']} 个"
    )
    if stats["evidence_rejected"]:
        print(f"[证据闸门] {stats['evidence_rejected']} 条证据核对不通过，已退回 unknown。")
    if stats["needs_review"]:
        print(f"[待复核] {stats['needs_review']} 条仅有代词证据，已标记 needs_review。")
    if stats.get("rechecked_applied"):
        print(f"[对话块复核] 从连续无名对话里补判出 {stats['rechecked_applied']} 条。")
    print(f"[覆盖率] 说话人已知比例 = {stats['speaker_coverage']:.1%}（人工记录 {stats['skipped_manual']} 条已跳过）")
    if usage.get("calls"):
        elapsed = time.monotonic() - started
        print(
            f"[usage] 调用 {usage['calls']} 次｜输入 {usage['prompt_tokens']} tokens｜"
            f"输出 {usage['completion_tokens']} tokens｜耗时 {elapsed:.1f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
