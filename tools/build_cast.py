"""Stage 0：扫几章正文，自动产出 cast.json 草案（角色 / 别名 / 性别 / traits / 音色）。

用法（VPrj 根目录）：
    python tools/build_cast.py --dir book --pattern "web_ep*.txt" --limit 3 \
        --base-cast cast/arc1.json -o cast/arc1.draft.json

设计要点：
- 只做「草案」：输出带 _meta 与 _archetype_hint，供人 2 分钟核对；
- 音色分配基于真实音色池（中文女声 sid 3–101、中文男声仅 sid 102）；
- 已有 cast（--base-cast）里的音色、traits 与扩展字段（`backend` / `style` / `pitch` /
  `ref_audio` 等）一律继承，不被覆盖；`narrator` 也原样继承（不再强制改写为 sid:50）。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import attribute  # noqa: E402

NARRATOR_SID = 50
MALE_SID = 102  # 池里唯一的中文男声

FEMALE_POOLS: dict[str, list[int]] = {
    "child": [17, 18, 19, 33],
    "young": [12, 13, 14, 15, 16],
    "adult": [20, 21, 22, 26],
    "elder": [23, 24, 25, 34],
}
MALE_SPEED = {"child": 1.10, "young": 1.02, "adult": 0.96, "elder": 0.90}

EXTRACT_PROMPT = (
    "你在为中文小说有声书整理角色表。下面是一段正文，请找出其中**有台词或经常被点名**的角色，"
    "输出 JSON 数组，每项：\n"
    '{"name":"规范正名","aliases":["其他称呼"],"gender":"male/female/unknown",'
    '"age":"child/young/adult/elder/unknown","importance":"main/supporting/minor",'
    '"traits":"15~30 字的口癖与语气，不要复述剧情"}\n'
    "规则：只收具体的人或拟人角色；旁白/作者/无名路人不要；aliases 只收原文出现过的称呼；"
    "拿不准的 gender/age 填 unknown。只输出数组。"
)


def read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def truncate_head_tail(text: str, max_chars: int = 12000) -> str:
    """长章取首 + 中 + 尾三段，避免只取首尾漏掉中段角色（如第 4 卷的菲莉丝）。"""
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.45)
    mid = int(max_chars * 0.20)
    tail = max_chars - head - mid
    mid_start = max(head, (len(text) - mid) // 2)
    parts = [text[:head], text[mid_start : mid_start + mid], text[-tail:]]
    return "\n……\n".join(p for p in parts if p)


def collect_chunks(paths: Sequence[Path], max_chars: int, batch_chars: int) -> list[str]:
    chunks: list[str] = []
    buf: list[str] = []
    size = 0
    for path in paths:
        body = truncate_head_tail(read_text(path), max_chars)
        if size + len(body) > batch_chars and buf:
            chunks.append("\n\n".join(buf))
            buf, size = [], 0
        buf.append(body)
        size += len(body)
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def parse_characters(raw: str) -> list[dict[str, Any]]:
    data = attribute.extract_json(raw)
    if isinstance(data, Mapping):
        data = data.get("characters")
    if not isinstance(data, list):
        return []
    out: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or "").strip()
        if not name or len(name) > 20:
            continue
        aliases = [str(a).strip() for a in (item.get("aliases") or []) if str(a).strip()]
        out.append(
            {
                "name": name,
                "aliases": [a for a in dict.fromkeys(aliases) if a != name],
                "gender": str(item.get("gender") or "unknown").lower(),
                "age": str(item.get("age") or "unknown").lower(),
                "importance": str(item.get("importance") or "supporting").lower(),
                "traits": str(item.get("traits") or "").strip()[:40],
            }
        )
    return out


def merge_characters(groups: Sequence[Sequence[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    order = {"main": 3, "supporting": 2, "minor": 1}
    for group in groups:
        for char in group:
            name = char["name"]
            cur = merged.get(name)
            if cur is None:
                merged[name] = dict(char)
                continue
            cur["aliases"] = list(dict.fromkeys(cur["aliases"] + char["aliases"]))
            if order.get(char["importance"], 0) > order.get(cur["importance"], 0):
                cur["importance"] = char["importance"]
            if len(char.get("traits") or "") > len(cur.get("traits") or ""):
                cur["traits"] = char["traits"]
            for key in ("gender", "age"):
                if cur.get(key) in ("", "unknown") and char.get(key) not in ("", "unknown"):
                    cur[key] = char[key]
    return merged


def assign_voices(
    characters: Mapping[str, Mapping[str, Any]],
    base: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """按性别/年龄分池，避免撞 sid；base 里已有的角色原样继承音色。

    抽取出的名字若命中基础 cast 的别名（如「菜月昴」→「昴」），归并到基础角色，
    并把该名字并入其 aliases。
    """
    base_chars = dict((base or {}).get("characters") or {})
    alias_to_base: dict[str, str] = {}
    for base_name, meta in base_chars.items():
        alias_to_base[base_name] = base_name
        for alias in meta.get("aliases") or []:
            alias_to_base[str(alias)] = base_name

    canonical: dict[str, dict[str, Any]] = {}
    for name, char in characters.items():
        target = alias_to_base.get(name, name)
        if target != name and target in base_chars:
            extra = list(char.get("aliases") or [])
            if name not in extra:
                extra.append(name)
            merged_aliases = list(dict.fromkeys(list(base_chars[target].get("aliases") or []) + extra))
            base_chars[target] = {**base_chars[target], "aliases": merged_aliases}
            continue
        canonical[name] = char
    characters = canonical
    used: set[int] = {NARRATOR_SID}
    for meta in base_chars.values():
        m = re.search(r"sid:(\d+)", str(meta.get("voice") or ""))
        if m:
            used.add(int(m.group(1)))

    def pick_female(age: str) -> int:
        pool = FEMALE_POOLS.get(age if age in FEMALE_POOLS else "adult", FEMALE_POOLS["adult"])
        for sid in pool:
            if sid not in used:
                used.add(sid)
                return sid
        for sid in range(3, 102):
            if sid not in used:
                used.add(sid)
                return sid
        return pool[0]

    result: dict[str, dict[str, Any]] = {}
    counter = 0
    for name, char in characters.items():
        if name in base_chars:
            entry = dict(base_chars[name])
            entry["aliases"] = list(
                dict.fromkeys(list(entry.get("aliases") or []) + list(char.get("aliases") or []))
            )
            result[name] = entry
            continue
        gender = str(char.get("gender") or "unknown").lower()
        traits_text = str(char.get("traits") or "")
        presentation = str(
            char.get("voice_presentation") or char.get("presentation") or ""
        ).lower()
        if presentation not in ("male", "female"):
            presentation = gender if gender in ("male", "female") else "female"
        # 男娘/伪娘/女装/中性等：身份可能是男，但声线按女声更贴角色；只做候选标记，不联网猜
        if presentation == "male" and re.search(
            r"伪娘|男娘|女装|少女|中性|童声|可爱", traits_text
        ):
            presentation = "female"
        age = char.get("age") if char.get("age") in MALE_SPEED else "adult"
        if presentation == "male":
            speed = MALE_SPEED[age] + (0.02 * (counter % 3))
            voice = f"sid:{MALE_SID}"
            gain = 3.0
        else:
            sid = pick_female(age)
            voice = f"sid:{sid}"
            speed = {"child": 1.06, "young": 1.02, "adult": 0.98, "elder": 0.92}.get(age, 1.0)
            gain = 4.0
        counter += 1
        entry = {
            "aliases": char.get("aliases") or [],
            "voice": voice,
            "speed": round(speed, 2),
            "gain_db": gain,
            "traits": char.get("traits") or "",
            "_archetype_hint": f"{gender}_{age}",
        }
        if presentation != gender:
            entry["voice_presentation"] = presentation
        result[name] = entry

    # 基础 cast 里存在、但本次抽取没出现的角色也要保留（不能因为没进样本就丢音色）
    for base_name, meta in base_chars.items():
        result.setdefault(base_name, dict(meta))
    return result


def build_draft(
    chapters: Sequence[Path],
    *,
    base_cast: Path | None = None,
    max_chars: int = 12000,
    batch_chars: int = 35000,
    client: Any | None = None,
) -> dict[str, Any]:
    client = client or attribute.ChatClient(attribute.LLMConfig.from_env())
    base = json.loads(base_cast.read_text(encoding="utf-8-sig")) if base_cast and base_cast.exists() else None
    base_traits = {n: (m.get("traits") or "") for n, m in ((base or {}).get("characters") or {}).items()}

    roster = list((base or {}).get("characters") or {})
    roster_hint = (
        "\n\n【已有角色表】以下角色已存在，请直接使用这些规范名（不要另起新名）：\n"
        + "、".join(roster)
        if roster
        else ""
    )
    groups: list[list[dict[str, Any]]] = []
    for chunk in collect_chunks(chapters, max_chars, batch_chars):
        raw = client.complete(
            [
                {"role": "system", "content": EXTRACT_PROMPT + roster_hint},
                {"role": "user", "content": chunk},
            ]
        )
        groups.append(parse_characters(raw))

    merged = merge_characters(groups)
    voices = assign_voices(merged, base)
    base_chars = dict((base or {}).get("characters") or {})
    characters: dict[str, Any] = {}
    for name, meta in voices.items():
        inherited = base_chars.get(name)
        if inherited is not None:
            # 基础 cast 是人工定稿：原样保留全部字段（backend/style/pitch/ref_audio/gain_db…），
            # 只合并新抽到的别名与更长的 traits；绝不补默认 gain_db。
            entry = dict(inherited)
            entry["aliases"] = list(
                dict.fromkeys(list(entry.get("aliases") or []) + list(meta.get("aliases") or []))
            )
            traits = base_traits.get(name) or meta.get("traits") or entry.get("traits") or ""
            entry["traits"] = traits
            if not entry.get("voice"):
                entry["voice"] = meta.get("voice")
            entry.setdefault("speed", meta.get("speed", 1.0))
        else:
            entry = {
                "aliases": list(dict.fromkeys(list(meta.get("aliases") or []))),
                "voice": meta.get("voice"),
                "speed": meta.get("speed", 1.0),
                "gain_db": meta.get("gain_db", 4.0),
                "traits": base_traits.get(name) or meta.get("traits") or "",
                "_archetype_hint": meta.get("_archetype_hint")
                or (merged.get(name, {}) or {}).get("age", ""),
            }
        characters[name] = entry

    # narrator 也继承基础 cast（可能带 backend/style/gain_db），缺省才用 sherpa 旁白 sid
    narrator = dict(
        (base or {}).get("narrator")
        or {"voice": f"sid:{NARRATOR_SID}", "speed": 1.0, "gain_db": 7.8}
    )
    return {
        "narrator": narrator,
        "characters": characters,
        "_meta": {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "model": os.environ.get("OPENAI_MODEL", ""),
            "chapters": [p.name for p in chapters],
            "count": len(characters),
            "note": "草案：请人工核对重名/别名与主角 sid，再冻结为 cast/*.json",
        },
    }


def format_summary(draft: dict[str, Any]) -> list[str]:
    """摘要行；继承自 base cast 的角色可能没有 _archetype_hint。"""
    lines: list[str] = []
    for name, meta in (draft.get("characters") or {}).items():
        lines.append(
            f"  {name:16s} {str(meta.get('voice')):8s} "
            f"speed={meta.get('speed')} hint={meta.get('_archetype_hint', '')}"
        )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 0：自动生成 cast 草案")
    parser.add_argument("--dir", type=Path, default=Path("book"))
    parser.add_argument("--pattern", default="web_ep*.txt")
    parser.add_argument("--limit", type=int, default=3, help="读取前几章")
    parser.add_argument("--max-chars", type=int, default=12000, help="单章截断上限")
    parser.add_argument("--batch-chars", type=int, default=35000, help="每次请求的正文上限")
    parser.add_argument("--base-cast", type=Path, default=None)
    parser.add_argument("-o", "--out", type=Path, default=Path("cast/draft.json"))
    args = parser.parse_args(argv)

    files = sorted(p for p in args.dir.glob(args.pattern) if p.suffix == ".txt")[: args.limit]
    if not files:
        print("[错误] 没有匹配到输入章节", file=sys.stderr)
        return 2

    draft = build_draft(
        files, base_cast=args.base_cast, max_chars=args.max_chars, batch_chars=args.batch_chars
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(draft, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[完成] {args.out}  角色 {len(draft['characters'])} 个")
    print("\n".join(format_summary(draft)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
