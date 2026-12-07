"""EPUB → 正文 txt（剥目录/导航页/封面），供 script.py 使用。

用法：
    python tools/epub2txt.py <book.epub> <out.txt>

与旧临时脚本的区别：
1. 跳过 OPF 里 properties 含 nav 的项、href 命中 nav/toc/contents 的文档；
2. 跳过正文开头像目录的页面（「目录/Contents」标题，或过半是「1 xxx」短行）；
3. 跳过封面/版权页（正文过短、或整页只有短行）。
"""

from __future__ import annotations

import html
import re
import sys
import zipfile
from pathlib import Path

_TOC_HINT = re.compile(r"^\s*(目录|目錄|contents|table of contents)\s*$", re.I)
_NUMBERED = re.compile(r"^\s*(\d{1,3}|[①-⑳]|[一二三四五六七八九十]{1,3})[\s、.．:：]")
_META_HINT = re.compile(
    r"(制作信息|制作說明|扫图|掃圖|录入|錄入|图源|圖源|转自|轉自|轻之国度|輕之國度|天使动漫|天使動漫|"
    r"仅供个人|僅供個人|请勿用于商业|請勿用於商業|epub|EPUB)"
)


def strip_tags(xhtml: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?</\1>", "", xhtml)
    text = re.sub(r"(?i)</p\s*>|<br\s*/?>|</div\s*>|</h[1-6]\s*>|</li\s*>", "\n", text)
    text = re.sub(r"(?s)<[^>]+>", "", text)
    text = html.unescape(text)
    lines = [re.sub(r"[ \t\u3000]+", " ", l).strip() for l in text.splitlines()]
    return "\n".join(l for l in lines if l)


def looks_like_toc(text: str) -> bool:
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines:
        return True
    head = "\n".join(lines[:3])
    if _TOC_HINT.search(lines[0] if lines else ""):
        return True
    numbered = sum(1 for l in lines if _NUMBERED.match(l))
    short = sum(1 for l in lines if len(l) <= 24)
    if numbered >= 5 and numbered / len(lines) > 0.4:
        return True
    if numbered >= 8 and short / len(lines) > 0.8:
        return True
    if sum(1 for l in lines if _META_HINT.search(l)) >= 2:
        return True  # 制作信息/扫图/录入 等版权页
    if len("\n".join(lines)) < 120:
        return True  # 封面/版权/空白页
    return False


def extract(epub: Path) -> tuple[str, list[str]]:
    with zipfile.ZipFile(epub) as z:
        names = z.namelist()
        opf = next((n for n in names if n.lower().endswith(".opf")), None)
        docs: list[tuple[str, str]] = []
        if opf:
            opf_text = z.read(opf).decode("utf-8", "replace")
            manifest: dict[str, tuple[str, str]] = {}
            for m in re.finditer(r"<item\b([^>]+)>", opf_text):
                attrs = m.group(1)
                idm = re.search(r'id="([^"]+)"', attrs)
                hrefm = re.search(r'href="([^"]+)"', attrs)
                propm = re.search(r'properties="([^"]*)"', attrs)
                if idm and hrefm:
                    manifest[idm.group(1)] = (hrefm.group(1), propm.group(1) if propm else "")
            base = str(Path(opf).parent).replace("\\", "/")
            for sid in re.findall(r'<itemref[^>]+idref="([^"]+)"', opf_text):
                href, props = manifest.get(sid, ("", ""))
                if not href or "nav" in props:
                    continue
                path = re.sub(r"/+", "/", f"{base}/{href}" if base and base != "." else href)
                if path in names:
                    docs.append((path, href))
        if not docs:
            docs = [(n, n) for n in names if n.lower().endswith((".xhtml", ".html", ".htm"))]

        kept: list[str] = []
        skipped: list[str] = []
        for path, href in docs:
            if re.search(r"(nav|toc|contents|cover)\.x?html?$", href, re.I):
                skipped.append(path)
                continue
            try:
                text = strip_tags(z.read(path).decode("utf-8", "replace"))
            except Exception:
                skipped.append(path)
                continue
            if looks_like_toc(text):
                skipped.append(path)
                continue
            kept.append(text)
    return "\n\n".join(kept), skipped


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("用法：python tools/epub2txt.py <book.epub> <out.txt>", file=sys.stderr)
        return 2
    src, out = Path(argv[0]), Path(argv[1])
    text, skipped = extract(src)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"chars={len(text)} 跳过文档={len(skipped)} -> {out}")
    print("前 3 行：")
    for line in [l for l in text.splitlines() if l.strip()][:3]:
        print("  ", line[:50])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
