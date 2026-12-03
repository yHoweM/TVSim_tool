#!/usr/bin/env python3
"""Scan prose for defensive and AI-writing tells. Read-only."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    ("P1", "反复免责声明", re.compile(r"并不声称|不意味着|并非.*?而是|we do not claim|this does not mean", re.I)),
    ("P2", "让步+回收", re.compile(r"虽然.{0,80}?但是|尽管.{0,80}?但|然而.{0,40}?仍需", re.I)),
    ("P3", "模糊限定", re.compile(r"在一定程度上|某种程度上|有望|具有一定的|可能具有|to some extent|somewhat|relatively", re.I)),
    ("P4", "无信息量引导", re.compile(r"值得注意的是|需要注意的是|众所周知|据我们所知|it is worth noting|as we all know", re.I)),
    ("P5", "未来工作塞正文", re.compile(r"未来工作将|后续工作将|future work will", re.I)),
    ("P6", "自我贬低", re.compile(r"我们承认|受限于作者能力|较为初步|admit that|preliminary work", re.I)),
    ("P7", "意图式贡献", re.compile(r"本文旨在|本文尝试|本文希望|我们希望|attempts? to explore|aims? to", re.I)),
    ("P8", "软要求", re.compile(r"尽量|尽可能|原则上|如果条件允许|建议支持|should be able to|where possible", re.I)),
    ("P9", "重复非目标", re.compile(r"暂不支持|本版本不支持|not supported in this version", re.I)),
    ("A1", "不是X而是Y", re.compile(r"不是.{1,30}?而是|不仅仅是.{1,30}?而是|not just .{1,40}? but", re.I)),
    ("A2", "空泛金句", re.compile(r"标志着.{0,30}?重要|迈出了重要一步|为.{0,30}?提供了新的思路|pivotal moment|testament to", re.I)),
    ("A3", "三步铺垫", re.compile(r"近年来.{0,80}?随着|随着.{0,80}?日益重要|in recent years.{0,100}?increasingly", re.I)),
    ("A6", "强行三项", re.compile(r"高效.{0,6}可靠.{0,6}可扩展|速度.{0,6}功耗.{0,6}面积|innovation.{0,30}insights", re.I)),
    ("A11", "AI高频词", re.compile(r"赋能|抓手|生态闭环|state-of-the-art|leverage|seamless|robust solution|showcase|underscore", re.I)),
    ("A13", "模糊归因", re.compile(r"专家认为|研究表明|普遍认为|experts believe|studies show", re.I)),
    ("A19", "聊天残留", re.compile(r"希望对你有帮助|让我们深入了解|综上所述，我们可以|let me know if|dive into|hope this helps", re.I)),
    ("A20", "截断式免责", re.compile(r"由于资料有限|受限于篇幅|due to limited (data|space|sources)", re.I)),
]


def scan(text: str) -> list[tuple[int, str, str, str]]:
    hits: list[tuple[int, str, str, str]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for code, label, pattern in PATTERNS:
            for match in pattern.finditer(line):
                hits.append((lineno, code, label, match.group(0).strip()))
    return hits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", help="Text file to scan; reads stdin when omitted")
    args = parser.parse_args()

    if args.path:
        text = Path(args.path).read_text(encoding="utf-8")
        source = args.path
    else:
        text = sys.stdin.read()
        source = "<stdin>"

    hits = scan(text)
    print(f"# {source}: {len(hits)} hit(s)")
    for lineno, code, label, snippet in hits:
        print(f"{lineno:>5}  {code:<3} {label:<12} {snippet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
