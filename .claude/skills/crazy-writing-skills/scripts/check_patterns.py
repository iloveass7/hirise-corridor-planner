#!/usr/bin/env python3
"""List candidate AI-writing patterns in a text file (.md, .tex, .txt).

Usage: python check_patterns.py FILE [FILE ...]

Reports candidates with line numbers. Gives no score and no verdict about who
wrote the text. IDs refer to references/ai-signs.md and references/google-xyz.md.
Standard library only; never writes files or uses the network.
"""

import re
import sys
from pathlib import Path

# (ID, label, regex). Order is the order of the report: most serious first.
PATTERNS = [
    ("A41", "leaked chatbot markup",
     r"oaicite|oai_citation|contentReference\[|turn\d+(?:search|news|file|image)\d+|attributableIndex"
     r"|\[cite(?:_start)?(?::\s*\d+[\d, ]*)?\]|\[span_\d+\]|grok[-_](?:card|render)"
     r"|【\d+†[^】]*】|\[attached_file:\d+\]|\[web:\d+\]|ppl-ai-file-upload|:::writing"),
    ("A49", "chatbot tracking tag",
     r"utm_source=(?:chatgpt\.com|openai|copilot\.com)|referrer=grok\.com"),
    ("A30-A32", "placeholder",
     r"INSERT_\w+|\b20\d\d-xx-xx\b|example\.com/\w+"
     r"|(?i:\[(?:your|insert|add|describe|author|title|date|link|Y:|X:|Z:)[^\]]{0,60}\])"),
    ("A28", "chatbot chatter",
     r"\bI hope this helps\b|\bCertainly!|\bOf course!|\byou're absolutely right\b|\bWould you like me to\b"
     r"|\blet me know if\b|\bhere is an? (?:revised|rewritten|polished|draft)\b"),
    ("A102/A104", "model disclaimer",
     r"\bas an AI (?:language )?model\b|\bas a large language model\b|\blast (?:knowledge|training) update\b"),
    ("A1", "inflated significance",
     r"\b(?:is|stands as|serves as) a testament\b|\b(?:pivotal|crucial|vital|key) (?:role|moment)\b"
     r"|\bevolving landscape\b|\bsetting the stage\b|\bindelible mark\b|\bdeeply rooted\b|\bturning point\b"
     r"|\breflects? (?:a |the )?(?:broader|wider)\b"),
    ("A2", "shaped discussions",
     r"\b(?:shaped|sparked|generated|prompted) (?:\w+ ){0,2}(?:discussions?|debates?|conversations?)\b"),
    ("A6", "-ing tail",
     r",\s+(?:thereby |thus )?(?:highlighting|underscoring|emphasi[sz]ing|ensuring|reflecting|symboli[sz]ing"
     r"|contributing to|cultivating|fostering|encompassing|enhancing|showcasing|demonstrating|illustrating)\b"),
    ("A7", "vague connection", r"\bin (?:connection|association) with\b|\b(?:is|was|are|were) associated with\b"),
    ("A8", "vague attribution",
     r"\b(?:experts|observers|researchers|critics|scholars|many) (?:have )?(?:argued?|noted?|cited?|suggest(?:ed)?|believe)\b"
     r"|\bindustry reports\b|\bit is widely (?:known|believed|accepted)\b"),
    ("A9", "challenges formula", r"\bdespite (?:its|these|their|the)\b|\bfaces? (?:several|many|numerous) challenges\b"),
    ("A29", "general disclaimer",
     r"\b(?:it is|it's) (?:important|crucial|worth|essential) (?:to )?(?:note|noting|remember|mention(?:ing)?)\b"
     r"|\bbased on available information\b|\bdoes not by itself establish\b|\bshould not be confused with\b"
     r"|\bshould be (?:treated|understood|interpreted) as\b"),
    ("A13-A14", "negative parallelism",
     r"\bnot (?:only|just|merely|simply)\b[^.\n]{1,90}?(?:\bbut\b|;|\bit's\b|\bit is\b)"
     r"|\b(?:is|are|was)(?: not|n't) [^.,;\n]{1,60}[,;] (?:it's|it is|but)\b"),
    ("A15", "rather than", r"\brather than\b"),
    ("A12", "avoids is/are/has",
     r"\b(?:serves?|stands?|functions?|operates?) as an?\b|\bboasts?\b|\brefers to the\b|\brepresents an?\b"),
    ("A11", "AI vocabulary",
     r"\badditionally\b|\balign(?:s|ed|ing)? with\b|\bbolster(?:s|ed|ing)?\b|\bcrucial(?:ly)?\b|\bdeep dive\b"
     r"|\bdelv(?:e|es|ed|ing)\b|\benduring\b|\benhanc(?:e|es|ed|ing|ement)\b|\bfoster(?:s|ed|ing)?\b"
     r"|\bgarner(?:s|ed|ing)?\b|\bhighlight(?:s|ed|ing)?\b|\binterplay\b|\bintrica(?:te|cies)\b|\blandscape\b"
     r"|\bmeticulous(?:ly)?\b|\bpivotal\b|\brobust(?:ly|ness)?\b|\bshowcas(?:e|es|ed|ing)\b|\btapestry\b"
     r"|\btestament\b|\bunderscor(?:e|es|ed|ing)\b|\bvaluable\b|\bvibrant\b|\bleverag(?:e|es|ed|ing)\b"
     r"|\bmultifaceted\b|\bemphasi[sz](?:e|es|ed|ing)\b"),
    ("A101", "promotional", r"\bnestled\b|\bin the heart of\b|\bgroundbreaking\b|\brenowned\b|\bdiverse array\b|\bcommitment to\b"),
    ("A103", "section summary", r"(?:^|(?<=[.!?] ))(?:(?:In summary|In conclusion)\b,?|Overall,)"),
    ("A75/A77/A80", "letter formality",
     r"\bI hope this (?:message|email) finds you\b|\bI am writing to\b|\bI(?:'m| am| would be) happy to\b|\brespectfully\b"),
    ("A25", "emoji", r"[\U0001F300-\U0001FAFF✅❌✨⭐]"),
    ("A105", "em dash", r"—|(?<!-)---(?!-)"),
    ("A27", "curly quote", r"[‘’“”]"),
    ("X6", "wordy verb", r"\butili[sz](?:e|es|ed|ing)\b"),
]
PATTERNS[-1] = ("sec. 12", "stiff verb", PATTERNS[-1][2] + r"|\bauthored\b|\brelocated\b")

# Each regex stays case-insensitive except where case carries the signal.
CASE_SENSITIVE = {"A103", "A30-A32"}
COMPILED = [(i, l, re.compile(p, 0 if i in CASE_SENSITIVE else re.I)) for i, l, p in PATTERNS]
MAX_SHOWN = 6


def prose_lines(text, is_tex):
    """Yield (line number, text), skipping fenced code and front matter; TeX comments are removed."""
    in_fence = in_front = False
    for n, line in enumerate(text.splitlines(), 1):
        if n == 1 and line.strip() == "---":
            in_front = True
            continue
        if in_front:
            in_front = line.strip() != "---"
            continue
        if re.match(r"\s*(```|~~~)", line):
            in_fence = not in_fence
            continue
        if in_fence or re.fullmatch(r"\s*-{3,}\s*", line):
            continue
        if is_tex:
            line = re.sub(r"(?<!\\)%.*", "", line)
        elif line.lstrip().startswith("|"):
            line = re.sub(r"\|?\s*:?-{3,}:?\s*(?=\||$)", "|", line)
        yield n, line


def check(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = list(prose_lines(text, path.suffix.lower() == ".tex"))
    words = sum(len(re.findall(r"\b\w+\b", line)) for _, line in lines)
    print(f"{path}  ({words} words)")
    total = 0
    for pid, label, rx in COMPILED:
        hits = [(n, m.group(0).strip()) for n, line in lines for m in rx.finditer(line)]
        if not hits:
            continue
        total += len(hits)
        rate = f", {1000 * len(hits) / words:.1f} per 1000 words" if words >= 200 else ""
        print(f"\n[{pid}] {label}: {len(hits)}{rate}")
        for n, found in hits[:MAX_SHOWN]:
            print(f"  line {n}: {found[:80]}")
        if len(hits) > MAX_SHOWN:
            print(f"  ... {len(hits) - MAX_SHOWN} more")
    print(f"\n{total} candidates. Judge each in context: technical uses and real contrasts are fine.")
    print("Not checked: empty claims, missing evidence, structure, citation accuracy.\n")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 2
    status = 0
    for name in sys.argv[1:]:
        path = Path(name)
        if path.is_file():
            check(path)
        else:
            print(f"Not a file: {name}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
