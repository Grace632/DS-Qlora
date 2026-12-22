"""Lexical proxies and explicit citation audits shared with the archived QLoRA run."""
import argparse
import json
import os
import re
import statistics
from collections import Counter
from pathlib import Path

WORKS = {
    "T0262": "妙法蓮華經", "T0277": "佛說觀普賢菩薩行法經", "T0276": "無量義經",
    "T1509": "大智度論", "T1915": "修習止觀坐禪法要", "T1929": "四教義",
    "T1911": "摩訶止觀", "T0374": "大般涅槃經",
}
TITLES = {
    "T0262": ("妙法蓮華經", "妙法莲华经", "法華經", "法华经", "法華", "法华"),
    "T0276": ("無量義經", "无量义经"),
    "T0277": ("佛說觀普賢菩薩行法經", "佛说观普贤菩萨行法经", "觀普賢菩薩行法經",
              "观普贤菩萨行法经", "行法經", "行法经"),
    "T1509": ("大智度論", "大智度论", "智度論", "智度论"),
    "T1911": ("摩訶止觀", "摩诃止观"),
    "T1915": ("修習止觀坐禪法要", "修习止观坐禅法要", "小止觀", "小止观", "童蒙止觀", "童蒙止观"),
    "T1929": ("四教義", "四教义"),
    "T0374": ("大般涅槃經", "大般涅槃经", "涅槃經", "涅槃经"),
}


def normalize(text):
    return re.sub(r"\s+", "", text)


def load_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text("utf-8"))


def answer_metrics(rows, mode):
    answers = [row["models"][mode]["answer"] for row in rows]
    quotes = [q for row in rows for q in row["models"][mode].get("quoted_spans", [])]
    return {
        "questions": len(rows),
        "mean_answer_characters": round(sum(map(len, answers)) / max(len(answers), 1), 1),
        "citation_marker_rate": round(sum(
            row["models"][mode].get("citation_mentioned", False) for row in rows
        ) / max(len(rows), 1), 4),
        "quoted_spans": len(quotes),
        "exact_source_match_spans": sum(q.get("exact_source_match", False) for q in quotes),
        "exact_source_match_rate": round(sum(
            q.get("exact_source_match", False) for q in quotes
        ) / len(quotes), 4) if quotes else None,
    }


def scan_citations(rows, mode, originals):
    """Audit explicit 《经》原文：... citations and quoted spans against the eight works."""
    all_norm = normalize("".join(originals.values()))
    title_hits = {}
    explicit = Counter()
    spans = Counter()
    explicit_rows = []
    per_row = {}
    for row in rows:
        answer = row["models"][mode]["answer"]
        row_stat = {
            "explicit_total": 0, "explicit_in_cited": 0, "explicit_in_other": 0,
            "explicit_not_found": 0, "quoted_total": 0, "quoted_matched": 0,
            "citation_mentioned": bool(row["models"][mode].get("citation_mentioned", False)),
        }
        for match in re.finditer(r"《([^》]{1,30})》\s*(?:原文|經文|经文)\s*[：:]\s*([^\n]+)", answer):
            title, text = match.group(1), match.group(2).strip().strip("「」“”\"' ")
            work = next((w for w, aliases in TITLES.items() if any(a in title for a in aliases)), None)
            if work is None:
                explicit["unknown_title"] += 1
                continue
            qn = normalize(text)
            explicit["total"] += 1
            row_stat["explicit_total"] += 1
            in_cited = bool(qn) and qn in originals[work]
            in_any = bool(qn) and qn in all_norm
            explicit["exact_in_cited"] += in_cited
            explicit["exact_in_other"] += (not in_cited and in_any)
            explicit["not_found"] += (not in_cited and not in_any)
            row_stat["explicit_in_cited"] += in_cited
            row_stat["explicit_in_other"] += (not in_cited and in_any)
            row_stat["explicit_not_found"] += (not in_cited and not in_any)
            # longest prefix that occurs in the cited/whole corpus, to separate
            # truncation from outright fabrication
            lo, hi = 0, len(qn)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if (qn[:mid] and qn[:mid] in originals[work]) or (qn[:mid] and qn[:mid] in all_norm):
                    lo = mid
                else:
                    hi = mid - 1
            explicit_rows.append({
                "id": row["id"], "cited_work": work, "title": title, "text": text[:200],
                "length": len(qn), "exact_in_cited": in_cited, "exact_in_other": in_any and not in_cited,
                "not_found": not in_any, "prefix_match_chars": lo,
                "prefix_fraction": round(lo / max(len(qn), 1), 3),
            })
        # quoted spans, attributed to the nearest preceding title (or the first title in the answer)
        title_matches = []
        for match in re.finditer(r"《([^》]{1,30})》", answer):
            work = next((w for w, aliases in TITLES.items()
                         if any(a in match.group(1) for a in aliases)), None)
            if work:
                title_matches.append((match.start(), work))
        for match in re.finditer(r"[「『\"“]([^」』\"”]{8,})[」』\"”]", answer):
            qn = normalize(match.group(1))
            if not qn:
                continue
            prior = [w for pos, w in title_matches if pos < match.start()]
            cited = prior[-1] if prior else (title_matches[0][1] if title_matches else None)
            in_any = qn in all_norm
            in_cited = bool(cited) and qn in originals[cited]
            spans["total"] += 1
            spans["exact_in_cited"] += in_cited
            spans["exact_in_other"] += (in_any and not in_cited)
            spans["not_found"] += (not in_any)
            spans["no_cited_title"] += (cited is None)
            row_stat["quoted_total"] += 1
            row_stat["quoted_matched"] += in_any
        per_row[row["id"]] = row_stat
    return {
        "explicit": dict(explicit),
        "explicit_rows": explicit_rows,
        "quoted_spans": dict(spans),
        "per_row": per_row,
    }


