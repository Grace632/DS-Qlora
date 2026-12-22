"""Collect final-run numbers, lexical proxies, and citation-attribution audits."""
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


def data_distribution(folder):
    train = load_json(Path(folder) / "sft_5k_train.json", [])
    val = load_json(Path(folder) / "sft_v2_validation.json", [])
    test = load_json(Path(folder) / "sft_v2_test.json", [])
    by_work = Counter()
    for row in train:
        work = row.get("work")
        if work is None:
            # base V2 rows may carry no work; classify from title text if possible
            title = row.get("title") or ""
            work = next((w for w, t in WORKS.items() if t in title), "OTHER/OUT_OF_SCOPE")
        by_work[work] += 1
    return {
        "train_rows": len(train), "validation_rows": len(val), "test_rows": len(test),
        "train_by_work": dict(by_work.most_common()),
        "train_with_system_message": sum(
            any(m["role"] == "system" for m in row["messages"]) for row in train
        ),
        "train_no_system_message": sum(
            not any(m["role"] == "system" for m in row["messages"]) for row in train
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=".")
    args = parser.parse_args()
    run = Path(args.run_dir)
    metrics = load_json(run / "outputs/metrics/adapter_final_training.json", {})
    heldout = load_json(run / "outputs/evaluation/heldout_final.json", {})
    summary = load_json(run / "outputs/evaluation/summary_final.json", {})
    official = load_json(run / "outputs/evaluation/official30_base_vs_final.json")
    official_sys = load_json(run / "outputs/evaluation/official30_system_base_vs_final.json")
    originals = {
        work: normalize("".join(
            p.read_text("utf-8-sig") for p in (run / "data/raw/cbeta").glob(f"{work}_*.txt")
        ))
        for work in WORKS
    }

    eval_rows = load_json(run / "outputs/evaluation/base_vs_final.json", {}).get("results", [])
    audits = {}
    if eval_rows:
        for mode in ("base", "qlora"):
            audits[mode] = scan_citations(eval_rows, mode, originals)
    official_audit = {}
    if official and official.get("results"):
        for mode in ("base", "qlora"):
            official_audit[mode] = scan_citations(official["results"], mode, originals)

    gen = [json.loads(line) for line in (run / "data/sft/reviewed_5k.jsonl").read_text("utf-8").splitlines()]
    processed = None
    expand_log = run / "outputs/logs/expand_5k.log"
    if expand_log.exists():
        matches = re.findall(r"processed (\d+) accepted (\d+)",
                             expand_log.read_text("utf-8", errors="ignore"))
        if matches:
            processed = int(matches[-1][0])
    fragment = sum(
        1 for row in gen
        if row["quote"][-1] in "：:「『“，、"
        or row["quote"].count("「") != row["quote"].count("」")
        or row["quote"].count("“") != row["quote"].count("”")
    )

    adapter_path = run / "checkpoints/adapter_final/adapter_model.safetensors"
    adapter_bytes = adapter_path.stat().st_size if adapter_path.is_file() else None
    adapter_tensors = None
    trainable_parameters = None
    # Parse the public header without loading model weights on a GPU.
    import math
    with adapter_path.open('rb') as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
    header.pop('__metadata__', None)
    adapter_tensors = len(header)
    trainable_parameters = sum(math.prod(v["shape"]) for v in header.values())

    result = {
        "run": "runs/20261221-final",
        "adapter": {
            "bytes": adapter_bytes,
            "tensors": adapter_tensors,
            "trainable_parameters": trainable_parameters,
            "total_parameters": 15710036992,
            "trainable_percent": round(100 * trainable_parameters / 15710036992, 4)
            if trainable_parameters else None,
        },
        "training": {
            "optimizer_steps": metrics.get("training", {}).get("optimizer_steps"),
            "microbatches": metrics.get("checked_microbatches"),
            "train_rows": metrics.get("train_rows"),
            "validation_rows": metrics.get("validation_rows"),
            "train_runtime_seconds": metrics.get("trainer_metrics", {}).get("train_runtime"),
            "train_loss": metrics.get("trainer_metrics", {}).get("train_loss"),
            "num_input_tokens_seen": metrics.get("trainer_metrics", {}).get("num_input_tokens_seen"),
            "validation_losses": metrics.get("training", {}).get("validation_losses"),
            "peak_allocated_mib": metrics.get("training", {}).get("peak_allocated_mib"),
            "peak_reserved_mib": metrics.get("training", {}).get("peak_reserved_mib"),
            "config": metrics.get("config", {}),
            "adapter_saved": metrics.get("adapter_saved"),
        },
        "data": data_distribution(run / "data/sft"),
        "generated": {
            "rows": len(gen),
            "processed_candidates": processed,
            "fragment_quotes": fragment,
            "fragment_quote_rate": round(fragment / max(len(gen), 1), 4),
            "by_work": dict(Counter(row["work"] for row in gen).most_common()),
        },
        "heldout": heldout,
        "eval52": summary,
        "official30": {
            "base": answer_metrics(official["results"], "base") if official else None,
            "qlora": answer_metrics(official["results"], "qlora") if official else None,
            "system_base": answer_metrics(official_sys["results"], "base") if official_sys else None,
            "system_qlora": answer_metrics(official_sys["results"], "qlora") if official_sys else None,
            "citation_audit": official_audit,
        },
        "citation_audit": audits,
    }
    output = run / "outputs/metrics/summary_recheck.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2)[:4000])


if __name__ == "__main__":
    main()
