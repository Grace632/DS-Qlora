# -*- coding: utf-8 -*-
"""Verify the final data artifacts without touching the model or the data."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(text):
    return re.sub(r"\s+", "", text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=".")
    args = ap.parse_args()
    run = Path(args.run_dir).resolve()
    root = run
    raw = run / "data/raw/cbeta"
    sources = json.loads((raw / "sources.json").read_text("utf-8"))
    checked = 0
    for meta in sources.values():
        for name, expected in meta["files"].items():
            assert digest(raw / name) == expected, name
            checked += 1
    assert checked == 172, checked

    train = json.loads((run / "data/sft/sft_5k_train.json").read_text("utf-8"))
    val = json.loads((run / "data/sft/sft_v2_validation.json").read_text("utf-8"))
    test = json.loads((run / "data/sft/sft_v2_test.json").read_text("utf-8"))
    assert len(train) == 5000, len(train)
    assert len(val) == 63, len(val)
    assert len(test) == 64, len(test)
    train_q = [row["messages"][0]["content"].strip() for row in train]
    assert len(set(train_q)) == 5000
    assert all([m["role"] for m in row["messages"]] == ["user", "assistant"] for row in train)
    assert not any(any(m["role"] == "system" for m in row["messages"]) for row in train)
    info = json.loads((run / "data/sft/dataset_info.json").read_text("utf-8"))
    assert "buddha_qa_5k_train" in info
    generated = [json.loads(line) for line in
                 (run / "data/sft/reviewed_5k.jsonl").read_text("utf-8").splitlines()]
    assert len(generated) == 4505, len(generated)
    bad_quotes = 0
    for row in generated:
        path = raw / row["source_file"]
        text = norm(path.read_text("utf-8-sig"))
        quote = norm(row.get("quote", ""))
        if not quote or quote not in text:
            bad_quotes += 1
    assert bad_quotes == 0, bad_quotes
    eval52 = json.loads((run / "data/evaluation/test_questions.json").read_text("utf-8"))
    official = json.loads((run / "data/evaluation/official_30_questions.json").read_text("utf-8"))
    assert len(eval52) == 52 and len(official) == 30
    train_norm = {norm(q) for q in train_q}
    overlap52 = sum(norm(row["question"]) in train_norm for row in eval52)
    overlap30 = sum(norm(row["question"]) in train_norm for row in official)
    chunks = root / "data/processed/chunks.jsonl"
    chunk_stats = None
    if chunks.exists():
        rows = [json.loads(line) for line in chunks.read_text("utf-8").splitlines()]
        chunk_stats = {
            "rows": len(rows),
            "tokens": sum(row["tokens"] for row in rows),
            "by_work": dict(Counter(row["work"] for row in rows)),
        }
    fragment_quotes = sum(
        1 for row in generated
        if row["quote"][-1] in "：:「『“，、"
        or row["quote"].count("「") != row["quote"].count("」")
        or row["quote"].count("“") != row["quote"].count("”")
    )
    t1509_rows = sum(1 for row in train if row.get("work") == "T1509")
    result = {
        "raw_files_sha256_verified": checked,
        "train_rows": len(train),
        "validation_rows": len(val),
        "test_rows": len(test),
        "generated_rows": len(generated),
        "generated_quotes_verified": len(generated) - bad_quotes,
        "generated_quotes_failed": bad_quotes,
        "unique_train_questions": len(set(train_q)),
        "train_has_system_messages": 0,
        "eval52_rows": len(eval52),
        "official30_rows": len(official),
        "exact_question_overlap_52": overlap52,
        "exact_question_overlap_30": overlap30,
        "chunks": chunk_stats,
        "fragment_quotes": fragment_quotes,
        "fragment_quote_rate": round(fragment_quotes / len(generated), 4),
        "t1509_rows": t1509_rows,
        "t1509_rate": round(t1509_rows / len(train), 4),
        "data_quality_note": "generated quotes are literal source substrings, but some are sentence fragments; "
                             "training rows are strongly skewed to T1509; no expert review.",
    }
    out = run / "outputs/metrics/data_recheck.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
