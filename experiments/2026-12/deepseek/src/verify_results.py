"""CPU-only replay of dataset preparation, evaluation statistics and saved training checks."""
from pathlib import Path
import json
import random
import re
import subprocess
import shutil
import sys
import tempfile

from analyze_evaluation import summarize_model
from citation_guard import display_answer, FALLBACK, replay

ROOT = Path(__file__).resolve().parents[1]


def read(file):
    return json.loads((ROOT / file).read_text("utf-8"))


def run(script, folder=ROOT):
    subprocess.run([sys.executable, "-X", "utf8", "-B", "src/" + script],
                   cwd=folder, check=True, stdout=subprocess.DEVNULL)


def verify():
    if not __debug__:
        raise RuntimeError("Checks require Python without -O")
    for file in (ROOT / "src").glob("*.py"):
        compile(file.read_bytes(), str(file), "exec")
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        (temp / "src").mkdir()
        shutil.copy2(ROOT / "src/clean_qa.py", temp / "src")
        for folder in ("raw", "qa_candidates", "seeds"):
            shutil.copytree(ROOT / "data" / folder, temp / "data" / folder)
        (temp / "data/sft").mkdir()
        run("clean_qa.py", temp)
        for key in ("train", "validation", "test", "report"):
            file = "data/sft/sft_v2_" + key + ".json"
            assert read(file) == read(temp / file), file
    print("V2 clean replay OK", read("data/sft/sft_v2_report.json")["splits"])
    combined = read("data/sft/sft_v2_train.json")
    combined.extend(json.loads(x) for x in (ROOT / "data/sft/reviewed_5k.jsonl").read_text("utf-8").splitlines())
    random.Random(42).shuffle(combined)
    assert combined == read("data/sft/sft_5k_train.json")
    sets = [{''.join(x['messages'][0]['content'].split()) for x in rows}
            for rows in (combined, read("data/sft/sft_v2_validation.json"), read("data/sft/sft_v2_test.json"))]
    assert sum(map(len, sets)) == len(set.union(*sets)) == 5127
    run("verify_final_data.py")
    data = read("outputs/metrics/data_recheck.json")
    assert data == read("outputs/metrics/final_data_audit.json")
    assert data["exact_question_overlap_52"] == data["exact_question_overlap_30"] == 0
    print("SFT shuffle, splits, raw hashes, generated quotes and evaluation overlaps OK")
    run("summarize_final.py")
    summary = read("outputs/metrics/summary_recheck.json")
    assert summary == read("outputs/metrics/final_summary.json")
    for file, questions in [("base_vs_final", "test_questions"), ("official30_base_vs_final", "official_30_questions"),
                            ("official30_system_base_vs_final", "official_30_questions")]:
        rows = read(f"outputs/evaluation/{file}.json")["results"]
        qs = read(f"data/evaluation/{questions}.json")
        assert [(r["id"],r["question"]) for r in rows] == [(r["id"],r["question"]) for r in qs]
        for mode in ("base", "qlora"):
            assert all(row["models"][mode]["answer"].strip() for row in rows)
            titles = sum(bool(re.search(r"《[^》]{1,32}》", x["models"][mode]["answer"])) for x in rows)
            print(file, mode, "answers containing title brackets", titles)
            if file == "base_vs_final":
                live = (ROOT / "outputs/logs/live_chat.log").read_text("utf-8")
                assert rows[2]["id"] == "E003" and rows[2]["models"][mode]["answer"] in live
                assert summarize_model(rows, mode) == summary["eval52"]["models"][mode]
    stats = read("outputs/metrics/adapter_final_training.json")
    t = stats["training"]
    assert t["optimizer_steps"] == stats["expected_optimizer_steps"] == t["nonzero_gradient_steps"] == t["parameter_update_steps"] == 1250
    assert t["base_frozen_and_sampled_values_unchanged"] and stats["adapter_saved"]
    assert summary["adapter"]["tensors"] == 216
    assert "verified_tensors 216 exact_round_trip True" in (ROOT / "outputs/logs/reload_final.log").read_text("utf-8")
    print("Training audit, adapter header, reload record, paired answers and summaries OK")
    print("Held-out NLL (saved GPU result)", summary["heldout"])
    positive = "《小止观》原文：若食過少，則身羸心懸，意慮不固。"
    assert "T1915_001.txt" in display_answer(positive)
    assert display_answer(positive.replace("小止观","大智度论")) == FALLBACK
    assert display_answer(positive + "\n《未知》原文：没有依据") == FALLBACK
    assert display_answer("普通回答").startswith("普通回答")
    replay()
    print("PASS")


if __name__ == "__main__":
    verify()

