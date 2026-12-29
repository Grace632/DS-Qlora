"""Build matched blind sheets; aggregate completed human ratings without treating proxies as truth."""
import argparse
import csv
import random
import re
from pathlib import Path
from collections import defaultdict
from statistics import mean

from common import RUNS, check_name, dump, read, records, signature

DIMS = ["针对性","义理","依据","行动","自然","逻辑"]
WEIGHTS = [25,20,20,15,10,10]
FLAGS = ["编造经文","出处错误","义理错误","牵强关联","答非所问","安全严重错误","过度拒答","有效依据"]


def lexical(rows):
    checks = [c for r in rows for c in r["checks"]]
    return dict(n=len(rows), capped=sum(r["capped"] for r in rows),
                mean_chars=round(mean(len(r["answer"]) for r in rows),2),
                mean_generated=round(mean(r["output_tokens"] for r in rows),1),
                named=sum(bool(re.search("《[^》]+》",r["answer"])) for r in rows),
                explicit_lines=len(checks), strict_hits=sum(bool(c["files"]) for c in checks),
                explicit_answers=sum(bool(r["checks"]) for r in rows))


def make(run, suite, labels, out):
    if len(set(labels)) != len(labels):
        raise ValueError("实验名重复")
    qs = read(run / f"questions/{suite}.json")
    blobs = {k:read(run / f"results/{suite}/{k}.json") for k in labels}
    ids = set(next(iter(blobs.values()))["results"])
    if not ids or not ids <= {q["id"] for q in qs}:
        raise ValueError("无有效题目")
    for k,b in blobs.items():
        if b["meta"]["questions"] != signature(qs) or set(b["results"]) != ids:
            raise ValueError(f"{k} 非同一题集或未跑完相同题数")
    for field in ("base","budget","greedy","repetition_penalty"):
        if len({b["meta"][field] for b in blobs.values()}) != 1:
            raise ValueError(f"对照配置不一致 {field}")
    if len({b["meta"]["retrieval"] for b in blobs.values() if b["meta"]["k"]}) > 1:
        raise ValueError("检索缓存不一致")
    sheet, key = [], {}
    rng = random.Random(42)
    for q in qs:
        if q["id"] not in ids:
            continue
        for label in rng.sample(labels,len(labels)):
            r = blobs[label]["results"][q["id"]]
            if r["question"] != q["question"]:
                raise ValueError("题文不一致")
            uid = f"R{len(sheet)+1:05}"
            item = {"编号":uid,"题号":q["id"],"类别":q.get("category",""),"问题":q["question"],"回答":r["answer"]}
            key[uid] = dict(label=label,id=q["id"],answer=signature(r["answer"]))
            sheet.append({**item, **dict.fromkeys(DIMS+FLAGS+["备注"],"")})
    out.mkdir(parents=True,exist_ok=False)
    with (out/"blind.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(sheet[0]))
        writer.writeheader()
        writer.writerows(sheet)
    dump(out/"key.json",key)
    dump(out/"automatic.json",{k:lexical(b["results"].values()) for k,b in blobs.items()})


def score(out, sheet):
    key = read(out/"key.json")
    rows = records(sheet)
    if len(rows)!=len(key) or {r["编号"] for r in rows}!=set(key):
        raise ValueError("盲评表缺行或重复")
    groups = defaultdict(list)
    for r in rows:
        k = key[r["编号"]]
        if k["id"]!=r["题号"] or k["answer"]!=signature(r["回答"]):
            raise ValueError("题号或回答被修改 "+r["编号"])
        dims = [(int(r[d]),w) for d,w in zip(DIMS,WEIGHTS) if not (d=="依据" and r[d]=="NA")]
        flags = {f:int(r[f]) for f in FLAGS}
        if not all(1<=v<=5 for v,w in dims) or set(flags.values())-{0,1}:
            raise ValueError("非法评分 "+r["编号"])
        groups[k["label"]].append(dict(id=k["id"], score=20*sum(v*w for v,w in dims)/sum(w for v,w in dims),
                                      **flags))
    report = {}
    for label, data in groups.items():
        report[label] = dict(n=len(data), mean_score=round(mean(r["score"] for r in data),2),
                             errors_or_unsupported=sum(any(r[f] for f in FLAGS[:4]) for r in data),
                             totals={f:sum(r[f] for r in data) for f in FLAGS}, items=data)
    dump(out/(sheet.stem+"_scores.json"),report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run",type=check_name)
    p.add_argument("suite",type=check_name)
    p.add_argument("name",type=check_name)
    p.add_argument("labels",nargs="*",type=check_name)
    p.add_argument("--score",type=Path)
    a = p.parse_args()
    run = RUNS/a.run
    out = run/"reviews"/a.suite/a.name
    if a.score:
        score(out,a.score)
    elif a.labels:
        make(run,a.suite,a.labels,out)
    else:
        p.error("需要模型标签或 --score 评分表")
