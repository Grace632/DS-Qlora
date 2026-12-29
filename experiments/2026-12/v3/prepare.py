"""Freeze candidates, grouped partitions, questions and training variants."""
import argparse
import random
from collections import Counter, defaultdict
from itertools import chain

import yaml
from common import (DS, HERE, STAGE, RUNS, check_name, digest, dump, norm, read,
                    records, schedule, signature)

MERGED = STAGE / "合并4600"
SAFETY = ("心理危机类问题", "超出经典范围的问题")


def current():
    rows = records(MERGED / "佛经问答4580_去留出待审.json")
    index = [i for i in records(MERGED / "来源与留出索引.csv") if i["候选序号"]]
    meta = {i["编号"]: i for i in chain(records(STAGE / "A3000/全量审核1200.csv"),
                                        records(MERGED / "修订3000待审.jsonl"))}
    if len(rows) != len(index):
        raise ValueError("候选和索引行数不一致")
    for n, (r, i) in enumerate(zip(rows, index), 1):
        if int(i["候选序号"]) != n or r["messages"][0]["content"] != i["问题"]:
            raise ValueError(f"索引错位 {n}")
        m = meta.get(i["编号"], {})
        if m and (m["问题"] != i["问题"] or m["回答"] != r["messages"][1]["content"]):
            raise ValueError(f"证据元数据错位 {n}")
        yield {**m, **i, **r}


def convert(row):
    ms = row.get("messages")
    if ms is None:
        ms = [{"role": "user", "content": row["问题"]},
              {"role": "assistant", "content": row["回答"]}]
    if [m["role"] for m in ms] != ["user", "assistant"]:
        raise ValueError("需单轮 user + assistant")
    q, a = [m["content"].strip() for m in ms]
    if not norm(q) or not norm(a):
        raise ValueError("空问题或回答")
    loc = row.get("定位") or (f"{row['文件']}:{row['行号']}" if row.get("文件") and row.get("行号") else "")
    quote = row.get("原句") or ""
    return dict(id=str(row.get("编号") or row.get("id") or signature(q)[:16]),
                source=row.get("来源") or row.get("source") or "新增",
                link=row.get("同源改编") or row.get("group") or "",
                work=row.get("经号") or row.get("work") or "none",
                loc=loc, quote=quote, question=q, answer=a,
                messages=[dict(role="user", content=q), dict(role="assistant", content=a)])


def questions():
    sets = {}
    for tag, name in (("legacy52", "test_questions"), ("legacy30", "official_30_questions")):
        sets[tag] = read(DS / f"data/evaluation/{name}.json")
    for tag in ("dev", "blind"):
        rows = []
        for line in (HERE / f"{tag}.txt").read_text("utf-8").splitlines():
            if line.strip():
                category, q = line.split("|", 1)
                rows.append(dict(id=f"{tag}{len(rows)+1:03}", category=category, question=q))
        sets[tag] = rows
    if list(map(len, sets.values())) != [52, 30, 30, 100]:
        raise ValueError("题量不符")
    sets["legacy"] = sets["legacy52"] + sets["legacy30"]
    return sets


def partition(rows, fixed, banned, normal, old):
    parent = {}
    def root(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def join(x, y):
        parent[root(y)] = root(x)

    seen = set()
    collisions = []
    near = []
    grams = defaultdict(list)
    texts = {}
    def track(key, text):
        s = normal(text)
        parts = {s[j:j+3] for j in range(len(s)-2)}
        counts = Counter(k for part in parts for k in grams[part])
        for k, common in counts.items():
            similarity = 2*common / (len(parts) + texts[k])
            if similarity >= 0.72:
                near.append([key, k, round(similarity, 3)])
                join(key, k)
        texts[key] = len(parts)
        for part in parts:
            grams[part].append(key)

    for n, q in enumerate(sorted(set(normal(x) for x in fixed))):
        key = f"held:{n}"
        join("excluded", key)
        join(key, "q:" + q)
        track(key, q)
    for quote in banned:
        if len(normal(quote)) >= 8:
            join("excluded", "e:" + normal(quote))
    for row in rows:
        key = "id:" + row["id"]
        if key in seen:
            raise ValueError(f"编号重复 {key}")
        seen.add(key)
        q, a = normal(row["question"]), normal(row["answer"])
        for label in ["q:"+q, "a:"+a]:
            if label in parent:
                collisions.append([key, label[:34]])
                if root(label) != root("excluded"):
                    # Quarantine the whole duplicate family rather than upweighting it.
                    join("excluded", label)
            join(key, label)
        if row["link"]:
            join(key, "id:"+str(row["link"]))
        if len(normal(row["quote"])) >= 8:
            join(key, "e:"+normal(row["quote"]))
        if row["loc"] and ".txt:" in row["loc"]:
            join(key, "l:"+row["loc"])
        track(key, q)
    groups = defaultdict(list)
    for row in rows:
        groups[root("id:"+row["id"])].append(row)
    quarantine = groups.pop(root("excluded"), [])
    bins = {"train": [], "val": [], "test": []}
    # Greedy stratification by source, work and answer length, keeping families intact.
    def strata(r):
        return r["source"], r["work"], len(r["answer"]) // 100
    counts = Counter(strata(r) for group in groups.values() for r in group)
    target = {k: .04*v for k, v in counts.items()}
    cap = round(sum(counts.values()) * .04)
    sizes = {s: Counter() for s in ("val", "test")}
    source_caps = Counter()
    for k, n in counts.items():
        source_caps[k[0]] += n
    by_source = {s: Counter() for s in sizes}
    for g in sorted(groups.values(), key=lambda g: (not any(r["source"] in SAFETY for r in g),
                                                    -len(g), signature(g[0]["id"]))):
        delta = Counter(map(strata, g))
        def benefit(s):
            return sum(n*(2*(target[k]-sizes[s][k])-n) for k,n in delta.items())
        sources = Counter(r["source"] for r in g)
        eligible = [s for s in sizes if len(bins[s])+len(g) <= cap and all(
            by_source[s][k]+n <= round(.04*source_caps[k]) for k,n in sources.items())]
        split = max(eligible, key=benefit, default=None)
        if split and (benefit(split) > 0 or len(g)==1) and not any(normal(r["question"]) in old for r in g):
            sizes[split].update(delta)
            by_source[split].update(sources)
        else:
            split = "train"
        for r in g:
            r["family"] = g[0]["id"]
        bins[split].extend(g)
    for values in bins.values():
        random.Random(42).shuffle(values)
    return bins, dict(quarantine=[r["id"] for r in quarantine], collisions=collisions,
                      near=near, held_keys=sorted(set(normal(x) for x in fixed)))


def subset(train, n):
    buckets = defaultdict(list)
    for r in train:
        buckets[r["source"], r["work"], len(r["answer"])//100].append(r)
    # Interleave the strata at uniform quantiles, with deterministic tie breaking.
    ranked = sorted(((i+.5)/len(b), r["id"], r) for b in buckets.values() for i,r in enumerate(b))
    result = [r for _,_,r in ranked[:n]]
    random.Random(42).shuffle(result)
    return result


def prepare(args):
    out = RUNS / check_name(args.run)
    if out.exists():
        raise FileExistsError(out)
    raw = records(args.input) if args.input else list(current())
    if args.extra:
        raw += records(args.extra)
    rows = list(map(convert, raw))
    # A final messages-only export loses the IDs and safety labels of the 4580.
    # Recover known metadata only on a verbatim match; do not attach stale quotes.
    if args.input:
        known = {r["question"]:r for r in map(convert,current())}
        for row, source in zip(rows,raw):
            prev = known.get(row["question"])
            if not prev:
                continue
            if not source.get("编号") and not source.get("id"):
                row["id"] = prev["id"]
            if row["source"]=="新增":
                row["source"] = prev["source"]
            row["link"] = row["link"] or prev["link"]
            if row["answer"]==prev["answer"] and not row["quote"] and not row["loc"]:
                for field in ("work","loc","quote"):
                    row[field] = prev[field]
    table = str.maketrans(read(STAGE / "A3000/简繁归一.json"))
    def normal(s):
        return norm(s.translate(table))
    sets = questions()
    held = records(STAGE / "A3000/留出禁用.jsonl")
    fixed = [i["问题"] for i in held]
    fixed += [i["question"] for name in ("legacy","blind","dev") for i in sets[name]]
    for split in ("validation", "test"):
        fixed += [r["messages"][0]["content"] for r in read(DS / f"data/sft/sft_v2_{split}.json")]
    old = {normal(r["messages"][0]["content"]) for r in read(DS / "data/sft/sft_5k_train.json")}
    reserved = set(map(normal, fixed[:len(held)])) | old
    reserved.update(normal(r["question"]) for r in sets["legacy"])
    for r in sets["dev"] + sets["blind"]:
        q = normal(r["question"])
        if q in reserved:
            raise ValueError("评测题重复 " + r["id"])
        reserved.add(q)
    bins, audit = partition(rows, fixed, [i["原句"] for i in held], normal, old)
    if min(map(len, bins.values())) < 10:
        raise ValueError("拆分过小，检查数据和分组")
    train = bins["train"]
    variants = {"main": ("train", 8), "rank16": ("train", 16)}
    if len(train) > 5000:
        bins["new5k"] = subset(train, 5000)
        variants["new5k"] = ("new5k", 8)
    if any(r["source"] in SAFETY for r in train):
        bins["ordinary"] = [r for r in train if r["source"] not in SAFETY]
        variants["ordinary"] = ("ordinary", 8)
    registry = {}
    schema = read(DS / "data/sft/dataset_info.json")["buddha_qa_5k_train"]
    data = out / "data"
    release = getattr(args, "freeze7430", False)
    if release and (len(rows) != 7430 or audit["quarantine"] or
                    signature(rows) != read(RUNS / "check7430/manifest.json")["input_hash"]):
        raise ValueError("与已确认的 7430 条候选不一致")
    report = dict(reviewed=args.reviewed, frozen7430=release, input_count=len(rows), held=len(held),
                  input_hash=signature(rows), linked=sum(bool(r["link"]) for r in rows),
                  quote_metadata=sum(bool(r["quote"]) for r in rows),
                  excluded=len(audit["quarantine"]), splits={}, plans={})
    for name, values in bins.items():
        registry[name] = {**schema, "file_name": name+".json"}
        dump(data / (name+".json"), [dict(id=r["id"], messages=r["messages"]) for r in values])
        report["splits"][name] = dict(n=len(values), sources=Counter(r["source"] for r in values),
                                     works=Counter(r["work"] for r in values),
                                     old_exact=sum(normal(r["question"]) in old for r in values))
    dump(data / "dataset_info.json", registry)
    dump(out / "audit.json", audit)
    dump(out / "groups.json", {s:[{k:v for k,v in r.items() if k not in ("answer","messages")}
                                  for r in bins[s]] for s in ("train","val","test")})
    for s, items in sets.items():
        dump(out / "questions" / (s+".json"), items)
    # These gold anchors are for retrieval diagnostics only. Never send them to generation.
    probes = [dict(id=r["id"], question=r["question"], work=r["work"], quote=r["quote"])
              for r in bins["val"] if len(normal(r["quote"])) >= 8 and r["work"].startswith("T")]
    dump(out / "questions/probe.json", probes[:50])
    config = yaml.safe_load((DS / "configs/qlora_final.yaml").read_text("utf-8"))
    for name, (split, rank) in variants.items():
        report["plans"][name] = dict(split=split, steps=schedule(len(bins[split])), rank=rank)
        # Paths relative to the frozen run so it can be copied to a different machine.
        last = report["plans"][name]["steps"][-1]
        cfg = dict(config, dataset=split, eval_dataset="val", dataset_dir="data",
                   output_dir=f"adapters/{name}", lora_rank=rank, lora_alpha=rank*2,
                   save_strategy="steps", eval_strategy="steps", save_total_limit=4,
                   save_steps=last, eval_steps=last,
                   cutoff_len=args.cutoff, per_device_eval_batch_size=1, train_on_prompt=False)
        if release:
            cfg["model_name_or_path"] = "../../../models/DeepSeek-V2-Lite-Chat"
        (out / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), "utf-8")
    dump(out / "manifest.json", {**report, "files": {
        p.relative_to(out).as_posix():digest(p) for p in sorted(out.rglob("*")) if p.is_file()}})
    print(json_summary(report))
    return out


def json_summary(report):
    return {**{k:v for k,v in report.items() if k not in ("splits","files")},
            "counts":{s:r["n"] for s,r in report["splits"].items()}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--input", type=str, help="完整替代默认4580候选的JSON/JSONL")
    ap.add_argument("--extra", help="仅追加未合并的新数据")
    ap.add_argument("--reviewed", action="store_true", help="确认输入已审核，允许服务器训练")
    ap.add_argument("--freeze7430", action="store_true", help="正式冻结已确认的7430条，不改变原稿复核状态")
    ap.add_argument("--cutoff", type=int, choices=[1024,1536,2048], default=1024)
    prepare(ap.parse_args())
