"""Use teammate's pinned implementation without changing branches or training env."""
import argparse
import subprocess
import sys
from pathlib import Path
from common import HERE, RUNS, check_name, digest, dump, norm, read, signature

REV = "dd0e7e751439624f0ea5d2fec14537b5071ef27a"
ROOT = HERE / ".rag"


def export():
    files = ("src/rag_store.py","src/rag_faiss.py","requirements-rag.txt",
             "data/rag/chunks.jsonl","data/rag/coverage.json")
    for rel in files:
        p = ROOT / rel
        data = subprocess.check_output(["git","show",f"{REV}:{rel}"], cwd=HERE)
        if p.exists() and p.read_bytes() != data:
            raise FileExistsError(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    report = read(ROOT / files[-1])
    if digest(ROOT / files[-2]) != report["chunks_sha256"]:
        raise ValueError("corpus checksum")
    print(report["totals"])


def cached(path, qs):
    blob = read(path)
    if blob["questions"] != signature(qs) or set(blob["hits"]) != {r["id"] for r in qs}:
        raise ValueError("题集与缓存不匹配")
    return blob


def probe_metrics(qs, hits):
    if not qs:
        raise ValueError("需要含原句、经号的验证样本")
    ranks = {}
    for q in qs:
        ranks[q["id"]] = next((i for i,h in enumerate(hits[q["id"]],1)
                               if h["work"] == q["work"] and norm(q["quote"]) in norm(h["text"])), 0)
    return dict(n=len(qs), ranks=ranks, mrr5=sum(1/r for r in ranks.values() if r)/len(qs),
                **{f"anchor_hit@{k}":sum(0<r<=k for r in ranks.values())/len(qs) for k in (1,3,5)})


def retrieve(run, suite, root, device):
    sys.path.insert(0,str(root / "src"))
    from rag_store import Retriever
    qs = read(run / f"questions/{suite}.json")
    path = run / f"retrieval/{suite}.json"
    meta = read(root / "data/rag/manifest.json")
    blob = dict(questions=signature(qs), index=meta, hits={})
    if path.exists():
        blob = read(path)
        if blob["questions"] != signature(qs) or blob["index"] != meta:
            raise ValueError("拒绝混用索引或题集")
    retriever = Retriever(device=device)
    for r in qs:
        if r["id"] not in blob["hits"]:
            blob["hits"][r["id"]] = retriever.search(r["question"], k=5)
            dump(path,blob)
    cached(path,qs)
    if suite == "probe":
        scores = probe_metrics(qs, blob["hits"])
        dump(run / "retrieval/probe_metrics.json", scores)
        print(scores)
    print(path, len(qs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["export","build","search"])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--run")
    ap.add_argument("--suite", default="dev")
    ap.add_argument("--device", default="auto", choices=["cpu","cuda","mps","auto"])
    args = ap.parse_args()
    if args.action == "export":
        export()
    elif args.action == "build":
        subprocess.run([sys.executable,str(args.root / "src/rag_store.py"),"--device",args.device,"build"], check=True)
    elif args.run:
        retrieve(RUNS/check_name(args.run), check_name(args.suite), args.root.resolve(), args.device)
    else:
        ap.error("--run required")
