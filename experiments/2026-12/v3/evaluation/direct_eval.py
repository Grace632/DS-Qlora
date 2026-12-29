"""Run from deployment root. Default is a dry run. No retrieval or training."""
import argparse, sys, os, zipfile, json, re, csv
from pathlib import Path
from collections import Counter
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
root=Path.cwd()
if not (root/"v3/common.py").exists():
    root=root/"DSQlora-main/experiments/2026-12"
sys.path.insert(0,str(root/"v3"))
from common import DS, RUNS, read, signature
from evaluate import SYSTEM, batch, describe, generate, load_model, order
from train_v3 import verify
from review import make
run=RUNS/"release7430"
p=argparse.ArgumentParser()
p.add_argument("--execute",action="store_true")
p.add_argument("--full",action="store_true")
p.add_argument("--adapters",type=Path,default=run/"adapters")
p.add_argument("--model",type=Path,default=root/"models/DeepSeek-V2-Lite-Chat")
args=p.parse_args()
verify(run)
models={"rank16_1710":args.adapters/"rank16/checkpoint-1710","main_1710":args.adapters/"main/checkpoint-1710","old5k":DS/"checkpoints/adapter_final","base":None}
if args.full:
    models.update(new5k_1250=args.adapters/"new5k/checkpoint-1250",ordinary_1622=args.adapters/"ordinary/checkpoint-1622")
limit=100 if args.full else 20
out=run/"direct_eval"/str(limit)
jobs=[("legacy30",192,30),("blind",512,limit)]
paths={}
for label,adapter in models.items():
    aid=describe(adapter)
    pair=None
    def answer(ms,n):
        global pair
        if pair is None: pair=load_model(args.model,adapter)
        return generate(*pair,ms,n)
    for suite,n,count in jobs:
        qs=read(run/f"questions/{suite}.json")
        print(label,suite,count,n,Counter(q.get("category") for q in order(qs)[:count]),flush=True)
        if not args.execute: continue
        meta=dict(questions=signature(qs),suite=suite,budget=n,system=SYSTEM,k=0,retrieval=signature({}),guide="",adapter=aid,base=signature([(args.model/f).read_bytes().hex() for f in ["config.json","tokenizer_config.json","tokenizer.json"]]),greedy=True,repetition_penalty=1.08)
        path=run/f"results/{suite}/direct_{label}.json"
        blob=batch(path,meta,qs,None,answer,count)
        paths[suite,label]=path
    if pair is not None:
        import gc,torch
        del pair
        gc.collect()
        torch.cuda.empty_cache()
if args.execute:
    out.mkdir(parents=True,exist_ok=True)
    with (out/"summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["题集","模型","回答数","经名开头","提到书名","生成触顶","空回答","平均字数","最高频引文","重复数"])
        for (suite,label),path in paths.items():
            rows=list(read(path)["results"].values())
            texts=[r["answer"] for r in rows]
            c=Counter(q for s in texts for q in set(re.findall(r"“([^”\n]{8,})”",s)))
            w.writerow([suite,label,len(rows),sum(t.startswith("《") for t in texts),sum("《" in t for t in texts),sum(r["capped"] for r in rows),sum(not t for t in texts),round(sum(map(len,texts))/len(rows),1),*(c.most_common(1) or [("",0)])[0]])
    for suite,_,_ in jobs:
        if not (out/suite).exists():
            make(run,suite,["direct_"+m for m in models],out/suite)
    with zipfile.ZipFile(root/f"direct_eval_{limit}.zip","w",zipfile.ZIP_DEFLATED) as z:
        for path in list(paths.values())+list(out.rglob("*")):
            if path.is_file():z.write(path,path.relative_to(run))
