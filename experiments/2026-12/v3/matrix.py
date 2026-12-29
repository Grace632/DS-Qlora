"""Print a reproducible stage or execute it sequentially on one server GPU."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

from common import DS, HERE, RUNS, check_name, read
from train_v3 import verify


def plan(run, stage, model, variant, step, limit, suite):
    m = verify(run)
    steps = m["plans"][variant]["steps"]
    parent = run / "adapters" / variant
    old = DS / "checkpoints/adapter_final"
    if stage != "select" and step not in steps:
        raise ValueError(f"请按开发集选择 --step，候选 {steps}")
    best = parent / f"checkpoint-{step}"
    tag = f"{variant}_{step}"
    jobs = []
    def add(label, adapter, k=0, prompt=True, suite=suite, legacy=False):
        cmd = [sys.executable, str(HERE/"evaluate.py"), run.name, label,
               "--model", str(model), "--suite",suite, "--k",str(k)]
        if adapter:
            cmd += ["--adapter", str(adapter)]
        if not prompt:
            cmd.append("--no-system")
        if legacy:
            cmd.append("--historical")
        if limit:
            cmd += ["--limit",str(limit)]
        jobs.append(cmd)
    if stage == "select":
        for n in steps:
            add(f"{variant}_{n}",parent/f"checkpoint-{n}",suite="dev")
    elif stage == "core":
        add(tag,best)
        add("base",None)
        add("old5k",old)
    elif stage == "rag":
        add(tag+"_k3",best,3)
        add("base_k3",None,3)
    elif stage == "prompt":
        add("base_plain",None,prompt=False)
        add(tag+"_plain",best,prompt=False)
    elif stage == "topk":
        for k in (1,3,5):
            add(tag+f"_k{k}",best,k,suite="dev")
    elif stage == "history":
        for group in ("legacy52","legacy30"):
            for label,adapter in [("base",None),("old5k",old),(tag,best)]:
                add(label+"_historical",adapter,suite=group,legacy=True)
    elif stage == "nll":
        if limit:
            raise ValueError("NLL 请使用完整留出集")
        for label,adapter in [("old5k",old),(tag,best)]:
            for name,path in [("old64",DS/"data/sft/sft_v2_test.json"),("new",run/"data/test.json")]:
                jobs.append([sys.executable,str(DS/"src/heldout_loss.py"),"--model",str(model),
                             "--adapter",str(adapter),"--test",str(path),"--output",
                             str(run/f"nll/{label}_{name}.json")])
    return jobs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run",type=check_name)
    p.add_argument("stage",choices=["select","core","rag","prompt","topk","history","nll"])
    p.add_argument("--variant",default="main",type=check_name)
    p.add_argument("--step",type=int)
    p.add_argument("--model",type=Path,default=DS.parent/"models/DeepSeek-V2-Lite-Chat")
    p.add_argument("--limit",type=int)
    p.add_argument("--suite",choices=["dev","blind","legacy"],default="blind")
    p.add_argument("--execute",action="store_true")
    a = p.parse_args()
    run = RUNS/a.run
    jobs = plan(run,a.stage,a.model.resolve(),a.variant,a.step,a.limit,a.suite)
    for cmd in jobs:
        print(shlex.join(cmd),flush=True)
        if a.execute:
            if "--output" in cmd and Path(cmd[-1]).exists():
                report = read(cmd[-1])
                if report["test_file"]!=cmd[cmd.index("--test")+1]:
                    raise ValueError("NLL 路径冲突")
                print("已有 NLL，跳过",cmd[-1])
                continue
            subprocess.run(cmd,check=True)
