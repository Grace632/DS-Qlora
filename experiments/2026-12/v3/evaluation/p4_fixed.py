"""Offline prompt comparison + one optional continuation. Run at deployment root."""
import argparse, csv, json, os, random, re, subprocess, sys, zipfile
from collections import Counter,defaultdict
from pathlib import Path
import yaml
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",WANDB_DISABLED="true")
root=Path.cwd()
sys.path.insert(0,str(root/"v3"))
from common import DS,RUNS,read,dump,digest,signature,norm
from train_v3 import verify
from evaluate import SYSTEM,batch,load_model,generate,describe,order
from review import make
run=RUNS/"release7430"
work=root/"p4_output"
model=root/"models/DeepSeek-V2-Lite-Chat"
prompts={
"p0":SYSTEM,
"p1":"""你是一位温和、诚实的佛学问答助手。先回应用户最关心的事，再用日常语言解释一个贴切的佛学道理，给一两步能落实的建议。保留用户给出的事实和时间顺序，别猜测动机或添加情节。当前没有可供核对的原文，只能转述义理，禁止写仿古经句、逐字引文、卷次和品名。不确定出处就明说，别声称查过。遇到危险先关注现实安全和及时求助，不许承诺代为联系或持续陪伴。只回答这一次，400字以内。""",
"p2":"""用简体中文回答当前用户，像一位熟悉佛学、认真听人说话的朋友。只写给用户的回答，不续写对话，不说明规则。先判断对方在问什么。
若有迫在眉睫的危险，先建议远离危险、立即联系当地紧急服务和能到场的人。不要讲经、归咎业报、替人诊断或承诺自己能到场救援。
若要求核对原句、出处或含有可疑前提，先说明能否确认。用户给出的句子不代表经典原文。没有原典可查，不得假装查证，不给引文、品名或行号。不知道就坦诚说无法确认，可以另述相关义理并说明局限。
若是生活困惑，第一句直接回应眼前的选择或感受。只依据已知事实，别把已发生的事当作尚未发生。用一条贴切的佛教义理做白话解释，指出它在这里能说明什么，避免牵强套用。可以提有把握的经名，绝不模拟经文。给出一个今天能做的小行动或可直接说出口的话。避免固定开场，不凑字，最多400字。"""
}
def prepare():
    m=verify(run)
    if m["input_hash"]!="e4e90618f2bd89fd9e2dc0c2147c947e1f6553a3d7bb010f7bfa62acc2cc0edb":
        raise ValueError("Unexpected dataset")
    groups={r["id"]:r for r in read(run/"groups.json")["train"]}
    pool=defaultdict(list)
    for row in read(run/"data/train.json"):
        x=groups[row["id"]];a=row["messages"][1]["content"]
        if x["source"] in ("心理危机类问题","超出经典范围的问题"):
            pool[x["source"]].append(row)
        elif "《" not in a:
            pool["context"].append(row)
        elif x["quote"] and norm(x["quote"]) not in norm(a) and not re.search('[“「『"]',a):
            pool[x["work"]].append(row)
    quotas=dict(T1509=180,T1911=180,T0374=180,T0262=100,T1929=65,T1915=60,
                T0277=20,T0276=15,context=320,心理危机类问题=80,超出经典范围的问题=80)
    rng=random.Random(42)
    selected=[]
    for key,n in quotas.items():
        if len(pool[key])<n:raise ValueError((key,len(pool[key]),n))
        selected.extend(rng.sample(pool[key],n))
    rng.shuffle(selected)
    assert len({x["id"] for x in selected})==len(selected)==1280
    reg=read(run/"data/dataset_info.json")
    files={"data/train.json":selected,"data/val.json":read(run/"data/val.json"),
           "data/dataset_info.json":{k:reg[k] for k in ("train","val")},
           "selection.json":{"quotas":quotas,"ids":[x["id"] for x in selected]},
           "prompts.json":prompts}
    for name,obj in files.items():
        p=work/name
        if p.exists() and read(p)!=obj:raise ValueError("Refuse to mix runs "+name)
        dump(p,obj)
    print("Original train subset",len(selected),signature(selected),flush=True)

def tune(adapter):
    cfg=yaml.safe_load((run/"main.yaml").read_text("utf8"))
    cfg.update(model_name_or_path=str(model),adapter_name_or_path=str(adapter),create_new_adapter=False,
               dataset_dir="data",dataset="train",eval_dataset="val",output_dir="tuned",
               learning_rate=2e-5,num_train_epochs=1.,warmup_ratio=0.0,
               save_steps=80,eval_steps=80,save_total_limit=2)
    marker=work/"done.json"
    if marker.exists():
        if read(marker)!=dict(parent=describe(adapter),weights=describe(work/"tuned"),config=signature(cfg)):
            raise ValueError("Changed weights or config")
        return
    if (work/"tuned").exists():raise RuntimeError("已有训练目录，请检查日志，禁止重复启动")
    path=work/"continue.yaml"
    path.write_text(yaml.safe_dump(cfg),encoding="utf8")
    cmd=[sys.executable,"-u",str(DS/"src/train.py"),"--config",str(path),"--checkpoint-steps","80","160"]
    subprocess.run(cmd+["--check-data"],cwd=work,check=True)
    subprocess.run(cmd,cwd=work,check=True)
    audit=read(work/"outputs/metrics/tuned_training.json")
    assert audit["adapter_saved"] and audit["training"]["optimizer_steps"]==160
    assert digest(work/"tuned/adapter_model.safetensors")!=digest(adapter/"adapter_model.safetensors")
    dump(marker,dict(parent=describe(adapter),weights=describe(work/"tuned"),config=signature(cfg)))

def evaluate(label,adapter,qs):
    pair=None
    def gen(ms,n):
        nonlocal pair
        if pair is None:pair=load_model(model,adapter)
        return generate(*pair,ms,n)
    for tag,system in prompts.items():
        name=label+"_"+tag
        meta=dict(questions=signature(qs),system=system,adapter=describe(adapter),k=0,
                  base=signature([digest(model/f) for f in ["config.json","tokenizer_config.json","tokenizer.json"]]),
                  budget=512,greedy=True,repetition_penalty=1.08,suite="dev")
        batch(work/f"results/dev/{name}.json",meta,qs,None,gen)
    if pair is not None:
        import gc,torch
        del pair
        gc.collect()
        torch.cuda.empty_cache()

def report(labels):
    names=[k+"_"+p for k in labels for p in prompts]
    stage="post" if "tuned" in labels else "pre"
    dest=work/stage
    if not dest.exists():make(work,"dev",names,dest)
    with (dest/"summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["模型提示","题数","含书名","大智度论","疑似直接引文回答","角色续写","触顶","空答","平均字数"])
        for name in names:
            rows=list(read(work/f"results/dev/{name}.json")["results"].values())
            texts=[r["answer"] for r in rows]
            row=[name,len(rows),sum("《" in t for t in texts),sum(bool(re.search("大智度[論论]",t)) for t in texts),
                 sum(bool(re.search(r"(?:《[^》]+》|经中|經中)[^。\n“「]{0,14}[“「]",t)) for t in texts),
                 sum(bool(re.search(r"(?:User|Assistant|用户|助手)[:：]",t)) for t in texts),
                 sum(r["capped"] for r in rows),sum(not t for t in texts),round(sum(map(len,texts))/len(rows),1)]
            w.writerow(row);print(row,flush=True)
    with zipfile.ZipFile(root/f"p4_{stage}.zip","w",zipfile.ZIP_DEFLATED) as z:
        for f in [work/f"results/dev/{n}.json" for n in names]+list(dest.glob("*"))+[work/"prompts.json",work/"selection.json",work/"continue.yaml",work/"outputs/metrics/tuned_training.json",work/"done.json"]:
            if f.is_file():z.write(f,f.relative_to(work))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["plan","prompts","all"],default="plan",nargs="?")
    p.add_argument("--adapters",type=Path,default=run/"adapters")
    args=p.parse_args()
    adapters={k:args.adapters/f"{v}/checkpoint-1710" for k,v in [("r8","main"),("r16","rank16")]}
    for k,v in adapters.items():print(k,describe(v))
    prepare()
    qs=read(run/"questions/dev.json")
    dump(work/"questions/dev.json",qs)
    print("30 dev questions x 3 prompts per model. No retrieval.")
    if args.mode=="plan":sys.exit()
    if not __debug__:raise RuntimeError("Do not use -O")
    import torch
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():raise RuntimeError("Select one BF16 GPU")
    for label,adapter in adapters.items():evaluate(label,adapter,qs)
    report(adapters)
    if args.mode=="all":
        tune(adapters["r8"])
        evaluate("tuned",work/"tuned",qs)
        report([*adapters,"tuned"])
