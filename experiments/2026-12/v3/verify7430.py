"""Read-only release checks. Never creates a trainer or loads weights."""
import argparse
import sys
from pathlib import Path
from importlib.metadata import version
import yaml
from common import HERE, RUNS, read, schedule
from train_v3 import verify


def require(value, label):
    if not value:
        raise ValueError(label)


def main(server):
    root = HERE.parent
    model = root / "models/DeepSeek-V2-Lite-Chat"
    run = RUNS / "release7430"
    m = verify(run)
    require(m["frozen7430"] and m["input_count"] == 7430 and m["excluded"] == 0, "freeze")
    reg = read(run/"data/dataset_info.json")
    splits = {}
    for s,n in dict(train=6836,val=297,test=297,new5k=5000,ordinary=6488).items():
        rows = read(run/"data"/reg[s]["file_name"])
        splits[s] = {r["id"] for r in rows}
        require(len(rows)==len(splits[s])==n, s)
        require(all([x["role"] for x in r["messages"]]==["user","assistant"] for r in rows),s)
    require(len(splits["train"]|splits["val"]|splits["test"])==7430, "overlap")
    require(all(splits[s]<splits["train"] for s in ("ordinary","new5k")), "subset")
    require(all(not m["splits"][s]["old_exact"] for s in ("val","test")), "old leakage")
    for name in ("main","new5k","rank16","ordinary"):
        cfg = yaml.safe_load((run/f"{name}.yaml").read_text("utf-8"))
        split = "train" if name in ("main","rank16") else name
        steps = schedule(len(splits[split]))
        rank = 16 if name=="rank16" else 8
        expected = dict(dataset=split,eval_dataset="val",dataset_dir="data",lora_rank=rank,
            lora_alpha=2*rank,lora_dropout=.05,learning_rate=.0001,cutoff_len=1024,
            stage="sft",finetuning_type="lora",template="deepseek_v2_lite_official",
            lora_target="q_proj,kv_a_proj_with_mqa,kv_b_proj,o_proj",
            quantization_bit=4,quantization_type="nf4",double_quantization=True,
            per_device_train_batch_size=4,gradient_accumulation_steps=2,train_on_prompt=False,
            num_train_epochs=2,max_steps=-1,bf16=True,gradient_checkpointing=True,
            save_total_limit=4,save_steps=steps[-1],eval_steps=steps[-1],seed=42,
            overwrite_output_dir=False,output_dir="adapters/"+name)
        for k,v in expected.items():
            require(cfg[k]==v,(name,k,cfg[k],v))
        require(steps==m["plans"][name]["steps"],"checkpoint schedule")
        require((run/cfg["model_name_or_path"]).resolve()==model.resolve(),"model path")
        print(name,len(splits[split]),steps)
    if server:
        require(Path(sys.executable).samefile(root/".venv/bin/python"),"use .venv/bin/python")
        for f in ("config.json","tokenizer.json","tokenizer_config.json"):
            require((model/f).is_file(),f)
        require(any(model.glob("*.safetensors")) or any(model.glob("*.bin")),"weights")
        for package in ("torch","llamafactory","transformers","peft","bitsandbytes"):
            print(package,version(package))
    print("Release checks passed. No training started.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--server",action="store_true")
    main(p.parse_args().server)
