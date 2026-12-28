"""Single-GPU V3 preflight and launcher. Validates immutable inputs first."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys

import yaml
from common import DS, RUNS, check_name, digest, dump, read, schedule


def verify(run):
    m = read(run / "manifest.json")
    for rel, sha in m["files"].items():
        if digest(run / rel) != sha:
            raise ValueError(f"冻结文件已变更 {rel}")
    return m


def encode(tok, messages):
    full = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    prompt = tok.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
    if full[:len(prompt)] != prompt or len(full) <= len(prompt) or full[-1] != tok.eos_token_id:
        raise ValueError("native template / EOS mismatch")
    return full, [-100]*len(prompt)+full[len(prompt):]


def lengths(run, model, cutoff):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    report = {}
    for split in ("train","val","test"):
        sizes, answers, over = [], [], []
        for row in read(run / f"data/{split}.json"):
            ids, labels = encode(tok, row["messages"])
            sizes.append(len(ids))
            answers.append(len(ids)-labels.count(-100))
            if len(ids) > cutoff:
                over.append(row["id"])
        sizes.sort()
        report[split] = dict(n=len(sizes), answer_tokens=sum(answers), total_tokens=sum(sizes),
                             max=max(sizes), overflow=over,
                             **{f"p{p}":sizes[math.ceil(len(sizes)*p/100)-1] for p in [50,95,99]})
    dump(run / "lengths.json", report)
    print(report, flush=True)
    if any(x["overflow"] for x in report.values()):
        raise ValueError("超过 cutoff，请使用更长窗口重新冻结，不截断回答")
    return report


def launch(run, name, model, action, micro):
    manifest = verify(run)
    plan = manifest["plans"][name]
    cfg = yaml.safe_load((run / f"{name}.yaml").read_text("utf-8"))
    steps = schedule(len(read(run / f"data/{plan['split']}.json")))
    if steps != plan["steps"] or steps[-1] != cfg["eval_steps"]:
        raise ValueError("步数不一致")
    if action == "plan":
        print(plan, cfg)
        return
    if action == "lengths":
        return lengths(run, model, cfg["cutoff_len"])
    if not (manifest["reviewed"] or manifest.get("frozen7430")) and action == "train":
        raise ValueError("演练数据禁止正式训练，请在审核后重新冻结")
    if int(os.getenv("WORLD_SIZE", "1")) != 1 or not __debug__:
        raise RuntimeError("请单卡、非 -O 模式执行")
    import torch
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("请设置 CUDA_VISIBLE_DEVICES 仅暴露一张支持 BF16 的卡")
    if action == "train" and (run / cfg["output_dir"]).exists():
        raise FileExistsError("已有权重目录，禁止覆盖")
    cfg.update(model_name_or_path=str(model), per_device_train_batch_size=micro,
               gradient_accumulation_steps=8//micro)
    config = run / f"runtime-{name}-{action}.yaml"
    config.write_text(yaml.safe_dump(cfg), "utf-8")
    command = [sys.executable, "-u", str(DS / "src/train.py"), "--config", str(config),
               "--checkpoint-steps", *map(str,steps)]
    if action == "check":
        command.append("--check-data")
    elif action == "backward":
        command.extend(["--check-lengths", "256", str(cfg["cutoff_len"])])
    if action in ("train","check"):
        lengths(run, model, cfg["cutoff_len"])
    with (run / f"{name}-{action}.log").open("a",encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=run, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
        if proc.returncode:
            raise SystemExit(proc.returncode)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("action", choices=["plan","lengths","check","backward","train"])
    ap.add_argument("--variant", default="main")
    ap.add_argument("--model", type=Path, default=DS.parent / "models/DeepSeek-V2-Lite-Chat")
    ap.add_argument("--micro", type=int, choices=[1,2,4], default=4)
    a = ap.parse_args()
    launch(RUNS / check_name(a.run), check_name(a.variant), a.model.resolve(), a.action, a.micro)
