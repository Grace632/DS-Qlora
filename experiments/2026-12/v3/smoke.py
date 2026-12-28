"""Offline CPU integration test. No 16B weights, no BGE download, no real scores."""
import argparse
import math
import sys
import tempfile
from pathlib import Path

from common import DS, RUNS, check_name, dump, read, schedule
from train_v3 import encode, verify
from evaluate import batch, generate
from retrieve import ROOT, probe_metrics


def check_data(run):
    report = verify(run)
    groups = read(run / "groups.json")
    assert sum(map(len,groups.values())) + report["excluded"] == report["input_count"]
    for attr in ("family","id","question"):
        sets = [{r[attr] for r in g} for g in groups.values()]
        assert sum(map(len,sets)) == len(set.union(*sets))
    assert not any(report["splits"][s]["old_exact"] for s in ("val","test"))
    for plan in report["plans"].values():
        assert plan["steps"] == schedule(report["splits"][plan["split"]]["n"])
    print("verified partitions", {k:len(v) for k,v in groups.items()}, flush=True)


def faiss_check(tmp):
    import numpy as np
    sys.path.insert(0, str(ROOT / "src"))
    from rag_store import corpus, run_faiss
    rows, _ = corpus()
    assert len(rows) == 10197
    x = np.eye(5,1024,dtype="float32")
    path = tmp / "sample.faiss"
    assert run_faiss("build",path,x)["count"] == 5
    result = run_faiss("search",path,x[2:3],5)
    assert result[0][0] == [2,1.]
    h = rows[0]
    probe = dict(id="q", work=h["work"], quote=h["text"][50:80])
    assert probe_metrics([probe], {"q":[h]})["anchor_hit@1"] == 1
    print("verified pinned corpus and synthetic FAISS round trip", flush=True)
    return h


def tiny(run, model_path, tmp, h):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer, DeepseekV2Config, DeepseekV2ForCausalLM
    torch.manual_seed(42)
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    config = DeepseekV2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
            q_lora_rank=None, kv_lora_rank=8, qk_nope_head_dim=8, qk_rope_head_dim=8,
            v_head_dim=8, first_k_dense_replace=1, max_position_embeddings=4096,
            bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id)
    base = DeepseekV2ForCausalLM(config)
    base_state = {k:v.clone() for k,v in base.state_dict().items()}
    targets = ["q_proj","kv_a_proj_with_mqa","kv_b_proj","o_proj"]
    model = get_peft_model(base,LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                                           lora_dropout=.05, target_modules=targets))
    params = [p for p in model.parameters() if p.requires_grad]
    assert len(params) == 8
    opt = torch.optim.AdamW(params,lr=1e-4)
    rows = read(run/"data/train.json")
    losses = []
    for r in rows[:2]:
        ids, labels = encode(tok, r["messages"])
        assert labels[0]==-100 and labels[-1]==tok.eos_token_id
        before = [p.clone().detach() for p in params]
        loss = model(input_ids=torch.tensor([ids]),labels=torch.tensor([labels]),use_cache=False).loss
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params,1.)
        assert torch.isfinite(grad) and grad > 0 and math.isfinite(loss.item())
        opt.step()
        opt.zero_grad()
        assert any(not torch.equal(p,b) for p,b in zip(params,before))
        losses.append(loss.item())
    model.eval()
    model.save_pretrained(tmp/"tiny",save_embedding_layers=False)
    other = DeepseekV2ForCausalLM(config)
    other.load_state_dict(base_state)
    restored = PeftModel.from_pretrained(other,tmp/"tiny").eval()
    with torch.no_grad():
        x = torch.tensor([ids[:12]])
        assert torch.equal(model(x).logits,restored(x).logits)
    qs = read(run/"questions/dev.json")[:2]
    meta = dict(k=1,system="请简短回答。",budget=3)
    hits = {q["id"]:[h] for q in qs}
    path = tmp/"answers.json"
    def gen(ms,n):
        assert h["text"] in ms[0]["content"] and ms[-1]["role"]=="user"
        return generate(tok, restored, ms, n)
    batch(path,meta,qs,hits,gen,1)
    out = batch(path,meta,qs,hits,gen)
    assert len(out["results"])==2
    batch(path,meta,qs,hits,None)
    print("verified tiny DeepSeek V2 CPU LoRA update/reload + RAG prompt + resume",losses)
    from transformers import Trainer, TrainingArguments
    from checkpoint_steps import CheckpointSteps
    steps = schedule(17)
    # Tiny inputs keep the real Trainer's checkpoint and validation cycle cheap on CPU.
    item = dict(input_ids=ids[:10],labels=ids[:10],attention_mask=[1]*10)
    args = TrainingArguments(output_dir=str(tmp/"trainer"),use_cpu=True,report_to="none",
        per_device_train_batch_size=4,gradient_accumulation_steps=2,num_train_epochs=2,
        save_strategy="steps",eval_strategy="steps",eval_steps=steps[-1],save_steps=steps[-1],
        save_total_limit=4,disable_tqdm=True,save_only_model=True)
    trainer = Trainer(model=model,args=args,train_dataset=[item]*17,eval_dataset=[item],
                      callbacks=[CheckpointSteps(steps)])
    trainer.train()
    assert [r["step"] for r in trainer.state.log_history if "eval_loss" in r]==steps
    assert all((tmp/f"trainer/checkpoint-{n}/adapter_model.safetensors").is_file() for n in steps)
    print("verified Trainer evaluation and checkpoint steps",steps)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--tokenizer",type=Path,default=RUNS/"tokenizer")
    a = p.parse_args()
    run = RUNS/check_name(a.run)
    check_data(run)
    with tempfile.TemporaryDirectory(dir=RUNS) as folder:
        tmp = Path(folder)
        h = faiss_check(tmp)
        tiny(run,a.tokenizer,tmp,h)
