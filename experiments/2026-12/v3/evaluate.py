"""One independent answer per condition. Resume only identical runs."""
import argparse
from collections import defaultdict
from pathlib import Path
import time

from common import DS, RUNS, check_name, digest, dump, read, signature
from retrieve import cached
from train_v3 import verify
from citation_guard import inspect_answer, display_answer

SYSTEM = (DS / "configs/system_prompt_final.txt").read_text("utf-8").strip()
GUIDE = ("以下是检索候选，可能无关。只采用能支持回答的内容，不强行关联。"
         "转述应说明是义理解释。若直接引用，只能逐字使用所给文本，独立一行写作《经名》原文：“原句”。"
         "没有合适证据就说明局限。危急处境先回应安全需要。")


def messages(question, system, hits):
    if hits:
        context = "\n".join(f"《{h['title']}》 {h['location']}\n{h['text']}" for h in hits)
        system = "\n".join([system, GUIDE, context]).strip()
    return ([dict(role="system", content=system)] if system else []) + [
        dict(role="user", content=question)]


def generate(tok, model, ms, budget):
    import torch
    x = tok.apply_chat_template(ms, tokenize=True, add_generation_prompt=True,
                                return_tensors="pt", return_dict=True)
    x = {k:v.to(model.device) for k,v in x.items()}
    n = x["input_ids"].shape[1]
    if n+budget > min(model.config.max_position_embeddings, tok.model_max_length):
        raise ValueError("证据和输出预算超过上下文")
    start = time.monotonic()
    with torch.inference_mode():
        y = model.generate(**x, max_new_tokens=budget, do_sample=False, repetition_penalty=1.08,
                           use_cache=True, pad_token_id=tok.eos_token_id)[0,n:].tolist()
    return dict(answer=tok.decode(y, skip_special_tokens=True).strip(), input_tokens=n,
                output_tokens=len(y), capped=len(y)==budget and y[-1]!=tok.eos_token_id,
                seconds=round(time.monotonic()-start,3))


def describe(adapter):
    if not adapter:
        return "base"
    return signature([digest(adapter / p) for p in ("adapter_model.safetensors","adapter_config.json")])


def load_model(path, adapter):
    from test_model import load
    tok, model = load(str(path))
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    return tok, model.eval()


def order(qs):
    # Balanced prefixes allow an early stop without taking only the first category.
    buckets = defaultdict(list)
    for q in qs:
        buckets[q.get("category","")].append(q)
    return [r for _,_,r in sorted(((i+.5)/len(b), signature(r["id"]),r)
                                  for b in buckets.values() for i,r in enumerate(b))]


def batch(path, meta, qs, hits, generator, limit=None):
    blob = read(path) if path.exists() else dict(meta=meta, results={})
    if blob["meta"] != meta:
        raise ValueError("配置、题目、模型或证据已变化，请另取实验名")
    for q in order(qs)[:limit]:
        key = q["id"]
        if key in blob["results"]:
            continue
        refs = hits[key][:meta["k"]] if meta["k"] else []
        if len(refs) != meta["k"]:
            raise ValueError("缓存召回不完整")
        ms = messages(q["question"], meta["system"], refs)
        out = generator(ms, meta["budget"])
        blob["results"][key] = dict(id=key, question=q["question"], category=q.get("category"),
            evidence=[h["id"] for h in refs], checks=inspect_answer(out["answer"]), **out)
        dump(path,blob)
        print(path.stem, len(blob["results"]), key, flush=True)
    return blob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("label", type=check_name)
    ap.add_argument("--model", type=Path, default=DS.parent / "models/DeepSeek-V2-Lite-Chat")
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--suite", choices=["dev","blind","legacy","legacy52","legacy30"], default="dev")
    ap.add_argument("--k", type=int, default=0, choices=[0,1,3,5])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-system", action="store_true")
    ap.add_argument("--historical", action="store_true")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--rag-root", type=Path)
    args = ap.parse_args()
    run = RUNS / check_name(args.run)
    verify(run)
    system = "" if args.no_system else SYSTEM
    budget = 512
    if args.historical:
        if args.suite not in ("legacy52","legacy30") or args.k or args.chat:
            ap.error("historical 仅用于 legacy52 / legacy30 无检索回归")
        system = ""
        budget = 128 if args.suite=="legacy52" else 192
    if args.limit is not None and args.limit <= 0:
        ap.error("--limit must be positive")
    if args.chat:
        tok, model = load_model(args.model, args.adapter)
        if args.k:
            import sys
            from retrieve import ROOT
            sys.path.insert(0,str((args.rag_root or ROOT).resolve()/"src"))
            from rag_store import Retriever
            retriever = Retriever(device="cpu")
        while True:
            q = input("问题（/quit 退出）> ").strip()
            if q == "/quit":
                break
            if q:
                refs = retriever.search(q, k=args.k) if args.k else []
                print(display_answer(generate(tok, model, messages(q, system, refs), budget)["answer"]))
                for h in refs:
                    print("候选依据", h["title"], h["location"], h["id"])
        return
    qs = read(run / f"questions/{args.suite}.json")
    cache = cached(run / f"retrieval/{args.suite}.json", qs) if args.k else {}
    meta = dict(questions=signature(qs), suite=args.suite, budget=budget, system=system,
                k=args.k, retrieval=signature(cache), guide=GUIDE if args.k else "",
                adapter=describe(args.adapter), base=signature([digest(args.model / p) for p in
                    ("config.json","tokenizer.json","tokenizer_config.json")]),
                greedy=True, repetition_penalty=1.08)
    path = run / f"results/{args.suite}/{args.label}.json"
    model_pair = None
    def answer(ms,n):
        nonlocal model_pair
        if model_pair is None:
            model_pair = load_model(args.model, args.adapter)
        return generate(*model_pair, ms, n)
    batch(path, meta, qs, cache.get("hits"), answer, args.limit)


if __name__ == "__main__":
    main()
