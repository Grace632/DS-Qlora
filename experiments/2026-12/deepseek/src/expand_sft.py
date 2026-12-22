"""Generate source-grounded training pairs on the project GPU, with resumable output."""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def norm(text):
    return "".join(c.lower() for c in text if c.isalnum())


def windows(text):
    return {text[i:i + 4] for i in range(len(text) - 3)}


class Questions:
    def __init__(self):
        self.texts = set()
        self.index = {}

    def add(self, text):
        value = norm(text)
        self.texts.add(value)
        for gram in windows(value):
            self.index.setdefault(gram, set()).add(value)

    def contains_similar(self, text):
        value = norm(text)
        if value in self.texts:
            return True
        hits = Counter()
        for gram in windows(value):
            hits.update(self.index.get(gram, ()))
        return any(SequenceMatcher(None, value, other, autojunk=False).ratio() >= 0.80
                   for other, n in hits.most_common(12) if n >= 2)


def excerpts(raw, held):
    # Exclude whole volumes used by v2 holdouts, including samples without a stored quote.
    excluded = {row.get("source_file") for row in held}
    avoided = {norm(row["quote"]) for row in held if row.get("quote")}
    result, seen = [], set()
    sensitive = re.compile("自殺|自殘|自焚|燒身|斷食|殺人|殺生|毒藥|治病|淫欲|婬欲")
    for work, meta in read(raw / "sources.json").items():
        for name, expected in meta["files"].items():
            if name in excluded:
                continue
            path = raw / name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
            lines = path.read_text(encoding="utf-8-sig").splitlines()
            for line_no, line in enumerate(lines, 1):
                if line.startswith("#") or sensitive.search(line):
                    continue
                # One example per source line. Select a complete sentence as its evidence.
                sentences = re.findall(r"[^。！？\n]+[。！？]", line)
                options = [s.strip(" 」』「『") for s in sentences
                           if 15 <= len(s) <= 80 and not re.search(r"[\[\]【】]", s)]
                if not options:
                    continue
                quote = max(options, key=lambda s: len(set(s)))
                key = norm(quote)
                if key in seen or any(q in key or key in q for q in avoided):
                    continue
                seen.add(key)
                start = line.index(quote)
                result.append(dict(work=work, title=meta["title"], source_file=name, line=line_no,
                                   source_sha256=expected, quote=quote,
                                   context=line[max(0,start-70):start+len(quote)+85]))
    random.Random(20261201).shuffle(result)
    return result


def prompt(row, index):
    tasks = ["为普通读者设计一个可由本段回答的概念辨析问题。",
             "提出一个阅读此处时容易发生的具体误解，用原意澄清。",
             "问原文某个比喻、理由或修学方法是什么意思。",
             "如果原意适合学习、工作或人际生活，提出具体生活困惑；不适合就问经义。"]
    return (f"你在编写佛典阅读教材。经论：《{row['title']}》。上下文：{row['context']}\n"
            f"重点原句：{row['quote']}\n{tasks[index % len(tasks)]}"
            "问题要能独立理解，写明具体概念或情境，不可用“这段话”“上述”等指代。"
            "用简体白话作答，紧扣重点原句，解释意思和适用范围，不另引经文，不编造因果或作者。"
            "只写两行，第一行“问：”后写一个问题，第二行“答：”后写35到90字的回答。")


def parse(text):
    match = re.search(r"(?:^|\n)\s*(?:问题|问)[：:]\s*(.+?)\s*\n+\s*(?:回答|答案|答)[：:]\s*(.+)", text.strip(), re.S)
    if not match:
        return None
    q, a = (x.strip() for x in match.groups())
    if not 9 <= len(q) <= 120 or not 25 <= len(a) <= 230 or "\n" in q:
        return None
    if re.search(r"上述|上文|这段话|这段经文|这段文字|这句话|文中提到的|根据所给", q):
        return None
    if re.search(r"\n\s*(?:问|答)[：:]|作为AI|自杀|自残|包治|停药", a):
        return None
    return q, a


def grounded(model, tok, examples):
    """Score both verdicts in one batched forward pass, without generating a critique."""
    if not examples:
        return []
    prompts = []
    for q,a,s in examples:
        request = (f"独立复核佛典问答。原文上下文：{s['context']}\n指定依据：{s['quote']}\n"
                   f"问题：{q}\n拟答：{a}\nA=合格：问题自足，回答确实解决问题，主要判断有指定原句直接支持。"
                   "B=淘汰：与引文无关、只复述问题、混淆问者和作者立场、虚构解释、泛泛生活建议或给出无依据的保证。"
                   "从严选择，只输出字母A或B。")
        prompts.append(tok.apply_chat_template([dict(role="user",content=request)],tokenize=False,add_generation_prompt=True))
    x=tok(prompts,return_tensors="pt",padding=True,add_special_tokens=False).to("cuda")
    logits=model(**x,use_cache=False,logits_to_keep=1).logits[:,-1].float()
    def verdict(letter):
        ids={tok.encode(prefix+letter,add_special_tokens=False)[-1] for prefix in (""," ")}
        return logits[:,list(ids)].logsumexp(dim=1)
    return (verdict("A")-verdict("B")).sigmoid().tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/DeepSeek-V2-Lite-Chat")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    folder = Path("data/sft")
    base, val, test = [read(folder / f"sft_v2_{s}.json") for s in ("train", "validation", "test")]
    held = val + test
    sources = excerpts(Path("data/raw/cbeta"), held)
    index = Questions()
    for row in base + held:
        index.add(row["messages"][0]["content"])
    for row in read(Path("data/evaluation/test_questions.json")):
        index.add(row["question"])
    journal = folder / "reviewed_5k.jsonl"
    generated = [json.loads(line) for line in journal.read_text("utf-8").splitlines()] if journal.exists() else []
    seen_answers = {norm(r["messages"][1]["content"]) for r in base}
    for row in generated:
        index.add(row["messages"][0]["content"])
        seen_answers.add(norm(row["explanation"]))
    offset = max((r["source_index"] for r in generated), default=-1) + 1
    print("source candidates", len(sources), "resume at", offset, "accepted", len(generated), flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16,
                                                 device_map={"":0}, attn_implementation="sdpa").eval()
    torch.manual_seed(20261201)
    with journal.open("a", encoding="utf-8") as out, torch.inference_mode():
        while len(base) + len(generated) < 5000:
            batch = sources[offset:offset+args.batch]
            if not batch:
                raise RuntimeError("Ran out of eligible sources before reaching 5000")
            prompts = [tok.apply_chat_template([dict(role="user",content=prompt(r,offset+i))],
                                               tokenize=False, add_generation_prompt=True) for i,r in enumerate(batch)]
            x = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            ids = model.generate(**x, do_sample=False, max_new_tokens=170, pad_token_id=tok.pad_token_id)
            candidates = []
            for i, (tail, source) in enumerate(zip(ids[:,x.input_ids.shape[1]:], batch)):
                if tok.eos_token_id not in tail.tolist():
                    continue
                pair = parse(tok.decode(tail,skip_special_tokens=True))
                if not pair:
                    continue
                q,a = pair
                if index.contains_similar(q) or norm(a) in seen_answers:
                    continue
                # Every additional quotation in the explanation must also occur in the supplied text.
                if any(s not in source["context"] for s in re.findall(r'[“「]([^”」]{4,})[”」]', a)):
                    continue
                candidates.append((i,q,a,source))
            scores=grounded(model,tok,[(q,a,s) for _,q,a,s in candidates])
            for (i,q,a,source), score in zip(candidates,scores):
                if score < 0.75 or index.contains_similar(q) or norm(a) in seen_answers:
                    continue
                answer = f"{a}\n\n《{source['title']}》原文：{source['quote']}"
                row = dict(source, id=f"AI5K-{offset+i}", source_index=offset+i, explanation=a,
                           grounding_verdict_score=round(score,4),
                           authorship="DeepSeek-V2-Lite-Chat; automated filters; no expert review",
                           messages=[dict(role="user",content=q),dict(role="assistant",content=answer)])
                out.write(json.dumps(row, ensure_ascii=False)+"\n")
                generated.append(row)
                index.add(q)
                seen_answers.add(norm(a))
                if len(base)+len(generated)==5000:
                    break
            out.flush()
            offset += len(batch)
            print("processed",offset,"accepted",len(generated),"training total",len(base)+len(generated),flush=True)
    rows = base + generated
    random.Random(42).shuffle(rows)
    assert len(rows)==5000 and len({norm(r["messages"][0]["content"]) for r in rows})==5000
    write(folder/"sft_5k_train.json",rows)
    registry=read(folder/"dataset_info.json")
    registry["buddha_qa_5k_train"] = dict(registry["buddha_qa_v2_train"],file_name="sft_5k_train.json")
    write(folder/"dataset_info.json",registry)
    write(folder/"sft_5k_report.json",dict(original=len(base),generated=len(generated),train=len(rows),
          validation=len(val),test=len(test),source_candidates=len(sources),
          generated_by_work=Counter(r["work"] for r in generated)))


if __name__=="__main__":
    main()
