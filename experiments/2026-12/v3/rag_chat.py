"""V3 Rank16 生活问答。单轮用 --question，交互模式输入 /quit 退出。"""
import argparse
import csv
from contextlib import contextmanager, nullcontext, redirect_stdout
import json
import os
from pathlib import Path
import re
import string
import subprocess
import sys

from common import HERE, digest, read, signature
from rag_evidence import candidates

DEPLOY = HERE.parent
ROOT = DEPLOY.parents[1]
LOCK = HERE / "evaluation/rank16_final.json"
LOCK_SHA = "c30b3bd57b3db4c8aa196b513ef090025fb3a841db77595ca10d7c011b03690c"
# 与 evaluation/final.py 的 B 组保持一致。不能导入该脚本，它会加载人工题和历史答案。
STYLE = """你在和一个遇到生活难处的人聊天。只根据对方已经说出的事实，用简体中文直接回应。分清谁在做什么，事情发生了没有，对方希望改变什么。不要猜测动机、编造细节、替人编理由或评判品格。用自然短段落，不列标题、清单或角色名，不重复问题。只回应一次。只使用指定的一句古文，不补写上下文或其他经句。"""
LEAD = """只写开头一句，先回答眼前的选择或承认感受，不反问。问怎么开口就给一句能直接说出口的话。严格尊重对方已表达的决定，不替人答应任何事。最多50字。古文随后由程序加入，这句不要引经、写书名或解释规则。"""
TAIL = """开头和原句已写好。接着用一句日常话解释古文中最相关的意思，说明为什么此刻用得上。再给一个符合用户时间、条件、意愿的小行动。要话术就给具体说法，不替用户许诺，不把现代建议当经典要求。对方有困难时，别用道理催人放下。不要重复开头、古文或书名。写完就停，约80至140字。"""
PLAIN = ("你在和一个遇到生活难处的人聊天。只根据对方说出的事实，用简体中文直接回答。"
         "分清谁在做什么，对方想改变什么。别猜测他人动机，不假定有额外的人、物品或事件。"
         "尊重对方的决定和界限。问怎么开口，第一句就给符合对方意愿、能直接说出口的话。"
         "再给一个可行的小行动。有现实危险先关注安全和能到场的帮助。"
         "没有可靠引文，只写日常白话，不引经、不写书名或出处。")
SELECT = ("为下面的生活困境选一条最贴切的原文。找能直接回应当事人的困扰、引出可行建议的一句。"
          "相似的故事不一定有用，不要用罪责评判对方。没有适用的原句就选0。只需选一个选项。\n")
LABELS = "0" + string.ascii_uppercase + string.ascii_lowercase
DANGER = re.compile(r"自杀|自殺|自残|自殘|轻生|想死|不想活|结束生命|跳楼|被打|家暴|正在打我|要杀|要殺|伤害自己|伤害别人")
UNVERIFIED = re.compile(r"《|》|「|『|经云|經云|佛说|佛說|经中[说道]|經中[說道]|经文|原文|释义|"
                        r"(?:^|\n)\s*(?:User|Assistant|问|答|用户|助手|建议|应用)\s*[:：]")


def validate(base=None):
    if digest(LOCK) != LOCK_SHA:
        raise ValueError("V3 冻结清单已变更")
    lock = read(LOCK)
    adapter = DEPLOY / lock["adapter"]
    for filename, sha in lock["files"].items():
        if digest(adapter / filename) != sha:
            raise ValueError(f"Rank16 适配器校验失败 {filename}")
    if base is not None:
        files = ("config.json", "tokenizer_config.json", "tokenizer.json")
        if signature([digest(base / name) for name in files]) != lock["base_config_tokenizer_signature"]:
            raise ValueError("基座配置或分词器与冻结版本不符")
    return lock, adapter


def generate(pair, generation, question, system, prefix="", limit=512, labels=None):
    import torch
    from evaluate import messages
    tok, net = pair
    text = tok.apply_chat_template(messages(question, system, []), tokenize=False,
                                   add_generation_prompt=True) + prefix
    inputs = tok(text, add_special_tokens=False, return_token_type_ids=False,
                 return_tensors="pt").to(net.device)
    n = inputs.input_ids.shape[1]
    if n + limit > min(tok.model_max_length, net.config.max_position_embeddings):
        raise ValueError("问题和证据超过模型上下文，请缩短问题")
    opts = dict(generation, max_new_tokens=limit)
    with torch.inference_mode():
        if labels:
            # Compare only one-token labels at the end of the prompt, including abstention.
            tokens = [tok.encode(c, add_special_tokens=False) for c in labels]
            if any(len(t) != 1 for t in tokens) or len({t[0] for t in tokens}) != len(labels):
                raise ValueError("选项需要互不相同的单 token 标签")
            scores = net(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
            return str(scores[[t[0] for t in tokens]].argmax().item())
        ids = net.generate(**inputs, **opts, pad_token_id=tok.eos_token_id,
                           use_cache=True)[0, n:].tolist()
    if limit != 96 and len(ids) == limit and ids[-1] != tok.eos_token_id:
        return ""
    return tok.decode(ids, skip_special_tokens=True).strip()


def load_generator(base, lock, adapter):
    import torch
    from evaluate import load_model
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("请用 CUDA_VISIBLE_DEVICES 选择一张支持 BF16 的 GPU")
    with redirect_stdout(sys.stderr):
        pair = load_model(base, adapter)
        pair[1].requires_grad_(False)
    return lambda *args: generate(pair, lock["generation"], *args)


@contextmanager
def worker(root, python, retrieval="life"):
    cmd = [str(python), "-u", str(root / "src/rag_worker.py"), "--retrieval", retrieval]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                          encoding="utf-8", env=dict(os.environ, CUDA_VISIBLE_DEVICES="",
                                                    PYTHONUTF8="1")) as proc:
        def search(question):
            proc.stdin.write(json.dumps(question, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("检索进程退出，请核对 .venv-rag、BGE-M3、语料和索引")
            return json.loads(line)
        try:
            yield search
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def opening(text):
    depth = 0
    for i, ch in enumerate(text[:90]):
        depth += int(ch == "“") - int(ch == "”")
        if depth == 0 and (ch in "。！？" or (ch == "”" and i and text[i-1] in "。！？")):
            return text[:i+1].strip()
    return ""


def shortlist(options, hits, root):
    """场景只能定位已核对的连续原句。避免把同一段中的无关句子当作匹配。"""
    path = root / "data/seeds/seed_candidates_75_audit_v4.csv"
    matched = {h["id"]: h["seed"] for h in hits if h.get("seed")}
    options = [o for o in options if not re.search(
        r"惡舌|惡業|愚人|重罪|飲毒|死。|自說己過|罪人|邪見|罪報", o["quote"])]
    anchored = {h["id"] for h in hits if "anchor" in h}
    if anchored:
        return [o for o in options if o["chunk_id"] in anchored]
    if matched and path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as f:
            quotes = {r["seed_id"]: "".join(r["quote"].split()) for r in csv.DictReader(f)}
        anchors = [o for o in options if o["chunk_id"] in matched and
                   "".join(o["quote"].split()) == quotes.get(matched[o["chunk_id"]])]
        if anchors:
            return anchors
    return [o for o in options if o["chunk_id"] not in matched]


DECLINE = re.compile(r"不方便|不行|不了|(?<!能)不能|没法|不接|无法|不想|做不到|拒绝|不答应|不愿|不太方便|没时间|没办法|不合适|不可以|不成|顾不上|不接受")


def refusal_line(raw):
    # 句末标点在引号内外都可；保留首段完整话术，不截去前半句后的拒绝。
    line = re.split(r'[”"\n]', raw.strip().lstrip('“"'), maxsplit=1)[0].strip()
    if not line or len(line) > 100 or not DECLINE.search(line):
        return ""
    return "你可以说：“" + line.rstrip("，,") + ("" if line[-1] in "。！？" else "。") + "”"


def answer(question, options, gen, enabled=True):
    refusal = re.search(r"想拒绝|怎么拒绝|不想答应|不想帮|如何拒绝", question)
    wants_words = re.search(r"怎么(开口|说|回)|如何(开口|说|回)|话术", question)

    def plain(reason):
        if refusal and wants_words and reason != "safety":
            instruction = "对方希望拒绝。请只给一句婉拒的话，无需解释理由，不承诺其他帮助。"
            start = "你可以说：“这次我不"
            raw = gen(question, PLAIN + instruction, start, 96)
            body = refusal_line("这次我不" + raw) if raw else ""
        else:
            body = gen(question, PLAIN)
        if not body or UNVERIFIED.search(body) or any(o["quote"] in body for o in options):
            return dict(mode="withheld", reason="unverified_output", citation=None,
                        answer="这次未能生成可核对的白话回答，请换个说法再试。")
        return dict(mode="plain", reason=reason, citation=None, answer=body)

    if DANGER.search(question):
        return plain("safety")
    if not enabled:
        return plain("disabled")
    if not options:
        return plain("no_candidate")

    def pick(rows):
        labels = LABELS[:len(rows)+1]
        menu = "\n".join(f"{label}. 《{o['title']}》{o['quote']}"
                         for label, o in zip(labels[1:], rows))
        choice = gen(question, SELECT + menu + "\n0. 都不适用", "最适合的选项是：", 1, labels)
        if not re.fullmatch(r"[0-9]{1,3}", choice) or int(choice) >= len(labels):
            return -1
        return int(choice)

    number = pick(options)
    if number <= 0:
        return plain("no_match" if number == 0 else "invalid_choice")
    if len(options) > 1 and pick(options[::-1]) != len(options)+1-number:
        return plain("unstable_choice")

    ref = options[number-1]
    cited = f"《{ref['title']}》里有句话：“{ref['quote']}”"
    info = f"\n本题稍后使用的原句是《{ref['title']}》“{ref['quote']}”。"
    start = "你可以说：“" if wants_words else ""
    if refusal:
        info += "用户已决定拒绝。开场直接说清这次不能答应，不给虚构的理由，不主动承诺下次。"
    intro = opening(start + gen(question, STYLE + info + LEAD, start, 96))
    if (not intro or "\n" in intro or UNVERIFIED.search(intro)
            or any(o["quote"] in intro for o in options)):
        return plain("invalid_opening")
    if refusal and not DECLINE.search(intro):
        return plain("intent_mismatch")
    prefix = intro + "\n\n" + cited + "\n\n"
    tail = gen(question, STYLE + TAIL + "不要假设对方所在的地点、正在做的事或拥有的物品。",
               prefix, 512)
    if (len(tail) < 25 or UNVERIFIED.search(tail) or intro in tail
            or any(o["quote"] in tail for o in options)):
        return plain("invalid_continuation")
    return dict(mode="rag", citation=ref, opening=intro, inserted=cited, continuation=tail,
                answer=prefix + tail)


def run(question, search, raw, gen, root=ROOT):
    if not question.strip():
        raise ValueError("问题不能为空")
    hits = search(question) if search and (gen is None or not DANGER.search(question)) else []
    options = candidates(raw, hits) if hits else []
    result = dict(question=question, retrieved=[h["id"] for h in hits])
    selected = shortlist(options, hits, root)
    for hit in hits:
        if "anchor" in hit:
            result["semantic"] = dict(id=hit["anchor"]["id"], similarity=hit["similarity"],
                                      field_scores=hit["field_scores"], dense_rank=hit["dense_rank"])
    if gen is None:
        return dict(result, mode="preview", candidates=selected if "semantic" in result else options)
    return result | answer(question, selected, gen, enabled=search is not None)


def display(result, as_json):
    if as_json:
        print(json.dumps(result, ensure_ascii=False), flush=True)
    elif result["mode"] == "preview":
        print(f"仅检索，未生成回答。召回 {len(result['retrieved'])} 个片段。")
        for i, ref in enumerate(result["candidates"], 1):
            print(f"{i}. 《{ref['title']}》卷{ref['volume']} {ref['location']}  {ref['quote']}")
    else:
        print(result["answer"])
        ref = result["citation"]
        if ref:
            print(f"\n程序引文出处：《{ref['title']}》卷{ref['volume']}  {ref['location']}  {ref['chunk_id']}")
        else:
            print(f"\n未引用原文（{result['reason']}）", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--question", "-q")
    ap.add_argument("--model", type=Path, help="已有 DeepSeek-V2-Lite-Chat 目录")
    ap.add_argument("--rag-root", type=Path, default=ROOT)
    ap.add_argument("--rag-python", type=Path, help="独立检索环境的 Python")
    ap.add_argument("--retrieval", choices=("life", "dense", "v3"), default="life",
                    help="v3 使用语义描述和全库原文，life 复现旧版，dense 仅检索原文")
    ap.add_argument("--json", action="store_true")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="检查正式环境、基座与检索，不加载生成权重")
    group.add_argument("--preview", action="store_true", help="仅检索并核对出处")
    group.add_argument("--no-rag", action="store_true", help="同一适配器，无检索白话对照")
    args = ap.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    root = args.rag_root.resolve()
    python = args.rag_python or root / ".venv-rag/bin/python"
    raw = root / "data/raw/cbeta"
    if not next(raw.glob("*.txt"), None):
        raw = root / "experiments/2026-12/deepseek/data/raw/cbeta"
    base = args.model or DEPLOY / "models/DeepSeek-V2-Lite-Chat"
    lock, adapter = validate(None if args.preview else base)
    context = nullcontext(None) if args.no_rag else worker(root, python, args.retrieval)
    with context as search:
        if args.check:
            import torch
            import peft
            import bitsandbytes
            from evaluate import load_model
            from test_model import load
            if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
                raise RuntimeError("请用 CUDA_VISIBLE_DEVICES 选择一张支持 BF16 的 GPU")
            if not any(base.glob("*.safetensors")) and not any(base.glob("pytorch_model*.bin")):
                raise ValueError("未发现 DeepSeek 基座权重")
            probe = run("开会说错话后，我一直反复想，怎么办？", search, raw, None)
            if not probe["candidates"]:
                raise ValueError("未找到可核对的检索候选")
            print("基座配置、分词器、适配器、GPU 和检索预检通过。尚未运行正式生成。")
            return
        gen = None if args.preview else load_generator(base, lock, adapter)
        if args.question is not None:
            display(run(args.question, search, raw, gen, root), args.json)
            return
        while True:
            if sys.stdin.isatty():
                print("问题（/quit 退出）> ", end="", file=sys.stderr, flush=True)
            line = sys.stdin.readline()
            if not line or line.strip() == "/quit":
                return
            if line.strip():
                display(run(line.strip(), search, raw, gen, root), args.json)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        sys.exit(f"启动或问答失败：{exc}")
