"""Compare answer-token loss for base and adapter on the original v2 test split."""
import argparse
import json
import math
from contextlib import nullcontext
from pathlib import Path

import torch
from peft import PeftModel

from test_model import load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/DeepSeek-V2-Lite-Chat")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--test", default="data/sft/sft_v2_test.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = json.loads(Path(args.test).read_text("utf-8"))
    tokenizer, base = load(args.model)
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False).eval()
    nll = {"base": 0.0, "qlora": 0.0}
    tokens = 0
    with torch.inference_mode():
        for row in rows:
            messages = row["messages"]
            full = tokenizer.apply_chat_template(messages, tokenize=True)
            prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
            assert full[:len(prompt)] == prompt and len(full) > len(prompt)
            ids = torch.tensor([full], device="cuda")
            labels = ids.clone()
            labels[:, :len(prompt)] = -100
            count = len(full) - len(prompt)
            for mode in nll:
                with model.disable_adapter() if mode == "base" else nullcontext():
                    loss = model(input_ids=ids, labels=labels, use_cache=False).loss.item()
                assert math.isfinite(loss)
                nll[mode] += count * loss
            tokens += count
    report = {"test_file": args.test, "rows": len(rows), "answer_tokens_including_eos": tokens,
              "mean_answer_token_loss": {key: value / tokens for key,value in nll.items()}}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
