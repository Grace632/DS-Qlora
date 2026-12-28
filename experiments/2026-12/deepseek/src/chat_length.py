"""Interactive Base/QLoRA chat using one shared 4-bit DeepSeek base."""
import argparse
import contextlib
import time

from answer_length import bounded_answer, count_chars
from citation_guard import display_answer, FALLBACK


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='models/DeepSeek-V2-Lite-Chat')
    parser.add_argument('--adapter', default='checkpoints/adapter_final')
    parser.add_argument('--mode', choices=('base', 'qlora'), default='qlora')
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--top-p', type=float, default=0.9)
    parser.add_argument('--max-new-tokens', type=int, default=768)
    parser.add_argument('--repetition-penalty', type=float, default=1.08)
    parser.add_argument('--max-context-tokens', type=int, default=2048)
    parser.add_argument('--system-prompt-file', default=None)
    args = parser.parse_args()
    from pathlib import Path
    system_prompt = (Path(args.system_prompt_file).read_text('utf-8').strip()
                     if args.system_prompt_file else None)
    if args.temperature < 0 or not 0 < args.top_p <= 1 or args.max_new_tokens < 1:
        parser.error('temperature/top-p/max-new-tokens outside valid range')
    if args.repetition_penalty <= 0 or args.max_context_tokens <= args.max_new_tokens:
        parser.error('context limit must exceed generation length; repetition penalty must be positive')
    from test_model import load
    tokenizer, base = load(args.model)
    from peft import PeftModel
    adapted = PeftModel.from_pretrained(base, args.adapter, is_trainable=False)
    adapted.eval()
    base.eval()
    print('单轮模式，正文150至400字。命令 /mode base、/mode qlora、/quit')

    def generate(instructions):
        turns = instructions + [{'role': 'user', 'content': question}]
        inputs = tokenizer.apply_chat_template(turns, tokenize=True, add_generation_prompt=True,
                                               return_tensors='pt', return_dict=True)
        if inputs['input_ids'].shape[1] + args.max_new_tokens > args.max_context_tokens:
            raise OverflowError('问题过长，请缩短后重试。')
        inputs = {k: v.to('cuda') for k, v in inputs.items()}
        sampling = args.temperature > 0
        import torch
        adapter_context = adapted.disable_adapter() if args.mode == 'base' else contextlib.nullcontext()
        with adapter_context, torch.inference_mode():
            out = adapted.generate(**inputs, max_new_tokens=args.max_new_tokens,
                do_sample=sampling, temperature=args.temperature if sampling else None,
                top_p=args.top_p if sampling else None, repetition_penalty=args.repetition_penalty,
                use_cache=True, pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(out[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()

    while True:
        try:
            question = input('\n你：').strip()
        except (EOFError, KeyboardInterrupt):
            print('\n退出。')
            break
        if not question:
            continue
        if question in ('/quit', '/exit', '退出'):
            break
        if question in ('/mode base', '/mode qlora'):
            args.mode = question.split()[1]
            print(f'已切换到 {args.mode}。')
            continue
        start = time.monotonic()
        def attempt(hint):
            prompt = ((system_prompt or '') + '\n' + hint).strip()
            return generate([{'role': 'system', 'content': prompt}])

        def verify(text):
            checked = display_answer(text)
            if checked == FALLBACK:
                return None
            return checked[len(text):].strip()

        try:
            body, label, lengths = bounded_answer(attempt, verify)
        except OverflowError as error:
            print(error)
            continue
        print('各次正文长度', lengths)
        if body is None:
            print('未取得长度合规、完整且通过显式引文检查的回答，本次未展示正文。')
        else:
            print(f'助手（{args.mode}，{count_chars(body)}字）：{body}')
            print(label)


if __name__ == '__main__':
    main()
