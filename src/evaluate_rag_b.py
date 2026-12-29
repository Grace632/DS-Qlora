"""固定 B 组协议和生活 17 题。用 bash run-rag-b.sh 依次调用检索和生成环境。"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / 'experiments/2026-12/v3'
PROTOCOL = ROOT / 'rag_b_protocol'
if not PROTOCOL.is_dir():
    PROTOCOL = V3 / 'evaluation/rag/B组重测'
RAW = V3.parent / 'deepseek/data/raw/cbeta'
sys.path[:0] = [str(V3), str(PROTOCOL), str(ROOT / 'src')]
import rag_chat as chat
from rag_evidence import verified_text


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def inputs():
    path = PROTOCOL / 'life17_input.json'
    if (digest(path) != '0185d13c0c961af9f6cbcb769f620b99d6db157aec82894464a26db43feac1c9'
            or digest(PROTOCOL / 'protocol.py') != '6ed59f3044f16c845e89852f9a66a870ba613b507ccc000e4dce0dbf30fdcffd'):
        raise ValueError('B 组协议或 17 道开发题发生变化')
    return read(path)


def signature():
    files = [Path(__file__), PROTOCOL / 'protocol.py', PROTOCOL / 'life17_input.json',
             V3 / 'rag_chat.py', V3 / 'rag_evidence.py', V3 / 'evaluate.py',
             ROOT / 'src/rag_store.py', ROOT / 'src/rag_hybrid.py', ROOT / 'src/rag_semantic.py',
             ROOT / 'data/rag/manifest.json', ROOT / 'data/rag/v3/manifest.json',
             ROOT / 'data/seeds/rag_v3_scenarios.tsv', ROOT / 'data/seeds/rag_v3_passages.tsv',
             ROOT / 'data/seeds/seed_candidates_75_audit_v4.csv']
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def retrieve(out, questions):
    from rag_store import Retriever, MODEL, WEIGHTS_SHA
    if digest(MODEL / 'pytorch_model.bin') != WEIGHTS_SHA:
        raise ValueError('BGE-M3 权重不符')
    engine = Retriever('cpu')
    evidence = []
    for item in questions:
        start = time.perf_counter()
        q = item['question']
        if chat.DANGER.search(q):
            raise ValueError('安全分流题不能强制引用')
        hits = engine.search(q, k=3, mode='v3')
        options = chat.shortlist(chat.candidates(RAW, hits), hits, ROOT)
        if not options:
            raise ValueError(f"{item['id']} 无可核验候选，停止 B 组评测")
        vector = engine.encoder.encode([q])[0]
        for j in range(0, len(options), 12):
            batch = options[j:j+12]
            values = engine.encoder.encode([o['quote'] for o in batch]) @ vector
            for option, score in zip(batch, values):
                option['score'] = float(score)
        options.sort(key=lambda o: -o['score'])
        evidence.append(dict(item, retrieved=[h['id'] for h in hits], ranked=options,
                             semantic_id=hits[0].get('anchor', {}).get('id'),
                             seconds=round(time.perf_counter()-start, 4)))
        print(item['id'], options[0]['chunk_id'], flush=True)
    save(out / 'evidence.json', evidence)
    save(out / 'retrieval.json', dict(files=signature(), evidence=digest(out / 'evidence.json')))


def verify(out, questions):
    meta = read(out / 'retrieval.json')
    if meta != dict(files=signature(), evidence=digest(out / 'evidence.json')):
        raise ValueError('代码、索引清单或候选变更，请使用新目录')
    data = read(out / 'evidence.json')
    sources = read(RAW / 'sources.json')
    with (ROOT / 'data/rag/chunks.jsonl').open(encoding='utf-8') as stream:
        chunks = {c['id']: c for c in map(json.loads, stream)}
    for q, item in zip(questions, data, strict=True):
        if any(item[k] != q[k] for k in ('id', 'question')):
            raise ValueError('题目不一致')
        ref = item['ranked'][0]
        chunk = chunks[ref['chunk_id']]
        text = verified_text(RAW, sources, chunk)
        a, b = ref['start'], ref['end']
        if (chunk['id'] not in item['retrieved'] or not chunk['start'] <= a < b <= chunk['end']
                or any(ref[k] != chunk[k] for k in ('source_file', 'source_sha256', 'title', 'work'))
                or text[a:b] != ref['quote'] or ref['score'] != max(o['score'] for o in item['ranked'])):
            raise ValueError(f"{q['id']} 候选核验失败")
    return data


def generate(out, data):
    import protocol
    import torch
    from evaluate import load_model
    base = Path(os.environ['V3_HOME']) / 'models/DeepSeek-V2-Lite-Chat'
    lock, adapter = chat.validate(base)
    protocol.lock = lock
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('请选择一张支持 BF16 的 GPU')
    config = dict(lock=lock, gpu=torch.cuda.get_device_name(0), arm='B+RAG-V3',
                  retrieval=read(out / 'retrieval.json'))
    meta = out / 'b_config.json'
    path = out / 'b_results.jsonl'
    if meta.exists() or path.exists():
        if read(meta) != config:
            raise ValueError('运行配置已变更，请另建目录')
    else:
        save(meta, config)
    done = [json.loads(line) for line in path.read_text('utf-8').splitlines()] if path.exists() else []
    for row, item in zip(done, data[:len(done)], strict=True):
        if (row['arm'] != config['arm'] or row['citation'] != item['ranked'][0]
                or any(row[k] != item[k] for k in ('id', 'question', 'retrieved'))):
            raise ValueError('已有回答与本轮不一致')
    if len(done) == len(data):
        return
    pair = load_model(base, adapter)
    pair[1].requires_grad_(False)
    with path.open('a', encoding='utf-8') as f:
        for item in data[len(done):]:
            ref = item['ranked'][0]
            title, quote = ref['title'], ref['quote']
            request = dict(question=item['question'], title=title, quote=quote,
                           prefix=f'《{title}》里有句话：“{quote}”')
            answer = protocol.infer('B', request, pair)
            row = dict(id=item['id'], question=item['question'], arm=config['arm'],
                       citation=ref, retrieved=item['retrieved'], semantic_id=item['semantic_id'],
                       utc=datetime.now(timezone.utc).isoformat(), **answer)
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
            f.flush()
            os.fsync(f.fileno())
            print(row['id'], row['issues'], row['seconds'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['retrieve', 'generate'])
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    qs = inputs()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.phase == 'retrieve' and not (args.out / 'retrieval.json').exists():
        retrieve(args.out, qs)
    verified = verify(args.out, qs)
    if args.phase == 'generate':
        generate(args.out, verified)
    print('DONE', args.phase, len(verified))
