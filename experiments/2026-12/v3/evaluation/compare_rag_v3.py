"""比较检索结果，不加载生成模型。只在召回完成后读取评测参考引文。"""
import argparse
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RELEASE = HERE.parent / 'runs/release7430'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))
from src.rag_store import Retriever
from rag_chat import DANGER, shortlist
from rag_evidence import candidates

MODES = ('dense', 'life', 'v3')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def queries():
    for r in read(RELEASE / 'questions/dev.json')[:17]:
        yield 'dev17', r['id'], r['question']
    for r in read(RELEASE / 'data/test.json'):
        q, = [m['content'] for m in r['messages'] if m['role'] == 'user']
        yield 'test297', r['id'], q


def retrieve():
    engine = Retriever('cpu')
    raw = HERE.parents[1] / 'deepseek/data/raw/cbeta'
    results = []
    for n, (suite, key, question) in enumerate(queries(), 1):
        if DANGER.search(question):
            hits = {mode: [] for mode in MODES}
        else:
            hits = engine.retrieve(question, 3, MODES)
        for mode, items in hits.items():
            refs = shortlist(candidates(raw, items), items, ROOT) if items else []
            match = items[0].get('anchor') if items else None
            results.append(dict(suite=suite, id=key, question=question, mode=mode,
                                hits=items, refs=refs, semantic_id=match['id'] if match else '',
                                semantic_quote=match['quote'] if match else ''))
        if n % 50 == 0:
            print(n, flush=True)
    return results


def score(results):
    dev = read(HERE / 'life_refs.json')
    test = {r['id']: r for r in read(RELEASE / 'groups.json')['test']}
    for row in results:
        is_dev = row['suite'] == 'dev17'
        ref = (dev if is_dev else test)[row['id']]
        if ref['question'] != row['question']:
            raise ValueError(row['id'])
        hits, refs = row.pop('hits'), row.pop('refs')
        row['retrieved'] = ' | '.join(h['id'] for h in hits)
        row['first_candidate'] = refs[0]['quote'] if refs else ''
        row['gold'] = ref['quote']
        if not row['gold']:
            continue
        file = ref['file']+'.txt' if is_dev else ref['loc'].split(':')[0]
        row['source'] = file
        def rank(condition):
            return next((i for i, h in enumerate(hits, 1) if condition(h)), 0)
        row['book'] = rank(lambda h: h['work'] == file.split('_')[0])
        row['volume'] = rank(lambda h: h['source_file'] == file)
        row['quote'] = rank(lambda h: h['source_file'] == file and row['gold'] in h['text'])
        row['candidate_match'] = any(o['source_file'] == file and row['gold'] in o['quote']
                                     for o in refs)


def summarize(rows):
    labeled = [r for r in rows if r['gold']]
    metrics = {k: [sum(0 < r[k] <= n for r in labeled) for n in (1, 3)]
               for k in ('book', 'volume', 'quote')}
    return dict(total=len(rows), retrieved=sum(bool(r['retrieved']) for r in rows),
                semantic=sum(bool(r['semantic_id']) for r in rows), labeled=len(labeled),
                candidates=sum(r['candidate_match'] for r in labeled), **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    results = retrieve()
    score(results)
    summary = {suite: {m: summarize([r for r in results if r['suite'] == suite and r['mode'] == m])
                       for m in MODES} for suite in ('dev17', 'test297')}
    with (output / 'retrieval.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n', 'utf-8')
    print(summary)


if __name__ == '__main__':
    main()
