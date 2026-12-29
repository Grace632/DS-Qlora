"""RAG-V3 的白话描述索引。现代描述只参与召回，引用始终来自项目原卷。"""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SEEDS = ROOT / 'data/seeds'
STORE = ROOT / 'data/rag/v3'
FORMAT = 'bge-m3:cls:l2:t2s:scenario-question-meaning-exclusion:v1'


def read_table(path, key):
    rows = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f, delimiter=',' if path.suffix == '.csv' else '\t'):
            name = row[key]
            if not name or name in rows or None in row:
                raise ValueError(f'{path.name} 标识缺失、重复或列数异常 {name}')
            rows[name] = row
    return rows


def descriptions(directory):
    seeds = read_table(directory / 'seed_candidates_75_audit_v4.csv', 'seed_id')
    extra = read_table(directory / 'rag_v3_scenarios.tsv', 'seed_id')
    passages = read_table(directory / 'rag_v3_passages.tsv', 'id')
    if seeds.keys() != extra.keys() or seeds.keys() & passages.keys():
        raise ValueError('场景表与种子 ID 不一致或存在重复 ID')
    for key, row in seeds.items():
        details = extra[key]
        yield dict(id=key, source_file=row['source_file'], work=row['work_id'],
                   quote=row['quote'], meaning=row['core_meaning'],
                   concepts=details['concepts'].split('、'),
                   scenarios=[row['scenario'], details['scenario']],
                   applicable_questions=[row['applicable_questions'], details['question']],
                   not_applicable=[row['not_applicable']])
    for row in passages.values():
        for field in ('concepts', 'scenarios', 'applicable_questions', 'not_applicable'):
            row[field] = row[field].split('、' if field in ('concepts', 'scenarios') else '|')
        yield row


def locate(text, quote):
    """只在定位时忽略空白，禁止改动标点或繁简字形。重叠窗口共用一个原卷位置。"""
    offsets = [i for i, ch in enumerate(text) if not ch.isspace()]
    body = ''.join(text[i] for i in offsets)
    needle = ''.join(quote.split())
    pos = body.find(needle)
    if not needle or pos < 0 or body.find(needle, pos + 1) >= 0:
        raise ValueError(f'原卷中找不到唯一引文 {quote}')
    return offsets[pos], offsets[pos + len(needle) - 1] + 1


def make_cards(rows, directory=SEEDS, raw=None):
    if raw is None:
        raw = ROOT / 'data/raw/cbeta'
        if not next(raw.glob('*.txt'), None):
            raw = ROOT / 'experiments/2026-12/deepseek/data/raw/cbeta'
    files = defaultdict(list)
    for chunk in rows:
        files[chunk['source_file']].append(chunk)
    cards = []
    for card in descriptions(directory):
        name = card['source_file']
        if not re.fullmatch(r'T\d+_\d+\.txt', name) or name not in files:
            raise ValueError(f'未知原卷 {name}')
        chunk = files[name][0]
        data = (raw / name).read_bytes()
        if (sha256(data).hexdigest() != chunk['source_sha256']
                or card.get('work', name.split('_')[0]) != chunk['work']):
            raise ValueError(f'原卷或经号不匹配 {name}')
        if not card['meaning'].strip() or any(
                not s.strip() for k in ('scenarios', 'concepts', 'applicable_questions',
                                        'not_applicable') for s in card[k]):
            raise ValueError(f"描述不完整 {card['id']}")
        text = data.decode('utf-8-sig')
        a, b = locate(text, card.pop('quote'))
        windows = [c['id'] for c in files[name] if c['start'] <= a < b <= c['end']
                   and c['text'] == text[c['start']:c['end']]]
        if not windows:
            raise ValueError(f"没有片段完整覆盖引文 {card['id']}")
        cards.append(dict(card, work=chunk['work'], title=chunk['title'],
                          source_sha256=chunk['source_sha256'], start=a, end=b,
                          text=text[a:b], chunk_ids=windows))
    return cards


def fields(card):
    return (card['scenarios'], card['applicable_questions'],
            ['、'.join(card['concepts']) + '。' + card['meaning']], card['not_applicable'])


def serialize(cards):
    return ''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in cards).encode()


def build_index(cards, encoder, batch_size, signature, store=STORE):
    texts = [s for c in cards for group in fields(c) for s in group]
    vectors = np.vstack([encoder.encode(texts[i:i+batch_size])
                         for i in range(0, len(texts), batch_size)])
    store.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=store) as tmp:
        path = Path(tmp)
        (path / 'cards.jsonl').write_bytes(serialize(cards))
        np.save(path / 'vectors.npy', vectors, allow_pickle=False)
        hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in path.iterdir()}
        manifest = dict(signature, encoding=FORMAT, count=len(cards), vectors=len(texts),
                        sha256=hashes)
        (path / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
        for name in ('cards.jsonl', 'vectors.npy', 'manifest.json'):
            (path / name).replace(store / name)
    print(f"{len(cards)} 条描述，{len(set(c['work'] for c in cards))} 部经典，"
          f"{len(texts)} 个向量，已保存至 {store}")


class SemanticIndex:
    def __init__(self, rows, signature, store=STORE):
        error = 'V3 索引缺失或版本不一致，请运行 src/rag_store.py --device cpu build-v3'
        if not all((store / n).is_file() for n in ('manifest.json', 'cards.jsonl', 'vectors.npy')):
            raise ValueError(error)
        meta = json.loads((store / 'manifest.json').read_text('utf-8'))
        self.cards = make_cards(rows)
        expected = dict(signature, encoding=FORMAT, count=len(self.cards))
        if (any(meta.get(k) != v for k, v in expected.items())
                or (store / 'cards.jsonl').read_bytes() != serialize(self.cards)
                or any(sha256((store / n).read_bytes()).hexdigest() != meta['sha256'][n]
                       for n in ('cards.jsonl', 'vectors.npy'))):
            raise ValueError(error)
        self.vectors = np.load(store / 'vectors.npy', allow_pickle=False)
        lengths = [len(group) for c in self.cards for group in fields(c)]
        self.starts = np.cumsum([0] + lengths[:-1])
        if (self.vectors.shape != (sum(lengths), signature['dimensions'])
                or meta['vectors'] != sum(lengths)
                or not np.allclose(np.linalg.norm(self.vectors, axis=1), 1, atol=1e-5)):
            raise ValueError(error)
        self.rows = rows
        self.indices = {row['id']: i for i, row in enumerate(rows)}

    def scores(self, vector):
        values = self.vectors @ vector[0]
        return np.maximum.reduceat(values, self.starts).reshape(-1, 4)

    def rank(self, vector, dense, hits, k):
        """至多加入一个有可靠语义匹配的原文位置。分数仅用于排序，不代表概率。"""
        scores = self.scores(vector)
        combined = scores @ np.array([.35, .50, .15, 0.])
        best = int(combined.argmax())
        scenario, question, meaning, exclusion = map(float, scores[best])
        similarity = float(combined[best])
        # 场景、意图至少有一项较强，且不适用描述不能比综合证据更相近。
        if similarity < .63 or max(scenario, question) < .66 or exclusion >= similarity:
            return hits[:k]
        card = self.cards[best]
        windows = {self.indices[cid] for cid in card['chunk_ids']}
        rank, (index, score) = next((r, item) for r, item in enumerate(dense, 1)
                                if item[0] in windows)
        anchor = dict(id=card['id'], start=card['start'], end=card['end'], quote=card['text'])
        hit = dict(self.rows[index], score=score, dense_rank=rank,
                   exact=False, bm25_rank=None, anchor=anchor, similarity=similarity,
                   field_scores=dict(scenario=scenario, question=question,
                                     meaning=meaning, exclusion=exclusion))
        return ([hit] + [h for h in hits if h['id'] not in card['chunk_ids']])[:k]
