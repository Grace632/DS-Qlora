"""生活问题按场景和适用问题做语义检索。指定查经时可使用书名、引文和 BM25。"""
import csv
from collections import defaultdict
from functools import cached_property
import re

import numpy as np
from opencc import OpenCC


MODES = ('auto', 'life', 'dense', 'hybrid', 'v3')
SCENARIO_THRESHOLD = 0.70  # 开发用的余弦相似度阈值，不是正确概率。
RRF_K = 10
ALIASES = {
    '法华经': 'T0262', '法华': 'T0262', '行法经': 'T0277',
    '观普贤菩萨行法经': 'T0277', '涅槃经': 'T0374', '智度论': 'T1509',
    '小止观': 'T1915', '童蒙止观': 'T1915',
}
BOOK = re.compile(r'《([^《》]+)》')
QUOTE = re.compile(r'「([^」]+)」|“([^”]+)”|『([^』]+)』|"([^"]+)"|‘([^’]+)’')
NON_WORD = re.compile(r'[^\w]+')
STOP = {'什么', '如何', '怎么', '怎样', '哪些', '为什', '我们', '一个',
        '应该', '可以', '是否', '时候', '办呢', '哪一', '分别', '面的', '的是'}


def compact(s):
    return NON_WORD.sub('', s)


def terms(s):
    return {word[i:i+2] for word in NON_WORD.split(s)
            for i in range(len(word)-1)} - STOP


class HybridRanker:
    def __init__(self, rows):
        self.rows = rows
        self.cc = OpenCC('t2s')
        titles = {r['title']: r['work'] for r in rows}
        self.names = {self.cc.convert(t): work for t, work in titles.items()}
        self.names.update(ALIASES)

    @cached_property
    def bodies(self):
        return [compact(self.cc.convert(r['text'])) for r in self.rows]

    @cached_property
    def length_norm(self):
        lengths = np.array([max(len(t)-1, 1) for t in self.bodies])
        return 1.2 * (0.25 + 0.75 * lengths / lengths.mean())

    def bm25(self, words):
        # 小型语料按需统计查询中的连续字串，避免再维护一份磁盘索引。
        n = len(self.rows)
        score = np.zeros(n)
        for w in sorted(words):
            freq = np.fromiter((s.count(w) for s in self.bodies), dtype=float, count=n)
            df = np.count_nonzero(freq)
            if df:
                idf = np.log1p((n - df + 0.5) / (df + 0.5))
                score += idf * freq * 2.2 / (freq + self.length_norm)
        return score

    def rank(self, question, dense, k, mode):
        if mode not in ('dense', 'exact', 'hybrid') or k < 1 or not question.strip():
            raise ValueError('请检查检索模式、问题和返回条数')
        if mode == 'dense':
            return [dict(self.rows[i], score=score, dense_rank=rank,
                         bm25_rank=None, exact=False)
                    for rank, (i, score) in enumerate(dense[:k], 1)]
        q = self.cc.convert(question)
        books = [name.strip() for name in BOOK.findall(q)]
        allowed = None
        if books and mode == 'hybrid':
            if any(name not in self.names for name in books):
                return []
            allowed = {self.names[name] for name in books}
        candidates = [(i, score) for i, score in dense if i >= 0 and
                      (allowed is None or self.rows[i]['work'] in allowed)]
        body = BOOK.sub(' ', q).strip()
        phrases = [compact(m.group(m.lastindex)) for m in QUOTE.finditer(body)]
        if not phrases and len(compact(body)) >= 4:
            phrases = [compact(body)]
        exact = set()
        for phrase in phrases:
            if len(phrase) >= 3:
                exact.update(i for i, _ in candidates if phrase in self.bodies[i])
        lexical = {}
        if mode == 'hybrid':
            scores = self.bm25(terms(body))
            order = sorted((i for i, _ in candidates if scores[i] > 0),
                           key=lambda i: -scores[i])
            lexical = {i: r for r, i in enumerate(order[:100], 1)}

        # 先保证完整引文匹配，再按 RRF 融合。无词面信号时保持向量顺序。
        def priority(pair):
            rank, (i, _) = pair
            bonus = 1 / (RRF_K + lexical[i]) if i in lexical else 0
            return i in exact, 1 / (RRF_K + rank) + bonus

        ranked = sorted(enumerate(candidates, 1), key=priority, reverse=True)
        return [dict(self.rows[i], score=score, dense_rank=rank,
                     bm25_rank=lexical.get(i), exact=i in exact)
                for rank, (i, score) in ranked[:k]]


class ScenarioIndex:
    """用项目已有的现代场景做辅助语义检索。只返回能回到原卷的行号。"""

    def __init__(self, path, rows, encoder):
        by_file = defaultdict(list)
        for i, row in enumerate(rows):
            by_file[row['source_file']].append((i, ''.join(row['text'].split())))
        self.scenarios = []
        with path.open(encoding='utf-8-sig', newline='') as f:
            for seed in csv.DictReader(f):
                quote = ''.join(seed['quote'].split())
                matches = [i for i, body in by_file[seed['source_file']]
                           if quote and quote in body and rows[i]['work'] == seed['work_id']]
                if matches and seed['scenario'].strip() and seed['applicable_questions'].strip():
                    self.scenarios.append((seed['seed_id'], seed['scenario'],
                                           seed['applicable_questions'], matches))
        if self.scenarios:
            def encode_field(column):
                texts = [s[column] for s in self.scenarios]
                return np.vstack([encoder.encode(texts[i:i+12])
                                  for i in range(0, len(texts), 12)])

            self.vectors = encode_field(1)
            self.applications = encode_field(2)

    def suggest(self, query_vector, dense, threshold=SCENARIO_THRESHOLD):
        if not self.scenarios:
            return None
        scores = self.vectors @ query_vector[0]
        best = int(scores.argmax())
        # 处境相似时，想解决的问题仍可能不同。两种描述的首选必须一致。
        applications = self.applications @ query_vector[0]
        if scores[best] < threshold or best != int(applications.argmax()):
            return None
        seed, scenario, _, matches = self.scenarios[best]
        # 同一句落在相邻窗口时，以全库向量排名选一个窗口。
        rank, (index, score) = next((r, item) for r, item in enumerate(dense, 1)
                                    if item[0] in matches)
        return index, dict(seed=seed, scenario=scenario, similarity=float(scores[best]),
                           application_similarity=float(applications[best]),
                           score=score, dense_rank=rank, bm25_rank=None, exact=False)
