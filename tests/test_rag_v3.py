"""V3 回归测试使用仓库原卷和模拟向量，无需下载 BGE 或 DeepSeek。"""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src import rag_semantic as sem, rag_store

sys.path.insert(0, str(sem.ROOT / 'experiments/2026-12/v3'))
import rag_chat as chat
from rag_evidence import candidates


class SemanticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.sha = rag_store.corpus()
        cls.raw = sem.ROOT / 'experiments/2026-12/deepseek/data/raw/cbeta'
        cls.cards = sem.make_cards(cls.rows, raw=cls.raw)
        cls.by_id = {c['id']: c for c in cls.cards}
        cls.chunks = {c['id']: c for c in cls.rows}

    def test_all_sources(self):
        self.assertEqual(len(self.by_id), len(self.cards))
        self.assertEqual({r['work'] for r in self.rows}, {c['work'] for c in self.cards})
        for c in self.cards:
            with self.subTest(card=c['id']):
                text = (self.raw / c['source_file']).read_bytes().decode('utf-8-sig')
                self.assertEqual(c['text'], text[c['start']:c['end']])
                for cid in c['chunk_ids']:
                    self.assertIn(c['text'], self.chunks[cid]['text'])

    def test_alignment(self):
        self.assertEqual(sem.locate('甲乙\n 丙。丁', '乙丙。'), (1, 6))
        for text in ('甲乙，', '甲乙。甲乙。'):
            with self.assertRaises(ValueError):
                sem.locate(text, '甲乙。')

    def test_storage(self):
        encoder = Mock()
        encoder.encode.side_effect = lambda batch: np.tile(np.array([[1., 0.]]), (len(batch), 1))
        sig = dict(dimensions=2, chunks_sha256=self.sha)
        with TemporaryDirectory() as temp:
            store = Path(temp)
            with self.assertRaisesRegex(ValueError, 'build-v3'):
                sem.SemanticIndex(self.rows, sig, store)
            sem.build_index(self.cards, encoder, 16, sig, store)
            index = sem.SemanticIndex(self.rows, sig, store)
            self.assertEqual(index.scores(np.array([[1., 0.]])).shape, (len(self.cards), 4))
            with self.assertRaisesRegex(ValueError, 'build-v3'):
                sem.SemanticIndex(self.rows, dict(sig, chunks_sha256='wrong'), store)
            (store / 'vectors.npy').write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError, 'build-v3'):
                sem.SemanticIndex(self.rows, sig, store)

    def retrieve(self, key='V01', scores=(.72, .79, .52, .49), k=3):
        card = self.by_id[key]
        idx = sem.SemanticIndex.__new__(sem.SemanticIndex)
        idx.cards = [card]
        idx.rows = self.rows
        idx.indices = {r['id']: i for i, r in enumerate(self.rows)}
        idx.scores = Mock(return_value=np.array([scores]))
        engine = rag_store.Retriever.__new__(rag_store.Retriever)
        engine.semantic = idx
        engine.rows = self.rows
        engine.ranker = rag_store.HybridRanker(self.rows)
        engine.encoder = Mock()
        engine.encoder.encode.return_value = np.array([[1., 0.]])
        dense = [(0, .9)] + [(idx.indices[cid], .8) for cid in reversed(card['chunk_ids'])]
        dense += [(1, .7), (2, .6)]
        with patch.object(rag_store, 'run_faiss', return_value=[dense]):
            results = engine.retrieve('用户原问题', k, ['dense', 'v3'])
        engine.encoder.encode.assert_called_once_with(['用户原问题'])
        return results

    def test_overlap_and_weak_matches(self):
        hits = self.retrieve('V05')['v3']
        self.assertEqual(len(hits), 3)
        self.assertEqual(hits[0]['id'], self.by_id['V05']['chunk_ids'][-1])
        self.assertEqual([h['id'] for h in hits[1:]], [h['id'] for h in self.rows[:2]])
        for s in ((.5, .6, .4, .3), (.8, .8, .6, .89)):
            result = self.retrieve(scores=s)
            self.assertEqual(result['dense'], result['v3'])

    def test_interior_quote(self):
        hits = self.retrieve(k=1)['v3']
        q = '我总为凑满减多买用不到的东西，今晚下单前能做什么？'
        target = '知量知足；若過貪求積聚，則心亂妨道。'
        gen = Mock(side_effect=['1', '先别着急付款。', '可以先把用不到的东西从购物车移走，再看剩下的商品是不是确实需要。'])
        out = chat.run(q, lambda _: hits, self.raw, gen)
        self.assertEqual(out['citation']['quote'], target)
        self.assertEqual(out['answer'].count(target), 1)
        self.assertNotIn(self.by_id['V01']['meaning'], str(gen.call_args_list))
        self.assertNotIn(self.by_id['V01']['applicable_questions'][0], str(gen.call_args_list))
        for alteration in (dict(start=0), dict(end=2464), dict(quote='现代解释')):
            hit = dict(hits[0], anchor=hits[0]['anchor'] | alteration)
            with self.assertRaises(ValueError):
                candidates(self.raw, [hit])

    def test_abstain_and_exclude(self):
        hits = self.retrieve()['v3']
        gen = Mock(side_effect=['0', '先放一放，留点时间再决定。'])
        result = chat.run('我又想买东西', lambda _: hits, self.raw, gen)
        self.assertEqual(result['reason'], 'no_match')
        for key in ('F07', 'R10'):
            hits = self.retrieve(key)['v3']
            self.assertEqual(chat.shortlist(candidates(self.raw, hits), hits, sem.ROOT), [])
