"""从项目根目录运行 python -m unittest discover -s tests。无需下载模型。"""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src import rag_store
from src.rag_hybrid import HybridRanker, ScenarioIndex


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.r = rag_store.Retriever.__new__(rag_store.Retriever)
        self.r.rows = [
            dict(id='a', work='A', title='甲', text='原文第一段'),
            dict(id='b', work='B', title='乙', text='原文第二段'),
            dict(id='c', work='C', title='丙', text='原文第三段'),
        ]
        self.r.encoder = Mock()
        self.r.encoder.encode.return_value = np.array([[1., 0.]])
        self.r.ranker = HybridRanker(self.r.rows)
        index = ScenarioIndex.__new__(ScenarioIndex)
        index.scenarios = [('s1', '场景一', '适用问题一', [2]), ('s2', '场景二', '适用问题二', [1])]
        index.vectors = np.array([[.8, .6], [.6, .8]])
        index.applications = index.vectors
        self.r.scenarios = index
        faiss = patch.object(rag_store, 'run_faiss', return_value=[[(0, .9), (1, .7), (2, .4)]])
        faiss.start()
        self.addCleanup(faiss.stop)

    def ids(self, q='计划总落空', k=3, mode='auto'):
        return [h['id'] for h in self.r.search(q, k, mode)]

    def test_life_without_keywords(self):
        with patch.object(self.r.ranker, 'bm25', side_effect=AssertionError):
            self.assertEqual(self.ids(), ['a', 'c', 'b'])
            self.assertEqual(self.ids(k=1), ['a'])
            self.assertEqual(self.ids(mode='dense'), ['a', 'b', 'c'])
            self.assertEqual(self.ids('朋友说“你不努力”', k=2), ['a', 'c'])
            self.assertEqual(self.ids('读《小说》很焦虑', mode='life'), ['a', 'c', 'b'])

    def test_fallback(self):
        self.r.scenarios.applications = self.r.scenarios.vectors[::-1]
        self.assertEqual(self.ids(), ['a', 'b', 'c'])
        self.r.scenarios.vectors = self.r.scenarios.applications * .5
        self.assertEqual(self.ids(), ['a', 'b', 'c'])
        self.r.scenarios = None
        self.assertEqual(self.ids(), ['a', 'b', 'c'])

    def test_overlap(self):
        self.r.scenarios.scenarios[0] = ('s1', '场景一', '适用问题一', [2, 0])
        self.assertEqual(self.ids(), ['a', 'b', 'c'])
        self.assertEqual(self.r.search('问题')[0]['seed'], 's1')

    def test_lookup(self):
        self.assertEqual(self.ids('《甲》讲什么？'), ['a'])
        self.assertEqual(self.ids('《未收录》讲什么？'), [])
        self.assertEqual(self.ids('「第三段」出自哪里？', k=1), ['c'])
