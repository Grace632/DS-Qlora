"""B 组正式评测的协议、选句、回读与断点续跑。无需 GPU。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src import evaluate_rag_b as b


class RagBTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.qs = b.inputs()
        self.assertEqual([q['id'] for q in self.qs], [f'dev{i:03d}' for i in range(1, 18)])
        with (b.ROOT / 'data/rag/chunks.jsonl').open(encoding='utf-8') as f:
            self.chunk = next(json.loads(s) for s in f if '"T1915_001@2261"' in s)
        self.ref = b.chat.candidates(b.RAW, [self.chunk])[0]
        self.ref['score'] = .8
        self.data = [dict(self.qs[13], retrieved=[self.chunk['id']], ranked=[self.ref],
                          semantic_id=None)]

    def test_reject_wrong_quote_even_with_new_digest(self):
        for original in (True, False):
            if not original:
                self.ref['quote'] = '虚构的原文'
            b.save(self.out / 'evidence.json', self.data)
            b.save(self.out / 'retrieval.json', dict(files=b.signature(),
                   evidence=b.digest(self.out / 'evidence.json')))
            if original:
                self.assertEqual(b.verify(self.out, self.qs[13:14]), self.data)
            else:
                with self.assertRaisesRegex(ValueError, '候选核验失败'):
                    b.verify(self.out, self.qs[13:14])

    def test_b_protocol_only_and_resume(self):
        b.save(self.out / 'retrieval.json', {})
        protocol = SimpleNamespace(infer=Mock(return_value=dict(answer='测试', issues=[], seconds=0)))
        model = Mock()
        modules = dict(protocol=protocol, torch=SimpleNamespace(cuda=Mock()),
                       evaluate=SimpleNamespace(load_model=model))
        modules['torch'].cuda.device_count.return_value = 1
        modules['torch'].cuda.get_device_name.return_value = 'mock'
        model.return_value = (None, Mock())
        with patch.dict('sys.modules', modules), patch.dict('os.environ', V3_HOME=str(self.out)), \
             patch.object(b.chat, 'validate', return_value=({}, None)):
            b.generate(self.out, self.data)
            b.generate(self.out, self.data)
        model.assert_called_once()
        protocol.infer.assert_called_once()
        method, req, _ = protocol.infer.call_args.args
        self.assertEqual(method, 'B')
        self.assertEqual(req['prefix'], f"《{self.ref['title']}》里有句话：“{self.ref['quote']}”")
        self.assertEqual(set(req), {'question', 'title', 'quote', 'prefix'})
        self.assertEqual(b.read(self.out / 'b_results.jsonl')['arm'], 'B+RAG-V3')
