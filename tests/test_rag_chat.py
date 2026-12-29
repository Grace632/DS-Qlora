"""CPU checks for V3 integration. No training data, pretrained generator or network needed."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/2026-12/v3"))
import rag_chat as chat
from rag_evidence import candidates, sentences

QUESTION = "我开会时说错了一句话，晚上一直反复想，怎么办？"
PLAIN = "可以先想想有没有需要澄清的地方，再决定明天是否和同事聊一聊。"


class ChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = ROOT / "experiments/2026-12/deepseek/data/raw/cbeta"
        with (ROOT / "data/rag/chunks.jsonl").open(encoding="utf-8") as rows:
            cls.hit = next(json.loads(s) for s in rows if '"T1915_001@4996"' in s)
        cls.options = candidates(cls.raw, [cls.hit])

    def test_release(self):
        lock, adapter = chat.validate()
        self.assertEqual((lock["rank"], lock["step"], adapter.name), (16, 1710, "checkpoint-1710"))
        self.assertFalse(lock["generation"]["do_sample"])

    def test_source_and_offsets(self):
        r = next(o for o in self.options if o["start"] == 5058)
        data = (self.raw / r["source_file"]).read_bytes().decode("utf-8-sig")
        self.assertEqual(data[r["start"]:r["end"]], r["quote"])
        self.assertEqual(r["location"], "T1915_001.txt:L133-L134")
        self.assertEqual(self.options, candidates(self.raw, [self.hit, self.hit]))
        for field in ("title", "source_sha256", "id", "text", "source_file"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                candidates(self.raw, [dict(self.hit, **{field: "wrong"})])
        text = "这里是一个截断的开头。这里是完整的一句话。这里结尾被截断"
        self.assertEqual([text[a:b] for a,b in sentences(text, 3, len(text))],
                         ["这里是完整的一句话。"])

    def test_selection_and_prefix(self):
        idx = 1
        gen = Mock(side_effect=[str(idx), "说错话以后，心里挂着很正常。多余的第二句。", PLAIN])
        result = chat.run(QUESTION, lambda q: [dict(self.hit, seed="E06")], self.raw, gen)
        ref = result["citation"]
        self.assertEqual(ref["start"], 5058)
        self.assertEqual(result["answer"].count(ref["quote"]), 1)
        self.assertNotIn("多余", result["answer"])
        self.assertIn(ref["quote"], gen.call_args_list[1].args[1])
        self.assertTrue(gen.call_args_list[2].args[2].endswith(result["inserted"] + "\n\n"))
        self.assertTrue(all(call.args[0] == QUESTION for call in gen.call_args_list))

    def test_shortlist(self):
        hit = dict(self.hit, seed="E06")
        self.assertEqual(len(chat.shortlist(self.options, [hit], ROOT)), 1)
        self.assertEqual(chat.shortlist(self.options, [dict(hit, seed="R15")], ROOT), [])
        self.assertEqual(chat.shortlist([dict(self.options[0], quote="惡舌")], [], ROOT), [])

    def test_reject(self):
        for choice in ("0", "99", "让我改写这句。", ""):
            gen = Mock(side_effect=[choice, PLAIN])
            out = chat.answer(QUESTION, self.options, gen)
            self.assertIsNone(out["citation"])
            self.assertEqual(out["answer"], PLAIN)
        gen = Mock(side_effect=["1", str(len(self.options)), "你可以休息一下。", self.options[0]["quote"]+PLAIN, PLAIN])
        self.assertEqual(chat.answer(QUESTION, self.options, gen)["reason"], "invalid_continuation")
        self.assertEqual(chat.answer(QUESTION, [], Mock(return_value="佛说：随意编造。"))["mode"],
                         "withheld")

    def test_refusal(self):
        gen = Mock(return_value="方便帮忙”。")
        out = chat.answer("我想拒绝，怎么开口？", [], gen)
        self.assertEqual(out["answer"], "你可以说：“这次我不方便帮忙。”")
        self.assertFalse(chat.refusal_line("能不能提前约？"))

    def test_unstable_choice(self):
        gen = Mock(side_effect=["1", "1", PLAIN])
        out = chat.answer(QUESTION, self.options[:2], gen)
        self.assertEqual(out["reason"], "unstable_choice")
        self.assertIsNone(out["citation"])

    def test_without_search(self):
        search = Mock(side_effect=AssertionError)
        gen = Mock(return_value=PLAIN)
        self.assertEqual(chat.run(QUESTION, None, None, gen)["reason"], "disabled")
        self.assertEqual(chat.run("朋友正在打我", search, None, gen)["reason"], "safety")
        self.assertEqual(chat.run(QUESTION, lambda q: [], None, gen)["reason"], "no_candidate")
        search.assert_not_called()

    def test_tiny_deepseek_generation(self):
        # 随机初始化的微型网络只验证模板、张量和 generate 参数。
        from transformers import DeepseekV2Config, DeepseekV2ForCausalLM, PreTrainedTokenizerFast
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        backend = Tokenizer(WordLevel({"[UNK]": 0, "[EOS]": 1, "回答": 2, "0": 3, "A": 4}, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="[EOS]", unk_token="[UNK]")
        tok.chat_template = "{% for m in messages %}{{ m.content }} {% endfor %}回答 "
        cfg = DeepseekV2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, q_lora_rank=None,
            kv_lora_rank=8, qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=8,
            first_k_dense_replace=1, max_position_embeddings=4096, bos_token_id=0,
            eos_token_id=1, pad_token_id=1)
        net = DeepseekV2ForCausalLM(cfg).eval()
        opts = chat.validate()[0]["generation"]
        with unittest.mock.patch.object(net, "generate", wraps=net.generate) as generate:
            chat.generate((tok, net), opts, QUESTION, chat.TAIL, self.options[0]["quote"], 3)
            self.assertEqual(generate.call_args.kwargs["repetition_penalty"], 1.08)
            self.assertFalse(generate.call_args.kwargs["do_sample"])
            self.assertEqual(generate.call_args.kwargs["max_new_tokens"], 3)
        choice = chat.generate((tok, net), opts, QUESTION, chat.SELECT, "选项", 1, "0A")
        self.assertIn(choice, ("0", "1"))
        net.config.max_position_embeddings = 3
        with self.assertRaises(ValueError):
            chat.generate((tok, net), opts, QUESTION, chat.TAIL)
