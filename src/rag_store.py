"""本地 BGE-M3 全库检索及生活场景辅助检索。运行 build 建库，运行 search "问题" 查询。

在仓库根目录激活检索环境后运行：
    python src/rag_store.py build
    python src/rag_store.py --device cpu search '我总担心自己说错话，事后反复想怎么办？' -k 3
    build-v3 另建白话描述索引，search --mode v3 启用原文和描述双路检索。
    --mode life 只做语义检索，dense 只查全库，hybrid 用于查经。
    默认 auto 遇到《书名》或能核实的引文时优先查经，其余走 life。

首次在新电脑部署时，安装 requirements-rag.txt，按下方 REVISION 下载模型：
    hf download BAAI/bge-m3 --revision 5617a9f61b028005a4858fdac845db406aefb181 \
        --local-dir models/bge-m3 --include '*.json' pytorch_model.bin sentencepiece.bpe.model
建库和查询只读本地模型。更新经文后先运行 prepare_rag.py，再重新 build。
"""

import argparse
from functools import cached_property
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import torch
import numpy as np
from opencc import OpenCC
from transformers import AutoModel, AutoTokenizer

if __package__:
    from . import rag_semantic
    from .rag_hybrid import BOOK, QUOTE, HybridRanker, MODES, ScenarioIndex
else:
    import rag_semantic
    from rag_hybrid import BOOK, QUOTE, HybridRanker, MODES, ScenarioIndex


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/rag'
MODEL = ROOT / 'models/bge-m3'
INDEX = DATA / 'index.faiss'
MANIFEST = DATA / 'manifest.json'
REVISION = '5617a9f61b028005a4858fdac845db406aefb181'
WEIGHTS_SHA = 'b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38'
DIM = 1024
FORMAT = 'bge-m3:cls:l2:t2s:title-newline-text:v1'


def run_faiss(action, path, vectors, k=3):
    """macOS 上把 FAISS 和 PyTorch 各自的 OpenMP 运行库隔离到不同进程。"""
    args = [sys.executable, str(Path(__file__).with_name('rag_faiss.py')),
            action, str(path), str(DIM), str(k)]
    result = subprocess.run(args, input=vectors.tobytes(), stdout=subprocess.PIPE, check=True)
    return json.loads(result.stdout)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def corpus():
    path = DATA / 'chunks.jsonl'
    coverage = json.loads((DATA / 'coverage.json').read_text(encoding='utf-8'))
    sha = digest(path)
    if sha != coverage['chunks_sha256']:
        raise ValueError('片段与覆盖报告不匹配，请重新执行 prepare_rag.py')
    with path.open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    if len(rows) != coverage['totals']['chunks'] or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('片段数量异常或 ID 重复')
    return rows, sha


def document(row):
    return f"《{row['title']}》\n{row['text']}"


class Encoder:
    def __init__(self, device='auto'):
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else (
                'mps' if torch.backends.mps.is_available() else 'cpu')
        self.device = device
        self.cc = OpenCC('t2s')
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        # 官方 1_Pooling/config.json 指定 CLS。编码时取首向量，不使用 pooler_output。
        self.model = AutoModel.from_pretrained(
            MODEL, local_files_only=True, weights_only=True,
            dtype=torch.float32 if device == 'cpu' else torch.float16,
        ).eval().to(device)

    @torch.inference_mode()
    def encode(self, texts):
        inputs = self.tokenizer([self.cc.convert(t) for t in texts], padding=True,
                                pad_to_multiple_of=16, truncation=False, return_tensors='pt')
        if inputs.input_ids.shape[1] > self.tokenizer.model_max_length:
            raise ValueError('输入超出编码器长度限制')
        hidden = self.model(**inputs.to(self.device)).last_hidden_state
        vectors = hidden[:, 0].float().cpu().contiguous().numpy()
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
            raise ValueError('生成的向量不是有效单位向量')
        return vectors


def build(device, batch_size):
    rows, sha = corpus()
    if digest(MODEL / 'pytorch_model.bin') != WEIGHTS_SHA:
        raise ValueError('BGE-M3 权重与指定版本不符')
    encoder = Encoder(device)
    # Persist each completed batch so a power interruption does not discard prior work.
    stage = DATA / f'.build-{sha[:16]}'
    stage.mkdir(exist_ok=True)
    vector_path = stage / 'vectors.f32'
    progress_path = stage / 'progress.json'
    signature = dict(chunks_sha256=sha, revision=REVISION, encoding=FORMAT,
                     dimensions=DIM, batch_size=batch_size)
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding='utf-8'))
        if any(progress.get(k) != v for k, v in signature.items()):
            raise ValueError('发现不匹配的断点文件，请检查 data/rag/.build-*')
        done = progress['done']
    else:
        done = 0
    if vector_path.exists() and vector_path.stat().st_size != len(rows) * DIM * 4:
        raise ValueError('断点向量文件大小不正确')
    if done and not vector_path.exists():
        raise ValueError('断点记录存在但向量文件缺失')
    vectors = np.memmap(vector_path, mode='r+' if vector_path.exists() else 'w+',
                        dtype='float32', shape=(len(rows), DIM))
    print(f'BGE-M3 | {encoder.device} | {len(rows)} 个片段 | 批量 {batch_size}', flush=True)
    if done:
        print(f'恢复断点：跳过前 {done}/{len(rows)} 条', flush=True)
    start = time.monotonic()
    # 保持 JSONL 原顺序，向量位置 i 对应从 0 计数的第 i 条记录。
    for i in range(done, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        done = i + len(batch)
        vectors[i:done] = encoder.encode([document(r) for r in batch])
        vectors.flush()
        progress_path.write_text(json.dumps(signature | {'done': done}) + '\n', encoding='utf-8')
        if i == 0 or done // 256 > i // 256 or done == len(rows):
            print(f'{done}/{len(rows)}，耗时 {time.monotonic()-start:.1f} 秒', flush=True)

    with TemporaryDirectory(dir=DATA, prefix='.build-final-') as tmp:
        path = Path(tmp) / INDEX.name
        saved = run_faiss('build', path, vectors)
        if saved['count'] != len(rows) or digest(DATA/'chunks.jsonl') != sha:
            raise ValueError('写入验证失败，或建库期间语料发生变化')
        meta = dict(model='BAAI/bge-m3', revision=REVISION, weights_sha256=WEIGHTS_SHA,
                    chunks_sha256=sha, index_sha256=digest(path), encoding=FORMAT,
                    dimensions=DIM, count=saved['count'], metric='cosine', index='IndexFlatIP',
                    device=encoder.device, faiss_version=saved['version'])
        info = Path(tmp) / MANIFEST.name
        info.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        path.replace(INDEX)
        info.replace(MANIFEST)
    vector_path.unlink()
    progress_path.unlink()
    stage.rmdir()
    print(f'索引已保存至 {INDEX}')


def semantic_signature(sha):
    return dict(chunks_sha256=sha, revision=REVISION, weights_sha256=WEIGHTS_SHA, dimensions=DIM)


def build_v3(device, batch_size):
    rows, sha = corpus()
    cards = rag_semantic.make_cards(rows)
    if digest(MODEL / 'pytorch_model.bin') != WEIGHTS_SHA:
        raise ValueError('BGE-M3 权重与指定版本不符')
    rag_semantic.build_index(cards, Encoder(device), batch_size, semantic_signature(sha))


class Retriever:
    def __init__(self, device='auto'):
        self.rows, sha = corpus()
        meta = json.loads(MANIFEST.read_text(encoding='utf-8'))
        if (meta['chunks_sha256'] != sha or meta['index_sha256'] != digest(INDEX)
                or meta['revision'] != REVISION or meta['encoding'] != FORMAT):
            raise ValueError('语料、索引或编码设置不匹配，请重新建库')
        if (meta['count'], meta['dimensions']) != (len(self.rows), DIM):
            raise ValueError('索引条数或维度有误')
        if meta.get('device') == 'mps' and not torch.backends.mps.is_available():
            raise RuntimeError('索引由 MPS 建立，但当前 macOS 不支持 MPS 运行，请重建为 CPU 索引')
        self.chunks_sha = sha
        self.encoder = Encoder(device)
        self.ranker = HybridRanker(self.rows)

    @cached_property
    def semantic(self):
        return rag_semantic.SemanticIndex(self.rows, semantic_signature(self.chunks_sha))

    @cached_property
    def scenarios(self):
        path = ROOT / 'data/seeds/seed_candidates_75_audit_v4.csv'
        return ScenarioIndex(path, self.rows, self.encoder) if path.exists() else None

    def _life(self, question, vector, dense, k):
        # 保留第一条全库结果，最多用一个位置补充场景出处。
        hits = self.ranker.rank(question, dense, k, 'dense')
        if k == 1 or self.scenarios is None:
            return hits
        suggestion = self.scenarios.suggest(vector, dense)
        if suggestion is None:
            return hits
        idx, info = suggestion
        hit = dict(self.rows[idx], **info)
        hits = [h for h in hits if h['id'] != hit['id']]
        hits.insert(0 if info['dense_rank'] == 1 else 1, hit)
        return hits[:k]

    def retrieve(self, question, k, modes):
        """各模式共用原问题向量。生活问题无需提供经名或原句。"""
        if not question.strip() or k < 1 or not set(modes).issubset(MODES):
            raise ValueError('请检查检索模式、问题和返回条数')
        vector = self.encoder.encode([question])
        limit = min(k, len(self.rows)) if set(modes) == {'dense'} else len(self.rows)
        dense = run_faiss('search', INDEX, vector, limit)[0]
        results = {}
        for mode in modes:
            if mode == 'v3':
                # 相邻窗口可能含同一原句，去重后从全库顺延补足 k 条。
                base = self.ranker.rank(question, dense, k + 2, 'dense')
                hits = self.semantic.rank(vector, dense, base, k)
            elif mode in ('dense', 'hybrid'):
                hits = self.ranker.rank(question, dense, k, mode)
            elif mode == 'auto' and BOOK.search(question):
                hits = self.ranker.rank(question, dense, k, 'hybrid')
            else:
                hits = []
                if mode == 'auto' and QUOTE.search(question):
                    hits = self.ranker.rank(question, dense, k, 'exact')
                if not hits or not hits[0]['exact']:
                    hits = self._life(question, vector, dense, k)
            results[mode] = hits
        return results

    def search(self, question, k=3, mode='auto'):
        return self.retrieve(question, k, [mode])[mode]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('build-v3').add_argument('--batch-size', type=int, default=16)
    sub.add_parser('build').add_argument('--batch-size', type=int, default=16)
    search = sub.add_parser('search')
    search.add_argument('question')
    search.add_argument('--mode', choices=MODES, default='auto')
    search.add_argument('-k', type=int, default=3)
    args = parser.parse_args()
    if args.command in ('build', 'build-v3'):
        if args.batch_size < 1:
            parser.error('--batch-size 必须为正数')
        (build_v3 if args.command == 'build-v3' else build)(args.device, args.batch_size)
    else:
        hits = Retriever(args.device).search(args.question, args.k, args.mode)
        if not hits:
            print('未找到候选。请检查指定书名是否收录，或去掉书名后重新检索。')
        for rank, hit in enumerate(hits, 1):
            label = '原句匹配' if hit['exact'] else '候选'
            print(f"#{rank} {label}  向量相似度 {hit['score']:.4f}  "
                  f"《{hit['title']}》 {hit['location']}  {hit['id']}")
            if 'anchor' in hit:
                print(f"语义匹配 {hit['anchor']['id']}（{hit['similarity']:.3f}），原句 {hit['anchor']['quote']}")
            if 'scenario' in hit:
                print(f"场景参考 {hit['scenario']}（相似度 {hit['similarity']:.3f}）")
            print(hit['text'].strip(), '\n')
