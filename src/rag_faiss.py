"""rag_store 的 FAISS 工作进程。输入为连续的 float32 单位向量，输出为 JSON。"""
import json
import sys

import faiss
import numpy as np


def main():
    action, path, dim, k = sys.argv[1:]
    dim = int(dim)
    vectors = np.frombuffer(sys.stdin.buffer.read(), dtype=np.float32).reshape(-1, dim)
    if action == 'build':
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)
        faiss.write_index(index, path)
        saved = faiss.read_index(path)
        if not np.array_equal(saved.reconstruct_n(0, saved.ntotal), vectors):
            raise ValueError('FAISS 索引回读与输入向量不一致')
        print(json.dumps(dict(count=saved.ntotal, version=faiss.__version__)))
    elif action == 'search':
        index = faiss.read_index(path)
        if index.d != dim or index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError('FAISS 维度或相似度类型不匹配')
        scores, ids = index.search(vectors, int(k))
        print(json.dumps([list(zip(row_ids.tolist(), row_scores.tolist()))
                          for row_ids, row_scores in zip(ids, scores)]))
    else:
        raise ValueError(action)


if __name__ == '__main__':
    main()
