"""One local CPU retriever per chat. stdout is a JSON-lines pipe to V3."""
import argparse
import json
import sys
from contextlib import redirect_stdout

from rag_store import MODEL, WEIGHTS_SHA, Retriever, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval", choices=["life", "dense", "v3"], default="life")
    mode = parser.parse_args().retrieval
    with redirect_stdout(sys.stderr):
        if digest(MODEL / "pytorch_model.bin") != WEIGHTS_SHA:
            raise ValueError("BGE-M3 权重校验失败")
        retriever = Retriever("cpu")
    for line in sys.stdin:
        question = json.loads(line)
        with redirect_stdout(sys.stderr):
            hits = retriever.search(question, k=3, mode=mode)
        print(json.dumps(hits, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
