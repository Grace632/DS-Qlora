#!/usr/bin/env bash
# 固定 17 道开发题，复用历史 B 组的提示、原句插入与续写协议。
set -euo pipefail
umask 077
cd "$(dirname "$0")"
root="$PWD"
base="${V3_HOME:-$(dirname "$root")}"
if (( $# > 1 )); then echo '用法: bash run-rag-b.sh [输出目录]' >&2; exit 2; fi
out="${1:-$(mktemp -d "$root/eval_b_v3.XXXXXXXX")}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
echo "B + RAG-V3 结果目录 $out"
exec 9>"$out/b.lock"
flock -n 9
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export V3_HOME="$base"
CUDA_VISIBLE_DEVICES="" .venv-rag/bin/python -Bu src/evaluate_rag_b.py retrieve "$out"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$base/.venv/bin/python" -Bu src/evaluate_rag_b.py generate "$out"
