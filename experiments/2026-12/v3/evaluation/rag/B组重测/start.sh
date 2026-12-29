#!/usr/bin/env bash
set -eu
umask 077
dir=$(cd "$(dirname "$0")" && pwd)
cd "$dir/.."
exec 9>"$dir/b.lock"
flock -n 9
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
if [ ! -s "$dir/evidence.json" ]; then
    CUDA_VISIBLE_DEVICES="" .venv-rag/bin/python -Bu "$dir/run_b.py" retrieve
fi
CUDA_VISIBLE_DEVICES=0 ../.venv/bin/python -Bu "$dir/run_b.py" generate
