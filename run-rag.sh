#!/usr/bin/env bash
# Put the standalone DS-Qlora-RAG directory next to the existing .venv and models.
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
deploy="${V3_HOME:-$(dirname "$root")}"
py="$deploy/.venv/bin/python"
for arg in "$@"; do
    if [[ "$arg" == --preview ]]; then py="$root/.venv-rag/bin/python"; fi
done
if [[ ! -x "$py" ]]; then
    echo "找不到 $py，请按 RAG.md 设置 V3_HOME 或安装独立检索环境。" >&2
    exit 1
fi
exec "$py" -B "$root/experiments/2026-12/v3/rag_chat.py" \
    --model "$deploy/models/DeepSeek-V2-Lite-Chat" "$@"
