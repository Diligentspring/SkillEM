#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
CODE=${SKILLEM_REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}
PYTHON=${SKILLEM_PYTHON:-python3}
BASE=${RETRIEVER_REPO_DIR:-$CODE}
PORT=${RETRIEVER_PORT:-8032}
export CUDA_VISIBLE_DEVICES="${RETRIEVER_GPU:-7}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${RETRIEVER_FAISS_THREADS:-8}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
[[ "$PORT" =~ ^[0-9]+$ ]] || exit 2
cd "$CODE"
mkdir -p "$CODE/runs"
exec 8>"$CODE/runs/profiled-retriever-$PORT.lock"
flock -n 8 || { echo "Retriever port $PORT already has a launcher"; exit 2; }
args=(--repo "$BASE" --port "$PORT" --faiss-threads "$OMP_NUM_THREADS"
      --backend "${RETRIEVER_SEARCH_BACKEND:-cpu-faiss}" --cuda-block-rows "${RETRIEVER_CUDA_BLOCK_ROWS:-524288}"
      --batch-size "${RETRIEVER_BATCH_SIZE:-16}" --batch-wait-ms "${RETRIEVER_BATCH_WAIT_MS:-4}"
      --cache-size "${RETRIEVER_CACHE_SIZE:-8192}")
if [[ -n "${RETRIEVER_BLAS_THRESHOLD:-}" ]]; then
    args+=(--blas-threshold "$RETRIEVER_BLAS_THRESHOLD")
fi
exec "$PYTHON" -m skillem.profiled_retriever "${args[@]}"
