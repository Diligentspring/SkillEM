#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PYTHON="${SKILLEM_PYTHON:-python3}"
if [[ "$PYTHON" == */* ]]; then
  PYTHON=$(cd "$(dirname "$PYTHON")" && pwd)/$(basename "$PYTHON")
fi
cd "$ROOT"
action=${1:-all}
case "$action" in download|prepare|all) ;; *) echo 'Usage: prepare_server_assets.sh [download|prepare|all]' >&2; exit 2 ;; esac
endpoint="${HF_ENDPOINT:-https://hf-mirror.com}"
revision=PeterJinGo/nq_hotpotqa_train@b7d80abfee334a7a91cb377544f09180d58b34f6
raw=materials/datasets/PeterJinGo--nq_hotpotqa_train

# This entry point prepares files inside the new project only.
for directory in data data/processed data/processed_clean materials materials/datasets "$raw" \
    materials/models materials/models/Search-7B-SFT materials/models/e5-base-v2 \
    materials/models/Qwen3-Embedding-0.6B materials/retrieval; do
  if [[ -L "$directory" ]]; then
    echo "Asset path points outside the fresh project: $directory" >&2
    exit 1
  fi
done

if [[ "$action" != prepare ]]; then
  export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0
  if ! "$PYTHON" -m scripts.prepare_skillrl_aligned check; then
    "$PYTHON" -m scripts.prepare_skillrl_aligned download --endpoint "$endpoint"
  fi
  for group in data model retrieval; do
    "$PYTHON" scripts/download_materials.py --group "$group" --endpoint "$endpoint" --max-file-gb 50
  done
fi
if [[ "$action" != download ]]; then
  if [[ ! -s data/processed/test.jsonl ]]; then
    "$PYTHON" -m skillem.cli prepare --input "$raw/test.parquet" --output data/processed \
      --repository "$revision" --split test
  fi
  if [[ ! -s data/processed_clean/train.jsonl || ! -s data/processed_clean/validation.jsonl ]]; then
    "$PYTHON" -m skillem.cli prepare --input "$raw/train.parquet" --output data/processed_clean \
      --repository "$revision" --split train --seed 0 --exclude-questions data/processed/test.jsonl
  fi
  "$PYTHON" -m skillem.cli audit-data data/processed_clean/train.jsonl \
    data/processed_clean/validation.jsonl data/processed/test.jsonl
  if [[ ! -s materials/retrieval/e5_Flat.index || ! -s materials/retrieval/wiki-18.jsonl ]]; then
    "$PYTHON" scripts/prepare_retrieval.py
  fi
fi
