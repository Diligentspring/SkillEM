#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
export SKILLEM_REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
: "${SKILLEM_CONTROL_DIR:?Set SKILLEM_CONTROL_DIR to the prepared Qwen control plan directory}"
export SKILLEM_CONTROL_DIR="$(cd "$SKILLEM_CONTROL_DIR" && pwd)"
export ONLINE_PROFILE=skillrl-aligned ONLINE_EMPTY_BANK=0
export TRAIN_NAME="${TRAIN_NAME:-online-is-em-skillrl-aligned-6gpu-1000b-001}"
export RETRIEVER_EXTERNAL="${RETRIEVER_EXTERNAL:-1}" RETRIEVER_PORT="${RETRIEVER_PORT:-8033}"
unset ONLINE_IMPORT_COLLECTION_FROM
exec bash "$SCRIPT_DIR/run_online_is_em.sh" train
