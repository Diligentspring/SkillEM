#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
export SKILLEM_REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
export ONLINE_PROFILE=fixed-reference ONLINE_ROLLOUTS=8 ONLINE_EMPTY_BANK=0 ONLINE_VALID_PER_SOURCE=64
export RETRIEVER_EXTERNAL="${RETRIEVER_EXTERNAL:-1}" RETRIEVER_PORT="${RETRIEVER_PORT:-8033}"
unset ONLINE_IMPORT_COLLECTION_FROM
case "${1:-train}" in
  smoke)
    export TRAIN_NAME="${TRAIN_NAME:-online-is-em-fixed-reference-smoke-001}"
    export ONLINE_BATCHES=1 ONLINE_COLLECT_TASKS=32 ONLINE_IS_SAMPLES=4 ONLINE_TEST_PER_SOURCE=4
    ;;
  train)
    export TRAIN_NAME="${TRAIN_NAME:-online-is-em-fixed-reference-001}"
    ;;
  *) echo 'Usage: run_online_fixed_reference.sh [smoke|train]'; exit 2 ;;
esac
exec bash "$SCRIPT_DIR/run_online_is_em.sh" train
