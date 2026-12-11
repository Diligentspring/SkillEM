#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PYTHON="${SKILLEM_PYTHON:-python3}"
if [[ "$PYTHON" == */* ]]; then
  PYTHON=$(cd "$(dirname "$PYTHON")" && pwd)/$(basename "$PYTHON")
fi
if [[ $# -eq 0 || "$1" == --help || "$1" == -h ]]; then
  cd "$ROOT"
  exec "$PYTHON" -m skillem.round0_test --help
fi
ranks=$("$PYTHON" - "$@" <<'PY'
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--run-dir', required=True, type=Path)
args, _ = parser.parse_known_args()
config = json.loads((args.run_dir / 'config.json').read_text())
ranks = config['parallel'].get('training_ranks', 4)
if ranks not in (4, 6):
    parser.error('Expected a four-rank or six-rank run')
print(ranks)
PY
)
# Resolve paths in the caller's directory while importing this package's code.
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ "$ranks" == 6 ]]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
else
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
exec "$PYTHON" -m torch.distributed.run \
  --standalone --nnodes=1 --nproc_per_node="$ranks" -m skillem.round0_test "$@"
