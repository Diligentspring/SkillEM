#!/usr/bin/env bash
set -euo pipefail
ACTION=${1:-train}
case "$ACTION" in calibrate|train|all) ;; *) echo 'Usage: run_online_is_em.sh [calibrate|train|all]'; exit 2 ;; esac
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
export SKILLEM_REPO_DIR="${SKILLEM_REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
export SKILLEM_PYTHON="${SKILLEM_PYTHON:-python3}"
KIT=${SKILLEM_KIT_DIR:-${WORK:+$WORK/skillem-server-kit}}
RETRIEVER_REPO_DIR=${RETRIEVER_REPO_DIR:-$SKILLEM_REPO_DIR}
export TRAIN_NAME="${TRAIN_NAME:-online-is-em-001}"
export ONLINE_PROFILE="${ONLINE_PROFILE:-standard}"
if [[ ( "$ONLINE_PROFILE" == task-paired || "$ONLINE_PROFILE" == model-routed || "$ONLINE_PROFILE" == fixed-reference || "$ONLINE_PROFILE" == skillrl-aligned ) && "$ACTION" != train ]]; then
  echo 'This profile starts directly with train.'
  exit 2
fi
export RETRIEVER_GPU="${RETRIEVER_GPU:-7}" RETRIEVER_PORT="${RETRIEVER_PORT:-8031}"
if [[ "$ONLINE_PROFILE" == skillrl-aligned ]]; then
  export ONLINE_TRAIN_RANKS=6
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
else
  export ONLINE_TRAIN_RANKS=4
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
fi
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
[[ "$TRAIN_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo 'Invalid TRAIN_NAME'; exit 2; }
cd "$SKILLEM_REPO_DIR"
export ONLINE_RUN_DIR="$SKILLEM_REPO_DIR/runs/$TRAIN_NAME"
mkdir -p "$ONLINE_RUN_DIR"
exec 8>"$ONLINE_RUN_DIR/.launcher.lock"
flock -n 8 || { echo "Already active: $TRAIN_NAME"; exit 2; }
"$SKILLEM_PYTHON" - <<'PY'
import json
import os
from pathlib import Path

import matplotlib
import torch
from flash_attn import flash_attn_func

from skillem.schema import write_json
from skillem.shared_retrieval import control_settings, load_plan, matching_settings

training_ranks = int(os.environ['ONLINE_TRAIN_RANKS'])
if torch.cuda.device_count() != training_ranks:
    raise RuntimeError(f'Expose exactly {training_ranks} training GPUs via CUDA_VISIBLE_DEVICES')
with torch.cuda.device(0):
    q = torch.randn(1, 16, 2, 64, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    flash_attn_func(q, q, q, causal=True).float().sum().backward()
    torch.cuda.synchronize()
source = os.environ.get('ONLINE_IMPORT_COLLECTION_FROM')
profile = os.environ['ONLINE_PROFILE']
profiles = {'standard': 'search_online_is_em.json', 'paired': 'search_online_paired_is_em.json',
            'task-paired': 'search_online_paired_is_em.json', 'model-routed': 'search_online_model_routed_is_em.json',
            'fixed-reference': 'search_online_fixed_reference_is_em.json',
            'skillrl-aligned': 'search_online_skillrl_aligned_is_em.json'}
source_config = ((Path(source) / 'config.json') if source else
                 Path('configs') / profiles[profile])
config = json.loads(source_config.read_text())
if config['parallel'].get('training_ranks', 4) != training_ranks:
    raise RuntimeError('The launcher and profile disagree on the number of training ranks')
if profile in ('model-routed', 'fixed-reference', 'skillrl-aligned') and source:
    raise RuntimeError('This profile starts in its own run directory')
if profile == 'task-paired':
    if source:
        raise RuntimeError('Per-task pairs start in their own run directory')
    config['paired'].update(collection='per_task', slot_retries=2)
for env, section, key in [
    ('ONLINE_BATCHES', 'online', 'batches'),
    ('ONLINE_COLLECT_TASKS', 'online', 'collect_tasks'),
    ('ONLINE_ROLLOUTS', 'online', 'rollouts_per_task'),
    ('ONLINE_VALIDATE_EVERY', 'online', 'validate_every_batches'),
    ('ONLINE_CHECKPOINT_EVERY', 'online', 'checkpoint_every_batches'),
    ('ONLINE_BANK_UPDATE_STEPS', 'online', 'bank_update_every_steps'),
    ('ONLINE_VALID_PER_SOURCE', None, 'validation_per_source'),
    ('ONLINE_TEST_PER_SOURCE', None, 'test_per_source'),
    ('ONLINE_IS_SAMPLES', 'is_em', 'samples'),
    ('ONLINE_GENERATION_BATCH', 'parallel', 'generation_batch_size'),
    ('ONLINE_ROLLOUT_BATCH', 'parallel', 'rollout_batch_size'),
    ('ONLINE_RETRIEVAL_WORKERS', 'parallel', 'retrieval_workers'),
    ('ONLINE_E_STEP_TASK_BATCH', 'parallel', 'e_step_task_batch'),
    ('ONLINE_MAX_LOGIT_ROWS', 'parallel', 'max_logit_rows'),
    ('ONLINE_CALIBRATION_FIT', 'paired', 'fit_questions'),
    ('ONLINE_CALIBRATION_CONFIRM', 'paired', 'confirm_tasks'),
    ('ONLINE_BANK_CANDIDATES', 'paired', 'candidate_budget'),
    ('ONLINE_BANK_CONFIRMATIONS', 'paired', 'confirm_budget'),
]:
    if not source and env in os.environ and (section is None or section in config):
        target = config[section] if section else config
        target[key] = int(os.environ[env])
if not source and os.environ.get('ONLINE_EMPTY_BANK') == '1':
    config['online']['seed_bank'] = None
if profile == 'skillrl-aligned':
    plan_path = Path(os.environ['SKILLEM_CONTROL_DIR']).resolve() / 'references.json'
    plan = load_plan(plan_path)
    config = control_settings(config, plan['mode'], plan['settings']['batches'])
    if matching_settings(config) != plan['settings']:
        raise RuntimeError('Launch settings differ from the shared retrieval plan')
    config['shared_retrieval']['plan'] = str(plan_path)
port = int(os.environ['RETRIEVER_PORT'])
config['environment']['url'] = f'http://127.0.0.1:{port}/retrieve'
config_file = Path(os.environ['ONLINE_RUN_DIR']) / 'launch-config.json'
if config_file.exists() and json.loads(config_file.read_text()) != config:
    raise RuntimeError('Launch configuration changed; choose a new TRAIN_NAME')
write_json(config_file, config)
print('[GPU] FlashAttention 2 BF16 forward/backward passed', flush=True)
PY
# The retriever owns its lifecycle and must not inherit this launcher's lock.
if [[ "${RETRIEVER_EXTERNAL:-0}" == 1 ]]; then
  "$SKILLEM_PYTHON" - "$RETRIEVER_PORT" <<'HEALTH'
import json
import os
import sys
import urllib.request
with urllib.request.urlopen(f'http://127.0.0.1:{int(sys.argv[1])}/healthz', timeout=5) as response:
    health = json.load(response)
if not health.get('ready') or health.get('implementation') != 'profiled-v1':
    raise RuntimeError(f'Expected the profiled retriever: {health}')
if os.environ['ONLINE_PROFILE'] in ('paired', 'task-paired', 'model-routed', 'fixed-reference', 'skillrl-aligned') and health.get('backend') != 'cuda-flat':
    raise RuntimeError(f'Expected the GPU cuda-flat retriever: {health}')
print('[RETRIEVER] Profiled service ready')
HEALTH
else
  if [[ -z "$KIT" || ! -f "$KIT/run.sh" ]]; then
    echo 'Set RETRIEVER_EXTERNAL=1 for an existing service, or set SKILLEM_KIT_DIR to an installed server kit.' >&2
    exit 2
  fi
  SKILLEM_REPO_DIR="$RETRIEVER_REPO_DIR" MODE=full RUN_NAME="$TRAIN_NAME" bash "$KIT/run.sh" retriever 8>&-
fi
if [[ -n "${ONLINE_IMPORT_COLLECTION_FROM:-}" ]]; then
  import_args=(--import-collection-from "$ONLINE_IMPORT_COLLECTION_FROM")
else
  import_args=()
fi
driver=("$SKILLEM_PYTHON" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$ONLINE_TRAIN_RANKS" \
  -m skillem.online_training --config "$ONLINE_RUN_DIR/launch-config.json" \
  --train "$SKILLEM_REPO_DIR/data/processed_clean/train.jsonl" \
  --validation "$SKILLEM_REPO_DIR/data/processed_clean/validation.jsonl" \
  --test "$SKILLEM_REPO_DIR/data/processed/test.jsonl" --output "$ONLINE_RUN_DIR" "${import_args[@]}")
if [[ "$ACTION" != train ]]; then
  "${driver[@]}" --calibrate-only
  echo "[DONE] Calibration: $ONLINE_RUN_DIR/calibration/report.json"
fi
if [[ "$ACTION" == calibrate ]]; then exit 0; fi
"${driver[@]}"
"$SKILLEM_PYTHON" "$SKILLEM_REPO_DIR/scripts/plot_a800_curves.py" "$ONLINE_RUN_DIR/train" \
  --output "$ONLINE_RUN_DIR/curves.png"
echo "[DONE] $ONLINE_RUN_DIR"
