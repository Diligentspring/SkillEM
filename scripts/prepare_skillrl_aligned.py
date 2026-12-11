#!/usr/bin/env python3
"""Prepare fixed SkillRL-style Qwen3 references for online IS-EM."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from skillem.online_bank import seed_entries
from skillem.online_training import balanced, split_inputs
from skillem.qwen_skill_embeddings import QwenSkillEncoder, check_download, download, ranked_map
from skillem.schema import read_tasks, write_json
from skillem.shared_retrieval import (
    DATA_NAMES, MODEL_ID, MODEL_REVISION, PLAN_FILE, control_settings, file_hash, matching_settings,
)

ROOT = Path(__file__).resolve().parents[1]
INPUTS = (ROOT/'data/processed_clean/train.jsonl', ROOT/'data/processed_clean/validation.jsonl',
          ROOT/'data/processed/test.jsonl')
CONFIG = ROOT/'configs/search_online_skillrl_aligned_is_em.json'
ENCODER = ROOT/'materials/models/Qwen3-Embedding-0.6B'


def skill_records(path):
    bank = json.loads(path.read_text(encoding='utf-8'))
    categories = bank.get('task_specific_skills') or bank['query_type_skills']
    general = {row['skill_id'] for row in bank['general_skills']}
    if not categories:
        raise ValueError('The fixed Search SkillBank needs specialized skills')
    records = {}
    for entry in seed_entries(path, skillrl_schema=True):
        records[entry.id] = {
            'group': 'general' if entry.id in general else 'task_specific',
            'ranking_text': '. '.join(text.strip() for text in entry.skill.fields.values() if text.strip()),
        }
    mistakes = bank.get('common_mistakes', [])[:5]
    return records, mistakes


def prepare(args):
    destination = args.output.resolve()
    if destination.exists():
        raise FileExistsError(f'Use a new plan directory: {destination}')
    config = control_settings(json.loads(CONFIG.read_text()), args.mode, args.batches)
    settings = matching_settings(config)
    training, _, validation, test = split_inputs(*(read_tasks(path) for path in INPUTS), config)
    seed = settings['seed']
    rows = {
        'train': [
            task
            for batch in range(1, settings['batches'] + 1)
            for task in balanced(training, settings['collect_tasks'], f'{seed}:training:{batch}', total=True)
        ],
        'validation': validation,
        'test': test,
    }
    if len(rows['train']) != settings['batches'] * settings['collect_tasks']:
        raise ValueError('Insufficient tasks to construct the shared training schedule')
    bank = ROOT/config['online']['seed_bank']
    skills, mistakes = skill_records(bank)
    print(f"[PLAN] {len(rows['train'])} training slots, {len(validation)} validation, {len(test)} test", flush=True)
    questions = (task.question for tasks in rows.values() for task in tasks)
    encoder = QwenSkillEncoder(ENCODER, args.device)
    references = ranked_map(encoder, questions, skills, args.batch_size)
    plan = {
        'version': 2, 'model': MODEL_ID, 'revision': MODEL_REVISION, 'mode': args.mode,
        'settings': settings, 'seed_bank_sha256': file_hash(bank),
        'inputs': {name: file_hash(path) for name, path in zip(DATA_NAMES, INPUTS, strict=True)},
        'questions': references, 'skills': skills, 'mistakes': mistakes,
    }
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination/PLAN_FILE, plan)
    print(f'[DONE] {len(references)} questions mapped in {destination / PLAN_FILE}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    model = sub.add_parser('download')
    model.add_argument('--endpoint', default='https://hf-mirror.com')
    sub.add_parser('check', help='check the local Qwen3-Embedding checkpoint')
    plan = sub.add_parser('prepare')
    plan.add_argument('--output', type=Path, required=True)
    plan.add_argument('--mode', choices=['train', 'smoke'], default='train')
    plan.add_argument('--batches', type=int, default=None)
    plan.add_argument('--device', default='cuda:0')
    plan.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    if args.command == 'download':
        download(ENCODER, args.endpoint)
    elif args.command == 'check':
        try:
            check_download(ENCODER)
        except Exception as error:
            parser.exit(1, f'Qwen3 is not ready. Run download. {error}\n')
        print(f'Qwen3 ready: {ENCODER} ({MODEL_REVISION})')
    elif args.batch_size < 1 or (args.batches is not None and (args.batches < 1 or args.mode == 'smoke')):
        parser.error('Positive limits are required, and smoke always uses one batch')
    else:
        prepare(args)


if __name__ == '__main__':
    main()
