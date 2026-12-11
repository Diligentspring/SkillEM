"""Evaluate a fixed-reference run's initial model on its saved test subset."""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from .distributed import barrier, output_lock, rank, world
from .online_bank import BankEntry, E5, Retriever
from .online_training import assess, options_for_model
from .schema import fingerprint, read_tasks, write_json
from .shared_retrieval import SharedReferenceRetriever, file_hash, load_plan


def load_source(run, repo, override_url=None):
    config_path = run/'config.json'
    bank_path = run/'skillbank.json'
    test_path = run/'inputs/test.jsonl'
    config = json.loads(config_path.read_text())
    if not config.get('fixed_reference'):
        raise ValueError('Round 0 evaluation expects a fixed-reference IS-EM run')
    bank = json.loads(bank_path.read_text())
    recorded = json.loads((run/'identity.json').read_text())
    if (recorded['config'] != fingerprint(config) or recorded['fixed_bank'] != fingerprint(bank)
            or bank['version'] != 0):
        raise ValueError('The saved configuration or initial SkillBank has changed')
    source = repo/config['model']['name']
    if not (source/'config.json').is_file():
        raise FileNotFoundError(f'Original initialization was not found: {source}')
    config['model']['name'] = str(source.resolve())
    if override_url:
        config['environment']['url'] = override_url
    plan = None
    if shared := config.get('shared_retrieval'):
        plan_path = repo/shared['plan']
        if file_hash(plan_path) != recorded['shared_references']:
            raise ValueError('The saved Qwen3 plan has changed')
        plan = load_plan(plan_path)
    elif encoder := config['online'].get('bank_encoder'):
        config['online']['bank_encoder'] = str((repo/encoder).resolve())
    tasks = read_tasks(test_path)
    if not tasks or any(task.split != 'test' for task in tasks):
        raise ValueError('Expected the saved, nonempty test split')
    identity = {
        'source_config': file_hash(config_path), 'source_bank': file_hash(bank_path),
        'initial_model': config['model']['name'], 'source_test': file_hash(test_path),
        'retriever': config['environment']['url'], 'shared_references': recorded.get('shared_references'),
    }
    return config, bank, tasks, plan, identity


def evaluate(run, repo, device, override_url=None):
    config, bank, tasks, plan, identity = load_source(run, repo, override_url)
    output = run/'evaluation-round0'
    with output_lock(output):
        marker = output/'identity.json'
        if rank() == 0:
            check = json.loads(marker.read_text()) if marker.is_file() else None
            compatible = check is None or check == identity
            if compatible and check is None:
                write_json(marker, identity)
        else:
            compatible = None
        statuses = [compatible]
        dist.broadcast_object_list(statuses)
        if not statuses[0]:
            raise ValueError(f'Round 0 evaluation already exists with different inputs: {output}')
        complete = output/'complete.json'
        if complete.is_file():
            if rank() == 0:
                print(complete.read_text(), flush=True)
            return
        model = options_for_model(config, device=device, dtype=config['model']['dtype'])
        retriever = (SharedReferenceRetriever(plan) if plan else
                     Retriever(E5(config['online']['bank_encoder']), None))
        entries = [BankEntry.from_dict(entry) for entry in bank['entries']]
        metrics = assess(model, tasks, config, output, f"{config.get('seed', 0)}:test",
                         fixed_router=(retriever, entries, bank['version']))
        if rank() == 0:
            report = {'round': 0, 'model': config['model']['name'], 'identity': identity, 'metrics': metrics}
            write_json(complete, report)
            print(json.dumps(report, ensure_ascii=False), flush=True)
        barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--repo-dir', type=Path, help='Root of the repository that created the run')
    parser.add_argument('--retriever-url', help='Override only the saved Wikipedia endpoint')
    args = parser.parse_args()
    run = args.run_dir.resolve()
    repo = args.repo_dir.resolve() if args.repo_dir else run.parent.parent
    config = json.loads((run/'config.json').read_text())
    training_ranks = config['parallel'].get('training_ranks', 4)
    cuda = config['model']['device'] == 'cuda'
    device = torch.device('cuda', int(os.environ['LOCAL_RANK'])) if cuda else torch.device('cpu')
    if cuda:
        torch.cuda.set_device(device)
    dist.init_process_group('nccl' if cuda else 'gloo', timeout=timedelta(hours=12))
    try:
        if cuda and world() != training_ranks:
            parser.error(f'CUDA evaluation requires {training_ranks} ranks for this run')
        evaluate(run, repo, device, args.retriever_url)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
