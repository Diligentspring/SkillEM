"""Validate and carry forward saved online sampling slots."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import fcntl
import json
from pathlib import Path

from .online_bank import OnlineTask
from .schema import write_json, write_tasks
from .search import official_score


def collection_file(directory, rank):
    complete = directory / f'collection-rank-{rank:03d}.jsonl'
    return complete if complete.exists() else complete.with_suffix('.partial.jsonl')


def read_collection(path):
    if not path.exists():
        return []
    rows = []
    with path.open('rb') as handle:
        for raw in handle:
            if not raw.endswith(b'\n'):
                # Each complete draw is flushed with its newline. A torn
                # final record has not been committed and will be resampled.
                break
            rows.append(OnlineTask.from_dict(json.loads(raw)))
    return rows


def validate_collection(tasks, rows):
    expected = {task.task_id: task for task in tasks}
    checked = {}
    for row in rows:
        task = expected.get(row.task_id)
        if task is None or row.task_id in checked:
            raise ValueError(f'Unexpected or duplicate saved draw: {row.task_id}')
        if (row.question, row.answers, row.data_source, row.split, row.reference, row.bank_version) != (
            task.question, task.answers, task.data_source, task.split, task.reference, task.bank_version
        ) or any(row.metadata.get(key) != task.metadata.get(key) for key in ('original_task_id', 'draw')):
            raise ValueError(f'Saved draw has different input or bank: {row.task_id}')
        if row.steps:
            if row.verified != (official_score(row.steps, row.answers) == 1.):
                raise ValueError(f'Saved draw has a mismatched verification result: {row.task_id}')
        elif row.verified or row.metadata.get('resource_failure') not in {'cuda_oom', 'context_overflow', 'retriever_error'}:
            raise ValueError(f'Empty saved draw without a recorded resource failure: {row.task_id}')
        checked[row.task_id] = row
    return checked


def import_first_collection(source, root, config, identity):
    """Copy the old first batch after the source launcher has fully stopped."""
    source, root = source.resolve(), root.resolve()
    if source == root:
        raise ValueError('A cutover needs a separate output directory')
    dest = root / 'imported-collection'
    marker = dest / 'manifest.json'
    if marker.is_file():
        manifest = json.loads(marker.read_text())
        if manifest['source'] != str(source):
            raise ValueError('Cutover source changed; use a different output directory')
        return manifest
    if not (source/'identity.json').is_file():
        raise ValueError(f'Expected an existing online run: {source}')
    lock = (source/'.launcher.lock').open('a')
    with lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('The source launcher still holds its lock. Stop the old torchrun first.') from error

        train = source/'train'
        round_one = train/'round-001'
        if (train/'latest.json').exists() or any(p.name != 'round-001' for p in train.glob('round-*')):
            raise ValueError('This cutover imports an unfinished first batch only')
        bank = json.loads((round_one/'bank-before.json').read_text())
        old_config = json.loads((source/'config.json').read_text())
        old_url = old_config['environment']['url']
        comparable = deepcopy(config)
        comparable['environment']['url'] = old_url
        if old_config != comparable:
            raise ValueError('Cutover settings differ beyond the retriever URL')
        old_id = json.loads((source/'identity.json').read_text())
        if any(old_id[key] != identity[key] for key in ('world', 'torch', 'seed_bank')):
            raise ValueError('Source rank count, PyTorch version or seed bank differs')
        data_files = lambda record: {Path(key).name: value for key, value in record['files'].items()}
        if data_files(old_id) != data_files(identity):
            raise ValueError('Source prepared datasets differ')
        for name, digest in old_id['code'].items():
            if name != 'online_training.py' and identity['code'].get(name) != digest:
                raise ValueError(f'Source sampling/scoring code differs: {name}')

        counts = []
        for i in range(identity['world']):
            path = collection_file(round_one, i)
            rows = [replace(row, metadata={**row.metadata, 'collection_retriever_url': old_url})
                    for row in read_collection(path)]
            write_tasks(dest / f'collection-rank-{i:03d}.jsonl', rows)
            counts.append(len(rows))
        if not sum(counts):
            raise ValueError('No complete first-batch draws found in the source run')
        manifest = {'source': str(source), 'from_url': old_url, 'to_url': config['environment']['url'],
                    'counts_per_rank': counts, 'bank': bank}
        write_json(marker, manifest)
        return manifest
