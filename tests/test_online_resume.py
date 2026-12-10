from copy import deepcopy
from dataclasses import replace
import fcntl
import json

import pytest

from skillem.online_bank import attach
from skillem.online_resume import collection_file, import_first_collection, read_collection, validate_collection
from skillem.online_training import rollout_rows
from skillem.schema import write_json, write_tasks


def test_cutover_reuses_only_complete_draws(tmp_path, task, monkeypatch):
    old, new = tmp_path/'old', tmp_path/'new'
    start = old/'train/round-001'
    start.mkdir(parents=True)
    config = {'environment': {'url': 'http://127.0.0.1:8031/retrieve'},
              'parallel': {'rollout_batch_size': 2, 'retrieval_workers': 2,
                           'generation_batch_size': 2, 'max_padded_tokens': 4096}}
    write_json(old/'config.json', config)
    ident = {'world': 2, 'torch': '2.6', 'seed_bank': None, 'files': {'old/train.jsonl': 'same'},
             'code': {'online_training.py': 'old', 'online_bank.py': 'same'}}
    write_json(old/'identity.json', ident)
    write_json(start/'bank-before.json', {'version': 0, 'entries': []})
    first = attach(replace(task, task_id='task:draw-0', metadata={'original_task_id': 'task', 'draw': 0}),
                   None, 0)
    partial = collection_file(start, 0)
    write_tasks(partial, [first])
    with partial.open('a') as f:
        f.write('{"incomplete":')
    chosen = deepcopy(config)
    chosen['environment']['url'] = 'http://127.0.0.1:8033/retrieve'
    changed = {**ident, 'files': {'new/train.jsonl': 'same'},
               'code': {**ident['code'], 'online_training.py': 'new'}}
    with (old/'.launcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match='launcher still holds'):
            import_first_collection(old, new, chosen, changed)
    manifest = import_first_collection(old, new, chosen, changed)
    assert manifest['counts_per_rank'] == [1, 0]
    assert partial.read_text().endswith('{"incomplete":')
    imported = read_collection(collection_file(new/'imported-collection', 0))
    missing = replace(first, task_id='task:draw-1', metadata={'original_task_id': 'task', 'draw': 1},
                      steps=[], verified=False)
    restored = validate_collection([first, missing], imported)
    assert restored[first.task_id].metadata['collection_retriever_url'].endswith('8031/retrieve')
    calls = []
    def fake(model, tasks, search, *args):
        calls.extend((t.task_id, search.url) for t in tasks)
        return [replace(t, steps=first.steps, verified=True) for t in tasks]
    monkeypatch.setattr('skillem.online_training.rollout_batch', fake)
    output = new/'train/round-001/collection-rank-000.jsonl'
    episodes = rollout_rows(None, [first, missing], chosen, 1, output, restored)
    assert calls == [(missing.task_id, chosen['environment']['url'])]
    assert [e.metadata['collection_retriever_url'].rsplit(':', 1)[-1] for e in episodes] == [
        '8031/retrieve', '8033/retrieve']
    assert len(read_collection(output)) == 2
    with pytest.raises(ValueError, match='different input or bank'):
        validate_collection([replace(first, question='other task'), missing], imported)
