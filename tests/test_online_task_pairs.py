from dataclasses import replace
from itertools import product

import torch

from skillem.online_bank import BankEntry, Retriever
from skillem.online_task_pairs import choose_arm, collect_task_pairs, pair_metrics
from skillem.schema import FIELDS, Skill, Step, write_tasks


def test_arm_choice_covers_all_four_draw_outcomes():
    for before, after in product(range(5), repeat=2):
        winners = {choose_arm(before, after, f'tie-{i}') for i in range(100)}
        assert winners == ({'top1'} if after > before else {'empty'} if after < before else {'empty', 'top1'})


def test_pair_collection_retries_and_only_uses_the_winner(monkeypatch, tmp_path, task):
    import skillem.online_task_pairs as module

    class Encoder:
        def encode(self, texts):
            return torch.ones(len(texts), 1)

    monkeypatch.setattr(module, 'rank', lambda: 0)
    monkeypatch.setattr(module, 'log', lambda message: None)
    retriever = Retriever(Encoder(), .8, gate={'enabled': False})
    entry = BankEntry('reference', 1, Skill(dict.fromkeys(FIELDS, 'reference')))
    tasks = [replace(task, task_id=f'train-{i}', question=f'Question {i}', steps=[], verified=False)
             for i in range(5)]
    counts = [(0, 4), (3, 1), (2, 2), (0, 0), (4, 1)]
    calls = []

    def rollout_rows(model, slots, config, seed, path, restored, *, record_retriever_failure):
        assert record_retriever_failure
        arm = path.parent.name
        calls.append((arm, seed, len(restored)))
        rows = []
        for slot in slots:
            if slot.task_id in restored:
                rows.append(restored[slot.task_id])
                continue
            i, draw = int(slot.metadata['original_task_id'][-1]), slot.metadata['draw']
            if arm == 'empty' and draw == 0 and (i == 4 or i == 0 and len(calls) == 1):
                rows.append(replace(slot, metadata={**slot.metadata, 'resource_failure': 'retriever_error'}))
                continue
            success = draw < counts[i][int(arm == 'top1')]
            rows.append(replace(slot, verified=success,
                                steps=[Step('<answer>Paris</answer>' if success else '<answer>London</answer>')]))
        write_tasks(path, rows)
        return rows

    config = {'seed': 53, 'online': {'rollouts_per_task': 4}, 'paired': {'slot_retries': 1}}
    selected, stats = collect_task_pairs(None, tasks, retriever, [entry], 0, config, 1, tmp_path, rollout_rows)
    assert calls == [('empty', '53:batch:1:pair', 0), ('empty', '53:batch:1:pair', 18),
                     ('top1', '53:batch:1:pair', 0)]
    assert selected['train-0'].reference == entry and selected['train-1'].reference is None
    assert selected['train-2'].metadata['paired_arm'] == stats[2]['selected_arm']
    assert set(selected) == {'train-0', 'train-1', 'train-2'}
    assert all(row.verified for row in selected.values())
    assert stats[3]['selected_arm'] is not None and stats[4]['selected_arm'] is None
    assert pair_metrics(stats)['ties'] == 2 and pair_metrics(stats)['incomplete'] == 1
    calls.clear()
    resumed, _ = collect_task_pairs(None, tasks, retriever, [entry], 0, config, 1, tmp_path, rollout_rows)
    assert {k: row.to_dict() for k, row in resumed.items()} == {k: row.to_dict() for k, row in selected.items()}
    assert calls == [('empty', '53:batch:1:pair', 19), ('empty', '53:batch:1:pair', 19)]
    calls.clear()
    _, no_bank = collect_task_pairs(None, tasks, retriever, [], 0, config, 1, tmp_path/'no-bank', rollout_rows)
    assert all(row['draws'] == 4 and row['after'] is None for row in no_bank)
    assert {arm for arm, _, _ in calls} == {'empty'}
