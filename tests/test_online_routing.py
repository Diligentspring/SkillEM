from dataclasses import replace

import torch

from skillem.online_bank import Retriever
from skillem.online_routing import select_gate
from skillem.schema import FIELDS, Skill


def test_gate_confirms_out_of_sample_and_can_abstain():
    def row(score, before, after):
        return dict(entry='skill', score=score, margin=.02, before=before, after=after, draws=4, failures=0)

    fit = [row(.70, 2, 0)] * 8 + [row(.76, 0, 2)] * 8
    result = select_gate(fit, fit, min_gain=.03, alpha=.1)
    assert result['accepted'] and result['rule']['score'] == .76
    assert result['confirmation']['coverage'] == 8 and result['confirmation']['pass_gain'] == .5
    rejected = select_gate(fit, [row(.76, 2, 0)] * 16, min_gain=.03, alpha=.1)
    assert not rejected['rule']['enabled']


def test_review_can_promote_and_revise_with_seed_gate_disabled(monkeypatch, tmp_path, task):
    import skillem.online_review as module

    class Encoder:
        def encode(self, texts):
            return torch.ones(len(texts), 1)

    def successful(model, before, after, config, count, seed, directory, rollout_rows):
        return [dict(task_id=t.task_id, before=0, after=count, draws=count, failures=0) for t in before], []

    retriever = Retriever(Encoder(), .8, gate={'enabled': False})
    config = {'online': {'rollouts_per_task': 4, 'bank_capacity': 8, 'near_duplicate_threshold': .97},
              'parallel': {'generation_batch_size': 4, 'max_padded_tokens': 4096},
              'paired': {'candidate_budget': 2, 'confirm_budget': 1, 'screen_questions': 4,
                         'confirm_questions': 8, 'min_confirm_questions': 4, 'min_gain': .03, 'alpha': .1}}
    monkeypatch.setattr(module, 'rank', lambda: 0)
    monkeypatch.setattr(module, 'world', lambda: 1)
    monkeypatch.setattr(module, 'gather', lambda data: [data])
    monkeypatch.setattr(module, 'log', lambda message: None)
    monkeypatch.setattr(module, 'paired_trials', successful)
    monkeypatch.setattr(module, 'sample_priors', lambda model, tasks, *a: [
        Skill(dict(zip(FIELDS, ('a relevant task', '', 'Revised steps' if t.reference else 'New steps', '', ''))))
        for t in tasks])
    train = {str(i): replace(task, task_id=str(i)) for i in range(2)}
    probes = [replace(task, task_id=f'probe-{i}', question=f'Probe {i}') for i in range(16)]
    recent = [[dict(task_id=task_id, reference=None, reference_version=None, successes=0, failures=0)
               for task_id in train]]
    bank, version, summary = module.review_bank(None, retriever, [], 0, recent, train, probes,
                                                config, 1, tmp_path/'add', None)
    assert summary == {'attempted': 2, 'confirmed': 1, 'accepted': 1} and version == 1
    assert retriever.assign(probes[:1], bank, version)[0].reference == bank[0]
    for row in recent[0]:
        row.update(reference=bank[0].id, reference_version=1)
    revised, version, summary = module.review_bank(None, retriever, bank, version, recent, train, probes,
                                                    config, 2, tmp_path/'revise', None)
    assert summary['accepted'] == 1 and version == 2
    assert revised[0].id == bank[0].id and revised[0].version == 2
