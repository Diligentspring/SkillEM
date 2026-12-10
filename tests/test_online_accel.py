from dataclasses import replace
import random
from threading import Barrier

import pytest
import torch

from skillem.batching import Sequence, prior_posterior, prior_posteriors, sample_batch, score_batch, skill_sequences
from skillem.online_accel import ConcurrentSearch
from skillem.schema import FIELDS
from skillem.search import SearchClient


def test_vectorized_scoring_matches_scores_and_gradients(tiny_model):
    rows = [Sequence([3, 4, 5], (6, 7, 1)), Sequence([3], (7, 1), True),
            Sequence([3, 4], (6, 7, 1), True)]
    expected = score_batch(tiny_model, rows)
    expected.sum().backward()
    gradients = [p.grad.clone() for p in tiny_model.model.parameters()]
    tiny_model.model.zero_grad(set_to_none=True)
    tiny_model.accelerated_batches = True
    actual = score_batch(tiny_model, rows)
    actual.sum().backward()
    assert torch.allclose(actual, expected, atol=2e-6)
    for p, ref in zip(tiny_model.model.parameters(), gradients):
        assert torch.allclose(p.grad, ref, atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize(('default_limit', 'steps_limit'), [(2, 3), (64, 256)])
def test_steps_override_preserves_field_specific_eos_scoring(tiny_model, task, default_limit, steps_limit):
    tiny_model.max_field_tokens = default_limit
    tiny_model.field_token_limits['steps'] = steps_limit
    steps = ' '.join(['0'] * steps_limit)
    fields = {name: steps if name == 'steps' else '0' for name in FIELDS}
    skill = tiny_model.encode_skill(fields)
    assert len(skill.token_ids['steps']) == steps_limit + 1
    rows = list(skill_sequences(tiny_model, task, skill))
    expected = torch.stack([tiny_model.sequence_logprob(r.prefix, r.target, True, field=r.field) for r in rows])
    assert torch.allclose(score_batch(tiny_model, rows), expected, atol=2e-6)
    tiny_model.accelerated_batches = True
    assert torch.allclose(score_batch(tiny_model, rows), expected, atol=2e-6)
    prefix = [3, 4]
    target = (6,) * default_limit + (tiny_model.eos,)
    assert tiny_model.skill_target_length(target, 'steps') == default_limit + 1
    assert tiny_model.skill_target_length(target, 'verification') == default_limit
    with pytest.raises(ValueError, match='bounded support'):
        score_batch(tiny_model, [Sequence(prefix, skill.token_ids['steps'], True, field='verification')])


def test_on_device_sampling_stable_across_batches_and_joint_estep(tiny_model, task):
    tiny_model.accelerated_batches = True
    tiny_model.field_token_limits['steps'] = 3
    prefixes = [[3, 4], [3, 4, 5, 6], [3]]
    actual = sample_batch(tiny_model, prefixes, [random.Random(i) for i in range(3)], bounded=True)
    serial = [sample_batch(tiny_model, [p], [random.Random(i)], bounded=True)[0] for i, p in enumerate(prefixes)]
    assert actual == serial
    assert all(row[-1] == tiny_model.eos and not set(row).intersection(tiny_model.banned) for row in actual)
    tasks = [task, replace(task, task_id='other', question='other question')]
    args = (3, 4, 0, 2, 4, 4096)
    grouped = prior_posteriors(tiny_model, tasks, *args)
    for t, (samples, diag) in zip(tasks, grouped):
        ref, ref_diag = prior_posterior(tiny_model, t, *args)
        assert [s.skill for s in samples] == [s.skill for s in ref]
        assert diag['log_execution'] == pytest.approx(ref_diag['log_execution'], abs=2e-5)
        assert [s.weight for s in samples] == pytest.approx([s.weight for s in ref], abs=2e-5)


def test_parallel_search_retains_order_and_deduplicates(monkeypatch):
    waiting = Barrier(2)
    queried = []
    def fake(client, query):
        queried.append(query)
        waiting.wait(timeout=2)
        return query.upper()
    monkeypatch.setattr(SearchClient, 'search', fake)
    with ConcurrentSearch(SearchClient(), 2) as client:
        assert client.search_many(['beta', 'alpha', ' beta ']) == ['BETA', 'ALPHA', 'BETA']
        assert sorted(queried) == ['alpha', 'beta']
        assert client.requests == 2 and client.seconds > 0
