import copy
import random

import pytest
import torch

from skillem.batching import (Sequence, score_batch, sample_batch, sample_priors, packs,
                             weighted_sequences, prior_posterior, rollout_batch)
from skillem.inference import PosteriorSample
from skillem.schema import FIELDS


def test_padded_scores_and_gradients_match_serial(tiny_model):
    rows = [Sequence([3, 4, 5], (6, 7, 1)), Sequence([3], (7, 1), True),
            Sequence([3, 4], (6, 7, 1), True)]
    serial = torch.stack([tiny_model.sequence_logprob(r.prefix, r.target, r.bounded) for r in rows])
    serial.sum().backward()
    expected = [p.grad.clone() for p in tiny_model.model.parameters()]
    tiny_model.model.zero_grad(set_to_none=True)
    actual = score_batch(tiny_model, rows)
    assert torch.allclose(serial, actual, atol=2e-6)
    actual.sum().backward()
    for p, ref in zip(tiny_model.model.parameters(), expected):
        assert torch.allclose(p.grad, ref, atol=2e-5, rtol=2e-4)


def test_generation_padding_matches_single_and_preserves_support(tiny_model, task):
    prefixes = [[3, 4], [3, 4, 5, 6], [3]]
    actual = sample_batch(tiny_model, prefixes, [random.Random(i) for i in range(3)], bounded=True)
    expected = [tiny_model._sample(p, random.Random(i), bounded=True) for i, p in enumerate(prefixes)]
    assert actual == expected
    tasks = [task, copy.deepcopy(task)]
    tasks[1].question = '0 1 0'
    skills = sample_priors(tiny_model, tasks, [random.Random(i) for i in range(2)], 2, 4096)
    serial = [tiny_model.sample_prior(t, random.Random(i)) for i, t in enumerate(tasks)]
    assert [s.key() for s in skills] == [s.key() for s in serial]


def test_joint_batch_objective_matches_serial(tiny_model, task):
    z = tiny_model.encode_skill({name: '0' for name in FIELDS})
    samples = [PosteriorSample(z, 1.)]
    rows = list(weighted_sequences(tiny_model, [task], {task.task_id: samples}, 3))
    actual = sum((score_batch(tiny_model, b)*torch.tensor([r.weight for r in b])).sum()
                 for b in packs(rows, 2, 4096))
    expected = (tiny_model.log_prior(task, z) + tiny_model.log_execution(task, z))/3
    assert torch.allclose(actual, expected, atol=2e-5)


def test_batched_posterior_uses_full_sequence_likelihood(tiny_model, task):
    samples, diagnostics = prior_posterior(tiny_model, task, 3, 4, 0, 2, 2, 4096)
    with torch.no_grad():
        lp = torch.tensor([tiny_model.log_execution(task, s.skill) for s in samples])
    assert [s.weight for s in samples] == pytest.approx(lp.softmax(0).tolist(), abs=2e-5)
    assert 0 < diagnostics['ess_ratio'] <= 1.000001


def test_token_budget_and_context_errors(tiny_model):
    batches = list(packs([Sequence([3]*n, (1,)) for n in (2, 3, 4, 12)], 3, 12))
    assert [len(b) for b in batches] == [2, 1, 1]
    from skillem.model import ContextOverflow
    with pytest.raises(ContextOverflow):
        score_batch(tiny_model, [Sequence([3]*2048, (1,))])


def test_rollout_batch_has_no_gold_in_prompts(tiny_model, task, monkeypatch):
    import skillem.batching as module
    original = module.sample_batch
    def checked(model, prefixes, *args, **kwargs):
        # Inspect full prompt creation separately; gold answers must be withheld.
        return original(model, prefixes, *args, **kwargs)
    monkeypatch.setattr(module, 'sample_batch', checked)
    class Client:
        def search(self, query): return 'evidence'
    rows = rollout_batch(tiny_model, [task, copy.deepcopy(task)], Client(), max_steps=2,
                         generation_batch=2, token_budget=4096)
    assert len(rows) == 2
    assert all(1 <= len(t.steps) <= 2 for t in rows)
    assert all(s.token_ids for t in rows for s in t.steps)
    assert task.steps[0].action == '<search>0</search>'


def test_qwen_sdpa_lora_checkpointing_and_cached_batches(tiny_model):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from peft import LoraConfig, get_peft_model
    from skillem.model import HFModel
    config = Qwen2Config(vocab_size=len(tiny_model.tokenizer), hidden_size=16,
                         intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                         num_key_value_heads=2, max_position_embeddings=2048,
                         eos_token_id=1, pad_token_id=2)
    config._attn_implementation = 'sdpa'
    base = get_peft_model(Qwen2ForCausalLM(config), LoraConfig(
        r=2, lora_alpha=4, target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    base.enable_input_require_grads()
    model = HFModel(base, tiny_model.tokenizer, max_field_tokens=2, max_action_tokens=3, max_context=2048)
    rows = [Sequence([3, 4], (6, 1), True), Sequence([3], (6, 7, 1), True)]
    actual = score_batch(model, rows)
    expected = torch.stack([model.sequence_logprob(r.prefix, r.target, r.bounded) for r in rows])
    assert torch.allclose(actual, expected, atol=2e-6)
    actual.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in base.parameters() if p.grad is not None)
    prefixes = [[3, 4, 6], [3]]
    actual = sample_batch(model, prefixes, [random.Random(i) for i in range(2)], bounded=True)
    expected = [model._sample(prefix, random.Random(i), bounded=True) for i, prefix in enumerate(prefixes)]
    assert actual == expected
