from dataclasses import replace
import json
import math
import os
from pathlib import Path
import random
import runpy
import socket
import subprocess
import sys

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from skillem.batching import Sequence, packs, score_batch
from skillem.online_bank import BankEntry, Retriever, attach
from skillem.online_model_router import FixedReferenceModel, QuestionAdaptedSkillRLModel, route_draws
from skillem.schema import FIELDS, SKILLRL_FIELDS, Skill, write_tasks
from skillem.shared_retrieval import DATA_NAMES, MODEL_ID, MODEL_REVISION, file_hash, matching_settings


def test_routing_strata_are_corrected_and_projection_budget_packs():
    logp = tuple(map(math.log, (.97, .03)))
    routes, logq = route_draws(logp, 16, 2, random.Random(0))
    assert sum(routes) == 2
    assert sum(math.exp(logp[a]-logq[a]) for a in routes if a)/len(routes) == pytest.approx(.03)
    assert sum(math.exp(logp[a]-logq[a]) for a in routes)/len(routes) == pytest.approx(1.)
    assert route_draws((0., -math.inf), 4, 2, random.Random(0))[0] == [False]*4
    short = Sequence([3]*1300, (6,)*64)
    long = Sequence([3]*100, (6,)*1024)
    assert len(list(packs([short, long], 8, 16384, logit_rows=2048))) == 2


def test_decision_loss_uses_only_two_labels(tiny_model):
    r = Sequence([3, 6, 7], (6,), choice=(6, 7, .75))
    logp = score_batch(tiny_model, [r], choice_logprobs=True)[0]
    assert torch.allclose(logp.exp().sum(), torch.ones(()))
    score = score_batch(tiny_model, [r])[0]
    assert torch.allclose(score, .25*logp[0]+.75*logp[1])
    tiny_model.accelerated_batches = True
    other = Sequence([3, 6], (7,))
    mixed = score_batch(tiny_model, [other, r])
    assert torch.allclose(mixed[1], score, atol=2e-6)
    assert torch.allclose(mixed[0], score_batch(tiny_model, [other])[0], atol=2e-6)
    mixed.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in tiny_model.model.parameters())


def test_fixed_reference_is_visible_only_to_skill_generation(tiny_model, task, monkeypatch):
    class Encoder:
        def encode(self, texts):
            return torch.tensor([[1.] if text.startswith('query:') else [-1.] for text in texts])

    entry = BankEntry('seed', 0, Skill(dict.fromkeys(FIELDS, 'unique_reference_text')))
    chosen, = Retriever(Encoder(), .8).assign_top1([task], [entry], 0)
    assert chosen.reference == entry
    backend = FixedReferenceModel(tiny_model.model, tiny_model.tokenizer)
    prompts = []
    monkeypatch.setattr(backend, '_chat', lambda text: prompts.append(text) or [3])
    backend._field_prompt(chosen.public(), 'steps')
    assert 'unique_reference_text' in prompts[-1]
    assert 'exactly A or B' not in prompts[-1]
    z = Skill(dict.fromkeys(FIELDS, 'unique_generated_text'))
    backend._action_prefix(attach(task, entry, 0).public(), z, [])
    assert 'unique_generated_text' in prompts[-1] and 'unique_reference_text' not in prompts[-1]


def test_question_adapted_generation_matches_current_question(tiny_model, task, monkeypatch):
    model = QuestionAdaptedSkillRLModel(tiny_model.model, tiny_model.tokenizer)
    reference = BankEntry('reference', 1, Skill(dict.fromkeys(SKILLRL_FIELDS, 'retrieved evidence workflow')))
    public = attach(task, reference, 0).public()
    monkeypatch.setattr(model, '_chat', lambda body: body)
    for field in ('title', 'principle'):
        prompt = model._field_prompt(public, field)
        assert f'Question: {task.question}' in prompt
        assert 'tailored to the specific question' in prompt
        assert 'retrieved evidence workflow' in prompt
        assert '3–5' not in prompt and '1–2' not in prompt


@pytest.mark.parametrize('profile', ['model_routed', 'fixed_reference', 'skillrl_aligned'])
def test_online_distributed_smoke(tmp_path, tiny_model, task, profile):
    fixed = profile != 'model_routed'
    ranks = 6 if profile == 'skillrl_aligned' else 4
    tokenizer = tiny_model.tokenizer
    tokenizer.add_tokens(['A', 'B'])
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tokenizer), hidden_size=16,
        intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=2048, eos_token_id=1, pad_token_id=2, use_sliding_window=False))
    initial = tmp_path/'initial'
    model.save_pretrained(initial)
    tokenizer.save_pretrained(initial)
    validation_count = 128 if fixed else 4
    for name, n in [('train', 16), ('validation', max(8, validation_count)), ('test', 8)]:
        write_tasks(tmp_path/f'{name}.jsonl', [
            replace(task, task_id=f'{name}-{i}', question=f'{name} question {i}', split=name,
                    data_source='nq' if i%2 else 'hotpotqa', steps=[], verified=False) for i in range(n)])
    bank = tmp_path/'bank.json'
    bank.write_text(json.dumps({'general_skills': [{'skill_id': 'seed', 'principle': 'search 0',
                                                    'when_to_apply': '0'}]}))
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root/f'configs/search_online_{profile}_is_em.json').read_text())
    config.update(validation_per_source=validation_count//2, test_per_source=2)
    config['model'].update(name=str(initial), device='cpu', dtype='float32', attn_implementation='sdpa',
                           max_field_tokens=2, max_action_tokens=8, max_context=2048, field_token_limits={'steps': 3})
    config['online'].update(batches=1, collect_tasks=8, seed_bank=str(bank), probe_pool_per_source=2)
    config['is_em']['samples'] = 4
    config['parallel'].update(sequence_batch_size=4, max_logit_rows=16, e_step_task_batch=2)
    if profile == 'skillrl_aligned':
        from skillem.schema import read_tasks
        config['model']['max_prompt_tokens'] = 1500
        config['model']['field_token_limits'] = {'principle': 3}
        plan_path = tmp_path/'plan.json'
        files = {name: tmp_path/f'{name}.jsonl' for name in DATA_NAMES}
        groups = {
            group: [{'skill_id': f'{group}_{i}', 'title': 'Find facts',
                     'principle': 'Search', 'when_to_apply': 'Any question'} for i in range(6)]
            for group in ('general', 'task_specific')
        }
        bank.write_text(json.dumps({'general_skills': groups['general'],
                                    'task_specific_skills': {'nq': groups['task_specific']}}))
        skills = {row['skill_id']: {'group': group} for group, rows in groups.items() for row in rows}
        plan_path.write_text(json.dumps({
            'version': 2, 'model': MODEL_ID, 'revision': MODEL_REVISION,
            'settings': matching_settings(config), 'seed_bank_sha256': file_hash(bank),
            'inputs': {name: file_hash(path) for name, path in files.items()},
            'questions': {row.question: list(skills) for path in files.values() for row in read_tasks(path)},
            'skills': skills, 'mistakes': [],
        }))
        config['shared_retrieval']['plan'] = str(plan_path)
    config_path = tmp_path/'config.json'
    config_path.write_text(json.dumps(config))
    driver = tmp_path/'driver.py'
    driver.write_text('''
from dataclasses import replace
from pathlib import Path
import sys
import torch
from skillem.batching import selective_logits
from skillem.online_model_router import FixedReferenceModel, SkillRLAlignedModel
from skillem.schema import Step
import skillem.online_training as online
torch.set_num_threads(1)
class Encoder:
    def __init__(self, _): pass
    def encode(self, texts): return torch.ones(len(texts), 1)
def scripted(model, rows, client, seed, *args):
    result = []
    for t in rows:
        if isinstance(model, FixedReferenceModel):
            if isinstance(model, SkillRLAlignedModel):
                assert len(t.reference.id.split('+')) == 12
            else:
                assert t.reference.id == 'seed'
            assert 'decision' not in t.metadata
            if t.split == 'train':
                run = Path(sys.argv[sys.argv.index('--output')+1])
                assert (run/'train/round-000/metrics.json').is_file()
                success = t.metadata['draw'] < 2
            else:
                if t.split == 'validation':
                    assert seed == '0:validation'
                success = True
        elif seed.endswith(':pair'):
            prefer_load = int(t.metadata['original_task_id'].split('-')[-1]) % 2 == 1
            success = bool(t.reference) == prefer_load or t.metadata['draw'] == 0
        else:
            assert t.metadata['decision'] in ('load', 'empty')
            assert t.metadata['retrieved_skill_id'] == 'seed'
            success = True
        result.append(replace(t, steps=[Step('<answer>Paris</answer>' if success else '<answer>London</answer>')],
                              verified=success))
    return result
online.E5 = Encoder
online.rollout_batch = scripted
original_wrap = online.wrap_model
def checked_wrap(*args):
    backend = original_wrap(*args)
    assert selective_logits(backend)
    return backend
online.wrap_model = checked_wrap
if '--run-dir' in sys.argv:
    from skillem import round0_test
    round0_test.E5 = Encoder
    round0_test.main()
else:
    online.main()
''')
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    out = tmp_path/'run'
    command = [sys.executable, '-m', 'torch.distributed.run', '--master-addr=127.0.0.1',
        f'--master-port={port}', f'--nproc_per_node={ranks}', str(driver), '--config', str(config_path),
        '--train', str(tmp_path/'train.jsonl'), '--validation', str(tmp_path/'validation.jsonl'),
        '--test', str(tmp_path/'test.jsonl'), '--output', str(out)]
    subprocess_opts = {'cwd': root,
        'env': {**os.environ, 'PYTHONPATH': str(root), 'OMP_NUM_THREADS': '1', 'TOKENIZERS_PARALLELISM': 'false',
                'GLOO_SOCKET_IFNAME': 'lo0' if sys.platform == 'darwin' else 'lo'},
        'stdout': subprocess.PIPE, 'stderr': subprocess.STDOUT, 'text': True, 'timeout': 120}
    result = subprocess.run(command, **subprocess_opts)
    assert result.returncode == 0, result.stdout
    directory = out/'train/round-001'
    assert (out/'skillbank.json').read_bytes() == (directory/'bank.json').read_bytes()
    assert not (directory/'bank-update').exists()
    metrics = json.loads((directory/'progress.json').read_text())
    assert metrics['rollouts'] == 64 and metrics['selected'] == 8
    assert metrics['validation']['all']['count'] == validation_count
    assert ('routing' in metrics['validation']) != fixed
    assert {'e_generate', 'e_score'} <= set(metrics['seconds_by_phase_max_rank'])
    losses = json.loads((directory/'train-curve.jsonl').read_text())
    assert ('decision_loss' in losses) != fixed
    split = [losses[k] for k in ('decision_loss', 'skill_loss', 'execution_loss') if k in losses]
    assert all(math.isfinite(v) and v > 0 for v in split)
    assert sum(split) == pytest.approx(losses['train_loss'], rel=1e-6)
    for i in range(ranks):
        cases = [json.loads(line) for line in (directory/f'mstep-cases-rank-{i:03d}.jsonl').read_text().splitlines()]
        posterior = [json.loads(line) for line in (directory/f'posterior-rank-{i:03d}.jsonl').read_text().splitlines()]
        assert len(cases) == len(posterior) == len(range(i, 8, ranks))
        for case, record in zip(sorted(cases, key=lambda r: r['task_id']), sorted(posterior, key=lambda r: r['task_id'])):
            if profile == 'skillrl_aligned':
                assert len(case['retrieved_skill_ids']) == 12
                assert set(case['representative']['skill']['fields']) == {'title', 'principle', 'when_to_apply'}
            else:
                assert case['retrieved_skill_id'] == 'seed'
            i_best = case['representative_index']
            if fixed:
                assert record['retrieved_skill_id'] == case['retrieved_skill_id']
                assert len(record['skills']) == 4
                assert case['representative'] == {'skill': record['skills'][i_best], 'weight': record['weights'][i_best]}
                assert case['y_draw'] in (0, 1) and 'prior_load' not in case
                expected = torch.tensor(record['diagnostics']['log_execution']).softmax(0).tolist()
                assert record['weights'] == pytest.approx(expected, abs=1e-6)
            else:
                assert {r['route'] for r in record['candidates']} == {'load', 'empty'}
                assert record['candidates'][i_best] == case['representative']
    final = json.loads((out/'evaluation/complete.json').read_text())
    assert final['metrics']['all']['count'] == 4
    if fixed:
        initial_dir = out/'train/round-000'
        baseline_path = initial_dir/'metrics.json'
        baseline = json.loads(baseline_path.read_text())
        assert baseline['step'] == 0 and baseline['validation'] == metrics['validation']
        assert metrics['validation_delta_from_round0'] == final['best_validation_delta_from_round0'] == 0
        assert not (initial_dir/'train-curve.jsonl').exists()
        for i in range(ranks):
            name = f'validation/episodes-rank-{i:03d}.jsonl'
            assert (initial_dir/name).read_bytes() == (directory/name).read_bytes()
            raw = (directory/f'collection-rank-{i:03d}.jsonl').read_text().splitlines()
            assert len(raw) == 8 * len(range(i, 8, ranks))
        plot = runpy.run_path(str(root/'scripts/plot_a800_curves.py'))
        assert [p['step'] for p in plot['load_points'](out/'train')[1]] == [0, 1]
        baseline_mtime = baseline_path.stat().st_mtime_ns
        resumed = subprocess.run(command, **subprocess_opts)
        assert resumed.returncode == 0, resumed.stdout
        assert 'Final test already complete' in resumed.stdout and baseline_path.stat().st_mtime_ns == baseline_mtime
        final_path = out/'evaluation/complete.json'
        trained_report = final_path.read_bytes()
        eval_command = [*command[:7], '--run-dir', str(out), '--repo-dir', str(root)]
        evaluated = subprocess.run(eval_command, **subprocess_opts)
        assert evaluated.returncode == 0, evaluated.stdout
        report = json.loads((out/'evaluation-round0/complete.json').read_text())
        assert report['round'] == 0 and report['model'] == str(initial.resolve())
        assert report['metrics'] == final['metrics']
        assert final_path.read_bytes() == trained_report
