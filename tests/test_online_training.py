from dataclasses import replace
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from skillem.online_bank import BankEntry, OnlineModel, OnlineTask, Retriever, attach
from skillem.online_training import bank_update
from skillem.schema import FIELDS, Skill, write_tasks


def test_retrieval_and_online_context_round_trip(tiny_model, task):
    class Encoder:
        def encode(self, texts):
            return torch.tensor([[1., 0.] if 'Paris' in s else [0., 1.] for s in texts])
    skill = Skill(dict(zip(FIELDS, ('geographic origin', '', 'Find the source', '', ''))))
    candidate = BankEntry('a', 2, skill)
    retriever = Retriever(Encoder(), .8)
    miss, hit = retriever.assign([replace(task, question='Paris?'), task], [candidate], 3)
    assert miss.reference is None and hit.reference == candidate
    assert retriever.assign([task], [], 0)[0].reference is None
    restored = OnlineTask.from_dict(hit.to_dict())
    assert restored.reference == hit.reference and restored.bank_version == 3
    assert restored.public().reference == candidate and restored.public().answers == ['<withheld>']
    assert restored.public().steps == []


def test_bank_can_seed_empty_library_and_revise(monkeypatch, tmp_path, task):
    import skillem.online_training as online
    context = replace(task, task_id='probe', question='a separate similar task')
    skill = Skill(dict(zip(FIELDS, ('routing', '', 'find a fact', '', ''))))
    next_skill = Skill(dict(zip(FIELDS, ('routing', '', 'verify carefully', '', ''))))
    monkeypatch.setattr(online, 'sample_priors', lambda *a: [skill])
    monkeypatch.setattr(online, 'assess', lambda model, rows, *a: {'all': {
        'em': float(rows[0].reference is not None and rows[0].reference.skill == next_skill
                    or rows[0].reference is not None and rows[0].reference.id.startswith('online-')
                    and rows[0].reference.version == 1 and a[1].parent.name.startswith('add')),
        'count': len(rows)}})

    class Encoder:
        def encode(self, texts):
            return torch.ones(len(texts), 1)

    config = {'online': {'candidate_count': 1, 'bank_capacity': 1, 'probe_count': 1,
                         'probe_min_gain': .125, 'near_duplicate_threshold': .97},
              'parallel': {'generation_batch_size': 1, 'max_padded_tokens': 1024}}
    recent = [[{'task_id': task.task_id, 'successes': 0, 'reference': None, 'reference_version': None}]]
    retriever = Retriever(Encoder(), .8)
    bank, version = bank_update(None, retriever, [], 0, recent, {task.task_id: task},
                                [context], config, 1, tmp_path/'add')
    assert version == 1 and len(bank) == 1
    entry = bank[0]
    recent[0][0].update(reference=entry.id, reference_version=entry.version)
    monkeypatch.setattr(online, 'sample_priors', lambda *a: [next_skill])
    bank, version = bank_update(None, retriever, bank, version, recent, {task.task_id: task},
                                [context], config, 2, tmp_path/'revise')
    assert version == 2 and bank[0] == BankEntry(entry.id, 2, next_skill)


def test_two_rank_online_train_test_and_resume(tiny_model, task, tmp_path):
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tiny_model.tokenizer), hidden_size=16,
        intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=2048, eos_token_id=1, pad_token_id=2))
    initial = tmp_path / 'initial'
    model.save_pretrained(initial)
    tiny_model.tokenizer.save_pretrained(initial)
    for name, n in [('train', 8), ('validation', 4), ('test', 4)]:
        write_tasks(tmp_path/f'{name}.jsonl', [
            replace(task, task_id=f'{name}-{i}', question=f'{name} question {i}', split=name,
                    steps=[], verified=False) for i in range(n)])
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root/'configs/search_online_is_em.json').read_text())
    config['validation_per_source'] = config['test_per_source'] = 2
    config['model'].update(name=str(initial), device='cpu', dtype='float32', attn_implementation='sdpa',
                           max_field_tokens=1, max_action_tokens=8, max_context=2048,
                           field_token_limits={'steps': 3})
    config['is_em']['samples'] = 2
    config['online'].update(batches=2, collect_tasks=3, rollouts_per_task=2, checkpoint_every_batches=1,
                            validate_every_batches=1, bank_update_every_steps=10,
                            seed_bank=None, probe_pool_per_source=2)
    config_path = tmp_path/'config.json'
    config_path.write_text(json.dumps(config))
    driver = tmp_path/'driver.py'
    driver.write_text("""
import torch
from dataclasses import replace
from skillem.schema import Step
import skillem.online_training as online
torch.set_num_threads(1)
class Encoder:
    def __init__(self, path): pass
    def encode(self, texts): return torch.ones(len(texts), 1)
def scripted(model, rows, client, seed, *args):
    if 'paired-calibration' in seed:
        return [replace(t, steps=[Step('<answer>Paris</answer>' if t.reference else
                                      '<answer>London</answer>')], verified=bool(t.reference)) for t in rows]
    return [replace(t, steps=[Step('<answer>London</answer>' if t.task_id.endswith('draw-1')
                                  else '<answer>Paris</answer>')],
                    verified=not t.task_id.endswith('draw-1')) for t in rows]
online.E5 = Encoder
online.rollout_batch = scripted
online.main()
""")
    out = tmp_path/'out'
    def launch(cfg=config_path, output=out, extra=()):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        result = subprocess.run([sys.executable, '-m', 'torch.distributed.run',
            '--master-addr=127.0.0.1', f'--master-port={port}', '--nproc_per_node=2', str(driver),
            '--config', str(cfg), '--train', str(tmp_path/'train.jsonl'),
            '--validation', str(tmp_path/'validation.jsonl'), '--test', str(tmp_path/'test.jsonl'),
            '--output', str(output), *extra],
            cwd=root, env={**os.environ, 'PYTHONPATH': str(root), 'OMP_NUM_THREADS': '1',
                'TOKENIZERS_PARALLELISM': 'false', 'GLOO_SOCKET_IFNAME': 'lo0' if sys.platform == 'darwin' else 'lo'},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90)
        assert result.returncode == 0, result.stdout

    launch()
    report = json.loads((out/'evaluation/complete.json').read_text())
    assert report['metrics']['all'] == {'count': 2, 'em': 1.}
    first, second = [out/f'train/round-00{i}' for i in (1, 2)]
    assert json.loads((second/'metrics.json').read_text())['step'] == 2
    assert sum(len((first/f'successes-rank-{i:03d}.jsonl').read_text().splitlines()) for i in range(2)) == 3
    loaded = OnlineModel.load(str(second/'theta'))
    assert loaded.field_token_limit('steps') == 3
    assert loaded.field_token_limit('verification') == 1
    state = loaded.model.state_dict()
    latest_path = out/'train/latest.json'
    latest = json.loads(latest_path.read_text())
    latest.update(round=1, round_dir='round-001', step=1, recent=latest['recent'][:1])
    latest_path.write_text(json.dumps(latest))
    launch()
    replayed = OnlineModel.load(str(second/'theta')).model.state_dict()
    assert all(torch.equal(tensor, replayed[name]) for name, tensor in state.items())

    donor = tmp_path/'donor'
    donor_round = donor/'train/round-001'
    donor_round.mkdir(parents=True)
    for name in ('identity.json', 'config.json'):
        (donor/name).write_bytes((out/name).read_bytes())
    (donor_round/'bank-before.json').write_bytes((first/'bank-before.json').read_bytes())
    for rank_id in range(2):
        name = f'collection-rank-{rank_id:03d}'
        first_draw = (first/f'{name}.jsonl').read_text().splitlines()[0]
        (donor_round/f'{name}.partial.jsonl').write_text(first_draw + '\n')
    cutover = tmp_path/'cutover'
    config['environment']['url'] = 'http://127.0.0.1:8033/retrieve'
    cutover_config = tmp_path/'cutover-config.json'
    cutover_config.write_text(json.dumps(config))
    launch(cutover_config, cutover, ('--import-collection-from', str(donor)))
    manifest = json.loads((cutover/'imported-collection/manifest.json').read_text())
    assert manifest['counts_per_rank'] == [1, 1]
    migrated = cutover/'train/round-001'
    for rank_id in range(2):
        rows = [json.loads(line) for line in (migrated/f'collection-rank-{rank_id:03d}.jsonl').read_text().splitlines()]
        assert rows[0]['metadata']['collection_retriever_url'] == 'http://127.0.0.1:8031/retrieve'
        assert all(row['metadata']['collection_retriever_url'] == 'http://127.0.0.1:8033/retrieve'
                   for row in rows[1:])
    assert (cutover/'evaluation/complete.json').exists()

    seed_bank = tmp_path/'seed-bank.json'
    seed_bank.write_text(json.dumps({'general_skills': [{'skill_id': 'seed', 'principle': 'Look up dates',
                                                         'when_to_apply': 'when asking for dates'}]}))
    paired_config = tmp_path/'paired-config.json'
    config['online'].update(collect_tasks=4, seed_bank=str(seed_bank))
    config['paired'] = {'fit_questions': 2, 'confirm_tasks': 2, 'candidate_budget': 2, 'confirm_budget': 1,
                        'screen_questions': 1, 'confirm_questions': 1, 'min_confirm_questions': 1,
                        'min_gain': .03, 'alpha': .3}
    paired_config.write_text(json.dumps(config))
    paired = tmp_path/'paired'
    launch(paired_config, paired, ('--calibrate-only',))
    report = json.loads((paired/'calibration/report.json').read_text())
    assert report['accepted'] and report['confirmation']['wins'] == 2
    assert not (paired/'train').exists()
    launch(paired_config, paired)
    first = paired/'train/round-001'
    progress = json.loads((first/'progress.json').read_text())
    assert progress['calibration_reused_draws'] == 8 and progress['selected'] == 4
    for rank_id in range(2):
        collection = [json.loads(line) for line in (first/f'collection-rank-{rank_id:03d}.jsonl').read_text().splitlines()]
        assert all(row['metadata']['calibration_arm'] == 'after' for row in collection)
    assert (paired/'train/round-002/bank-update/decisions.json').exists()
    assert (paired/'evaluation/complete.json').exists()

    config['online']['rollouts_per_task'] = 4
    config['paired'].update(collection='per_task', slot_retries=1)
    task_config = tmp_path/'task-pairs.json'
    task_config.write_text(json.dumps(config))
    task_output = tmp_path/'task-pairs'
    launch(task_config, task_output)
    assert not (task_output/'calibration').exists()
    for index in (1, 2):
        directory = task_output/f'train/round-{index:03d}'
        report = json.loads((directory/'progress.json').read_text())
        assert report['rollouts'] == 32 and report['selected'] == 4
        assert report['paired_collection']['ties'] == 4
        assert (directory/'routing.json').exists() and (directory/'bank-update/decisions.json').exists()
        for rank_id in range(2):
            chosen = [json.loads(line) for line in (directory/f'successes-rank-{rank_id:03d}.jsonl').read_text().splitlines()]
            assert len(chosen) == 2
            for row in chosen:
                context = row['metadata']['online_context']
                assert bool(context['reference']) == (row['metadata']['paired_arm'] == 'top1')
    assert (task_output/'evaluation/complete.json').exists()
