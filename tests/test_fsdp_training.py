import copy
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from skillem.batching import prior_posterior
from skillem.distributed import train_batch as replicated_update
from skillem.model import HFModel
from skillem.training import make_optimizer
from skillem.schema import write_tasks


def test_fsdp_uneven_ranks_export_and_resume(tiny_model, task, tmp_path):
    root = Path(__file__).resolve().parents[1]
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tiny_model.tokenizer), hidden_size=16,
        intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=2048, eos_token_id=1, pad_token_id=2))
    initial = tmp_path / 'initial'
    model.save_pretrained(initial)
    tiny_model.tokenizer.save_pretrained(initial)
    write_tasks(tmp_path/'train.jsonl', [task])
    val = copy.deepcopy(task)
    val.task_id, val.question, val.split = 'val', 'held out 1', 'validation'
    write_tasks(tmp_path/'val.jsonl', [val])
    config = {'method': 'is_em', 'seed': 0, 'rounds': 2, 'm_epochs': 1, 'validation_limit': 1, 'patience': 0,
              'is_em': {'samples': 2, 'proposal': 'prior'},
              'model': {'name': str(initial), 'device': 'cpu', 'dtype': 'float32',
                        'attn_implementation': 'sdpa', 'max_field_tokens': 1, 'max_action_tokens': 1,
                        'max_context': 2048, 'gradient_checkpointing': True},
              'parallel': {'global_batch_tasks': 2, 'sequence_batch_size': 2, 'log_every_updates': 1,
                           'generation_batch_size': 2, 'rollout_batch_size': 2,
                           'max_padded_tokens': 4096, 'max_grad_norm': 1.},
              'environment': {'max_steps': 1}}
    (tmp_path/'config.json').write_text(json.dumps(config))
    output = tmp_path/'train'

    def launch(module, arguments):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        result = subprocess.run([sys.executable, '-m', 'torch.distributed.run',
                    '--master-addr=127.0.0.1', f'--master-port={port}', '--nproc_per_node=2',
                    '-m', module, *map(str, arguments)],
                    cwd=root, env={**os.environ, 'PYTHONPATH': str(root), 'OMP_NUM_THREADS': '1',
                        'TOKENIZERS_PARALLELISM': 'false', 'GLOO_SOCKET_IFNAME': 'lo0' if sys.platform == 'darwin' else 'lo'},
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=80)
        assert result.returncode == 0, result.stdout

    common = ['--config', tmp_path/'config.json']
    train_args = [*common, '--input', tmp_path/'train.jsonl', '--validation', tmp_path/'val.jsonl', '--output', output]
    launch('skillem.fsdp_training', train_args)
    for index in (0, 1):
        assert (output/f'round-001/optimizer-rank-{index:03d}.pt').exists()
    reference = HFModel.load(initial, max_field_tokens=1, max_action_tokens=1, max_context=2048,
                             attn_implementation='sdpa')
    opts = config['parallel']
    posterior, _ = prior_posterior(reference, task, 2, 0, 0, 2, 2, 4096)
    expected_loss, _, _ = replicated_update(reference, [task], {task.task_id: posterior},
                                            make_optimizer(reference, 1e-6), 1, opts)
    first_weights = HFModel.load(output/'round-001/theta').model.state_dict()
    for name, value in reference.model.state_dict().items():
        assert torch.allclose(value, first_weights[name], atol=2e-6, rtol=2e-5), name
    final = HFModel.load(output/'round-002/theta').model.state_dict()
    assert any(not torch.equal(p, final[name]) for name, p in model.state_dict().items())
    curve = json.loads((output/'round-001/train-curve.jsonl').read_text())
    assert curve['task_count'] == curve['step'] == 1
    assert abs(curve['train_loss'] - expected_loss) < 2e-5

    # Simulate a crash after the first committed round, which also tests that
    # stale output from the second round cannot supply validation scores.
    latest = output/'latest.json'
    first = json.loads((output/'round-001/metrics.json').read_text())
    best = {'round': 1, 'round_dir': 'round-001', 'validation_macro_em': first['validation']['macro_em']}
    latest.write_text(json.dumps({'round': 1, 'round_dir': 'round-001', 'best': best, 'stale': 0, 'history': [first]}))
    launch('skillem.fsdp_training', train_args)
    resumed = HFModel.load(output/'round-002/theta').model.state_dict()
    for name in final:
        assert torch.equal(final[name], resumed[name]), name

    evaluation = tmp_path/'evaluation'
    launch('skillem.distributed', ['evaluate', *common, '--input', tmp_path/'val.jsonl',
                                  '--checkpoint', output/'round-002/theta', '--output', evaluation])
    assert json.loads((evaluation/'metrics.json').read_text())['all']['count'] == 1
