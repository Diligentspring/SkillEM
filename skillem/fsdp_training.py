"""Full-parameter IS-EM using FSDP for the M-step and batched inference replicas."""
from __future__ import annotations

import argparse
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
from functools import partial

import torch
import torch.distributed as dist
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl, apply_activation_checkpointing, checkpoint_wrapper,
)
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP, FullStateDictConfig, MixedPrecision,
    ShardingStrategy, StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from .batching import Sequence, packs, prior_posterior, score_batch, selective_logits, weighted_sequences
from .cli import load_backend, load_config
from .data import audit_splits, validate_training_tasks
from .distributed import barrier, evaluate_distributed, gather, log, output_lock, rank, world
from .proposals import is_config
from .schema import fingerprint, read_tasks, write_json
from .training import make_optimizer


def wrap_model(backend, device, gradient_checkpointing):
    from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

    raw = backend.model
    if raw.config.model_type != 'qwen2' or not all(p.requires_grad for p in raw.parameters()):
        raise ValueError('The FSDP profile requires a trainable Qwen2 model with no adapters')
    selective_logits(backend)  # Inspect Qwen2's forward before replacing it with FSDP.
    if device.type == 'cuda' and not selective_logits(backend):
        raise ValueError('Install the pinned Transformers 4.51.3 for Qwen2 target-only logits')
    backend.model = FSDP(
        raw, device_id=device, sharding_strategy=ShardingStrategy.FULL_SHARD,
        auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls={Qwen2DecoderLayer}),
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                       buffer_dtype=torch.float32) if device.type == 'cuda' else None,
    )
    if gradient_checkpointing:
        apply_activation_checkpointing(
            backend.model,
            checkpoint_wrapper_fn=partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
            check_fn=lambda module: isinstance(module, Qwen2DecoderLayer),
        )
    return backend


def train_batch(backend, tasks, posterior, optimizer, global_count, options, *,
                sequence_builder=weighted_sequences, component_losses=None):
    rows = list(sequence_builder(backend, tasks, posterior, global_count))
    batches = list(packs(rows, options['sequence_batch_size'], options['max_padded_tokens'],
                         logit_rows=options.get('max_logit_rows')))
    count = torch.tensor(len(batches), device=backend.device)
    dist.all_reduce(count, op=dist.ReduceOp.MAX)
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=backend.device, dtype=torch.float64)
    # FSDP must see the same number of forward/backward collectives per rank.
    # Zero-weight work keeps rank tails aligned without duplicating any task.
    dummy = [Sequence([backend.eos], (backend.eos,), weight=0.)]
    for index in range(int(count)):
        batch = batches[index] if index < len(batches) else dummy
        scores = score_batch(backend, batch)
        losses = -(scores * scores.new_tensor([row.weight for row in batch]))
        loss = losses.sum()
        if component_losses is not None and index < len(batches):
            ids = torch.tensor([row.component for row in batch], device=backend.device)
            component_losses.scatter_add_(0, ids, losses.detach().to(component_losses.dtype))
        total += loss.detach()
        # FSDP averages gradients, and the weights already use the global count.
        (loss * world()).backward()
    norm = backend.model.clip_grad_norm_(options['max_grad_norm'])
    if not bool(torch.isfinite(norm)):
        raise ValueError('Nonfinite FSDP gradient norm')
    optimizer.step()
    return float(total), float(norm)


def save_model(backend, destination):
    # A standard HF checkpoint stores the FP32 master weights without gathering
    # a full GPU copy. It is also the source of the BF16 inference replicas.
    model = backend.model
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                              FullStateDictConfig(offload_to_cpu=backend.device.type == 'cuda', rank0_only=True)):
        state = model.state_dict()
    if rank() == 0:
        model.module.save_pretrained(destination, state_dict=state, safe_serialization=True,
                                     max_shard_size='5GB')
        backend.tokenizer.save_pretrained(destination)
        backend.save_distribution(destination)
    barrier()


def freeze_posterior(model, tasks, config, iteration, directory):
    opts = config['parallel']
    posterior, totals = {}, [0.] * 3
    with (directory / f'posterior-rank-{rank():03d}.jsonl').open('w') as handle:
        for i, task in enumerate(tasks):
            samples, diag = prior_posterior(
                model, task, config['is_em']['samples'], config.get('seed', 0),
                iteration, opts['sequence_batch_size'], opts['generation_batch_size'],
                opts['max_padded_tokens'],
            )
            posterior[task.task_id] = samples
            handle.write(json.dumps({'task_id': task.task_id, 'samples': [
                {'skill': s.skill.to_dict(), 'weight': s.weight} for s in samples],
                'diagnostics': diag}, allow_nan=False) + '\n')
            if i % 10 == 0 or i + 1 == len(tasks):
                handle.flush()
                log(f'round={iteration+1} E-step {i+1}/{len(tasks)}')
            for k, key in enumerate(('ess_ratio', 'max_weight', 'log_Z_hat')):
                totals[k] += diag[key]
    return posterior, totals


def m_step(backend, tasks, posterior, optimizer, config, iteration, directory, previous_updates):
    opts = config['parallel']
    width, every = opts['global_batch_tasks'], opts['log_every_updates']
    total, window, seen, updates = 0., 0., 0, 0
    curve = directory / 'train-curve.jsonl'
    if rank() == 0:
        curve.write_text('')
    for epoch in range(config['m_epochs']):
        ordered = list(tasks)
        random.Random(f"{config.get('seed', 0)}:order:{iteration}:{epoch}").shuffle(ordered)
        for offset in range(0, len(ordered), width):
            chunk = ordered[offset:offset+width]
            local = [task for task in chunk if task.task_id in posterior]
            loss, norm = train_batch(backend, local, posterior, optimizer, len(chunk), opts)
            total += loss * len(chunk)
            window += loss * len(chunk)
            seen += len(chunk)
            updates += 1
            if updates % every == 0 or offset + len(chunk) == len(ordered):
                reduced = torch.tensor(window, device=backend.device, dtype=torch.float64)
                dist.all_reduce(reduced)
                if rank() == 0:
                    point = {'round': iteration+1, 'epoch': epoch+1, 'step': previous_updates+updates,
                             'train_loss': float(reduced)/seen, 'grad_norm': norm, 'task_count': seen}
                    with curve.open('a') as handle:
                        handle.write(json.dumps(point) + '\n')
                    log(json.dumps(point))
                window, seen = 0., 0
    optimizer.zero_grad(set_to_none=True)
    return total, updates


def load_train_model(config, checkpoint, device):
    # Keep FP32 optimizer/master parameters, including across a resume.
    init = {**config, 'model': {**config['model'], 'device': 'cpu', 'dtype': 'float32',
                               'gradient_checkpointing': False}}
    return wrap_model(load_backend(init, checkpoint), device,
                      config['model'].get('gradient_checkpointing', True))


def load_inference_model(config, checkpoint):
    inference = {**config, 'model': {**config['model'], 'gradient_checkpointing': False}}
    return load_backend(inference, checkpoint)


def run(config, tasks, validation, root, device):
    validate_training_tasks(tasks)
    audit_splits({'train': tasks, 'validation': validation})
    if not validation or any(t.split != 'validation' for t in validation):
        raise ValueError('Expected a nonempty validation split')
    identity = {
        'format': 'skillem-fsdp-v1', 'config': fingerprint(config), 'world_size': world(),
        'torch': str(torch.__version__),
        'train': fingerprint([t.to_dict() for t in tasks]),
        'validation': fingerprint([t.to_dict() for t in validation]),
        'code': fingerprint({name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                             for name in ('fsdp_training.py', 'distributed.py', 'batching.py', 'model.py', 'search.py')}),
    }
    marker, latest = root / 'identity.json', root / 'latest.json'
    if rank() == 0:
        if marker.exists() and load_config(marker) != identity:
            raise ValueError('Config, data, code or rank layout changed. Use a new output directory.')
        if latest.exists() and not marker.exists():
            raise ValueError('Checkpoint without a run identity')
        write_json(marker, identity)
        write_json(root / 'config.json', config)
    barrier()
    last = load_config(latest) if latest.exists() else {}
    if last.get('early_stopped') or last.get('round', 0) >= config['rounds']:
        return
    start = last.get('round', 0)
    best, stale, history = last.get('best'), last.get('stale', 0), last.get('history', [])
    checkpoint = str(root / last['round_dir'] / 'theta') if start else None
    torch.manual_seed(config.get('seed', 0))
    backend = load_train_model(config, checkpoint, device)
    optimizer = make_optimizer(backend, config.get('learning_rate', 1e-6))
    if start:
        state = torch.load(root / last['round_dir'] / f'optimizer-rank-{rank():03d}.pt',
                           map_location='cpu', weights_only=True)
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['cpu_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'])
        del state
    local = tasks[rank()::world()]
    previous_updates = sum(row['updates'] for row in history)
    for iteration in range(start, config['rounds']):
        directory = root / f'round-{iteration+1:03d}'
        if rank() == 0:
            # Only unpublished rounds can be cleaned. A fresh validation must
            # correspond to the weights produced by this execution of the round.
            if directory.exists():
                shutil.rmtree(directory)
            directory.mkdir()
        barrier()
        inference = load_inference_model(config, checkpoint)
        posterior, diagnostics = freeze_posterior(inference, local, config, iteration, directory)
        del inference
        barrier()  # Every posterior uses the frozen pre-update model.
        loss, updates = m_step(backend, tasks, posterior, optimizer, config, iteration, directory, previous_updates)
        del posterior

        next_checkpoint = directory / 'theta'
        save_model(backend, next_checkpoint)
        inference = load_inference_model(config, str(next_checkpoint))
        scores = evaluate_distributed(inference, validation, config, directory / 'validation')
        del inference
        sums = gather((loss, diagnostics))
        previous_updates += updates
        result = {
            'round': iteration+1, 'step': previous_updates, 'updates': updates, 'validation': scores,
            'sampled_negative_Q': sum(part[0] for part in sums)/(len(tasks)*config['m_epochs']),
            'is_em': {key: sum(part[1][i] for part in sums)/len(tasks)
                      for i, key in enumerate(('mean_ess_ratio', 'mean_max_weight', 'mean_log_Z_hat'))},
        }
        history.append(result)
        score = scores['macro_em']
        if best is None or score > best['validation_macro_em']:
            best = {'round': iteration+1, 'round_dir': directory.name, 'validation_macro_em': score}
            stale = 0
        else:
            stale += 1
        stopped = bool(config['patience'] and stale >= config['patience'])
        # FSDP flat optimizer shards are rank-local. Resume uses the same wrap
        # policy, optimizer, PyTorch version, and rank layout checked by identity.
        torch.save({'optimizer': optimizer.state_dict(), 'cpu_rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state() if device.type == 'cuda' else None},
                   directory / f'optimizer-rank-{rank():03d}.pt')
        barrier()
        if rank() == 0:
            write_json(directory / 'metrics.json', result)
            write_json(root / 'best.json', best)
            write_json(latest, {'round': iteration+1, 'round_dir': directory.name, 'best': best,
                                'stale': stale, 'history': history, 'early_stopped': stopped})
            log(json.dumps(result))
        barrier()
        checkpoint = str(next_checkpoint)
        if stopped:
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'input', 'validation', 'output'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    options = is_config(config)
    if config['method'] != 'is_em' or options.proposal != 'prior' or options.deduplicate or options.proposal_epochs:
        parser.error('This entry supports basic prior IS-EM')
    if config['model'].get('lora_rank', 0):
        parser.error('Set lora_rank=0 for full-parameter FSDP')
    if any(config['parallel'][k] <= 0 for k in ('global_batch_tasks', 'sequence_batch_size',
            'generation_batch_size', 'rollout_batch_size', 'max_padded_tokens', 'log_every_updates', 'max_grad_norm')):
        parser.error('Batch, token, logging and clip budgets must be positive')
    if config['rounds'] < 1 or config['m_epochs'] < 1 or config['validation_limit'] < 1:
        parser.error('Round, epoch and validation budgets must be positive')
    cuda = config['model']['device'] == 'cuda'
    local_rank = int(os.environ['LOCAL_RANK'])
    device = torch.device('cuda', local_rank) if cuda else torch.device('cpu')
    if cuda:
        if int(os.environ['WORLD_SIZE']) != 4 or config['model']['attn_implementation'] != 'flash_attention_2':
            parser.error('The CUDA profile requires four ranks and FlashAttention 2')
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported() or config['model']['dtype'] != 'bfloat16':
            parser.error('BF16 and support on all four GPUs are required')
    dist.init_process_group('nccl' if cuda else 'gloo', timeout=timedelta(hours=12))
    try:
        with output_lock(args.output):
            validation = read_tasks(args.validation)
            random.Random(config.get('seed', 0)+1000003).shuffle(validation)
            run(config, read_tasks(args.input), validation[:config['validation_limit']], args.output, device)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
