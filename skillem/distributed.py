"""Torchrun IS-EM and batched search evaluation with replicated data parallelism.

Each rank owns disjoint tasks. Variable-length sequence microbatches run locally;
trainable gradients are summed once per GLOBAL task batch. Empty ranks contribute
zeros, with no duplicated/padded tasks and no forward collective deadlocks.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil

import torch
import torch.distributed as dist

from .batching import packs, prior_posterior, rollout_batch, score_batch, weighted_sequences
from .cli import load_backend, load_config
from .data import audit_splits, validate_training_tasks
from .inference import PosteriorSample
from .schema import Skill, fingerprint, read_tasks, write_json, write_tasks
from .search import SearchClient, evaluate
from .training import make_optimizer


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def world():
    return dist.get_world_size() if dist.is_initialized() else 1


def barrier():
    if dist.is_initialized():
        dist.barrier()


def gather(value):
    if not dist.is_initialized():
        return [value]
    values = [None] * world()
    dist.all_gather_object(values, value)
    return values


def log(message):
    print(f'[rank {rank()}] {message}', flush=True)


@contextmanager
def output_lock(root):
    import fcntl
    handle, error = None, None
    if rank() == 0:
        try:
            root.mkdir(parents=True, exist_ok=True)
            handle = (root / '.distributed.lock').open('a')
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            error = str(exc)
    errors = gather(error)
    if any(errors):
        raise RuntimeError(f'Output is locked by another run: {errors}')
    try:
        yield
    finally:
        if handle:
            handle.close()


def synchronize_gradients(model):
    """SUM (not average): local losses already divide by the GLOBAL task count."""
    params = [p for p in model.model.parameters() if p.requires_grad]
    # Buckets cap transient float32 memory, including for non-LoRA audit models.
    bucket, size = [], 0
    def reduce(items):
        flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().float().flatten() for p in items])
        if dist.is_initialized():
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        offset = 0
        for p in items:
            p.grad = flat[offset:offset+p.numel()].view_as(p).to(p.dtype).clone()
            offset += p.numel()
    for p in params:
        if bucket and size + p.numel() > 8_000_000:
            reduce(bucket)
            bucket, size = [], 0
        bucket.append(p)
        size += p.numel()
    if bucket:
        reduce(bucket)


def train_batch(model, tasks, posterior, optimizer, global_count, options):
    optimizer.zero_grad(set_to_none=True)
    rows = list(weighted_sequences(model, tasks, posterior, global_count))
    total, batches = 0., 0
    for batch in packs(rows, options['sequence_batch_size'], options['max_padded_tokens']):
        scores = score_batch(model, batch)
        weights = scores.new_tensor([row.weight for row in batch])
        loss = -(scores * weights).sum()
        if not bool(torch.isfinite(loss)):
            raise ValueError('Nonfinite M-step loss')
        loss.backward()
        total += float(loss.detach())
        batches += 1
    synchronize_gradients(model)
    norm = torch.nn.utils.clip_grad_norm_([p for p in model.model.parameters() if p.requires_grad],
                                         options.get('max_grad_norm', 1.), error_if_nonfinite=True)
    optimizer.step()
    return total, batches, float(norm)


def execution_env(config):
    env = dict(config.get('environment', {}))
    max_steps, temperature = env.pop('max_steps', 4), env.pop('temperature', 1.)
    return SearchClient(**env), max_steps, temperature


def evaluate_distributed(model, tasks, config, directory, resume=False):
    directory = Path(directory)
    if rank() == 0:
        directory.mkdir(parents=True, exist_ok=True)
    barrier()
    options = config['parallel']
    local = tasks[rank()::world()]
    path = directory / f'episodes-rank-{rank():03d}.jsonl'
    completed = {}
    if path.exists():
        if not resume:
            raise ValueError(f'Evaluation file exists: {path}')
        from .schema import Task
        # Repair ONLY a torn final line before appending; retain all valid episodes.
        with path.open('rb+') as handle:
            last_good, needs_newline = 0, False
            for raw in handle:
                try:
                    row = Task.from_dict(json.loads(raw))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    if raw.endswith(b'\n'):
                        raise
                    break
                if row.task_id in completed:
                    raise ValueError('Duplicate evaluation episode')
                completed[row.task_id] = row
                last_good = handle.tell()
                needs_newline = not raw.endswith(b'\n')
            handle.truncate(last_good)
            if needs_newline:
                handle.seek(last_good)
                handle.write(b'\n')
    expected = {t.task_id: t for t in local}
    for tid, t in completed.items():
        source = expected.get(tid)
        if source is None or (t.question, t.answers, t.split, t.data_source) != (source.question, source.answers, source.split, source.data_source):
            raise ValueError('Evaluation inputs/world size changed')
    remaining = [t for t in local if t.task_id not in completed]
    client, max_steps, temperature = execution_env(config)
    with path.open('a') as handle:
        for start in range(0, len(remaining), options['rollout_batch_size']):
            batch = remaining[start:start+options['rollout_batch_size']]
            episodes = rollout_batch(model, batch, client, config.get('seed', 0), max_steps, temperature,
                                     options['generation_batch_size'], options['max_padded_tokens'])
            for episode in episodes:
                completed[episode.task_id] = episode
                handle.write(json.dumps(episode.to_dict(), ensure_ascii=False) + '\n')
            handle.flush()
            log(f'evaluate completed {len(completed)}/{len(local)}')
    # Gather only per-source counters, not tens of thousands of full trajectories.
    from .search import official_score
    counts = {}
    for episode in completed.values():
        row = counts.setdefault(episode.data_source, [0., 0., 0., 0., 0.])
        values = [1, official_score(episode.steps, episode.answers), len(episode.steps),
                  episode.metadata.get('search_calls', 0), episode.metadata.get('generated_tokens', 0)]
        for i, value in enumerate(values):
            row[i] += value
    merged = {}
    for part in gather(counts):
        for source, values in part.items():
            target = merged.setdefault(source, [0.] * 5)
            for i, value in enumerate(values):
                target[i] += value
    summary = {}
    total = [sum(v[i] for v in merged.values()) for i in range(5)]
    for name, values in {**merged, 'all': total}.items():
        n = values[0]
        if n:
            summary[name] = dict(count=int(n), em=values[1]/n, mean_steps=values[2]/n,
                                 mean_search_calls=values[3]/n, mean_generated_tokens=values[4]/n)
    if merged:
        summary['macro_em'] = sum(summary[k]['em'] for k in merged)/len(merged)
    if rank() == 0:
        write_json(directory / 'metrics.json', summary)
    return summary


def run_training(model, tasks, validation, config, output, resume):
    validate_training_tasks(tasks)
    audit_splits({'train': tasks, 'validation': validation})
    if not validation or any(t.split != 'validation' for t in validation):
        raise ValueError('Nonempty validation-only split required')
    root, opts = Path(output), config['parallel']
    config_hash = fingerprint(config)
    data_hash = fingerprint([t.to_dict() for t in tasks])
    validation_hash = fingerprint([t.to_dict() for t in validation])
    code_hash = fingerprint({name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                             for name in ('distributed.py', 'batching.py', 'model.py', 'search.py', 'schema.py')})
    identity = {'config_hash': config_hash, 'data_hash': data_hash, 'validation_hash': validation_hash,
                'code_hash': code_hash, 'world_size': world(), 'format': 'batched-is-em-v1'}
    if rank() == 0:
        if (root / 'identity.json').exists():
            if load_config(root / 'identity.json') != identity:
                raise ValueError('Code/config/data/world size changed; choose a new training output')
        else:
            if (root / 'latest.json').exists():
                raise ValueError('Checkpoint without run identity')
            write_json(root / 'identity.json', identity)
            write_json(root / 'config.json', config)
    barrier()
    optimizer = make_optimizer(model, config.get('learning_rate', 1e-6))
    start, best_score, stale, history = 0, -math.inf, 0, []
    latest = root / 'latest.json'
    if latest.exists():
        if not resume:
            raise ValueError('Checkpoint exists; use --resume')
        marker = load_config(latest)
        state = torch.load(root / marker['round_dir'] / 'state.pt', map_location='cpu', weights_only=False)
        optimizer.load_state_dict(state['optimizer'])
        start, best_score, stale, history = marker['round'], state['best_score'], state['stale'], state['history']
        rng = torch.load(root / marker['round_dir'] / f'rng-rank-{rank():03d}.pt', map_location='cpu', weights_only=False)
        torch.set_rng_state(rng['cpu'])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state(rng['cuda'])
        if marker.get('early_stopped'):
            return
    local = tasks[rank()::world()]
    owned = {t.task_id for t in local}
    previous_updates = sum(row['updates'] for row in history)
    for iteration in range(start, config['rounds']):
        directory = root / f'round-{iteration+1:03d}'
        directory.mkdir(parents=True, exist_ok=True)
        # An incomplete round is retrained from its predecessor. Do not mix old
        # validation episodes with the newly computed model, even if kernels differ.
        if rank() == 0 and (directory / 'validation').exists():
            shutil.rmtree(directory / 'validation')
        barrier()
        posterior, diag_total = {}, [0., 0., 0., 0.]
        # Round-local posterior files are overwritten when restarting an incomplete round.
        with (directory / f'posterior-rank-{rank():03d}.jsonl').open('w') as handle:
            for i, task in enumerate(local):
                samples, diag = prior_posterior(model, task, config['is_em']['samples'], config.get('seed', 0),
                                               iteration, opts['sequence_batch_size'], opts['generation_batch_size'],
                                               opts['max_padded_tokens'])
                posterior[task.task_id] = samples
                handle.write(json.dumps({'task_id': task.task_id, 'samples': [
                    {'skill': s.skill.to_dict(), 'weight': s.weight} for s in samples], 'diagnostics': diag}) + '\n')
                handle.flush()
                for k, key in enumerate(('ess_ratio', 'max_weight', 'log_Z_hat')):
                    diag_total[k] += diag[key]
                diag_total[3] += 1
                if i % 10 == 0:
                    log(f'round={iteration+1} E-step {i+1}/{len(local)}')
        barrier()  # ALL weights use the same frozen model before any M-step update.
        loss_total, updates = 0., 0
        window_loss, window_tasks = 0., 0
        curve_path = directory / 'train-curve.jsonl'
        if rank() == 0:
            curve_path.write_text('')
        for epoch in range(config.get('m_epochs', 1)):
            ordered = list(tasks)
            random.Random(f"{config.get('seed', 0)}:order:{iteration}:{epoch}").shuffle(ordered)
            for offset in range(0, len(ordered), opts['global_batch_tasks']):
                global_tasks = ordered[offset:offset+opts['global_batch_tasks']]
                local_batch = [t for t in global_tasks if t.task_id in owned]
                n = len(global_tasks)
                value, _, norm = train_batch(model, local_batch, posterior, optimizer, n, opts)
                loss_total += value * n
                window_loss += value * n
                window_tasks += n
                updates += 1
                if updates % opts['log_every_updates'] == 0 or offset + n == len(ordered):
                    loss = torch.tensor(window_loss, device=model.device, dtype=torch.float64)
                    if dist.is_initialized():
                        dist.all_reduce(loss, op=dist.ReduceOp.SUM)
                    if rank() == 0:
                        point = {'round': iteration+1, 'epoch': epoch+1,
                                 'step': previous_updates + updates,
                                 'train_loss': float(loss) / window_tasks,
                                 'task_count': window_tasks, 'grad_norm': norm}
                        with curve_path.open('a') as handle:
                            handle.write(json.dumps(point) + '\n')
                        log(json.dumps(point))
                    window_loss, window_tasks = 0., 0
        sums = gather({'loss': loss_total, 'diagnostics': diag_total})
        validation_metrics = evaluate_distributed(model, validation, config, directory / 'validation', resume=True)
        score = validation_metrics['macro_em']
        improved = score > best_score
        best_score, stale = (score, 0) if improved else (best_score, stale+1)
        early_stop = bool(config.get('patience') and stale >= config['patience'])
        record = {'round': iteration+1, 'validation': validation_metrics, 'updates': updates,
                  'step': previous_updates + updates,
                  'sampled_negative_Q': sum(s['loss'] for s in sums)/(len(tasks)*config.get('m_epochs', 1)),
                  'is_em': {key: sum(s['diagnostics'][i] for s in sums)/len(tasks)
                            for i, key in enumerate(('mean_ess_ratio', 'mean_max_weight', 'mean_log_Z_hat'))},
                  'claim': 'approximate IS-EM; no certified monotonicity'}
        history.append(record)
        previous_updates += updates
        if rank() == 0:
            model.save(directory / 'theta')
            torch.save({'optimizer': optimizer.state_dict(), 'best_score': best_score, 'stale': stale,
                        'history': history}, directory / 'state.pt')
            write_json(directory / 'metrics.json', record)
        torch.save({'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state() if torch.cuda.is_available() else None},
                   directory / f'rng-rank-{rank():03d}.pt')
        barrier()
        if rank() == 0:
            if improved:
                write_json(root / 'best.json', {'round': iteration+1, 'round_dir': directory.name,
                                               'validation_macro_em': best_score})
            write_json(latest, {'round': iteration+1, 'round_dir': directory.name, 'early_stopped': early_stop})
            log(json.dumps(record))
        barrier()
        if early_stop:
            break


def checkpoint_checksums(path):
    path = Path(path)
    if not path.is_dir():
        raise ValueError('Use a fully downloaded local model/checkpoint')
    result = {}
    for file in sorted(path.iterdir()):
        if file.is_file() and (file.suffix in {'.safetensors', '.bin', '.json'}):
            h = hashlib.sha256()
            with file.open('rb') as handle:
                for chunk in iter(lambda: handle.read(8*1024*1024), b''):
                    h.update(chunk)
            result[file.name] = h.hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['train', 'evaluate'])
    for name in ('config', 'input', 'output'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--validation')
    parser.add_argument('--checkpoint')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    if config.get('method') != 'is_em' or config.get('is_em', {}).get('proposal') != 'prior':
        parser.error('Distributed entry currently supports basic method=is_em, proposal=prior only')
    from .proposals import is_config
    is_config(config)
    if config['is_em'].get('proposal_epochs', 0) or config['is_em'].get('deduplicate', False):
        parser.error('Use proposal_epochs=0 and deduplicate=false for this entry')
    defaults = dict(global_batch_tasks=32, sequence_batch_size=2, generation_batch_size=4,
                    rollout_batch_size=4, max_padded_tokens=8192, max_grad_norm=1.,
                    log_every_updates=10)
    config['parallel'] = {**defaults, **config.get('parallel', {})}
    for key in defaults:
        if config['parallel'][key] <= 0:
            parser.error(f'parallel.{key} must be positive')
    if config.get('rounds', 0) < 1 or config.get('m_epochs', 1) < 1:
        parser.error('Positive round/epoch counts required')
    distributed = int(os.environ.get('WORLD_SIZE', '1')) > 1
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    cuda = config['model'].get('device', 'cpu').startswith('cuda')
    if cuda:
        torch.cuda.set_device(local_rank)
        config['model']['device'] = 'cuda'  # Same resolved config on every rank.
    if distributed:
        dist.init_process_group('nccl' if cuda else 'gloo', timeout=timedelta(hours=24))
    try:
        with output_lock(Path(args.output)):
            tasks = read_tasks(args.input)
            if args.limit is not None:
                if args.limit < 1:
                    parser.error('Positive --limit required')
                tasks = tasks[:args.limit]
            if not tasks or len({t.task_id for t in tasks}) != len(tasks):
                parser.error('Nonempty input with unique task IDs required')
            torch.manual_seed(config.get('seed', 0))
            checkpoint = args.checkpoint
            if args.command == 'train' and args.resume and (Path(args.output)/'latest.json').exists():
                marker = load_config(Path(args.output)/'latest.json')
                checkpoint = str(Path(args.output)/marker['round_dir']/'theta')
            model = load_backend(config, checkpoint)
            if args.command == 'train':
                if not args.validation:
                    parser.error('--validation is required')
                validation = read_tasks(args.validation)
                random.Random(config.get('seed', 0)+1000003).shuffle(validation)
                validation = validation[:config.get('validation_limit', 128)]
                run_training(model, tasks, validation, config, args.output, args.resume)
            else:
                identity = {'config': config, 'data': fingerprint([t.to_dict() for t in tasks]),
                            'world_size': world(), 'checkpoint': str(Path(checkpoint or config['model']['name']).resolve()),
                            'checkpoint_files': checkpoint_checksums(checkpoint or config['model']['name']),
                            'code_hash': fingerprint({n: hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                                                      for n in ('distributed.py', 'batching.py', 'model.py', 'search.py')})}
                marker = Path(args.output)/'identity.json'
                if marker.exists() and load_config(marker) != identity:
                    raise ValueError('Evaluation identity changed; choose a new output')
                if rank() == 0:
                    write_json(marker, identity)
                barrier()
                log(json.dumps(evaluate_distributed(model, tasks, config, args.output, args.resume)))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
