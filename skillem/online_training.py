"""Alternating online IS-EM with a versioned shared retrieval bank."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from urllib.error import HTTPError, URLError

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, FullStateDictConfig, StateDictType

from .batching import prior_posteriors, rollout_batch, sample_priors
from .data import audit_splits, validate_training_tasks
from .distributed import barrier, execution_env, gather, log, output_lock, rank, world
from .fsdp_training import save_model, train_batch, wrap_model
from .model import ContextOverflow
from .online_accel import ConcurrentSearch
from .online_bank import BankEntry, E5, OnlineModel, Retriever, attach, seed_entries
from .online_calibration import calibrate, draw_slots
from .online_model_router import (
    FixedReferenceModel, LearnedRoutingModel, QuestionAdaptedSkillRLModel, SkillRLAlignedModel,
    joint_posteriors, route_evaluation, routed_sequences,
)
from .online_review import review_bank
from .online_task_pairs import collect_task_pairs, complete_slots, evaluation_gate, pair_metrics
from .online_resume import collection_file, import_first_collection, read_collection, validate_collection
from .schema import Skill, fingerprint, read_tasks, write_json, write_tasks
from .shared_retrieval import DATA_NAMES, SharedReferenceRetriever, load_plan, matching_settings
from .training import make_optimizer


def question_key(task):
    return task.question.strip().casefold()


def balanced(tasks, count, seed, *, total=False):
    groups = defaultdict(list)
    for task in tasks:
        groups[task.data_source].append(task)
    rng = random.Random(seed)
    if not total:
        return [task for source in sorted(groups)
                for task in rng.sample(groups[source], min(count, len(groups[source])))]
    if count < 1:
        raise ValueError('Positive sample size required')
    count = min(count, len(tasks))
    queues = {source: iter(rng.sample(rows, min(count, len(rows)))) for source, rows in sorted(groups.items())}
    selected = []
    while len(selected) < count:
        for source in list(queues):
            task = next(queues[source], None)
            if task is None:
                del queues[source]
            else:
                selected.append(task)
                if len(selected) == count:
                    break
    return selected


def split_inputs(train, validation, test, config):
    audit_splits({'train': train, 'validation': validation, 'test': test})
    if any(t.split != name for name, rows in [('train', train), ('validation', validation), ('test', test)] for t in rows):
        raise ValueError('Input has incorrect split labels')
    unique = list({question_key(t): t for t in reversed(train)}.values())[::-1]
    seed = config.get('seed', 0)
    groups = defaultdict(list)
    for task in unique:
        groups[task.data_source].append(task)
    probes = [t for source in sorted(groups) for t in random.Random(f'{seed}:probes:{source}').sample(
        groups[source], min(config['online']['probe_pool_per_source'], len(groups[source]) // 4))]
    reserved = {question_key(task) for task in probes}
    training = [task for task in unique if question_key(task) not in reserved]
    if config.get('model_routing') or config.get('fixed_reference'):
        val = balanced(validation, 2*config['validation_per_source'], f'{seed}:validation', total=True)
        if config.get('fixed_reference') and len(val) != 2*config['validation_per_source']:
            raise ValueError('Insufficient validation questions for the fixed-reference profile')
    else:
        val = balanced(validation, config['validation_per_source'], f'{seed}:validation')
    test = balanced(test, config['test_per_source'], f'{seed}:test')
    if not training or not probes or not val or not test:
        raise ValueError('Need training, bank probe, validation and test examples')
    return training, probes, val, test


def options_for_model(config, *, device, dtype, checkpoint=None):
    options = {**config['model'], 'device': str(device), 'dtype': dtype, 'gradient_checkpointing': False}
    initial = options.pop('name')
    if fixed := config.get('fixed_reference'):
        if fixed.get('skillrl_prompt') == 'question-adapted':
            cls = QuestionAdaptedSkillRLModel
        else:
            cls = SkillRLAlignedModel if fixed.get('skillrl_schema') else FixedReferenceModel
    else:
        cls = LearnedRoutingModel if config.get('model_routing') else OnlineModel
    return cls.load(str(checkpoint or initial), **options)


@torch.no_grad()
def sync_inference(backend, inference, device):
    """Refresh the inference copy without writing a model checkpoint each batch."""
    model = backend.model
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                              FullStateDictConfig(offload_to_cpu=device.type == 'cuda', rank0_only=True)):
        master = model.state_dict()
    inference.model.to(device).eval()
    targets = inference.model.state_dict()
    if rank() == 0 and set(master) != set(targets):
        raise ValueError('FSDP and inference model state keys differ')
    for name, target in targets.items():
        if rank() == 0:
            tensor = master.pop(name).to(device=device, dtype=target.dtype).contiguous()
        else:
            tensor = torch.empty(target.shape, dtype=target.dtype, device=device)
        dist.broadcast(tensor, 0)
        target.copy_(tensor)
        del tensor


def rollout_rows(model, tasks, config, seed, output, restored=None, *, record_retriever_failure=False):
    options = config['parallel']
    client, steps, temperature = execution_env(config)

    def execute(batch):
        try:
            return rollout_batch(model, batch, search, seed, steps, temperature,
                                 options['generation_batch_size'], options['max_padded_tokens'])
        except torch.cuda.OutOfMemoryError:
            issue = 'cuda_oom'
        except ContextOverflow:
            issue = 'context_overflow'
        except (URLError, TimeoutError, ConnectionError) as error:
            if not record_retriever_failure:
                raise
            if isinstance(error, HTTPError) and error.code not in (408, 429) and error.code < 500:
                raise
            issue = 'retriever_error'
        if issue == 'cuda_oom' and model.device.type == 'cuda':
            torch.cuda.empty_cache()
        if len(batch) > 1:
            middle = len(batch) // 2
            return execute(batch[:middle]) + execute(batch[middle:])
        log(f'{issue}: {batch[0].task_id}')
        row = batch[0]
        return [replace(row, steps=[], verified=False, metadata={**row.metadata, 'resource_failure': issue})]

    width = options['rollout_batch_size']
    started = time.monotonic()
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix('.partial.jsonl')
    restored = restored or {}
    episodes = [restored[task.task_id] for task in tasks if task.task_id in restored]
    pending = [task for task in tasks if task.task_id not in restored]
    verified = sum(row.verified for row in episodes)
    failures = sum(bool(row.metadata.get('resource_failure')) for row in episodes)
    write_tasks(partial, episodes)
    if restored:
        log(f'{output.parent.name}/{output.stem} reused={len(restored)} pending={len(pending)}')
    with ConcurrentSearch(client, options['retrieval_workers']) as search, partial.open('a', encoding='utf-8') as handle:
        for offset in range(0, len(pending), width):
            rows = execute(pending[offset:offset+width])
            if output.name.startswith('collection-rank-'):
                rows = [replace(row, metadata={**row.metadata, 'collection_retriever_url': client.url})
                        for row in rows]
            episodes.extend(rows)
            for row in rows:
                handle.write(json.dumps(row.to_dict(), ensure_ascii=False) + '\n')
            handle.flush()
            verified += sum(row.verified for row in rows)
            failures += sum(bool(row.metadata.get('resource_failure')) for row in rows)
            if offset == 0 or offset % (width * 2) == 0 or len(episodes) == len(tasks):
                log(f'{output.parent.name}/{output.stem} {len(episodes)}/{len(tasks)} '
                    f'verified={verified} failures={failures} elapsed={time.monotonic()-started:.1f}s '
                    f'retriever_wait={search.seconds:.1f}s HTTP={search.requests}')
    partial.replace(output)
    by_id = {row.task_id: row for row in episodes}
    return [by_id[task.task_id] for task in tasks]


def collect(model, local, config, iteration, directory, imported=None, precollected=None):
    count = config['online']['rollouts_per_task']
    seed = f"{config.get('seed', 0)}:batch:{iteration}"
    draws = draw_slots(local, count)
    fixed = config.get('fixed_reference')
    output = directory/f'collection-rank-{rank():03d}.jsonl'
    if fixed:
        episodes = complete_slots(model, draws, config, seed, output, rollout_rows, fixed['slot_retries'])
    else:
        existing = validate_collection(draws, read_collection(collection_file(directory, rank())))
        restored = validate_collection(draws, read_collection(collection_file(imported, rank()))) if imported else {}
        if precollected:
            restored.update(validate_collection(draws, precollected))
        for tid in restored.keys() & existing.keys():
            if restored[tid].to_dict() != existing[tid].to_dict():
                raise ValueError(f'Conflicting saved copies of draw: {tid}')
        restored.update(existing)
        episodes = rollout_rows(model, draws, config, seed, output, restored)

    successes = defaultdict(list)
    by_question = defaultdict(list)
    for episode in episodes:
        original = episode.metadata['original_task_id']
        by_question[original].append(episode)
        if episode.verified:
            successes[original].append(episode)
    incomplete = {tid for tid, rows in by_question.items()
                  if fixed and any(row.metadata.get('resource_failure') for row in rows)}
    selected = {}
    for original, rows in successes.items():
        if original in incomplete:
            continue
        chosen = random.Random(f'{seed}:choose:{original}').choice(rows)
        selected[original] = replace(chosen, task_id=original)
    stats = [{'task_id': original, 'successes': len(successes[original]),
              'reference': rows[0].reference.id if rows[0].reference else None,
              'reference_version': rows[0].reference.version if rows[0].reference else None,
              'failures': sum(bool(row.metadata.get('resource_failure')) for row in rows),
              'draws': len(rows)} for original, rows in by_question.items()]
    write_tasks(directory / f'successes-rank-{rank():03d}.jsonl', list(selected.values()))
    if selected:
        validate_training_tasks(list(selected.values()))
    return selected, stats


def infer_posterior(model, selected, config, iteration, directory, timing=None):
    opts = config['parallel']
    posterior, ess = {}, 0.
    width, started = opts['e_step_task_batch'], time.monotonic()
    tasks = list(selected.values())
    routing = config.get('model_routing')
    fixed = config.get('fixed_reference')
    with (directory / f'posterior-rank-{rank():03d}.jsonl').open('w') as handle:
        for offset in range(0, len(tasks), width):
            batch = tasks[offset:offset+width]
            scoring, generation = opts['sequence_batch_size'], opts['generation_batch_size']
            while True:
                try:
                    if routing:
                        results = joint_posteriors(model, batch, config['is_em']['samples'], config.get('seed', 0),
                                                   iteration, scoring, generation, opts,
                                                   routing['min_candidates_per_route'], timing)
                    else:
                        results = prior_posteriors(model, batch, config['is_em']['samples'], config.get('seed', 0),
                                                   iteration, scoring, generation, opts['max_padded_tokens'],
                                                   logit_rows=opts.get('max_logit_rows'), timing=timing if fixed else None)
                    break
                except torch.cuda.OutOfMemoryError:
                    if scoring == generation == 1:
                        raise
                torch.cuda.empty_cache()
                scoring, generation = max(1, scoring//2), max(1, generation//2)
                log(f'E-step CUDA OOM; retrying with scoring={scoring} generation={generation}')
            for task, (samples, diagnostics) in zip(batch, results):
                tid = task.task_id
                posterior[tid] = samples
                ess += diagnostics['ess_ratio']
                detail = ({'candidates': [s.to_dict() for s in samples]} if routing else
                          {'weights': [s.weight for s in samples], 'skills': [s.skill.to_dict() for s in samples]})
                if fixed:
                    detail['retrieved_skill_id'] = task.reference.id
                    field = 'principle' if fixed.get('skillrl_schema') else 'steps'
                    lengths = [len(s.skill.token_ids[field]) - 1 for s in samples]
                    diagnostics.update({f'mean_{field}_tokens': sum(lengths)/len(lengths),
                                        f'{field}_at_limit': sum(n == model.field_token_limit(field) for n in lengths)})
                    if fixed.get('skillrl_schema'):
                        detail['retrieved_skill_ids'] = task.reference.id.split('+')
                handle.write(json.dumps({'task_id': tid, **detail, 'diagnostics': diagnostics}) + '\n')
            handle.flush()
            log(f'batch={iteration} E-step {offset+len(batch)}/{len(tasks)} elapsed={time.monotonic()-started:.1f}s')
    return posterior, ess


def update_model(model, optimizer, local, posterior, ids, config, iteration, step, directory):
    opts = config['parallel']
    width = opts['global_batch_tasks']
    ordered = list(ids)
    random.Random(f"{config.get('seed', 0)}:m:{iteration}").shuffle(ordered)
    routing = config.get('model_routing')
    track_components = routing or config.get('fixed_reference')
    for offset in range(0, len(ordered), width):
        batch = ordered[offset:offset+width]
        started = time.monotonic()
        tasks = [local[tid] for tid in batch if tid in local]
        components = torch.zeros(3, dtype=torch.float64, device=model.device) if track_components else None
        kwargs = {'sequence_builder': routed_sequences} if routing else {}
        if track_components:
            kwargs['component_losses'] = components
        loss, norm = train_batch(model, tasks, posterior, optimizer, len(batch), opts, **kwargs)
        reduced = torch.tensor(loss, device=model.device, dtype=torch.float64)
        dist.all_reduce(reduced)
        step += 1
        breakdown = {}
        if track_components:
            dist.all_reduce(components)
            breakdown = dict(zip(('decision_loss', 'skill_loss', 'execution_loss'), components.tolist()))
            if not routing:
                del breakdown['decision_loss']
            with (directory/f'mstep-cases-rank-{rank():03d}.jsonl').open('a') as out:
                for task in tasks:
                    samples = posterior[task.task_id]
                    i = max(range(len(samples)), key=lambda j: samples[j].weight)
                    point = {'task_id': task.task_id, 'question': task.question, 'step': step,
                             'y_draw': task.metadata['draw'],
                             'y_id': f"{task.task_id}:draw-{task.metadata['draw']}",
                             'retrieved_skill_id': task.reference.id if task.reference else None,
                             'representative_index': i, 'representative': samples[i].to_dict(),
                             'posterior_file': f'posterior-rank-{rank():03d}.jsonl'}
                    if routing:
                        point.update(y_arm=task.metadata['paired_arm'],
                                     prior_load=next((math.exp(s.log_p_route) for s in samples if s.load), 0.),
                                     posterior_load=sum(s.weight for s in samples if s.load))
                    if config.get('fixed_reference', {}).get('skillrl_schema'):
                        point['retrieved_skill_ids'] = task.reference.id.split('+')
                    out.write(json.dumps(point, ensure_ascii=False) + '\n')
        if rank() == 0:
            point = {'round': iteration, 'step': step, 'train_loss': float(reduced),
                     'task_count': len(batch), 'grad_norm': norm,
                     'm_step_seconds': time.monotonic() - started, **breakdown}
            with (directory / 'train-curve.jsonl').open('a') as out:
                out.write(json.dumps(point) + '\n')
            log(json.dumps(point))
    optimizer.zero_grad(set_to_none=True)
    return step


def assess(model, tasks, config, directory, seed, *, model_router=None, fixed_router=None):
    local = tasks[rank()::world()]
    routed_at = time.monotonic()
    if model_router is not None:
        local = route_evaluation(model, local, *model_router, config['parallel'])
    routing_seconds = time.monotonic() - routed_at
    output = directory/f'episodes-rank-{rank():03d}.jsonl'
    if fixed_router is not None:
        retriever, entries, version = fixed_router
        local = retriever.assign_references(local, entries, version)
        local = complete_slots(model, local, config, seed, output, rollout_rows,
                               config['fixed_reference']['slot_retries'])
        failures = sum(bool(t.metadata.get('resource_failure')) for t in local)
        if sum(gather(failures)):
            raise RuntimeError(f'Incomplete fixed-reference evaluation: {directory}')
    else:
        local = rollout_rows(model, local, config, seed, output)
    # Small validation/test splits. Exchanging only counters and task IDs
    # avoids moving full documents and trajectories between GPUs.
    counts = defaultdict(lambda: [0, 0])
    for task in local:
        counts[task.data_source][0] += 1
        counts[task.data_source][1] += int(task.verified)
    merged = defaultdict(lambda: [0, 0])
    for part in gather(dict(counts)):
        for source, (n, success) in part.items():
            merged[source][0] += n
            merged[source][1] += success
    metrics = {key: {'count': n, 'em': success/n} for key, (n, success) in sorted(merged.items())}
    size = sum(n for n, _ in merged.values())
    metrics['macro_em'] = sum(row['em'] for row in metrics.values()) / len(metrics)
    metrics['all'] = {'count': size, 'em': sum(s for _, s in merged.values())/size}
    if model_router is not None:
        diagnostics = gather((sum(t.reference is not None for t in local),
                              sum(t.metadata['load_probability'] for t in local),
                              sum(t.metadata.get('generated_tokens', 0) for t in local),
                              sum(len(ids) for t in local for ids in
                                  (t.metadata.get('skill') or {}).get('token_ids', {}).values()), routing_seconds))
        metrics['routing'] = {'loaded': sum(v[0] for v in diagnostics),
                              'load_rate': sum(v[0] for v in diagnostics)/size,
                              'mean_load_probability': sum(v[1] for v in diagnostics)/size,
                              'execution_tokens': sum(v[2] for v in diagnostics),
                              'skill_tokens_with_eos': sum(v[3] for v in diagnostics),
                              'seconds_max_rank': max(v[4] for v in diagnostics)}
    if rank() == 0:
        write_json(directory / 'metrics.json', metrics)
    return metrics


def same_reference(a, b):
    first, second = a.reference, b.reference
    if first is None or second is None:
        return first is second
    return (first.id, first.version) == (second.id, second.version)


def bank_update(model, retriever, entries, version, recent, train_by_id, probes, config, step, directory):
    opts = config['online']
    parallel = config['parallel']
    rng = random.Random(f"{config.get('seed', 0)}:update:{step}")
    original = {e.id: e for e in entries}
    ordered = [row for batch in reversed(recent) for row in batch]
    recent = {row['task_id']: row for row in reversed(ordered)}
    # Prioritize frequent weak entries, counting only observations of the
    # version that is still active. An add candidate may start from any task.
    weaknesses = Counter(row['reference'] for row in recent.values() if row['successes'] == 0
                         and row['reference'] in original
                         and original[row['reference']].version == row['reference_version'])
    repair = min(weaknesses, key=lambda key: (-weaknesses[key], key)) if weaknesses else None
    events = []
    for operation in ('add', 'revise'):
        if operation == 'add' and len(entries) >= opts['bank_capacity']:
            continue
        if operation == 'revise' and repair is None:
            continue
        pool = list(recent.values())
        if operation == 'revise':
            pool = [r for r in pool if r['reference'] == repair and r['reference_version'] == original[repair].version]
        rng.shuffle(pool)
        if operation == 'add':
            pool.sort(key=lambda row: (row['reference'] is not None, row['successes']))
        else:
            pool.sort(key=lambda row: row['successes'])
        if not pool:
            continue
        anchors = [train_by_id[pool[i % len(pool)]['task_id']] for i in range(opts['candidate_count'])]
        prompts = retriever.assign(anchors, entries, version, cache=False)
        if operation == 'revise':
            prompts = [replace(task, reference=original[repair]) for task in prompts]
        indices = list(range(rank(), len(prompts), world()))
        local = sample_priors(model, [prompts[i] for i in indices],
                              [random.Random(f"{config.get('seed', 0)}:{step}:{operation}:{i}") for i in indices],
                              parallel['generation_batch_size'], parallel['max_padded_tokens']) if indices else []
        generated = sorted((i, value) for part in gather([(i, z.to_dict()) for i, z in zip(indices, local)])
                           for i, value in part)
        old_contexts = retriever.assign(probes, entries, version)
        if operation == 'add':
            next_id = f'online-{version+1:06d}'
            while next_id in {item.id for item in entries}:
                next_id += '-new'
        else:
            next_id = repair
        previous = original[repair] if operation == 'revise' else None
        for i, raw in generated:
            skill = Skill.from_dict(raw)
            candidate = BankEntry(next_id, previous.version + 1 if previous else 1, skill)
            others = [entry for entry in entries if entry.id != next_id]
            event = {'operation': operation, 'entry': candidate.to_dict(), 'anchor': anchors[i].task_id,
                     'accepted': False}
            events.append(event)
            if not skill.fields['steps'].strip() or (previous and skill.text() == previous.skill.text()):
                event['reason'] = 'empty_or_unchanged'
                continue
            if others:
                similarities = retriever.skill_vectors(others) @ retriever.skill_vectors([candidate])[0]
                if any(entry.skill.text() == skill.text() for entry in others) or float(similarities.max()) >= opts['near_duplicate_threshold']:
                    event['reason'] = 'duplicate'
                    continue
            proposed = others + [candidate]
            new_contexts = retriever.assign(probes, proposed, version + 1)
            affected = [(a, b) for a, b in zip(old_contexts, new_contexts)
                        if b.reference == candidate and not same_reference(a, b)]
            if len(affected) < opts['probe_count']:
                event.update(reason='insufficient_probe_coverage', affected=len(affected))
                continue
            chosen = rng.sample(affected, opts['probe_count'])
            old_rows, new_rows = map(list, zip(*chosen))
            folder = directory / f'{operation}-{i}'
            # Both arms use the same task IDs and decoding seed. Each arm
            # executes its full retrieved-reference -> prior -> answer path.
            trial_seed = f"{config.get('seed', 0)}:probe:{step}:{operation}"
            baseline = assess(model, old_rows, config, folder/'before', trial_seed)
            trial = assess(model, new_rows, config, folder/'after', trial_seed)
            gain = trial['all']['em'] - baseline['all']['em']
            event.update(before=baseline['all'], after=trial['all'], gain=gain,
                         accepted=gain + 1e-12 >= opts['probe_min_gain'])
            if event['accepted']:
                entries, version = proposed, version + 1
                break
    if rank() == 0:
        write_json(directory / 'decisions.json', events)
    return entries, version


def bank_state(entries, version):
    return {'version': version, 'entries': [entry.to_dict() for entry in entries]}


def save_round(model, optimizer, directory, resume_required):
    save_model(model, directory / 'theta')
    if resume_required:
        torch.save({'optimizer': optimizer.state_dict(), 'cpu_rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state() if model.device.type == 'cuda' else None},
                   directory / f'optimizer-rank-{rank():03d}.pt')
    barrier()


def calibration_cohort(training, config):
    opts, seed = config['paired'], config.get('seed', 0)
    total = opts['fit_questions'] + opts['confirm_tasks']
    # Keep at least one fresh task available for the subsequent online batches.
    if len(training) <= total or total > config['online']['collect_tasks']:
        raise ValueError('Calibration needs distinct training questions and must fit in the first online batch')
    fit = balanced(training, opts['fit_questions'], f'{seed}:calibration:fit', total=True)
    fit_ids = {task.task_id for task in fit}
    remainder = [task for task in training if task.task_id not in fit_ids]
    confirm = balanced(remainder, opts['confirm_tasks'], f'{seed}:calibration:confirm', total=True)
    cohort = fit + confirm
    cohort_ids = {task.task_id for task in cohort}
    return cohort, fit_ids, [task for task in remainder if task.task_id not in cohort_ids]


def run(config, files, root, device, import_collection_from=None, calibrate_only=False):
    training, probes, validation, test = split_inputs(*(read_tasks(path) for path in files), config)
    model_routing = config.get('model_routing')
    fixed_reference = config.get('fixed_reference')
    aligned_schema = bool(fixed_reference and fixed_reference.get('skillrl_schema'))
    frozen_bank = model_routing or fixed_reference
    train_by_id = {} if frozen_bank else {t.task_id: t for t in training}
    opts, seed = config['online'], config.get('seed', 0)
    identity = {'config': fingerprint(config), 'world': world(), 'torch': str(torch.__version__),
                'files': {str(p): sha(p) for p in files},
                'code': {name: sha(Path(__file__).with_name(name)) for name in
                         ('online_training.py', 'online_bank.py', 'online_accel.py', 'online_resume.py', 'batching.py', 'model.py', 'fsdp_training.py')},
                'seed_bank': sha(Path(opts['seed_bank'])) if opts['seed_bank'] else None}
    shared = config.get('shared_retrieval')
    plan = None
    if shared:
        plan_path = Path(shared['plan'])
        plan = load_plan(plan_path)
        input_hashes = dict(zip(DATA_NAMES, identity['files'].values(), strict=True))
        if (plan['settings'] != matching_settings(config) or plan['inputs'] != input_hashes
                or plan['seed_bank_sha256'] != identity['seed_bank']
                or (plan['version'] == 2) != aligned_schema):
            raise ValueError('The shared plan must match the training schedule, datasets and fixed SkillBank')
        identity['shared_references'] = sha(plan_path)
        identity['code']['shared_retrieval.py'] = sha(Path(__file__).with_name('shared_retrieval.py'))
    paired = config.get('paired')
    task_pairs = paired and paired.get('collection') == 'per_task'
    calibration, calibrated_rows = None, None
    if paired:
        for name in ('online_calibration.py', 'online_routing.py', 'online_review.py'):
            identity['code'][name] = sha(Path(__file__).with_name(name))
    if task_pairs:
        identity['code']['online_task_pairs.py'] = sha(Path(__file__).with_name('online_task_pairs.py'))
    elif paired:
        cohort, fit_ids, fresh_training = calibration_cohort(training, config)
        calibration_dir = root/'calibration'
        calibrated = calibration_dir/'complete.json'
        if not calibrated.exists() and calibrate_only:
            encoder = Retriever(E5(opts['bank_encoder']), opts['retrieval_threshold'], gate={'enabled': False})
            inference = options_for_model(config, device=device, dtype=config['model']['dtype'])
            calibrate(inference, cohort, fit_ids, encoder, seed_entries(opts['seed_bank']), config,
                      calibration_dir, identity, rollout_rows, sha)
        if not calibrated.exists():
            raise ValueError('Run the independent paired calibration before starting training')
        calibration = json.loads(calibrated.read_text())
        if calibration['identity'] != identity:
            raise ValueError('Calibration and online run use different code, configuration or datasets')
        if calibrate_only:
            return
        if set(calibration['routes']) != {t.task_id for t in cohort}:
            raise ValueError('Calibration coverage differs from the expected first-round cohort')
        saved = calibration['ranks'][rank()]
        selected_file = calibration_dir / f'selected-rank-{rank():03d}.jsonl'
        if saved['file'] != selected_file.name or sha(selected_file) != saved['sha256']:
            raise ValueError('Calibration rollout journal changed')
        calibrated_rows = read_collection(selected_file)
        if len(calibrated_rows) != len(cohort[rank()::world()]) * opts['rollouts_per_task']:
            raise ValueError('Calibration journal is incomplete')
        identity['calibration'] = sha(calibrated)
    if frozen_bank:
        identity['code']['online_model_router.py'] = sha(Path(__file__).with_name('online_model_router.py'))
        fixed_bank = bank_state(seed_entries(opts['seed_bank'], skillrl_schema=aligned_schema), 0)
        if fixed_reference and not fixed_bank['entries']:
            raise ValueError('Fixed-reference runs need a nonempty seed SkillBank')
        identity['fixed_bank'] = fingerprint(fixed_bank)
    if fixed_reference:
        identity['code']['online_task_pairs.py'] = sha(Path(__file__).with_name('online_task_pairs.py'))
    train_root = root / 'train'
    latest = train_root / 'latest.json'
    if import_collection_from:
        identity['import_collection_from'] = str(import_collection_from.resolve())
        if rank() == 0:
            imported = import_first_collection(import_collection_from, root, config, identity)
            log(f"[IMPORT] Saved draws by rank: {imported['counts_per_rank']}; endpoint {imported['to_url']}")
    barrier()
    if rank() == 0:
        marker = root / 'identity.json'
        if marker.is_file() and json.loads(marker.read_text()) != identity:
            raise ValueError('Online run code, configuration or data changed. Use a new output directory.')
        write_json(marker, identity)
        write_json(root / 'config.json', config)
        splits = [('validation', validation), ('test', test)]
        if frozen_bank:
            write_json(root/'skillbank.json', fixed_bank)
            log(f"[BANK] fixed entries={len(fixed_bank['entries'])} sha256={identity['fixed_bank']}")
        else:
            splits.append(('bank-probes', probes))
        for name, rows in splits:
            write_tasks(root / 'inputs' / f'{name}.jsonl', rows)
        print(f'[INPUT] {len(training)} train, {len(validation)} validation, {len(test)} test', flush=True)
    barrier()
    state = json.loads(latest.read_text()) if latest.exists() else {}
    start, step = state.get('round', 0), state.get('step', 0)
    best = state.get('best')
    recent = state.get('recent', [])
    refreshed_at = state.get('refreshed_at', 0)
    bank = state.get('bank') or (fixed_bank if frozen_bank else bank_state(seed_entries(opts['seed_bank']), 0))
    if frozen_bank and bank != fixed_bank:
        raise ValueError('Checkpoint SkillBank differs from the fixed snapshot')
    version = bank['version']
    entries = [BankEntry.from_dict(e) for e in bank['entries']]
    if len(entries) > opts['bank_capacity']:
        raise ValueError('Initial bank exceeds bank capacity')
    gate = calibration['gate'] if calibration else None
    if task_pairs:
        gate = state.get('routing_gate', {'enabled': False, 'score': -1., 'margin': 0.})
    retriever = (SharedReferenceRetriever(plan) if plan is not None else
                 Retriever(E5(opts['bank_encoder']), opts.get('retrieval_threshold'), gate=gate))
    baseline_path = train_root/'round-000'/'metrics.json'
    baseline = json.loads(baseline_path.read_text()) if fixed_reference and baseline_path.exists() else None
    if fixed_reference and start and baseline is None:
        raise ValueError('Resuming a fixed-reference run requires its original round 0 validation')
    if start < opts['batches']:
        if rank() == 0:
            train_root.mkdir(parents=True, exist_ok=True)
            for directory in train_root.glob('round-*'):
                if not directory.is_dir() or not directory.name[6:].isdigit():
                    continue
                number = int(directory.name[6:])
                if number == start+1:
                    # These draws used the last durable model and bank. Later
                    # batches used updates that were not checkpointed.
                    for child in directory.iterdir():
                        if child.name == 'bank-before.json' or (task_pairs and child.name == 'paired-collection') or (
                            child.name.startswith('collection-rank-') and child.suffix == '.jsonl'
                        ):
                            continue
                        if child.is_dir():
                            shutil.rmtree(child)
                        else:
                            child.unlink()
                elif number > start+1:
                    shutil.rmtree(directory)
        barrier()
        checkpoint = train_root / state['round_dir'] / 'theta' if start else None
        torch.manual_seed(seed)
        model = wrap_model(options_for_model(config, device='cpu', dtype='float32', checkpoint=checkpoint),
                           device, config['model'].get('gradient_checkpointing', True))
        optimizer = make_optimizer(model, config['learning_rate'])
        if start:
            saved = torch.load(checkpoint.parent / f'optimizer-rank-{rank():03d}.pt', map_location='cpu', weights_only=True)
            optimizer.load_state_dict(saved['optimizer'])
            torch.set_rng_state(saved['cpu_rng'])
            if device.type == 'cuda':
                torch.cuda.set_rng_state(saved['cuda_rng'])
            del saved
        inference = options_for_model(config, device=device, dtype=config['model']['dtype'], checkpoint=checkpoint)
        if fixed_reference and baseline is None:
            log('[ROUND 0] Evaluating initial weights before training')
            validation_metrics = assess(inference, validation, config, baseline_path.parent/'validation',
                                        f'{seed}:validation', fixed_router=(retriever, entries, version))
            baseline = {'round': 0, 'step': 0, 'validation': validation_metrics,
                        'fixed_bank': identity['fixed_bank']}
            if rank() == 0:
                write_json(baseline_path, baseline)
                log(json.dumps(baseline))
            barrier()
        for batch in range(start + 1, opts['batches'] + 1):
            directory = train_root / f'round-{batch:03d}'
            if rank() == 0:
                directory.mkdir(exist_ok=True)
                before = directory / 'bank-before.json'
                if before.exists() and json.loads(before.read_text()) != bank_state(entries, version):
                    raise ValueError('Saved collection used a different bank snapshot')
                write_json(before, bank_state(entries, version))
            barrier()
            if calibration and batch == 1:
                if version != 0:
                    raise ValueError('Calibration rollouts were collected using the initial bank')
                remaining = opts['collect_tasks'] - len(cohort)
                raw = cohort + (balanced(fresh_training, remaining, f'{seed}:training:{batch}', total=True)
                                if remaining else [])
                by_id = {entry.id: entry for entry in entries}
                local_cohort = [attach(t, by_id.get(calibration['routes'][t.task_id]), version)
                                for t in cohort[rank()::world()]]
                local_tasks = local_cohort + retriever.assign(raw[rank()::world()][len(local_cohort):],
                                                              entries, version, cache=False)
            else:
                raw = balanced(fresh_training if calibration else training, opts['collect_tasks'],
                               f'{seed}:training:{batch}', total=True)
            phase_seconds = {}
            phase_start = time.monotonic()
            imported_dir = None
            if batch == 1 and import_collection_from:
                imported_dir = root/'imported-collection'
                manifest = json.loads((imported_dir/'manifest.json').read_text())
                if manifest['bank'] != bank_state(entries, version):
                    raise ValueError('Imported draws used a different initial bank snapshot')
            if task_pairs:
                selected, stats = collect_task_pairs(inference, raw[rank()::world()], retriever, entries, version,
                                                      config, batch, directory, rollout_rows)
                if selected:
                    validate_training_tasks(list(selected.values()))
                if model_routing:
                    by_id = {entry.id: entry for entry in entries}
                    retrieved = {row['task_id']: by_id.get(row['entry']) for row in stats}
                    selected = {tid: replace(task, reference=retrieved[tid]) for tid, task in selected.items()}
            else:
                if not (calibration and batch == 1):
                    route_inputs = retriever.assign_references if fixed_reference else retriever.assign
                    local_tasks = route_inputs(raw[rank()::world()], entries, version, cache=False)
                selected, stats = collect(inference, local_tasks, config, batch, directory, imported_dir,
                                          calibrated_rows if batch == 1 else None)
            phase_seconds['collection'] = time.monotonic() - phase_start
            phase_start = time.monotonic()
            posterior, local_ess = infer_posterior(inference, selected, config, batch, directory, phase_seconds)
            phase_seconds['e_step'] = time.monotonic() - phase_start
            parts = gather((stats, list(selected), local_ess))
            batch_stats = [row for part, _, _ in parts for row in part]
            ids = sorted(tid for _, keys, _ in parts for tid in keys)
            if task_pairs and not any(row['selected_arm'] is not None for row in batch_stats):
                raise RuntimeError('All questions have unfinished rollout slots; inspect paired-collection before resuming')
            if fixed_reference and all(row['failures'] for row in batch_stats):
                raise RuntimeError('All questions have unfinished rollout slots; inspect collection logs before resuming')
            if not frozen_bank:
                recent = (recent + [batch_stats])[-opts['recent_batches']:]
            step_before_update = step
            if ids:
                phase_start = time.monotonic()
                inference.model.to('cpu')
                step = update_model(model, optimizer, selected, posterior, ids, config, batch, step, directory)
                phase_seconds['m_step'] = time.monotonic() - phase_start
                phase_start = time.monotonic()
                sync_inference(model, inference, device)
                phase_seconds['sync_inference'] = time.monotonic() - phase_start
            result = {'round': batch, 'step': step, 'selected': len(ids), 'tasks': len(raw),
                      'rollouts': sum(r['draws'] for r in batch_stats),
                      'successful_rollouts': sum(r['successes'] for r in batch_stats),
                      'resource_failures': sum(r['failures'] for r in batch_stats),
                      'retrieval_hits': sum(r['reference'] is not None for r in batch_stats),
                      'mean_ess_ratio': sum(ess for _, _, ess in parts) / len(ids) if ids else None}
            if task_pairs:
                result['paired_collection'] = pair_metrics(batch_stats)
                result['selected_arm_successful_rollouts'] = result['successful_rollouts']
                result['successful_rollouts'] = (result['paired_collection']['empty_successes']
                                                 + result['paired_collection']['top1_successes'])
                if not model_routing:
                    routing = evaluation_gate(batch_stats, config, batch)
                    retriever.gate = routing['rule']
                    if rank() == 0:
                        write_json(directory/'routing.json', routing)
            if frozen_bank:
                result['fixed_bank'] = identity['fixed_bank']
            elif paired:
                phase_start = time.monotonic()
                entries, version, summary = review_bank(inference, retriever, entries, version, recent,
                                                        train_by_id, probes, config, batch, directory/'bank-update',
                                                        rollout_rows)
                result['bank_review'] = summary
                if calibration and batch == 1:
                    result['calibration_reused_draws'] = sum(item['draws'] for item in calibration['ranks'])
                phase_seconds['bank_update'] = time.monotonic() - phase_start
            elif step - refreshed_at >= opts['bank_update_every_steps']:
                phase_start = time.monotonic()
                entries, version = bank_update(inference, retriever, entries, version, recent, train_by_id,
                                               probes, config, step, directory/'bank-update')
                refreshed_at = step
                phase_seconds['bank_update'] = time.monotonic() - phase_start
            bank = bank_state(entries, version)
            result.update(bank_size=len(entries), bank_version=version)
            if rank() == 0:
                write_json(directory / 'bank.json', bank)
            improved = False
            update_interval = opts.get('validate_every_updates') if shared else None
            validation_due = (step // update_interval > step_before_update // update_interval
                              if update_interval else batch % opts['validate_every_batches'] == 0)
            if batch == opts['batches'] or validation_due:
                phase_start = time.monotonic()
                if fixed_reference:
                    scores = assess(inference, validation, config, directory/'validation', f'{seed}:validation',
                                    fixed_router=(retriever, entries, version))
                    result['validation_delta_from_round0'] = scores['macro_em'] - baseline['validation']['macro_em']
                elif model_routing:
                    scores = assess(inference, validation, config, directory/'validation', f'{seed}:validation',
                                    model_router=(retriever, entries, version))
                else:
                    scores = assess(inference, retriever.assign(validation, entries, version), config,
                                    directory/'validation', f'{seed}:validation')
                result['validation'] = scores
                phase_seconds['validation'] = time.monotonic() - phase_start
                improved = best is None or scores['macro_em'] > best['validation_macro_em']
                if improved:
                    best = {'round': batch, 'round_dir': directory.name, 'validation_macro_em': scores['macro_em']}
            commit = batch == opts['batches'] or batch % opts['checkpoint_every_batches'] == 0
            if improved or commit:
                phase_start = time.monotonic()
                save_round(model, optimizer, directory, commit)
                phase_seconds['checkpoint'] = time.monotonic() - phase_start
            times = gather(phase_seconds)
            result['seconds_by_phase_max_rank'] = {
                phase: max(row.get(phase, 0.) for row in times)
                for phase in sorted({phase for row in times for phase in row})
            }
            if rank() == 0:
                write_json(directory/'progress.json', result)
                if 'validation' in result:
                    write_json(directory/'metrics.json', result)
                if commit:
                    write_json(latest, {'round': batch, 'round_dir': directory.name, 'step': step,
                                        'bank': bank, 'best': best, 'recent': recent, 'refreshed_at': refreshed_at,
                                        **({'routing_gate': retriever.gate} if task_pairs and not model_routing else {})})
                    if best:
                        write_json(train_root/'best.json', best)
                log(json.dumps(result))
            barrier()
        if step == 0 and rank() == 0:
            log('No successful training trajectories; test evaluates the initial model.')
        del optimizer, model, inference
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    if not best:
        raise RuntimeError('Expected a validated checkpoint')
    if rank() == 0:
        write_json(train_root/'best.json', best)
    barrier()
    picked = train_root / best['round_dir']
    state = json.loads((picked/'bank.json').read_text())
    if frozen_bank and state != fixed_bank:
        raise ValueError('Selected checkpoint SkillBank differs from the fixed snapshot')
    if task_pairs and not model_routing:
        retriever.gate = json.loads((picked/'routing.json').read_text())['rule']
    evaluation = root/'evaluation'
    if (evaluation/'complete.json').exists():
        log(f'Final test already complete: {evaluation}')
        return
    model = options_for_model(config, device=device, dtype=config['model']['dtype'], checkpoint=picked/'theta')
    test_entries = [BankEntry.from_dict(e) for e in state['entries']]
    if fixed_reference:
        metrics = assess(model, test, config, evaluation, f'{seed}:test',
                         fixed_router=(retriever, test_entries, state['version']))
    elif model_routing:
        metrics = assess(model, test, config, evaluation, f'{seed}:test',
                         model_router=(retriever, test_entries, state['version']))
    else:
        test = retriever.assign(test, test_entries, state['version'])
        metrics = assess(model, test, config, evaluation, f'{seed}:test')
    if rank() == 0:
        report = {'checkpoint': best, 'bank_version': state['version'], 'metrics': metrics}
        if fixed_reference:
            initial_em = baseline['validation']['macro_em']
            report.update(round0_validation_macro_em=initial_em,
                          best_validation_delta_from_round0=best['validation_macro_em']-initial_em)
        write_json(evaluation/'complete.json', report)
        log(json.dumps(metrics))
    barrier()


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'train', 'validation', 'test', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--import-collection-from', type=Path)
    parser.add_argument('--calibrate-only', action='store_true')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    routing = config.get('model_routing')
    fixed = config.get('fixed_reference')
    proposal = 'stratified_prior' if routing else 'prior'
    if config['method'] != 'online_is_em' or config['is_em']['proposal'] != proposal or config['model'].get('lora_rank'):
        parser.error(f'Expected online_is_em with {proposal} proposal and no LoRA')
    if int(config['is_em']['samples']) < 1:
        parser.error('IS-EM sample count must be positive')
    online = config['online']
    shared = config.get('shared_retrieval')
    if shared and (not fixed or not shared.get('plan') or online.get('validate_every_updates', 0) < 1):
        parser.error('Shared retrieval requires the fixed-reference profile, a plan and a validation interval')
    if fixed and fixed.get('skillrl_schema') and not shared:
        parser.error('The SkillRL field schema requires the hierarchical Qwen3 reference plan')
    paired = config.get('paired')
    task_pairs = paired and paired.get('collection') == 'per_task'
    if fixed:
        retries = fixed.get('slot_retries')
        if (routing or paired or args.import_collection_from or online['rollouts_per_task'] != 8
                or type(retries) is not int or retries < 0 or config['parallel'].get('max_logit_rows', 0) < 1):
            parser.error('Fixed-reference runs need eight draws, slot retries and a positive logits budget')
    if routing:
        minimum = routing.get('min_candidates_per_route')
        if (not task_pairs or type(minimum) is not int or minimum < 1 or
                2*minimum > config['is_em']['samples'] or config['parallel'].get('max_logit_rows', 0) < 1):
            parser.error('Model routing needs task pairs, a positive logits budget and room for both branches')
    if args.calibrate_only and (not paired or task_pairs):
        parser.error('Independent calibration is available only for the paired profile')
    if paired and args.import_collection_from:
        parser.error('Paired runs use their own matched calibration rollouts')
    if paired and not routing:
        for key in ('fit_questions', 'confirm_tasks', 'candidate_budget', 'confirm_budget',
                    'screen_questions', 'confirm_questions', 'min_confirm_questions'):
            if type(paired.get(key)) is not int or paired[key] < 1:
                parser.error(f'Positive integer paired.{key} required')
        if (not 0 < paired['min_gain'] <= 1 or not 0 < paired['alpha'] < 1
                or paired['min_confirm_questions'] > paired['confirm_questions']
                or paired['confirm_budget'] > paired['candidate_budget']):
            parser.error('Invalid paired confirmation criteria or budget')
    if task_pairs and (online['rollouts_per_task'] != 4
                       or type(paired.get('slot_retries', 2)) is not int or paired.get('slot_retries', 2) < 0):
        parser.error('Per-task paired collection requires four draws per arm and nonnegative slot retries')
    online_counts = ('batches', 'collect_tasks', 'rollouts_per_task', 'checkpoint_every_batches',
                     'validate_every_batches', 'bank_capacity', 'probe_pool_per_source')
    if not (routing or fixed):
        online_counts += ('bank_update_every_steps', 'candidate_count', 'recent_batches', 'probe_count')
    for key in online_counts:
        if online[key] < 1:
            parser.error(f'Positive online.{key} required')
    if not (routing or fixed) and not 0 < online['probe_min_gain'] <= 1:
        parser.error('Positive bank promotion gain required')
    thresholds = () if fixed else ('retrieval_threshold',) if routing else ('retrieval_threshold', 'near_duplicate_threshold')
    for key in thresholds:
        if not -1 <= online[key] <= 1:
            parser.error(f'online.{key} must be a valid cosine threshold')
    if min(config['validation_per_source'], config['test_per_source'],
           *(config['parallel'][k] for k in ('global_batch_tasks', 'sequence_batch_size',
               'max_padded_tokens', 'generation_batch_size', 'rollout_batch_size', 'max_grad_norm',
               'retrieval_workers', 'e_step_task_batch'))) < 1:
        parser.error('Positive batch and evaluation limits required')
    cuda = config['model']['device'] == 'cuda'
    device = torch.device('cuda', int(os.environ['LOCAL_RANK'])) if cuda else torch.device('cpu')
    training_ranks = config['parallel'].get('training_ranks', 4)
    if training_ranks not in (4, 6):
        parser.error('Expected a four-rank or six-rank profile')
    if cuda:
        if (int(os.environ['WORLD_SIZE']) != training_ranks or config['model']['dtype'] != 'bfloat16'
                or config['model']['attn_implementation'] != 'flash_attention_2'):
            parser.error(f'Expected {training_ranks} ranks with BF16 FlashAttention 2')
        torch.cuda.set_device(device)
    dist.init_process_group('nccl' if cuda else 'gloo', timeout=timedelta(hours=12))
    try:
        with output_lock(args.output):
            run(config, (args.train, args.validation, args.test), args.output, device,
                args.import_collection_from, args.calibrate_only)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
