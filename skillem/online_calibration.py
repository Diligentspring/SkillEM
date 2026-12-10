"""Run matched reference experiments and carry the chosen rollouts into round one."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import json

from .distributed import barrier, gather, log, rank, world
from .online_bank import attach
from .online_resume import read_collection, validate_collection
from .online_routing import paired_effect, select_gate
from .schema import write_json, write_tasks


def draw_slots(tasks, count):
    return [replace(task, task_id=f'{task.task_id}:draw-{i}', metadata={
                **task.metadata, 'original_task_id': task.task_id, 'draw': i})
            for task in tasks for i in range(count)]


def paired_trials(model, before, after, config, count, seed, directory, rollout_rows):
    if [t.task_id for t in before] != [t.task_id for t in after]:
        raise ValueError('Paired trial arms must have the same tasks in the same order')
    local = []
    for arm, tasks in [('before', before), ('after', after)]:
        slots = draw_slots(tasks[rank()::world()], count)
        output = directory / arm / f'trial-rank-{rank():03d}.jsonl'
        saved = output if output.exists() else output.with_suffix('.partial.jsonl')
        restored = validate_collection(slots, read_collection(saved))
        local.append(rollout_rows(model, slots, config, seed, output, restored))
    stats = defaultdict(lambda: {'before': 0, 'after': 0, 'failures': 0, 'draws': count})
    for arm, rows in zip(('before', 'after'), local):
        for row in rows:
            point = stats[row.metadata['original_task_id']]
            point[arm] += int(row.verified)
            point['failures'] += int(bool(row.metadata.get('resource_failure')))
    merged = {task_id: point for part in gather(dict(stats)) for task_id, point in part.items()}
    return [{'task_id': t.task_id, 'source': t.data_source, **merged[t.task_id]} for t in before], local


def calibrate(model, cohort, fit_ids, retriever, entries, config, directory, identity, rollout_rows, sha):
    marker, completed = directory/'identity.json', directory/'complete.json'
    if marker.exists() and json.loads(marker.read_text()) != identity:
        raise ValueError('Calibration code, configuration or datasets changed; use a new run directory')
    if completed.exists():
        log('[CALIBRATION] Already complete')
        return
    if rank() == 0:
        write_json(marker, identity)
    barrier()
    ranked = retriever.ranked(cohort, entries)
    before = [attach(t, None, 0) for t in cohort]
    after = [attach(t, entry, 0) for t, (entry, _, _) in zip(cohort, ranked)]
    effects, local = paired_trials(model, before, after, config, config['online']['rollouts_per_task'],
                                    f"{config.get('seed', 0)}:paired-calibration", directory, rollout_rows)
    for point, (entry, score, margin) in zip(effects, ranked):
        point.update(entry=entry.id if entry else None, score=score, margin=margin)
    fit = [p for p in effects if p['task_id'] in fit_ids]
    confirm = [p for p in effects if p['task_id'] not in fit_ids]
    opts = config['paired']
    report = select_gate(fit, confirm, min_gain=opts['min_gain'], alpha=opts['alpha'])
    retriever.gate = report['rule']
    routes = {task.task_id: entry.id if retriever.accepts(entry, score, margin) else None
              for task, (entry, score, margin) in zip(cohort, ranked)}
    by_source = {source: paired_effect([r for r in confirm if r['source'] == source],
                                       lambda r: routes[r['task_id']] is not None)
                 for source in sorted({r['source'] for r in confirm})}
    selected = []
    for arm, rows in zip(('before', 'after'), local):
        for row in rows:
            use_reference = routes[row.metadata['original_task_id']] is not None
            if use_reference == (arm == 'after'):
                selected.append(replace(row, metadata={**row.metadata, 'calibration_arm': arm,
                                                       'collection_retriever_url': config['environment']['url']}))
    selected_file = directory/f'selected-rank-{rank():03d}.jsonl'
    write_tasks(selected_file, selected)
    manifests = gather({'file': selected_file.name, 'sha256': sha(selected_file), 'draws': len(selected),
                        'verified': sum(r.verified for r in selected),
                        'successful_tasks': len({r.metadata['original_task_id'] for r in selected if r.verified})})
    if rank() == 0:
        write_json(directory/'report.json', {**report, 'fit_questions': len(fit), 'confirm_questions': len(confirm),
                                              'accepted_policy_by_source': by_source,
                                              'questions': effects, 'selected': manifests})
        write_json(completed, {'identity': identity, 'gate': report['rule'], 'routes': routes, 'ranks': manifests})
        log(f"[CALIBRATION] fit={len(fit)} confirmation={len(confirm)} confirmed={report['accepted']} "
            f"reuse_draws={sum(r['draws'] for r in manifests)} "
            f"reuse_successful_tasks={sum(r['successful_tasks'] for r in manifests)}")
    barrier()
