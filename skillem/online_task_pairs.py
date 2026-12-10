"""Use two matched rollout groups to select one training example per question."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import random

from .distributed import log, rank
from .online_bank import attach
from .online_calibration import draw_slots
from .online_resume import read_collection, validate_collection
from .online_routing import select_gate
from .schema import write_json, write_tasks


def choose_arm(before, after, seed):
    if before != after:
        return 'top1' if after > before else 'empty'
    return random.Random(seed).choice(('empty', 'top1'))


def collect_arm(model, contexts, config, seed, path, rollout_rows):
    slots = draw_slots(contexts, config['online']['rollouts_per_task'])
    return complete_slots(model, slots, config, seed, path, rollout_rows, config['paired'].get('slot_retries', 2))


def complete_slots(model, slots, config, seed, path, rollout_rows, retries):
    partial = path.with_suffix('.partial.jsonl')
    saved = validate_collection(slots, read_collection(partial if partial.exists() else path))
    for attempt in range(retries + 1):
        remaining = {tid: row for tid, row in saved.items() if not row.metadata.get('resource_failure')}
        if len(remaining) == len(slots):
            return [remaining[t.task_id] for t in slots]
        if attempt:
            log(f'[ROLLOUT] {path.parent.name}/{path.stem} retry={attempt} pending={len(slots)-len(remaining)}')
        episodes = rollout_rows(model, slots, config, seed, path, remaining, record_retriever_failure=True)
        saved = validate_collection(slots, episodes)
    return episodes


def collect_task_pairs(model, tasks, retriever, bank, version, config, batch, directory, rollout_rows):
    seed = f"{config.get('seed', 0)}:batch:{batch}:pair"
    matches = retriever.ranked(tasks, bank, cache=False)
    left = [attach(t, None, version) for t in tasks]
    right = [attach(t, match[0], version) for t, match in zip(tasks, matches) if match[0] is not None]
    paths = directory/'paired-collection'
    grouped = {}
    for name, contexts in [('empty', left), ('top1', right)]:
        records = defaultdict(list)
        if contexts:
            rows = collect_arm(model, contexts, config, seed, paths/name/f'collection-rank-{rank():03d}.jsonl',
                               rollout_rows)
            for row in rows:
                records[row.metadata['original_task_id']].append(row)
        grouped[name] = records

    selected, stats = {}, []
    for task, (entry, score, margin) in zip(tasks, matches):
        tid = task.task_id
        empty, top = grouped['empty'][tid], grouped['top1'][tid]
        failures = sum(bool(row.metadata.get('resource_failure')) for row in empty + top)
        before, after = sum(row.verified for row in empty), sum(row.verified for row in top)
        arm = None if failures else (choose_arm(before, after, f'{seed}:{tid}:tie') if entry else 'empty')
        winners = [row for row in grouped[arm][tid] if row.verified] if arm else []
        if winners:
            chosen = random.Random(f'{seed}:{tid}:choose-y').choice(winners)
            selected[tid] = replace(chosen, task_id=tid, metadata={**chosen.metadata, 'paired_arm': arm})
        reference = entry if arm == 'top1' else None
        stats.append({'task_id': tid, 'source': task.data_source, 'selected_arm': arm,
                      'reference': reference.id if reference else None,
                      'reference_version': reference.version if reference else None,
                      'entry': entry.id if entry else None, 'entry_version': entry.version if entry else None,
                      'entry_has_own_rule': entry is not None and entry.routing_score is not None,
                      'score': score, 'margin': margin, 'before': before, 'after': after if entry else None,
                      'failures': failures, 'successes': len(winners), 'draws': len(empty)+len(top),
                      'draws_per_arm': len(empty)})
    write_tasks(directory/f'successes-rank-{rank():03d}.jsonl', list(selected.values()))
    write_json(paths/f'decisions-rank-{rank():03d}.json', stats)
    return selected, stats


def evaluation_gate(rows, config, batch):
    """Fit on training comparisons only, and confirm on disjoint training questions."""
    groups = defaultdict(list)
    for row in rows:
        if row['entry'] is not None and not row['entry_has_own_rule'] and not row['failures']:
            groups[row['source']].append({**row, 'draws': row['draws_per_arm']})
    fit, confirm = [], []
    for source, group in sorted(groups.items()):
        random.Random(f"{config.get('seed', 0)}:{batch}:gate:{source}").shuffle(group)
        fit.extend(group[::2])
        confirm.extend(group[1::2])
    opts = config['paired']
    return select_gate(fit, confirm, min_gain=opts['min_gain'], alpha=opts['alpha'])


def pair_metrics(rows):
    arms = Counter(row['selected_arm'] for row in rows)
    compared = [r for r in rows if r['after'] is not None and not r['failures']]
    return {'top1_chosen': arms['top1'], 'empty_chosen': arms['empty'], 'incomplete': arms[None],
            'top1_wins': sum(r['after'] > r['before'] for r in compared),
            'empty_wins': sum(r['before'] > r['after'] for r in compared),
            'ties': sum(r['before'] == r['after'] for r in compared),
            'empty_successes': sum(r['before'] for r in rows),
            'top1_successes': sum(r['after'] or 0 for r in rows)}
