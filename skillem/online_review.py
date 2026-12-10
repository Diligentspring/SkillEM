"""Screen and confirm additions and revisions within one per-round budget."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import random

from .batching import sample_priors
from .distributed import gather, log, rank, world
from .online_bank import BankEntry, attach
from .online_calibration import paired_trials
from .online_routing import paired_effect, supports_change
from .schema import Skill, write_json


def proposals(recent, train_by_id, entries, retriever, budget, rng, *, can_add):
    active = {entry.id: entry for entry in entries}
    observations = {row['task_id']: row for batch in recent for row in batch
                    if row['task_id'] in train_by_id}
    usable = [row for row in observations.values() if row['failures'] == 0]
    misses = [row for row in usable if row['successes'] == 0
              and ('selected_arm' in row or row['reference'] is None)] if can_add else []
    failed_groups, exposure = defaultdict(list), defaultdict(int)
    tasks = [train_by_id[row['task_id']] for row in misses]
    for row, task, (closest, _, _) in zip(misses, tasks, retriever.ranked(tasks, entries)):
        failed_groups['add', task.data_source, closest.id if closest else 'empty'].append(row)
    for row in usable:
        paired = 'selected_arm' in row
        entry = active.get(row['entry'] if paired else row['reference'])
        matched_version = row['entry_version'] if paired else row['reference_version']
        if entry is None or entry.version != matched_version:
            continue
        key = ('revise', entry.id, '')
        exposure[key] += 1
        weak = (row['after'] == 0 or row['after'] < row['before']) if paired else row['successes'] == 0
        if weak:
            failed_groups[key].append(row)

    queue = []
    for key, rows in sorted(failed_groups.items()):
        operation, name, _ = key
        if operation == 'revise' and exposure[key] < 2:
            continue
        previous = active[name] if operation == 'revise' else None
        rate = (len(rows) + 1) / (exposure.get(key, len(rows)) + 2)
        # One anchor per failure group before offering a second perspective.
        for index, row in enumerate(rng.sample(rows, min(2, len(rows)))):
            queue.append((index, -min(len(rows), 8)*rate, operation, row['task_id'], previous))
    return [(operation, train_by_id[anchor], previous) for _, _, operation, anchor, previous
            in sorted(queue)[:budget]]


def review_bank(model, retriever, entries, version, recent, train_by_id, probes,
                config, batch, directory, rollout_rows):
    opts, parallel = config['paired'], config['parallel']
    seed = f"{config.get('seed', 0)}:bank-review:{batch}"
    rng = random.Random(seed)
    screen_pool, confirm_pool = probes[::2], probes[1::2]
    capacity = config['online']['bank_capacity']
    planned = proposals(recent, train_by_id, entries, retriever, opts['candidate_budget'], rng,
                        can_add=len(entries) < capacity)
    prompts = [attach(anchor, previous, version) for _, anchor, previous in planned]
    indices = list(range(rank(), len(prompts), world()))
    local = sample_priors(model, [prompts[i] for i in indices],
                          [random.Random(f'{seed}:{i}:skill') for i in indices],
                          parallel['generation_batch_size'], parallel['max_padded_tokens']) if indices else []
    generated = sorted((i, raw) for part in gather([(i, skill.to_dict()) for i, skill in zip(indices, local)])
                       for i, raw in part)
    events, finalists = [], []
    for i, raw in generated:
        operation, anchor, previous = planned[i]
        identifier = previous.id if previous else f'paired-{batch:06d}-{i:02d}'
        candidate = BankEntry(identifier, previous.version+1 if previous else 1, Skill.from_dict(raw))
        event = {'operation': operation, 'anchor': anchor.task_id, 'entry': candidate.to_dict(), 'accepted': False}
        events.append(event)
        if (not candidate.skill.fields['steps'].strip()
                or not any(candidate.skill.fields[n].strip() for n in ('when_to_apply', 'preconditions'))):
            event['reason'] = 'incomplete_skill'
            continue
        if previous and previous.skill.text() == candidate.skill.text():
            event['reason'] = 'unchanged'
            continue
        others = [e for e in entries if e.id != identifier] + [entry for _, entry, _ in finalists]
        if others:
            similarities = retriever.skill_vectors(others) @ retriever.skill_vectors([candidate])[0]
            if any(e.skill.text() == candidate.skill.text() for e in others) or float(similarities.max()) >= config['online']['near_duplicate_threshold']:
                event['reason'] = 'duplicate'
                continue
        if len(screen_pool) < opts['screen_questions']:
            event['reason'] = 'insufficient_screen_probes'
            continue
        scores = (retriever.query_vectors(screen_pool) @ retriever.applicability_vectors([candidate])[0]).tolist()
        neighbors = sorted(zip(scores, screen_pool), key=lambda x: (-x[0], x[1].task_id))[:opts['screen_questions']*3]
        # Establish the candidate's routing floor from relevance, before observing probe rewards.
        floor = neighbors[-1][0]
        candidate = replace(candidate, routing_score=floor)
        event['entry'] = candidate.to_dict()
        tasks = [t for _, t in rng.sample(neighbors, opts['screen_questions'])]
        before = retriever.assign(tasks, entries, version)
        after = [attach(t, candidate, version+1) for t in tasks]
        rows, _ = paired_trials(model, before, after, config, 1, f'{seed}:{i}:screen',
                                 directory/f'candidate-{i:02d}'/'screen', rollout_rows)
        effect = paired_effect(rows)
        event['screen'] = effect
        if effect['em_gain'] > 0 and not effect['resource_failures']:
            event['reason'] = 'confirmation_budget'
            finalists.append((i, candidate, event))
        else:
            event['reason'] = 'screen_no_gain'

    confirmations, accepted_revisions = 0, set()
    bank = list(entries)
    ranked = sorted(finalists, key=lambda item: (-item[2]['screen']['em_gain'], item[0]))
    for i, candidate, event in ranked:
        is_revision = event['operation'] == 'revise'
        if is_revision and candidate.id in accepted_revisions:
            event['reason'] = 'already_revised'
            continue
        if not is_revision and len(bank) >= capacity:
            event['reason'] = 'bank_capacity'
            continue
        if confirmations >= opts['confirm_budget']:
            break
        proposed = [entry for entry in bank if entry.id != candidate.id] + [candidate]
        before = retriever.assign(confirm_pool, bank, version)
        after = retriever.assign(confirm_pool, proposed, version+1)
        affected = [(a, b) for a, b in zip(before, after) if a.reference != b.reference]
        if len(affected) < opts['min_confirm_questions'] or not any(b.reference == candidate for _, b in affected):
            event.update(reason='insufficient_routed_probes', affected=len(affected))
            continue
        confirmations += 1
        limit = min(len(affected), opts['confirm_questions'])
        candidate_routes = [(a, b) for a, b in affected if b.reference == candidate]
        sample = [rng.choice(candidate_routes)]
        served = [(a, b) for a, b in affected if a.reference is not None and a.reference.id == candidate.id]
        if is_revision and served and sample[0] not in served and limit > 1:
            sample.append(rng.choice(served))
        sample.extend(rng.sample([pair for pair in affected if pair not in sample], limit-len(sample)))
        left, right = map(list, zip(*sample))
        rows, _ = paired_trials(model, left, right, config, config['online']['rollouts_per_task'],
                                 f'{seed}:{i}:confirm', directory/f'candidate-{i:02d}'/'confirm', rollout_rows)
        effect = paired_effect(rows)
        incumbent_ids = {a.task_id for a, _ in sample if a.reference is not None and a.reference.id == candidate.id}
        incumbent = paired_effect([row for row in rows if row['task_id'] in incumbent_ids])
        passed = (supports_change(effect, min_gain=opts['min_gain'], alpha=opts['alpha']/opts['confirm_budget'])
                  and incumbent['em_gain'] >= 0 and incumbent['pass_gain'] >= 0)
        event.update(confirmation=effect, accepted=passed,
                     reason='accepted' if passed else 'confirmation_no_reliable_gain')
        if is_revision:
            event['previously_served'] = incumbent
        if passed:
            bank = proposed
            if is_revision:
                accepted_revisions.add(candidate.id)

    accepted = sum(e['accepted'] for e in events)
    summary = {'attempted': len(events), 'confirmed': confirmations, 'accepted': accepted}
    if rank() == 0:
        write_json(directory/'decisions.json', {'round': batch, **summary, 'candidates': events})
        log(f'[BANK] round={batch} attempted={len(events)} confirmed={confirmations} accepted={accepted}')
    return bank, version + int(accepted > 0), summary
