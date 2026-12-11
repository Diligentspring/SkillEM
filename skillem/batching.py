"""Padded sequence batches with the same latent support and task objective."""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

import torch

from .schema import FIELDS, Skill


@dataclass
class Sequence:
    prefix: list[int]
    target: tuple[int, ...]
    bounded: bool = False
    weight: float = 1.
    owner: int = 0
    field: str | None = None
    choice: tuple[int, int, float] | None = None
    component: int = 0

    @property
    def length(self):
        return len(self.prefix) + len(self.target)


def packs(items, size, tokens, length=lambda x: x.length, *, logit_rows=None):
    """Length bucket, with a padded-token budget; a long singleton is allowed."""
    if size < 1 or tokens < 1:
        raise ValueError('Positive batch size and token budget required')
    batch, longest = [], 0
    first, end, targets = 0, 0, 0
    for item in sorted(items, key=length):
        n = length(item)
        if logit_rows is not None:
            start = len(item.prefix) - 1
            stop = start + len(item.target)
            projected = (len(batch)+1) * min(targets + len(item.target), max(end, stop)-min(first, start))
        if batch and (len(batch) >= size or max(longest, n) * (len(batch) + 1) > tokens
                      or (logit_rows is not None and projected > logit_rows)):
            yield batch
            batch, longest = [], 0
        if logit_rows is not None:
            first, end = (min(first, start), max(end, stop)) if batch else (start, stop)
            targets = targets + len(item.target) if batch else len(item.target)
        batch.append(item)
        longest = max(longest, n)
    if batch:
        yield batch


def skill_sequences(model, task, skill):
    model._validate_skill(skill)
    previous = {}
    for name in getattr(model, 'skill_fields', FIELDS):
        yield Sequence(model._field_prompt(task.public(), name, previous, 'prior'),
                       tuple(skill.token_ids[name]), True, field=name)
        previous[name] = {'text': skill.fields[name], 'token_ids': list(skill.token_ids[name])}


def execution_sequences(model, task, skill):
    if not task.steps:
        raise ValueError('Observed trajectory required')
    for i, step in enumerate(task.steps):
        target = step.token_ids
        if target is None:
            target = model.tokenizer.encode(step.action, add_special_tokens=False) + [model.eos]
        elif model._decode(target) != step.action:
            raise ValueError('Trajectory text/token IDs do not match tokenizer')
        yield Sequence(model._action_prefix(task.public(), skill, task.steps[:i]), tuple(target))


def selective_logits(model):
    """Use the installed Qwen forward's public target-position logits API."""
    if not hasattr(model, '_batch_selective_logits'):
        import inspect
        base = getattr(model.model, 'module', model.model)
        if hasattr(base, 'get_base_model'):
            base = base.get_base_model()
        model._batch_selective_logits = (getattr(base.config, 'model_type', '') == 'qwen2'
                                        and 'logits_to_keep' in inspect.signature(base.forward).parameters)
    return model._batch_selective_logits


def score_batch(model, examples, *, choice_logprobs=False):
    """Right padding, only action/skill targets scored, forced EOS contributes zero."""
    if not examples:
        raise ValueError('Empty sequence batch')
    target_lengths = []
    for e in examples:
        model._check(e.prefix, len(e.target))
        if not e.target:
            raise ValueError('Empty target')
        target_lengths.append(model.skill_target_length(e.target, e.field) if e.bounded else len(e.target))
    width = max(e.length for e in examples)
    accelerated = getattr(model, 'accelerated_batches', False)
    if accelerated:
        ids = torch.tensor([e.prefix + list(e.target) + [model.eos] * (width-e.length)
                            for e in examples], device=model.device)
        lengths = torch.tensor([e.length for e in examples], device=model.device)
        mask = (torch.arange(width, device=model.device)[None, :] < lengths[:, None]).long()
    else:
        ids = torch.full((len(examples), width), model.eos, device=model.device, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, e in enumerate(examples):
            ids[row, :e.length] = torch.tensor(e.prefix + list(e.target), device=model.device)
            mask[row, :e.length] = 1
    model.model.train(torch.is_grad_enabled())
    keep = None
    extra = {}
    if selective_logits(model):
        # Project ONLY needed hidden-state positions through the huge vocabulary
        # head. Long observed tool contexts do not need vocabulary logits.
        positions = sorted({p for e, count in zip(examples, target_lengths)
                            for p in range(len(e.prefix)-1, len(e.prefix)-1+count)})
        keep = torch.tensor(positions or [0], device=model.device, dtype=torch.long)
        extra['logits_to_keep'] = keep
    logits = model.model(input_ids=ids, attention_mask=mask, use_cache=False, **extra).logits
    model.calls['scoring_forwards'] += 1
    choices = [(row, e) for row, e in enumerate(examples) if e.choice is not None]
    for row, _ in choices:
        target_lengths[row] = 0
    if choices:
        positions_by_token = {p: i for i, p in enumerate(positions)} if keep is not None else None
        rows = torch.tensor([i for i, _ in choices], device=logits.device)
        indices = [len(e.prefix)-1 for _, e in choices]
        if positions_by_token is not None:
            indices = [positions_by_token[i] for i in indices]
        indices = torch.tensor(indices, device=logits.device)
        labels = torch.tensor([e.choice[:2] for _, e in choices], device=logits.device)
        binary = logits[rows[:, None], indices[:, None], labels].float().log_softmax(-1)
    if choice_logprobs:
        if len(choices) != len(examples):
            raise ValueError('Choice log probabilities require only choice examples')
        return binary
    if accelerated:
        from .online_accel import score_targets
        scores = score_targets(model, examples, target_lengths, logits, positions if keep is not None else None)
    else:
        scores = score_serial_targets(model, examples, target_lengths, logits, keep)
    if choices:
        load = binary.new_tensor([e.choice[2] for _, e in choices])
        scores = scores.float().index_copy(0, rows, binary[:, 0]*(1-load) + binary[:, 1]*load)
    return scores


def score_serial_targets(model, examples, target_lengths, logits, keep):
    scores = []
    for row, (e, n) in enumerate(zip(examples, target_lengths)):
        # Do not compute float32 vocabulary probabilities for prompt/padding tokens.
        total = logits[row, 0, 0] * 0.
        for start in range(0, n, 128):
            stop = min(n, start + 128)
            if keep is None:
                selected_logits = logits[row, len(e.prefix)-1+start:len(e.prefix)-1+stop]
            else:
                positions = torch.arange(len(e.prefix)-1+start, len(e.prefix)-1+stop, device=model.device)
                selected_logits = logits[row, torch.searchsorted(keep, positions)]
            lp = model._normalized(selected_logits, e.bounded)
            target = torch.tensor(e.target[start:stop], device=model.device)
            total = total + lp.gather(-1, target[:, None]).sum()
        scores.append(total)
    return torch.stack(scores)


@torch.no_grad()
def sample_batch(model, prefixes, rngs, bounded=False, temperature=1., *, field=None):
    """Left-padded cached decoding with independent randomness per request."""
    if not prefixes or len(prefixes) != len(rngs) or temperature <= 0:
        raise ValueError('Invalid generation batch')
    limit = model.field_token_limit(field) if bounded else model.max_action_tokens
    for prefix in prefixes:
        model._check(prefix, limit + int(bounded))
    if getattr(model, 'accelerated_batches', False):
        from .online_accel import sample_on_device
        return sample_on_device(model, prefixes, rngs, bounded, temperature, limit, selective_logits(model))
    width = max(map(len, prefixes))
    ids = torch.full((len(prefixes), width), model.eos, device=model.device, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for row, prefix in enumerate(prefixes):
        ids[row, -len(prefix):] = torch.tensor(prefix, device=model.device)
        mask[row, -len(prefix):] = 1
    generators = [torch.Generator(device='cpu').manual_seed(r.randrange(2**63-1)) for r in rngs]
    results = [[] for _ in prefixes]
    past, active = None, [True] * len(prefixes)
    model.model.eval()
    for _ in range(limit):
        positions = mask.cumsum(-1) - 1
        positions.masked_fill_(mask == 0, 0)
        if past is not None:
            positions = positions[:, -1:]
        extra = {'logits_to_keep': 1} if selective_logits(model) else {}
        output = model.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                             past_key_values=past, use_cache=True, **extra)
        model.calls['generation_forwards'] += 1
        probabilities = model._normalized(output.logits[:, -1] / temperature, bounded).exp().cpu()
        tokens = []
        for row in range(len(prefixes)):
            token = int(torch.multinomial(probabilities[row], 1, generator=generators[row])) if active[row] else model.eos
            tokens.append(token)
            if active[row]:
                results[row].append(token)
                if token == model.eos:
                    active[row] = False
        if not any(active):
            break
        past = output.past_key_values
        ids = torch.tensor(tokens, device=model.device)[:, None]
        mask = torch.cat((mask, torch.ones((len(prefixes), 1), device=model.device, dtype=mask.dtype)), dim=1)
    if bounded:
        for result in results:
            if result[-1] != model.eos:
                result.append(model.eos)
    model.calls['generated_tokens'] += sum(map(len, results))
    return [tuple(result) for result in results]


@torch.no_grad()
def sample_priors(model, tasks, rngs, batch_size, token_budget):
    fields, tokens, previous = [{} for _ in tasks], [{} for _ in tasks], [{} for _ in tasks]
    for name in getattr(model, 'skill_fields', FIELDS):
        reserved = model.field_token_limit(name) + 1
        requests = [(i, model._field_prompt(t.public(), name, previous[i], 'prior')) for i, t in enumerate(tasks)]
        for batch in packs(requests, batch_size, token_budget, length=lambda v: len(v[1]) + reserved):
            ids = sample_batch(model, [r[1] for r in batch], [rngs[r[0]] for r in batch], bounded=True, field=name)
            for (i, _), target in zip(batch, ids):
                fields[i][name], tokens[i][name] = model._decode(target), target
                previous[i][name] = {'text': fields[i][name], 'token_ids': list(target)}
    return [Skill(f, t) for f, t in zip(fields, tokens)]


@torch.no_grad()
def prior_posteriors(model, tasks, count, seed, round_index, sequence_batch, generation_batch, token_budget,
                     *, logit_rows=None, timing=None):
    from .math_utils import softmax, weight_diagnostics, logsumexp
    from .inference import PosteriorSample
    requests = [(task, k) for task in tasks for k in range(count)]
    rngs = [random.Random(f'{seed}:round:{round_index}:task:{task.task_id}:candidate:{k}')
            for task, k in requests]
    contexts = [task for task, _ in requests]
    started = time.monotonic()
    skills = sample_priors(model, contexts, rngs, generation_batch, token_budget)
    generated = time.monotonic()
    likelihood = score_executions(model, contexts, skills, sequence_batch, token_budget, logit_rows=logit_rows)
    if timing is not None:
        timing['e_generate'] = timing.get('e_generate', 0.) + generated - started
        timing['e_score'] = timing.get('e_score', 0.) + time.monotonic() - generated

    results = []
    for start in range(0, len(skills), count):
        values = likelihood[start:start+count]
        weights = softmax(values)
        diagnostics = {**weight_diagnostics(weights), 'ess_ratio': 1 / sum(w*w for w in weights) / count,
                       'max_weight': max(weights), 'log_Z_hat': logsumexp(values) - math.log(count),
                       'samples': count, 'proposal': 'prior', 'log_execution': values}
        samples = [PosteriorSample(z, w) for z, w in zip(skills[start:start+count], weights)]
        results.append((samples, diagnostics))
    return results


def score_executions(model, tasks, skills, sequence_batch, token_budget, *, logit_rows=None):
    rows = []
    for owner, (task, skill) in enumerate(zip(tasks, skills)):
        for row in execution_sequences(model, task, skill):
            row.owner = owner
            rows.append(row)
    likelihood = [0.] * len(skills)
    owners, scores = [], []
    for batch in packs(rows, sequence_batch, token_budget, logit_rows=logit_rows):
        scores.append(score_batch(model, batch))
        owners.extend(row.owner for row in batch)
    if scores:
        for owner, value in zip(owners, torch.cat(scores).cpu().tolist()):
            likelihood[owner] += value

    return likelihood


@torch.no_grad()
def prior_posterior(model, task, count, seed, round_index, sequence_batch, generation_batch, token_budget):
    return prior_posteriors(model, [task], count, seed, round_index, sequence_batch,
                            generation_batch, token_budget)[0]


def weighted_sequences(model, tasks, posterior, global_count):
    if global_count < 1:
        raise ValueError('Empty global task batch')
    for task in tasks:
        samples = posterior[task.task_id]
        if not samples or not math.isclose(sum(s.weight for s in samples), 1., abs_tol=1e-7):
            raise ValueError('Posterior weights must sum to one')
        for sample in samples:
            if not math.isfinite(sample.weight) or sample.weight < 0:
                raise ValueError('Invalid posterior weight')
            if sample.weight == 0:
                continue
            weight = sample.weight / global_count
            for row in skill_sequences(model, task, sample.skill):
                row.weight, row.component = weight, 1
                yield row
            for row in execution_sequences(model, task, sample.skill):
                row.weight, row.component = weight, 2
                yield row


@torch.no_grad()
def rollout_batch(model, tasks, client, seed=0, max_steps=4, temperature=1.,
                  generation_batch=4, token_budget=8192, skill_mode='prior'):
    """Advance independent search environments with genuinely batched LM calls."""
    import re
    import time
    from dataclasses import replace
    from .schema import Step
    from .search import official_score
    from .vendor.search_projection import search_projection
    if max_steps < 1 or skill_mode not in {'none', 'prior'}:
        raise ValueError('Invalid rollout settings')
    started = time.monotonic()
    rngs = [random.Random(f'{seed}:execution:{t.task_id}') for t in tasks]
    skills = sample_priors(model, tasks, [random.Random(f'{seed}:skill:{t.task_id}') for t in tasks],
                           generation_batch, token_budget) if skill_mode == 'prior' else [None] * len(tasks)
    histories, calls, invalid = [[] for _ in tasks], [0]*len(tasks), [0]*len(tasks)
    finished, reasons = set(), ['max_steps']*len(tasks)
    for step in range(max_steps):
        requests = [(i, model._action_prefix(t.public(), skills[i], histories[i]))
                    for i, t in enumerate(tasks) if i not in finished]
        actions = {}
        for batch in packs(requests, generation_batch, token_budget,
                           length=lambda v: len(v[1]) + model.max_action_tokens):
            generated = sample_batch(model, [v[1] for v in batch], [rngs[v[0]] for v in batch], temperature=temperature)
            for (i, _), ids in zip(batch, generated):
                actions[i] = ids
        pending, step_rows = [], {}
        for i in sorted(actions):
            ids = actions[i]
            action = model._decode(ids)
            projected, valid = search_projection([action])
            invalid[i] += int(not valid[0])
            search = re.search(r'<search>(.*?)</search>', projected[0], re.DOTALL)
            answer = re.search(r'<answer>(.*?)</answer>', projected[0], re.DOTALL)
            done = step + 1 == max_steps or (answer is not None and search is None)
            observation = None
            if not done and search is not None:
                pending.append((i, search.group(1)))
                calls[i] += 1
            elif not done:
                observation = ''
            step_rows[i] = Step(action, observation, list(ids))
            if done:
                finished.add(i)
                reasons[i] = 'answer' if answer is not None and search is None else 'max_steps'
        if pending:
            queries = [query for _, query in pending]
            results = (client.search_many(queries) if hasattr(client, 'search_many')
                       else [client.search(query) for query in queries])
            for (i, _), text in zip(pending, results):
                step_rows[i].observation = f'<information>{text}</information>'
        for i, row in step_rows.items():
            histories[i].append(row)
        if len(finished) == len(tasks):
            break
    return [replace(t, steps=histories[i], verified=official_score(histories[i], t.answers) == 1.,
                    metadata={**t.metadata, 'search_calls': calls[i], 'invalid_actions': invalid[i],
                              'generated_tokens': sum(len(s.token_ids) for s in histories[i]),
                              'termination': reasons[i], 'skill': skills[i].to_dict() if skills[i] else None,
                              'batch_elapsed_seconds': time.monotonic()-started})
            for i, t in enumerate(tasks)]
