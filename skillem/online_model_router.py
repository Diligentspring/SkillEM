"""A shared language model for retrieval decisions, skill generation and execution."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import random
import time

import torch

from .batching import Sequence, execution_sequences, packs, sample_priors, score_batch, score_executions, skill_sequences
from .inference import PosteriorSample
from .math_utils import logsumexp, softmax, weight_diagnostics
from .online_bank import OnlineModel, attach
from .schema import SKILLRL_FIELDS


FIELD_INSTRUCTIONS = {
    'when_to_apply': 'Describe the observable question patterns that call for this procedure.',
    'preconditions': 'State what tools, facts, or intermediate entities are needed before acting.',
    'steps': 'Give an ordered, reusable search and reasoning procedure. Include how to route between steps.',
    'verification': 'Explain how to check evidence, disambiguate entities, and verify the short answer.',
    'recovery': 'Explain how to recover when a query fails or evidence is missing or inconsistent.',
}


class ProcedureModel(OnlineModel):
    def procedure_request(self, reference):
        return ('Rewrite the reference into a procedure for this question pattern, preserving applicable guidance.'
                if reference else 'Write a fresh procedure for this question pattern.')

    def _field_prompt(self, task, field, previous=None, mode='prior', current=None):
        request = self.procedure_request(task.reference)
        body = (f'{request} Write reusable guidance and omit instance-specific answers and evidence.\n'
                f'Question: {task.question}\n')
        if task.reference:
            body += f'Reference skill:\n{task.reference.skill.text()}\n'
        if previous:
            body += 'Completed fields:\n' + '\n'.join(f'{name}: {value["text"]}' for name, value in previous.items()) + '\n'
        body += f'Field: {field}\n{FIELD_INSTRUCTIONS[field]}\nOutput only this field, then end.'
        return self._chat(body)

    def _action_prefix(self, task, skill, history):
        return self.execution_prefix(task, skill, history)


class FixedReferenceModel(ProcedureModel):
    def procedure_request(self, reference):
        return ('Write a self-contained procedure for this question pattern. Use the reference as guidance: '
                'keep or adapt applicable steps and devise what is needed for the rest.')


class SkillRLAlignedModel(FixedReferenceModel):
    skill_fields = SKILLRL_FIELDS
    field_instructions = {
        'title': 'Give a short descriptive title in 3–5 words.',
        'principle': 'State the reusable action or decision rule in 1–2 concise sentences.',
        'when_to_apply': 'State a concrete, observable condition that triggers this skill.',
    }
    request = (
        'Write one concise, actionable and transferable skill for an agent that answers questions '
        'by issuing search queries, reading retrieved documents and using evidence. '
        'Use the retrieved guidance to identify a procedure that fits this question pattern. '
    )

    def _field_prompt(self, task, field, previous=None, mode='prior', current=None):
        if mode != 'prior' or task.reference is None:
            raise ValueError('The aligned skill generator requires retrieved references and prior mode')
        references = task.reference.skill.fields['principle']
        body = (
            f'{self.request}Include a way to avoid a likely failure where helpful. '
            'Leave instance-specific answers and evidence out of the skill.\n'
            f'Question: {task.question}\n{references}\n'
        )
        if previous:
            completed = '\n'.join(f"{name}: {value['text']}" for name, value in previous.items())
            body += f'Completed fields:\n{completed}\n'
        body += f'Field: {field}\n{self.field_instructions[field]}\nOutput only this field, then end.'
        return self._chat(body)


class QuestionAdaptedSkillRLModel(SkillRLAlignedModel):
    field_instructions = {
        'title': 'Give a descriptive title for the skill you chose for this question.',
        'principle': 'Describe the actions or decision rules that help solve this question.',
        'when_to_apply': SkillRLAlignedModel.field_instructions['when_to_apply'],
    }
    request = (
        'Write one actionable skill tailored to the specific question below for an agent that answers questions '
        'by issuing search queries, reading retrieved documents and using evidence. '
        'Choose and adapt the retrieved guidance to the entities, relations and evidence needs of this question. '
        'Write a self-contained procedure the agent can follow for this question and similar ones. '
    )


class LearnedRoutingModel(ProcedureModel):
    def __init__(self, model, tokenizer, **kwargs):
        super().__init__(model, tokenizer, **kwargs)
        labels = [tokenizer.encode(text, add_special_tokens=False) for text in ('A', 'B')]
        if any(len(ids) != 1 for ids in labels):
            raise ValueError('Route labels A and B must each be a single token')
        self.route_labels = tuple(ids[0] for ids in labels)
        if (len(set(self.route_labels)) != 2 or any(i in self.banned or i == self.eos or not 0 <= i < model.config.vocab_size
                                                   for i in self.route_labels)):
            raise ValueError('Route labels must be distinct ordinary vocabulary tokens')

    def route_example(self, task, load_mass):
        if task.reference is None:
            raise ValueError('A routing example needs a retrieved reference')
        body = ('Choose the more useful starting point for solving the search question.\n'
                'A: Construct a fresh procedural skill.\n'
                'B: Adapt the proposed skill if its applicability and procedure fit the question.\n'
                f'Question: {task.question}\nProposed skill:\n{task.reference.skill.text()}\n'
                'Output exactly A or B.')
        a, b = self.route_labels
        return Sequence(self._chat(body), (a,), choice=(a, b, load_mass))

@torch.no_grad()
def route_logprobs(model, tasks, size, tokens, logit_rows):
    requests, active = [], []
    for i, task in enumerate(tasks):
        if task.reference is not None:
            requests.append(replace(model.route_example(task.public(), 0.), owner=i))
    for batch in packs(requests, size, tokens, logit_rows=logit_rows):
        active.append((batch, score_batch(model, batch, choice_logprobs=True)))
    values = [(0., -math.inf)] * len(tasks)
    if active:
        scores = torch.cat([scores for _, scores in active]).cpu().tolist()
        for row, value in zip((r for batch, _ in active for r in batch), scores):
            values[row.owner] = tuple(value)
    return values


@dataclass
class RoutedSample(PosteriorSample):
    load: bool
    log_p_route: float
    log_q_route: float
    log_execution: float

    def to_dict(self):
        return {**super().to_dict(), 'route': 'load' if self.load else 'empty', 'log_p_route': self.log_p_route,
                'log_q_route': self.log_q_route, 'log_execution': self.log_execution}


def route_draws(logprobs, count, minimum, rng):
    if logprobs[1] == -math.inf:
        return [False] * count, (0., -math.inf)
    loaded = min(count-minimum, max(minimum, round(count*math.exp(logprobs[1]))))
    routes = [True] * loaded + [False] * (count-loaded)
    rng.shuffle(routes)
    return routes, (math.log((count-loaded)/count), math.log(loaded/count))


@torch.no_grad()
def joint_posteriors(model, tasks, count, seed, iteration, scoring, generation, options, minimum, timing):
    tokens, logits = options['max_padded_tokens'], options.get('max_logit_rows')
    started = time.monotonic()
    priors = route_logprobs(model, tasks, scoring, tokens, logits)
    routed = time.monotonic()
    contexts, rngs, routes, proposal, ratios = [], [], [], [], []
    for task, logp in zip(tasks, priors):
        key = f'{seed}:round:{iteration}:task:{task.task_id}'
        draws, logq = route_draws(logp, count, minimum, random.Random(f'{key}:route'))
        for i, load in enumerate(draws):
            contexts.append(task if load else replace(task, reference=None))
            rngs.append(random.Random(f'{key}:candidate:{i}'))
            routes.append(load)
            proposal.append(logq[load])
            ratios.append(logp[load] - logq[load])
    skills = sample_priors(model, contexts, rngs, generation, tokens)
    generated = time.monotonic()
    likelihood = score_executions(model, contexts, skills, scoring, tokens, logit_rows=logits)
    timing['e_route'] = timing.get('e_route', 0.) + routed - started
    timing['e_generate'] = timing.get('e_generate', 0.) + generated - routed
    timing['e_score'] = timing.get('e_score', 0.) + time.monotonic() - generated
    results = []
    for owner, logp in enumerate(priors):
        start = owner*count
        idxs = range(start, start+count)
        scores = [ratios[i] + likelihood[i] for i in idxs]
        weights = softmax(scores)
        samples = [RoutedSample(skills[i], w, routes[i], logp[routes[i]], proposal[i], likelihood[i])
                   for i, w in zip(idxs, weights)]
        diagnostics = weight_diagnostics(weights)
        lengths = [len(s.skill.token_ids['steps'])-1 for s in samples]
        diagnostics.update(ess_ratio=diagnostics['ess']/count, log_Z_hat=logsumexp(scores)-math.log(count),
                           prior_load=math.exp(logp[1]), posterior_load=sum(s.weight for s in samples if s.load),
                           load_candidates=sum(s.load for s in samples), mean_steps_tokens=sum(lengths)/count,
                           steps_at_limit=sum(n == model.field_token_limit('steps') for n in lengths))
        results.append((samples, diagnostics))
    return results


def routed_sequences(model, tasks, posterior, global_count):
    for task in tasks:
        samples = posterior[task.task_id]
        if (any(not math.isfinite(s.weight) or s.weight < 0 for s in samples)
                or not math.isclose(sum(s.weight for s in samples), 1., abs_tol=1e-7)):
            raise ValueError('Invalid joint posterior weights')
        if task.reference is not None:
            row = model.route_example(task.public(), sum(s.weight for s in samples if s.load))
            row.weight = 1/global_count
            yield row
        empty = replace(task, reference=None)
        for sample in samples:
            if sample.weight == 0:
                continue
            context = task if sample.load else empty
            weight = sample.weight/global_count
            for row in skill_sequences(model, context, sample.skill):
                yield replace(row, weight=weight, component=1)
            for row in execution_sequences(model, context, sample.skill):
                yield replace(row, weight=weight, component=2)


def route_evaluation(model, tasks, retriever, entries, version, options):
    candidates = [attach(t, entry, version) for t, (entry, _, _) in zip(tasks, retriever.ranked(tasks, entries))]
    logs = route_logprobs(model, candidates, options['sequence_batch_size'], options['max_padded_tokens'],
                          options.get('max_logit_rows'))
    return [replace(t, reference=t.reference if b > a else None,
                    metadata={**t.metadata, 'load_probability': math.exp(b),
                              'retrieved_skill_id': t.reference.id if t.reference else None,
                              'decision': 'load' if b > a else 'empty'}) for t, (a, b) in zip(candidates, logs)]
