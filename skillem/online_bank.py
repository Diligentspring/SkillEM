"""Versioned references and semantic retrieval for online IS-EM."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path

import torch

from .model import ContextOverflow, HFModel
from .online_routing import permits
from .schema import FIELDS, SKILLRL_FIELDS, Skill, Task
from .search import execution_prompt


@dataclass(frozen=True)
class BankEntry:
    id: str
    version: int
    skill: Skill
    routing_score: float | None = None

    def to_dict(self):
        row = {'id': self.id, 'version': self.version, 'skill': self.skill.to_dict()}
        if self.routing_score is not None:
            row['routing_score'] = self.routing_score
        return row

    @classmethod
    def from_dict(cls, row):
        return cls(row['id'], row['version'], Skill.from_dict(row['skill']), row.get('routing_score'))


@dataclass
class OnlineTask(Task):
    reference: BankEntry | None = None
    bank_version: int = 0

    def public(self):
        return OnlineTask(self.task_id, self.question, ['<withheld>'], self.data_source,
                          self.split, reference=self.reference, bank_version=self.bank_version)

    def to_dict(self):
        # Keep ordinary Task JSONL readers compatible with saved trajectories.
        row = Task.to_dict(self)
        row.pop('reference')
        row.pop('bank_version')
        row['metadata']['online_context'] = {
            'reference': self.reference.to_dict() if self.reference else None,
            'bank_version': self.bank_version,
        }
        return row

    @classmethod
    def from_dict(cls, row):
        task = Task.from_dict(row)
        context = task.metadata.get('online_context', {})
        entry = BankEntry.from_dict(context['reference']) if context.get('reference') else None
        return cls(**vars(task), reference=entry, bank_version=context.get('bank_version', 0))


def attach(task, reference, version):
    return OnlineTask(**vars(task), reference=reference, bank_version=version)


class OnlineModel(HFModel):
    accelerated_batches = True

    @staticmethod
    def with_reference(task, instructions):
        text = task.reference.skill.text() if task.reference else '(none)'
        return replace(task, question=f'{task.question}\n\nReference skill:\n{text}\n{instructions}')

    def _field_prompt(self, task, field, previous=None, mode='prior', current=None):
        task = self.with_reference(task, 'You may reuse or revise the reference, or write a new skill.')
        return super()._field_prompt(task, field, previous, mode, current)

    def _action_prefix(self, task, skill, history):
        reference = task.reference.skill.text() if task.reference else '(none)'
        background = (f'Reference skill (optional background):\n{reference}\n'
                      'Use the current execution skill in preference to this reference.\n\n')
        return self.execution_prefix(task, skill, history, background)

    def execution_prefix(self, task, skill, history, background=''):
        def encode(steps):
            return self._chat(background + execution_prompt(
                task, skill, steps, self.history_length, self.inject_initial))

        steps = list(history)
        prefix = encode(steps)
        limit = self.max_context - self.max_action_tokens
        if self.max_prompt_tokens is not None:
            limit = min(limit, self.max_prompt_tokens)
        # Truncate only observations, oldest first. Use the same rule when
        # generating and scoring, and leave the saved tool output intact.
        for i in range(max(0, len(steps) - self.history_length), len(steps)):
            if len(prefix) <= limit:
                break
            if not steps[i].observation:
                continue
            tokens = self.tokenizer.encode(steps[i].observation, add_special_tokens=False)
            while tokens and len(prefix) > limit:
                keep = max(0, len(tokens) - max(1, len(prefix) - limit + 8))
                tokens = tokens[:keep]
                text = self.tokenizer.decode(tokens, skip_special_tokens=False) + ' [observation trimmed]'
                steps[i] = replace(steps[i], observation=text)
                prefix = encode(steps)
        if self.max_prompt_tokens is not None and len(prefix) > limit:
            raise ContextOverflow(f'Prompt cannot fit in the {limit}-token budget after trimming observations')
        return prefix


class E5:
    def __init__(self, path, device='cpu'):
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def encode(self, texts):
        outputs = []
        for start in range(0, len(texts), 32):
            tokens = self.tokenizer(texts[start:start+32], padding=True, truncation=True,
                                    max_length=384, return_tensors='pt').to(self.device)
            hidden = self.model(**tokens).last_hidden_state.float()
            mask = tokens.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            outputs.append(torch.nn.functional.normalize(pooled, dim=-1).cpu())
        return torch.cat(outputs)


class Retriever:
    def __init__(self, encoder, threshold, *, gate=None):
        self.encoder, self.threshold, self.gate = encoder, threshold, gate
        self.query_cache, self.skill_cache = {}, {}

    def skill_vectors(self, entries):
        texts = [f'passage: {entry.skill.text()}' for entry in entries]
        return self.vectors(texts, self.skill_cache)

    def vectors(self, texts, cache):
        missing = list(dict.fromkeys(text for text in texts if text not in cache))
        if missing:
            cache.update(zip(missing, self.encoder.encode(missing)))
        return torch.stack([cache[text] for text in texts])

    def query_vectors(self, tasks, cache=True):
        texts = [f'query: {task.question}' for task in tasks]
        return self.vectors(texts, self.query_cache) if cache else self.encoder.encode(texts)

    def applicability_vectors(self, entries):
        texts = ['passage: ' + ' '.join(value for name in ('when_to_apply', 'preconditions')
                                        if (value := entry.skill.fields[name].strip()))
                 for entry in entries]
        return self.vectors(texts, self.skill_cache)

    def ranked(self, tasks, entries, cache=True, *, applicability_only=False):
        if not tasks or not entries:
            return [(None, -1., 0.) for _ in tasks]
        ordered = sorted(entries, key=lambda e: e.id)
        vectors = (self.applicability_vectors(ordered) if applicability_only or self.gate is not None
                   else self.skill_vectors(ordered))
        matrix = self.query_vectors(tasks, cache) @ vectors.T
        scores, indices = matrix.max(dim=1)
        # max selects the first entry on ties. Uncertainty is zero for a tied top-1.
        margins = scores - matrix.topk(2, dim=1).values[:, 1] if len(ordered) > 1 else scores * 0
        return [(ordered[i], s, m) for i, s, m in zip(indices.tolist(), scores.tolist(), margins.tolist())]

    def assign_top1(self, tasks, entries, version, cache=True):
        matches = self.ranked(tasks, entries, cache, applicability_only=True)
        return [attach(task, entry, version) for task, (entry, _, _) in zip(tasks, matches)]

    assign_references = assign_top1

    def accepts(self, entry, score, margin):
        if entry is None:
            return False
        if self.gate is None:
            return score >= self.threshold
        if entry.routing_score is not None:
            return score >= entry.routing_score
        return permits(self.gate, score, margin)

    def assign(self, tasks, entries, version, cache=True):
        return [attach(task, e if self.accepts(e, s, m) else None, version)
                for task, (e, s, m) in zip(tasks, self.ranked(tasks, entries, cache))]


def seed_entries(path, *, skillrl_schema=False):
    if not path:
        return []
    raw = json.loads(Path(path).read_text())
    specific = raw.get('task_specific_skills') or raw.get('query_type_skills', {})
    records = [*raw.get('general_skills', []), *(row for group in specific.values() for row in group)]
    entries = {}
    for row in records:
        fields = ({key: row[key] for key in SKILLRL_FIELDS} if skillrl_schema else
                  dict(zip(FIELDS, (row.get('when_to_apply', ''), '', row['principle'],
                                    'Check the final answer against retrieved evidence.', ''))))
        entry = BankEntry(row['skill_id'], 1, Skill(fields))
        if entry.id in entries:
            raise ValueError(f'Duplicate seed skill ID: {entry.id}')
        entries[entry.id] = entry
    return list(entries.values())
