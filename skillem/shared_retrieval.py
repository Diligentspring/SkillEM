"""A frozen per-question Top-1 skill plan shared by SkillEM and SkillRL."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

MODEL_ID = 'Qwen/Qwen3-Embedding-0.6B'
MODEL_REVISION = '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'
PLAN_FILE = 'references.json'
DATA_NAMES = ('train', 'validation', 'test')
SKILLRL_QUOTAS = {'general': 6, 'task_specific': 6}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_plan(path):
    plan = json.loads(Path(path).read_text(encoding='utf-8'))
    if (plan.get('version') not in (1, 2) or plan.get('model') != MODEL_ID
            or plan.get('revision') != MODEL_REVISION):
        raise ValueError(f'Unexpected shared skill plan format or encoder: {path}')
    skills, assignments = plan['skills'], plan['questions'].values()
    if plan['version'] == 2:
        for ids in assignments:
            if (len(ids) != sum(SKILLRL_QUOTAS.values()) or len(ids) != len(set(ids))
                    or any(i not in skills for i in ids)
                    or [skills[i]['group'] for i in ids] != [
                        group for group, count in SKILLRL_QUOTAS.items() for _ in range(count)
                    ]):
                raise ValueError(f'Unexpected SkillRL reference groups: {path}')
    elif any(skill_id not in skills for skill_id in assignments):
        raise ValueError(f'Shared skill plan references an unknown skill: {path}')
    return plan


def control_settings(config, mode, batches=None):
    if mode == 'smoke':
        config['online'].update(batches=1, collect_tasks=8)
        config['parallel']['global_batch_tasks'] = 8
        config['is_em']['samples'] = 4
        config['test_per_source'] = 2
    elif batches is not None:
        config['online']['batches'] = batches
    return config


def matching_settings(config):
    online = config['online']
    return {
        'seed': config['seed'], 'batches': online['batches'],
        'collect_tasks': online['collect_tasks'], 'rollouts_per_task': online['rollouts_per_task'],
        'validation_per_source': config['validation_per_source'], 'test_per_source': config['test_per_source'],
        'probe_pool_per_source': online['probe_pool_per_source'],
        'is_samples': config['is_em']['samples'], 'validate_every_updates': online['validate_every_updates'],
        'max_prompt_tokens': config['model']['max_prompt_tokens'],
        'max_action_tokens': config['model']['max_action_tokens'],
        'learning_rate': config['learning_rate'],
    }


class SharedReferenceRetriever:
    def __init__(self, plan):
        self.plan = plan

    def assign_references(self, tasks, entries, version, cache=True):
        from .online_bank import BankEntry, attach
        from .schema import Skill

        if version != 0:
            raise ValueError('The shared reference plan requires SkillBank version 0')
        by_id = {entry.id: entry for entry in entries}
        if by_id.keys() != self.plan['skills'].keys():
            raise ValueError('The shared reference plan and SkillBank differ')
        if self.plan['version'] == 1:
            return [attach(task, by_id[self.plan['questions'][task.question]], version) for task in tasks]
        result = []
        for task in tasks:
            ids = self.plan['questions'][task.question]
            sections = []
            offset = 0
            for heading, size in zip(('General Principles', 'Task-Relevant Skills'), SKILLRL_QUOTAS.values()):
                skills = (by_id[key].skill for key in ids[offset:offset + size])
                lines = [f"- {s.fields['title']}: {s.fields['principle']}\n  Apply when: {s.fields['when_to_apply']}"
                         for s in skills]
                sections.append(f"### {heading}\n" + '\n'.join(lines))
                offset += size
            if self.plan['mistakes']:
                sections.append('### Mistakes to Avoid\n' + '\n'.join(
                    f"- {row['description']}\n  Instead: {row['how_to_avoid']}" for row in self.plan['mistakes']))
            reference = BankEntry('+'.join(ids), 1, Skill({
                'title': 'Retrieved skill guidance', 'principle': '\n\n'.join(sections), 'when_to_apply': '',
            }))
            result.append(attach(task, reference, version))
        return result

    assign_top1 = assign_references
