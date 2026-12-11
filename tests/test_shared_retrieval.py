import json

import torch

from skillem.online_bank import BankEntry
from skillem.qwen_skill_embeddings import ranked_map
from skillem.schema import Skill
from skillem.shared_retrieval import MODEL_ID, MODEL_REVISION, SharedReferenceRetriever, load_plan


def test_hierarchical_cosine_ranking_and_reference_prompt(tmp_path, task):
    class Encoder:
        def encode(self, texts):
            return torch.tensor([[1., 0.] if text == task.question else [float(text), 0.] for text in texts])

    groups = ('general', 'task_specific')
    bank = [
        BankEntry(f'{group}-{index}', 1, Skill({
            'title': f'{group} {index}', 'principle': str(index), 'when_to_apply': 'Always',
        }))
        for group in groups for index in range(8)
    ]
    records = {row.id: {'group': row.id.rsplit('-', 1)[0], 'ranking_text': row.skill.fields['principle']}
               for row in bank}
    references = ranked_map(Encoder(), [task.question, task.question], records, 2)
    expected = [f'{group}-{index}' for group in groups for index in range(7, 1, -1)]
    assert references == {task.question: expected}

    path = tmp_path/'references.json'
    path.write_text(json.dumps({'version': 2, 'model': MODEL_ID, 'revision': MODEL_REVISION,
                                'questions': references, 'skills': records, 'mistakes': []}))
    ref, = SharedReferenceRetriever(load_plan(path)).assign_references([task], bank, 0)
    assert ref.reference.id.split('+') == expected
    guidance = ref.reference.skill.fields['principle']
    assert guidance.index('General Principles') < guidance.index('Task-Relevant Skills')
    assert 'general 7' in guidance and 'task_specific 2' in guidance
    assert 'general 1' not in guidance and 'task_specific 0' not in guidance
