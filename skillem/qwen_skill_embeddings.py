"""Qwen3 embedding of English tasks and SkillRL's skill text."""
from pathlib import Path

from safetensors import safe_open
import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer

from .shared_retrieval import MODEL_ID, MODEL_REVISION, SKILLRL_QUOTAS


def download(path, endpoint):
    from huggingface_hub import snapshot_download

    snapshot_download(
        MODEL_ID, revision=MODEL_REVISION, endpoint=endpoint, local_dir=path,
        allow_patterns=['config.json', 'tokenizer*.json', 'vocab.json', 'merges.txt', 'model.safetensors'],
    )
    revision = Path(path) / 'skillem-revision'
    temporary = revision.with_suffix('.tmp')
    temporary.write_text(MODEL_REVISION + '\n', encoding='utf-8')
    temporary.replace(revision)
    check_download(path)


def check_download(path):
    path = Path(path)
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors', 'skillem-revision'):
        if not (path/name).is_file() or (path/name).stat().st_size == 0:
            raise FileNotFoundError(f'Qwen3 embedding asset is missing: {path/name}')
    if (path/'skillem-revision').read_text().strip() != MODEL_REVISION:
        raise ValueError('Unexpected Qwen3 embedding revision')
    with safe_open(path/'model.safetensors', framework='pt', device='cpu') as weights:
        if not weights.keys():
            raise ValueError('Qwen3 embedding checkpoint has no tensors')


class QwenSkillEncoder:
    def __init__(self, path, device):
        path = Path(path)
        check_download(path)
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side='left')
        self.model = AutoModel.from_pretrained(path, local_files_only=True, torch_dtype=torch.float32)
        self.model.to(self.device).eval()
        self.max_length = min(self.tokenizer.model_max_length, self.model.config.max_position_embeddings)

    @torch.inference_mode()
    def encode(self, texts):
        tokens = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_length, return_tensors='pt')
        tokens = tokens.to(self.device)
        # Last-token pooling with left padding, followed by cosine normalization.
        values = self.model(**tokens, use_cache=False).last_hidden_state[:, -1]
        return normalize(values.float(), dim=-1).cpu()


def ranked_map(encoder, questions, records, batch_size):
    skill_ids = sorted(records)
    pools = [([index for index, key in enumerate(skill_ids) if records[key]['group'] == group], count)
             for group, count in SKILLRL_QUOTAS.items()]
    if any(len(indices) < count for indices, count in pools):
        raise ValueError('The fixed SkillBank does not cover the requested skill quotas')
    vectors = torch.cat([
        encoder.encode([records[key]['ranking_text'] for key in skill_ids[i:i+batch_size]])
        for i in range(0, len(skill_ids), batch_size)
    ])
    mapping = {}
    questions = list(dict.fromkeys(questions))
    for start in range(0, len(questions), batch_size):
        batch = questions[start:start+batch_size]
        scores = encoder.encode(batch) @ vectors.T
        ranked = [torch.tensor(indices)[scores[:, indices].argsort(dim=1, descending=True, stable=True)[:, :count]]
                  for indices, count in pools]
        for question, row in zip(batch, torch.cat(ranked, dim=1).tolist(), strict=True):
            mapping[question] = [skill_ids[index] for index in row]
    return mapping
