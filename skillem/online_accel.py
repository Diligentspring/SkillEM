"""Batch utilities shared by online collection, IS scoring and evaluation."""
from concurrent.futures import ThreadPoolExecutor
import time

import torch

from .search import SearchClient


class ConcurrentSearch(SearchClient):
    def __init__(self, original, workers):
        super().__init__(original.url, original.topk, original.timeout)
        self.workers = workers
        self.seconds = 0.
        self.requests = 0
        self.pool = None

    def __enter__(self):
        self.pool = ThreadPoolExecutor(max_workers=self.workers)
        return self

    def __exit__(self, *exc):
        self.pool.shutdown()

    def search_many(self, queries):
        started = time.monotonic()
        keys = dict.fromkeys(q.strip() for q in queries)
        self.requests += len(keys)
        try:
            values = dict(zip(keys, self.pool.map(self.search, keys)))
            return [values[q.strip()] for q in queries]
        finally:
            self.seconds += time.monotonic() - started


def score_targets(model, examples, lengths, logits, kept):
    """One cross entropy per token tile; exclude padding and forced EOS."""
    from torch.nn.functional import cross_entropy

    positions = {p: i for i, p in enumerate(kept or ())}
    indices, labels = [], []
    for row, (example, count) in enumerate(zip(examples, lengths)):
        for offset in range(count):
            pos = len(example.prefix) - 1 + offset
            indices.append((row, positions[pos] if kept else pos))
            labels.append(example.target[offset])
    anchor = logits[0, 0, 0].float() * 0.
    if not labels:
        return anchor.expand(len(examples))
    row, pos = torch.tensor(indices, device=logits.device).T
    labels = torch.tensor(labels, device=logits.device)
    flags = None
    if model.banned and any(example.bounded for example in examples):
        flags = torch.tensor([example.bounded for example, count in zip(examples, lengths)
                              for _ in range(count)], device=logits.device, dtype=torch.bool)
    chunks = []
    for start in range(0, len(labels), 128):
        sl = slice(start, start + 128)
        tile = logits[row[sl], pos[sl]].float()
        if flags is not None:
            tile[:, model.banned] = tile[:, model.banned].masked_fill(flags[sl, None], -torch.inf)
        chunks.append(cross_entropy(tile, labels[sl], reduction='none'))
    return anchor - torch.segment_reduce(torch.cat(chunks), 'sum',
                                         lengths=torch.tensor(lengths, device=logits.device))


def sample_on_device(model, prefixes, rngs, bounded, temperature, limit, selective):
    """Inverse-CDF sampling with independently seeded draws for each request."""
    width, size = max(map(len, prefixes)), len(prefixes)
    device, eos = model.device, model.eos
    lengths = torch.tensor([len(p) for p in prefixes], device=device)
    ids = torch.tensor([[eos] * (width-len(p)) + p for p in prefixes], device=device)
    mask = None
    if any(len(prefix) != width for prefix in prefixes):
        mask = (torch.arange(width + limit, device=device)[None, :] >= (width-lengths)[:, None]).long()
        prefill_positions = mask[:, :width].cumsum(-1).sub(1).clamp_min_(0)
    else:
        prefill_positions = torch.arange(width, device=device)[None, :].expand(size, -1)
    # One small upload for all uniforms. Keep vocabulary probabilities on-device.
    uniforms = torch.stack([
        torch.rand(limit, generator=torch.Generator().manual_seed(rng.randrange(2**63-1)))
        for rng in rngs
    ], dim=1).to(device)
    outputs = torch.full((size, limit), eos, device=device, dtype=torch.long)
    alive = torch.ones(size, device=device, dtype=torch.bool)
    invalid = torch.zeros((), device=device, dtype=torch.bool)
    extra = {'logits_to_keep': 1} if selective else {}
    past = None
    model.model.eval()
    for step in range(limit):
        position = prefill_positions if step == 0 else (lengths + step - 1)[:, None]
        current_mask = mask[:, :width+step] if mask is not None else None
        result = model.model(input_ids=ids, attention_mask=current_mask,
                             position_ids=position, past_key_values=past, use_cache=True, **extra)
        model.calls['generation_forwards'] += 1
        logits = result.logits[:, -1].float() / temperature
        if bounded and model.banned:
            logits[:, model.banned] = -torch.inf
        cdf = logits.softmax(-1).cumsum(-1)
        mass = cdf[:, -1:]
        invalid |= (alive[:, None] & (~torch.isfinite(mass) | (mass <= 0))).any()
        cut = uniforms[step, :, None] * mass
        # FP32 rounding near one must not select an index beyond support.
        cut = torch.minimum(cut, torch.nextafter(cdf[:, -1:], torch.zeros_like(cut)))
        drawn = torch.searchsorted(cdf, cut.contiguous(), right=True).squeeze(-1)
        drawn = torch.where(alive, drawn.clamp_max(cdf.size(-1)-1), eos)
        outputs[:, step] = drawn
        alive = alive & (drawn != eos)
        if (step + 1) % 4 == 0 and not bool(alive.any()):
            break
        past = result.past_key_values
        ids = drawn[:, None]
    if bool(invalid):
        raise ValueError('Nonfinite or empty decoding distribution')
    decoded = []
    for row in outputs[:, :step+1].cpu().tolist():
        if eos in row:
            row = row[:row.index(eos)+1]
        elif bounded:
            row.append(eos)
        decoded.append(tuple(row))
    model.calls['generated_tokens'] += sum(map(len, decoded))
    return decoded
