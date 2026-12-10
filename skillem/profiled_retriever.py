"""Local SkillRL-compatible retrieval with request batching and stage timing."""
import argparse
import asyncio
from collections import OrderedDict, deque
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
import logging
import socket
from pathlib import Path
from time import perf_counter


def milliseconds(start, end):
    return round((end - start) * 1000., 3)


class FlatTensorSearch:
    """FP32 exhaustive search over the original FAISS Flat vector rows."""

    def __init__(self, vectors, *, metric, block_rows):
        import torch
        if vectors.ndim != 2 or not vectors.shape[0] or vectors.dtype != torch.float32:
            raise ValueError('Expected a nonempty FP32 vector matrix')
        if metric not in {'ip', 'l2'} or block_rows < 1:
            raise ValueError('Unsupported Flat search configuration')
        self.vectors, self.metric, self.block_rows = vectors, metric, block_rows
        self.norms = None
        if metric == 'l2':
            self.norms = torch.empty(len(vectors), device=vectors.device, dtype=torch.float32)
            for start in range(0, len(vectors), block_rows):
                rows = vectors[start:start+block_rows]
                self.norms[start:start+len(rows)] = torch.linalg.vector_norm(rows, dim=1).square_()

    @classmethod
    def from_faiss(cls, index, faiss, block_rows, max_batch):
        import torch

        if not isinstance(index, faiss.IndexFlat):
            raise ValueError(f'CUDA search requires a plain FAISS IndexFlat, got {type(index).__name__}')
        metrics = {faiss.METRIC_INNER_PRODUCT: 'ip', faiss.METRIC_L2: 'l2'}
        if index.metric_type not in metrics or index.ntotal <= 0:
            raise ValueError(f'Unsupported FAISS index metric or empty index: {index.metric_type}')
        metric = metrics[index.metric_type]
        vectors_bytes = index.ntotal * index.d * 4
        norms_bytes = index.ntotal * 4 if metric == 'l2' else 0
        # Reserve allocator/cublas workspace plus transient batched score tiles.
        scratch_bytes = max(4 * 2**30, 3 * max_batch * min(index.ntotal, block_rows) * 4)
        free, _ = torch.cuda.mem_get_info()
        needed = vectors_bytes + norms_bytes + scratch_bytes
        if free < needed:
            raise RuntimeError(f'CUDA Flat needs {needed/2**30:.1f} GiB free including workspace; '
                               f'GPU has {free/2**30:.1f} GiB free')
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        print(f'[RETRIEVER] Uploading {vectors_bytes/2**30:.1f} GiB of FP32 Flat vectors to CUDA', flush=True)
        view = faiss.rev_swig_ptr(index.get_xb(), index.ntotal * index.d).reshape(index.ntotal, index.d)
        vectors = torch.empty(view.shape, device='cuda', dtype=torch.float32)
        for start in range(0, index.ntotal, block_rows):
            end = min(start + block_rows, index.ntotal)
            vectors[start:end].copy_(torch.from_numpy(view[start:end]))
        return cls(vectors, metric=metric, block_rows=block_rows)

    def search(self, queries, k):
        import torch
        best, ids = None, None
        high = self.metric == 'ip'
        if not high:
            query_norms = queries.square().sum(1, keepdim=True)
        for start in range(0, len(self.vectors), self.block_rows):
            rows = self.vectors[start:start+self.block_rows]
            scores = queries @ rows.T
            if not high:
                scores.mul_(-2).add_(query_norms).add_(self.norms[start:start+len(rows)]).clamp_min_(0.)
            values, indices = scores.topk(min(k, len(rows)), dim=1, largest=high)
            indices.add_(start)
            if best is None:
                best, ids = values, indices
            else:
                candidates = torch.cat((best, values), dim=1)
                candidate_ids = torch.cat((ids, indices), dim=1)
                best, pick = candidates.topk(min(k, candidates.size(1)), dim=1, largest=high)
                ids = torch.gather(candidate_ids, 1, pick)
        return best, ids


class DenseSearch:
    def __init__(self, root, threads, blas_threshold, backend='cpu-faiss', block_rows=524288, max_batch=16):
        import datasets
        import faiss
        import torch
        from transformers import AutoModel, AutoTokenizer

        path = root / 'materials/retrieval'
        encoder = root / 'materials/models/e5-base-v2'
        print(f"[RETRIEVER] Loading CPU FAISS index: {path/'e5_Flat.index'}", flush=True)
        self.index = faiss.read_index(str(path / 'e5_Flat.index'))
        self.corpus = datasets.load_dataset('json', data_files=str(path/'wiki-18.jsonl'),
                                            split='train', num_proc=4)
        if self.index.ntotal != len(self.corpus):
            raise ValueError('FAISS index size and corpus length differ')
        self.model = AutoModel.from_pretrained(encoder, local_files_only=True).eval().cuda().half()
        self.tokenizer = AutoTokenizer.from_pretrained(encoder, local_files_only=True, use_fast=True)
        self.faiss, self.torch, self.threads = faiss, torch, threads
        self.backend_name = backend
        kind, total = type(self.index).__name__, self.index.ntotal
        self.tensor_index = None
        if backend == 'cuda-flat':
            self.tensor_index = FlatTensorSearch.from_faiss(self.index, faiss, block_rows, max_batch)
            self.index = None  # release the CPU copy after uploading the original Flat vectors
        elif blas_threshold is not None:
            faiss.cvar.distance_compute_blas_threshold = blas_threshold
        print(f'[RETRIEVER] backend={backend} index={kind} vectors={total} '
              f'faiss_threads={threads} blas_threshold={faiss.cvar.distance_compute_blas_threshold}', flush=True)

    def search(self, queries, k):
        import numpy as np
        start = perf_counter()
        inputs = self.tokenizer([f'query: {query}' for query in queries], max_length=256,
                                padding=True, truncation=True, return_tensors='pt')
        tokenized = perf_counter()
        with self.torch.inference_mode():
            inputs = {key: value.cuda() for key, value in inputs.items()}
            output = self.model(**inputs, return_dict=True).last_hidden_state
            mask = inputs['attention_mask']
            pooled = output.masked_fill(~mask[..., None].bool(), 0.).sum(1) / mask.sum(1)[:, None]
            vectors = self.torch.nn.functional.normalize(pooled, dim=-1).float()
            if self.tensor_index is None:
                vectors = vectors.cpu().numpy()
            else:
                self.torch.cuda.synchronize()
            encoded = perf_counter()
            if self.tensor_index is None:
                self.faiss.omp_set_num_threads(self.threads)
                scores, indices = self.index.search(np.ascontiguousarray(vectors, dtype=np.float32), k)
                timing_key = 'faiss_ms'
            else:
                scores, indices = self.tensor_index.search(vectors, k)
                scores, indices = scores.cpu().numpy(), indices.cpu().numpy()
                timing_key = 'cuda_search_ms'
            searched = perf_counter()
        ids = list(dict.fromkeys(int(i) for row in indices for i in row if i >= 0))
        docs = {}
        if ids:
            columns = self.corpus[ids]
            docs = {doc: dict(zip(columns, values)) for doc, values in zip(ids, zip(*columns.values()))}
        results = [[{'document': docs[int(i)], 'score': float(score)}
                    for i, score in zip(row_ids, row_scores) if i >= 0]
                   for row_ids, row_scores in zip(indices, scores)]
        finished = perf_counter()
        return results, {'tokenize_ms': milliseconds(start, tokenized),
                         'encode_ms': milliseconds(tokenized, encoded),
                         timing_key: milliseconds(encoded, searched),
                         'corpus_ms': milliseconds(searched, finished)}


@dataclass
class Request:
    query: str
    k: int
    queued: float
    bypass_cache: bool
    future: asyncio.Future


class BatchedSearch:
    def __init__(self, backend, batch_size=16, batch_wait_ms=4., cache_size=8192, queue_size=256):
        self.backend = backend
        self.batch_size, self.batch_wait = batch_size, batch_wait_ms / 1000.
        self.cache_size, self.cache = cache_size, OrderedDict()
        self.queue = asyncio.Queue(maxsize=queue_size)
        self.samples = deque(maxlen=2048)
        self.batches = self.cache_hits = self.rejected = self.failed = 0

    async def submit(self, query, k, bypass_cache=False):
        born = perf_counter()
        key = (query, k)
        if not bypass_cache and key in self.cache:
            self.cache.move_to_end(key)
            self.cache_hits += 1
            return self.cache[key], {'cache_hit': True, 'server_ms': milliseconds(born, perf_counter())}
        future = asyncio.get_running_loop().create_future()
        try:
            self.queue.put_nowait(Request(query, k, born, bypass_cache, future))
        except asyncio.QueueFull:
            self.rejected += 1
            raise
        return await future

    async def worker(self):
        while True:
            first = await self.queue.get()
            opened = perf_counter()
            pending = [first]
            while len(pending) < self.batch_size:
                try:
                    pending.append(self.queue.get_nowait())
                except asyncio.QueueEmpty:
                    remaining = opened + self.batch_wait - perf_counter()
                    if remaining <= 0:
                        break
                    try:
                        pending.append(await asyncio.wait_for(self.queue.get(), remaining))
                    except asyncio.TimeoutError:
                        break
            pending = [row for row in pending if not row.future.cancelled()]
            if not pending:
                continue
            queries = list(dict.fromkeys(row.query for row in pending))
            dispatched = perf_counter()
            try:
                found, stages = await asyncio.to_thread(self.backend.search, queries, max(row.k for row in pending))
                if len(found) != len(queries):
                    raise RuntimeError('Retriever returned a different number of result sets')
                documents = dict(zip(queries, found))
                self.batches += 1
                finished = perf_counter()
                for row in pending:
                    if row.future.cancelled():
                        continue
                    key = (row.query, row.k)
                    result = documents[row.query][:row.k]
                    if self.cache_size and not row.bypass_cache:
                        self.cache[key] = result
                        self.cache.move_to_end(key)
                        while len(self.cache) > self.cache_size:
                            self.cache.popitem(last=False)
                    profile = {'cache_hit': False, 'batch_requests': len(pending),
                               'batch_unique_queries': len(queries),
                               'queue_ms': milliseconds(row.queued, max(row.queued, opened)),
                               'batch_wait_ms': milliseconds(max(row.queued, opened), dispatched),
                               **stages, 'server_ms': milliseconds(row.queued, finished)}
                    self.samples.append(profile)
                    row.future.set_result((result, profile))
            except Exception as error:
                self.failed += len(pending)
                logging.exception('Retrieval batch failed')
                for row in pending:
                    if not row.future.done():
                        row.future.set_exception(error)

    def report(self):
        fields = ('server_ms', 'queue_ms', 'batch_wait_ms', 'tokenize_ms', 'encode_ms',
                  'faiss_ms', 'cuda_search_ms', 'corpus_ms', 'batch_unique_queries')
        percentiles = {}
        for field in fields:
            values = sorted(row[field] for row in self.samples if field in row)
            if values:
                percentiles[field] = {'p50': values[len(values)//2],
                                      'p95': values[min(len(values)-1, int(.95*len(values)))]}
        return {'noncached_samples': len(self.samples), 'batches': self.batches, 'cache_hits': self.cache_hits,
                'failed': self.failed, 'queue_depth': self.queue.qsize(), 'rejected': self.rejected,
                'backend': getattr(self.backend, 'backend_name', None),
                'recent': percentiles}


def create_app(batched):
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field

    class Payload(BaseModel):
        query: str
        topk: int | None = Field(default=None, ge=1, le=100)
        return_scores: bool = False
        profile: bool = False
        bypass_cache: bool = False

    @asynccontextmanager
    async def lifespan(app):
        worker = asyncio.create_task(batched.worker())
        try:
            yield
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker

    app = FastAPI(lifespan=lifespan)

    @app.post('/retrieve')
    async def retrieve(payload: Payload):
        try:
            results, timings = await batched.submit(payload.query.strip(), payload.topk or 3, payload.bypass_cache)
        except asyncio.QueueFull as exc:
            raise HTTPException(503, 'Retriever queue is full') from exc
        response = {'result': [results if payload.return_scores else [r['document'] for r in results]]}
        if payload.profile:
            response['profile'] = timings
        return response

    @app.get('/healthz')
    async def health():
        return {'ready': True, 'implementation': 'profiled-v1',
                'backend': getattr(batched.backend, 'backend_name', None)}

    @app.get('/metrics')
    async def metrics():
        return batched.report()

    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8032)
    parser.add_argument('--backend', choices=['cpu-faiss', 'cuda-flat'], default='cpu-faiss')
    parser.add_argument('--cuda-block-rows', type=int, default=524288)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--batch-wait-ms', type=float, default=4.)
    parser.add_argument('--faiss-threads', type=int, default=8)
    parser.add_argument('--blas-threshold', type=int)
    parser.add_argument('--cache-size', type=int, default=8192)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or min(args.batch_size, args.faiss_threads, args.cuda_block_rows) < 1 or min(args.batch_wait_ms, args.cache_size) < 0:
        parser.error('Invalid batch, thread or cache settings')
    if args.blas_threshold is not None and args.blas_threshold < 1:
        parser.error('FAISS BLAS threshold must be positive')
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('127.0.0.1', args.port))
    backend = DenseSearch(args.repo, args.faiss_threads, args.blas_threshold,
                          args.backend, args.cuda_block_rows, args.batch_size)
    service = BatchedSearch(backend,
                            args.batch_size, args.batch_wait_ms, args.cache_size)
    uvicorn.run(create_app(service), host='127.0.0.1', port=args.port, access_log=False)


if __name__ == '__main__':
    main()
