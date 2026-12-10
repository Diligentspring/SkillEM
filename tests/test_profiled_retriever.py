import asyncio
from contextlib import suppress

import pytest

from skillem.profiled_retriever import BatchedSearch, create_app


class StubIndex:
    def __init__(self):
        self.calls = []

    def search(self, queries, k):
        self.calls.append((queries, k))
        return [[{'document': {'contents': f'{q}/{i}'}, 'score': i} for i in range(k)] for q in queries], {
            'tokenize_ms': 1., 'encode_ms': 2., 'faiss_ms': 20., 'corpus_ms': 3.,
        }


def test_batches_deduplicates_and_distinguishes_cache_hits():
    async def scenario():
        index = StubIndex()
        retriever = BatchedSearch(index, batch_size=3, batch_wait_ms=20)
        worker = asyncio.create_task(retriever.worker())
        try:
            first, second, other = await asyncio.gather(retriever.submit('same', 2),
                retriever.submit('same', 3), retriever.submit('other', 1))
            assert index.calls == [(['same', 'other'], 3)]
            assert [len(first[0]), len(second[0]), len(other[0])] == [2, 3, 1]
            assert first[0][1]['document']['contents'] == 'same/1'
            assert first[1]['batch_unique_queries'] == 2 and first[1]['queue_ms'] >= 0
            _, hit = await retriever.submit('same', 2)
            assert hit['cache_hit']
            _, miss = await retriever.submit('same', 2, bypass_cache=True)
            assert not miss['cache_hit'] and len(index.calls) == 2
            report = retriever.report()
            assert report['cache_hits'] == 1 and report['noncached_samples'] == 4
            assert report['recent']['faiss_ms']['p95'] == 20
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker
    asyncio.run(scenario())


def test_existing_http_protocol_and_profile():
    pytest.importorskip('fastapi')
    pytest.importorskip('httpx')
    from fastapi.testclient import TestClient
    app = create_app(BatchedSearch(StubIndex(), batch_size=2, batch_wait_ms=1))
    with TestClient(app) as client:
        assert client.get('/healthz').json()['ready']
        payload = {'query': 'test', 'topk': 2, 'return_scores': True}
        response = client.post('/retrieve', json=payload)
        assert response.status_code == 200
        assert response.json() == {'result': [[{'document': {'contents': 'test/0'}, 'score': 0},
                                               {'document': {'contents': 'test/1'}, 'score': 1}]]}
        second = client.post('/retrieve', json={**payload, 'return_scores': False, 'profile': True}).json()
        assert second['result'] == [[{'contents': 'test/0'}, {'contents': 'test/1'}]]
        assert second['profile']['cache_hit']
        assert client.get('/metrics').json()['batches'] == 1


@pytest.mark.parametrize('metric', ['ip', 'l2'])
def test_blockwise_flat_search_matches_exhaustive_reference(metric):
    import torch
    from skillem.profiled_retriever import FlatTensorSearch

    generator = torch.Generator().manual_seed(31)
    corpus = torch.rand((17, 7), generator=generator)
    queries = torch.rand((4, 7), generator=generator)
    search = FlatTensorSearch(corpus, metric=metric, block_rows=3)
    scores, indices = search.search(queries, 5)
    reference = queries @ corpus.T if metric == 'ip' else (queries[:, None, :] - corpus[None, :, :]).square().sum(-1)
    expected_scores, expected_indices = reference.topk(5, dim=1, largest=metric == 'ip')
    assert torch.equal(indices, expected_indices)
    torch.testing.assert_close(scores, expected_scores, atol=2e-6, rtol=1e-6)
