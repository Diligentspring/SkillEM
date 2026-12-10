"""Compare old and profiled localhost retrievers on saved SearchQA queries."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request


def queries_from_run(root, count):
    from skillem.vendor.search_projection import search_projection

    seen, result = set(), []
    for folder in sorted((root/'train').glob('round-*')):
        completed = sorted(folder.glob('collection-rank-*.jsonl'))
        files = [p for p in completed if not p.name.endswith('.partial.jsonl')]
        archived = {p.stem for p in files}
        files.extend(p for p in completed if p.name.endswith('.partial.jsonl')
                     and p.stem.removesuffix('.partial') not in archived)
        for path in files:
            with path.open('rb') as handle:
                for raw in handle:
                    if not raw.endswith(b'\n'):
                        break   # an active rank may still be writing its final line
                    episode = json.loads(raw)
                    for step in episode['steps']:
                        if not step.get('observation'):
                            continue
                        projected, _ = search_projection([step['action']])
                        match = re.search(r'<search>(.*?)</search>', projected[0], re.DOTALL)
                        if match and (query := match.group(1).strip()) and query not in seen:
                            seen.add(query)
                            result.append(query)
                            if len(result) == count:
                                return result
    return result


def percentile(values):
    ordered = sorted(values)
    return {'p50': round(ordered[len(ordered)//2], 2),
            'p95': round(ordered[min(len(ordered)-1, int(.95*len(ordered)))], 2)}


def measure(url, queries, workers, profile):
    def request(query):
        data = {'query': query, 'topk': 3, 'return_scores': True}
        if profile:
            data.update(profile=True, bypass_cache=True)
        body = json.dumps(data).encode()
        req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'})
        started = time.perf_counter()
        with urllib.request.urlopen(req, timeout=300) as response:
            result = json.load(response)
        elapsed = (time.perf_counter()-started)*1000
        docs = tuple(hashlib.sha256(doc['document']['contents'].encode()).hexdigest()
                     for doc in result['result'][0])
        return elapsed, docs, result.get('profile', {})

    request(queries[0])  # warm up CUDA and retrieval on this endpoint
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(request, queries))
    duration = time.perf_counter()-started
    profiles = {}
    for key in ('queue_ms', 'batch_wait_ms', 'tokenize_ms', 'encode_ms', 'faiss_ms', 'cuda_search_ms',
                'corpus_ms', 'server_ms', 'batch_unique_queries'):
        values = [row[2][key] for row in rows if key in row[2]]
        if values:
            profiles[key] = percentile(values)
    return {'requests': len(rows), 'concurrency': workers, 'queries_per_second': round(len(rows)/duration, 3),
            'client_ms': percentile([row[0] for row in rows]), 'profile': profiles}, [row[1] for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--old', default='http://127.0.0.1:8031/retrieve')
    parser.add_argument('--new', default='http://127.0.0.1:8032/retrieve')
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--concurrency', type=int, default=12)
    args = parser.parse_args()
    if min(args.samples, args.concurrency) < 1:
        parser.error('Positive sample size and concurrency required')
    queries = queries_from_run(args.run_dir, args.samples)
    if not queries:
        parser.error('No executed search queries found in the saved online collection files')
    baseline, old = measure(args.old, queries, args.concurrency, False)
    upgraded, new = measure(args.new, queries, args.concurrency, True)
    print(json.dumps({'old': baseline, 'new': upgraded, 'top3_same_order': sum(a == b for a, b in zip(old, new)),
                      'top3_same_set': sum(set(a) == set(b) for a, b in zip(old, new)),
                      'total_queries': len(queries)}, indent=2))


if __name__ == '__main__':
    main()
