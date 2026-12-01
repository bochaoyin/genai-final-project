#!/usr/bin/env python3
"""FollowIR original binary relevance labels -> chat SFT train/val JSONL.

Uses exact source label only (never scores). Splits connected query/document groups
so duplicate queries and documents cannot cross training/validation. Filters exact
MultiConIR protected test document/query overlap. Does NOT pair unlike queries.
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

BINARY_PROMPT = """You are judging whether a document satisfies an information-retrieval query. Follow the relevance instructions carefully.

Query:
{query}

Relevance instructions:
{instruction}

Document:
{document}

Answer with exactly one word: Yes or No."""


def clean(s):
    return ' '.join(str(s or '').split())


def fingerprint(s):
    return hashlib.sha256(clean(s).casefold().encode('utf-8')).hexdigest()


def binary_label(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str):
        v = v.strip().casefold()
        if v in {'1', 'true', 'yes', 'relevant', 'positive'}:
            return True
        if v in {'0', 'false', 'no', 'irrelevant', 'negative', 'not relevant'}:
            return False
    raise ValueError(f'Unrecognized FollowIR label {v!r}; must inspect source labels')


def jsonl(path):
    with open(path, encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f'{path}:{i}: invalid JSON') from e


def write_jsonl(path, records):
    with open(path, 'w', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


class DSU:
    def __init__(self, n):
        self.parent = list(range(n))
    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='data/followir/train.jsonl')
    p.add_argument('--output-dir', default='data/ft2_binary')
    p.add_argument('--protected-pairs', default='data/p0_pairs.jsonl')
    p.add_argument('--also-protect-pairs', action='append', default=[])
    p.add_argument('--val-ratio', type=float, default=0.1)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if not 0 < args.val_ratio < 1:
        p.error('--val-ratio must be in (0, 1)')
    if not Path(args.source).is_file():
        p.error(f'Missing input {args.source}')

    protected_q, protected_docs = set(), set()
    protected_paths = [path for path in [args.protected_pairs, *args.also_protect_pairs] if path]
    for path in protected_paths:
        if not Path(path).is_file():
            p.error(f'Missing protected test file {path}')
        for row in jsonl(path):
            query = row.get('query', row.get('query10'))
            if query:
                protected_q.add(fingerprint(query))
            for k in ('positive', 'hard_negative'):
                if row.get(k):
                    protected_docs.add(fingerprint(row[k]))
    counts = Counter()
    entries = []
    seen = {}
    for n, row in enumerate(jsonl(args.source), 1):
        counts['source_rows'] += 1
        for key in ('query', 'instruction', 'document', 'label'):
            if key not in row:
                raise ValueError(f'Missing {key} at source row {n}')
        query, instruction, doc = (clean(row[k]) for k in ('query', 'instruction', 'document'))
        if not all((query, instruction, doc)):
            counts['empty_fields'] += 1
            continue
        label = binary_label(row['label'])
        qk, dk = fingerprint(query + '\x1e' + instruction), fingerprint(doc)
        if fingerprint(query) in protected_q or dk in protected_docs:
            counts['filtered_exact_test_overlap'] += 1
            continue
        key = (qk, dk)
        if key in seen:
            if seen[key] != label:
                raise ValueError(f'Conflicting labels on identical (query,instruction,doc) at row {n}')
            counts['duplicate_rows_skipped'] += 1
            continue
        seen[key] = label
        entries.append({'query':query, 'instruction':instruction, 'document':doc,
                        'label':label,'query_key':qk,'doc_key':dk,
                        'sample_id': str(row.get('id', f'FollowIR_{n}'))})
    if len(entries) < 2:
        raise SystemExit('Not enough eligible FollowIR data')

    # Keep repeated queries AND repeated documents on a single side of the split.
    dsu = DSU(len(entries))
    q_seen, d_seen = {}, {}
    for i, row in enumerate(entries):
        for table, key in ((q_seen, row['query_key']), (d_seen, row['doc_key'])):
            if key in table:
                dsu.union(i, table[key])
            else:
                table[key] = i
    components = defaultdict(list)
    for i, row in enumerate(entries):
        components[dsu.find(i)].append(row)
    groups = list(components.values())
    if len(groups) < 2:
        raise SystemExit('Only one connected query/document component; cannot make leak-free validation split')
    rng = random.Random(args.seed)
    rng.shuffle(groups)
    target = round(len(entries) * args.val_ratio)
    val, train = [], []
    for i, group in enumerate(groups):
        remaining = len(groups) - i - 1
        if remaining and (len(val) < target or not val):
            val.extend(group)
        else:
            train.extend(group)
    if not train or not val:
        raise SystemExit('Empty train or validation split')

    def example(row):
        return {'sample_id':row['sample_id'],
                'prompt':[{'role':'user','content':BINARY_PROMPT.format(
                    query=row['query'],instruction=row['instruction'],document=row['document'])}],
                'completion':[{'role':'assistant','content':'Yes' if row['label'] else 'No'}]}

    rng.shuffle(train)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / 'train.jsonl', [example(r) for r in train])
    write_jsonl(out / 'val.jsonl', [example(r) for r in val])
    stats = {
        'source':args.source, 'protected_test_file':args.protected_pairs,
        'additional_protected_pairs':args.also_protect_pairs,
        'seed':args.seed, 'val_ratio_requested':args.val_ratio,
        'split_policy':'query+instruction and exact documents joined into connected components',
        'source_counts':dict(counts), 'eligible_source_rows':len(entries),
        'connected_components':len(groups),
        'train_source_rows':len(train),'val_source_rows':len(val),
        'train_examples':len(train),'val_examples':len(val),
        'train_labels':dict(Counter('Yes' if r['label'] else 'No' for r in train)),
        'val_labels':dict(Counter('Yes' if r['label'] else 'No' for r in val)),
        'cross_split_query_overlap':len({r['query_key'] for r in train}&{r['query_key'] for r in val}),
        'cross_split_document_overlap':len({r['doc_key'] for r in train}&{r['doc_key'] for r in val}),
        'protected_test_exact_overlap':0,
        'limitations':'Exact normalized text checks only; semantic/near-duplicate overlap not proven absent.'
    }
    (out/'split_report.json').write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)
    if len(stats['train_labels']) < 2 or len(stats['val_labels']) < 2:
        print('WARNING: a split has only one label. Consider rebalancing components before training.', flush=True)


if __name__ == '__main__':
    main()
