#!/usr/bin/env python3
"""Prepare FollowIR-train for MultiConIR-style pairwise A/B LoRA SFT.

Only constructs A/B pairs with opposite explicit labels for exactly the same
(query, instruction). Never pairs unrelated queries or infers labels from score.
Uses the train.jsonl in jhu-clsp/FollowIR-train (official HuggingFace dataset).
"""
import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

PROMPT = '''Given the following query and two candidate documents, select the document that best matches the query.\n\nQuery:\n{query}\n\nDocument A:\n{a}\n\nDocument B:\n{b}\n\nOutput only one line in this exact format:\nFinal Answer: A or B'''


def normalize(value):
    return ' '.join(str(value or '').split())


def key_hash(*values):
    s = '\x1e'.join(normalize(v).casefold() for v in values)
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def bool_label(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().casefold()
        if v in ('true', '1', 'relevant', 'yes', 'positive'):
            return True
        if v in ('false', '0', 'irrelevant', 'no', 'negative'):
            return False
    raise ValueError(f'Unsupported explicit relevance label: {value!r}')


def load_jsonl(path):
    with open(path, encoding='utf-8') as stream:
        for line_no, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'Invalid JSON at {path}:{line_no}') from exc


def write_jsonl(path, records):
    with path.open('w', encoding='utf-8') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')


def example(row, positive_is_a, name):
    a, b = (row['positive'], row['negative']) if positive_is_a else (row['negative'], row['positive'])
    gold = 'A' if positive_is_a else 'B'
    query = f"{row['query']}\n\nRelevance instructions:\n{row['instruction']}"
    return {
        'sample_id': name,
        'prompt': [{'role': 'user', 'content': PROMPT.format(query=query, a=a, b=b)}],
        'completion': [{'role': 'assistant', 'content': f'Final Answer: {gold}'}],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', default='data/followir/train.jsonl')
    ap.add_argument('--output-dir', default='data/ft2_followir')
    ap.add_argument('--protected-pairs', default='data/p0_pairs.jsonl')
    ap.add_argument('--also-protect-pairs', action='append', default=[])
    ap.add_argument('--val-ratio', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if not 0 < args.val_ratio < 1:
        ap.error('val-ratio must be between 0 and 1')
    source = Path(args.source)
    if not source.is_file():
        ap.error(f'Missing {source}; download the official FollowIR train.jsonl first')

    protected_docs = set()
    protected_keys = set()
    protected_paths = [path for path in [args.protected_pairs, *args.also_protect_pairs] if path]
    for path in protected_paths:
        protected = Path(path)
        if not protected.is_file():
            ap.error(f'Protected MultiConIR test file missing: {protected}')
        for test in load_jsonl(protected):
            for field in ('positive', 'hard_negative'):
                if test.get(field):
                    protected_docs.add(key_hash(test[field]))
            protected_keys.add(key_hash(test.get('query', test.get('query10', ''))))

    groups = defaultdict(lambda: {True: [], False: [], 'query': '', 'instruction': ''})
    counts = Counter()
    for row in load_jsonl(source):
        counts['source_rows'] += 1
        for field in ('query', 'instruction', 'document', 'label'):
            if field not in row:
                raise ValueError(f"Source missing field {field}: {row.get('id', '?')}")
        q, inst, doc = [normalize(row[field]) for field in ('query', 'instruction', 'document')]
        if not all((q, inst, doc)):
            counts['empty_required_fields'] += 1
            continue
        label = bool_label(row['label'])
        # Exact normalized matches; conservative check (not proof of no semantic overlap).
        if key_hash(doc) in protected_docs or key_hash(q) in protected_keys:
            counts['filtered_protected_exact_overlap'] += 1
            continue
        k = key_hash(q, inst)
        g = groups[k]
        g['query'] = q
        g['instruction'] = inst
        g[label].append(doc)
        counts['source_rows_eligible'] += 1

    pairs = []
    groups_with_both = 0
    for key in sorted(groups):
        group = groups[key]
        pos = list(dict.fromkeys(group[True]))
        neg = list(dict.fromkeys(group[False]))
        if not pos or not neg:
            counts['unpaired_query_groups'] += 1
            continue
        groups_with_both += 1
        # One pair per query to avoid over-weighting topics with many documents.
        # Stable deterministic choice avoids inventing a new negative.
        choice = random.Random(f'{args.seed}:{key}')
        p, n = choice.choice(pos), choice.choice(neg)
        if key_hash(p) == key_hash(n):
            counts['identical_docs_skipped'] += 1
            continue
        pairs.append({'key': key, 'query': group['query'],
                      'instruction': group['instruction'], 'positive': p, 'negative': n})

    report = {'source': str(source), 'seed': args.seed,
              'val_ratio': args.val_ratio, 'pairing_policy': 'opposite labels for same query AND same instruction',
              'protected_test': args.protected_pairs, 'additional_protected_pairs': args.also_protect_pairs,
              'source_counts': dict(counts),
              'query_groups': len(groups), 'groups_with_both_labels': groups_with_both,
              'pairable_groups': len(pairs)}

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    if len(pairs) < 2:
        (outdir / 'split_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        raise SystemExit('Not enough same-query positive/negative pairs. See split_report.json. '
                         'Do NOT pair documents from unrelated queries; use a binary relevance SFT instead.')

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    nval = max(1, min(len(pairs)-1, round(len(pairs)*args.val_ratio)))
    val_pairs, train_pairs = pairs[:nval], pairs[nval:]
    train = []
    for r in train_pairs:
        for order in (True, False):
            train.append(example(r, order, f"FollowIR_{r['key'][:12]}_{'A' if order else 'B'}"))
    rng.shuffle(train)
    val = [example(r, bool(rng.getrandbits(1)), f"FollowIR_{r['key'][:12]}") for r in val_pairs]
    write_jsonl(outdir/'train.jsonl', train)
    write_jsonl(outdir/'val.jsonl', val)
    report.update({'train_source_pairs': len(train_pairs), 'val_source_pairs': len(val_pairs),
                   'train_examples': len(train), 'val_examples': len(val),
                   'cross_split_query_overlap': len({r['key'] for r in train_pairs} & {r['key'] for r in val_pairs})})
    (outdir/'split_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    print(f'Output: {outdir}/train.jsonl, {outdir}/val.jsonl')

if __name__ == '__main__':
    main()
