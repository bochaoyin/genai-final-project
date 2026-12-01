#!/usr/bin/env python3
"""Build matched MultiConIR Task 1 prompts from original benchmark rows."""

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

from p0_multiconir import DOMAINS
from prepare_ft1 import digest, jsonl_write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('MultiConIR/datasets/Task1'))
    parser.add_argument('--outdir', type=Path, required=True)
    parser.add_argument('--split', choices=('diagnostic', 'heldout'), required=True)
    parser.add_argument('--levels', type=int, nargs='+', choices=range(1, 11), default=[1, 4, 7, 10])
    parser.add_argument('--per-domain', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if len(set(args.levels)) != len(args.levels) or args.per_domain < 1:
        parser.error('levels must be distinct and per-domain must be positive')

    source_files = {}
    all_rows = {}
    all_documents = {}
    for domain in DOMAINS:
        path = args.source / f'{domain}_Task1.csv'
        source_files[domain] = hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        with path.open(encoding='utf-8-sig', newline='') as handle:
            all_rows[domain] = list(csv.DictReader(handle))
        all_documents[domain] = [
            {digest(row[col]) for col in ('Positive', *(f'HN{k}' for k in range(1, 11)))}
            for row in all_rows[domain]
        ]

    # Midway used rows [0:100] per domain. Exclude all their document variants.
    blocked = set().union(*(docs for domain in DOMAINS for docs in all_documents[domain][:100]))
    rng = random.Random(args.seed)
    orientation_rng = random.Random(args.seed)
    manifest = []
    pairs = []
    for domain in DOMAINS:
        if args.split == 'diagnostic':
            candidates = list(range(min(100, len(all_rows[domain]))))
        else:
            candidates = list(range(100, len(all_rows[domain])))
            rng.shuffle(candidates)

        selected = 0
        for source_index in candidates:
            if selected == args.per_domain:
                break
            docs = all_documents[domain][source_index]
            if args.split == 'heldout' and docs.intersection(blocked):
                continue
            blocked.update(docs)
            row = all_rows[domain][source_index]
            group_id = f'{domain}_{source_index}'
            gold = 'A' if orientation_rng.getrandbits(1) else 'B'
            manifest.append({'group_id': group_id, 'domain': domain, 'source_row': source_index,
                             'gold': gold, 'document_hashes': sorted(docs)})
            for k in args.levels:
                query, positive, negative = (row[col].replace('\r\n', '\n').strip()
                                             for col in (f'Query{k}', 'Positive', f'HN{k}'))
                if not all((query, positive, negative)) or digest(positive) == digest(negative):
                    raise ValueError(f'Invalid source pair: {group_id}, k={k}')
                pairs.append({'sample_id': f'{group_id}_k{k}', 'group_id': group_id, 'domain': domain,
                              'k': k, 'query': query, 'positive': positive,
                              'hard_negative': negative, 'gold': gold})
            selected += 1
        if selected != args.per_domain:
            raise ValueError(f'{domain}: only {selected} eligible groups, need {args.per_domain}')

    args.outdir.mkdir(parents=True, exist_ok=False)
    jsonl_write(args.outdir / 'pairs.jsonl', pairs)
    jsonl_write(args.outdir / 'groups.jsonl', manifest)
    report = {'split': args.split, 'levels': args.levels, 'per_domain': args.per_domain,
              'seed': args.seed, 'groups': len(manifest), 'pairs': len(pairs),
              'source_sha256_with_lf_endings': source_files, 'pairing': 'Query{k}/Positive/HN{k}',
              'diagnostic_pairing_at_k10': 'Midway used HN1 instead of HN10'}
    (args.outdir / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'{args.split}: {len(manifest)} groups, {len(pairs)} pairs, k={args.levels}')


if __name__ == '__main__':
    main()
