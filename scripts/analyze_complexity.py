#!/usr/bin/env python3
"""Compare matched prompt predictions with stratified paired bootstrap intervals."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_run(folder, prompt):
    path = folder / f'{prompt}_predictions.jsonl'
    with path.open(encoding='utf-8') as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    indexed = {(row['domain'], row['group_id'], row['k']): row for row in rows}
    if not rows or len(indexed) != len(rows):
        raise ValueError(f'Missing or duplicate predictions in {path}')
    return indexed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--swap-run', type=Path)
    parser.add_argument('--adapter-run', type=Path, help='Compare an adapter P1 run with the frozen P1 run')
    parser.add_argument('--outdir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    prompts = ('p0', 'p1', 'p2')
    original = {p: read_run(args.run, p) for p in prompts}
    comparisons = [('p1', 'p0'), ('p2', 'p1')]
    if args.adapter_run:
        original['adapter_p1'] = read_run(args.adapter_run, 'p1')
        comparisons.append(('adapter_p1', 'p1'))
    keys = original['p0'].keys()
    if any(run.keys() != keys for run in original.values()):
        raise ValueError('All prompts must have complete, identical sample sets')
    if any(any(run[key]['gold'] != original['p0'][key]['gold'] for key in keys)
           for run in original.values()):
        raise ValueError('Gold positions differ between prompts')

    groups = defaultdict(set)
    levels = sorted({key[2] for key in keys})
    for domain, group, _ in keys:
        groups[domain].add(group)
    if len(keys) != len(levels) * sum(map(len, groups.values())):
        raise ValueError('Every source group must have the same query levels')

    rng = np.random.default_rng(args.seed)
    n_boot = 10_000
    intervals = []
    for left, right in comparisons:
        observed = []
        bootstrapped = []
        for domain in sorted(groups):
            delta = np.array([[int(original[left][domain, group, k]['correct']) -
                              int(original[right][domain, group, k]['correct']) for k in levels]
                             for group in sorted(groups[domain])])
            # Resample source groups within domain and retain all levels together.
            indices = rng.integers(len(delta), size=(n_boot, len(delta)))
            observed.append(delta)
            bootstrapped.append(delta[indices].sum(axis=1))
        all_deltas = np.concatenate(observed)
        estimates = np.sum(bootstrapped, axis=0) / len(all_deltas)
        for i, k in enumerate(levels):
            low, high = np.percentile(estimates[:, i], [2.5, 97.5])
            intervals.append({'comparison': f'{left}-{right}', 'k': k, 'pairs': len(all_deltas),
                              'delta_pp': 100 * all_deltas[:, i].mean(), 'lower_95_pp': 100 * low,
                              'upper_95_pp': 100 * high})
        low, high = np.percentile(estimates.mean(axis=1), [2.5, 97.5])
        intervals.append({'comparison': f'{left}-{right}', 'k': 'all', 'pairs': all_deltas.size,
                          'delta_pp': 100 * all_deltas.mean(), 'lower_95_pp': 100 * low,
                          'upper_95_pp': 100 * high})

    position_rows = []
    if args.swap_run:
        for prompt in prompts:
            swapped = read_run(args.swap_run, prompt)
            run = original[prompt]
            if not swapped.keys() <= keys or any(swapped[key]['gold'] == run[key]['gold'] for key in swapped):
                raise ValueError('Swapped run must contain a subset of pairs with inverted gold positions')
            for k in sorted({key[2] for key in swapped}):
                matched = [(run[key], swapped[key]) for key in swapped if key[2] == k]
                valid = [(a, b) for a, b in matched if a['prediction'] and b['prediction']]
                position_rows.append({'prompt': prompt, 'k': k, 'pairs': len(matched),
                                      'both_valid': len(valid), 'same_document': sum(
                                          a['prediction'] != b['prediction'] for a, b in valid),
                                      'original_wins': sum(a['correct'] for a, _ in matched),
                                      'swapped_wins': sum(b['correct'] for _, b in matched)})

    args.outdir.mkdir(parents=True, exist_ok=False)
    for filename, rows in (('paired_intervals.csv', intervals), ('position_bias.csv', position_rows)):
        if rows:
            with (args.outdir / filename).open('w', encoding='utf-8', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
    print(f'Wrote paired estimates from {len(keys)} pairs per prompt')


if __name__ == '__main__':
    main()
