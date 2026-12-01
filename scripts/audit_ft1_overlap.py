#!/usr/bin/env python3
"""Audit exact and five-word shingle overlap across FT-1 and final Task 1."""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from p0_multiconir import DOMAINS
from train_ft1_lora import read_jsonl


def document_shingles(documents):
    result = {}
    for text, key in documents.items():
        words = re.findall(r'\w+', text.casefold())
        result[key] = set(zip(words, words[1:], words[2:], words[3:], words[4:]))
    return result


def shingle_matches(fitting, heldout, threshold):
    frequencies = Counter(shingle for collection in (fitting, heldout)
                          for values in collection.values() for shingle in values)

    def prefix(values):
        # At this threshold, qualifying sets must share a shingle in their
        # globally ordered prefixes. Verify the exact score for every candidate.
        length = len(values) - math.ceil(threshold * len(values)) + 1
        return sorted(values, key=lambda value: (frequencies[value], value))[:length]

    index = defaultdict(set)
    for key, values in fitting.items():
        for shingle in prefix(values):
            index[shingle].add(key)

    matches = []
    for key, test_values in heldout.items():
        candidates = set().union(*(index.get(shingle, ()) for shingle in prefix(test_values)))
        for other in sorted(candidates):
            fit_values = fitting[other]
            if min(len(test_values), len(fit_values)) < threshold * max(len(test_values), len(fit_values)):
                continue
            common = len(test_values & fit_values)
            similarity = common / (len(test_values) + len(fit_values) - common)
            if similarity >= threshold:
                matches.append({'fit': other, 'heldout': key, 'five_word_jaccard': similarity})
    return sorted(matches, key=lambda row: -row['five_word_jaccard'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('MultiConIR/datasets/Task1'))
    parser.add_argument('--ft1', type=Path, default=Path('data/ft1_task1'))
    parser.add_argument('--pairs', type=Path, default=Path('data/final_task1/pairs.jsonl'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--threshold', type=float, default=0.85)
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error('threshold must be within (0, 1]')

    fitting_ids = {row['sample_id'] for split in ('train', 'val')
                   for row in read_jsonl(args.ft1 / f'{split}.jsonl')}
    if not fitting_ids:
        raise ValueError('Missing FT-1 sample IDs')
    fitting = {}
    found = set()
    for domain in DOMAINS:
        with (args.source / f'{domain}_Task1.csv').open(encoding='utf-8-sig', newline='') as handle:
            for i, row in enumerate(csv.DictReader(handle)):
                key = f'{domain}_{i}'
                if key in fitting_ids:
                    found.add(key)
                    for column in ('Positive', 'HN1'):
                        fitting.setdefault(' '.join(row[column].split()), f'{key}/{column}')
    if found != fitting_ids:
        raise ValueError(f'Could not identify {len(fitting_ids - found)} FT-1 source groups')
    heldout = {}
    for row in read_jsonl(args.pairs):
        for column in ('positive', 'hard_negative'):
            heldout.setdefault(' '.join(row[column].split()), f"{row['sample_id']}/{column}")
    if not heldout:
        raise ValueError('Missing evaluation pairs')

    exact = sorted((fitting[doc], heldout[doc]) for doc in fitting.keys() & heldout.keys())
    fit_shingles = document_shingles(fitting)
    test_shingles = document_shingles(heldout)
    near = shingle_matches(fit_shingles, test_shingles, args.threshold)
    report = {'fit_and_validation_distinct_documents': len(fitting),
              'final_distinct_documents': len(heldout), 'exact_whitespace_normalized_overlaps': exact,
              'near_duplicate_threshold': args.threshold, 'near_duplicates': near,
              'short_texts_without_five_word_shingles': sum(not x for x in (*fit_shingles.values(),
                                                                          *test_shingles.values()))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Fit/val docs {len(fitting)}, final docs {len(heldout)}, exact {len(exact)}, near {len(near)}')


if __name__ == '__main__':
    main()
