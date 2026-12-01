#!/usr/bin/env python3
"""Run the released Task 1 BM25 scorer and compare to EMNLP Table 2."""

import argparse
import contextlib
import csv
import importlib.util
import json
import os
import statistics
import time
from pathlib import Path

from p0_multiconir import DOMAINS

PAPER_WR = (28.59, 34.00, 33.14, 36.53, 37.38, 37.95, 38.08, 38.41, 38.86, 39.87)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, default=Path('MultiConIR'))
    parser.add_argument('--outdir', type=Path, required=True)
    args = parser.parse_args()

    scorer_path = args.upstream / 'evaluation/models/BM25/BM25.py'
    spec = importlib.util.spec_from_file_location('upstream_bm25', scorer_path)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    args.outdir.mkdir(parents=True, exist_ok=False)
    scorer.target_directory = str(args.outdir)

    by_domain = {}
    start = time.perf_counter()
    for domain in DOMAINS:
        source = args.upstream / 'datasets/Task1' / f'{domain}_Task1.csv'
        print(f'Running released BM25 on {domain}', flush=True)
        with open(os.devnull, 'w') as quiet, contextlib.redirect_stdout(quiet):
            scorer.bm25_task1(source)

        with (args.outdir / f'{source.stem}_bm25_task1.csv').open(newline='') as handle:
            scores = list(csv.DictReader(handle))
        cells = {}
        for k in range(1, 11):
            # Upstream output names the negative HN1 even when its input is HN{k}.
            pairs = [(float(row[f'Query{k}_Positive']), float(row[f'Query{k}_HN1'])) for row in scores]
            wins = sum(positive > negative for positive, negative in pairs)
            ties = sum(positive == negative for positive, negative in pairs)
            cells[k] = {'wins': wins, 'ties': ties, 'total': len(pairs),
                        'win_rate_pct': 100 * wins / len(pairs)}
        by_domain[domain] = cells

    comparison = []
    print('k  Paper (%)  Replication (%)  Difference (pp)')
    for k, paper in enumerate(PAPER_WR, 1):
        reproduced = statistics.mean(cells[k]['win_rate_pct'] for cells in by_domain.values())
        comparison.append({'k': k, 'paper_wr_pct': paper, 'reproduced_wr_pct': reproduced,
                           'difference_pp': reproduced - paper})
        print(f'{k:>2} {paper:>9.2f} {reproduced:>16.2f} {reproduced - paper:>16.2f}')

    report = {'paper': 'https://aclanthology.org/2025.findings-emnlp.726/', 'paper_table': 2,
              'pairing': 'Query{k} vs Positive and HN{k} from released Task1 CSVs',
              'metric': 'strict positive score > negative score, macro average over five domains',
              'elapsed_seconds': time.perf_counter() - start,
              'comparison': comparison, 'by_domain': by_domain}
    (args.outdir / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
