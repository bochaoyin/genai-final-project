#!/usr/bin/env python3
"""Measure vLLM request latency on isolated MultiConIR complexity levels."""

import argparse
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from eval_complexity import MAX_NEW_TOKENS, PROMPTS, prepare_inputs


def timing_snapshot(model):
    names = ('vllm:e2e_request_latency_seconds', 'vllm:time_to_first_token_seconds')
    metrics = model.get_metrics()
    return [(sum(metric.count for metric in metrics if metric.name == name),
             sum(metric.sum for metric in metrics if metric.name == name)) for name in names]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--outdir', type=Path, required=True)
    parser.add_argument('--model', default='models/Qwen2.5-7B-Instruct')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--warmup-requests', type=int, default=16)
    parser.add_argument('--max-model-len', type=int, default=8192)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.85)
    args = parser.parse_args()
    if args.batch_size < 1 or not 1 <= args.warmup_requests <= args.batch_size:
        parser.error('Require 1 <= warmup-requests <= batch-size')

    content = args.pairs.read_bytes()
    levels = defaultdict(list)
    for line in content.splitlines():
        if line.strip():
            row = json.loads(line)
            levels[row['k']].append(row)
    if not levels:
        raise ValueError('No input pairs')
    groups = [{(row['domain'], row['group_id'], row['gold']) for row in rows}
              for rows in levels.values()]
    if any(group != groups[0] or len(group) != len(rows)
           for group, rows in zip(groups, levels.values(), strict=True)):
        raise ValueError('Every level must contain the same uniquely identified groups and candidate orders')

    import torch
    from transformers import AutoTokenizer, __version__ as transformers_version
    from vllm import LLM, SamplingParams, __version__ as vllm_version

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False, local_files_only=True)
    prepared = {(k, prompt): prepare_inputs(levels[k], prompt, tokenizer, args.max_model_len, False)
                for k in sorted(levels) for prompt in PROMPTS}
    args.outdir.mkdir(parents=True, exist_ok=False)
    config = {'model': args.model, 'gpu': torch.cuda.get_device_name(), 'dtype': 'bfloat16',
              'torch': torch.__version__, 'transformers': transformers_version, 'vllm': vllm_version,
              'pairs_sha256': hashlib.sha256(content).hexdigest(), 'batch_size': args.batch_size,
              'max_model_len': args.max_model_len, 'gpu_memory_utilization': args.gpu_memory_utilization,
              'warmup_requests_per_cell': args.warmup_requests, 'prefix_caching': False,
              'max_output_tokens': MAX_NEW_TOKENS, 'temperature': 0,
              'domains': dict(Counter(row['domain'] for row in next(iter(levels.values())))),
              'levels': sorted(levels)}
    (args.outdir / 'config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')

    model = LLM(model=args.model, dtype='bfloat16', trust_remote_code=False,
                max_model_len=args.max_model_len, max_num_seqs=args.batch_size,
                gpu_memory_utilization=args.gpu_memory_utilization,
                enable_prefix_caching=False, disable_log_stats=False)

    results = []
    for (k, prompt), inputs in prepared.items():
        print(f'k={k} {prompt}: {len(inputs)} timed requests', flush=True)
        requests = [{'prompt_token_ids': ids} for _, _, ids in inputs]
        params = SamplingParams(temperature=0, max_tokens=MAX_NEW_TOKENS[prompt])
        warmup_start = (len(requests) - min(len(requests), args.warmup_requests)) // 2
        model.generate(requests[warmup_start:warmup_start + args.warmup_requests], params, use_tqdm=False)
        before = timing_snapshot(model)
        wall_seconds, batch_times, output_tokens = 0.0, [], 0
        for offset in range(0, len(requests), args.batch_size):
            batch = requests[offset:offset + args.batch_size]
            start = time.perf_counter()
            outputs = model.generate(batch, params, use_tqdm=False)
            elapsed = time.perf_counter() - start
            if len(outputs) != len(batch) or any(not output.finished for output in outputs):
                raise RuntimeError('vLLM returned incomplete requests')
            wall_seconds += elapsed
            output_tokens += sum(len(output.outputs[0].token_ids) for output in outputs)
            batch_times.append({'requests': len(batch), 'wall_seconds': elapsed})

        after = timing_snapshot(model)
        count = len(requests)
        means = []
        for (old_count, old_sum), (new_count, new_sum) in zip(before, after, strict=True):
            if new_count - old_count != count or new_sum <= old_sum:
                raise RuntimeError(f'Incomplete vLLM timing metrics for k={k} {prompt}')
            means.append((new_sum - old_sum) / count)
        result = {'k': k, 'prompt': prompt, 'requests': count, 'mean_e2e_seconds': means[0],
                  'mean_ttft_seconds': means[1], 'total_wall_seconds': wall_seconds,
                  'requests_per_second': count / wall_seconds, 'output_tokens': output_tokens}
        results.append(result)
        (args.outdir / f'k{k}_{prompt}.json').write_text(
            json.dumps(result | {'batches': batch_times}, indent=2) + '\n', encoding='utf-8')
        csv_path = args.outdir / 'latency.csv'
        temporary = csv_path.with_suffix('.tmp')
        with temporary.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=result.keys())
            writer.writeheader()
            writer.writerows(results)
        temporary.replace(csv_path)
        print(f'k={k} {prompt}: mean e2e={means[0]:.3f}s, TTFT={means[1]:.3f}s, '
              f'total={wall_seconds:.2f}s', flush=True)


if __name__ == '__main__':
    main()
