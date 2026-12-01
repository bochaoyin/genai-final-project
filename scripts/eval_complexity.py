#!/usr/bin/env python3
"""Evaluate the frozen P0/P1/P2 prompts on matched MultiConIR pairs."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

from eval_multiconir_lora import ANSWER_RE, PROMPTS

MAX_NEW_TOKENS = {'p0': 24, 'p1': 24, 'p2': 512}


def prepare_inputs(rows, strategy, tokenizer, max_model_len, swap):
    inputs = []
    for row in rows:
        positive_a = (row['gold'] == 'A') != swap
        positive, negative = row['positive'], row['hard_negative']
        a, b = (positive, negative) if positive_a else (negative, positive)
        prompt = PROMPTS[strategy].format(query=row['query'], a=a, b=b)
        rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                                                  tokenize=False, add_generation_prompt=True)
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        if len(ids) + MAX_NEW_TOKENS[strategy] > max_model_len:
            raise ValueError(f'{row["sample_id"]}/{strategy}: prompt + output exceeds {max_model_len} tokens')
        inputs.append((row, 'A' if positive_a else 'B', ids))
    return sorted(inputs, key=lambda item: len(item[2]))


def summarize(predictions):
    cells = defaultdict(lambda: {'total': 0, 'correct': 0, 'invalid': 0, 'output_tokens': 0})
    for row in predictions:
        for domain in (row['domain'], 'all'):
            cell = cells[(row['k'], domain)]
            cell['total'] += 1
            cell['correct'] += row['correct']
            cell['invalid'] += row['prediction'] is None
            cell['output_tokens'] += row['output_tokens']
    return [{'k': k, 'domain': domain, **cell, 'win_rate': cell['correct'] / cell['total']}
            for (k, domain), cell in sorted(cells.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--outdir', type=Path, required=True)
    parser.add_argument('--model', default='models/Qwen2.5-7B-Instruct')
    parser.add_argument('--lora', help='Evaluate a local LoRA adapter; default is the frozen base')
    parser.add_argument('--prompts', nargs='+', choices=tuple(PROMPTS), default=list(PROMPTS))
    parser.add_argument('--backend', choices=('transformers', 'vllm'), default='transformers')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-model-len', type=int, default=8192)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.75)
    parser.add_argument('--groups-per-domain', type=int, help='Use the first N already assigned groups per domain')
    parser.add_argument('--swap', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.batch_size < 1 or len(set(args.prompts)) != len(args.prompts):
        parser.error('batch size must be positive and prompts must be distinct')
    if args.groups_per_domain is not None and args.groups_per_domain < 1:
        parser.error('groups-per-domain must be positive')

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    content = args.pairs.read_bytes()
    rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    if not rows or len({row['sample_id'] for row in rows}) != len(rows):
        raise ValueError('Pair file must contain uniquely identified rows')
    if args.groups_per_domain is not None:
        groups = defaultdict(dict)
        for row in rows:
            groups[row['domain']][row['group_id']] = None
        if any(len(domain_groups) < args.groups_per_domain for domain_groups in groups.values()):
            raise ValueError('The requested subset exceeds the source groups in a domain')
        subset = {group for domain_groups in groups.values()
                  for group in list(domain_groups)[:args.groups_per_domain]}
        rows = [row for row in rows if row['group_id'] in subset]
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False, local_files_only=True)
    tokenizer.padding_side = 'left'
    prepared = {strategy: prepare_inputs(rows, strategy, tokenizer, args.max_model_len, args.swap)
                for strategy in args.prompts}
    for strategy, inputs in prepared.items():
        print(f'{strategy}: {len(inputs)} pairs, longest prompt {len(inputs[-1][2])} tokens', flush=True)
    if args.dry_run:
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('A CUDA GPU with BF16 support is required')

    config = {'model': args.model, 'lora': args.lora, 'backend': args.backend, 'swap': args.swap,
              'batch_size': args.batch_size, 'max_model_len': args.max_model_len,
              'gpu_memory_utilization': args.gpu_memory_utilization, 'dtype': 'bfloat16',
              'pairs_sha256': hashlib.sha256(content).hexdigest(), 'torch': torch.__version__,
              'transformers': transformers.__version__, 'gpu': torch.cuda.get_device_name()}
    if args.groups_per_domain is not None:
        config['groups_per_domain'] = args.groups_per_domain
    if args.backend == 'vllm':
        from vllm import LLM, SamplingParams, __version__ as vllm_version
        from vllm.lora.request import LoRARequest

        config['vllm'] = vllm_version
        model = LLM(model=args.model, max_model_len=args.max_model_len, dtype='bfloat16',
                    gpu_memory_utilization=args.gpu_memory_utilization, trust_remote_code=False,
                    max_num_seqs=args.batch_size, enable_lora=bool(args.lora), max_lora_rank=16)
        adapter = LoRARequest('adapter', 1, args.lora) if args.lora else None

        def generate(ids, max_tokens):
            outputs = model.generate([{'prompt_token_ids': ids_} for ids_ in ids],
                                     SamplingParams(temperature=0, max_tokens=max_tokens),
                                     lora_request=adapter, use_tqdm=False)
            return [(item.outputs[0].text.strip(), len(item.outputs[0].token_ids)) for item in outputs]

    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, attn_implementation='sdpa', device_map={'': 0},
            trust_remote_code=False, local_files_only=True).eval()
        if args.lora:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, args.lora).eval()
        stop_ids = model.generation_config.eos_token_id
        stop_ids = {stop_ids} if isinstance(stop_ids, int) else set(stop_ids)

        def generate(ids, max_tokens):
            encoded = tokenizer.pad({'input_ids': ids}, padding=True, return_tensors='pt').to('cuda')
            with torch.inference_mode():
                output = model.generate(**encoded, max_new_tokens=max_tokens, do_sample=False,
                                        temperature=None, top_p=None, top_k=None,
                                        pad_token_id=tokenizer.pad_token_id)
            generated = output[:, encoded.input_ids.shape[1]:].tolist()
            result = []
            for tokens in generated:
                end = next((i + 1 for i, token in enumerate(tokens) if token in stop_ids), len(tokens))
                result.append((tokenizer.decode(tokens[:end], skip_special_tokens=True).strip(), end))
            return result

    args.outdir.mkdir(parents=True, exist_ok=args.resume)
    for strategy, inputs in prepared.items():
        run_config = config | {'strategy': strategy, 'template': PROMPTS[strategy],
                               'max_new_tokens': MAX_NEW_TOKENS[strategy], 'do_sample': False}
        config_file = args.outdir / f'{strategy}_config.json'
        predictions_file = args.outdir / f'{strategy}_predictions.jsonl'
        if config_file.exists() and json.loads(config_file.read_text(encoding='utf-8')) != run_config:
            raise ValueError(f'Cannot resume with a different configuration: {config_file}')
        old = predictions_file.read_text(encoding='utf-8').splitlines() if predictions_file.exists() else []
        predictions = [json.loads(line) for line in old]
        completed = {row['sample_id'] for row in predictions}
        if len(completed) != len(predictions) or not completed <= {item[0]['sample_id'] for item in inputs}:
            raise ValueError('Unexpected IDs in resumed predictions')
        config_file.write_text(json.dumps(run_config, indent=2) + '\n', encoding='utf-8')
        pending = [item for item in inputs if item[0]['sample_id'] not in completed]
        started = time.monotonic()
        prior_time = sum(row['batch_seconds_per_pair'] for row in predictions)
        with predictions_file.open('a', encoding='utf-8') as handle:
            for begin in range(0, len(pending), args.batch_size):
                batch = pending[begin:begin + args.batch_size]
                batch_start = time.monotonic()
                outputs = generate([ids for _, _, ids in batch], MAX_NEW_TOKENS[strategy])
                seconds_per_pair = (time.monotonic() - batch_start) / len(batch)
                for (row, gold, ids), (raw, tokens) in zip(batch, outputs, strict=True):
                    matches = ANSWER_RE.findall(raw)
                    prediction = matches[0].upper() if len(matches) == 1 else None
                    record = {key: row[key] for key in ('sample_id', 'group_id', 'domain', 'k')}
                    record.update(gold=gold, prediction=prediction, correct=prediction == gold,
                                  raw_output=raw, input_tokens=len(ids), output_tokens=tokens,
                                  batch_seconds_per_pair=seconds_per_pair)
                    handle.write(json.dumps(record, ensure_ascii=False) + '\n')
                    predictions.append(record)
                handle.flush()
                if begin // args.batch_size % 10 == 0 or len(predictions) == len(inputs):
                    print(f'{strategy}: {len(predictions)}/{len(inputs)}', flush=True)
        summary = {'strategy': strategy, 'inference_elapsed_seconds': prior_time + time.monotonic() - started,
                   'results': summarize(predictions)}
        (args.outdir / f'{strategy}_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
