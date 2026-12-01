#!/usr/bin/env python3
"""Evaluate a binary FollowIR LoRA on MultiConIR 500 pairs.

For each candidate document, compute conditional Yes/No next-token logits from
exactly the same binary relevance chat prompt used in training. Rank candidates
by Yes-vs-No log-odds (not generated A/B strings). No silent truncation.
This changes the inference method; use the separate original P0/P1/P2 evaluator
for an apples-to-apples comparison of the original A/B prompting strategy.
"""
import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

# Same as in prepare_ft2_binary.py, duplicated to keep single-file execution.
BINARY_PROMPT = """You are judging whether a document satisfies an information-retrieval query. Follow the relevance instructions carefully.

Query:
{query}

Relevance instructions:
{instruction}

Document:
{document}

Answer with exactly one word: Yes or No."""

TEST_INSTRUCTION = "Treat every condition stated in the query as required. A violation of a specific condition means the document is not fully relevant."
DOMAINS = ('Books', 'Movies', 'People', 'Medical Case', 'Legal Document')


def load_pairs(path, limit, seed):
    groups = defaultdict(list)
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            domain = row['domain']
            if domain not in DOMAINS:
                raise ValueError(f'Unknown domain {domain!r}')
            if len(groups[domain]) < limit:
                if not row['query10'].strip() or not row['positive'].strip() or not row['hard_negative'].strip():
                    raise ValueError(f'Empty text at {row.get("sample_id")}')
                groups[domain].append(row)
    if any(len(groups[d]) < limit for d in DOMAINS):
        raise ValueError(f'Not enough pairs: { {d:len(groups[d]) for d in DOMAINS} }')
    rng = random.Random(seed)
    output = []
    for domain in DOMAINS:
        for row in groups[domain]:
            positive_is_a = bool(rng.getrandbits(1))
            a, b = (row['positive'], row['hard_negative']) if positive_is_a else (row['hard_negative'], row['positive'])
            output.append({'domain':domain,'sample_id':row['sample_id'],
                           'query':row['query10'],'a':a,'b':b,
                           'gold':'A' if positive_is_a else 'B'})
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='models/Qwen2.5-7B-Instruct')
    p.add_argument('--lora', default='checkpoints/ft2_binary_lora')
    p.add_argument('--base', action='store_true', help='Run the identical scoring procedure on frozen Qwen')
    p.add_argument('--pairs', default='data/p0_pairs.jsonl')
    p.add_argument('--outdir', default='results/ft2_binary_score_500')
    p.add_argument('--per-domain', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--max-model-len', type=int, default=8192)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--test-instruction', default=TEST_INSTRUCTION)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    if args.batch_size < 1 or args.max_model_len < 2:
        p.error('batch-size must be >= 1 and max-model-len >= 2')
    pairs = load_pairs(args.pairs, args.per_domain, args.seed)
    if args.dry_run:
        print(f'{len(pairs)} pairs; first ID={pairs[0]["sample_id"]} gold={pairs[0]["gold"]}')
        print(BINARY_PROMPT.format(query=pairs[0]['query'],instruction=args.test_instruction,document=pairs[0]['a'])[:1200])
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is unavailable')
    lora = None if args.base else args.lora
    if lora and not (Path(lora)/'adapter_config.json').exists():
        raise SystemExit(f'Missing LoRA adapter in {args.lora}')

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'left'
    # Match the exact first assistant token supervised in training.
    yes_ids = tok.encode('Yes', add_special_tokens=False)
    no_ids = tok.encode('No', add_special_tokens=False)
    if len(yes_ids) != 1 or len(no_ids) != 1 or yes_ids == no_ids:
        raise SystemExit(f'Yes/No must each be distinct single tokens, got {yes_ids} vs {no_ids}. '
                         'Multi-token labels require sequence-level scoring.')
    yes_id, no_id = yes_ids[0], no_ids[0]
    print(f'Label IDs: Yes={yes_id} No={no_id}', flush=True)

    # Prompt preflight on CPU, before allocating GPU model.
    sample_prompts = []
    longest = (0, '')
    for row in pairs:
        for side in ('a', 'b'):
            text = BINARY_PROMPT.format(query=row['query'], instruction=args.test_instruction, document=row[side])
            rendered = tok.apply_chat_template([{'role':'user','content':text}], tokenize=False, add_generation_prompt=True)
            length = len(tok.encode(rendered, add_special_tokens=False))
            if length > longest[0]:
                longest = (length, row['sample_id'])
            if length + 1 > args.max_model_len:
                raise ValueError(f'{row["sample_id"]}/{side}: {length} prompt tokens + 1 > {args.max_model_len}')
            sample_prompts.append(rendered)
    print(f'{len(sample_prompts)} document judgments; longest={longest}', flush=True)
    print('Loading Qwen' + (' + binary LoRA ...' if lora else ' ...'), flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation='sdpa',
        trust_remote_code=False, low_cpu_mem_usage=True
    ).to('cuda')
    if lora:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, lora, is_trainable=False)
    model.eval()

    # Store logit differences, not full-vocabulary probabilities. Scores may be
    # compared across docs because the same candidate labels and template are used.
    scores = []
    started = time.monotonic()
    with torch.inference_mode():
        for begin in range(0, len(sample_prompts), args.batch_size):
            batch = sample_prompts[begin:begin+args.batch_size]
            encoded = tok(batch, add_special_tokens=False, padding=True, return_tensors='pt')
            encoded = {k:v.to('cuda') for k,v in encoded.items()}
            result = model(**encoded, use_cache=False, logits_to_keep=1).logits[:, -1, :]
            delta = (result[:, yes_id].float()-result[:, no_id].float()).cpu().tolist()
            scores.extend(delta)
            if (begin // args.batch_size + 1) % 20 == 0 or begin + len(batch) == len(sample_prompts):
                print(f'Scored {begin+len(batch)}/{len(sample_prompts)}', flush=True)
    if len(scores) != 2*len(pairs):
        raise RuntimeError('Incomplete inference results')

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir/'config.json').write_text(json.dumps(vars(args)|{'lora':lora,'scoring':'Yes logit - No logit at first assistant token',
        'test_prompt_template':BINARY_PROMPT},indent=2,ensure_ascii=False),encoding='utf-8')
    aggregate = defaultdict(lambda:{'correct':0,'total':0,'ties':0})
    with (outdir/'predictions.jsonl').open('w',encoding='utf-8') as fout:
        for i, row in enumerate(pairs):
            sa,sb = scores[2*i:2*i+2]
            pred = 'A' if sa > sb else 'B' if sb > sa else None
            correct = pred == row['gold']
            record = {'domain':row['domain'],'sample_id':row['sample_id'], 'gold':row['gold'],
                      'prediction':pred,'correct':correct,'score_a':sa,'score_b':sb,
                      'score_type':'logit(Yes)-logit(No)', 'query10':row['query']}
            fout.write(json.dumps(record,ensure_ascii=False)+'\n')
            s = aggregate[row['domain']]
            s['total']+=1; s['correct']+=int(correct);s['ties']+=int(pred is None)
    total=sum(v['total'] for v in aggregate.values())
    correct=sum(v['correct'] for v in aggregate.values())
    summary={'method':'Binary relevance scoring, rank by first-token Yes/No log-odds',
             'model':args.model,'lora':str(Path(lora).resolve()) if lora else None,'seed':args.seed,
             'elapsed_sec':round(time.monotonic()-started,2),
             'overall':{'correct':correct,'total':total,'win_rate':round(correct/total,6),
                        'ties':sum(v['ties'] for v in aggregate.values())},
             'domains':{d:{**aggregate[d], 'win_rate':round(aggregate[d]['correct']/aggregate[d]['total'],6)} for d in DOMAINS}}
    (outdir/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(summary,indent=2,ensure_ascii=False))


if __name__ == '__main__':
    main()
