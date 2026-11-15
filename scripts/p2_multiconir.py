#!/usr/bin/env python3
"""MultiConIR P2 pairwise reranking baseline.

Uses same canonical pairs and A/B ordering as p0_multiconir.py.
Place in the same scripts/ directory as p0_multiconir.py.
"""
import argparse
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from p0_multiconir import DOMAINS, load_pairs

PROMPT = """You are evaluating a multi-condition retrieval task. Perform explicit constraint-by-constraint verification before making the final decision.

First, identify and enumerate all individual constraints in the query.
Second, evaluate EACH constraint for BOTH candidate documents, marking it as Satisfied, Violated, or Unknown based only on the provided information.
Third, compare the verification results. A document is fully relevant only if all required constraints are satisfied. Do not treat missing information as satisfying a constraint, and do not let strong matches on other conditions compensate for an explicit violation.

Generate a concise checklist covering every constraint for both candidates, then select the document that best satisfies the complete query.

Query:
{query}

Document A:
{a}

Document B:
{b}

Use this output format:
Verification:
1. [constraint]: A [Satisfied/Violated/Unknown], B [Satisfied/Violated/Unknown]
2. [constraint]: A [Satisfied/Violated/Unknown], B [Satisfied/Violated/Unknown]
... (one line for every query constraint)
Final Answer: A or B"""


ANSWER_RE = re.compile(r"Final\s*Answer\s*:\s*([AB])\b", re.I)


def create_inputs(args):
    groups = load_pairs(args.pairs, args.per_domain)
    missing = [d for d in DOMAINS if len(groups[d]) < args.per_domain]
    if missing:
        raise SystemExit("Incomplete data: " + "; ".join(f"{d}={len(groups[d])}/{args.per_domain}" for d in missing))
    selected = [r for domain in DOMAINS for r in groups[domain]]
    rng = random.Random(args.seed)
    template = PROMPT
    examples = []
    for r in selected:
        # Exact same RNG and row traversal as p0_multiconir.py.
        positive_is_a = bool(rng.getrandbits(1))
        a, b = (r['positive'],r['hard_negative']) if positive_is_a else (r['hard_negative'],r['positive'])
        gold = 'A' if positive_is_a else 'B'
        prompt = template.format(query=r['query10'], a=a, b=b)
        examples.append((r,gold,prompt))
    return examples


def run(args):
    items = create_inputs(args)
    outdir = Path(args.outdir or 'results/p2_query10_500')
    outdir.mkdir(parents=True, exist_ok=True)
    config = {**vars(args), 'outdir':str(outdir), 'prompt_template': PROMPT,
              'data_order':'same as P0 (DOMAINS order, first N per domain, random.Random(seed).getrandbits(1))'}
    (outdir/'config.json').write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf-8')
    if args.dry_run:
        print(f'Validated {len(items)} pairs across {len(DOMAINS)} domains; strategy=P2')
        print(f'First sample={items[0][0]["sample_id"]}, gold={items[0][1]}')
        print(items[0][2][:1600])
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    texts = []
    longest = (0, None)
    for r, gold, prompt in items:
        rendered = tokenizer.apply_chat_template([{'role':'user','content':prompt}], tokenize=False, add_generation_prompt=True)
        count = len(tokenizer.encode(rendered, add_special_tokens=False))
        if count > longest[0]: longest = (count, r['sample_id'])
        if count + args.max_tokens > args.max_model_len:
            raise SystemExit(f'Context too long: {r["sample_id"]}: {count} input + {args.max_tokens} output > {args.max_model_len}. Increase --max-model-len or document a truncation policy.')
        texts.append(rendered)
    print(f'All {len(texts)} inputs fit context. Longest: {longest[0]} tokens ({longest[1]}).', flush=True)

    llm = LLM(model=args.model, dtype='bfloat16', max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_memory_utilization, trust_remote_code=False)
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    summary = defaultdict(lambda: {'correct':0,'total':0,'invalid':0,'output_tokens':0})
    outfile = outdir/'predictions.jsonl'
    t0 = time.monotonic()
    with outfile.open('w',encoding='utf-8') as f:
        for start in range(0,len(items),args.batch_size):
            batch = items[start:start+args.batch_size]
            outputs = llm.generate(texts[start:start+args.batch_size], params, use_tqdm=False)
            for (r,gold,_), output in zip(batch, outputs):
                raw = output.outputs[0].text.strip()
                matches = ANSWER_RE.findall(raw)
                # Reject ambiguous and duplicate final-answer markers (same policy as P0).
                pred = matches[0].upper() if len(matches)==1 else None
                token_count = len(output.outputs[0].token_ids)
                record = {'domain':r['domain'],'sample_id':r['sample_id'],'gold':gold,
                          'prediction':pred,'correct':pred==gold,'raw_output':raw,
                          'output_tokens':token_count,'query10':r['query10']}
                f.write(json.dumps(record,ensure_ascii=False)+'\n')
                s=summary[r['domain']]
                s['total']+=1
                s['correct']+=int(pred==gold)
                s['invalid']+=int(pred is None)
                s['output_tokens']+=token_count
            f.flush()
            print(f'Progress: {min(start+len(batch),len(items))}/{len(items)}',flush=True)
    elapsed = round(time.monotonic()-t0,2)
    correct=sum(v['correct'] for v in summary.values())
    total=sum(v['total'] for v in summary.values())
    result={'strategy':'P2','model':args.model,'seed':args.seed,'elapsed_sec':elapsed,
            'overall':{'correct':correct,'total':total,'invalid':sum(v['invalid'] for v in summary.values()),
                       'output_tokens':sum(v['output_tokens'] for v in summary.values()),
                       'win_rate':round(correct/total,6)},
            'domains':{d:{**summary[d], 'win_rate':round(summary[d]['correct']/summary[d]['total'],6)} for d in DOMAINS}}
    (outdir/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False))
    print('Saved:',outfile)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--pairs',default='data/p0_pairs.jsonl')
    parser.add_argument('--model',default='models/Qwen2.5-7B-Instruct')
    parser.add_argument('--outdir',default=None)
    parser.add_argument('--per-domain',type=int,default=100)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--max-model-len',type=int,default=8192)
    parser.add_argument('--max-tokens',type=int,default=512)
    parser.add_argument('--gpu-memory-utilization',type=float,default=0.75)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    run(args)
