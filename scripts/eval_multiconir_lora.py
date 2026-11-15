#!/usr/bin/env python3
"""MultiConIR FT-1 LoRA evaluation: P0/P1/P2 in one run, one vLLM instance.

Retains verbatim original prompts, same canonical pair selection/A-B randomization,
strict Final Answer parsing, and generation settings (P0/P1=24, P2=512).
Saves one config, predictions, and summary per strategy. No model fine-tuning.
"""
import argparse
import csv
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

DOMAINS = ("Books", "Movies", "People", "Medical Case", "Legal Document")

def read_rows(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as fh:
            yield from csv.DictReader(fh)
    elif path.suffix.lower() in (".jsonl", ".ndjson"):
        with path.open(encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                if line.strip():
                    yield json.loads(line)
    elif path.suffix.lower() == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            yield from obj
        elif isinstance(obj, dict):
            for k in ("data", "examples", "records", "samples"):
                if isinstance(obj.get(k), list):
                    yield from obj[k]
                    return
            # some sources use id -> record mappings
            if obj and all(isinstance(v, dict) for v in obj.values()):
                for k, v in obj.items():
                    yield {"__record_id__": k, **v}
            else:
                yield obj
        else:
            raise ValueError(f"Unexpected JSON shape: {type(obj)}")
    else:
        raise ValueError(f"Unsupported input: {path}")

def field(obj, key):
    value = obj
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise KeyError(f"Field '{key}' missing (failed at '{part}'). Available keys: {list(value) if isinstance(value,dict) else type(value)}")
        value = value[part]
    return value

def text_value(x, name):
    if isinstance(x, str) and x.strip():
        return x.strip()
    if isinstance(x, dict):
        for k in ("text", "content", "document", "query"):
            if isinstance(x.get(k), str) and x[k].strip():
                return x[k].strip()
    raise ValueError(f"{name} is not a nonempty text string: {str(x)[:120]}")

def norm_domain(s):
    k = re.sub(r"[^a-z]", "", str(s).lower())
    mapping = {"books":"Books", "book":"Books", "movies":"Movies", "movie":"Movies",
               "people":"People", "person":"People", "medicalcase":"Medical Case", "medicalcases":"Medical Case",
               "legaldocument":"Legal Document", "legaldocuments":"Legal Document"}
    if k not in mapping:
        raise ValueError(f"Unknown domain {s!r}; expected {DOMAINS}")
    return mapping[k]

def inspect(folder):
    folder = Path(folder)
    files = sorted(f for f in folder.rglob("*") if f.is_file() and f.suffix.lower() in (".csv", ".json", ".jsonl"))
    print(f"Found {len(files)} CSV/JSON/JSONL files under {folder}")
    for p in files[:65]:
        print(f"\nFILE {p.relative_to(folder)}")
        try:
            row = next(iter(read_rows(p)), None)
            if row is None:
                print("  (empty)")
            elif isinstance(row, dict):
                print("  FIELDS:", ", ".join(row.keys()))
                for k, v in list(row.items())[:5]:
                    print(f"  {k}: {str(v)[:140]}")
            else:
                print("  FIRST:", str(row)[:200])
        except Exception as e:
            print("  PREVIEW ERROR:", str(e)[:250])
    if len(files) > 65:
        print(f"\n... {len(files)-65} more files")

def build(args):
    if not args.query_field or not args.positive_field or not args.negative_field:
        raise SystemExit("For --build, specify --query-field, --positive-field, and --negative-field explicitly. No hard-negative field is guessed.")
    if not args.domain and not args.domain_field:
        raise SystemExit("For --build, specify --domain or --domain-field")
    counts = defaultdict(int)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a" if args.append else "w", encoding="utf-8") as fh:
        for i, row in enumerate(read_rows(args.source)):
            domain = norm_domain(field(row, args.domain_field) if args.domain_field else args.domain)
            if counts[domain] >= args.per_domain:
                continue
            if args.condition_field:
                v = field(row, args.condition_field)
                if str(v).strip() != "10":
                    continue
            if args.query_id_field:
                qid = str(field(row, args.query_id_field))
                if not re.search(r"(?:query[_ -]?)10$|_10$", qid, flags=re.I):
                    continue
            q = text_value(field(row, args.query_field), "query10")
            pos = text_value(field(row, args.positive_field), "positive")
            neg = text_value(field(row, args.negative_field), "hard_negative")
            if pos == neg:
                raise ValueError(f"Positive == negative in source row {i}")
            item = {"domain":domain, "sample_id":str(field(row,args.id_field)) if args.id_field else f"{domain}_{i}",
                    "query10":q, "positive":pos, "hard_negative":neg}
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            counts[domain] += 1
    print(f"Wrote {out} | counts: {dict(counts)}")
    print("Verify these are truly 10-condition queries and the selected negatives are the hardest under the dataset's conventions.")

def load_pairs(path, limit):
    groups = defaultdict(list)
    for i, row in enumerate(read_rows(path)):
        dom = norm_domain(field(row, "domain"))
        if len(groups[dom]) >= limit:
            continue
        q = text_value(field(row,"query10"), "query10")
        pos = text_value(field(row,"positive"), "positive")
        neg = text_value(field(row,"hard_negative"), "hard_negative")
        if pos == neg:
            raise ValueError(f"Identical positive/negative for {row.get('sample_id',i)}")
        groups[dom].append({"domain":dom, "sample_id":str(row.get("sample_id",f"{dom}_{i}")),
                            "query10":q,"positive":pos,"hard_negative":neg})
    return groups


PROMPTS = {'p0': 'Given the following query and two candidate documents, select the document that best matches the query.\n\nQuery:\n{query}\n\nDocument A:\n{a}\n\nDocument B:\n{b}\n\nOutput only one line in this exact format:\nFinal Answer: A or B', 'p1': 'You are evaluating a multi-condition retrieval task.\n\nCarefully consider ALL requirements expressed in the query. Each constraint is important. A document that matches the general topic but violates specific conditions should not be considered fully relevant. Pay particular attention to restrictive details such as dates, categories, numerical requirements, and other qualifying conditions.\n\nSelect the document that best satisfies the complete set of constraints, rather than relying on overall semantic similarity.\n\nQuery:\n{query}\n\nDocument A:\n{a}\n\nDocument B:\n{b}\n\nOutput only one line in this exact format:\nFinal Answer: A or B', 'p2': 'You are evaluating a multi-condition retrieval task. Perform explicit constraint-by-constraint verification before making the final decision.\n\nFirst, identify and enumerate all individual constraints in the query.\nSecond, evaluate EACH constraint for BOTH candidate documents, marking it as Satisfied, Violated, or Unknown based only on the provided information.\nThird, compare the verification results. A document is fully relevant only if all required constraints are satisfied. Do not treat missing information as satisfying a constraint, and do not let strong matches on other conditions compensate for an explicit violation.\n\nGenerate a concise checklist covering every constraint for both candidates, then select the document that best satisfies the complete query.\n\nQuery:\n{query}\n\nDocument A:\n{a}\n\nDocument B:\n{b}\n\nUse this output format:\nVerification:\n1. [constraint]: A [Satisfied/Violated/Unknown], B [Satisfied/Violated/Unknown]\n2. [constraint]: A [Satisfied/Violated/Unknown], B [Satisfied/Violated/Unknown]\n... (one line for every query constraint)\nFinal Answer: A or B'}
ANSWER_RE = re.compile(r"Final\s*Answer\s*:\s*([AB])\b", re.I)
MAX_TOKENS = {"p0": 24, "p1": 24, "p2": 512}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--pairs", default="data/p0_pairs.jsonl")
    p.add_argument("--model", default="models/Qwen2.5-7B-Instruct")
    p.add_argument("--lora", default="checkpoints/ft1_multiconir_lora")
    p.add_argument("--prompts", nargs="+", choices=tuple(PROMPTS), default=list(PROMPTS))
    p.add_argument("--out-root", default="results")
    p.add_argument("--per-domain", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.batch_size < 1 or args.per_domain < 1:
        p.error("--batch-size and --per-domain must be >= 1")
    if len(set(args.prompts)) != len(args.prompts):
        p.error("Duplicate strategy in --prompts")

    groups = load_pairs(args.pairs, args.per_domain)
    missing = [d for d in DOMAINS if len(groups[d]) < args.per_domain]
    if missing:
        raise SystemExit("Incomplete data: " + "; ".join(
            f"{d}={len(groups[d])}/{args.per_domain}" for d in missing))
    selected = [r for domain in DOMAINS for r in groups[domain]]
    # Generate the A/B assignment ONCE, identically to all three originals.
    rng = random.Random(args.seed)
    pairs = []
    for row in selected:
        positive_is_a = bool(rng.getrandbits(1))
        a, b = ((row["positive"], row["hard_negative"])
                if positive_is_a else (row["hard_negative"], row["positive"]))
        pairs.append((row, "A" if positive_is_a else "B", a, b))

    if args.dry_run:
        for strategy in args.prompts:
            row, gold, a, b = pairs[0]
            rendered = PROMPTS[strategy].format(query=row["query10"], a=a, b=b)
            print(f"{strategy.upper()}: {len(pairs)} samples; first={row['sample_id']}, gold={gold}")
            print(rendered[:800] + "\n")
        return

    lora = Path(args.lora).expanduser().resolve()
    if not (lora / "adapter_config.json").is_file() or not (lora / "adapter_model.safetensors").is_file():
        raise SystemExit(f"Missing adapter_config.json / adapter_model.safetensors in {lora}")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    prepared = {}
    # Before loading the GPU model, verify every input fits its actual output budget.
    for strategy in args.prompts:
        max_tokens = MAX_TOKENS[strategy]
        texts = []
        longest = (0, "")
        for row, gold, a, b in pairs:
            prompt = PROMPTS[strategy].format(query=row["query10"], a=a, b=b)
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True)
            tokens = len(tokenizer.encode(rendered, add_special_tokens=False))
            if tokens > longest[0]:
                longest = (tokens, row["sample_id"])
            if tokens + max_tokens > args.max_model_len:
                raise SystemExit(f"{strategy} / {row['sample_id']}: {tokens} input + "
                                 f"{max_tokens} output > {args.max_model_len} context")
            texts.append(rendered)
        prepared[strategy] = texts
        print(f"{strategy.upper()}: {len(texts)} samples, longest={longest[0]} "
              f"tokens ({longest[1]}), max_output={max_tokens}", flush=True)

    print("Loading base model + LoRA once...", flush=True)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_memory_utilization,
              trust_remote_code=False, enable_lora=True, max_lora_rank=16)
    request = LoRARequest("multiconir_ft1", 1, str(lora))

    all_summaries = {}
    for strategy in args.prompts:
        outdir = Path(args.out_root) / f"{strategy}_lora_500"
        if args.per_domain != 100:
            outdir = Path(args.out_root) / f"{strategy}_lora_{len(pairs)}"
        outdir.mkdir(parents=True, exist_ok=True)
        config = {**vars(args), "strategy": strategy, "lora": str(lora),
                  "outdir": str(outdir), "max_tokens": MAX_TOKENS[strategy],
                  "prompt_template": PROMPTS[strategy],
                  "data_order": "P0/P1/P2: DOMAINS order, first N/domain, random.Random(seed).getrandbits(1)"}
        (outdir / "config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        summary = defaultdict(lambda: {"correct":0,"total":0,"invalid":0,"output_tokens":0})
        params = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS[strategy])
        texts = prepared[strategy]
        t0 = time.monotonic()
        outfile = outdir / "predictions.jsonl"
        print(f"\n==== Running {strategy.upper()} + LoRA ====", flush=True)
        with outfile.open("w", encoding="utf-8") as f:
            for begin in range(0, len(pairs), args.batch_size):
                batch = pairs[begin:begin + args.batch_size]
                outs = llm.generate(texts[begin:begin + args.batch_size], params,
                                    lora_request=request, use_tqdm=False)
                if len(outs) != len(batch):
                    raise RuntimeError(f"Expected {len(batch)} results, got {len(outs)}")
                for (row, gold, _a, _b), output in zip(batch, outs):
                    raw = output.outputs[0].text.strip()
                    matches = ANSWER_RE.findall(raw)
                    prediction = matches[0].upper() if len(matches) == 1 else None
                    tokens = len(output.outputs[0].token_ids)
                    record = {"domain":row["domain"],"sample_id":row["sample_id"],
                              "gold":gold,"prediction":prediction,
                              "correct":prediction == gold,"raw_output":raw,
                              "output_tokens":tokens,"query10":row["query10"]}
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    s = summary[row["domain"]]
                    s["total"] += 1
                    s["correct"] += int(prediction == gold)
                    s["invalid"] += int(prediction is None)
                    s["output_tokens"] += tokens
                f.flush()
                print(f"{strategy.upper()}: {min(begin+len(batch),len(pairs))}/{len(pairs)}", flush=True)
        elapsed = round(time.monotonic() - t0, 2)
        n = sum(x["total"] for x in summary.values())
        correct = sum(x["correct"] for x in summary.values())
        result = {"strategy":strategy.upper(),"model":args.model,"lora":str(lora),
                  "seed":args.seed,"elapsed_sec":elapsed,
                  "overall":{"correct":correct,"total":n,
                             "invalid":sum(x["invalid"] for x in summary.values()),
                             "output_tokens":sum(x["output_tokens"] for x in summary.values()),
                             "win_rate":round(correct/n,6)},
                  "domains":{d:{**summary[d],
                                "win_rate":round(summary[d]["correct"] / summary[d]["total"], 6)}
                             for d in DOMAINS}}
        (outdir / "summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        print(f"Saved {outfile}", flush=True)
        all_summaries[strategy] = result
    comparison = Path(args.out_root) / "multiconir_lora_comparison.json"
    comparison.write_text(json.dumps(all_summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved combined results: {comparison}")


if __name__ == "__main__":
    main()
