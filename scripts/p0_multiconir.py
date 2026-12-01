#!/usr/bin/env python3
"""P0: 10-condition MultiConIR pairwise generative ranking.

Data safety: this script never guesses which hard negative is hardest.
Prepare a canonical JSONL with keys domain, sample_id, query10, positive, hard_negative,
or use --build with explicit source field names after --inspect.
"""
import argparse
import csv
import json
import random
import re
import sys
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
        return x.replace('\r\n', '\n').strip()
    if isinstance(x, dict):
        for k in ("text", "content", "document", "query"):
            if isinstance(x.get(k), str) and x[k].strip():
                return x[k].replace('\r\n', '\n').strip()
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

PROMPT = """Given the following query and two candidate documents, select the document that best matches the query.

Query:
{query}

Document A:
{a}

Document B:
{b}

Output only one line in this exact format:
Final Answer: A or B"""
ANSWER_RE = re.compile(r"Final\s*Answer\s*:\s*([AB])\b", re.I)

def main_run(args):
    # Avoid importing CUDA/vLLM just to check inputs.
    groups = load_pairs(args.pairs, args.per_domain)
    missing = [d for d in DOMAINS if len(groups[d]) < args.per_domain]
    if missing:
        raise SystemExit("Dataset is incomplete: " + "; ".join(f"{d}: {len(groups[d])}/{args.per_domain}" for d in missing))
    selected = [row for d in DOMAINS for row in groups[d]]
    rng = random.Random(args.seed)
    inputs = []
    for row in selected:
        positive_is_a = bool(rng.getrandbits(1))
        a, b = (row["positive"], row["hard_negative"]) if positive_is_a else (row["hard_negative"], row["positive"])
        inputs.append((row, "A" if positive_is_a else "B", PROMPT.format(query=row["query10"], a=a, b=b)))

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8")
    if args.dry_run:
        print(f"Validated {len(inputs)} pairs across all 5 domains")
        print("Example:", inputs[0][0]["sample_id"], "gold:", inputs[0][1])
        print(inputs[0][2][:1800])
        return

    try:
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
    except ImportError as e:
        raise SystemExit(f"Missing dependency in active environment: {e}")

    model_path = args.model
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    texts = []
    for _, _, prompt in inputs:
        rendered = tokenizer.apply_chat_template([{"role":"user", "content":prompt}], tokenize=False, add_generation_prompt=True)
        tokens = len(tokenizer.encode(rendered, add_special_tokens=False))
        if tokens + args.max_tokens > args.max_model_len:
            raise SystemExit(f"Input has {tokens} tokens + {args.max_tokens} output tokens > --max-model-len {args.max_model_len}. Increase context or use a documented truncation policy. No silent truncation performed.")
        texts.append(rendered)

    llm = LLM(model=model_path, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_memory_utilization, trust_remote_code=False)
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    outfile = outdir / "predictions.jsonl"
    summary = defaultdict(lambda: {"correct":0,"total":0,"invalid":0,"output_tokens":0})
    t0 = time.monotonic()
    with outfile.open("w",encoding="utf-8") as fh:
        for begin in range(0,len(inputs),args.batch_size):
            batch = inputs[begin:begin+args.batch_size]
            outputs = llm.generate(texts[begin:begin+args.batch_size], params, use_tqdm=False)
            for (row, gold, prompt), out in zip(batch, outputs):
                raw = out.outputs[0].text.strip()
                matches = ANSWER_RE.findall(raw)
                pred = matches[-1].upper() if len(matches)==1 else None
                correct = pred == gold
                doc = {"domain":row["domain"],"sample_id":row["sample_id"],"gold":gold,"prediction":pred,
                       "correct":correct,"raw_output":raw,"output_tokens":len(out.outputs[0].token_ids),
                       "query10":row["query10"]}
                fh.write(json.dumps(doc,ensure_ascii=False)+"\n")
                s=summary[row["domain"]]
                s["total"]+=1;s["correct"]+=int(correct);s["invalid"]+=int(pred is None)
                s["output_tokens"]+=len(out.outputs[0].token_ids)
            fh.flush()
            print(f"Progress: {min(begin+len(batch),len(inputs))}/{len(inputs)}",flush=True)
    elapsed = time.monotonic()-t0
    total_correct=sum(x["correct"] for x in summary.values())
    total_n=sum(x["total"] for x in summary.values())
    result={"model":model_path,"seed":args.seed,"elapsed_sec":round(elapsed,2),
            "overall":{"correct":total_correct,"total":total_n,"win_rate":round(total_correct/total_n,6)},
            "domains":{k:{**v,"win_rate":round(v["correct"]/v["total"],6)} for k,v in summary.items()}}
    (outdir/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
    print("Saved to",outfile)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--inspect",metavar="DATASET_DIR")
    group.add_argument("--build",action="store_true")
    group.add_argument("--run",action="store_true")
    p.add_argument("--source",help="CSV/JSON/JSONL file for --build")
    p.add_argument("--domain",help="Fixed domain of --source for --build")
    p.add_argument("--domain-field",help="Domain field in --source for --build")
    p.add_argument("--query-field",help="Explicit query10 text field (dot paths supported)")
    p.add_argument("--positive-field",help="Explicit positive document field")
    p.add_argument("--negative-field",help="Explicit HARDEST negative field; never guessed")
    p.add_argument("--id-field",help="Optional sample ID field")
    p.add_argument("--condition-field",help="Optional field containing number of query conditions")
    p.add_argument("--query-id-field",help="Optional query-id field; filter IDs ending in _10 / Query10")
    p.add_argument("--output",default="data/p0_pairs.jsonl",help="Output of --build")
    p.add_argument("--append",action="store_true",help="Append one domain to an existing pairs file")
    p.add_argument("--pairs",default="data/p0_pairs.jsonl",help="Canonical input JSONL for --run")
    p.add_argument("--model",default="models/Qwen2.5-7B-Instruct")
    p.add_argument("--outdir",default="results/p0_query10_500")
    p.add_argument("--per-domain",type=int,default=100)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--max-model-len",type=int,default=8192)
    p.add_argument("--max-tokens",type=int,default=24)
    p.add_argument("--gpu-memory-utilization",type=float,default=0.75)
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    if a.inspect: inspect(a.inspect)
    elif a.build:
        if not a.source: p.error("--build requires --source")
        build(a)
    else: main_run(a)
