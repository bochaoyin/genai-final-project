#!/usr/bin/env python3
"""FT-1: build leakage-controlled MultiConIR Task1 Query10/HN1 SFT data.

Run from ~/src/mulconir. For each domain, original rows [0:100] are held out
(the same 500 evaluation pairs as the P0/P1/P2 baseline). All rows sharing a
positive document with those held-out rows are excluded from train/validation.
Remaining source-document groups are deterministically assigned train/val.
Training pairs use both A/B orientations; validation pairs one fixed orientation.
"""
import argparse, csv, hashlib, json, random
from collections import Counter, defaultdict
from pathlib import Path

DOMAINS = ('Books','Movies','People','Medical Case','Legal Document')
PROMPT = """Given the following query and two candidate documents, select the document that best matches the query.

Query:
{query}

Document A:
{a}

Document B:
{b}

Output only one line in this exact format:
Final Answer: A or B"""

def digest(text):
    return hashlib.sha256(' '.join(text.split()).encode('utf-8')).hexdigest()

def jsonl_write(path, records):
    with path.open('w',encoding='utf-8') as f:
        for r in records: f.write(json.dumps(r, ensure_ascii=False)+'\n')

def make_example(r, positive_a):
    a, b = (r['positive'],r['negative']) if positive_a else (r['negative'],r['positive'])
    gold = 'A' if positive_a else 'B'
    return dict(prompt=[{'role':'user','content':PROMPT.format(query=r['query'], a=a,b=b)}],
                completion=[{'role':'assistant','content':f'Final Answer: {gold}'}],
                domain=r['domain'], sample_id=r['id'], gold=gold)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='MultiConIR/datasets/Task1')
    ap.add_argument('--output-dir', default='data/ft1')
    ap.add_argument('--heldout-per-domain',type=int,default=100)
    ap.add_argument('--protected-groups', type=Path,
                    help='Reserve all source groups and document variants in a complexity groups.jsonl')
    ap.add_argument('--val-ratio',type=float,default=.1)
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    if not 0 < args.val_ratio < 1: ap.error('val ratio must be within (0,1)')
    folder=Path(args.data_dir)
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    allrows=[]; heldout=[]
    for domain in DOMAINS:
        src=folder/f'{domain}_Task1.csv'
        if not src.exists(): raise SystemExit(f'Missing {src}')
        with src.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
        required=('Query10','Positive','HN1')
        if not all(k in rows[0] for k in required): raise SystemExit(f'Missing columns in {src}; available: {list(rows[0])}')
        if len(rows)<args.heldout_per_domain: raise SystemExit(f'{domain}: only {len(rows)} rows')
        for i, row in enumerate(rows):
            q,p,n=(row[k].replace('\r\n', '\n').strip() for k in required)
            if not q or not p or not n or p==n: raise SystemExit(f'Bad row {domain} {i}')
            r={'domain':domain,'id':f'{domain}_{i}','query':q,'positive':p,'negative':n,'group':digest(p)}
            allrows.append(r)
            if i<args.heldout_per_domain: heldout.append(r)
    protected={r['group'] for r in heldout}
    excluded=[r for r in allrows if r['group'] in protected and r not in heldout]
    eligible=[r for r in allrows if r['group'] not in protected]
    final_ids = set()
    final_docs = set()
    excluded_final = []
    if args.protected_groups:
        with args.protected_groups.open(encoding='utf-8') as handle:
            final_groups = [json.loads(line) for line in handle if line.strip()]
        final_ids = {row['group_id'] for row in final_groups}
        final_docs = {key for row in final_groups for key in row['document_hashes']}
        if not final_ids or not final_docs or not final_ids <= {r['id'] for r in eligible}:
            ap.error('Protected groups must refer to eligible rows outside the midway set')
        diagnostic_docs = {digest(r[field]) for r in heldout for field in ('positive', 'negative')}
        blocked_docs = final_docs | diagnostic_docs
        excluded_final = [r for r in eligible if r['id'] in final_ids or
                          not blocked_docs.isdisjoint((r['group'], digest(r['negative'])))]
        excluded_ids = {r['id'] for r in excluded_final}
        eligible = [r for r in eligible if r['id'] not in excluded_ids]
    groups=defaultdict(list)
    for r in eligible: groups[r['group']].append(r)
    # Shuffle positive-document groups, not rows; any identical Positive stays together.
    keys=sorted(groups)
    random.Random(args.seed).shuffle(keys)
    n_val=max(1,round(len(keys)*args.val_ratio))
    valkeys=set(keys[:n_val])
    trainrows=[r for r in eligible if r['group'] not in valkeys]
    valrows=[r for r in eligible if r['group'] in valkeys]
    excluded_val_overlap = 0
    if args.protected_groups:
        validation_docs = {digest(r[field]) for r in valrows for field in ('positive', 'negative')}
        isolated_train = [r for r in trainrows if validation_docs.isdisjoint((r['group'], digest(r['negative'])))]
        excluded_val_overlap = len(trainrows) - len(isolated_train)
        trainrows = isolated_train
        fitting_docs = {digest(r[field]) for r in trainrows + valrows for field in ('positive', 'negative')}
        assert final_docs.isdisjoint(fitting_docs)
    assert protected.isdisjoint({r['group'] for r in trainrows+valrows})
    assert {r['group'] for r in trainrows}.isdisjoint({r['group'] for r in valrows})
    train=[]
    for r in trainrows:
        train.extend([make_example(r,True),make_example(r,False)])
    random.Random(args.seed).shuffle(train)
    val=[make_example(r,bool(int(digest(r['id'])[:8],16)%2)) for r in valrows]
    # Match original P0 baseline assignment: domain order + random.getrandbits(1).
    orientation_rng=random.Random(args.seed)
    test=[make_example(r,bool(orientation_rng.getrandbits(1))) for r in heldout]
    jsonl_write(out/'train.jsonl',train)
    jsonl_write(out/'val.jsonl',val)
    jsonl_write(out/'test_reference_only.jsonl',test)
    report={'seed':args.seed,'heldout_per_domain':args.heldout_per_domain,'val_ratio':args.val_ratio,
            'source_rows':len(allrows),'protected_test_rows':len(heldout),'additional_quarantined_rows':len(excluded),
            'train_source_rows':len(trainrows),'val_source_rows':len(valrows),
            'train_sft_examples':len(train),'val_sft_examples':len(val),
            'train_by_domain':dict(Counter(r['domain'] for r in trainrows)),
            'val_by_domain':dict(Counter(r['domain'] for r in valrows)),
            'test_by_domain':dict(Counter(r['domain'] for r in heldout)),
            'train_positive_groups':len({r['group'] for r in trainrows}),
            'val_positive_groups':len({r['group'] for r in valrows}),
            'model_target':'Final Answer: A/B (P0 format); no checklist supervision',
            'warning':'test_reference_only is NOT for training; baseline uses data/p0_pairs.jsonl with seed 42 and original sample order'}
    if args.protected_groups:
        report.update(protected_groups_file=str(args.protected_groups), protected_final_groups=len(final_ids),
                      protected_final_document_hashes=len(final_docs),
                      rows_excluded_by_extra_protection=len(excluded_final),
                      train_rows_excluded_for_validation_document_overlap=excluded_val_overlap,
                      final_exact_document_overlap=0)
    (out/'split_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))
    print('Saved:',out/'train.jsonl',out/'val.jsonl',out/'split_report.json')

if __name__=='__main__':main()
