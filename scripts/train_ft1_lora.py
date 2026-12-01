#!/usr/bin/env python3
"""FT-1 MultiConIR P0-style LoRA SFT. No TRL API dependency.

Reads data/ft1/{train,val}.jsonl produced by prepare_ft1.py. Trains only
assistant completion tokens (including end-of-turn) with original user prompt
masked from CE loss. Does not silently truncate.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def tokenize_record(row, tokenizer, max_length, split):
    prompt = row["prompt"]
    completion = row["completion"]
    if not isinstance(prompt, list) or not isinstance(completion, list):
        raise ValueError("Expected chat message lists for prompt/completion")
    prefix_text = tokenizer.apply_chat_template(
        prompt, tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(
        prompt + completion, tokenize=False, add_generation_prompt=False
    )
    if not full_text.startswith(prefix_text):
        raise ValueError(
            f"Chat-template text prefix mismatch in {split}/{row.get('sample_id')}"
        )

    completion_text = full_text[len(prefix_text):]

    prefix_ids = tokenizer(
        prefix_text, add_special_tokens=False
    )["input_ids"]
    completion_ids = tokenizer(
        completion_text, add_special_tokens=False
    )["input_ids"]

    full_ids = prefix_ids + completion_ids
    if len(full_ids) > max_length:
        raise ValueError(
            f"{split}/{row.get('sample_id')} has {len(full_ids)} tokens > "
            f"--max-length {max_length}. Increase max length; no truncation performed."
        )
    if len(prefix_ids) >= len(full_ids):
        raise ValueError("Missing assistant completion")
    labels = [-100] * len(prefix_ids) + full_ids[len(prefix_ids):]
    return {"input_ids": full_ids, "labels": labels,
            "sample_id": row.get("sample_id", ""), "length": len(full_ids)}


def collate(rows, pad_token_id):
    import torch
    maxlen = max(len(r["input_ids"]) for r in rows)
    ids, labels, masks = [], [], []
    for r in rows:
        size = len(r["input_ids"])
        padding = maxlen - size
        ids.append(r["input_ids"] + [pad_token_id] * padding)
        labels.append(r["labels"] + [-100] * padding)
        masks.append([1] * size + [0] * padding)
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(masks, dtype=torch.long),
    }


def completion_loss(model, batch):
    import torch.nn.functional as F

    # Token t predicts label t+1. Project only positions that have a target in
    # this batch so the 7B model does not materialize logits for the user prompt.
    targets = batch['labels'][:, 1:]
    positions = (targets != -100).any(dim=0).nonzero(as_tuple=True)[0]
    logits = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'],
                   logits_to_keep=positions).logits
    return F.cross_entropy(logits.float().flatten(0, 1), targets[:, positions].reshape(-1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/Qwen2.5-7B-Instruct")
    p.add_argument("--data-dir", default="data/ft1")
    p.add_argument("--output-dir", default="checkpoints/ft1_multiconir_lora")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--log-every", type=int, default=20)
    args = p.parse_args()

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not available")
    if args.batch_size < 1 or args.grad_accum < 1 or args.epochs < 1:
        raise SystemExit("batch-size, grad-accum and epochs must be positive")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    data_dir = Path(args.data_dir)
    split_report_path = data_dir / "split_report.json"
    if not split_report_path.exists():
        raise SystemExit(f"Missing {split_report_path}")
    split_report = json.loads(split_report_path.read_text(encoding="utf-8"))
    if split_report.get("protected_test_rows") != 500:
        print("WARNING: protected_test_rows is not 500; review your data split.")
    print("SPLIT:", {k: split_report.get(k) for k in
                     ("protected_test_rows", "train_source_rows", "val_source_rows")}, flush=True)
    train_raw = read_jsonl(data_dir / "train.jsonl")
    val_raw = read_jsonl(data_dir / "val.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Tokenizing chat-formatted examples (without truncation)...", flush=True)
    train_examples = [tokenize_record(r, tokenizer, args.max_length, "train") for r in train_raw]
    val_examples = [tokenize_record(r, tokenizer, args.max_length, "val") for r in val_raw]
    if not train_examples or not val_examples:
        raise SystemExit("Empty train/validation split")
    for name, records in (("train", train_examples), ("validation", val_examples)):
        print(f"{name}: {len(records)} samples, longest {max(r['length'] for r in records)} tokens, "
              f"mean {sum(r['length'] for r in records)/len(records):.1f} tokens", flush=True)
    # Validate prompt masking and show actual assistant target for first training row.
    example = train_examples[0]
    target_ids = [token for token, label in zip(example['input_ids'], example['labels']) if label != -100]
    print("First training target:", repr(tokenizer.decode(target_ids)), flush=True)

    train_loader = DataLoader(
        train_examples, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda r: collate(r, tokenizer.pad_token_id), num_workers=0
    )
    val_loader = DataLoader(
        val_examples, batch_size=args.batch_size, shuffle=False,
        collate_fn=lambda r: collate(r, tokenizer.pad_token_id), num_workers=0
    )

    print("Loading model...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, trust_remote_code=False,
        attn_implementation="sdpa", low_cpu_mem_usage=True
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    lora_config = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()  # Required for LoRA + gradient checkpointing
    model.to("cuda")
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    updates_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_updates = updates_per_epoch * args.epochs
    warmup_steps = max(1, round(total_updates * args.warmup_ratio))

    def learning_rate(step):
        if step < warmup_steps:
            return max(1e-8, args.lr * (step + 1) / warmup_steps)
        pct = (step - warmup_steps) / max(1, total_updates - warmup_steps)
        return args.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, pct)))

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_text(
        json.dumps(vars(args) | {"train_examples": len(train_examples),
                                "val_examples": len(val_examples),
                                "updates_per_epoch": updates_per_epoch}, indent=2),
        encoding="utf-8"
    )
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    start = time.perf_counter()
    metrics_path = out / "metrics.jsonl"
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        for epoch in range(1, args.epochs + 1):
            model.train()
            rolling = 0.0
            for i, batch in enumerate(train_loader):
                batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
                loss = completion_loss(model, batch)
                (loss / args.grad_accum).backward()
                rolling += loss.item()
                update = (i + 1) % args.grad_accum == 0 or i + 1 == len(train_loader)
                if update:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    lr = learning_rate(global_step)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    if global_step % args.log_every == 0 or global_step == 1:
                        print(f"epoch={epoch} step={global_step}/{total_updates} "
                              f"batch={i+1}/{len(train_loader)} "
                              f"loss={loss.item():.4f} lr={lr:.2e}", flush=True)

            model.eval()
            val_loss_sum = 0.0
            with torch.inference_mode():
                for batch in val_loader:
                    batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
                    val_loss_sum += completion_loss(model, batch).item()
            eval_loss = val_loss_sum / len(val_loader)
            result = {"epoch": epoch, "global_step": global_step,
                      "train_last_loss": loss.item(), "val_loss": eval_loss,
                      "elapsed_sec": round(time.perf_counter() - start, 2)}
            print("EVAL:", json.dumps(result), flush=True)
            metrics_file.write(json.dumps(result) + "\n")
            metrics_file.flush()
            # Save adapter, not full 7B model and optimizer states.
            model.save_pretrained(out)
            tokenizer.save_pretrained(out)
            print("Adapter saved:", out, flush=True)
    print("Finished. Check", metrics_path, flush=True)


if __name__ == "__main__":
    main()
