"""
SFT Baseline: Fine-tune base model on chosen trajectories from preference pairs.

Trains with standard causal LM loss (cross-entropy on response tokens only),
using the same LoRA config as DPO experiments for a fair comparison.

Only the "chosen" side of each pair is used. When a problem has multiple chosen
trajectories (from K rollouts), the one with highest r_logic is kept.

Usage:
    python scripts/run_sft_training.py
        --model   qwen|mistral|falcon3|...
        --dataset gsm8k|math|bbh
        [--config        configs/lcro_config.json]
        [--pairs_dir     data/pairs]
        [--data_dir      data/processed]
        [--output_dir    checkpoints/dpo]
        [--model_path    /path/to/model]
        [--log_dir       logs/app]
        [--walltime_hours 11.5]
        [--device        cuda]
"""

import argparse
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.logging_utils import JSONLLogger
from src.reproducibility import set_global_seed

VALID_DATASETS = ["gsm8k", "math", "bbh"]
COT_PROMPT_TEMPLATE = (
    "Solve the following problem step by step. "
    "Show each reasoning step clearly.\n\n"
    "Problem: {problem}\n\n"
    "Solution: (After your reasoning, end with exactly: 'The answer is: <your answer>')\n"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SFT baseline training")
    p.add_argument("--model",          required=True)
    p.add_argument("--dataset",        required=True, choices=VALID_DATASETS)
    p.add_argument("--config",         default="configs/lcro_config.json")
    p.add_argument("--pairs_dir",      default="data/pairs")
    p.add_argument("--data_dir",       default="data/processed")
    p.add_argument("--output_dir",     default="checkpoints/dpo")
    p.add_argument("--model_path",     default=None)
    p.add_argument("--log_dir",        default="logs/app")
    p.add_argument("--walltime_hours", type=float, default=11.5)
    p.add_argument("--device",         default="cuda")
    return p.parse_args()


def load_sft_dataset(pairs_dir: str, data_dir: str, model: str, dataset: str):
    """Join pairs (chosen_text) with processed data (problem) on problem_id."""
    # Load problem text
    problems = {}
    processed_path = os.path.join(data_dir, f"{dataset}_train.jsonl")
    if not os.path.exists(processed_path):
        processed_path = os.path.join(data_dir, f"{dataset}_test.jsonl")
    with open(processed_path) as f:
        for line in f:
            r = json.loads(line)
            problems[r["problem_id"]] = r["problem"]

    # Load chosen trajectories — best r_logic per problem_id
    pairs_path = os.path.join(pairs_dir, model, dataset, "pairs_train.jsonl.gz")
    best = {}  # problem_id -> (r_logic, chosen_text)
    with gzip.open(pairs_path) as f:
        for line in f:
            r = json.loads(line)
            pid = r["problem_id"]
            score = r["chosen_r_logic"]
            if pid not in best or score > best[pid][0]:
                best[pid] = (score, r["chosen_text"])

    # Build (prompt, response) pairs
    examples = []
    for pid, (_, chosen_text) in best.items():
        if pid not in problems:
            continue
        prompt = COT_PROMPT_TEMPLATE.format(problem=problems[pid].strip())
        examples.append({"text": prompt + chosen_text})

    return examples


def main() -> None:
    args = parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    os.makedirs(args.log_dir, exist_ok=True)
    logger = JSONLLogger(
        log_path=os.path.join(args.log_dir, f"sft_{args.model}.jsonl"),
        stage="sft_train",
        run_id=cfg.get("run_id", "lcro"),
    )

    set_global_seed(cfg.get("seed", 42))

    model_cfgs = {m["slug"]: m for m in cfg.get("models", [])}
    model_info = model_cfgs.get(args.model, {})
    model_path = args.model_path or model_info.get("local_path") or model_info.get("hf_name")
    if model_path is None:
        raise ValueError(f"No model path for '{args.model}'. Pass --model_path or set local_path/hf_name in config.")

    tcfg = cfg.get("training", {})
    lora_cfg = cfg.get("lora", {})
    output_dir = os.path.join(args.output_dir, "sft", args.model, args.dataset)
    os.makedirs(output_dir, exist_ok=True)

    logger.info("start", model=args.model, dataset=args.dataset, model_path=model_path)

    import torch
    from torch.utils.data import Dataset as TorchDataset
    from torch.nn.utils.rnn import pad_sequence
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
    from peft import LoraConfig, get_peft_model, TaskType

    trust = model_info.get("trust_remote_code", False)
    max_length = tcfg.get("max_length", 1024)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    pad_id = tokenizer.pad_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=trust,
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_cfg.get("r", 16),
        lora_alpha=lora_cfg.get("alpha", 32),
        lora_dropout=lora_cfg.get("dropout", 0.05),
        target_modules=lora_cfg.get("target_modules", ["q_proj", "v_proj"]),
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    examples = load_sft_dataset(args.pairs_dir, args.data_dir, args.model, args.dataset)
    logger.info("dataset_loaded", n_examples=len(examples))

    class SFTDataset(TorchDataset):
        def __init__(self, texts, tok, max_len):
            self.items = []
            for ex in texts:
                ids = tok(
                    ex["text"], truncation=True, max_length=max_len,
                    return_tensors="pt",
                )["input_ids"].squeeze(0)
                self.items.append(ids)

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            ids = self.items[idx]
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}

    def collate_fn(batch):
        input_ids = pad_sequence([x["input_ids"] for x in batch], batch_first=True, padding_value=pad_id)
        attention_mask = pad_sequence([x["attention_mask"] for x in batch], batch_first=True, padding_value=0)
        labels = pad_sequence([x["labels"] for x in batch], batch_first=True, padding_value=-100)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    train_dataset = SFTDataset(examples, tokenizer, max_length)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=tcfg.get("num_epochs", 2),
        per_device_train_batch_size=tcfg.get("per_device_train_batch_size", 2),
        gradient_accumulation_steps=tcfg.get("gradient_accumulation_steps", 8),
        learning_rate=tcfg.get("learning_rate", 5e-5),
        lr_scheduler_type=tcfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=tcfg.get("warmup_ratio", 0.1),
        bf16=True,
        logging_steps=50,
        save_strategy="epoch",
        report_to="none",
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        data_collator=collate_fn,
    )

    trainer.train()

    final_adapter_dir = os.path.join(output_dir, "final_adapter")
    model.save_pretrained(final_adapter_dir)
    tokenizer.save_pretrained(final_adapter_dir)
    logger.info("done", model=args.model, dataset=args.dataset, output_dir=final_adapter_dir)
    print(f"[sft_training] Done. Adapter → {final_adapter_dir}/")


if __name__ == "__main__":
    main()
