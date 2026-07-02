"""
Patch r_task and r_logic in scored.jsonl.gz using the fixed extract_answer.

Reads existing scored files, re-extracts answers from raw_text, recomputes
r_task and r_logic. step_scores and C_tau are unchanged (V_phi is correct).

Usage:
    python scripts/patch_r_task.py
    python scripts/patch_r_task.py --model mistral --dataset gsm8k
"""

import argparse
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.trajectory.generator import extract_answer, is_correct

MODELS   = ["mistral", "qwen"]
DATASETS = ["gsm8k", "math", "bbh"]


def compute_V_tau(step_scores):
    if len(step_scores) < 2:
        return 0.0
    return sum(
        max(0.0, step_scores[i - 1] - step_scores[i])
        for i in range(1, len(step_scores))
    ) / len(step_scores)


def compute_r_logic(r_task, C_tau, V_tau, beta=0.5, lam=0.3):
    return r_task + beta * (C_tau - lam * V_tau)


def load_gold_answers(data_dir, dataset):
    gold = {}
    for split in ["train", "val", "test"]:
        for ext in [".jsonl.gz", ".jsonl"]:
            path = os.path.join(data_dir, f"{dataset}_{split}{ext}")
            if not os.path.exists(path):
                continue
            opener = gzip.open if ext == ".jsonl.gz" else open
            with opener(path, "rt") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    p = json.loads(line)
                    gold[p["problem_id"]] = p["answer"]
    return gold


def patch_file(scored_path, dataset, gold):
    tmp = scored_path + ".tmp"
    stats = {"total": 0, "changed": 0, "before": 0, "after": 0}

    with gzip.open(scored_path, "rt") as fin, gzip.open(tmp, "wt") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            traj = json.loads(line)
            stats["total"] += 1

            old_r = float(traj.get("r_task", 0.0))
            if old_r > 0:
                stats["before"] += 1

            gold_ans = gold.get(traj["problem_id"])
            if gold_ans is None:
                fout.write(json.dumps(traj) + "\n")
                continue

            pred = extract_answer(traj.get("raw_text", ""), dataset)
            new_r = float(is_correct(pred, gold_ans, dataset))

            traj["predicted_ans"] = pred
            traj["r_task"]        = new_r

            step_scores = traj.get("step_scores", [])
            C_tau = traj.get("C_tau", 0.0)
            V_tau = compute_V_tau(step_scores)
            traj["r_logic"] = round(compute_r_logic(new_r, C_tau, V_tau), 6)

            if abs(new_r - old_r) > 1e-6:
                stats["changed"] += 1
            if new_r > 0:
                stats["after"] += 1

            fout.write(json.dumps(traj) + "\n")

    os.replace(tmp, scored_path)
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scored_dir", default="data/scored")
    p.add_argument("--data_dir",   default="data/processed")
    p.add_argument("--model",   default=None, choices=MODELS)
    p.add_argument("--dataset", default=None, choices=DATASETS)
    args = p.parse_args()

    models   = [args.model]   if args.model   else MODELS
    datasets = [args.dataset] if args.dataset else DATASETS

    for model in models:
        for dataset in datasets:
            path = os.path.join(args.scored_dir, model, dataset, "scored.jsonl.gz")
            if not os.path.exists(path):
                print(f"[skip] {model}/{dataset} — not found")
                continue

            gold = load_gold_answers(args.data_dir, dataset)
            if not gold:
                print(f"[skip] {model}/{dataset} — no gold answers")
                continue

            print(f"[patch] {model}/{dataset} ...", flush=True)
            s = patch_file(path, dataset, gold)
            print(f"  {s['total']} trajs | r_task changed: {s['changed']} | "
                  f"correct: {s['before']} ({100*s['before']/s['total']:.1f}%) "
                  f"→ {s['after']} ({100*s['after']/s['total']:.1f}%)")

    print("\n[done] Now re-run: 05_build_pairs → 06_ref_logprobs → 07_dpo_training")


if __name__ == "__main__":
    main()
