"""
Dataset preprocessing for LCRO.

Loads GSM8K, MATH, and BIG-Bench Hard, parses answers and gold steps,
and writes deterministic JSONL files to data/processed/.

Run once on login node before submitting generation jobs.
All compute nodes read from the cached JSONL (TRANSFORMERS_OFFLINE=1).
"""

import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from datasets import load_dataset

from src.logging_utils import JSONLLogger


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def _extract_gsm8k_answer(solution: str) -> Optional[str]:
    """GSM8K uses '#### <integer>' as the final answer marker."""
    match = re.search(r"####\s*([\-\d,]+)", solution)
    if match:
        return match.group(1).replace(",", "").strip()
    return None


def _extract_math_answer(solution: str) -> Optional[str]:
    """MATH uses \\boxed{...} for the final answer."""
    match = re.search(r"\\boxed\{([^}]+)\}", solution)
    if match:
        return match.group(1).strip()
    return None


def _extract_bbh_answer(solution: str) -> Optional[str]:
    """BIG-Bench Hard uses 'the answer is <answer>' pattern."""
    match = re.search(r"[Tt]he answer is[:\s]+(.+?)(?:\.|$)", solution, re.MULTILINE)
    if match:
        return match.group(1).strip()
    return solution.strip()


# ---------------------------------------------------------------------------
# Step parsing
# ---------------------------------------------------------------------------

_STEP_PATTERNS = [
    re.compile(r"^Step\s+\d+[:.]\s*", re.MULTILINE | re.IGNORECASE),
    re.compile(r"^\d+[).]\s+", re.MULTILINE),
    re.compile(r"(?:First(?:ly)?|Second(?:ly)?|Third(?:ly)?|Then|Next|Finally|Lastly)[,.]?\s+", re.IGNORECASE),
]


def parse_steps(text: str, min_steps: int = 2, max_steps: int = 15) -> List[str]:
    """
    Parse a reasoning chain into discrete steps.

    Priority:
    1. Explicit numbered / labelled markers
    2. Double-newline paragraph breaks
    3. Single-newline sentence segmentation (fallback)
    """
    # Try explicit markers first
    for pattern in _STEP_PATTERNS:
        parts = pattern.split(text)
        steps = [p.strip() for p in parts if p.strip()]
        if min_steps <= len(steps) <= max_steps:
            return steps

    # Paragraph breaks
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if min_steps <= len(parts) <= max_steps:
        return parts

    # Sentence segmentation (naïve but no spacy dependency)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if min_steps <= len(sentences) <= max_steps:
        return sentences

    # Last resort: whole text as one step (will be filtered by K_valid check)
    return [text.strip()] if text.strip() else []


def problem_id(text: str) -> str:
    """Deterministic SHA-256-based ID for a problem string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------

def load_gsm8k(split: str = "train") -> List[Dict[str, Any]]:
    ds = load_dataset("gsm8k", "main", split=split)
    records = []
    skipped = 0
    for item in ds:
        answer = _extract_gsm8k_answer(item["answer"])
        if answer is None:
            skipped += 1
            continue
        steps = parse_steps(item["answer"])
        records.append({
            "problem_id": problem_id(item["question"]),
            "problem":    item["question"],
            "answer":     answer,
            "gold_steps": steps,
            "dataset":    "gsm8k",
            "split":      split,
        })
    return records, skipped


def load_math(split: str = "train") -> List[Dict[str, Any]]:
    subsets = ["algebra", "counting_and_probability", "geometry",
               "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]
    from datasets import concatenate_datasets
    ds = concatenate_datasets([
        load_dataset("EleutherAI/hendrycks_math", s, split=split) for s in subsets
    ])
    records = []
    skipped = 0
    for item in ds:
        answer = _extract_math_answer(item.get("solution", ""))
        if answer is None:
            skipped += 1
            continue
        steps = parse_steps(item.get("solution", ""))
        records.append({
            "problem_id": problem_id(item["problem"]),
            "problem":    item["problem"],
            "answer":     answer,
            "gold_steps": steps,
            "dataset":    "math",
            "split":      split,
            "level":      item.get("level", ""),
            "type":       item.get("type", ""),
        })
    return records, skipped


def load_bbh(split: str = "test") -> List[Dict[str, Any]]:
    """BIG-Bench Hard — only test split available."""
    from datasets import concatenate_datasets
    bbh_tasks = [
        "boolean_expressions","causal_judgement","date_understanding",
        "disambiguation_qa","dyck_languages","formal_fallacies",
        "geometric_shapes","hyperbaton","logical_deduction_five_objects",
        "logical_deduction_seven_objects","logical_deduction_three_objects",
        "movie_recommendation","multistep_arithmetic_two","navigate",
        "object_counting","penguins_in_a_table","reasoning_about_colored_objects",
        "ruin_names","salient_translation_error_detection","snarks",
        "sports_understanding","temporal_sequences","tracking_shuffled_objects_five_objects",
        "tracking_shuffled_objects_seven_objects","tracking_shuffled_objects_three_objects",
        "web_of_lies","word_sorting",
    ]
    parts = []
    for task in bbh_tasks:
        part = load_dataset("lukaemon/bbh", task, split=split)
        part = part.add_column("task", [task] * len(part))
        parts.append(part)
    ds = concatenate_datasets(parts)
    records = []
    skipped = 0
    for item in ds:
        answer = item.get("target", "")
        if not answer:
            skipped += 1
            continue
        records.append({
            "problem_id": problem_id(item["input"]),
            "problem":    item["input"],
            "answer":     str(answer),
            "gold_steps": [],
            "dataset":    "bbh",
            "split":      split,
            "task":       item.get("task", ""),
        })
    return records, skipped


# ---------------------------------------------------------------------------
# Main preprocessing function
# ---------------------------------------------------------------------------

def preprocess_all(output_dir: str, logger: JSONLLogger) -> None:
    """
    Load all datasets, parse answers and steps, write JSONL files.
    Called once from scripts/run_preprocess.py.
    """
    os.makedirs(output_dir, exist_ok=True)

    loaders = [
        ("gsm8k", "train", load_gsm8k, "train"),
        ("gsm8k", "test",  load_gsm8k, "test"),
        ("math",  "train", load_math,  "train"),
        ("math",  "test",  load_math,  "test"),
        ("bbh",   "test",  load_bbh,   "test"),
    ]

    total_train, total_test = 0, 0

    for dataset_name, split, loader_fn, split_arg in loaders:
        logger.info("dataset_loading", dataset=dataset_name, split=split)
        records, skipped = loader_fn(split_arg)

        out_path = os.path.join(output_dir, f"{dataset_name}_{split}.jsonl")
        with open(out_path, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")

        logger.info(
            "dataset_loaded",
            dataset=dataset_name,
            split=split,
            n_problems=len(records),
            n_filtered=skipped,
            path=out_path,
        )

        if split == "train":
            total_train += len(records)
        else:
            total_test += len(records)

    logger.info("stage_complete", total_train=total_train, total_test=total_test)


# ---------------------------------------------------------------------------
# Record loader (used by downstream stages)
# ---------------------------------------------------------------------------

def load_processed(
    data_dir: str,
    dataset: str,
    split: str,
    max_problems: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Load a preprocessed JSONL file produced by preprocess_all().

    BBH has no official train split — we deterministically partition the
    test file 70% train / 30% test so training and evaluation never overlap.

    max_problems caps the number of records returned (always applied after
    the split so the same seed always yields the same subset).
    """
    if dataset == "bbh":
        # BBH only has a test file; split it deterministically
        path = os.path.join(data_dir, "bbh_test.jsonl")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Preprocessed file not found: {path}\n"
                f"Run scripts/run_preprocess.py first."
            )
        all_records = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    all_records.append(json.loads(line))
        n_train = int(len(all_records) * 0.70)
        if split == "train":
            records = all_records[:n_train]
        else:
            records = all_records[n_train:]
    else:
        path = os.path.join(data_dir, f"{dataset}_{split}.jsonl")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Preprocessed file not found: {path}\n"
                f"Run scripts/run_preprocess.py first."
            )
        records = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

    if max_problems is not None and len(records) > max_problems:
        records = records[:max_problems]

    return records
