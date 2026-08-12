"""
Trajectory generator for LCRO.

For each problem, generates K=8 reasoning trajectories by sampling from the
policy model. Saves output as gzipped JSONL shards with resume support:
completed problem IDs are tracked so job-scheduler restarts continue from where they left off.

Compatible with: transformers==4.45.0, peft==0.10.0, torch==2.0.1+cu117
No bitsandbytes — bfloat16 full weights with LoRA.
"""

import gzip
import json
import os
import re
import time
from typing import Any, Dict, List, Optional

import torch

from src.dataset.preprocessor import parse_steps
from src.logging_utils import JSONLLogger
from src.reproducibility import set_global_seed, make_run_seed


# ---------------------------------------------------------------------------
# Answer extraction (used for r_task computation)
# ---------------------------------------------------------------------------

_GSM8K_RE     = re.compile(r"####\s*([\-\d,]+)")
_MATH_RE      = re.compile(r"\\boxed\{([^}]+)\}")
_ANSWER_RE    = re.compile(r"[Tt]he answer is[:\s]+(.+?)(?:\.|$)", re.MULTILINE)
_ANS_WORD_RE  = re.compile(r"(?:[Aa]nswer|[Rr]esult|[Tt]otal)[:\s]+\$?([\-]?\d[\d,\.]*)")
_EQ_LAST_RE   = re.compile(r"=\s*\$?([\-]?\d[\d,]*)")
_NUMBER_RE    = re.compile(r"\$?([\-]?\d[\d,]*)")
_THINK_RE     = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def strip_think_tags(text: str) -> str:
    """For DeepSeek-R1 style output: extract content after </think> for answer parsing."""
    if "</think>" in text:
        return text.split("</think>", 1)[-1].strip()
    return text


def extract_think_steps(text: str) -> Optional[str]:
    """Return the content inside <think>...</think> if present."""
    m = _THINK_RE.search(text)
    return m.group(1).strip() if m else None


def extract_answer(text: str, dataset: str) -> Optional[str]:
    # DeepSeek-R1 style: answer follows </think> tag
    text = strip_think_tags(text)
    if dataset == "gsm8k":
        # Try standard GSM8K format first
        m = _GSM8K_RE.search(text)
        if m:
            return m.group(1).replace(",", "").strip()
        # "The answer is X" / "Answer: X"
        m = _ANSWER_RE.search(text) or _ANS_WORD_RE.search(text)
        if m:
            return m.group(1).replace(",", "").strip()
        # Last "= <number>" in text (final arithmetic result)
        nums = _EQ_LAST_RE.findall(text)
        if nums:
            return nums[-1].replace(",", "").strip()
        # Last standalone number in text as last resort
        nums = _NUMBER_RE.findall(text)
        return nums[-1].replace(",", "").strip() if nums else None
    if dataset == "math":
        m = _MATH_RE.search(text)
        return m.group(1).strip() if m else None
    m = _ANSWER_RE.search(text)
    return m.group(1).strip() if m else text.strip().split("\n")[-1].strip()


def normalize_answer(ans: str) -> str:
    """Lowercase, strip whitespace, remove trailing punctuation."""
    return ans.lower().strip().rstrip(".")


def is_correct(predicted: Optional[str], gold: str, dataset: str) -> float:
    """Returns 1.0 if correct, 0.0 otherwise."""
    if predicted is None:
        return 0.0
    return 1.0 if normalize_answer(predicted) == normalize_answer(gold) else 0.0


# ---------------------------------------------------------------------------
# Prompt formatting
# ---------------------------------------------------------------------------

COT_PROMPT_TEMPLATE = (
    "Solve the following problem step by step. "
    "Show each reasoning step clearly.\n\n"
    "Problem: {problem}\n\n"
    "Solution: (After your reasoning, end with exactly: 'The answer is: <your answer>')\n"
)


def format_prompt(problem: str) -> str:
    return COT_PROMPT_TEMPLATE.format(problem=problem.strip())


# ---------------------------------------------------------------------------
# Model loading (no bitsandbytes — bfloat16 LoRA on V100)
# ---------------------------------------------------------------------------

def load_policy_model(
    model_name: str,
    lora_checkpoint: Optional[str] = None,
    device_map: str = "auto",
    trust_remote_code: bool = False,
) -> tuple:
    """
    Load base model in bfloat16 with optional LoRA adapter.
    sdpa attention (not flash_attention_2 — V100 is pre-Ampere).
    Heavy imports deferred to avoid macOS fork issues.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    # Fix missing bos_token_id (Qwen, some base models)
    if tokenizer.bos_token_id is None:
        tokenizer.bos_token_id = tokenizer.eos_token_id

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            attn_implementation="sdpa",
            trust_remote_code=trust_remote_code,
        )
    except Exception:
        # Some models (OpenELM) don't support sdpa — fall back to eager
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
        )

    if lora_checkpoint is not None:
        from peft import PeftModel  # noqa: PLC0415
        model = PeftModel.from_pretrained(model, lora_checkpoint)
        model = model.merge_and_unload()

    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# Resume state
# ---------------------------------------------------------------------------

def load_resume_state(state_path: str) -> set:
    """Return set of already-completed problem_ids."""
    if not os.path.exists(state_path):
        return set()
    with open(state_path) as f:
        state = json.load(f)
    return set(state.get("completed_problem_ids", []))


def save_resume_state(
    state_path: str,
    completed_ids: set,
    model: str,
    dataset: str,
    total: int,
) -> None:
    state = {
        "model":                model,
        "dataset":              dataset,
        "completed_count":      len(completed_ids),
        "total_count":          total,
        "completed_problem_ids": list(completed_ids),
    }
    # Atomic write via temp file
    tmp = state_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f)
    os.replace(tmp, state_path)


# ---------------------------------------------------------------------------
# Main generation function
# ---------------------------------------------------------------------------

def generate_trajectories(
    problems: List[Dict[str, Any]],
    model_name: str,
    dataset_name: str,
    output_dir: str,
    resume_state_path: str,
    config: Dict[str, Any],
    logger: JSONLLogger,
    gpu_idx: int = 0,
    n_shards: int = 2,
    shard_idx: int = 0,
    lora_checkpoint: Optional[str] = None,
    trust_remote_code: bool = False,
) -> None:
    """
    Generate K trajectories per problem for one (model, dataset) pair.

    Args:
        problems:          list of preprocessed problem dicts
        model_name:        HF model name or local path
        dataset_name:      "gsm8k" | "math" | "bbh"
        output_dir:        where to write shard files
        resume_state_path: JSON file tracking completed problem_ids
        config:            lcro_config.json["generation"] section
        logger:            JSONLLogger
        gpu_idx:           which GPU to use (for 2-GPU parallel sharding)
        n_shards:          total number of shards (usually 2 per node)
        shard_idx:         which shard this process handles
    """
    os.makedirs(output_dir, exist_ok=True)

    K            = config.get("K", 8)
    temperature  = config.get("temperature", 0.7)
    top_p        = config.get("top_p", 0.9)
    max_tokens   = config.get("max_new_tokens", 512)
    min_steps    = config.get("min_steps", 2)
    max_steps    = config.get("max_steps", 15)
    shard_size   = config.get("shard_size", 1000)
    save_every   = config.get("save_every_n_problems", 500)

    # Set deterministic seed for this shard
    seed = make_run_seed(model_name, dataset_name, shard_idx)
    set_global_seed(seed)

    device = torch.device(f"cuda:{gpu_idx}" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_policy_model(
        model_name, lora_checkpoint, trust_remote_code=trust_remote_code,
    )

    # Shard problems across GPUs
    my_problems = [p for i, p in enumerate(problems) if i % n_shards == shard_idx]

    # Resume: skip already-completed problems
    completed_ids = load_resume_state(resume_state_path)
    remaining     = [p for p in my_problems if p["problem_id"] not in completed_ids]

    logger.info(
        "start",
        model=model_name,
        dataset=dataset_name,
        shard_idx=shard_idx,
        n_total=len(my_problems),
        n_already_done=len(completed_ids),
        n_remaining=len(remaining),
        K=K,
        temperature=temperature,
        seed=seed,
    )

    t_start      = time.time()
    shard_buffer: List[Dict] = []
    current_shard = 0

    for prob_idx, problem in enumerate(remaining):
        pid = problem["problem_id"]
        prompt = format_prompt(problem["problem"])

        # Tokenize prompt — repeat K times for batched generation on A100 80GB
        enc_single = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
        enc = {k: v.repeat(K, 1).to(device) for k, v in enc_single.items()}

        prompt_len = enc_single["input_ids"].shape[1]

        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        trajectories = []
        for k in range(out.shape[0]):
            gen_ids = out[k][prompt_len:]
            text = tokenizer.decode(gen_ids, skip_special_tokens=True)

            # For DeepSeek-R1: parse steps from <think> block if present
            think_content = extract_think_steps(text)
            steps = parse_steps(
                think_content if think_content else text,
                min_steps=min_steps, max_steps=max_steps,
            )
            pred_ans = extract_answer(text, dataset_name)
            r_task   = is_correct(pred_ans, problem["answer"], dataset_name)

            if len(steps) >= min_steps:
                trajectories.append({
                    "steps":          steps,
                    "raw_text":       text,
                    "predicted_ans":  pred_ans,
                    "r_task":         r_task,
                })

        k_valid = len(trajectories)
        shard_buffer.append({
            "problem_id": pid,
            "problem":    problem["problem"],
            "answer":     problem["answer"],
            "dataset":    dataset_name,
            "model":      model_name,
            "trajectories": trajectories,
        })

        completed_ids.add(pid)

        # Periodic progress log
        if (prob_idx + 1) % 50 == 0:
            elapsed = time.time() - t_start
            done    = len(completed_ids)
            eta     = (elapsed / max(done, 1)) * (len(my_problems) - done)
            logger.info(
                "progress",
                model=model_name,
                dataset=dataset_name,
                completed=done,
                total=len(my_problems),
                pct=round(done / len(my_problems) * 100, 1),
                eta_s=round(eta, 0),
                throughput_prob_per_hr=round(done / max(elapsed / 3600, 1e-6), 1),
            )

        # Write shard
        if len(shard_buffer) >= shard_size:
            _write_shard(shard_buffer, output_dir, current_shard, shard_idx, logger)
            shard_buffer = []
            current_shard += 1

        # Save resume state
        if (prob_idx + 1) % save_every == 0:
            save_resume_state(resume_state_path, completed_ids, model_name, dataset_name, len(my_problems))

    # Flush remaining buffer
    if shard_buffer:
        _write_shard(shard_buffer, output_dir, current_shard, shard_idx, logger)

    save_resume_state(resume_state_path, completed_ids, model_name, dataset_name, len(my_problems))
    logger.info(
        "stage_complete",
        model=model_name,
        dataset=dataset_name,
        n_problems=len(my_problems),
        elapsed_s=round(time.time() - t_start, 1),
    )


def _write_shard(
    buffer: List[Dict],
    output_dir: str,
    shard_num: int,
    shard_idx: int,
    logger: JSONLLogger,
) -> None:
    fname = f"shard_{shard_num:04d}_gpu{shard_idx}.jsonl.gz"
    fpath = os.path.join(output_dir, fname)
    with gzip.open(fpath, "wt") as f:
        for rec in buffer:
            f.write(json.dumps(rec) + "\n")
    size_mb = os.path.getsize(fpath) / (1024 * 1024)
    logger.info("shard_written", path=fpath, n_records=len(buffer), size_mb=round(size_mb, 2))
