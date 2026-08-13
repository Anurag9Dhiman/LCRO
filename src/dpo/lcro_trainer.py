"""
LCROTrainer — Logical Consistency Regularized Optimization.

Subclasses TRL DPOTrainer (trl==0.8.6) to add:
  1. Consistency regularization: chosen V_phi > rejected V_phi
  2. Uncertainty penalty: high variance in V_phi scores across the pair
  3. Pre-computed reference log-probs (no reference forward pass during training)
  4. Per-step JSONL logging (no wandb required)
  5. Time-limit-aware checkpointing (graceful save before training is interrupted)

Compatible with:
  - trl==0.8.6
  - transformers==4.45.0
  - peft==0.10.0
  - torch==2.0.1 + CUDA 11.7
  - bfloat16 (no fp16, no bitsandbytes)
"""

import os
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOTrainer
from transformers import TrainingArguments

from src.checkpoint_utils import CheckpointManager, WalltimeGuard
from src.dpo.ref_logprobs import load_ref_cache, validate_ref_cache
from src.logging_utils import JSONLLogger


# ---------------------------------------------------------------------------
# Model loading (V100-safe: bfloat16 LoRA, sdpa attention, no bitsandbytes)
# ---------------------------------------------------------------------------

def load_policy_for_training(
    model_name: str,
    lora_config_dict: Dict[str, Any],
) -> Tuple[nn.Module, AutoTokenizer]:
    """
    Load base model in bfloat16 with LoRA adapters attached.
    No quantization (bitsandbytes not available on CUDA 11.7).
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = "left"   # mandatory for correct DPO log-prob computation
    # TRL 0.8.6 tokenize_row unconditionally prepends bos_token_id; if it is None
    # (e.g. Qwen2 has no BOS token), input_ids gets a None element and the DataLoader
    # collator crashes with "NoneType cannot be interpreted as an integer".
    if tokenizer.bos_token_id is None:
        tokenizer.bos_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",    # V100-compatible (no flash_attention_2)
    )

    lora_cfg = LoraConfig(
        r=lora_config_dict.get("r", 16),
        lora_alpha=lora_config_dict.get("alpha", 32),
        target_modules=lora_config_dict.get(
            "target_modules",
            ["q_proj", "v_proj", "k_proj", "o_proj"],
        ),
        lora_dropout=lora_config_dict.get("dropout", 0.05),
        task_type=TaskType.CAUSAL_LM,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()   # required for LoRA gradient flow
    model.print_trainable_parameters()

    return model, tokenizer


def load_reference_model(model_name: str) -> nn.Module:
    """Load frozen reference model for DPO (no LoRA, no grad)."""
    ref = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _lora_state_dict(model) -> dict:
    """Return only trainable (LoRA) parameters — ~200MB instead of ~14GB."""
    return {k: v.cpu() for k, v in model.named_parameters() if v.requires_grad}


# ---------------------------------------------------------------------------
# LCRO Trainer
# ---------------------------------------------------------------------------

class LCROTrainer(DPOTrainer):
    """
    Extends TRL DPOTrainer with LCRO regularization.

    Extra loss terms:
      loss_consistency:  F.relu(v_rejected - v_chosen).mean()
                         — penalises cases where rejected has higher V_phi
      loss_uncertainty:  Var([v_chosen, v_rejected], dim=pair)
                         — penalises unstable V_phi signals within a pair

    Pre-computed ref log-probs:
      When ref_cache is provided, reference forward passes are skipped
      entirely during training. Saves ~40% compute.

    Logging:
      Every step and eval event is written to the JSONLLogger.
      No wandb / internet required.
    """

    def __init__(
        self,
        *args,
        lambda_c: float = 0.5,
        lambda_u: float = 0.1,
        sft_alpha: float = 0.1,
        ref_cache: Optional[Dict[str, Dict[str, float]]] = None,
        jsonl_logger: Optional[JSONLLogger] = None,
        walltime_guard: Optional[WalltimeGuard] = None,
        checkpoint_manager: Optional[CheckpointManager] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.lambda_c          = lambda_c
        self.lambda_u          = lambda_u
        self.sft_alpha         = sft_alpha
        self._ref_cache        = ref_cache       # pair_id -> {chosen_logp, rejected_logp}
        self._jsonl_logger     = jsonl_logger
        self._walltime_guard   = walltime_guard
        self._ckpt_mgr         = checkpoint_manager

    # ------------------------------------------------------------------
    # Override: inject LCRO terms into the DPO loss
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        model: nn.Module,
        inputs: Dict[str, torch.Tensor],
        return_outputs: bool = False,
    ) -> Union[torch.Tensor, Tuple]:
        # Time-limit check — save and exit gracefully if the process is about to be interrupted
        if self._walltime_guard is not None and self._walltime_guard.should_save_and_exit():
            self._save_walltime_checkpoint()
            sys.exit(0)

        device = next(model.parameters()).device

        # Inject cached ref logprobs into the batch dict so concatenated_forward
        # callers downstream can retrieve them. TRL 0.8.6's get_batch_loss_metrics
        # also picks them up via: if "reference_chosen_logps" in batch: ...
        inputs = dict(inputs)  # shallow copy — safe to mutate
        if self._ref_cache is not None:
            pair_ids = inputs.get("pair_id", [])
            chosen_lps  = [self._ref_cache.get(str(pid), {}).get("chosen_logp",   0.0) for pid in pair_ids]
            rejected_lps = [self._ref_cache.get(str(pid), {}).get("rejected_logp", 0.0) for pid in pair_ids]
            inputs["reference_chosen_logps"]   = torch.tensor(chosen_lps,   dtype=torch.float32, device=device)
            inputs["reference_rejected_logps"] = torch.tensor(rejected_lps, dtype=torch.float32, device=device)

        # Get per-sample policy log-probs via concatenated forward pass.
        # TRL 0.8.6 concatenated_forward returns (chosen_logps, rejected_logps, chosen_logits, rejected_logits).
        policy_chosen_logps, policy_rejected_logps, _, _ = self.concatenated_forward(model, inputs)
        policy_chosen_logps   = policy_chosen_logps.to(torch.float32)
        policy_rejected_logps = policy_rejected_logps.to(torch.float32)

        ref_chosen_lps   = inputs.get("reference_chosen_logps",   torch.zeros_like(policy_chosen_logps))
        ref_rejected_lps = inputs.get("reference_rejected_logps", torch.zeros_like(policy_rejected_logps))
        if not isinstance(ref_chosen_lps, torch.Tensor):
            ref_chosen_lps = torch.tensor(ref_chosen_lps, dtype=torch.float32, device=device)
        if not isinstance(ref_rejected_lps, torch.Tensor):
            ref_rejected_lps = torch.tensor(ref_rejected_lps, dtype=torch.float32, device=device)
        ref_chosen_lps   = ref_chosen_lps.to(device=device,   dtype=torch.float32)
        ref_rejected_lps = ref_rejected_lps.to(device=device, dtype=torch.float32)

        # Per-sample β·log_ratio rewards
        chosen_rewards   = self.beta * (policy_chosen_logps   - ref_chosen_lps)
        rejected_rewards = self.beta * (policy_rejected_logps - ref_rejected_lps)

        def _to_ft(x):
            if not isinstance(x, torch.Tensor):
                return torch.tensor(x, dtype=torch.float32, device=device)
            return x.to(dtype=torch.float32, device=device)

        # Aggregate V_phi scores and step-level variances from the dataset
        v_chosen       = _to_ft(inputs.get("chosen_v_phi_score",   torch.zeros(1)))
        v_rejected     = _to_ft(inputs.get("rejected_v_phi_score", torch.zeros(1)))
        sigma_chosen   = _to_ft(inputs.get("chosen_step_var",      torch.zeros(1)))
        sigma_rejected = _to_ft(inputs.get("rejected_step_var",    torch.zeros(1)))

        # LCRO objective (paper Eq 12): embed logical signals inside the DPO margin
        #   adjusted_logit = β(log π_θ/π_ref chosen − log π_θ/π_ref rejected)
        #                    + λ_c · (v_chosen − v_rejected)   ← consistency
        #                    − λ_u · (σ_chosen − σ_rejected)   ← uncertainty
        logic_margin     = v_chosen   - v_rejected
        uncertainty_diff = sigma_chosen - sigma_rejected
        adjusted_logit   = (
            (chosen_rewards - rejected_rewards)
            + self.lambda_c * logic_margin
            - self.lambda_u * uncertainty_diff
        )

        dpo_loss = -F.logsigmoid(adjusted_logit).mean()

        # SFT loss on chosen trajectories — prevents catastrophic forgetting.
        # policy_chosen_logps is the summed log-prob of the chosen response;
        # negating it gives the cross-entropy (SFT) objective.
        sft_loss = -policy_chosen_logps.mean()
        loss_total = (1.0 - self.sft_alpha) * dpo_loss + self.sft_alpha * sft_loss

        if self._jsonl_logger is not None:
            base_margin = (chosen_rewards - rejected_rewards).mean()
            self._jsonl_logger.info(
                "step",
                step=self.state.global_step,
                epoch_frac=round(float(self.state.epoch), 4),
                loss_total=round(float(loss_total.item()), 6),
                base_dpo_margin=round(float(base_margin.item()), 6),
                logic_margin=round(float(logic_margin.mean().item()), 6),
                uncertainty_diff=round(float(uncertainty_diff.mean().item()), 6),
                chosen_reward=round(float(chosen_rewards.mean().item()), 6),
                rejected_reward=round(float(rejected_rewards.mean().item()), 6),
                reward_margin=round(float(base_margin.item()), 6),
                gpu0_mem_gb=round(torch.cuda.memory_allocated(0) / 1e9, 2) if torch.cuda.is_available() else 0,
            )

        if return_outputs:
            return loss_total, {"chosen_rewards": chosen_rewards, "rejected_rewards": rejected_rewards}
        return loss_total

    # ------------------------------------------------------------------
    # Walltime checkpoint
    # ------------------------------------------------------------------

    def _save_walltime_checkpoint(self) -> None:
        if self._ckpt_mgr is None:
            return
        step = self.state.global_step
        raw_model = (
            self.model.module if hasattr(self.model, "module") else self.model
        )
        self._ckpt_mgr.save(
            step,
            model_state=_lora_state_dict(raw_model),
            optimizer_state=self.optimizer.state_dict(),
            meta={"step": step, "reason": "walltime_exit",
                  "val_reward_margin": getattr(self.state, "best_metric", None)},
            scheduler_state=self.lr_scheduler.state_dict() if self.lr_scheduler else None,
        )
        if self._jsonl_logger:
            self._jsonl_logger.info("walltime_exit", step=step)


# ---------------------------------------------------------------------------
# Training orchestration  (called from scripts/run_dpo_training.py)
# ---------------------------------------------------------------------------

def run_lcro_training(
    model_path: str,
    model_slug: str,
    dataset: str,
    pairs_dir: str,
    ref_cache_path: str,
    verifier_ckpt: str,
    verifier_model_name: str,
    output_dir: str,
    training_cfg: Dict[str, Any],
    reward_cfg: Dict[str, Any],
    lora_cfg: Dict[str, Any],
    resume: bool,
    walltime_hours: float,
    device: str,
    logger: JSONLLogger,
    seed: int = 42,
    data_dir: str = "data/processed",
) -> None:
    """
    Orchestrate LCRO DPO training for one (model, dataset) combination.

    Steps:
      1. Load preference pairs from pairs_dir
      2. Build a HuggingFace Dataset with prompt/chosen/rejected + custom fields
      3. Validate + load pre-computed reference log-prob cache
      4. Load policy model (LoRA on bfloat16)
      5. Create LCROTrainer and run training
      6. Save final checkpoint
    """
    # Deferred imports — avoids fork-crash on multi-node launch
    from datasets import Dataset as HFDataset  # noqa: PLC0415

    from src.dataset.preference_builder import load_pairs_gz  # noqa: PLC0415
    from src.dataset.preprocessor import load_processed  # noqa: PLC0415
    from src.dpo.ref_logprobs import load_ref_cache, validate_ref_cache  # noqa: PLC0415
    from src.reproducibility import set_global_seed  # noqa: PLC0415
    from src.trajectory.generator import format_prompt  # noqa: PLC0415

    set_global_seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    # ── 1. Build problem_id → prompt lookup ──────────────────────────────
    # Scored trajectories don't carry the problem text, so we load it from
    # the preprocessed split to construct proper DPO prompts.
    pid_to_prompt: Dict[str, str] = {}
    try:
        problems = load_processed(data_dir, dataset, "train")
        pid_to_prompt = {p["problem_id"]: format_prompt(p["problem"]) for p in problems}
        logger.info("prompt_lookup_built", n_problems=len(pid_to_prompt))
    except Exception as exc:
        logger.warning("prompt_lookup_failed", error=str(exc),
                       note="prompts will be empty strings — DPO loss less accurate")

    # ── 2. Load preference pairs ──────────────────────────────────────────
    train_path = os.path.join(pairs_dir, "pairs_train.jsonl.gz")
    val_path   = os.path.join(pairs_dir, "pairs_val.jsonl.gz")

    train_pairs = load_pairs_gz(train_path)
    val_pairs   = load_pairs_gz(val_path)
    logger.info("pairs_loaded", n_train=len(train_pairs), n_val=len(val_pairs))

    def _to_hf_dataset(pairs: List[Dict[str, Any]]) -> HFDataset:
        """Convert raw pair dicts to HuggingFace Dataset for TRL DPOTrainer."""
        rows = []
        for p in pairs:
            rows.append({
                # TRL DPOTrainer requires these three string columns
                "prompt":               pid_to_prompt.get(p["problem_id"], ""),
                "chosen":               p["chosen_text"],
                "rejected":             p["rejected_text"],
                # Custom columns: preserved by remove_unused_columns=False
                # and consumed by LCROTrainer.compute_loss()
                "pair_id":              p["pair_id"],
                "chosen_v_phi_score":   float(p.get("chosen_C_tau",    0.0)),
                "rejected_v_phi_score": float(p.get("rejected_C_tau",  0.0)),
                "chosen_step_var":      float(p.get("chosen_step_var",  0.0)),
                "rejected_step_var":    float(p.get("rejected_step_var", 0.0)),
            })
        return HFDataset.from_list(rows)

    train_dataset = _to_hf_dataset(train_pairs)
    eval_dataset  = _to_hf_dataset(val_pairs)

    # ── 3. Load reference log-prob cache ─────────────────────────────────
    # Validation was already done in step 06 (run_ref_logprobs.py); skip here.
    ref_cache = load_ref_cache(ref_cache_path)
    logger.info("ref_cache_loaded", n_cached_pairs=len(ref_cache))

    # ── 4. Load policy model with LoRA ────────────────────────────────────
    model, tokenizer = load_policy_for_training(model_path, lora_cfg)

    # ── 5a. Infrastructure: CheckpointManager + WalltimeGuard ────────────
    ckpt_mgr = CheckpointManager(
        output_dir,
        stage="dpo",
        metric_name="reward_margin",
        metric_mode="max",
        keep_last=training_cfg.get("keep_last_checkpoints", 5),
    )

    # Convert float hours → "HH:MM:SS" for WalltimeGuard
    h = int(walltime_hours)
    m = int((walltime_hours % 1) * 60)
    guard = WalltimeGuard(
        f"{h:02d}:{m:02d}:00",
        buffer_minutes=training_cfg.get("walltime_buffer_minutes", 30),
    )

    # ── 5b. Build TRL DPOConfig ───────────────────────────────────────────
    dpo_config = build_dpo_config(
        output_dir,
        config={"training": training_cfg},
        model_name=model_path,
    )

    # ── 5c. Create LCROTrainer ────────────────────────────────────────────
    # TRL 0.8.6: beta/max_length/max_prompt_length go to DPOTrainer.__init__,
    # not TrainingArguments. ref_model=None because we use pre-computed cache.
    trainer = LCROTrainer(
        model=model,
        ref_model=None,
        args=dpo_config,
        beta=training_cfg.get("beta", 0.1),
        max_length=training_cfg.get("max_length", 1024),
        max_prompt_length=training_cfg.get("max_prompt_length", 256),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        lambda_c=training_cfg.get("lambda_c", 0.5),
        lambda_u=training_cfg.get("lambda_u", 0.1),
        sft_alpha=training_cfg.get("sft_alpha", 0.1),
        ref_cache=ref_cache,
        jsonl_logger=logger,
        walltime_guard=guard,
        checkpoint_manager=ckpt_mgr,
    )

    # ── 5d. Resume: restore model weights from latest checkpoint ─────────
    # Optimizer state is not restored (starts fresh) — momentum is lost but
    # model weights are preserved, which is what matters for job requeue.
    if resume:
        latest = ckpt_mgr.load_latest()
        if latest is not None:
            raw = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
            # Checkpoint contains only LoRA weights — strict=False skips frozen base params
            raw.load_state_dict(latest["model"], strict=False)
            if "rng" in latest:
                torch.set_rng_state(latest["rng"]["torch_cpu"])
                if torch.cuda.is_available() and latest["rng"].get("torch_cuda"):
                    torch.cuda.set_rng_state_all(latest["rng"]["torch_cuda"])
            logger.info("resumed", checkpoint_step=latest["meta"].get("step", 0))
        else:
            logger.warning("resume_requested_but_no_checkpoint_found",
                           output_dir=output_dir)

    # ── 5e. Train ─────────────────────────────────────────────────────────
    logger.info("train_start",
                model=model_slug, dataset=dataset,
                n_train=len(train_pairs), n_val=len(val_pairs),
                lambda_c=training_cfg.get("lambda_c", 0.5),
                lambda_u=training_cfg.get("lambda_u", 0.1))
    trainer.train()

    # ── 6. Save final checkpoint ──────────────────────────────────────────
    step = trainer.state.global_step
    raw  = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
    opt_state = trainer.optimizer.state_dict() if trainer.optimizer is not None else {}
    sch_state = trainer.lr_scheduler.state_dict() if trainer.lr_scheduler is not None else None
    ckpt_mgr.save(
        step,
        model_state=_lora_state_dict(raw),
        optimizer_state=opt_state,
        scheduler_state=sch_state,
        meta={"step": step, "reason": "train_complete",
              "reward_margin": getattr(trainer.state, "best_metric", None)},
    )

    # Save LoRA adapter in HuggingFace format so evaluation can load with PeftModel.from_pretrained
    adapter_dir = os.path.join(output_dir, "final_adapter")
    raw.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    logger.info("adapter_saved", adapter_dir=adapter_dir)

    logger.info("train_complete", model=model_slug, dataset=dataset,
                final_step=step, output_dir=output_dir)


# ---------------------------------------------------------------------------
# Build DPOConfig (trl==0.8.6 compatible)
# ---------------------------------------------------------------------------

def build_dpo_config(
    output_dir: str,
    config: Dict[str, Any],
    model_name: str,
) -> TrainingArguments:
    """
    Build TrainingArguments for TRL 0.8.6 DPOTrainer.
    beta/max_length/max_prompt_length go directly to DPOTrainer.__init__, not here.
    """
    training = config.get("training", {})
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=training.get("num_epochs", 3),
        per_device_train_batch_size=training.get("per_device_train_batch_size", 1),
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=training.get("gradient_accumulation_steps", 16),
        learning_rate=training.get("learning_rate", 5e-7),
        warmup_ratio=training.get("warmup_ratio", 0.1),
        lr_scheduler_type=training.get("lr_scheduler_type", "cosine"),
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        optim="adamw_torch_fused",
        remove_unused_columns=False,
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=training.get("eval_every_n_steps", 500),
        save_strategy="no",
        report_to="none",
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        label_names=["chosen_input_ids"],
    )
