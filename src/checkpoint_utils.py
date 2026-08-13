"""
Checkpoint management and training timeout guard for LCRO.

CheckpointManager:
  - Saves model, optimizer, scheduler, RNG state, and metadata
  - Validates integrity via SHA-256 of metadata before restoring
  - Rotates old checkpoints, always keeps the best

WalltimeGuard:
  - Monitors elapsed training time and triggers a graceful save before the time limit
  - Handles SIGTERM and SIGUSR1 (process interruption signals)
"""

import hashlib
import json
import os
import shutil
import signal
import sys
import time
from typing import Any, Dict, List, Optional

import torch


# ---------------------------------------------------------------------------
# CheckpointManager
# ---------------------------------------------------------------------------

class CheckpointManager:
    """
    Manages checkpoint lifecycle for one training stage.

    Directory layout::

        {checkpoint_dir}/
          step_000500/
            model.pt        — state_dict (LoRA adapters or full model)
            optimizer.pt    — optimizer state
            scheduler.pt    — LR scheduler state (optional)
            rng_state.pt    — torch CPU + all CUDA RNG states
            extra.pt        — arbitrary extra state dict (optional)
            meta.json       — metadata + SHA-256 integrity hash
          best/             — hard copy of best checkpoint
          checkpoint_manifest.json
    """

    def __init__(
        self,
        checkpoint_dir: str,
        stage: str,
        metric_name: str = "val_loss",
        metric_mode: str = "min",
        keep_last: int = 3,
    ) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.stage = stage
        self.metric_name = metric_name
        self.metric_mode = metric_mode
        self.keep_last = keep_last
        self.manifest_path = os.path.join(checkpoint_dir, "checkpoint_manifest.json")

        os.makedirs(checkpoint_dir, exist_ok=True)
        self.manifest = self._load_manifest()

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save(
        self,
        step: int,
        model_state: Dict,
        optimizer_state: Dict,
        meta: Dict[str, Any],
        scheduler_state: Optional[Dict] = None,
        extra: Optional[Dict] = None,
    ) -> str:
        """Save a checkpoint. Returns the checkpoint directory path."""
        ckpt_name = f"step_{step:07d}"
        ckpt_path = os.path.join(self.checkpoint_dir, ckpt_name)
        os.makedirs(ckpt_path, exist_ok=True)

        # Build metadata
        meta_record = dict(meta)
        meta_record["step"] = step
        meta_record["stage"] = self.stage
        meta_record["saved_ts"] = time.time()

        # Save state tensors
        torch.save(model_state, os.path.join(ckpt_path, "model.pt"))
        torch.save(optimizer_state, os.path.join(ckpt_path, "optimizer.pt"))
        if scheduler_state is not None:
            torch.save(scheduler_state, os.path.join(ckpt_path, "scheduler.pt"))
        if extra is not None:
            torch.save(extra, os.path.join(ckpt_path, "extra.pt"))

        # RNG state — critical for exact resume
        rng = {
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
        torch.save(rng, os.path.join(ckpt_path, "rng_state.pt"))

        # Write metadata with integrity hash
        meta_record["meta_hash"] = self._hash_meta(meta_record)
        with open(os.path.join(ckpt_path, "meta.json"), "w") as f:
            json.dump(meta_record, f, indent=2, default=str)

        # Update manifest and rotate
        self._update_manifest(ckpt_name, ckpt_path, meta_record)
        self._rotate_old()

        return ckpt_path

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def load_latest(self, map_location: str = "cpu") -> Optional[Dict]:
        """Load the most recent valid checkpoint. Returns None if none exist."""
        if not self.manifest.get("checkpoints"):
            return None
        latest = self.manifest["checkpoints"][-1]
        return self._load(latest["path"], map_location)

    def load_best(self, map_location: str = "cpu") -> Optional[Dict]:
        """Load the best checkpoint. Returns None if none exist."""
        best_path = self.manifest.get("best_checkpoint_path")
        if not best_path or not os.path.exists(best_path):
            return None
        return self._load(best_path, map_location)

    def latest_step(self) -> int:
        """Return the step of the latest checkpoint, or 0."""
        if not self.manifest.get("checkpoints"):
            return 0
        return self.manifest["checkpoints"][-1].get("step", 0)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _load(self, ckpt_path: str, map_location: str) -> Dict:
        meta = self._validate(ckpt_path)
        result: Dict[str, Any] = {"meta": meta}
        result["model"] = torch.load(
            os.path.join(ckpt_path, "model.pt"), map_location=map_location
        )
        result["optimizer"] = torch.load(
            os.path.join(ckpt_path, "optimizer.pt"), map_location=map_location
        )
        for fname, key in [("scheduler.pt", "scheduler"), ("rng_state.pt", "rng"), ("extra.pt", "extra")]:
            fpath = os.path.join(ckpt_path, fname)
            if os.path.exists(fpath):
                result[key] = torch.load(fpath, map_location=map_location)
        return result

    def _validate(self, ckpt_path: str) -> Dict:
        meta_path = os.path.join(ckpt_path, "meta.json")
        if not os.path.exists(meta_path):
            raise RuntimeError(f"Checkpoint missing meta.json: {ckpt_path}")
        with open(meta_path) as f:
            meta = json.load(f)
        stored = meta.pop("meta_hash", None)
        expected = self._hash_meta(meta)
        if stored != expected:
            raise RuntimeError(
                f"Checkpoint corrupted (hash mismatch): {ckpt_path}\n"
                f"  stored={stored}, expected={expected}"
            )
        meta["meta_hash"] = stored
        return meta

    @staticmethod
    def _hash_meta(meta: Dict) -> str:
        clean = {k: v for k, v in meta.items() if k != "meta_hash"}
        s = json.dumps(clean, sort_keys=True, default=str)
        return hashlib.sha256(s.encode()).hexdigest()[:16]

    def _update_manifest(self, ckpt_name: str, ckpt_path: str, meta: Dict) -> None:
        entry = {"name": ckpt_name, "path": ckpt_path, "step": meta.get("step", 0)}
        metric_val = meta.get(self.metric_name)
        if metric_val is not None:
            entry[self.metric_name] = metric_val
        self.manifest.setdefault("checkpoints", []).append(entry)

        # Update best
        best_val = self.manifest.get("best_metric_value")
        if metric_val is not None and (
            best_val is None
            or (self.metric_mode == "min" and metric_val < best_val)
            or (self.metric_mode == "max" and metric_val > best_val)
        ):
            self.manifest["best_metric_value"] = metric_val
            self.manifest["best_checkpoint_path"] = ckpt_path
            self.manifest["best_step"] = meta.get("step", 0)
            # Hard copy (not symlink) for portability across filesystems
            best_dir = os.path.join(self.checkpoint_dir, "best")
            if os.path.exists(best_dir):
                shutil.rmtree(best_dir)
            shutil.copytree(ckpt_path, best_dir)

        self._save_manifest()

    def _rotate_old(self) -> None:
        all_ckpts: List[Dict] = self.manifest.get("checkpoints", [])
        best_path = self.manifest.get("best_checkpoint_path")
        to_delete = all_ckpts[: max(0, len(all_ckpts) - self.keep_last)]
        for entry in to_delete:
            p = entry.get("path", "")
            if p != best_path and os.path.exists(p):
                shutil.rmtree(p)
        self.manifest["checkpoints"] = all_ckpts[max(0, len(all_ckpts) - self.keep_last):]
        self._save_manifest()

    def _load_manifest(self) -> Dict:
        if os.path.exists(self.manifest_path):
            with open(self.manifest_path) as f:
                return json.load(f)
        return {"stage": self.stage, "checkpoints": []}

    def _save_manifest(self) -> None:
        with open(self.manifest_path, "w") as f:
            json.dump(self.manifest, f, indent=2, default=str)


# ---------------------------------------------------------------------------
# WalltimeGuard
# ---------------------------------------------------------------------------

class WalltimeGuard:
    """
    Detects an approaching training time limit and handles SIGTERM / SIGUSR1.

    Usage::

        guard = WalltimeGuard("48:00:00", buffer_minutes=30)
        for step, batch in enumerate(dataloader):
            if guard.should_save_and_exit():
                save_checkpoint(...)
                logger.log("walltime_exit", step=step)
                sys.exit(0)
            ...train...
    """

    def __init__(self, walltime_str: str = "48:00:00", buffer_minutes: int = 30) -> None:
        self._start = time.time()
        self._walltime_s = self._parse(walltime_str)
        self._buffer_s = buffer_minutes * 60
        self._triggered = False
        signal.signal(signal.SIGTERM, self._handle)
        signal.signal(signal.SIGUSR1, self._handle)

    def should_save_and_exit(self) -> bool:
        if self._triggered:
            return True
        remaining = self._walltime_s - (time.time() - self._start)
        return remaining < self._buffer_s

    def remaining_seconds(self) -> float:
        return max(0.0, self._walltime_s - (time.time() - self._start))

    def _handle(self, signum: int, _frame: Any) -> None:
        print(f"\n[WalltimeGuard] Signal {signum} received — triggering graceful save.", flush=True)
        self._triggered = True

    @staticmethod
    def _parse(s: str) -> float:
        parts = s.strip().split(":")
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
        raise ValueError(f"Cannot parse walltime: {s!r}. Expected HH:MM:SS.")
