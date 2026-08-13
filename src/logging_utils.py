"""
Structured JSONL logger for LCRO.

Writes every event as a single JSON line to a JSONL file (append mode,
line-buffered — safe across process restarts) and echoes human-readable output
to stderr via stdlib logging. No external dependencies (no wandb, no loguru).
"""

import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Optional


class JSONLLogger:
    """
    Append-mode JSONL structured logger.

    Each call to log() writes exactly one JSON line containing:
      ts, run_id, job_id, node, stage, event, level, **kwargs
    """

    def __init__(
        self,
        log_path: str,
        stage: str,
        run_id: Optional[str] = None,
    ) -> None:
        self.stage = stage
        self.job_id = os.environ.get("JOB_ID", os.environ.get("SLURM_JOB_ID", "local"))
        self.node = os.environ.get("HOSTNAME", "unknown")
        self.run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self._start_ts = time.time()

        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        # Append mode: safe on process restart
        self._fh = open(log_path, "a", buffering=1)

        # Human-readable stderr logger
        self._logger = logging.getLogger(f"lcro.{stage}")
        if not self._logger.handlers:
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s | %(name)-24s | %(levelname)-7s | %(message)s",
                    datefmt="%Y-%m-%dT%H:%M:%S",
                )
            )
            self._logger.addHandler(handler)
            self._logger.setLevel(logging.INFO)
            self._logger.propagate = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def log(self, event: str, level: str = "INFO", **kwargs: Any) -> None:
        record: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": round(time.time() - self._start_ts, 2),
            "run_id": self.run_id,
            "job_id": self.job_id,
            "node": self.node,
            "stage": self.stage,
            "event": event,
            "level": level,
        }
        record.update(kwargs)
        self._fh.write(json.dumps(record, default=str) + "\n")

        # Echo brief summary to stderr
        summary = " ".join(
            f"{k}={v}"
            for k, v in kwargs.items()
            if k not in {"ts", "run_id", "job_id", "node", "stage"}
            and not isinstance(v, (list, dict))
        )
        msg = f"[{event}] {summary}"
        log_fn = getattr(self._logger, level.lower(), self._logger.info)
        log_fn(msg)

    def info(self, event: str, **kwargs: Any) -> None:
        self.log(event, level="INFO", **kwargs)

    def warning(self, event: str, **kwargs: Any) -> None:
        self.log(event, level="WARNING", **kwargs)

    def error(self, event: str, **kwargs: Any) -> None:
        self.log(event, level="ERROR", **kwargs)

    def close(self) -> None:
        self._fh.flush()
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
