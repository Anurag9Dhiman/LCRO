"""
Exact SHA-256 trajectory deduplication for LCRO.

Two trajectories are duplicates ONLY if their raw_text is character-for-character
identical. No fuzzy matching, no normalization — exact string equality only.
This preserves research validity: different text = different trajectory.
"""

import gzip
import hashlib
import json
import os
from typing import Any, Dict, Generator, List, Tuple


def trajectory_key(raw_text: str) -> str:
    """Exact SHA-256 of raw trajectory text. No preprocessing."""
    return hashlib.sha256(raw_text.encode("utf-8")).hexdigest()


def dedup_trajectories(
    trajectory_dir: str,
    output_path: str,
    logger=None,
) -> Dict[str, int]:
    """
    Read all shard files from trajectory_dir, deduplicate by raw_text SHA-256,
    write unique records to output_path (gzipped JSONL).

    Returns dedup statistics dict.
    """
    seen_traj_keys: set = set()
    total_in, total_out = 0, 0

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    with gzip.open(output_path, "wt") as fout:
        for rec in _iter_all_shards(trajectory_dir):
            filtered_trajs = []
            for traj in rec.get("trajectories", []):
                total_in += 1
                key = trajectory_key(traj.get("raw_text", ""))
                if key not in seen_traj_keys:
                    seen_traj_keys.add(key)
                    traj["traj_key"] = key
                    filtered_trajs.append(traj)
                    total_out += 1

            if filtered_trajs:
                rec["trajectories"] = filtered_trajs
                fout.write(json.dumps(rec) + "\n")

    stats = {
        "total_in":      total_in,
        "total_out":     total_out,
        "n_duplicates":  total_in - total_out,
        "dedup_pct":     round((total_in - total_out) / max(total_in, 1) * 100, 2),
    }

    if logger:
        logger.info("dedup_complete", **stats)

    return stats


def _iter_all_shards(trajectory_dir: str) -> Generator[Dict, None, None]:
    """Yield all trajectory records from all .jsonl.gz shards in directory tree."""
    for root, _, files in os.walk(trajectory_dir):
        for fname in sorted(files):
            if not fname.endswith(".jsonl.gz"):
                continue
            fpath = os.path.join(root, fname)
            with gzip.open(fpath, "rt") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        yield json.loads(line)
