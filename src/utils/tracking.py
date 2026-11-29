from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


class RunTracker:
    """Lightweight Parquet + YAML run logger designed for Drive persistence."""

    def __init__(self, runs_dir: str | Path, run_name: str, config: dict[str, Any]) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(runs_dir) / f"{run_name}_{stamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []

        meta = {
            "run_name": run_name,
            "created_utc": stamp,
            "git_commit": self._git_hash(),
            "config": config,
        }
        with open(self.run_dir / "config_snapshot.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(meta, f, sort_keys=False)

    @staticmethod
    def _git_hash() -> str:
        try:
            return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        except Exception:
            return "unknown"

    def log(self, metrics: dict[str, Any]) -> None:
        self.records.append(dict(metrics))

    def flush(self) -> Path:
        out = self.run_dir / "metrics.parquet"
        pd.DataFrame(self.records).to_parquet(out, index=False)
        return out