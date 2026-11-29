from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


class CheckpointManager:
    """Atomic Drive-safe checkpointing with RNG state preservation."""

    def __init__(self, checkpoint_dir: str | Path, keep_last_k: int = 3, atomic: bool = True) -> None:
        self.dir = Path(checkpoint_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep_last_k = keep_last_k
        self.atomic = atomic

    @staticmethod
    def capture_rng_state() -> dict[str, Any]:
        state: dict[str, Any] = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
        return state

    @staticmethod
    def restore_rng_state(state: dict[str, Any] | None) -> None:
        if not state:
            return
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch_cpu"])
        if torch.cuda.is_available() and "torch_cuda" in state:
            torch.cuda.set_rng_state_all(state["torch_cuda"])

    def save(self, step: int, payload: dict[str, Any]) -> Path:
        payload = dict(payload)
        payload["step"] = step
        payload["rng_state"] = self.capture_rng_state()

        target = self.dir / f"ckpt_step_{step:05d}.pt"
        if self.atomic:
            tmp = self.dir / f".ckpt_step_{step:05d}.pt.tmp"
            torch.save(payload, tmp)
            os.replace(tmp, target)
        else:
            torch.save(payload, target)

        self._prune()
        return target

    def latest_path(self) -> Path | None:
        files = sorted(self.dir.glob("ckpt_step_*.pt"))
        return files[-1] if files else None

    def load_latest(self, map_location: str | torch.device = "cpu") -> dict[str, Any] | None:
        path = self.latest_path()
        if path is None:
            return None
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        self.restore_rng_state(ckpt.get("rng_state"))
        return ckpt

    def _prune(self) -> None:
        files = sorted(self.dir.glob("ckpt_step_*.pt"))
        for old in files[: max(0, len(files) - self.keep_last_k)]:
            old.unlink(missing_ok=True)