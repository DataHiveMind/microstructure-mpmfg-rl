from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def generate_common_noise(
    num_paths: int,
    T: int,
    dt: float,
    market_cfg: dict[str, Any],
    device: torch.device,
    seed: int | None = None,
) -> dict[str, torch.Tensor]:
    """Generates shared common-noise Brownian increments and optional Poisson jumps.

    Returns tensors of shape (B, T):
      - dW0: standard Brownian increments N(0, dt)
      - dJ0: compound Poisson jump increments
      - eps0: unit-variance Gaussian innovations N(0, 1) for correlated DT alpha
    """
    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)

    sqrt_dt = dt ** 0.5
    eps0 = torch.randn((num_paths, T), generator=gen, device=device)
    dW0 = eps0 * sqrt_dt

    proc_cfg = market_cfg.get("common_noise_process", {"type": "gaussian"})
    proc_type = proc_cfg.get("type", "gaussian")
    dJ0 = torch.zeros((num_paths, T), device=device)

    if proc_type == "jump_diffusion":
        lam = float(proc_cfg.get("jump_intensity", 0.5))
        jump_std = float(proc_cfg.get("jump_std", 0.35))
        # Bernoulli approximation for small dt; exact Poisson counts for larger lam*dt
        rates = torch.full((num_paths, T), lam * dt, device=device)
        counts = torch.poisson(rates, generator=gen)
        jump_mags = torch.randn((num_paths, T), generator=gen, device=device) * jump_std
        dJ0 = counts * jump_mags

    return {"dW0": dW0, "dJ0": dJ0, "eps0": eps0}


def save_eval_bank(
    path: str | Path,
    num_paths: int,
    T: int,
    dt: float,
    market_cfg: dict[str, Any],
    seed: int = 2026,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    shocks = generate_common_noise(
        num_paths=num_paths, T=T, dt=dt, market_cfg=market_cfg, device=torch.device("cpu"), seed=seed
    )
    torch.save(shocks, out)
    return out


def load_eval_bank(path: str | Path, device: torch.device) -> dict[str, torch.Tensor]:
    bank = torch.load(path, map_location=device, weights_only=True)
    return {k: v.to(device) for k, v in bank.items()}