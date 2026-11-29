from __future__ import annotations

from typing import Any

import numpy as np
import torch


def compute_microstructure_metrics(
    market_paths: dict[str, torch.Tensor],
    sigma_0: float,
    dt: float,
    mfe_welfare: float,
    mfc_welfare: float | None = None,
) -> dict[str, float]:
    """Computes headline microstructure diagnostics for Figures 2 & 3."""
    prices = market_paths["prices"].detach().cpu().numpy()   # (B, T+1)
    spreads = market_paths["spreads"].detach().cpu().numpy() # (B, T)
    ofi = market_paths["ofi"].detach().cpu().numpy()         # (B, T)

    dS = np.diff(prices, axis=1)
    realized_vol = float(np.std(dS) / np.sqrt(dt))
    vol_amp = realized_vol / max(sigma_0, 1e-6)

    flat_r = dS.reshape(-1)
    std_r = float(np.std(flat_r)) + 1e-8
    excess_kurt = float(np.mean(((flat_r - np.mean(flat_r)) / std_r) ** 4) - 3.0)

    metrics: dict[str, float] = {
        "mean_bid_ask_spread": float(np.mean(spreads)),
        "realized_vol": realized_vol,
        "vol_amplification_ratio": vol_amp,
        "return_excess_kurtosis": excess_kurt,
        "mean_abs_ofi": float(np.mean(np.abs(ofi))),
        "mfe_social_welfare": float(mfe_welfare),
    }

    if mfc_welfare is not None:
        # Handle negative welfare domains safely using shift-free ratio when same-signed
        denom = mfe_welfare if abs(mfe_welfare) > 1e-6 else -1e-6
        metrics["mfc_social_welfare"] = float(mfc_welfare)
        metrics["price_of_anarchy"] = float(mfc_welfare / denom) if mfe_welfare > 0 else float(denom / mfc_welfare)

    return metrics