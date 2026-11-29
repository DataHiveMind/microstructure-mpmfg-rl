from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from src.utils.config import set_seed


class ConstantPolicy(nn.Module):
    """Minimal nn.Module policy stub returning a fixed action vector."""

    def __init__(self, action: list[float]) -> None:
        super().__init__()
        self._dummy_param = nn.Parameter(torch.zeros(1), requires_grad=False)
        self.register_buffer("const_act", torch.tensor(action, dtype=torch.float32))

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        return self.const_act.to(obs.device).unsqueeze(0).expand(obs.shape[0], -1)


@pytest.fixture
def cpu_device() -> torch.device:
    set_seed(42)
    return torch.device("cpu")


@pytest.fixture
def tiny_mpmfg_cfg() -> dict:
    return {
        "experiment": {"name": "test_mpmfg", "seed": 42, "device": "cpu"},
        "simulation": {
            "T": 10,
            "dt": 0.05,
            "num_particles_per_pop": 16,
            "common_noise_batch_size": 4,
            "eval_noise_paths": 4,
        },
        "market": {
            "S0": 100.0,
            "tick_size": 0.01,
            "sigma_0": 1.0,
            "common_noise_process": {"type": "jump_diffusion", "jump_intensity": 0.5, "jump_std": 0.2},
            "impact": {
                "base_lambda": 0.15,
                "depth_elasticity_beta": 1.0,
                "min_depth_floor": 0.05,
                "nonlinear_depth_impact": True,
            },
        },
        "population_shares": {"mm": 0.35, "ex": 0.35, "dt": 0.30},
        "populations": {
            "mm": {
                "action_dim": 2,
                "spread_min": 0.01,
                "spread_max": 1.50,
                "max_inventory": 20.0,
                "q0_mean": 0.0,
                "q0_std": 0.5,
                "fill_intensity_A": 10.0,
                "fill_decay_kappa": 1.5,
                "running_inv_penalty_phi": 0.03,
                "terminal_inv_penalty_psi": 0.50,
            },
            "ex": {
                "action_dim": 1,
                "action_min": -25.0,
                "action_max": 25.0,
                "q0_mean": 10.0,
                "q0_std": 1.0,
                "temp_impact_kappa": 0.06,
                "running_inv_penalty_phi": 0.015,
                "terminal_inv_penalty_psi": 3.00,
            },
            "dt": {
                "action_dim": 1,
                "action_min": -15.0,
                "action_max": 15.0,
                "max_inventory": 15.0,
                "q0_mean": 0.0,
                "q0_std": 0.5,
                "alpha_process": {
                    "mean_reversion_theta": 5.0,
                    "signal_vol": 1.0,
                    "drift_loading": 0.8,
                    "common_noise_corr": 0.6,
                },
                "temp_impact_kappa": 0.04,
                "running_inv_penalty_phi": 0.025,
                "terminal_inv_penalty_psi": 0.40,
            },
        },
        "mean_field_representation": {"mode": "moments", "include_market_state": True, "normalize_obs": True},
    }


@pytest.fixture
def tiny_lq_cfg() -> dict:
    return {
        "experiment": {"name": "test_lq", "seed": 42, "device": "cpu"},
        "simulation": {"T": 50, "dt": 0.02, "num_particles_per_pop": 64, "common_noise_batch_size": 4},
        "market": {
            "S0": 100.0,
            "sigma_0": 0.0,
            "permanent_impact_lambda": 0.10,
            "nonlinear_depth_impact": False,
        },
        "population_shares": {"mm": 0.0, "ex": 1.0, "dt": 0.0},
        "populations": {
            "ex": {
                "q0_mean": 10.0,
                "q0_std": 0.0,
                "action_min": -50.0,
                "action_max": 50.0,
                "temp_impact_kappa": 0.05,
                "running_inv_penalty_phi": 0.02,
                "terminal_inv_penalty_psi": 2.0,
            }
        },
        "mean_field_representation": {"mode": "moments", "include_market_state": True, "normalize_obs": False},
        "validation": {"analytical_ode_grid": 500, "max_l2_policy_error_tol": 0.01},
    }