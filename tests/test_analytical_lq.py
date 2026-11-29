from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.envs.continuum_mfg import ContinuumMPMFGEnv
from src.solvers.analytical_lq import solve_lq_cardaliaguet_lehalle
from tests.conftest import ConstantPolicy


class AnalyticalLQPolicy(nn.Module):
    """Wraps the closed-form Riccati feedback control v*(t, q) as a ContinuumMPMFGEnv policy."""

    def __init__(self, sol: dict, T: int) -> None:
        super().__init__()
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)
        self.sol = sol
        self.T = T

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        # With normalize_obs=False, obs[:, 0] is q_t and obs[:, 1] is t / T
        q = obs[:, 0].cpu().numpy()
        t_step = int(round(float(obs[0, 1].item()) * self.T))
        t_step = min(max(t_step, 0), self.T - 1)
        v = self.sol["optimal_control"](t_step, q)
        return torch.from_numpy(v).to(obs.device, dtype=obs.dtype).unsqueeze(-1)


def test_riccati_bvp_boundary_conditions(tiny_lq_cfg: dict) -> None:
    sol = solve_lq_cardaliaguet_lehalle(tiny_lq_cfg)
    psi = tiny_lq_cfg["populations"]["ex"]["terminal_inv_penalty_psi"]
    q0 = tiny_lq_cfg["populations"]["ex"]["q0_mean"]

    assert abs(sol["h2"][-1] - psi) < 1e-6
    assert abs(sol["h1"][-1]) < 1e-5
    assert abs(sol["q_bar"][0] - q0) < 1e-6
    # Liquidation trajectory should monotonically decrease inventory from q0 > 0 toward 0
    assert np.all(np.diff(sol["q_bar"]) < 0.0)
    assert sol["q_bar"][-1] < q0 * 0.25


def test_analytical_control_matches_continuum_env_and_beats_naive(tiny_lq_cfg: dict, cpu_device: torch.device) -> None:
    sol = solve_lq_cardaliaguet_lehalle(tiny_lq_cfg)
    env = ContinuumMPMFGEnv(tiny_lq_cfg, cpu_device)
    shocks = {
        "dW0": torch.zeros((2, env.T)),
        "dJ0": torch.zeros((2, env.T)),
        "eps0": torch.zeros((2, env.T)),
    }

    opt_pol = {"ex": AnalyticalLQPolicy(sol, env.T)}
    opt_out = env.rollout(opt_pol, shocks, deterministic=True, collect_transitions=False)

    # Empirical mean inventory trajectory from mf_stats[:, :, 3] (ex inv mean) matches closed-form q_bar
    emp_q_bar = opt_out["mf_flow"]["mf_stats"][0, :, 3].cpu().numpy()
    rel_err = np.linalg.norm(emp_q_bar - sol["q_bar"][:-1]) / np.linalg.norm(sol["q_bar"][:-1])
    assert rel_err < 0.03

    # Against the optimal mean-field flow, analytical feedback strictly outperforms zero-trade & frantic liquidation
    for naive_rate in (0.0, -30.0):
        dev_out = env.rollout(
            opt_pol,
            shocks,
            deterministic=True,
            fixed_mf_flow=opt_out["mf_flow"],
            deviate_pop="ex",
            deviate_policy=ConstantPolicy([naive_rate]),
            collect_transitions=False,
        )
        assert opt_out["returns"]["ex"] > dev_out["returns"]["ex"]