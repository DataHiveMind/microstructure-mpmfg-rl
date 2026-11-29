from __future__ import annotations

from typing import Any

import numpy as np


def solve_lq_cardaliaguet_lehalle(env_cfg: dict[str, Any]) -> dict[str, Any]:
    """Closed-form Riccati + 2D linear BVP solver for the single-population LQ MFG
    (Cardaliaguet & Lehalle, 2017). Used as the <= 1% sanity check in Notebook 01.

    Equilibrium equations:
      dh2/dt = h2^2 / kappa - phi,                       h2(T) = psi
      dq_bar/dt = -(h2 / kappa) q_bar - h1 / (2 kappa),  q_bar(0) = q0_mean
      dh1/dt = -(lam * h2 / kappa) q_bar + ((h2 - lam/2) / kappa) h1,  h1(T) = 0
      v*(t, q) = -(h2(t) / kappa) q - h1(t) / (2 kappa)
    """
    T_steps = int(env_cfg["simulation"]["T"])
    dt_sim = float(env_cfg["simulation"]["dt"])
    horizon = T_steps * dt_sim
    n_grid = int(env_cfg.get("validation", {}).get("analytical_ode_grid", 1000))

    ex = env_cfg["populations"]["ex"]
    kappa = float(ex["temp_impact_kappa"])
    phi = float(ex["running_inv_penalty_phi"])
    psi = float(ex["terminal_inv_penalty_psi"])
    q0 = float(ex["q0_mean"])
    lam = float(env_cfg["market"].get("permanent_impact_lambda", 0.10))

    t_grid = np.linspace(0.0, horizon, n_grid + 1)
    h_dt = horizon / n_grid

    # 1) Backward RK4 integration for scalar Riccati ODE h2(t)
    h2 = np.zeros(n_grid + 1, dtype=np.float64)
    h2[-1] = psi
    for i in range(n_grid, 0, -1):
        y = h2[i]
        f = lambda val: (val * val) / kappa - phi
        k1 = f(y)
        k2 = f(y - 0.5 * h_dt * k1)
        k3 = f(y - 0.5 * h_dt * k2)
        k4 = f(y - h_dt * k3)
        h2[i - 1] = y - (h_dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    # 2) Fundamental transition matrix Phi(T, 0) for the linear BVP (q_bar, h1)
    def A_mat(h2_val: float) -> np.ndarray:
        return np.array(
            [
                [-h2_val / kappa, -1.0 / (2.0 * kappa)],
                [-lam * h2_val / kappa, (h2_val - 0.5 * lam) / kappa],
            ],
            dtype=np.float64,
        )

    Phi = np.eye(2, dtype=np.float64)
    for i in range(n_grid):
        A0 = A_mat(h2[i])
        Am = A_mat(0.5 * (h2[i] + h2[i + 1]))
        A1 = A_mat(h2[i + 1])
        k1 = A0 @ Phi
        k2 = Am @ (Phi + 0.5 * h_dt * k1)
        k3 = Am @ (Phi + 0.5 * h_dt * k2)
        k4 = A1 @ (Phi + h_dt * k3)
        Phi = Phi + (h_dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    # Enforce h1(T) = Phi[1,0]*q0 + Phi[1,1]*h1(0) = 0
    h1_0 = -(Phi[1, 0] / Phi[1, 1]) * q0

    # 3) Forward integration to obtain exact (q_bar, h1, v_bar)
    Y = np.zeros((n_grid + 1, 2), dtype=np.float64)
    Y[0] = np.array([q0, h1_0])
    for i in range(n_grid):
        A0 = A_mat(h2[i])
        Am = A_mat(0.5 * (h2[i] + h2[i + 1]))
        A1 = A_mat(h2[i + 1])
        k1 = A0 @ Y[i]
        k2 = Am @ (Y[i] + 0.5 * h_dt * k1)
        k3 = Am @ (Y[i] + 0.5 * h_dt * k2)
        k4 = A1 @ (Y[i] + h_dt * k3)
        Y[i + 1] = Y[i] + (h_dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    q_bar = Y[:, 0]
    h1 = Y[:, 1]
    v_bar = -(h2 / kappa) * q_bar - h1 / (2.0 * kappa)

    # Downsample to simulation grid (0..T_steps)
    sim_idx = np.linspace(0, n_grid, T_steps + 1).astype(int)

    def optimal_control(t_step: int, q: np.ndarray) -> np.ndarray:
        idx = sim_idx[t_step]
        return -(h2[idx] / kappa) * q - h1[idx] / (2.0 * kappa)

    return {
        "t_grid": t_grid[sim_idx],
        "h2": h2[sim_idx],
        "h1": h1[sim_idx],
        "q_bar": q_bar[sim_idx],
        "v_bar": v_bar[sim_idx],
        "optimal_control": optimal_control,
    }