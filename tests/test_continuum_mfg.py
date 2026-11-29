from __future__ import annotations

import torch

from src.envs.common_noise import generate_common_noise
from src.envs.continuum_mfg import ContinuumMPMFGEnv
from tests.conftest import ConstantPolicy


def test_continuum_rollout_shapes_and_finite_values(tiny_mpmfg_cfg: dict, cpu_device: torch.device) -> None:
    env = ContinuumMPMFGEnv(tiny_mpmfg_cfg, cpu_device)
    policies = {
        "mm": ConstantPolicy([0.10, 0.12]),
        "ex": ConstantPolicy([-2.0]),
        "dt": ConstantPolicy([1.5]),
    }
    shocks = generate_common_noise(4, env.T, env.dt, tiny_mpmfg_cfg["market"], cpu_device, seed=1)
    out = env.rollout(policies, shocks, deterministic=True, collect_transitions=True)

    assert out["market_paths"]["prices"].shape == (4, env.T + 1)
    assert out["mf_flow"]["mf_stats"].shape == (4, env.T, env.MF_STAT_DIM)
    assert out["mf_flow"]["macro"].shape == (4, env.T, env.MACRO_FLOW_DIM)
    assert torch.isfinite(out["market_paths"]["prices"]).all()

    B_M_T = 4 * env.M * env.T
    for p in ("mm", "ex", "dt"):
        tr = out["transitions"][p]
        assert tr["obs"].shape == (B_M_T, env.obs_dim(p))
        assert tr["act"].shape == (B_M_T, env.action_dim(p))
        assert torch.isfinite(tr["rew"]).all()


def test_ex_deterministic_flow_conservation(tiny_lq_cfg: dict, cpu_device: torch.device) -> None:
    """With zero noise and constant selling rate v = -5.0, price drop must equal lambda * v * T * dt."""
    env = ContinuumMPMFGEnv(tiny_lq_cfg, cpu_device)
    v_const = -5.0
    policies = {"ex": ConstantPolicy([v_const])}
    shocks = {
        "dW0": torch.zeros((2, env.T)),
        "dJ0": torch.zeros((2, env.T)),
        "eps0": torch.zeros((2, env.T)),
    }
    out = env.rollout(policies, shocks, deterministic=True, collect_transitions=True)

    expected_dS = env.base_lambda * v_const * env.T * env.dt
    actual_dS = (out["market_paths"]["prices"][:, -1] - env.S0).mean().item()
    assert abs(actual_dS - expected_dS) < 1e-4

    # Terminal inventory q_T = q_0 + v * T * dt
    q_last_next = out["transitions"]["ex"]["next_obs"][-env.M :, 0].mean().item()
    expected_qT = tiny_lq_cfg["populations"]["ex"]["q0_mean"] + v_const * env.T * env.dt
    assert abs(q_last_next - expected_qT) < 1e-4


def test_nonlinear_depth_impact_amplifies_when_spreads_widen(tiny_mpmfg_cfg: dict, cpu_device: torch.device) -> None:
    env = ContinuumMPMFGEnv(tiny_mpmfg_cfg, cpu_device)
    shocks = {
        "dW0": torch.zeros((2, env.T)),
        "dJ0": torch.zeros((2, env.T)),
        "eps0": torch.zeros((2, env.T)),
    }

    tight_pol = {"mm": ConstantPolicy([0.05, 0.05]), "ex": ConstantPolicy([-4.0]), "dt": ConstantPolicy([0.0])}
    wide_pol = {"mm": ConstantPolicy([1.20, 1.20]), "ex": ConstantPolicy([-4.0]), "dt": ConstantPolicy([0.0])}

    out_tight = env.rollout(tight_pol, shocks, deterministic=True, collect_transitions=False)
    out_wide = env.rollout(wide_pol, shocks, deterministic=True, collect_transitions=False)

    drop_tight = (env.S0 - out_tight["market_paths"]["prices"][:, -1]).mean().item()
    drop_wide = (env.S0 - out_wide["market_paths"]["prices"][:, -1]).mean().item()
    assert drop_wide > drop_tight


def test_fixed_mf_flow_is_invariant_under_deviating_agent(tiny_mpmfg_cfg: dict, cpu_device: torch.device) -> None:
    env = ContinuumMPMFGEnv(tiny_mpmfg_cfg, cpu_device)
    shocks = generate_common_noise(4, env.T, env.dt, tiny_mpmfg_cfg["market"], cpu_device, seed=9)
    base_pol = {"mm": ConstantPolicy([0.1, 0.1]), "ex": ConstantPolicy([-2.0]), "dt": ConstantPolicy([1.0])}

    base_out = env.rollout(base_pol, shocks, deterministic=True, collect_transitions=False)
    frozen_flow = base_out["mf_flow"]

    dev_out = env.rollout(
        base_pol,
        shocks,
        deterministic=True,
        fixed_mf_flow=frozen_flow,
        deviate_pop="ex",
        deviate_policy=ConstantPolicy([15.0]),
        collect_transitions=False,
    )
    assert torch.allclose(dev_out["mf_flow"]["macro"], frozen_flow["macro"])
    assert torch.allclose(dev_out["mf_flow"]["mf_stats"], frozen_flow["mf_stats"])