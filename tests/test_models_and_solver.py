from __future__ import annotations

from pathlib import Path

import torch

from src.envs.common_noise import generate_common_noise
from src.envs.continuum_mfg import ContinuumMPMFGEnv
from src.evaluation.exploitability import ExploitabilityAuditor
from src.evaluation.microstructure_metrics import compute_microstructure_metrics
from src.models.policies import SquashedGaussianActor, TensorReplayBuffer
from src.solvers.mp_deepomd import CommonNoiseMPDeepOMD


def test_squashed_gaussian_bounds_and_log_prob_consistency(cpu_device: torch.device) -> None:
    lo = torch.tensor([0.01, 0.01], device=cpu_device)
    hi = torch.tensor([1.50, 1.50], device=cpu_device)
    actor = SquashedGaussianActor(obs_dim=8, act_dim=2, hidden_dims=[32, 32], act_low=lo, act_high=hi).to(cpu_device)

    obs = torch.randn((64, 8), device=cpu_device)
    act, lp_sample, mean_act = actor.sample(obs)
    lp_eval = actor.log_prob(obs, act)

    assert torch.all(act >= lo - 1e-6) and torch.all(act <= hi + 1e-6)
    assert torch.all(mean_act >= lo - 1e-6) and torch.all(mean_act <= hi + 1e-6)
    # Tight consistency ensures OMD KL(pi_new || pi_old) is unbiased
    assert torch.allclose(lp_sample, lp_eval, atol=1e-3, rtol=1e-3)


def test_replay_buffer_ring_wraparound(cpu_device: torch.device) -> None:
    buf = TensorReplayBuffer(capacity=10, obs_dim=3, act_dim=1, device=cpu_device)
    for k in range(3):
        batch = {
            "obs": torch.full((6, 3), float(k), device=cpu_device),
            "act": torch.zeros((6, 1), device=cpu_device),
            "rew": torch.ones((6, 1), device=cpu_device),
            "next_obs": torch.zeros((6, 3), device=cpu_device),
            "done": torch.zeros((6, 1), device=cpu_device),
        }
        buf.add_batch(batch)

    assert buf.size == 10
    obs, act, rew, next_obs, done = buf.sample(8)
    assert obs.shape == (8, 3) and act.shape == (8, 1)


def test_mp_deepomd_and_exploitability_smoke(
    tiny_mpmfg_cfg: dict, tmp_path: Path, cpu_device: torch.device
) -> None:
    solver_cfg = {
        "solver": {
            "outer_iterations": 2,
            "damping": {"schedule": "constant", "eta": 0.3},
            "omd_regularization": {"kl_tau_init": 0.5, "kl_tau_min": 0.1, "kl_decay": 0.95},
        },
        "inner_rl": {
            "inner_updates_per_outer": 2,
            "batch_size": 32,
            "replay_buffer_size": 5000,
            "gamma": 0.99,
            "tau_target_critic": 0.01,
            "lr_actor": 1e-3,
            "lr_critic": 1e-3,
            "lr_alpha": 1e-3,
            "init_entropy_alpha": 0.05,
            "auto_tune_entropy": True,
            "grad_clip_norm": 1.0,
        },
        "network": {"actor_hidden_dims": [32, 32], "critic_hidden_dims": [32, 32], "layer_norm": True},
        "exploitability_auditor": {
            "enabled": True,
            "audit_every_n_outer": 2,
            "br_updates": 4,
            "br_lr": 1e-3,
            "target_exploitability_tol": 0.0,
            "epsilon_denom": 1e-3,
        },
        "checkpointing": {
            "checkpoint_dir": str(tmp_path / "ckpts"),
            "save_every_n_outer": 2,
            "keep_last_k": 2,
            "atomic_write": True,
            "auto_resume": False,
        },
        "logging": {"runs_dir": str(tmp_path / "runs")},
    }

    env = ContinuumMPMFGEnv(tiny_mpmfg_cfg, cpu_device)
    auditor = ExploitabilityAuditor(env, tiny_mpmfg_cfg, solver_cfg)
    solver = CommonNoiseMPDeepOMD(env, tiny_mpmfg_cfg, solver_cfg, auditor=auditor)
    eval_shocks = generate_common_noise(4, env.T, env.dt, tiny_mpmfg_cfg["market"], cpu_device, seed=99)

    res = solver.train(eval_shocks=eval_shocks, run_name="smoke_test")
    assert res["last_audit"]["total"] >= 0.0
    assert (res["run_dir"] / "metrics.parquet").exists()

    eval_roll = env.rollout(res["actors"], eval_shocks, deterministic=True, collect_transitions=False)
    m = compute_microstructure_metrics(
        eval_roll["market_paths"],
        sigma_0=tiny_mpmfg_cfg["market"]["sigma_0"],
        dt=env.dt,
        mfe_welfare=eval_roll["welfare"],
        mfc_welfare=eval_roll["welfare"] + 1.0,
    )
    assert m["mean_bid_ask_spread"] > 0.0
    assert m["vol_amplification_ratio"] > 0.0