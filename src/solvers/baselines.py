from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.envs.common_noise import generate_common_noise
from src.envs.continuum_mfg import ContinuumMPMFGEnv
from src.models.policies import SquashedGaussianActor, _mlp
from src.solvers.mp_deepomd import CommonNoiseMPDeepOMD


class HomogeneousMFGBaseline:
    """Ablation baseline: forces identical zero-alpha execution dynamics across a single
    homogeneous representative population to quantify the value of heterogeneity.
    """

    def __init__(self, env_cfg: dict[str, Any], solver_cfg: dict[str, Any], device: torch.device) -> None:
        homo_env_cfg = copy.deepcopy(env_cfg)
        homo_env_cfg["population_shares"] = {"mm": 0.0, "ex": 1.0, "dt": 0.0}
        self.env = ContinuumMPMFGEnv(homo_env_cfg, device)
        self.solver = CommonNoiseMPDeepOMD(self.env, homo_env_cfg, solver_cfg)

    def train(self, eval_shocks: dict[str, torch.Tensor]) -> dict[str, Any]:
        return self.solver.train(eval_shocks=eval_shocks, run_name="baseline_homogeneous_mfg")


class IndependentPPOBaseline:
    """Independent PPO (IPPO) without mean-field conditioning to demonstrate
    variance explosion and non-stationarity as finite N grows.
    """

    def __init__(self, env: ContinuumMPMFGEnv, env_cfg: dict[str, Any], baselines_cfg: dict[str, Any]) -> None:
        self.env = env
        self.env_cfg = env_cfg
        self.cfg = baselines_cfg["independent_marl"]
        self.device = env.device
        hdims = self.cfg["hidden_dims"]

        self.actors: dict[str, SquashedGaussianActor] = {}
        self.values: dict[str, nn.Sequential] = {}
        self.opts: dict[str, torch.optim.Adam] = {}

        for p in env.active_pops:
            obs_d, act_d = env.obs_dim(p), env.action_dim(p)
            lo, hi = env.action_bounds(p)
            self.actors[p] = SquashedGaussianActor(obs_d, act_d, hdims, lo, hi).to(self.device)
            self.values[p] = _mlp(obs_d, hdims, 1, layer_norm=True).to(self.device)
            params = list(self.actors[p].parameters()) + list(self.values[p].parameters())
            self.opts[p] = torch.optim.Adam(params, lr=float(self.cfg["lr"]))

    def train(self, num_updates: int = 100) -> dict[str, Any]:
        gamma = float(self.cfg["gamma"])
        clip_eps = float(self.cfg["clip_eps"])
        ent_coef = float(self.cfg["entropy_coef"])
        mb_size = int(self.cfg["minibatch_size"])
        B = int(self.env_cfg["simulation"]["common_noise_batch_size"])

        history = []
        for it in range(num_updates):
            shocks = generate_common_noise(B, self.env.T, self.env.dt, self.env_cfg["market"], self.device)
            roll = self.env.rollout(self.actors, shocks, deterministic=False, collect_transitions=True)

            for p in self.env.active_pops:
                tr = roll["transitions"][p]
                obs, act, rew, next_obs, done = tr["obs"], tr["act"], tr["rew"], tr["next_obs"], tr["done"]
                with torch.no_grad():
                    old_lp = self.actors[p].log_prob(obs, act)
                    v_curr = self.values[p](obs)
                    v_next = self.values[p](next_obs)
                    td_target = rew + gamma * (1.0 - done) * v_next
                    adv = td_target - v_curr
                    adv = (adv - adv.mean()) / (adv.std() + 1e-6)

                n = obs.shape[0]
                for _ in range(int(self.cfg["ppo_epochs"])):
                    perm = torch.randperm(n, device=self.device)
                    for start in range(0, min(n, mb_size * 8), mb_size):
                        idx = perm[start : start + mb_size]
                        new_lp = self.actors[p].log_prob(obs[idx], act[idx])
                        ratio = torch.exp(new_lp - old_lp[idx])
                        s1 = ratio * adv[idx]
                        s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv[idx]
                        p_loss = -torch.min(s1, s2).mean()
                        v_loss = F.mse_loss(self.values[p](obs[idx]), td_target[idx])
                        loss = p_loss + 0.5 * v_loss + ent_coef * new_lp.mean()

                        self.opts[p].zero_grad()
                        loss.backward()
                        self.opts[p].step()

            history.append({"iter": it, "welfare": roll["welfare"], **roll["returns"]})
        return {"actors": self.actors, "history": history}