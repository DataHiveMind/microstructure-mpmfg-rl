from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F

from src.envs.common_noise import generate_common_noise
from src.envs.continuum_mfg import ContinuumMPMFGEnv
from src.models.policies import SquashedGaussianActor, TensorReplayBuffer, TwinCritic


class MPMFCSocialPlanner:
    """Cooperative Multi-Population Mean-Field Control (MFC) social planner
    (Carmona et al., 2023). Optimizes joint social welfare W = sum_k p_k * J^k
    to form the numerator for Price of Anarchy (PoA = W_MFC / W_MFE).
    """

    def __init__(self, env: ContinuumMPMFGEnv, env_cfg: dict[str, Any], baselines_cfg: dict[str, Any]) -> None:
        self.env = env
        self.env_cfg = env_cfg
        self.cfg = baselines_cfg["mp_mfc_social_planner"]
        self.device = env.device
        hdims = self.cfg["hidden_dims"]

        self.actors: dict[str, SquashedGaussianActor] = {}
        self.critics: dict[str, TwinCritic] = {}
        self.target_critics: dict[str, TwinCritic] = {}
        self.actor_opt: dict[str, torch.optim.Adam] = {}
        self.critic_opt: dict[str, torch.optim.Adam] = {}
        self.buffers: dict[str, TensorReplayBuffer] = {}

        for p in env.active_pops:
            obs_d, act_d = env.obs_dim(p), env.action_dim(p)
            lo, hi = env.action_bounds(p)
            self.actors[p] = SquashedGaussianActor(obs_d, act_d, hdims, lo, hi).to(self.device)
            self.critics[p] = TwinCritic(obs_d, act_d, hdims).to(self.device)
            self.target_critics[p] = copy.deepcopy(self.critics[p]).to(self.device)
            self.actor_opt[p] = torch.optim.Adam(self.actors[p].parameters(), lr=float(self.cfg["lr_actor"]))
            self.critic_opt[p] = torch.optim.Adam(self.critics[p].parameters(), lr=float(self.cfg["lr_critic"]))
            self.buffers[p] = TensorReplayBuffer(150000, obs_d, act_d, self.device)

    def train(self, eval_shocks: dict[str, torch.Tensor]) -> dict[str, Any]:
        B_train = int(self.env_cfg["simulation"]["common_noise_batch_size"])
        gamma = float(self.cfg["gamma"])
        batch_size = int(self.cfg["batch_size"])

        for _ in range(int(self.cfg["total_iterations"])):
            shocks = generate_common_noise(B_train, self.env.T, self.env.dt, self.env_cfg["market"], self.device)
            roll = self.env.rollout(self.actors, shocks, deterministic=False, collect_transitions=True)

            # Replace individual step reward with population-weighted team social reward
            team_step_rew = sum(
                self.env.shares[p] * roll["transitions"][p]["rew"] for p in self.env.active_pops
            )
            for p in self.env.active_pops:
                tr = dict(roll["transitions"][p])
                tr["rew"] = team_step_rew
                self.buffers[p].add_batch(tr)

                if self.buffers[p].size < batch_size:
                    continue
                for _ in range(int(self.cfg["inner_updates_per_iter"])):
                    obs, act, rew, next_obs, done = self.buffers[p].sample(batch_size)
                    with torch.no_grad():
                        na, nlp, _ = self.actors[p].sample(next_obs)
                        tq1, tq2 = self.target_critics[p](next_obs, na)
                        target = rew + gamma * (1.0 - done) * (torch.min(tq1, tq2) - 0.02 * nlp)

                    q1, q2 = self.critics[p](obs, act)
                    c_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
                    self.critic_opt[p].zero_grad()
                    c_loss.backward()
                    self.critic_opt[p].step()

                    pi_a, pi_lp, _ = self.actors[p].sample(obs)
                    q_pi = torch.min(*self.critics[p](obs, pi_a))
                    a_loss = (0.02 * pi_lp - q_pi).mean()
                    self.actor_opt[p].zero_grad()
                    a_loss.backward()
                    self.actor_opt[p].step()

                    with torch.no_grad():
                        for tp, prm in zip(self.target_critics[p].parameters(), self.critics[p].parameters()):
                            tp.data.mul_(0.995).add_(0.005 * prm.data)

        eval_roll = self.env.rollout(self.actors, eval_shocks, deterministic=True, collect_transitions=False)
        return {"actors": self.actors, "mfc_social_welfare": eval_roll["welfare"], "eval_roll": eval_roll}