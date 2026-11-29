from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F

from src.envs.common_noise import generate_common_noise
from src.envs.continuum_mfg import ContinuumMPMFGEnv
from src.models.policies import SquashedGaussianActor, TensorReplayBuffer, TwinCritic
from src.utils.checkpointing import CheckpointManager
from src.utils.tracking import RunTracker


class CommonNoiseMPDeepOMD:
    """Common-Noise Multi-Population Deep Online Mirror Descent solver.

    Alternates between:
      1) Rollout under common noise to estimate induced mean-field flow mu_new
      2) Damped mean-field update: mu_bar <- (1 - eta_m) mu_bar + eta_m mu_new
      3) KL-regularized SAC inner updates toward prior iterate pi_m against frozen mu_bar
    """

    def __init__(
        self,
        env: ContinuumMPMFGEnv,
        env_cfg: dict[str, Any],
        solver_cfg: dict[str, Any],
        auditor: Any | None = None,
    ) -> None:
        self.env = env
        self.env_cfg = env_cfg
        self.cfg = solver_cfg
        self.device = env.device
        self.auditor = auditor

        net_cfg = solver_cfg["network"]
        rl_cfg = solver_cfg["inner_rl"]

        self.actors: dict[str, SquashedGaussianActor] = {}
        self.critics: dict[str, TwinCritic] = {}
        self.target_critics: dict[str, TwinCritic] = {}
        self.actor_opt: dict[str, torch.optim.Adam] = {}
        self.critic_opt: dict[str, torch.optim.Adam] = {}
        self.log_alpha: dict[str, torch.Tensor] = {}
        self.alpha_opt: dict[str, torch.optim.Adam] = {}
        self.target_entropy: dict[str, float] = {}
        self.buffers: dict[str, TensorReplayBuffer] = {}

        for p in env.active_pops:
            obs_d = env.obs_dim(p)
            act_d = env.action_dim(p)
            lo, hi = env.action_bounds(p)
            ln = bool(net_cfg.get("layer_norm", True))

            self.actors[p] = SquashedGaussianActor(
                obs_d, act_d, net_cfg["actor_hidden_dims"], lo, hi, layer_norm=ln
            ).to(self.device)
            self.critics[p] = TwinCritic(
                obs_d, act_d, net_cfg["critic_hidden_dims"], layer_norm=ln
            ).to(self.device)
            self.target_critics[p] = copy.deepcopy(self.critics[p]).to(self.device)

            self.actor_opt[p] = torch.optim.Adam(self.actors[p].parameters(), lr=float(rl_cfg["lr_actor"]))
            self.critic_opt[p] = torch.optim.Adam(self.critics[p].parameters(), lr=float(rl_cfg["lr_critic"]))

            init_alpha = float(rl_cfg["init_entropy_alpha"])
            self.log_alpha[p] = torch.tensor(
                [torch.log(torch.tensor(init_alpha)).item()], requires_grad=True, device=self.device
            )
            self.alpha_opt[p] = torch.optim.Adam([self.log_alpha[p]], lr=float(rl_cfg["lr_alpha"]))
            self.target_entropy[p] = -float(act_d)

            self.buffers[p] = TensorReplayBuffer(
                int(rl_cfg["replay_buffer_size"]), obs_d, act_d, self.device
            )

        self.mu_bar: dict[str, torch.Tensor] | None = None
        self.start_iter = 0

    def _damping_eta(self, m: int) -> float:
        d_cfg = self.cfg["solver"]["damping"]
        if d_cfg["schedule"] == "harmonic":
            return 1.0 / float(m + 1)
        return float(d_cfg["eta"])

    def _kl_tau(self, m: int) -> float:
        o_cfg = self.cfg["solver"]["omd_regularization"]
        tau = float(o_cfg["kl_tau_init"]) * (float(o_cfg["kl_decay"]) ** m)
        return max(float(o_cfg["kl_tau_min"]), tau)

    def _blend_mf(self, new_flow: dict[str, torch.Tensor], eta: float) -> dict[str, torch.Tensor]:
        if self.mu_bar is None:
            return {k: v.clone() for k, v in new_flow.items()}
        return {k: (1.0 - eta) * self.mu_bar[k] + eta * new_flow[k] for k in new_flow}

    def _inner_sac_update(self, pop: str, prev_actor: SquashedGaussianActor, kl_tau: float) -> dict[str, float]:
        rl = self.cfg["inner_rl"]
        batch_size = int(rl["batch_size"])
        if self.buffers[pop].size < batch_size:
            return {"critic_loss": 0.0, "actor_loss": 0.0, "kl_div": 0.0}

        gamma = float(rl["gamma"])
        tau_polyak = float(rl["tau_target_critic"])
        clip_norm = float(rl["grad_clip_norm"])
        auto_ent = bool(rl.get("auto_tune_entropy", True))

        c_losses, a_losses, kl_vals = [], [], []
        for _ in range(int(rl["inner_updates_per_outer"])):
            obs, act, rew, next_obs, done = self.buffers[pop].sample(batch_size)
            alpha = self.log_alpha[pop].exp().detach()

            # 1) Twin Critic TD target
            with torch.no_grad():
                next_act, next_lp, _ = self.actors[pop].sample(next_obs)
                tq1, tq2 = self.target_critics[pop](next_obs, next_act)
                target_q = rew + gamma * (1.0 - done) * (torch.min(tq1, tq2) - alpha * next_lp)

            q1, q2 = self.critics[pop](obs, act)
            c_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
            self.critic_opt[pop].zero_grad()
            c_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critics[pop].parameters(), clip_norm)
            self.critic_opt[pop].step()

            # 2) Actor update with Online Mirror Descent KL penalty toward prev_actor
            new_act, new_lp, _ = self.actors[pop].sample(obs)
            with torch.no_grad():
                prev_lp = prev_actor.log_prob(obs, new_act)
            kl_est = (new_lp - prev_lp).mean()

            q1_pi, q2_pi = self.critics[pop](obs, new_act)
            q_pi = torch.min(q1_pi, q2_pi)
            a_loss = (alpha * new_lp + (1.0 / kl_tau) * (new_lp - prev_lp) - q_pi).mean()

            self.actor_opt[pop].zero_grad()
            a_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actors[pop].parameters(), clip_norm)
            self.actor_opt[pop].step()

            # 3) Automatic entropy temperature tuning
            if auto_ent:
                alpha_loss = -(self.log_alpha[pop] * (new_lp.detach() + self.target_entropy[pop])).mean()
                self.alpha_opt[pop].zero_grad()
                alpha_loss.backward()
                self.alpha_opt[pop].step()

            # 4) Soft target critic update
            with torch.no_grad():
                for tp, p in zip(self.target_critics[pop].parameters(), self.critics[pop].parameters()):
                    tp.data.mul_(1.0 - tau_polyak).add_(tau_polyak * p.data)

            c_losses.append(float(c_loss.item()))
            a_losses.append(float(a_loss.item()))
            kl_vals.append(float(kl_est.item()))

        return {
            "critic_loss": sum(c_losses) / len(c_losses),
            "actor_loss": sum(a_losses) / len(a_losses),
            "kl_div": sum(kl_vals) / len(kl_vals),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "actors": {p: m.state_dict() for p, m in self.actors.items()},
            "critics": {p: m.state_dict() for p, m in self.critics.items()},
            "target_critics": {p: m.state_dict() for p, m in self.target_critics.items()},
            "actor_opt": {p: o.state_dict() for p, o in self.actor_opt.items()},
            "critic_opt": {p: o.state_dict() for p, o in self.critic_opt.items()},
            "log_alpha": {p: t.detach().cpu() for p, t in self.log_alpha.items()},
            "mu_bar": {k: v.detach().cpu() for k, v in self.mu_bar.items()} if self.mu_bar else None,
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        for p in self.env.active_pops:
            self.actors[p].load_state_dict(sd["actors"][p])
            self.critics[p].load_state_dict(sd["critics"][p])
            self.target_critics[p].load_state_dict(sd["target_critics"][p])
            self.actor_opt[p].load_state_dict(sd["actor_opt"][p])
            self.critic_opt[p].load_state_dict(sd["critic_opt"][p])
            self.log_alpha[p].data.copy_(sd["log_alpha"][p].to(self.device))
        if sd.get("mu_bar") is not None:
            self.mu_bar = {k: v.to(self.device) for k, v in sd["mu_bar"].items()}

    def train(
        self,
        eval_shocks: dict[str, torch.Tensor] | None = None,
        run_name: str = "mp_deepomd",
    ) -> dict[str, Any]:
        ckpt_cfg = self.cfg["checkpointing"]
        ckpt_mgr = CheckpointManager(
            ckpt_cfg["checkpoint_dir"],
            keep_last_k=int(ckpt_cfg["keep_last_k"]),
            atomic=bool(ckpt_cfg["atomic_write"]),
        )
        tracker = RunTracker(self.cfg["logging"]["runs_dir"], run_name, {"env": self.env_cfg, "solver": self.cfg})

        if ckpt_cfg.get("auto_resume", True):
            latest = ckpt_mgr.load_latest(map_location=self.device)
            if latest is not None:
                self.load_state_dict(latest["solver_state"])
                self.start_iter = int(latest["step"]) + 1

        outer_iters = int(self.cfg["solver"]["outer_iterations"])
        B_train = int(self.env_cfg["simulation"]["common_noise_batch_size"])
        audit_cfg = self.cfg.get("exploitability_auditor", {})
        last_audit: dict[str, Any] = {}

        for m in range(self.start_iter, outer_iters):
            shocks = generate_common_noise(B_train, self.env.T, self.env.dt, self.env_cfg["market"], self.device)

            # 1) Induced mean-field rollout & damped update
            induced = self.env.rollout(self.actors, shocks, deterministic=False, collect_transitions=False)
            self.mu_bar = self._blend_mf(induced["mf_flow"], self._damping_eta(m))

            # 2) Collect transitions against the damped mean field mu_bar
            roll = self.env.rollout(
                self.actors, shocks, deterministic=False, fixed_mf_flow=self.mu_bar, collect_transitions=True
            )
            for p in self.env.active_pops:
                self.buffers[p].add_batch(roll["transitions"][p])

            # 3) KL-regularized SAC inner updates per population
            kl_tau = self._kl_tau(m)
            metrics: dict[str, Any] = {"outer_iter": m, "kl_tau": kl_tau, "welfare": roll["welfare"]}
            for p in self.env.active_pops:
                prev_actor = copy.deepcopy(self.actors[p]).eval()
                upd = self._inner_sac_update(p, prev_actor, kl_tau)
                metrics[f"ret_{p}"] = roll["returns"][p]
                metrics[f"kl_{p}"] = upd["kl_div"]

            # 4) Periodic adversarial exploitability audit
            if (
                self.auditor is not None
                and eval_shocks is not None
                and audit_cfg.get("enabled", True)
                and ((m + 1) % int(audit_cfg.get("audit_every_n_outer", 10)) == 0 or m == outer_iters - 1)
            ):
                eval_roll = self.env.rollout(self.actors, eval_shocks, deterministic=True, collect_transitions=False)
                last_audit = self.auditor.audit(self.actors, eval_roll["mf_flow"], eval_shocks)
                metrics["total_exploitability"] = last_audit["total"]
                for p, val in last_audit["per_pop"].items():
                    metrics[f"expl_{p}"] = val

            tracker.log(metrics)

            if (m + 1) % int(ckpt_cfg["save_every_n_outer"]) == 0 or m == outer_iters - 1:
                ckpt_mgr.save(m, {"solver_state": self.state_dict(), "last_metrics": metrics})
                tracker.flush()

            if last_audit and last_audit["total"] <= float(audit_cfg.get("target_exploitability_tol", 0.02)):
                break

        return {"actors": self.actors, "mu_bar": self.mu_bar, "last_audit": last_audit, "run_dir": tracker.run_dir}