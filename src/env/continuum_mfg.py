from __future__ import annotations

from typing import Any

import torch


POPS = ("mm", "ex", "dt")


def _safe_moments(x: torch.Tensor) -> torch.Tensor:
    """Computes [mean, std, skew] along particle dim=1. Input: (B, M) -> Output: (B, 3)."""
    mean = x.mean(dim=1)
    centered = x - mean.unsqueeze(1)
    var = (centered ** 2).mean(dim=1)
    std = torch.sqrt(var + 1e-6)
    skew = ((centered / std.unsqueeze(1)) ** 3).mean(dim=1).clamp(-5.0, 5.0)
    return torch.stack([mean, std, skew], dim=-1)


class ContinuumMPMFGEnv:
    """Tier 1 GPU-vectorized 3-population Common-Noise Microstructure MFG engine.

    Supports both:
      - Full 3-population non-linear depth impact mode (`env_mpmfg_base.yaml`)
      - Deterministic linear-quadratic single-population benchmark (`env_lq_benchmark.yaml`)
    """

    MARKET_DIM = 4     # [S_t - S0, realized_vol, ofi_t, avg_spread_t]
    MF_STAT_DIM = 15   # 3 pops * 3 inv moments (9) + 3 pops * 2 action moments (6)
    MACRO_FLOW_DIM = 4 # [v_take, d_make, ofi, avg_spread]

    def __init__(self, cfg: dict[str, Any], device: torch.device) -> None:
        self.cfg = cfg
        self.device = device

        sim = cfg["simulation"]
        self.T = int(sim["T"])
        self.dt = float(sim["dt"])
        self.sqrt_dt = self.dt ** 0.5
        self.M = int(sim["num_particles_per_pop"])

        mkt = cfg["market"]
        self.S0 = float(mkt["S0"])
        self.sigma_0 = float(mkt["sigma_0"])
        impact = mkt.get("impact", {})
        self.nonlinear_depth = bool(
            impact.get("nonlinear_depth_impact", mkt.get("nonlinear_depth_impact", False))
        )
        self.base_lambda = float(
            impact.get("base_lambda", mkt.get("permanent_impact_lambda", 0.1))
        )
        self.depth_beta = float(impact.get("depth_elasticity_beta", 1.0))
        self.min_depth_floor = float(impact.get("min_depth_floor", 0.05))

        shares = cfg["population_shares"]
        self.shares = {p: float(shares.get(p, 0.0)) for p in POPS}
        self.active_pops = [p for p in POPS if self.shares[p] > 0.0]
        self.pops_cfg = cfg["populations"]

        mf_cfg = cfg.get("mean_field_representation", {})
        self.include_market = bool(mf_cfg.get("include_market_state", True))
        self.normalize_obs = bool(mf_cfg.get("normalize_obs", True))

    def private_dim(self, pop: str) -> int:
        # mm: [q, t_norm], ex: [q, t_norm], dt: [q, alpha, t_norm]
        return 3 if pop == "dt" else 2

    def obs_dim(self, pop: str) -> int:
        base = self.private_dim(pop) + self.MF_STAT_DIM
        return base + (self.MARKET_DIM if self.include_market else 0)

    def action_dim(self, pop: str) -> int:
        return 2 if pop == "mm" else 1

    def action_bounds(self, pop: str) -> tuple[torch.Tensor, torch.Tensor]:
        pc = self.pops_cfg[pop]
        if pop == "mm":
            lo = torch.full((2,), float(pc["spread_min"]), device=self.device)
            hi = torch.full((2,), float(pc["spread_max"]), device=self.device)
        else:
            lo = torch.tensor([float(pc["action_min"])], device=self.device)
            hi = torch.tensor([float(pc["action_max"])], device=self.device)
        return lo, hi

    def _effective_lambda(self, d_make: torch.Tensor) -> torch.Tensor:
        if not self.nonlinear_depth:
            return torch.full_like(d_make, self.base_lambda)
        eff_depth = torch.clamp(d_make, min=self.min_depth_floor)
        return self.base_lambda / (eff_depth ** self.depth_beta)

    def _init_states(self, B: int) -> dict[str, torch.Tensor]:
        states: dict[str, torch.Tensor] = {}
        for p in POPS:
            if p in self.pops_cfg:
                pc = self.pops_cfg[p]
                q0 = float(pc["q0_mean"]) + float(pc["q0_std"]) * torch.randn((B, self.M), device=self.device)
            else:
                q0 = torch.zeros((B, self.M), device=self.device)
            states[f"q_{p}"] = q0

        states["alpha_dt"] = torch.zeros((B, self.M), device=self.device)
        states["S"] = torch.full((B,), self.S0, device=self.device)
        states["realized_vol"] = torch.full((B,), self.sigma_0, device=self.device)
        states["ofi"] = torch.zeros((B,), device=self.device)
        states["avg_spread"] = torch.full((B,), 0.10, device=self.device)
        return states

    def _build_mf_stats(
        self,
        states: dict[str, torch.Tensor],
        prev_actions: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        chunks = []
        for p in POPS:
            chunks.append(_safe_moments(states[f"q_{p}"]))
        for p in POPS:
            a_scalar = prev_actions[p].mean(dim=-1)  # (B, M)
            chunks.append(torch.stack([a_scalar.mean(dim=1), a_scalar.std(dim=1) + 1e-6], dim=-1))
        return torch.cat(chunks, dim=-1)  # (B, 15)

    def _build_obs(
        self,
        pop: str,
        t: int,
        states: dict[str, torch.Tensor],
        mf_stats: torch.Tensor,
    ) -> torch.Tensor:
        B = states["S"].shape[0]
        t_norm = torch.full((B, self.M, 1), t / float(self.T), device=self.device)
        q = states[f"q_{pop}"].unsqueeze(-1)
        if self.normalize_obs:
            q_scale = 10.0
            q_in = q / q_scale
        else:
            q_in = q

        if pop == "dt":
            priv = torch.cat([q_in, states["alpha_dt"].unsqueeze(-1), t_norm], dim=-1)
        else:
            priv = torch.cat([q_in, t_norm], dim=-1)

        mf_exp = mf_stats.unsqueeze(1).expand(B, self.M, -1)
        parts = [priv, mf_exp]
        if self.include_market:
            mkt = torch.stack(
                [
                    (states["S"] - self.S0) / 10.0 if self.normalize_obs else (states["S"] - self.S0),
                    states["realized_vol"],
                    states["ofi"] / 10.0 if self.normalize_obs else states["ofi"],
                    states["avg_spread"],
                ],
                dim=-1,
            ).unsqueeze(1).expand(B, self.M, -1)
            parts.append(mkt)
        return torch.cat(parts, dim=-1)

    @torch.no_grad()
    def rollout(
        self,
        policies: dict[str, Any],
        shocks: dict[str, torch.Tensor],
        deterministic: bool = False,
        fixed_mf_flow: dict[str, torch.Tensor] | None = None,
        deviate_pop: str | None = None,
        deviate_policy: Any | None = None,
        collect_transitions: bool = True,
    ) -> dict[str, Any]:
        """Simulates B common-noise paths x M particles per population over T steps.

        When `fixed_mf_flow` is provided, endogenous aggregates and MF observations are
        clamped to the frozen flow (used for damped inner-loop updates and BR auditing).
        """
        dW0 = shocks["dW0"].to(self.device)
        dJ0 = shocks["dJ0"].to(self.device)
        eps0 = shocks["eps0"].to(self.device)
        B = dW0.shape[0]

        states = self._init_states(B)
        prev_actions = {
            p: torch.zeros((B, self.M, self.action_dim(p)), device=self.device) for p in POPS
        }

        mf_stats_traj = torch.zeros((B, self.T, self.MF_STAT_DIM), device=self.device)
        macro_traj = torch.zeros((B, self.T, self.MACRO_FLOW_DIM), device=self.device)
        price_traj = torch.zeros((B, self.T + 1), device=self.device)
        price_traj[:, 0] = states["S"]

        returns = {p: torch.zeros((B, self.M), device=self.device) for p in POPS}
        transitions: dict[str, dict[str, list[torch.Tensor]]] = {
            p: {"obs": [], "act": [], "rew": [], "next_obs": [], "done": []}
            for p in self.active_pops
        }

        obs_curr: dict[str, torch.Tensor] = {}
        mf_stats_curr = (
            fixed_mf_flow["mf_stats"][:, 0]
            if fixed_mf_flow is not None
            else self._build_mf_stats(states, prev_actions)
        )
        for p in self.active_pops:
            obs_curr[p] = self._build_obs(p, 0, states, mf_stats_curr)

        for t in range(self.T):
            actions: dict[str, torch.Tensor] = {}
            for p in POPS:
                if p not in self.active_pops:
                    actions[p] = torch.zeros((B, self.M, self.action_dim(p)), device=self.device)
                    continue
                pol = deviate_policy if (deviate_pop == p and deviate_policy is not None) else policies[p]
                flat_obs = obs_curr[p].reshape(B * self.M, -1)
                act = pol.act(flat_obs, deterministic=deterministic)
                actions[p] = act.reshape(B, self.M, self.action_dim(p))

            # --- Aggregate endogenous demand and depth ---
            if fixed_mf_flow is not None:
                v_take = fixed_mf_flow["macro"][:, t, 0]
                d_make = fixed_mf_flow["macro"][:, t, 1]
                ofi_t = fixed_mf_flow["macro"][:, t, 2]
                avg_spread_t = fixed_mf_flow["macro"][:, t, 3]
            else:
                v_ex_mean = actions["ex"].squeeze(-1).mean(dim=1) if self.shares["ex"] > 0 else torch.zeros(B, device=self.device)
                v_dt_mean = actions["dt"].squeeze(-1).mean(dim=1) if self.shares["dt"] > 0 else torch.zeros(B, device=self.device)
                v_take = self.shares["ex"] * v_ex_mean + self.shares["dt"] * v_dt_mean

                if self.shares["mm"] > 0:
                    mm_cfg = self.pops_cfg["mm"]
                    half_spreads = actions["mm"]  # (B, M, 2) -> [delta_b, delta_a]
                    avg_spread_t = half_spreads.sum(dim=-1).mean(dim=1)
                    # Effective liquidity depth decays exponentially with quoted half-spreads
                    depth_contrib = torch.exp(-float(mm_cfg["fill_decay_kappa"]) * half_spreads.mean(dim=-1)).mean(dim=1)
                    d_make = self.shares["mm"] * depth_contrib
                else:
                    avg_spread_t = torch.zeros(B, device=self.device)
                    d_make = torch.ones(B, device=self.device)
                ofi_t = v_take

            macro_traj[:, t, 0] = v_take
            macro_traj[:, t, 1] = d_make
            macro_traj[:, t, 2] = ofi_t
            macro_traj[:, t, 3] = avg_spread_t
            mf_stats_traj[:, t] = mf_stats_curr

            # --- Midprice transition with endogenous impact + common noise ---
            lam_eff = self._effective_lambda(d_make)
            alpha_drift = torch.zeros(B, device=self.device)
            if "dt" in self.active_pops:
                ac = self.pops_cfg["dt"]["alpha_process"]
                alpha_drift = float(ac["drift_loading"]) * states["alpha_dt"].mean(dim=1) * self.shares["dt"]

            dS = (lam_eff * v_take + alpha_drift) * self.dt + self.sigma_0 * dW0[:, t] + dJ0[:, t]
            S_next = states["S"] + dS
            price_traj[:, t + 1] = S_next

            # --- Population state transitions & step rewards ---
            step_rewards: dict[str, torch.Tensor] = {}
            is_terminal = (t == self.T - 1)

            # 1) Market Makers (MM)
            if "mm" in self.active_pops:
                mc = self.pops_cfg["mm"]
                db = actions["mm"][:, :, 0]
                da = actions["mm"][:, :, 1]
                q_mm = states["q_mm"]
                A = float(mc["fill_intensity_A"])
                k_fill = float(mc["fill_decay_kappa"])

                # Imbalance tilts buyer/seller arrival intensity toward aggressive flow
                buy_press = torch.clamp(v_take, min=0.0).unsqueeze(1)
                sell_press = torch.clamp(-v_take, min=0.0).unsqueeze(1)
                lam_ask = (A + buy_press) * torch.exp(-k_fill * da) * self.dt
                lam_bid = (A + sell_press) * torch.exp(-k_fill * db) * self.dt

                fills_bid = torch.poisson(lam_bid.clamp(max=50.0))
                fills_ask = torch.poisson(lam_ask.clamp(max=50.0))

                # Adverse selection cost rises with DT share and realized informed shock
                adv_sel = self.shares["dt"] * torch.abs(dS).unsqueeze(1) * 0.5 * (fills_bid + fills_ask)
                spread_pnl = db * fills_bid + da * fills_ask

                q_mm_next = (q_mm + fills_bid - fills_ask).clamp(
                    -float(mc["max_inventory"]), float(mc["max_inventory"])
                )
                mtm_pnl = q_mm * dS.unsqueeze(1)
                inv_pen = float(mc["running_inv_penalty_phi"]) * (q_mm ** 2) * self.dt
                r_mm = spread_pnl + mtm_pnl - adv_sel - inv_pen
                if is_terminal:
                    r_mm = r_mm - float(mc["terminal_inv_penalty_psi"]) * (q_mm_next ** 2)

                states["q_mm"] = q_mm_next
                step_rewards["mm"] = r_mm
                returns["mm"] += r_mm

            # 2) Institutional Execution Agents (EX)
            if "ex" in self.active_pops:
                ec = self.pops_cfg["ex"]
                v_ex = actions["ex"].squeeze(-1)
                q_ex = states["q_ex"]
                q_ex_next = q_ex + v_ex * self.dt

                # Wealth increment minus temporary impact & spread crossing cost
                spread_cost = 0.5 * avg_spread_t.unsqueeze(1) * torch.abs(v_ex) * self.dt
                temp_cost = float(ec["temp_impact_kappa"]) * (v_ex ** 2) * self.dt
                inv_pen = float(ec["running_inv_penalty_phi"]) * (q_ex ** 2) * self.dt
                r_ex = q_ex * dS.unsqueeze(1) - temp_cost - spread_cost - inv_pen
                if is_terminal:
                    r_ex = r_ex - float(ec["terminal_inv_penalty_psi"]) * (q_ex_next ** 2)

                states["q_ex"] = q_ex_next
                step_rewards["ex"] = r_ex
                returns["ex"] += r_ex

            # 3) Informed Directional Traders (DT)
            if "dt" in self.active_pops:
                dc = self.pops_cfg["dt"]
                ac = dc["alpha_process"]
                v_dt = actions["dt"].squeeze(-1)
                q_dt = states["q_dt"]
                q_dt_next = (q_dt + v_dt * self.dt).clamp(
                    -float(dc["max_inventory"]), float(dc["max_inventory"])
                )

                spread_cost = 0.5 * avg_spread_t.unsqueeze(1) * torch.abs(v_dt) * self.dt
                temp_cost = float(dc["temp_impact_kappa"]) * (v_dt ** 2) * self.dt
                inv_pen = float(dc["running_inv_penalty_phi"]) * (q_dt ** 2) * self.dt
                r_dt = q_dt * dS.unsqueeze(1) - temp_cost - spread_cost - inv_pen
                if is_terminal:
                    r_dt = r_dt - float(dc["terminal_inv_penalty_psi"]) * (q_dt_next ** 2)

                # Ornstein-Uhlenbeck private alpha correlated with next common noise
                rho = float(ac["common_noise_corr"])
                idio = torch.randn((B, self.M), device=self.device)
                next_eps = eps0[:, min(t + 1, self.T - 1)].unsqueeze(1)
                shock_alpha = rho * next_eps + ((1.0 - rho ** 2) ** 0.5) * idio
                states["alpha_dt"] = (
                    states["alpha_dt"]
                    - float(ac["mean_reversion_theta"]) * states["alpha_dt"] * self.dt
                    + float(ac["signal_vol"]) * self.sqrt_dt * shock_alpha
                )
                states["q_dt"] = q_dt_next
                step_rewards["dt"] = r_dt
                returns["dt"] += r_dt

            # --- Update shared market summary & next observations ---
            states["S"] = S_next
            inst_vol = torch.abs(dS) / self.sqrt_dt
            states["realized_vol"] = 0.85 * states["realized_vol"] + 0.15 * inst_vol
            states["ofi"] = ofi_t
            states["avg_spread"] = avg_spread_t
            prev_actions = actions

            next_t = min(t + 1, self.T - 1)
            mf_stats_next = (
                fixed_mf_flow["mf_stats"][:, next_t]
                if fixed_mf_flow is not None
                else self._build_mf_stats(states, prev_actions)
            )
            obs_next = {p: self._build_obs(p, t + 1, states, mf_stats_next) for p in self.active_pops}

            if collect_transitions:
                done_tensor = torch.full((B * self.M, 1), 1.0 if is_terminal else 0.0, device=self.device)
                for p in self.active_pops:
                    transitions[p]["obs"].append(obs_curr[p].reshape(B * self.M, -1))
                    transitions[p]["act"].append(actions[p].reshape(B * self.M, -1))
                    transitions[p]["rew"].append(step_rewards[p].reshape(B * self.M, 1))
                    transitions[p]["next_obs"].append(obs_next[p].reshape(B * self.M, -1))
                    transitions[p]["done"].append(done_tensor)

            obs_curr = obs_next
            mf_stats_curr = mf_stats_next

        mean_returns = {p: float(returns[p].mean().item()) for p in self.active_pops}
        welfare = sum(self.shares[p] * mean_returns[p] for p in self.active_pops)

        packed_transitions = {}
        if collect_transitions:
            for p in self.active_pops:
                packed_transitions[p] = {k: torch.cat(v, dim=0) for k, v in transitions[p].items()}

        return {
            "transitions": packed_transitions,
            "mf_flow": {"mf_stats": mf_stats_traj, "macro": macro_traj},
            "market_paths": {
                "prices": price_traj,
                "spreads": macro_traj[:, :, 3],
                "ofi": macro_traj[:, :, 2],
                "depth": macro_traj[:, :, 1],
            },
            "returns": mean_returns,
            "welfare": welfare,
        }