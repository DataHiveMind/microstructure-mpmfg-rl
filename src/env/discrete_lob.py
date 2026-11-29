from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class LimitOrder:
    order_id: int
    agent_id: int
    side: str          # "bid" | "ask"
    price: float
    qty: float
    timestamp: int


class PriceTimeOrderBook:
    """Strict price-time (FIFO) priority Limit Order Book."""

    def __init__(self, tick_size: float = 0.01) -> None:
        self.tick = tick_size
        self._seq = 0
        self._bids: list[tuple[float, int, LimitOrder]] = []  # max-heap via negated price
        self._asks: list[tuple[float, int, LimitOrder]] = []  # min-heap
        self._active: dict[int, LimitOrder] = {}

    def _round_tick(self, price: float) -> float:
        return round(round(price / self.tick) * self.tick, 4)

    def _clean_heaps(self) -> None:
        while self._bids and self._bids[0][2].order_id not in self._active:
            heapq.heappop(self._bids)
        while self._asks and self._asks[0][2].order_id not in self._active:
            heapq.heappop(self._asks)

    def best_bid(self) -> float | None:
        self._clean_heaps()
        return self._bids[0][2].price if self._bids else None

    def best_ask(self) -> float | None:
        self._clean_heaps()
        return self._asks[0][2].price if self._asks else None

    def midprice(self, fallback: float) -> float:
        bb, ba = self.best_bid(), self.best_ask()
        if bb is not None and ba is not None:
            return 0.5 * (bb + ba)
        return fallback

    def spread(self) -> float:
        bb, ba = self.best_bid(), self.best_ask()
        if bb is None or ba is None:
            return self.tick * 10.0
        return max(self.tick, ba - bb)

    def cancel_agent_orders(self, agent_id: int) -> None:
        to_del = [oid for oid, o in self._active.items() if o.agent_id == agent_id]
        for oid in to_del:
            del self._active[oid]

    def add_limit(self, agent_id: int, side: str, price: float, qty: float, step: int) -> int:
        if qty <= 0.0:
            return -1
        self._seq += 1
        p = self._round_tick(price)
        order = LimitOrder(self._seq, agent_id, side, p, qty, step)
        self._active[self._seq] = order
        if side == "bid":
            heapq.heappush(self._bids, (-p, self._seq, order))
        else:
            heapq.heappush(self._asks, (p, self._seq, order))
        return self._seq

    def execute_market(self, taker_id: int, side: str, qty: float) -> list[tuple[int, int, float, float]]:
        """Executes a market order ('buy' lifts asks, 'sell' hits bids).
        Returns list of (taker_id, maker_id, fill_price, fill_qty).
        """
        fills: list[tuple[int, int, float, float]] = []
        rem = qty
        book = self._asks if side == "buy" else self._bids

        while rem > 1e-8:
            self._clean_heaps()
            if not book:
                break
            top_order = book[0][2]
            matched = min(rem, top_order.qty)
            fills.append((taker_id, top_order.agent_id, top_order.price, matched))
            top_order.qty -= matched
            rem -= matched
            if top_order.qty <= 1e-8:
                del self._active[top_order.order_id]
                heapq.heappop(book)
        return fills


class DiscreteLOBTransferEvaluator:
    """Tier 2 finite-N event-driven LOB stress test for zero-shot MPMFG policy transfer."""

    def __init__(self, lob_cfg: dict[str, Any], env_cfg: dict[str, Any]) -> None:
        self.lob_cfg = lob_cfg
        self.env_cfg = env_cfg
        self.ob_cfg = lob_cfg["order_book"]
        self.bg_cfg = lob_cfg["exogenous_background_flow"]

    def _seed_book(self, book: PriceTimeOrderBook, mid: float) -> None:
        levels = int(self.ob_cfg["initial_depth_levels"])
        qty = float(self.ob_cfg["initial_qty_per_level"])
        tick = float(self.ob_cfg["tick_size"])
        for lvl in range(1, levels + 1):
            book.add_limit(-1, "bid", mid - lvl * tick, qty, 0)
            book.add_limit(-1, "ask", mid + lvl * tick, qty, 0)

    @torch.no_grad()
    def run_episode(
        self,
        policies: dict[str, Any],
        N: int,
        rng: np.random.Generator,
        deviate_pop: str | None = None,
        deviate_policy: Any | None = None,
    ) -> dict[str, Any]:
        shares = self.lob_cfg["transfer_sweep"]["population_shares"]
        n_mm = max(1, int(round(N * shares["mm"])))
        n_ex = max(1, int(round(N * shares["ex"])))
        n_dt = max(1, N - n_mm - n_ex)

        agent_types = (["mm"] * n_mm) + (["ex"] * n_ex) + (["dt"] * n_dt)
        T = int(self.ob_cfg["T"])
        dt = float(self.ob_cfg["dt"])
        S0 = float(self.ob_cfg["initial_midprice"])

        book = PriceTimeOrderBook(tick_size=float(self.ob_cfg["tick_size"]))
        self._seed_book(book, S0)

        inv = np.zeros(len(agent_types), dtype=np.float64)
        cash = np.zeros(len(agent_types), dtype=np.float64)
        alpha = np.zeros(len(agent_types), dtype=np.float64)
        for i, t_name in enumerate(agent_types):
            pc = self.env_cfg["populations"][t_name]
            inv[i] = rng.normal(float(pc["q0_mean"]), float(pc["q0_std"]))

        mid = S0
        spreads = np.zeros(T)
        mids = np.zeros(T + 1)
        mids[0] = S0
        deviating_idx = agent_types.index(deviate_pop) if deviate_pop else -1

        for t in range(T):
            # Exogenous background liquidity to prevent small-N empty books
            if self.bg_cfg.get("enabled", True):
                n_bg_lim = rng.poisson(float(self.bg_cfg["limit_order_rate"]))
                max_off = int(self.bg_cfg["spread_offset_ticks_max"])
                for _ in range(n_bg_lim):
                    side = "bid" if rng.random() < 0.5 else "ask"
                    off = rng.integers(1, max_off + 1) * book.tick
                    px = mid - off if side == "bid" else mid + off
                    book.add_limit(-1, side, px, float(self.ob_cfg["lot_size"]), t)

            order_seq = np.arange(len(agent_types))
            if self.ob_cfg.get("randomize_tie_breaking", True):
                rng.shuffle(order_seq)

            # Build lightweight empirical mean-field vector matching ContinuumMPMFGEnv layout
            mf_vec = np.zeros(15, dtype=np.float32)
            for idx_p, p_name in enumerate(("mm", "ex", "dt")):
                mask = np.array([at == p_name for at in agent_types])
                vals = inv[mask]
                if len(vals) > 0:
                    mf_vec[idx_p * 3] = vals.mean()
                    mf_vec[idx_p * 3 + 1] = vals.std() + 1e-6

            mkt_vec = np.array([(mid - S0) / 10.0, 1.0, 0.0, book.spread()], dtype=np.float32)

            for aid in order_seq:
                p_name = agent_types[aid]
                priv = (
                    np.array([inv[aid] / 10.0, alpha[aid], t / float(T)], dtype=np.float32)
                    if p_name == "dt"
                    else np.array([inv[aid] / 10.0, t / float(T)], dtype=np.float32)
                )
                obs = torch.from_numpy(np.concatenate([priv, mf_vec, mkt_vec])).unsqueeze(0)
                pol = deviate_policy if (aid == deviating_idx and deviate_policy is not None) else policies[p_name]
                act = pol.act(obs.to(next(pol.parameters()).device), deterministic=True).cpu().numpy()[0]

                if p_name == "mm":
                    if self.ob_cfg.get("cancel_replace_each_step", True):
                        book.cancel_agent_orders(int(aid))
                    book.add_limit(int(aid), "bid", mid - float(act[0]), float(self.ob_cfg["lot_size"]), t)
                    book.add_limit(int(aid), "ask", mid + float(act[1]), float(self.ob_cfg["lot_size"]), t)
                else:
                    qty = abs(float(act[0])) * dt
                    if qty > 1e-4:
                        side = "buy" if float(act[0]) > 0 else "sell"
                        fills = book.execute_market(int(aid), side, qty)
                        for taker_id, maker_id, px, fqty in fills:
                            sign = 1.0 if side == "buy" else -1.0
                            inv[taker_id] += sign * fqty
                            cash[taker_id] -= sign * px * fqty
                            if maker_id >= 0:
                                inv[maker_id] -= sign * fqty
                                cash[maker_id] += sign * px * fqty

            mid = book.midprice(mid)
            mids[t + 1] = mid
            spreads[t] = book.spread()

        # Terminal mark-to-market wealth minus terminal inventory penalty
        mtm = cash + inv * mid
        pop_rewards: dict[str, float] = {}
        for p_name in ("mm", "ex", "dt"):
            psi = float(self.env_cfg["populations"][p_name]["terminal_inv_penalty_psi"])
            idxs = [i for i, at in enumerate(agent_types) if at == p_name]
            vals = mtm[idxs] - psi * (inv[idxs] ** 2)
            pop_rewards[p_name] = float(vals.mean())

        return {
            "pop_rewards": pop_rewards,
            "deviating_reward": float(mtm[deviating_idx] - self.env_cfg["populations"][deviate_pop]["terminal_inv_penalty_psi"] * (inv[deviating_idx] ** 2))
            if deviating_idx >= 0
            else None,
            "mean_spread": float(spreads.mean()),
            "prices": mids,
        }