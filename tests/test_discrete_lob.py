from __future__ import annotations

import numpy as np

from src.envs.discrete_lob import DiscreteLOBTransferEvaluator, PriceTimeOrderBook
from tests.conftest import ConstantPolicy


def test_lob_strict_price_time_priority() -> None:
    book = PriceTimeOrderBook(tick_size=0.01)
    # Two makers quote identical ask price; maker 10 arrives before maker 20
    book.add_limit(agent_id=10, side="ask", price=100.05, qty=3.0, step=0)
    book.add_limit(agent_id=20, side="ask", price=100.05, qty=4.0, step=1)
    # Better ask price from maker 30 should execute ahead of both despite later timestamp
    book.add_limit(agent_id=30, side="ask", price=100.02, qty=2.0, step=2)

    fills = book.execute_market(taker_id=99, side="buy", qty=6.0)
    assert fills == [
        (99, 30, 100.02, 2.0),  # Best price first
        (99, 10, 100.05, 3.0),  # Earlier timestamp at 100.05 next
        (99, 20, 100.05, 1.0),  # Partial fill on maker 20
    ]
    assert book.best_ask() == 100.05


def test_lob_cancel_agent_orders_removes_only_target_agent() -> None:
    book = PriceTimeOrderBook(tick_size=0.01)
    book.add_limit(agent_id=1, side="bid", price=99.95, qty=5.0, step=0)
    book.add_limit(agent_id=2, side="bid", price=99.90, qty=5.0, step=0)

    assert book.best_bid() == 99.95
    book.cancel_agent_orders(agent_id=1)
    assert book.best_bid() == 99.90


def test_discrete_lob_transfer_episode_smoke(tiny_mpmfg_cfg: dict) -> None:
    lob_cfg = {
        "transfer_sweep": {"population_shares": {"mm": 0.35, "ex": 0.35, "dt": 0.30}},
        "order_book": {
            "T": 10,
            "dt": 0.05,
            "initial_midprice": 100.0,
            "tick_size": 0.01,
            "lot_size": 1.0,
            "initial_depth_levels": 5,
            "initial_qty_per_level": 5.0,
            "cancel_replace_each_step": True,
            "randomize_tie_breaking": True,
        },
        "exogenous_background_flow": {
            "enabled": True,
            "limit_order_rate": 3.0,
            "market_order_rate": 1.0,
            "spread_offset_ticks_max": 5,
        },
    }
    evaluator = DiscreteLOBTransferEvaluator(lob_cfg, tiny_mpmfg_cfg)
    policies = {
        "mm": ConstantPolicy([0.05, 0.05]),
        "ex": ConstantPolicy([-2.0]),
        "dt": ConstantPolicy([1.0]),
    }
    res = evaluator.run_episode(policies, N=15, rng=np.random.default_rng(7), deviate_pop="ex")

    assert set(res["pop_rewards"].keys()) == {"mm", "ex", "dt"}
    assert res["deviating_reward"] is not None
    assert res["mean_spread"] > 0.0
    assert res["prices"].shape == (11,)
    assert np.isfinite(res["prices"]).all()