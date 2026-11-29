from __future__ import annotations

from pathlib import Path

import torch

from src.envs.common_noise import generate_common_noise, load_eval_bank, save_eval_bank
from src.utils.checkpointing import CheckpointManager


def test_common_noise_reproducibility_and_shapes(cpu_device: torch.device) -> None:
    mkt_cfg = {"common_noise_process": {"type": "jump_diffusion", "jump_intensity": 2.0, "jump_std": 0.5}}
    s1 = generate_common_noise(8, 25, 0.01, mkt_cfg, cpu_device, seed=123)
    s2 = generate_common_noise(8, 25, 0.01, mkt_cfg, cpu_device, seed=123)

    for key in ("dW0", "dJ0", "eps0"):
        assert s1[key].shape == (8, 25)
        assert torch.allclose(s1[key], s2[key])


def test_gaussian_mode_has_zero_jumps(cpu_device: torch.device) -> None:
    mkt_cfg = {"common_noise_process": {"type": "gaussian"}}
    s = generate_common_noise(16, 40, 0.01, mkt_cfg, cpu_device, seed=7)
    assert torch.all(s["dJ0"] == 0.0)


def test_eval_bank_save_and_load(tmp_path: Path, cpu_device: torch.device) -> None:
    bank_path = tmp_path / "bank" / "eval_shocks.pt"
    mkt_cfg = {"common_noise_process": {"type": "jump_diffusion", "jump_intensity": 0.5, "jump_std": 0.35}}
    save_eval_bank(bank_path, num_paths=12, T=20, dt=0.01, market_cfg=mkt_cfg, seed=2026)

    loaded = load_eval_bank(bank_path, cpu_device)
    assert loaded["dW0"].shape == (12, 20)
    assert loaded["dJ0"].shape == (12, 20)


def test_checkpoint_manager_atomic_prune_and_rng_restore(tmp_path: Path) -> None:
    mgr = CheckpointManager(tmp_path / "ckpts", keep_last_k=2, atomic=True)
    for step in range(4):
        mgr.save(step, {"val": step * 10})

    saved_files = sorted((tmp_path / "ckpts").glob("ckpt_step_*.pt"))
    assert len(saved_files) == 2
    assert saved_files[-1].name == "ckpt_step_00003.pt"

    # Capture next random draw right after saving step 3, then mutate RNG and verify restore
    expected_draw = torch.rand(4)
    mgr.save(4, {"val": 40})
    post_save_draw = torch.rand(4)

    _ = torch.rand(100)
    ckpt = mgr.load_latest()
    assert ckpt is not None and ckpt["step"] == 4
    restored_draw = torch.rand(4)
    assert torch.allclose(post_save_draw, restored_draw)
    assert not torch.allclose(expected_draw, restored_draw)