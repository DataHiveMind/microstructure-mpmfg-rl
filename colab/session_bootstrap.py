from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from colab.drive_setup import (
    DEFAULT_COLAB_NB_DIR,
    DEFAULT_DRIVE_ROOT,
    mount_google_drive,
    provision_drive_workspace,
    verify_config_paths,
)

DEFAULT_REPO_URL = "https://github.com/DataHiveMind/microstructure-mpmfg-rl.git"
DEFAULT_REPO_DIR = Path("/content/microstructure-mpmfg-rl")


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def init_colab_session(
    repo_url: str = DEFAULT_REPO_URL,
    repo_dir: str | Path = DEFAULT_REPO_DIR,
    drive_root: str | Path = DEFAULT_DRIVE_ROOT,
    colab_nb_dir: str | Path = DEFAULT_COLAB_NB_DIR,
    install_deps: bool = False,
    pull_latest: bool = True,
) -> dict[str, Any]:
    """Mounts Drive, syncs GitHub repo, provisions folders, and reports GPU status."""
    in_colab = mount_google_drive()
    repo = Path(repo_dir)

    if in_colab:
        if not repo.exists():
            _run(["git", "clone", repo_url, str(repo)])
        elif pull_latest:
            _run(["git", "-C", str(repo), "pull", "--ff-only"])
        os.chdir(repo)

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    if install_deps:
        _run([sys.executable, "-m", "pip", "install", "-q", "pyyaml", "pyarrow", "pandas", "matplotlib", "pytest"])

    manifest = provision_drive_workspace(drive_root=drive_root, colab_nb_dir=colab_nb_dir)
    missing = verify_config_paths(repo) if (repo / "configs").exists() else []

    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    summary = {
        "in_colab": in_colab,
        "repo_dir": str(repo),
        "drive_root": manifest["drive_root"],
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "missing_config_dirs": missing,
    }
    print(f"[Colab Ready] GPU={gpu_name} ({vram_gb} GB) | Drive={manifest['drive_root']} | Missing dirs={len(missing)}")
    return summary