from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DRIVE_ROOT = Path("/content/drive/MyDrive/microstructure-mpmfg-rl")
DEFAULT_COLAB_NB_DIR = Path("/content/drive/MyDrive/Colab Notebooks/microstructure-mpmfg-rl")

REQUIRED_SUBDIRS = (
    "datasets/common_noise_eval_bank",
    "checkpoints/lq_validation",
    "checkpoints/mpmfg_deepomd",
    "checkpoints/baselines/homogeneous_mfg",
    "checkpoints/simplex_sweep",
    "runs",
    "artifacts/figures",
    "artifacts/tables",
)


def mount_google_drive(force_remount: bool = False) -> bool:
    """Mounts Google Drive when running inside Google Colab; no-op locally."""
    try:
        from google.colab import drive  # type: ignore

        drive.mount("/content/drive", force_remount=force_remount)
        return True
    except ImportError:
        return False


def provision_drive_workspace(
    drive_root: str | Path = DEFAULT_DRIVE_ROOT,
    colab_nb_dir: str | Path = DEFAULT_COLAB_NB_DIR,
) -> dict[str, Any]:
    """Creates the full persistent Drive folder hierarchy and writes workspace_manifest.json."""
    root = Path(drive_root)
    nb_dir = Path(colab_nb_dir)
    created: list[str] = []

    for sub in REQUIRED_SUBDIRS:
        target = root / sub
        target.mkdir(parents=True, exist_ok=True)
        created.append(str(target))

    nb_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "project": "microstructure-mpmfg-rl",
        "provisioned_utc": datetime.now(timezone.utc).isoformat(),
        "drive_root": str(root),
        "colab_notebooks_dir": str(nb_dir),
        "directories": created,
    }
    manifest_path = root / "workspace_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_config_paths(repo_root: str | Path) -> list[str]:
    """Checks that every parent directory referenced in configs/*.yaml exists on Drive."""
    import yaml

    repo = Path(repo_root)
    missing: list[str] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for v in node:
                _walk(v)
        elif isinstance(node, str) and node.startswith("/content/drive/"):
            p = Path(node)
            parent = p.parent if p.suffix else p
            if not parent.exists():
                missing.append(str(parent))

    for cfg_file in sorted((repo / "configs").glob("*.yaml")):
        with open(cfg_file, "r", encoding="utf-8") as f:
            _walk(yaml.safe_load(f))

    return sorted(set(missing))


if __name__ == "__main__":
    mount_google_drive()
    info = provision_drive_workspace()
    print(f"Provisioned {len(info['directories'])} Drive directories at {info['drive_root']}")