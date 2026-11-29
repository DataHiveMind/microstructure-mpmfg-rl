from __future__ import annotations

import json
import re
from pathlib import Path

from colab.drive_setup import DEFAULT_COLAB_NB_DIR

GPU_NOTEBOOKS = {
    "01_lq_analytical_benchmark",
    "02_train_mp_deepomd",
    "03_train_baselines_and_mfc",
    "04_exploitability_auditor",
    "05_simplex_phase_sweep",
}

CELL_HEADER_RE = re.compile(r"^# %%(?:\s*\[(?P<kind>markdown)\])?.*$", re.MULTILINE)


def script_to_ipynb_dict(script_text: str, use_gpu: bool = False) -> dict:
    """Parses a '# %%'-delimited Python script into a valid nbformat v4.5 dictionary."""
    matches = list(CELL_HEADER_RE.finditer(script_text))
    cells: list[dict] = []

    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(script_text)
        body = script_text[start:end].strip("\n")
        kind = match.group("kind")

        if kind == "markdown":
            md_lines = [re.sub(r"^#\s?", "", line) for line in body.splitlines()]
            source = [line + "\n" for line in md_lines[:-1]] + ([md_lines[-1]] if md_lines else [])
            cells.append({"cell_type": "markdown", "metadata": {}, "source": source})
        else:
            code_lines = body.splitlines()
            source = [line + "\n" for line in code_lines[:-1]] + ([code_lines[-1]] if code_lines else [])
            cells.append(
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": source,
                }
            )

    metadata: dict = {
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    }
    if use_gpu:
        metadata["accelerator"] = "GPU"

    return {"nbformat": 4, "nbformat_minor": 5, "metadata": metadata, "cells": cells}


import shutil

def build_all_notebooks(
    src_dir: str | Path = "notebooks",
    mirror_to_drive: bool = True,
    drive_nb_dir: str | Path = DEFAULT_COLAB_NB_DIR,
) -> list[Path]:
    """Compiles notebooks/*.py -> .ipynb and mirrors all 00-06 .ipynb files to Drive."""
    src_path = Path(src_dir)
    drive_target = Path(drive_nb_dir)
    if mirror_to_drive:
        drive_target.mkdir(parents=True, exist_ok=True)

    built: list[Path] = []

    # 1) Compile any # %% Python scripts into .ipynb
    for py_file in sorted(src_path.glob("[0-9][0-9]_*.py")):
        nb_dict = script_to_ipynb_dict(
            py_file.read_text(encoding="utf-8"),
            use_gpu=(py_file.stem in GPU_NOTEBOOKS),
        )
        local_ipynb = py_file.with_suffix(".ipynb")
        local_ipynb.write_text(json.dumps(nb_dict, indent=2), encoding="utf-8")
        built.append(local_ipynb)

    # 2) Pick up any pre-existing .ipynb files not built from .py
    seen = {p.name for p in built}
    for nb_file in sorted(src_path.glob("[0-9][0-9]_*.ipynb")):
        if nb_file.name not in seen:
            built.append(nb_file)

    # 3) Mirror all notebooks to Drive
    if mirror_to_drive and drive_target.parent.exists():
        for nb_file in built:
            shutil.copy2(nb_file, drive_target / nb_file.name)

    if not built:
        print(f"[Warning] No [0-9][0-9]_*.py or .ipynb files found in {src_path.resolve()}")

    return built

if __name__ == "__main__":
    outputs = build_all_notebooks(mirror_to_drive=True)
    print(f"Built {len(outputs)} notebooks:", [p.name for p in outputs])
