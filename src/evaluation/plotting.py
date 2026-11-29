from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as tri
import numpy as np
import pandas as pd


def plot_exploitability_curves(df: pd.DataFrame, save_path: str | Path) -> None:
    """Figure 1: Convergence & per-population exploitability over outer iterations."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    sub = df.dropna(subset=["total_exploitability"])
    ax.plot(sub["outer_iter"], sub["total_exploitability"], label="Total $\\mathcal{E}(\\hat{\\pi})$", lw=2.2, color="#1b4332")
    for p, col in [("mm", "#2a9d8f"), ("ex", "#e76f51"), ("dt", "#264653")]:
        col_name = f"expl_{p}"
        if col_name in sub.columns:
            ax.plot(sub["outer_iter"], sub[col_name], ls="--", alpha=0.85, label=f"{p.upper()} $\\mathcal{{E}}^{{{p}}}$", color=col)
    ax.axhline(0.02, color="gray", ls=":", lw=1.2, label="2% Tolerance")
    ax.set_yscale("log")
    ax.set_xlabel("Outer OMD Iteration")
    ax.set_ylabel("Normalized Exploitability")
    ax.set_title("Common-Noise MP-DeepOMD Convergence")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_ternary_phase_diagram(df: pd.DataFrame, metric_col: str, title: str, save_path: str | Path) -> None:
    """Figure 2: Ternary simplex phase diagram over (p_MM, p_EX, p_DT)."""
    p_mm = df["p_mm"].to_numpy()
    p_ex = df["p_ex"].to_numpy()
    p_dt = df["p_dt"].to_numpy()
    vals = df[metric_col].to_numpy()

    # Map barycentric coordinates (p_MM, p_EX, p_DT) -> 2D equilateral triangle
    x = 0.5 * (2.0 * p_dt + p_ex)
    y = (np.sqrt(3.0) / 2.0) * p_ex

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    triang = tri.Triangulation(x, y)
    cnt = ax.tricontourf(triang, vals, levels=20, cmap="magma_r")
    ax.scatter(x, y, c="white", s=14, edgecolor="black", lw=0.5, alpha=0.75)

    # Triangle border and vertex labels
    ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], color="black", lw=1.4)
    ax.text(-0.04, -0.05, "100% MM", fontweight="bold")
    ax.text(0.92, -0.05, "100% DT", fontweight="bold")
    ax.text(0.42, np.sqrt(3) / 2 + 0.03, "100% EX", fontweight="bold")

    cbar = fig.colorbar(cnt, ax=ax, shrink=0.8)
    cbar.set_label(metric_col.replace("_", " ").title())
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_poa_crowding(df: pd.DataFrame, save_path: str | Path) -> None:
    """Figure 3: Price of Anarchy as Institutional Execution share p_EX scales."""
    sub = df.sort_values("p_ex")
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.plot(sub["p_ex"], sub["price_of_anarchy"], marker="o", lw=2.0, color="#c1121f")
    ax.set_xlabel("Institutional Execution Share ($p_{\\mathrm{EX}}$)")
    ax.set_ylabel("Price of Anarchy (PoA)")
    ax.set_title("Execution Crowding Drives Strategic Deadweight Loss")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_finite_n_transfer(df: pd.DataFrame, save_path: str | Path) -> None:
    """Figure 4: Log-log finite-N transfer exploitability vs O(1/sqrt(N)) slope."""
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    N = df["N"].to_numpy(dtype=float)
    err = df["finite_n_exploitability"].to_numpy(dtype=float)
    ax.loglog(N, err, marker="s", lw=2.0, label="Empirical LOB Transfer Error", color="#003049")

    ref = err[0] * np.sqrt(N[0] / N)
    ax.loglog(N, ref, ls="--", color="gray", label="$\\mathcal{O}(1/\\sqrt{N})$ Reference")
    ax.set_xlabel("Number of Discrete LOB Agents ($N$)")
    ax.set_ylabel("Finite-$N$ Exploitability Gap")
    ax.set_title("Propagation-of-Chaos Validation in Discrete LOB")
    ax.legend(frameon=False)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)