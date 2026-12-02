"""Figures for the README and your statement of purpose / interviews."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .features import CYC_EARLY, CYC_LATE

# Voltage grid of Qdlin: 1000 evenly spaced points. Confirm the exact range
# (about 3.6 V down to 2.0 V) in the paper's Methods during Week 1.
V_GRID = np.linspace(3.6, 2.0, 1000)


def _life_colors(lives: np.ndarray):
    norm = matplotlib.colors.LogNorm(vmin=lives.min(), vmax=lives.max())
    return matplotlib.cm.viridis(norm(lives)), norm


def plot_capacity_fade(cells: dict, out: Path):
    lives = np.array([c["cycle_life"] for c in cells.values()])
    colors, norm = _life_colors(lives)
    fig, ax = plt.subplots(figsize=(6, 4))
    for c, col in zip(cells.values(), colors):
        qd = c["summary"]["QD"]
        ax.plot(np.arange(1, len(qd) + 1), qd, color=col, lw=0.6)
    ax.set(xlabel="Cycle number", ylabel="Discharge capacity (Ah)", ylim=(0.85, 1.12),
           title="Capacity fade of every cell")
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax, label="Cycle life")
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def plot_delta_q(cells: dict, out: Path):
    lives = np.array([c["cycle_life"] for c in cells.values()])
    colors, norm = _life_colors(lives)
    fig, ax = plt.subplots(figsize=(6, 4))
    for c, col in zip(cells.values(), colors):
        dq = c["cycles"][CYC_LATE]["Qdlin"] - c["cycles"][CYC_EARLY]["Qdlin"]
        ax.plot(dq, V_GRID[: len(dq)], color=col, lw=0.6)
    ax.set(xlabel="Q100 - Q10 (Ah)", ylabel="Voltage (V)",
           title="Change in discharge curve, cycle 10 to 100")
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax, label="Cycle life")
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def plot_variance_feature(df: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(5, 4))
    for split, mk in (("train", "o"), ("primary_test", "s"), ("secondary_test", "^")):
        part = df[df["split"] == split]
        ax.scatter(part["log_var_dQ"], part["cycle_life"], marker=mk, s=18, label=split)
    ax.set_yscale("log")
    ax.set(xlabel="log10 var(Q100 - Q10)", ylabel="Cycle life",
           title="One early-cycle feature predicts lifetime")
    ax.legend(); fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def plot_parity(preds: pd.DataFrame, feature_set: str, model: str, out: Path):
    sub = preds[(preds.feature_set == feature_set) & (preds.model == model)]
    fig, ax = plt.subplots(figsize=(5, 5))
    for split, mk in (("train", "o"), ("primary_test", "s"), ("secondary_test", "^")):
        p = sub[sub.split == split]
        ax.scatter(p.observed, p.predicted, marker=mk, s=18, label=split)
    lim = [0, max(sub.observed.max(), sub.predicted.max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set(xlim=lim, ylim=lim, xlabel="Observed cycle life", ylabel="Predicted cycle life",
           title=f"{model}, {feature_set} features")
    ax.legend(); fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)
