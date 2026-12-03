"""Extract discharge curves across each cell's whole life (Week 3 extension).

run_all.py keeps only the first 101 cycles. To ask *why* cells fail, we also
need curves near end of life. This script reads the raw .mat files again and
keeps Qdlin (discharge capacity on a fixed voltage grid) for cycle 10, every
50th cycle, and the last cycle before the cell reached 80% capacity.

Usage (from the repo root):
    python scripts/extract_late_curves.py            # all three batches
    python scripts/extract_late_curves.py batch2     # one batch
Output: data/processed/late_curves_<batch>.pkl
"""
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from batterylife.convert import RAW_FILES  # noqa: E402

RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"


def wanted_indices(n_cyc: int, cycle_life: float) -> list[int]:
    """Cycle numbers 10, 50, 100, 150, ... plus end of life, as 0-based indices."""
    eol = int(min(cycle_life, n_cyc)) - 1
    idx = {9} | {c - 1 for c in range(50, eol + 1, 50)} | {eol}
    return sorted(i for i in idx if 0 <= i < n_cyc)


def extract(fname: str, batch_name: str) -> None:
    prefix = "b" + batch_name[-1]
    out = {}
    with h5py.File(RAW / fname, "r") as f:
        b = f["batch"]
        v = np.hstack(f[b["Vdlin"][0, 0]][()]) if b["Vdlin"].dtype == object else np.ravel(b["Vdlin"][()])
        for i in range(b["summary"].shape[0]):
            life = float(np.ravel(f[b["cycle_life"][i, 0]][()])[0])
            cyc = f[b["cycles"][i, 0]]
            n_cyc = cyc["I"].shape[0]
            curves = {j + 1: np.hstack(f[cyc["Qdlin"][j, 0]][()]) for j in wanted_indices(n_cyc, life if np.isfinite(life) else n_cyc)}
            out[f"{prefix}c{i}"] = {"cycle_life": life, "n_cycles_recorded": n_cyc, "curves": curves}
    with open(PROC / f"late_curves_{batch_name}.pkl", "wb") as fp:
        pickle.dump({"V": v, "cells": out}, fp)
    print(f"{batch_name}: {len(out)} cells saved")


if __name__ == "__main__":
    only = sys.argv[1:] or None
    for fname, name in RAW_FILES.items():
        if only is None or name in only:
            extract(fname, name)
