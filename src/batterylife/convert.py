"""Convert the Severson et al. (2019) MATLAB .mat files into small pickle files.

The raw .mat files from https://data.matr.io/1/ are large (several GB each)
because they hold every data point of every cycle. For early-cycle lifetime
prediction we only need:
  * per-cell descriptors (cycle life, charging policy)
  * per-cycle summary data (capacity, resistance, temperature, charge time)
  * the interpolated discharge curves (Qdlin, Tdlin) of the first cycles

This module keeps only those, which makes the processed files small enough to
load in seconds. The field names follow the authors' own BuildPkl notebooks:
https://github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation
"""
from __future__ import annotations

import pickle
from pathlib import Path

import h5py
import numpy as np

# Raw file name -> short batch name used everywhere else in this project.
RAW_FILES = {
    "2017-05-12_batchdata_updated_struct_errorcorrect.mat": "batch1",
    "2017-06-30_batchdata_updated_struct_errorcorrect.mat": "batch2",
    "2018-04-12_batchdata_updated_struct_errorcorrect.mat": "batch3",
}

SUMMARY_FIELDS = {
    "IR": "IR",
    "QC": "QCharge",
    "QD": "QDischarge",
    "Tavg": "Tavg",
    "Tmin": "Tmin",
    "Tmax": "Tmax",
    "chargetime": "chargetime",
    "cycle": "cycle",
}

# Keep cycle-level curves for cycle indices 0..N_KEEP_CYCLES-1.
# Index j corresponds to MATLAB cycles(j+1); cycle 100 is index 99.
N_KEEP_CYCLES = 101


def _read(f: h5py.File, ref) -> np.ndarray:
    """Dereference an HDF5 object reference and return a flat array."""
    return np.hstack(f[ref][()])


def convert_batch(mat_path: Path, prefix: str, n_keep: int = N_KEEP_CYCLES) -> dict:
    """Read one batch .mat file and return {cell_key: cell_dict}."""
    cells = {}
    with h5py.File(mat_path, "r") as f:
        batch = f["batch"]
        n_cells = batch["summary"].shape[0]
        for i in range(n_cells):
            cycle_life = float(np.ravel(f[batch["cycle_life"][i, 0]][()])[0])
            policy = f[batch["policy_readable"][i, 0]][()].tobytes()[::2].decode()

            summ_grp = f[batch["summary"][i, 0]]
            summary = {
                short: np.hstack(summ_grp[long][0, :].tolist())
                for short, long in SUMMARY_FIELDS.items()
            }

            cyc_grp = f[batch["cycles"][i, 0]]
            n_cyc = min(cyc_grp["I"].shape[0], n_keep)
            cycles = {}
            for j in range(n_cyc):
                cycles[j] = {
                    "Qdlin": _read(f, cyc_grp["Qdlin"][j, 0]),
                    "Tdlin": _read(f, cyc_grp["Tdlin"][j, 0]),
                }

            cells[f"{prefix}c{i}"] = {
                "cycle_life": cycle_life,
                "charge_policy": policy,
                "summary": summary,
                "cycles": cycles,
            }
    return cells


def convert_all(raw_dir: Path, out_dir: Path) -> None:
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, batch_name in RAW_FILES.items():
        src = raw_dir / fname
        if not src.exists():
            print(f"Missing {src} - download it from https://data.matr.io/1/")
            continue
        prefix = "b" + batch_name[-1]
        print(f"Converting {fname} ...")
        cells = convert_batch(src, prefix)
        with open(out_dir / f"{batch_name}.pkl", "wb") as fp:
            pickle.dump(cells, fp)
        print(f"  saved {len(cells)} cells to {out_dir / (batch_name + '.pkl')}")
