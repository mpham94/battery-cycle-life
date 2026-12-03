"""Synthetic data that mimics the structure of the real .mat files.

Used ONLY to test that the pipeline runs end to end. These numbers are fake;
never report results computed from them.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

V = np.linspace(3.6, 2.0, 1000)
SIZES = {"batch1": 46, "batch2": 48, "batch3": 46}  # same cell counts as the real batches
FILES = {
    "batch1": "2017-05-12_batchdata_updated_struct_errorcorrect.mat",
    "batch2": "2017-06-30_batchdata_updated_struct_errorcorrect.mat",
    "batch3": "2018-04-12_batchdata_updated_struct_errorcorrect.mat",
}


def _ref(f, data, name_iter):
    ds = f.create_dataset(f"#refs#/{next(name_iter)}", data=data)
    return ds.ref


def write_fake_mat(path: Path, n_cells: int, rng: np.random.Generator, n_cycles_curves: int = 101):
    names = (f"r{i}" for i in range(10**9))
    with h5py.File(path, "w") as f:
        ref_dt = h5py.special_dtype(ref=h5py.Reference)
        batch = f.create_group("batch")
        batch.create_dataset("Vdlin", data=V[None, :])
        cl = batch.create_dataset("cycle_life", (n_cells, 1), dtype=ref_dt)
        pol = batch.create_dataset("policy_readable", (n_cells, 1), dtype=ref_dt)
        summ = batch.create_dataset("summary", (n_cells, 1), dtype=ref_dt)
        cyc = batch.create_dataset("cycles", (n_cells, 1), dtype=ref_dt)
        bump = np.exp(-((V - 3.1) / 0.08) ** 2)
        base_q = 1.07 * (1 - (V - 2.0) / 1.6) ** 0.5
        for i in range(n_cells):
            life = float(rng.uniform(150, 2300))
            n = int(life) + 1
            cl[i, 0] = _ref(f, np.array([[life]]), names)
            pol[i, 0] = _ref(f, np.frombuffer("5.4C(40%)-3.6C".encode("utf-16-le"), dtype=np.uint16)[None, :], names)
            g = f.create_group(f"summ{i}")
            cycles = np.arange(1, n + 1)
            qd = 1.07 - 0.19 * (cycles / life) ** 3 + rng.normal(0, 1e-4, n)
            fields = {
                "IR": 0.016 + 1e-6 * cycles, "QCharge": qd + 0.001, "QDischarge": qd,
                "Tavg": 31 + rng.normal(0, 0.2, n), "Tmin": 29 + rng.normal(0, 0.2, n),
                "Tmax": 35 + rng.normal(0, 0.2, n), "chargetime": 10 + rng.normal(0, 0.1, n),
                "cycle": cycles.astype(float),
            }
            for k, arr in fields.items():
                g.create_dataset(k, data=arr[None, :])
            summ[i, 0] = g.ref
            cg = f.create_group(f"cyc{i}")
            refs = {k: cg.create_dataset(k, (n_cycles_curves, 1), dtype=ref_dt) for k in ("I", "Qdlin", "Tdlin")}
            amp = (300 / life) * 0.02 * rng.lognormal(0, 0.15)
            for j in range(n_cycles_curves):
                frac = max(j - 9, 0) / 90
                q = base_q - amp * frac * bump + rng.normal(0, 2e-5, V.size)
                refs["Qdlin"][j, 0] = _ref(f, q[None, :], names)
                refs["Tdlin"][j, 0] = _ref(f, (31 + 0 * V)[None, :], names)
                refs["I"][j, 0] = _ref(f, np.zeros((1, 10)), names)
            cyc[i, 0] = cg.ref


def make_fake_raw_dir(raw_dir: Path, seed: int = 0):
    rng = np.random.default_rng(seed)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for batch, n in SIZES.items():
        write_fake_mat(raw_dir / FILES[batch], n, rng)
