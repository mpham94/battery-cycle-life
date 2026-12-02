"""Load the processed batches, apply the authors' cleaning steps, and build splits.

Cleaning and splits reproduce the authors' "Load Data" notebook:
https://github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation
  * batch1: drop cells that never reached 80% capacity (b1c8, b1c10, b1c12, b1c13, b1c22)
  * batch2: cells b2c7, b2c8, b2c9, b2c15, b2c16 are continuations of b1c0-b1c4;
    their summary data and cycle life are appended to the batch1 cell
  * batch3: drop noisy channels (b3c37, b3c2, b3c23, b3c32, b3c42, b3c43)
  * train = odd indices of batch1+batch2, primary test = even indices (+ index 83),
    secondary test = all of batch3
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

B1_DROP = ["b1c8", "b1c10", "b1c12", "b1c13", "b1c22"]
B2_CARRY = ["b2c7", "b2c8", "b2c9", "b2c15", "b2c16"]
B1_TARGET = ["b1c0", "b1c1", "b1c2", "b1c3", "b1c4"]
B2_ADD_LEN = [662, 981, 1060, 208, 482]
B3_DROP = ["b3c37", "b3c2", "b3c23", "b3c32", "b3c42", "b3c43"]


def load_batches(processed_dir: Path) -> tuple[dict, dict, dict]:
    processed_dir = Path(processed_dir)
    out = []
    for name in ("batch1", "batch2", "batch3"):
        with open(processed_dir / f"{name}.pkl", "rb") as fp:
            out.append(pickle.load(fp))
    return tuple(out)


def clean_and_merge(batch1: dict, batch2: dict, batch3: dict):
    """Return (cells, splits). cells is an ordered dict; splits maps name -> list of keys."""
    b1, b2, b3 = dict(batch1), dict(batch2), dict(batch3)

    for k in B1_DROP:
        b1.pop(k, None)

    for b1k, b2k, add in zip(B1_TARGET, B2_CARRY, B2_ADD_LEN):
        cell, cont = b1[b1k], b2[b2k]
        cell["cycle_life"] = cell["cycle_life"] + add
        n_prev = len(cell["summary"]["cycle"])
        for field, arr in cell["summary"].items():
            extra = cont["summary"][field]
            if field == "cycle":
                extra = extra + n_prev
            cell["summary"][field] = np.hstack((arr, extra))
        b2.pop(b2k)

    for k in B3_DROP:
        b3.pop(k, None)

    n1, n2, n3 = len(b1), len(b2), len(b3)
    cells = {**b1, **b2, **b3}
    keys = list(cells.keys())
    n = n1 + n2 + n3

    test_idx = np.hstack((np.arange(0, n1 + n2, 2), 83))
    train_idx = np.arange(1, n1 + n2 - 1, 2)
    sec_idx = np.arange(n - n3, n)

    splits = {
        "train": [keys[i] for i in train_idx if i < n],
        "primary_test": [keys[i] for i in test_idx if i < n],
        "secondary_test": [keys[i] for i in sec_idx],
    }
    return cells, splits
