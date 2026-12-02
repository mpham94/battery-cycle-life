"""Early-cycle features for cycle-life prediction.

Main idea (Severson et al., Nature Energy 2019): compare the discharge curve
Q(V) of cycle 100 with cycle 10. Their difference, dQ(V) = Q100(V) - Q10(V),
changes shape long before capacity visibly fades, and its variance across
voltage is strongly correlated with how long the cell will last.

Three feature sets, mirroring the paper's three models:
  * "variance":  log10 var(dQ)
  * "discharge": dQ statistics + early discharge capacity
  * "full":      discharge set + capacity-fade slope, charge time,
                 temperature and internal resistance
Check the exact feature definitions against the paper's Table 1 and
Supplementary Information as part of Week 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

# Cycle index j = cycle number - 1 (see convert.py).
CYC_EARLY = 9   # cycle 10
CYC_LATE = 99   # cycle 100

FEATURE_SETS = {
    "variance": ["log_var_dQ"],
    "discharge": [
        "log_min_dQ", "log_var_dQ", "log_skew_dQ", "log_kurt_dQ",
        "QD_cycle2", "QDmax_minus_QD2",
    ],
    "full": [
        "log_min_dQ", "log_var_dQ", "log_skew_dQ", "log_kurt_dQ",
        "QD_cycle2", "QDmax_minus_QD2",
        "fade_slope_2_100", "fade_intercept_2_100",
        "fade_slope_91_100", "fade_intercept_91_100",
        "chargetime_avg_2_6", "T_integral_2_100", "Tmax_2_100", "Tmin_2_100",
        "IR_cycle2", "IR_min_2_100", "IR_diff_100_2",
    ],
}


def _log_abs(x: float) -> float:
    return float(np.log10(np.abs(x) + 1e-12))


def _linfit(y: np.ndarray, start: int, stop: int) -> tuple[float, float]:
    """Linear fit of y[start:stop] against cycle number; returns (slope, intercept)."""
    x = np.arange(start, stop) + 1
    slope, intercept = np.polyfit(x, y[start:stop], 1)
    return float(slope), float(intercept)


def cell_features(cell: dict) -> dict:
    q_late = cell["cycles"][CYC_LATE]["Qdlin"]
    q_early = cell["cycles"][CYC_EARLY]["Qdlin"]
    dq = q_late - q_early

    s = cell["summary"]
    qd, ir, ct = s["QD"], s["IR"], s["chargetime"]
    tavg, tmax, tmin = s["Tavg"], s["Tmax"], s["Tmin"]

    s21, i21 = _linfit(qd, 1, 100)
    s91, i91 = _linfit(qd, 90, 100)

    return {
        "log_min_dQ": _log_abs(dq.min()),
        "log_var_dQ": _log_abs(dq.var()),
        "log_skew_dQ": _log_abs(skew(dq)),
        "log_kurt_dQ": _log_abs(kurtosis(dq)),
        "QD_cycle2": float(qd[1]),
        "QDmax_minus_QD2": float(qd[1:100].max() - qd[1]),
        "fade_slope_2_100": s21,
        "fade_intercept_2_100": i21,
        "fade_slope_91_100": s91,
        "fade_intercept_91_100": i91,
        "chargetime_avg_2_6": float(ct[1:6].mean()),
        "T_integral_2_100": float(tavg[1:100].sum()),
        "Tmax_2_100": float(tmax[1:100].max()),
        "Tmin_2_100": float(tmin[1:100].min()),
        "IR_cycle2": float(ir[1]),
        "IR_min_2_100": float(ir[1:100][ir[1:100] > 0].min()) if np.any(ir[1:100] > 0) else 0.0,
        "IR_diff_100_2": float(ir[99] - ir[1]),
    }


def build_feature_table(cells: dict, splits: dict) -> pd.DataFrame:
    rows = []
    split_of = {k: name for name, keys in splits.items() for k in keys}
    for key, cell in cells.items():
        row = {"cell": key, "split": split_of.get(key, "unused"),
               "cycle_life": float(cell["cycle_life"]),
               "policy": cell.get("charge_policy", "")}
        row.update(cell_features(cell))
        rows.append(row)
    return pd.DataFrame(rows).set_index("cell")
