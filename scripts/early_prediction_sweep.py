"""Week 2 extension: how early can we predict cycle life?

The paper compares the discharge curve at cycle 100 with cycle 10. Here we
replace cycle 100 with an earlier cycle N (20, 30, ..., 100) and only use data
from the first N cycles, then measure how the test error changes.

Usage (from the repo root, after run_all.py has created data/processed/):
    python scripts/early_prediction_sweep.py
Two views:
  1. The paper's fixed split (41 train / 43 primary test / 40 secondary test).
  2. 20 random 41-cell training splits (test = the other 83 cells), to check
     that the trend is not luck of one split.
Error is reported as MAPE (mean) and MdAPE (median absolute percent error).
The median is robust to a single cell whose prediction blows up, which
happens with very few cycles because dQ is then tiny and its log is extreme.

Outputs:
    results/early_prediction_sweep.csv          (fixed split)
    results/early_prediction_sweep_random.csv   (20 random splits)
    figures/early_prediction_sweep.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from batterylife import dataset, models  # noqa: E402

PROC, RES, FIGS = ROOT / "data" / "processed", ROOT / "results", ROOT / "figures"
CYC_EARLY = 9  # cycle 10 (index = cycle number - 1)
LATE_CYCLES = [20, 30, 40, 50, 60, 70, 80, 90, 100]
VARIANCE = ["log_var_dQ"]
DISCHARGE = ["log_min_dQ", "log_var_dQ", "log_skew_dQ", "log_kurt_dQ",
             "QD_cycle2", "QDmax_minus_QD2"]
SETUPS = [("variance", VARIANCE, "elastic_net"),
          ("discharge", DISCHARGE, "elastic_net"),
          ("discharge", DISCHARGE, "gradient_boosting")]


def _log_abs(x):
    return float(np.log10(np.abs(x) + 1e-12))


def features_up_to(cell, n_late):
    """Same features as features.py, but using only cycles 1..n_late."""
    dq = cell["cycles"][n_late - 1]["Qdlin"] - cell["cycles"][CYC_EARLY]["Qdlin"]
    qd = cell["summary"]["QD"]
    return {
        "log_min_dQ": _log_abs(dq.min()),
        "log_var_dQ": _log_abs(dq.var()),
        "log_skew_dQ": _log_abs(skew(dq)),
        "log_kurt_dQ": _log_abs(kurtosis(dq)),
        "QD_cycle2": float(qd[1]),
        "QDmax_minus_QD2": float(qd[1:n_late].max() - qd[1]),
    }


def table_for(cells, splits, n_late):
    split_of = {k: s for s, keys in splits.items() for k in keys}
    rows = []
    for key, cell in cells.items():
        row = {"cell": key, "split": split_of.get(key, "unused"),
               "cycle_life": float(cell["cycle_life"])}
        row.update(features_up_to(cell, n_late))
        rows.append(row)
    return pd.DataFrame(rows).set_index("cell")


N_REPEATS = int(__import__("os").environ.get("N_REPEATS", 20))


def mdape(y, yhat):
    return float(np.median(np.abs(yhat - y) / y) * 100)


def random_splits(tables, n_train=41):
    rng = np.random.default_rng(0)
    cells_all = tables[LATE_CYCLES[0]].index.values
    out = []
    for r in range(N_REPEATS):
        train_ids = rng.choice(cells_all, size=n_train, replace=False)
        is_train = np.isin(cells_all, train_ids)
        for n in LATE_CYCLES:
            df = tables[n]
            tr, te = df[is_train], df[~is_train]
            for fs, cols, m in SETUPS:
                model = models.make_model(m, seed=r)
                model.fit(tr[cols].values, np.log10(tr.cycle_life.values))
                pred = 10 ** model.predict(te[cols].values)
                out.append({"repeat": r, "cycles_used": n, "feature_set": fs, "model": m,
                            "MdAPE_pct": mdape(te.cycle_life.values, pred),
                            **models.metrics(te.cycle_life.values, pred)})
    return pd.DataFrame(out)


def main():
    cells, splits = dataset.clean_and_merge(*dataset.load_batches(PROC))
    tables = {n: table_for(cells, splits, n) for n in LATE_CYCLES}
    out = []
    for n in LATE_CYCLES:
        df = tables[n]
        train = df[df.split == "train"]
        y = np.log10(train.cycle_life.values)
        for fs, cols, m in SETUPS:
            model = models.make_model(m)
            model.fit(train[cols].values, y)
            for split in ("primary_test", "secondary_test"):
                part = df[df.split == split]
                pred = 10 ** model.predict(part[cols].values)
                r = models.metrics(part.cycle_life.values, pred)
                r["MdAPE_pct"] = mdape(part.cycle_life.values, pred)
                out.append({"cycles_used": n, "feature_set": fs, "model": m, "split": split, **r})
        print(f"done: first {n} cycles")
    res = pd.DataFrame(out)
    RES.mkdir(exist_ok=True); FIGS.mkdir(exist_ok=True)
    res.to_csv(RES / "early_prediction_sweep.csv", index=False)

    table = res.pivot_table(index="cycles_used", columns=["feature_set", "model", "split"],
                            values="MdAPE_pct")
    print("\nFixed split, median absolute percent error:\n")
    print(table.round(1).to_string())

    rnd = random_splits(tables)
    rnd.to_csv(RES / "early_prediction_sweep_random.csv", index=False)
    summ = rnd.groupby(["feature_set", "model", "cycles_used"]).MdAPE_pct.agg(["mean", "std"]).reset_index()
    print(f"\n{N_REPEATS} random splits, MdAPE mean (sd):\n")
    print(summ.pivot_table(index="cycles_used", columns=["feature_set", "model"],
                           values=["mean", "std"]).round(1).to_string())

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for fs, _, m in SETUPS:
        d = summ[(summ.feature_set == fs) & (summ.model == m)]
        lab = f"{m.replace('_', ' ')}, {fs} features"
        ax.plot(d.cycles_used, d["mean"], marker="o", label=lab)
        ax.fill_between(d.cycles_used, d["mean"] - d["std"], d["mean"] + d["std"], alpha=0.15)
    ax.set_xlabel("Cycles of data used (feature: Q_N(V) - Q_10(V))")
    ax.set_ylabel("Median absolute % error on test cells")
    ax.set_title(f"How early can cycle life be predicted?\n(mean \u00b1 1 sd over {N_REPEATS} random train/test splits)")
    ax.set_xticks(LATE_CYCLES)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "early_prediction_sweep.png", dpi=200)
    print(f"\nSaved results and {FIGS / 'early_prediction_sweep.png'}")


if __name__ == "__main__":
    main()
