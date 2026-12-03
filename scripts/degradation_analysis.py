"""Week 3 extension: why do some cells fail early?

Severson et al. (2019) proposed that the early change in the discharge curve,
ΔQ(V) = Q100(V) - Q10(V), comes from a loss of negative-electrode active
material that lowers the discharge voltage *without* reducing capacity at
first, and that this later triggers lithium plating and a sudden drop in
capacity (the "knee"). This script tests the parts of that story the public
data can test:

  1. Over cycles 10 -> 100, how much does each cell lose in capacity, and how
     much does its discharge voltage drop?
  2. Is the voltage drop caused by rising internal resistance? The dataset
     measures resistance (IR) every cycle, so the ohmic part of the drop is
     I x ΔR, with I = 4.4 A (4C discharge of a 1.1 Ah cell).
  3. Does the non-resistive part predict cycle life and the knee?
  4. At end of life, how much of the lost capacity is only "hidden" by higher
     resistance (it would come back at a lower current) and how much is truly
     gone?

Limitation: every cycle is discharged at 4C, which blurs the electrode
features that slow diagnostic cycles use to separate lithium loss from
active-material loss (Dubarry et al.). So this analysis separates
resistance (kinetic) effects from capacity (thermodynamic) effects, but cannot
split the capacity effects further.

Usage (from the repo root, after run_all.py and extract_late_curves.py):
    python scripts/degradation_analysis.py
Outputs:
    results/degradation_per_cell.csv
    results/degradation_summary.txt
    figures/degradation_voltage_drop.png
    figures/degradation_dqdv.png
"""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from batterylife import dataset  # noqa: E402

PROC, RES, FIGS = ROOT / "data" / "processed", ROOT / "results", ROOT / "figures"
I_DISCHARGE = 4.4          # A, 4C discharge of a 1.1 Ah A123 cell
Q_WINDOW = (0.2, 0.7)      # Ah, mid-discharge window used to measure the voltage drop
CARRY = {"b1c0", "b1c1", "b1c2", "b1c3", "b1c4"}  # cells continued in batch 2: late curves split across files

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def v_at(q, V, qq):
    """Voltage at discharged capacity qq, from a Q(V) curve on a decreasing V grid."""
    return np.interp(qq, np.maximum.accumulate(q), V)


def knee_cycle(qd):
    """Cycle where a two-line fit to capacity vs cycle changes slope (the 'knee')."""
    qd = np.asarray(qd, float)
    x = np.arange(1, len(qd) + 1)
    ok = np.isfinite(qd) & (qd > 0.5)
    x, y = x[ok], qd[ok]
    best_err, best_x = np.inf, None
    for b in range(int(0.2 * len(x)), int(0.97 * len(x)), 5):
        err = 0.0
        for xs, ys in ((x[:b], y[:b]), (x[b:], y[b:])):
            p = np.polyfit(xs, ys, 1)
            err += np.sum((np.polyval(p, xs) - ys) ** 2)
        if err < best_err:
            best_err, best_x = err, x[b]
    return best_x


def main():
    cells, splits = dataset.clean_and_merge(*dataset.load_batches(PROC))
    split_of = {k: s for s, ks in splits.items() for k in ks}
    late, V = {}, None
    for b in ("batch1", "batch2", "batch3"):
        d = pickle.load(open(PROC / f"late_curves_{b}.pkl", "rb"))
        V = d["V"]
        late.update(d["cells"])

    qq = np.linspace(*Q_WINDOW, 50)
    rows = []
    for k, c in cells.items():
        q10, q100 = c["cycles"][9]["Qdlin"], c["cycles"][99]["Qdlin"]
        ir = c["summary"]["IR"]
        row = {
            "cell": k, "split": split_of.get(k, ""), "cycle_life": c["cycle_life"],
            "dV_mid_mV": 1000 * np.mean(v_at(q100, V, qq) - v_at(q10, V, qq)),
            "dV_ohmic_mV": -1000 * I_DISCHARGE * (ir[99] - ir[9]),
            "dQ_10_100_mAh": 1000 * (q100[-1] - q10[-1]),
            "log10_var_dQ": np.log10(np.var(q100 - q10)),
            "knee_cycle": knee_cycle(c["summary"]["QD"][: int(c["cycle_life"])]),
        }
        row["dV_nonohmic_mV"] = row["dV_mid_mV"] - row["dV_ohmic_mV"]
        if k not in CARRY:
            lc = late[k]
            eol = max(lc["curves"])
            q_eol = lc["curves"][eol]
            dR = ir[eol - 1] - ir[9]
            # shift the end-of-life curve up by the resistance-driven drop and see how much capacity returns
            qm = np.maximum.accumulate(q_eol)
            v_corr = V + I_DISCHARGE * dR
            # the shifted curve ends above 2.0 V; extend it with its own final slope dQ/dV
            slope = (qm[-1] - qm[-20]) / (V[-20] - V[-1])
            q_back = qm[-1] + slope * (v_corr[-1] - 2.0)
            row["Q_lost_eol_mAh"] = 1000 * (q10[-1] - q_eol[-1])
            row["Q_recoverable_by_R_mAh"] = 1000 * (q_back - q_eol[-1])
        rows.append(row)
    df = pd.DataFrame(rows).set_index("cell")
    RES.mkdir(exist_ok=True); FIGS.mkdir(exist_ok=True)
    df.round(4).to_csv(RES / "degradation_per_cell.csv")

    rho = lambda a, b: spearmanr(df[a], df[b], nan_policy="omit")[0]
    frac_ohmic = (df.dV_ohmic_mV / df.dV_mid_mV).median()
    eol = df.dropna(subset=["Q_lost_eol_mAh"])
    lines = [
        f"Cells: {len(df)} (end-of-life analysis: {len(eol)})",
        f"Cycles 10->100, median capacity change: {df.dQ_10_100_mAh.median():.1f} mAh "
        f"({100 * df.dQ_10_100_mAh.median() / 1060:.1f}% of ~1.06 Ah)",
        f"Cycles 10->100, median mid-discharge voltage drop: {df.dV_mid_mV.median():.1f} mV",
        f"Share of that drop explained by measured resistance rise (median): {100 * frac_ohmic:.0f}%",
        f"Spearman rho with cycle life: voltage drop {rho('dV_mid_mV', 'cycle_life'):.2f}, "
        f"non-ohmic part {rho('dV_nonohmic_mV', 'cycle_life'):.2f}, "
        f"ohmic part {rho('dV_ohmic_mV', 'cycle_life'):.2f}, "
        f"capacity change {rho('dQ_10_100_mAh', 'cycle_life'):.2f}",
        f"Spearman rho, non-ohmic voltage drop vs knee cycle: {rho('dV_nonohmic_mV', 'knee_cycle'):.2f}",
        f"Knee position, median: {100 * (df.knee_cycle / df.cycle_life).median():.0f}% of cycle life",
        f"End of life, median capacity lost since cycle 10: {eol.Q_lost_eol_mAh.median():.0f} mAh; "
        f"recoverable by removing the resistance rise: {eol.Q_recoverable_by_R_mAh.median():.1f} mAh "
        f"({100 * (eol.Q_recoverable_by_R_mAh / eol.Q_lost_eol_mAh).median():.1f}%)",
    ]
    (RES / "degradation_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- Figure 1: what the early voltage drop is, and what it predicts
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    drop = -df.dV_nonohmic_mV
    a.scatter(drop, df.cycle_life, s=14, color="#1f5fa8", alpha=0.8, lw=0,
              label="non-resistive drop")
    ohm = -df.dV_ohmic_mV
    n_floor = int((ohm <= 0.05).sum())
    a.scatter(ohm.clip(lower=0.05), df.cycle_life, s=12, facecolors="none", edgecolors="#9a9a9a", lw=0.7,
              label=f"drop from measured resistance rise\n(left column: no rise, n = {n_floor})")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("Discharge-voltage drop, cycle 10 to 100 (mV)")
    a.set_ylabel("Cycle life (cycles)")
    a.set_title("Voltage drop, not resistance, tracks lifetime")
    a.legend(loc="lower left", bbox_to_anchor=(0.1, 0.0), fontsize=7, handletextpad=0.3)
    a.text(0.98, 0.97, f"n = {len(df)} cells\nnon-resistive ρ = {rho('dV_nonohmic_mV', 'cycle_life'):.2f}\n"
           f"resistance ρ = {rho('dV_ohmic_mV', 'cycle_life'):.2f}", transform=a.transAxes,
           ha="right", va="top", fontsize=7)
    b.scatter(drop, df.knee_cycle, s=14, color="#1f5fa8", alpha=0.8, lw=0)
    b.set_xscale("log"); b.set_yscale("log")
    b.set_xlabel("Non-resistive voltage drop, cycle 10 to 100 (mV)")
    b.set_ylabel("Knee: cycle where capacity loss speeds up")
    b.set_title("Same early drop predicts the knee")
    b.text(0.98, 0.97, f"ρ = {rho('dV_nonohmic_mV', 'knee_cycle'):.2f}", transform=b.transAxes,
           ha="right", va="top", fontsize=7)
    for ax in (a, b):
        ax.margins(0.05)
    for ax, letter in zip((a, b), "ab"):
        ax.text(-0.2, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "degradation_voltage_drop.png")
    plt.close(fig)

    # ---- Figure 2: dQ/dV of a short- and a long-lived cell through life
    eligible = df.drop(index=[c for c in CARRY if c in df.index])
    short, long_ = eligible.cycle_life.idxmin(), eligible.cycle_life.idxmax()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    cmap = plt.get_cmap("viridis")
    for ax, k in zip(axes, (short, long_)):
        lc = late[k]; life = lc["cycle_life"]
        cys = sorted(lc["curves"])
        pick = sorted(set([cys[0]] + list(np.array(cys)[np.linspace(0, len(cys) - 1, 6).astype(int)])))
        for cy in pick:
            dqdv = -np.gradient(savgol_filter(lc["curves"][cy], 31, 3), V)
            ax.plot(V, dqdv, color=cmap(min(cy / life, 1)), lw=1.1)
        ax.set_xlim(2.7, 3.35)
        ax.set_xlabel("Voltage (V)")
        ax.set_title(f"Cell {k}: {int(life)}-cycle life")
    axes[0].set_ylabel("dQ/dV (Ah/V), 4C discharge")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 100))
    cb = fig.colorbar(sm, ax=axes, fraction=0.03, pad=0.02)
    cb.set_label("Fraction of cycle life (%)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(FIGS / "degradation_dqdv.png")
    plt.close(fig)
    print(f"Saved figures to {FIGS}")


if __name__ == "__main__":
    main()
