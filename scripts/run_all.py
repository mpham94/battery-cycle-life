"""Run the whole project: convert raw data (if needed), build features, train models, save results.

Usage (from the repo root):
    python scripts/run_all.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from batterylife import convert, dataset, features, models, plots  # noqa: E402

RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
FIGS, RES = ROOT / "figures", ROOT / "results"


def main():
    if not all((PROC / f"batch{i}.pkl").exists() for i in (1, 2, 3)):
        convert.convert_all(RAW, PROC)

    cells, splits = dataset.clean_and_merge(*dataset.load_batches(PROC))
    print({k: len(v) for k, v in splits.items()}, "cells per split")

    df = features.build_feature_table(cells, splits)
    RES.mkdir(exist_ok=True); FIGS.mkdir(exist_ok=True)
    df.to_csv(RES / "features.csv")

    results, preds = models.run_experiments(df)
    results.to_csv(RES / "metrics.csv", index=False)
    preds.to_csv(RES / "predictions.csv", index=False)

    table = results.pivot_table(index=["feature_set", "model"], columns="split", values="MAPE_pct")
    print("\nMean absolute percent error (lower is better):\n")
    print(table.round(1).to_string())

    plots.plot_capacity_fade(cells, FIGS / "capacity_fade.png")
    plots.plot_delta_q(cells, FIGS / "delta_q.png")
    plots.plot_variance_feature(df, FIGS / "variance_feature.png")
    best = results[results.split == "primary_test"].sort_values("MAPE_pct").iloc[0]
    plots.plot_parity(preds, best.feature_set, best.model, FIGS / "parity_best.png")
    print(f"\nBest on primary test: {best.model} + {best.feature_set} features "
          f"({best.MAPE_pct:.1f}% error). Figures saved to {FIGS}.")


if __name__ == "__main__":
    main()
