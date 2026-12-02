"""End-to-end test on synthetic data: convert -> clean -> features -> models -> plots."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from batterylife import convert, dataset, features, models, plots  # noqa: E402
from synthetic import make_fake_raw_dir  # noqa: E402


def test_pipeline(tmp_path):
    raw, proc, figs = tmp_path / "raw", tmp_path / "processed", tmp_path / "figs"
    figs.mkdir()
    make_fake_raw_dir(raw)
    convert.convert_all(raw, proc)

    cells, splits = dataset.clean_and_merge(*dataset.load_batches(proc))
    # Same counts as the paper: 124 cells = 41 train + 43 primary test + 40 secondary test
    assert len(cells) == 124
    assert (len(splits["train"]), len(splits["primary_test"]), len(splits["secondary_test"])) == (41, 43, 40)
    assert not set(splits["train"]) & set(splits["primary_test"])

    df = features.build_feature_table(cells, splits)
    assert np.isfinite(df[features.FEATURE_SETS["full"]].values).all()

    results, preds = models.run_experiments(df)
    assert {"RMSE_cycles", "MAPE_pct"} <= set(results.columns)
    # On synthetic data built so variance tracks life, the variance model must beat a naive mean.
    v = results[(results.feature_set == "variance") & (results.split == "primary_test")].iloc[0]
    assert v.MAPE_pct < 30

    plots.plot_capacity_fade(cells, figs / "a.png")
    plots.plot_delta_q(cells, figs / "b.png")
    plots.plot_variance_feature(df, figs / "c.png")
    plots.plot_parity(preds, "variance", "elastic_net", figs / "d.png")
    assert len(list(figs.glob("*.png"))) == 4
