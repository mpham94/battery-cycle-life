"""Smoke test for the Week 2 and Week 3 scripts on synthetic data.

Each script finds its data relative to its own folder, so the test builds a
throwaway copy of the repo layout in a temporary folder and runs the scripts
there. It checks that they run and write their outputs, not the numbers.
"""
import os
import runpy
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from batterylife import convert  # noqa: E402
from synthetic import make_fake_raw_dir  # noqa: E402

SCRIPTS = ["early_prediction_sweep.py", "extract_late_curves.py", "degradation_analysis.py"]


def test_extension_scripts(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copytree(ROOT / "src", repo / "src")
    for s in SCRIPTS:
        shutil.copy(ROOT / "scripts" / s, repo / "scripts" / s)
    make_fake_raw_dir(repo / "data" / "raw")
    convert.convert_all(repo / "data" / "raw", repo / "data" / "processed")

    monkeypatch.setenv("N_REPEATS", "2")
    monkeypatch.setattr(sys, "argv", ["script"])
    for s in SCRIPTS:
        runpy.run_path(str(repo / "scripts" / s), run_name="__main__")

    res, figs = repo / "results", repo / "figures"
    for f in ["early_prediction_sweep.csv", "early_prediction_sweep_random.csv",
              "degradation_per_cell.csv", "degradation_summary.txt"]:
        assert (res / f).stat().st_size > 0, f
    for f in ["early_prediction_sweep.png", "degradation_voltage_drop.png", "degradation_dqdv.png"]:
        assert (figs / f).stat().st_size > 0, f
