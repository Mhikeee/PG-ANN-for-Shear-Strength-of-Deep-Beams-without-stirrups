import json

import numpy as np
import pandas as pd
import pytest
from conftest import TOOL

SUMMARY = TOOL / "final_summary.json"


@pytest.fixture(scope="module")
def summary():
    return json.loads(SUMMARY.read_text(encoding="utf-8"))


def test_oob_quality(summary):
    assert summary["oob_r2"] > 0.80 and summary["n_survivors"] >= 25


def test_phi05_range(summary):
    assert summary["k"] == 27 and 0.55 <= summary["phi05"] <= 0.72
    oob = pd.read_csv(TOOL / "final_oob.csv")
    r = np.sort(oob.observed_Vu_kN / oob.oob_pred_kN)
    assert abs(r[26] - summary["phi05"]) < 1e-12


def test_reload_matches():
    from train_final import load_final, load_data
    X, y, ids, pre = load_data()
    saved = pd.read_csv(TOOL / "final_full_pred.csv")
    assert np.abs(load_final()(X) - saved.pred_kN.to_numpy()).max() < 1e-9


def test_monotone_sweeps():
    import physics as PH
    from train_final import load_final, load_data
    X, y, ids, pre = load_data()
    predict = load_final()
    bnd = PH.load_bounds()
    ok = np.ones(len(X), bool)
    for p, (grid, direction) in PH.SWEEPS.items():
        g = np.linspace(grid[0], grid[-1], 100)
        SX, _, _ = PH.SweepMaker(X, ids, pre, bnd, p).make(np.arange(len(X)), g)
        k, n, f = SX.shape
        sp = predict(SX.reshape(k * n, f)).reshape(k, n)
        ok &= ~((-direction * np.diff(sp, axis=1)) > PH.RISE_TOL_KN).any(axis=1)
    assert ok.mean() >= 0.95
