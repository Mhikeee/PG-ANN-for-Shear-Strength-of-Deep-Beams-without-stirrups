import json

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT, TOOL

DATA = ROOT / "Data" / "pak_target_shear_only.csv"


@pytest.fixture(scope="module")
def frame():
    return pd.read_csv(DATA)


@pytest.fixture(scope="module")
def base(frame):
    from ref_predict import user_from_row
    u = user_from_row(frame.iloc[0])
    u["fy_MPa"] = 420.0
    return u


def node(mode, rows):
    from verify import run_node
    return run_node(mode, rows)


def test_predictions_match_python(frame):
    from verify import main
    out = main()
    assert out.abs_diff_kN.max() < 0.01


def test_aci_match_csv():
    out = pd.read_csv(TOOL / "verification.csv")
    assert out.aci_sect_diff_kN.max() < 0.01 and out.aci_stm_diff_kN.max() < 0.01 and out.governs_match.all()


def test_sweeps_match_python(frame):
    import physics as PH
    from train_final import load_data, load_final
    X, y, ids, pre = load_data()
    predict, bnd = load_final(), PH.load_bounds()
    beams = np.arange(0, len(X), 27)[:20]
    py = {}
    for p, (grid, direction) in PH.SWEEPS.items():
        g = np.linspace(grid[0], grid[-1], 100)
        SX, _, _ = PH.SweepMaker(X, ids, pre, bnd, p).make(beams, g)
        k, n, f = SX.shape
        sp = predict(SX.reshape(k * n, f)).reshape(k, n)
        py[p] = ~((-direction * np.diff(sp, axis=1)) > PH.RISE_TOL_KN).any(axis=1)
    js = node("sweep_raw", frame.iloc[beams].to_dict("records"))
    for p in py:
        assert [r[p] for r in js] == list(py[p]), p


def test_invalid_inputs(base):
    bad = [dict(base, d_mm=0), dict(base, fc_MPa=-5), dict(base, bw_mm="")]
    res = node("evaluate", bad)
    assert "d_mm" in res[0]["errors"] and "fc_MPa" in res[1]["errors"] and "bw_mm" in res[2]["errors"]
    assert all("Vpred" not in r for r in res)
    assert "NaN" not in json.dumps(res) and "null" not in json.dumps(res)


def test_range_flags(base):
    d600 = dict(base, d_mm=600, h_mm=700, a_mm=900)
    ad26 = dict(base, a_mm=2.6 * base["d_mm"])
    fc120 = dict(base, fc_MPa=120)
    r = node("evaluate", [d600, ad26, fc120])
    assert any(f["level"] == "red" and "size" in f["text"] for f in r[0]["flags"])
    assert any(f["level"] == "red" and "outside the deep-beam scope" in f["text"] for f in r[1]["flags"])
    assert any(f["level"] == "amber" and f["field"] == "fc_MPa" for f in r[2]["flags"])


def test_fy_default(base):
    r = node("evaluate", [dict(base, fy_MPa="")])[0]
    assert any("fy 483 MPa" in a for a in r["assumed"])


def test_bound_warning(base):
    r = node("evaluate", [dict(base, rho_w_percent=0.2, fy_MPa=267)])[0]
    assert r["Vpred"] > r["Vupper"] and r["boundStatus"] == "above"


def test_validation_relations(base):
    r = node("evaluate", [dict(base, d_mm=base["h_mm"] + 10), dict(base, bw_mm=base["b_mm"] + 10), dict(base, load_type="X")])
    assert "d_mm" in r[0]["errors"] and "bw_mm" in r[1]["errors"] and "load_type" in r[2]["errors"]
