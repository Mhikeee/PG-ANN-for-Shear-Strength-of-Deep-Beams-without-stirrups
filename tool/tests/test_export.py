import json

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT, TOOL

DATA = ROOT / "Data" / "pak_target_shear_only.csv"
MODEL = TOOL / "model.json"


@pytest.fixture(scope="module")
def model():
    from ref_predict import load_model
    return load_model(MODEL)


@pytest.fixture(scope="module")
def frame():
    return pd.read_csv(DATA)


def test_json_matches_npz(model, frame):
    from ref_predict import predict_raw
    from train_final import load_data, load_final
    X, y, ids, pre = load_data()
    ref = predict_raw(model, frame.to_dict("records"))
    assert np.abs(ref - load_final()(X)).max() < 1e-9


def test_derived_M_cost(model, frame):
    from ref_predict import predict_raw, predict_user, user_from_row
    y = frame.Vu_kN.to_numpy()
    db = predict_raw(model, frame.to_dict("records"))
    derived = np.array([predict_user(model, user_from_row(r)) for _, r in frame.iterrows()])
    rmse = lambda p: float(np.sqrt(np.mean((y - p) ** 2)))
    change = rmse(derived) - rmse(db)
    (TOOL / "derived_M_cost.json").write_text(json.dumps(
        {"rmse_db_kN": rmse(db), "rmse_derived_kN": rmse(derived), "rmse_change_kN": change,
         "max_abs_pred_diff_kN": float(np.abs(derived - db).max())}, indent=2), encoding="utf-8")
    assert abs(change) < 3.0


def test_json_size():
    assert MODEL.stat().st_size < 10_000_000


def test_examples(model):
    ex = model["examples"]
    assert len(ex) == 8
    assert sorted(e["load_type"] for e in ex[:6]) == ["P", "P", "U1", "U1", "U2", "U2"]
    assert any(e["d_mm"] > 400 for e in ex) and any(e.get("tag") == "tie-governed" for e in ex)
