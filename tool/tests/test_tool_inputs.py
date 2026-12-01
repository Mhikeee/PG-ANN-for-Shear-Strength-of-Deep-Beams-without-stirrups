import numpy as np
import pandas as pd
from conftest import ROOT
from tool_inputs import derive_features, M_COEF, INPUT_RANGES, USER_FIELDS

DATA = pd.read_csv(ROOT / "Data" / "pak_target_shear_only.csv")


def user_row(r):
    return {"bw_mm": r.bw_mm, "b_mm": r.b_mm, "h_mm": r.h_mm, "d_mm": r.d_mm, "a_mm": r.a_MV_mm,
            "a_STM_mm": r.a_STM_mm, "bearing_mm": r.bearing_mm, "rho_w_percent": r.rho_w_percent,
            "fc_MPa": r.fc_MPa, "aggregate_mm": r.aggregate_mm, "fy_MPa": r.fy_MPa,
            "load_type": r.load_type, "bar_cutoff_encoded": int(r.bar_cutoff_encoded)}


def test_derived_matches_database():
    for r in DATA.itertuples():
        f = derive_features(user_row(r))
        assert abs(f["a_over_d_reported"] - r.a_over_d_reported) <= 0.012  # reported a/d is rounded to 2 dp (max diff 0.0112)
        assert abs(f["As_mm2"] - r.As_mm2) < 1e-6
        assert f["a_STM_mm"] == r.a_STM_mm and f["a_MV_mm"] == r.a_MV_mm


def test_m_coef_by_load_type():
    assert abs(M_COEF["P"] - 50.0) < 0.5 and 65 < M_COEF["U1"] < 76 and 58 < M_COEF["U2"] < 70
    u = user_row(DATA[DATA.load_type == "U1"].iloc[0])
    f = derive_features(u)
    assert abs(f["M_over_rhoVd"] - M_COEF["U1"] * f["a_over_d_reported"] / u["rho_w_percent"]) < 1e-9


def test_fy_default():
    u = user_row(DATA.iloc[0]); u["fy_MPa"] = None
    assert derive_features(u)["fy_MPa"] == 483.0


def test_a_stm_defaults_to_a():
    u = user_row(DATA.iloc[0]); u.pop("a_STM_mm")
    assert derive_features(u)["a_STM_mm"] == u["a_mm"]


def test_ranges_cover_data():
    for k, (lo, hi) in INPUT_RANGES.items():
        assert lo <= hi and k in USER_FIELDS
