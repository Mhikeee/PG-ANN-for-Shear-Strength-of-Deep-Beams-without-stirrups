"""User inputs -> the 18 model inputs of the final ELNN M (tool for CE 199).

M_COEF and INPUT_RANGES are frozen from Data/pak_target_shear_only.csv (547 beams), generated with:

    d = pd.read_csv("Data/pak_target_shear_only.csv"); nz = d[d.M_over_rhoVd > 0]
    M_COEF = (nz.M_over_rhoVd / (nz.a_over_d_reported / nz.rho_w_percent)).groupby(nz.load_type).median()
    INPUT_RANGES = min/max of each user field (a_mm = a_MV_mm)

M_over_rhoVd is a Collins et al. (2008) table value; for point loads it is ~50 (a/d) / rho_w[%]
(median 50.02), for uniform loads the factor differs (U1 70.4, U2 64.1), so it is derived per load type.
"""
from __future__ import annotations

USER_FIELDS = ["bw_mm", "b_mm", "h_mm", "d_mm", "a_mm", "a_STM_mm", "bearing_mm", "rho_w_percent", "fc_MPa",
               "aggregate_mm", "fy_MPa", "load_type", "bar_cutoff_encoded"]
M_COEF = {"P": 50.024, "U1": 70.424, "U2": 64.086}
FY_DEFAULT = 483.0
INPUT_RANGES = {
    "bw_mm": (51.0, 1829.0), "b_mm": (51.0, 1829.0), "h_mm": (146.0, 1219.0), "d_mm": (127.0, 1097.0),
    "a_mm": (80.0, 2400.0), "a_STM_mm": (80.0, 2400.0), "bearing_mm": (10.0, 432.0),
    "rho_w_percent": (0.17, 9.27), "fc_MPa": (11.3, 103.8), "aggregate_mm": (5.0, 32.0), "fy_MPa": (267.0, 1480.0),
}


def derive_features(user: dict) -> dict:
    """Raw model inputs (ce199_preprocessing names) from the user's fields. fy defaults to 483 MPa,
    a_STM to a, and M_over_rhoVd to M_COEF[load_type] * (a/d) / rho_w[%] unless the user gives it."""
    a, d, rho = float(user["a_mm"]), float(user["d_mm"]), float(user["rho_w_percent"])
    fy = user.get("fy_MPa")
    a_stm = user.get("a_STM_mm")
    ad = a / d
    m = user.get("M_over_rhoVd")
    return {
        "bw_mm": float(user["bw_mm"]), "b_mm": float(user["b_mm"]), "h_mm": float(user["h_mm"]), "d_mm": d,
        "a_MV_mm": a, "a_STM_mm": float(a_stm) if a_stm not in (None, "") else a, "a_over_d_reported": ad,
        "bearing_mm": float(user["bearing_mm"]), "rho_w_percent": rho, "As_mm2": rho / 100 * float(user["bw_mm"]) * d,
        "fc_MPa": float(user["fc_MPa"]), "aggregate_mm": float(user["aggregate_mm"]),
        "fy_MPa": float(fy) if fy not in (None, "") else FY_DEFAULT,
        "M_over_rhoVd": float(m) if m not in (None, "") else M_COEF[user["load_type"]] * ad / rho,
        "load_type": user["load_type"], "bar_cutoff_encoded": int(user["bar_cutoff_encoded"]),
    }
