"""Verify the browser core (tool_core.js, run under node) against Python on all 547 beams.

    python TOOL/verify.py

Writes TOOL/verification.csv: per beam, the Python reference prediction (ref_predict, from model.json, with
M_over_rhoVd derived exactly as in the tool) against the JS prediction, and the JS ACI sectional / STM values
against SLIDES/revision_v3/figures/aci_stm_beams.csv (make_figs_aci.code_strengths).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parent
ROOT = TOOL.parent
sys.path.insert(0, str(TOOL))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ref_predict import load_model, predict_user, user_from_row  # noqa: E402

DATA = ROOT / "Data" / "pak_target_shear_only.csv"
ACI = ROOT / "SLIDES" / "revision_v3" / "figures" / "aci_stm_beams.csv"


def run_node(mode: str, rows: list[dict]):
    """Run tests/run_core.js on rows; returns its JSON list. NaN cells (unused database text columns) -> null."""
    clean = [{k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()} for r in rows]
    p = subprocess.run(["node", str(TOOL / "tests" / "run_core.js")], input=json.dumps({"mode": mode, "rows": clean}),
                       capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(p.stdout)


def main() -> pd.DataFrame:
    frame = pd.read_csv(DATA)
    model = load_model()
    users = [user_from_row(r) for _, r in frame.iterrows()]
    v_py = np.array([predict_user(model, u) for u in users])
    v_js = np.array(run_node("predict_user", users))
    aci = pd.read_csv(ACI).set_index("specimen_id").loc[frame.specimen_id]
    js_aci = run_node("aci_raw", frame.to_dict("records"))
    out = pd.DataFrame({
        "specimen_id": frame.specimen_id, "V_python_kN": v_py, "V_js_kN": v_js, "abs_diff_kN": np.abs(v_js - v_py),
        "aci_sect_diff_kN": np.abs([a["sect"] for a in js_aci] - aci.V_aci_sect_kN.to_numpy()),
        "aci_stm_diff_kN": np.abs([a["stm"]["V"] for a in js_aci] - aci.V_aci_stm_kN.to_numpy()),
        "governs_match": [a["stm"]["governs"] for a in js_aci] == aci.governs.to_numpy(),
    })
    out.to_csv(TOOL / "verification.csv", index=False)
    print(f"547 beams: max |JS - Python| {out.abs_diff_kN.max():.2e} kN, max ACI sect diff {out.aci_sect_diff_kN.max():.2e} kN, "
          f"max ACI STM diff {out.aci_stm_diff_kN.max():.2e} kN, governs match {out.governs_match.sum()}/{len(out)}")
    return out


if __name__ == "__main__":
    main()
