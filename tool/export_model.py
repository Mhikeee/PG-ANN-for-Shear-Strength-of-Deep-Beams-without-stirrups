"""Export the final ELNN M to TOOL/model.json for the browser tool.

    python TOOL/export_model.py

Surviving learners only; weights as base64 little-endian float64 (lossless, so the browser and the Python
reference give the same numbers as the trained model). Also stores the preprocessing, phi05, the input
ranges, the derived-M coefficients and 8 example database beams (2 per load type, 1 with d > 400 mm,
1 tie-governed by ACI STM).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parent
ROOT = TOOL.parent
sys.path.insert(0, str(TOOL))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ref_predict import array_to_b64, load_model, predict_user, user_from_row  # noqa: E402
from tool_inputs import INPUT_RANGES, M_COEF  # noqa: E402

NUM_LEARNERS = 30


def learners(npz: Path) -> list[dict]:
    W = np.load(npz)
    out = []
    for b in range(NUM_LEARNERS):
        if not bool(W[f"survives{b:02d}"]):
            continue
        n = sum(k.startswith(f"learner{b:02d}_W") for k in W.files)
        layers = []
        for i in range(n):
            Wi, bi = W[f"learner{b:02d}_W{i}"], W[f"learner{b:02d}_b{i}"]
            layers.append({"rows": int(Wi.shape[0]), "cols": int(Wi.shape[1]), "W": array_to_b64(Wi), "b": array_to_b64(bi)})
        out.append({"id": b, "feat": [int(f) for f in W[f"feat{b:02d}"]], "weight": float(W[f"weight{b:02d}"]), "layers": layers})
    return out


def examples(frame: pd.DataFrame, aci: pd.DataFrame, pred: dict) -> list[dict]:
    """pred: specimen_id -> tool prediction (kN) from the user path (derived M_over_rhoVd)."""
    chosen = []

    def add(row, tag):
        u = user_from_row(row)
        u.update({"name": f"Beam {int(row.specimen_id)} · {row.load_type} load · a/d {row.a_over_d_reported:.2f}"
                  + (f" · {tag}" if tag else ""), "tag": tag, "specimen_id": int(row.specimen_id), "Vu_kN": float(row.Vu_kN)})
        chosen.append(u)

    # 2 per load type, d <= 400 mm, prediction inside [V_lower, V_upper]; P first so the page opens on a point load
    a = aci.assign(pred=aci.specimen_id.map(pred))
    inside = set(a.loc[(a.pred >= a.V_aci_sect_kN) & (a.pred <= a.tie), "specimen_id"])
    small = frame[(frame.d_mm <= 400) & frame.specimen_id.isin(inside)]
    for lt in ("P", "U1", "U2"):
        g = small[small.load_type == lt].sort_values("specimen_id")
        for q in (0.33, 0.67):
            target = g.a_over_d_reported.quantile(q)
            add(g.loc[(g.a_over_d_reported - target).abs().idxmin()], "")
    ids = {u["specimen_id"] for u in chosen}
    big = frame[(frame.d_mm > 400) & ~frame.specimen_id.isin(ids)]
    add(big.loc[(big.d_mm - 600).abs().idxmin()], "d > 400 mm")
    ids.add(chosen[-1]["specimen_id"])
    tie_ids = aci.loc[aci.governs == "tie", "specimen_id"]
    tie = frame[frame.specimen_id.isin(tie_ids) & ~frame.specimen_id.isin(ids)].sort_values("specimen_id")
    add(tie.iloc[0], "tie-governed")
    return chosen


def main():
    pre = json.loads((TOOL / "final_preprocessor.json").read_text(encoding="utf-8"))
    summ = json.loads((TOOL / "final_summary.json").read_text(encoding="utf-8"))
    frame = pd.read_csv(ROOT / "Data" / "pak_target_shear_only.csv")
    aci = pd.read_csv(ROOT / "SLIDES" / "revision_v3" / "figures" / "aci_stm_beams.csv")
    model = {
        "name": "ELNN M (final, 547 beams)", "feature_order": pre["feature_order"],
        "mean": pre["numeric_mean"], "scale": pre["numeric_scale"],
        "phi05": summ["phi05"], "oob_r2": summ["oob_r2"], "oob_rmse": summ["oob_rmse"],
        "m_coef": M_COEF, "ranges": {k: list(v) for k, v in INPUT_RANGES.items()},
        "learners": learners(TOOL / "final_model.npz"), "examples": [],
    }
    out = TOOL / "model.json"
    out.write_text(json.dumps(model, separators=(",", ":")), encoding="utf-8")
    m = load_model(out)
    pred = {int(r.specimen_id): predict_user(m, user_from_row(r)) for _, r in frame.iterrows()}
    model["examples"] = examples(frame, aci, pred)
    out.write_text(json.dumps(model, separators=(",", ":")), encoding="utf-8")
    print(f"model.json: {len(model['learners'])} learners, {(TOOL / 'model.json').stat().st_size / 1e6:.2f} MB, "
          f"phi05 {model['phi05']:.4f}")


if __name__ == "__main__":
    main()
