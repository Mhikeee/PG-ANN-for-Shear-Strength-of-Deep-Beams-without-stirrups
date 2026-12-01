"""Python reference predictor that reads only TOOL/model.json (no torch, no npz). The JS core is checked against it.

    predict_user(model, user) -> kN      (user fields as in tool_inputs.USER_FIELDS)
    predict_raw(model, raws) -> kN array (raw model inputs, ce199_preprocessing names)
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from tool_inputs import derive_features

TOOL = Path(__file__).resolve().parent


def b64_to_array(s: str, shape) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype="<f8").reshape(shape)


def array_to_b64(a) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f8").tobytes()).decode("ascii")


def load_model(path=TOOL / "model.json") -> dict:
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    for lr in model["learners"]:
        lr["_W"] = [b64_to_array(L["W"], (L["rows"], L["cols"])) for L in lr["layers"]]
        lr["_b"] = [b64_to_array(L["b"], (L["cols"],)) for L in lr["layers"]]
    return model


def standardize(model: dict, raws: list[dict]) -> np.ndarray:
    rows = []
    for raw in raws:
        x = []
        for f in model["feature_order"]:
            if f in model["mean"]:
                x.append((float(raw[f]) - model["mean"][f]) / model["scale"][f])
            elif f.startswith("load_type_"):
                x.append(1.0 if raw["load_type"] == f[len("load_type_"):] else 0.0)
            else:
                x.append(1.0 if int(raw["bar_cutoff_encoded"]) else 0.0)
        rows.append(x)
    return np.asarray(rows, dtype=np.float64)


def predict_raw(model: dict, raws: list[dict]) -> np.ndarray:
    X = standardize(model, raws)
    num, den = np.zeros(len(X)), 0.0
    for lr in model["learners"]:
        a = X[:, lr["feat"]]
        for i, (W, b) in enumerate(zip(lr["_W"], lr["_b"])):
            a = a @ W + b
            if i < len(lr["_W"]) - 1:
                a = np.maximum(a, 0.0)
        num += lr["weight"] * a[:, 0]
        den += lr["weight"]
    return num / den


def predict_user(model: dict, user: dict) -> float:
    return float(predict_raw(model, [derive_features(user)])[0])


def user_from_row(row) -> dict:
    """A database beam as the user would enter it: M_over_rhoVd left blank (derived), fy and a_STM given."""
    return {"bw_mm": float(row["bw_mm"]), "b_mm": float(row["b_mm"]), "h_mm": float(row["h_mm"]),
            "d_mm": float(row["d_mm"]), "a_mm": float(row["a_MV_mm"]), "a_STM_mm": float(row["a_STM_mm"]),
            "bearing_mm": float(row["bearing_mm"]), "rho_w_percent": float(row["rho_w_percent"]),
            "fc_MPa": float(row["fc_MPa"]), "aggregate_mm": float(row["aggregate_mm"]), "fy_MPa": float(row["fy_MPa"]),
            "load_type": str(row["load_type"]), "bar_cutoff_encoded": int(row["bar_cutoff_encoded"])}
