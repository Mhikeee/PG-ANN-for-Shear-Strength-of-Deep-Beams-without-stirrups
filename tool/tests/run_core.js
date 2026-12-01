// Node harness for tool_core.js. stdin: {"mode": "evaluate"|"predict_raw"|"sweep_raw"|"aci_raw", "rows": [...]}
// stdout: JSON list, one result per row. Model read from TOOL/model.json.
const fs = require("fs");
const path = require("path");
const C = require(path.join(__dirname, "..", "tool_core.js"));
const model = C.prepareModel(JSON.parse(fs.readFileSync(path.join(__dirname, "..", "model.json"), "utf8")));
const req = JSON.parse(fs.readFileSync(0, "utf8"));
const out = req.rows.map((r) => {
  switch (req.mode) {
    case "evaluate": { const e = C.evaluate(model, r); delete e.raw; return e; }
    case "predict_raw": return C.predictV(model, r);
    case "predict_user": return C.predictV(model, C.deriveFeatures(r, model.m_coef));
    case "sweep_raw": return C.sweepCheck(model, r);
    case "aci_raw": return { sect: C.aciSectional(r), stm: C.aciSTM(r) };
    default: throw new Error("unknown mode " + req.mode);
  }
});
process.stdout.write(JSON.stringify(out));
