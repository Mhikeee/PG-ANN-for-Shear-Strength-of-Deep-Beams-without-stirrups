/* Deep-beam shear tool core (CE 199). Pure functions, no DOM. Node: require('./tool_core.js'); browser: window.ToolCore.
 * Ports, line for line:
 *   TOOL/tool_inputs.py derive_features            -> deriveFeatures
 *   phase4_train.PhysNet.raw (ReLU hidden, linear out) + 1/OOB-RMSE weighted mean -> predictV
 *   SLIDES/revision_v3/make_figs_aci.py code_strengths (ACI 318-19 Table 22.5.5.1(c) and Ch. 23 one-panel STM)
 *   Experiments/Phase4/physics.py SweepMaker co-variation and SWEEPS grids -> sweepCheck
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.ToolCore = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  var FY_DEFAULT = 483.0;
  var RISE_TOL_KN = 1e-6;
  var SWEEPS = { ad: [0.25, 2.49, -1], fc: [12.7, 85.8, +1], rho: [0.42, 6.61, +1] };
  var REQUIRED = ["bw_mm", "b_mm", "h_mm", "d_mm", "a_mm", "bearing_mm", "rho_w_percent", "fc_MPa", "aggregate_mm"];
  var OPTIONAL = ["fy_MPa", "a_STM_mm", "M_over_rhoVd"];
  var LABELS = { bw_mm: "web width bw", b_mm: "flange width b", h_mm: "height h", d_mm: "effective depth d",
    a_mm: "shear span a", a_STM_mm: "STM shear span", bearing_mm: "bearing length", rho_w_percent: "steel ratio ρw",
    fc_MPa: "concrete strength f′c", aggregate_mm: "aggregate size", fy_MPa: "yield strength fy" };

  function blank(v) { return v === null || v === undefined || v === "" || (typeof v === "number" && isNaN(v)); }
  function num(v) { return typeof v === "number" ? v : parseFloat(v); }

  function validate(user) {
    var errors = {};
    REQUIRED.forEach(function (k) {
      var v = num(user[k]);
      if (blank(user[k]) || !isFinite(v)) errors[k] = "enter a value";
      else if (!(v > 0)) errors[k] = "enter a positive value";
    });
    OPTIONAL.forEach(function (k) {
      if (!blank(user[k])) { var v = num(user[k]); if (!isFinite(v) || !(v > 0)) errors[k] = "enter a positive value or leave blank"; }
    });
    if (["P", "U1", "U2"].indexOf(user.load_type) < 0) errors.load_type = "choose P, U1 or U2";
    if (!errors.h_mm && !errors.d_mm && num(user.d_mm) >= num(user.h_mm)) errors.d_mm = "d must be smaller than h";
    if (!errors.bw_mm && !errors.b_mm && num(user.bw_mm) > num(user.b_mm)) errors.bw_mm = "bw cannot exceed b";
    return { ok: Object.keys(errors).length === 0, errors: errors };
  }

  function deriveFeatures(user, mcoef) {
    var a = num(user.a_mm), d = num(user.d_mm), rho = num(user.rho_w_percent), ad = a / d;
    return {
      bw_mm: num(user.bw_mm), b_mm: num(user.b_mm), h_mm: num(user.h_mm), d_mm: d, a_MV_mm: a,
      a_STM_mm: blank(user.a_STM_mm) ? a : num(user.a_STM_mm), a_over_d_reported: ad,
      bearing_mm: num(user.bearing_mm), rho_w_percent: rho, As_mm2: rho / 100 * num(user.bw_mm) * d,
      fc_MPa: num(user.fc_MPa), aggregate_mm: num(user.aggregate_mm),
      fy_MPa: blank(user.fy_MPa) ? FY_DEFAULT : num(user.fy_MPa),
      M_over_rhoVd: blank(user.M_over_rhoVd) ? mcoef[user.load_type] * ad / rho : num(user.M_over_rhoVd),
      load_type: user.load_type, bar_cutoff_encoded: num(user.bar_cutoff_encoded) ? 1 : 0
    };
  }

  function standardize(model, raw) {
    return model.feature_order.map(function (f) {
      if (model.mean.hasOwnProperty(f)) return (raw[f] - model.mean[f]) / model.scale[f];
      if (f.indexOf("load_type_") === 0) return raw.load_type === f.slice(10) ? 1 : 0;
      return raw.bar_cutoff_encoded ? 1 : 0;
    });
  }

  function b64ToF64(s) {
    var bytes;
    if (typeof Buffer !== "undefined") { var buf = Buffer.from(s, "base64"); bytes = new Uint8Array(buf.buffer, buf.byteOffset, buf.length).slice(); }
    else { var bin = atob(s); bytes = new Uint8Array(bin.length); for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i); }
    var dv = new DataView(bytes.buffer), out = new Float64Array(bytes.length / 8);
    for (var k = 0; k < out.length; k++) out[k] = dv.getFloat64(k * 8, true);
    return out;
  }

  /* Decode base64 weights once (idempotent). layers[l]: W row-major rows x cols, b length cols. */
  function prepareModel(model) {
    if (model._ready) return model;
    model.learners.forEach(function (lr) {
      lr._L = lr.layers.map(function (L) { return { rows: L.rows, cols: L.cols, W: b64ToF64(L.W), b: b64ToF64(L.b) }; });
    });
    model._ready = true;
    return model;
  }

  function forward(learner, x) {
    var a = learner.feat.map(function (i) { return x[i]; });
    var L = learner._L.length;
    for (var l = 0; l < L; l++) {
      var Ly = learner._L[l], W = Ly.W, b = Ly.b, cols = Ly.cols, out = new Array(cols);
      for (var j = 0; j < cols; j++) {
        var s = b[j];
        for (var i = 0; i < a.length; i++) s += a[i] * W[i * cols + j];
        out[j] = l < L - 1 ? (s > 0 ? s : 0) : s;
      }
      a = out;
    }
    return a[0];
  }

  function predictV(model, raw) {
    prepareModel(model);
    var x = standardize(model, raw), n = 0, den = 0;
    model.learners.forEach(function (lr) { n += lr.weight * forward(lr, x); den += lr.weight; });
    return n / den;
  }

  function aciSectional(raw) {
    var d = raw.d_mm, lamS = Math.min(1, Math.sqrt(2 / (1 + 0.004 * d)));
    return 0.66 * lamS * Math.cbrt(raw.rho_w_percent / 100) * Math.sqrt(raw.fc_MPa) * raw.bw_mm * d / 1000;
  }

  function aciSTM(raw) {
    var fc = raw.fc_MPa, bw = raw.bw_mm, d = raw.d_mm, h = raw.h_mm, rho = raw.rho_w_percent / 100;
    var fy = raw.fy_MPa, a = raw.a_STM_mm, lb = raw.bearing_mm;
    var z = 0.9 * d, th = Math.atan(z / a), wt = 2 * (h - d), wc = 2 * (d - z);
    var ws = Math.min(lb * Math.sin(th) + wt * Math.cos(th), lb * Math.sin(th) + wc * Math.cos(th));
    var caps = {
      tie: rho * bw * d * fy * Math.tan(th) / 1000,
      strut: 0.85 * 0.4 * fc * ws * bw * Math.sin(th) / 1000,
      node_CCT: 0.85 * 0.8 * fc * lb * bw / 1000,
      node_CCC: 0.85 * 1.0 * fc * lb * bw / 1000,
      section_cap: 0.83 * Math.sqrt(fc) * bw * d / 1000
    };
    var gov = "tie";
    Object.keys(caps).forEach(function (k) { if (caps[k] < caps[gov]) gov = k; });
    return { V: caps[gov], governs: gov, tie: caps.tie, strut: caps.strut, node_CCT: caps.node_CCT,
      node_CCC: caps.node_CCC, section_cap: caps.section_cap, thetaDeg: th * 180 / Math.PI };
  }

  function linspace(a, b, n) { var o = []; for (var i = 0; i < n; i++) o.push(a + (b - a) * i / (n - 1)); return o; }
  function clone(o) { var c = {}; for (var k in o) c[k] = o[k]; return c; }

  function sweepCheck(model, raw, points) {
    points = points || 100;
    var out = {};
    Object.keys(SWEEPS).forEach(function (p) {
      var g = linspace(SWEEPS[p][0], SWEEPS[p][1], points), dir = SWEEPS[p][2], prev = null, ok = true;
      g.forEach(function (v) {
        var r = clone(raw), ratio;
        if (p === "ad") {
          ratio = v / raw.a_over_d_reported;
          r.a_over_d_reported = v; r.a_MV_mm = raw.a_MV_mm * ratio; r.a_STM_mm = raw.a_STM_mm * ratio;
          r.M_over_rhoVd = raw.M_over_rhoVd * ratio;
        } else if (p === "fc") {
          r.fc_MPa = v;
        } else {
          ratio = v / raw.rho_w_percent;
          r.rho_w_percent = v; r.As_mm2 = raw.As_mm2 * ratio; r.M_over_rhoVd = raw.M_over_rhoVd / ratio;
        }
        var y = predictV(model, r);
        if (prev !== null && -dir * (y - prev) > RISE_TOL_KN) ok = false;
        prev = y;
      });
      out[p] = ok;
    });
    return out;
  }

  function rangeFlags(model, user, raw) {
    var flags = [];
    Object.keys(model.ranges).forEach(function (k) {
      var v = k === "fy_MPa" ? raw.fy_MPa : k === "a_STM_mm" ? raw.a_STM_mm : num(user[k]);
      var r = model.ranges[k];
      if (v < r[0] || v > r[1]) flags.push({ field: k, level: "amber",
        text: (LABELS[k] || k) + " = " + (+v.toFixed(2)) + " is outside the database range " + r[0] + "–" + r[1] });
    });
    if (raw.d_mm > 400) flags.push({ field: "d_mm", level: "red",
      text: "d > 400 mm: no method extrapolates in size (thesis §3.7); treat the prediction with caution" });
    if (raw.a_over_d_reported >= 2.5) flags.push({ field: "a_mm", level: "red",
      text: "a/d ≥ 2.5: outside the deep-beam scope of this model" });
    else if (raw.a_over_d_reported < 0.25) flags.push({ field: "a_mm", level: "amber",
      text: "a/d < 0.25: below the database range" });
    return flags;
  }

  function evaluate(model, user) {
    var v = validate(user);
    if (!v.ok) return { errors: v.errors };
    var raw = deriveFeatures(user, model.m_coef);
    var Vpred = predictV(model, raw), stm = aciSTM(raw), Vlower = aciSectional(raw), Vupper = stm.tie;
    var assumed = [];
    if (blank(user.fy_MPa)) assumed.push("fy 483 MPa assumed (as for 132 database beams)");
    if (blank(user.M_over_rhoVd)) assumed.push("M/(ρVd) = " + raw.M_over_rhoVd.toFixed(1) + " derived from a/d and ρw (" + raw.load_type + " load)");
    if (blank(user.a_STM_mm)) assumed.push("STM shear span taken equal to a");
    var boundStatus = Vpred < 0 ? "negative" : Vpred < Vlower - 1e-6 ? "below" : Vpred > Vupper + 1e-6 ? "above" : "inside";
    return {
      errors: {}, raw: raw, Vpred: Vpred, Vdesign: model.phi05 * Vpred, phi05: model.phi05,
      aciSect: Vlower, aciSTM: stm, Vlower: Vlower, Vupper: Vupper, boundStatus: boundStatus,
      sweeps: sweepCheck(model, raw), flags: rangeFlags(model, user, raw), assumed: assumed
    };
  }

  return { prepareModel: prepareModel, validate: validate, deriveFeatures: deriveFeatures, standardize: standardize, predictV: predictV,
    aciSectional: aciSectional, aciSTM: aciSTM, sweepCheck: sweepCheck, rangeFlags: rangeFlags, evaluate: evaluate,
    FY_DEFAULT: FY_DEFAULT };
});
