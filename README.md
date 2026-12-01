# PG-ANN-for-Shear-Strength-of-Deep-Beams-without-stirrups

The selected ensemble model (ELNN M) reached R² = 0.879, and 96.5 % of test beams passed every physics check, against 63.7 % without the constraint. With a calibrated factor of 0.64, ELNN M left 5.8 % of test beams unsafe, against 6.4 % for strut-and-tie, at a mean conservatism of 1.56 instead of 2.10. Data: the deep-beam database of Collins et al. (2008).

## Deep-Beam Shear Check (the tool)

**Use it in the browser:** https://mhikeee.github.io/PG-ANN-for-Shear-Strength-of-Deep-Beams-without-stirrups/

![Deep-Beam Shear Check with a custom beam typed in](tool/site_screenshot.png)

Start from one of eight tested beams (the page opens on a point-load beam) or type your own stirrupless deep beam (a/d < 2.5). As you type, a scaled elevation and cross-section of the beam redraws beside the inputs, and the dimension you are editing is highlighted. The page shows:
- **Design shear strength:** V_d = φ05 × V_pred, with φ05 = 0.649.
- **ELNN M prediction:** the mean strength from 30 bagged networks (12-100-100-100-1), monotonic in a/d, f′c and ρw.
- **ACI 318-19 nominal strengths (φ = 1):** the sectional value (Table 22.5.5.1(c)) and the strut-and-tie value, with its governing mode.
- **Physical bounds:**
  - V_lower = the ACI sectional value;
  - V_upper = tie yield, As·fy·0.9d/a.
- **Checks:**
  - inputs inside the database range;
  - d ≤ 400 mm;
  - a/d inside the deep-beam scope;
  - prediction inside the bounds;
  - for this beam: strength does not rise with a/d and does not fall with f′c or ρw.
- **Strut-and-tie capacities:** tie, strut, both nodes and the section limit, with the governing one marked.
- **Strength against a/d:** this beam's predicted and design strength over a/d 0.25–2.49.

Everything runs in the page. Nothing is installed, sent or stored.

**Limits.** The tool is a design check to use alongside ACI 318-19, not a replacement. φ05 is a calibration on one database (Collins et al., 2008), not a code φ. It has not been validated on tests outside that database, and no method, ACI included, has been shown to extrapolate in size beyond d ≈ 400 mm.

### Model used by the tool
- **Training:** ELNN M retrained once on all 547 shear-failure deep beams with the thesis settings:
  - α = 0.001, λ = 10;
  - preprocessing fitted on all 547 beams.
- **φ05:** the 27th smallest ratio V_exp/V_pred out of 547, using out-of-bag predictions (each beam predicted only by learners that never saw it).
- **At φ05:** 4.8 % of the beams fall below the design value, with a mean V_exp/V_d of 1.54.
- **Accuracy:** the out-of-bag R² of 0.904 is for information only. The reported accuracy is the thesis 80/20 result, R² = 0.879.
- **Derived input:** M/(ρVd) is derived from a/d and ρw (factor 50.0 for point loads, 70.4 for U1, 64.1 for U2). This costs +0.04 kN of RMSE over the 547 beams.

### Verification
- **Browser vs Python reference:** the browser code (`tool/tool_core.js`) matches the Python reference on all 547 beams to within 10⁻¹³ kN, for the prediction, the ACI sectional value and the ACI strut-and-tie value. The governing mode matches for 547 of 547 beams.
- **Trend checks:** they agree with the thesis sweep code on 20 beams.
- **Hand checks:** three beams are worked by hand in [`tool/NOTES.md`](tool/NOTES.md).

### Repository layout
| Path | Contents |
|---|---|
| `docs/` | The site (GitHub Pages): `index.html` (landing page with the live calculator) plus `model.json` (exported weights, base64 float64). Its layout, motion and grounds use files from the [taste-skill](https://github.com/leonxlnx/taste-skill) kit (MIT, licence in `docs/assets/LICENSE-taste-skill.txt`) |
| `tool/tool_core.js` | Browser core: input derivation, network, ACI sectional and strut-and-tie, sweeps, checks |
| `tool/page_template.html`, `tool/build_page.py` | Page source and build script |
| `tool/train_final.py`, `tool/export_model.py` | Final training and export to `model.json` |
| `tool/ref_predict.py`, `tool/verify.py`, `tool/tests/` | Python reference predictor and verification tests |
| `tool/NOTES.md` | Build record and hand-worked examples |

The training, export and verification scripts expect the thesis's private working folders (the beam database CSV and the Phase 4 training code), which are not in this repository. The page itself and `model.json` are complete and self-contained.
