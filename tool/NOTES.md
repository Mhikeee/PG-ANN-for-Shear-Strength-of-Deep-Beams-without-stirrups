# Shear tool: build notes and verification record

## Final model (Task 2, `train_final.py`)
| Item | Value |
|---|---|
| Model | ELNN M: 30 bagged learners, 12 of 18 inputs each, 12-100-100-100-1, ReLU, linear output |
| Settings | α = 0.001, λ = 10, monotonic on a/d (↓), f′c (↑), ρw (↑), seed 191000 |
| Training data | all 547 shear-failure deep beams (preprocessing fitted on all 547) |
| Learners kept (OOB R² > 0) | 30 / 30 |
| Out-of-bag R² / RMSE | 0.904 / 58.7 kN (for information; the thesis accuracy stays R² 0.879 on the 80/20 splits) |
| **φ05** | **0.649** (27th smallest V_exp/V_OOB of 547; thesis value 0.64) |
| At φ05 | 4.8 % of beams below the design value; mean V_exp/V_design 1.54 |

## Export (Task 3, `export_model.py` → `model.json`)
- Weights stored as base64 float64 (lossless); 6.9 MB.
- `ref_predict.py` (reads only `model.json`) matches the trained network to < 1e-9 kN on all 547 beams.
- **Derived M/(ρVd):** the tool computes it as M_COEF × (a/d)/ρw (P 50.024, U1 70.424, U2 64.086) instead of asking for it.
  - Cost over the 547 beams: RMSE 45.63 → 45.67 kN (+0.04 kN).
  - The largest single-beam change is 16.5 kN.

## Browser core (Task 4, `tool_core.js`, checked by `verify.py` → `verification.csv`)
| Check | Result |
|---|---|
| JS prediction vs Python, 547 beams | max difference 2.3e-13 kN |
| JS ACI sectional vs `aci_stm_beams.csv` | max difference 2.6e-13 kN |
| JS ACI STM vs `aci_stm_beams.csv` | max difference 2.3e-13 kN; governing mode 547/547 |
| JS sweep check vs Python `physics.SweepMaker`, 20 beams × 3 sweeps | identical pass/fail |
| One full evaluation (prediction + ACI + three 100-point sweeps) | ≈ 0.3 s in node |

## Hand-worked examples (Task 6)
Units are mm, MPa and kN. ACI is nominal (φ = 1). The ACI equations are the ones used in the thesis benchmark (`make_figs_aci.code_strengths`):
- **Sectional:** V_c = 0.66 λs ρw^(1/3) √f′c bw d, with λs = min(1, √(2/(1 + 0.004d))).
- **STM geometry:** z = 0.9d, θ = atan(z/a_STM), wt = 2(h − d), wc = 2(d − z), ws = min(lb sinθ + wt cosθ, lb sinθ + wc cosθ).
- **STM capacities:**
  - tie As fy tanθ;
  - strut 0.85(0.4)f′c ws bw sinθ;
  - CCT node 0.85(0.8)f′c lb bw;
  - CCC node 0.85 f′c lb bw;
  - section 0.83√f′c bw d.
- **V_STM** is the smallest of these. The tie value is also V_upper, and the sectional value is V_lower.

### 1. Strut-governed point-load beam: database beam 97 (tested 133.4 kN)
**Inputs:**
- bw = b = 178, h = 381, d = 298;
- a = 406, so a/d = 1.362;
- a_STM = 813 (the database gives a separate STM span for this beam);
- lb = 203;
- ρw = 0.95 % (As = 504 mm²);
- f′c = 30.6, fy = 483, aggregate 25.

**Sectional:**
- λs = √(2/(1 + 0.004·298)) = 0.955;
- ρ^(1/3) = 0.0095^(1/3) = 0.212; √30.6 = 5.532;
- V_c = 0.66 · 0.955 · 0.212 · 5.532 · 178 · 298 / 1000 = **39.2 kN**.

**STM:**
- z = 268.2; θ = atan(268.2/813) = 18.26°;
- wt = 166.0, wc = 59.6;
- ws = min(221.2, 120.2) = 120.2.

| Capacity | Value (kN) |
|---|---|
| Tie | 80.3 (= V_upper) |
| **Strut** | **69.7** |
| CCT node | 751.9 |
| CCC node | 939.9 |
| Section | 243.5 |

V_STM = 69.7 kN, governed by the strut.

**Tool output:**
- V_pred = 119.2 kN; V_d = 0.649 × 119.2 = **77.4 kN**;
- ACI sectional 39.2 kN and STM 69.7 kN (strut), both matching the hand values.
- **Bounds:** the prediction is above V_upper (80.3). The test beam was too (133.4 > 80.3), which is the arch-action case discussed in the thesis.
- All three trend checks pass.
- **Derived M/(ρVd):** 71.7, against 38.1 in the database. This is one of the larger per-beam differences, and its effect is included in the +0.04 kN RMSE figure above.

### 2. Tie-governed uniform-load beam (U1): database beam 3 (tested 706.8 kN)
**Inputs:**
- bw = b = 1829, h = 457, d = 406;
- a = a_STM = 685, so a/d = 1.687;
- lb = 356;
- ρw = 0.54 % (As = 4010 mm²);
- f′c = 24.3, fy = 420.

**Sectional:**
- λs = 0.873; ρ^(1/3) = 0.175; √24.3 = 4.930;
- V_c = **370.0 kN**.

**STM:**
- z = 365.4; θ = 28.08°;
- wt = 102.0, wc = 81.2;
- ws = min(257.5, 239.2) = 239.2.

| Capacity | Value (kN) |
|---|---|
| **Tie** | **898.4** |
| Strut | 1701.2 |
| CCT node | 10759 |
| CCC node | 13449 |
| Section | 3038 |

V_STM = 898.4 kN, governed by the tie.

**Tool output:**
- V_pred = 756.8 kN; V_d = **491.2 kN**;
- ACI values match the hand values;
- inside the bounds [370.0, 898.4];
- M/(ρVd) derived as 220.0 (database 220.4).
- **Flags:** red, because d = 406 > 400 mm.
- **Note:** ACI STM (898 kN) is *above* the tested 707 kN here. That is a reminder that STM can be unconservative too.

### 3. Strut-governed uniform-load beam (U2): database beam 654 (tested 132.4 kN)
**Inputs:**
- bw = b = 152, h = 305, d = 254;
- a = a_STM = 457, so a/d = 1.799;
- lb = 178;
- ρw = 2.63 % (As = 1015 mm²);
- f′c = 35.7, fy = 394.

**Sectional:**
- λs = 0.996; ρ^(1/3) = 0.297; √35.7 = 5.975;
- V_c = **45.1 kN**.

**STM:**
- z = 228.6; θ = 26.58°;
- wt = 102.0, wc = 50.8;
- ws = min(170.9, 125.1) = 125.1.

| Capacity | Value (kN) |
|---|---|
| Tie | 200.1 |
| **Strut** | **103.2** |
| CCT node | 656.8 |
| CCC node | 821.0 |
| Section | 191.5 |

V_STM = 103.2 kN, governed by the strut.

**Tool output:**
- V_pred = 124.5 kN; V_d = **80.8 kN**;
- inside the bounds [45.1, 200.1];
- all trend checks pass;
- M/(ρVd) derived as 43.8 (database 45.3).
