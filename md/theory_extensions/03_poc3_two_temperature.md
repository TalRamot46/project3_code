# POC-3: two-temperature (near-LTE) corrections, first steps

Branch `feat/theory-extensions`, 2026-11-25. Code: `src/theory_extensions/poc3_*.py`. Results: `results/theory_extensions/poc3/`. The spec is the user's (via Gemini), adopted with the notes in `02_poc2…` §6.

**Status:**
- steps 1 and 3a done;
- the interior theory is validated;
- **2T effects collapse onto a single variable Λ** (§5);
- the large-Λ decay law is predicted by an impulse criterion (§6);
- the heat-side global correction is incomplete near the front;
- a "drive-only" reduction fails at early times (§7) *with the wrong front*; at the density peak it is exact (§8), and with universal tables it is predictive at the Garnier point (§9).

## 1. The coupling map (`poc3_lambda_map.py`)

The local t/t_eq = 4acχκ_P T³ t/(∂e/∂T) on the 1T profile. The rad-hydro code uses the Rosseland law for coupling as well, so κ_P = κ_R; the code keeps them separate.

| drive | t/t_eq, median of heat region (χ = 1) | time exponent |
|---|---|---|
| τ = 0 (Tests 1, 3, 4) | 15 (0.1 ns), 101 (1 ns), 670 (10 ns) | **t^{79/96} = t^{0.823}** (as derived) |
| Garnier τ = 10/23 | 4.5 (0.1 ns), 112 (1 ns), 2750 (10 ns) | t^{1.391} = t^{32/23} |

The surface (y = 0.02) value is about 1/3 of the median. Λ ∝ χ.

**Consequence for the Garnier point:** the hydro is self-similar but the coupling is not. The 2T problem depends on χ t^{32/23} only. A χ sweep at fixed t is therefore a time sweep. Checked: χ = 1 at 1 ns gives m_s/1T = 0.972, and χ ≈ 7 at 0.25 ns (interpolated between χ = 10 and χ = 3) gives ≈ 0.97.

## 2. The χ sweep at the Garnier point (`poc3_chi_sweep.py`)

**Setup:** ρ₀ = 2, Dirichlet T_r(0) = T_s, matched coupling, t = 0.25 ns, χ ∈ {1000, 100, 10, 3, 1}.

**(a) The slaved interior gap is right.**

(T_r − T_m)/T at m/m_f = 0.1 / 0.3 / 0.5 / 0.7 / 0.85:

| χ | simulation | θ = H/(4χcaκ_P T⁴) from the 1T profile |
|---|---|---|
| 100 | .0008 .0007 .0008 .0011 .0019 | .0008 .0007 .0008 .0011 .0022 |
| 10 | .0084 .0070 .0079 .0112 .0205 | .0080 .0070 .0079 .0114 .0217 |
| 3 | .028 .024 .027 .039 .076 | .027 .023 .026 .038 .072 |
| 1 | .085 .073 .085 .128 .236 | .080 .070 .079 .114 .217 |

- The interior gap is exactly the 1/Λ slaving of the spec: within 1–6% for χ ≥ 3, and within ≤11% even at χ = 1.
- It fails only in the front layer. At m/m_f = 0.95 it is 0.058 against 0.043 at χ = 10, where θ ∝ (1 − y)^{−1.07} diverges. That divergence comes from the front exponents: H ∝ V′, and κ_P T⁴ ∝ T^{4−α} → 0.

**(b) The global response.**

| χ | heat front / 1T | shock m_s / 1T | heat-region p / 1T (m/m_f = 0.1–0.85) |
|---|---|---|---|
| 100 | 0.999 | 0.997 | 1.001 |
| 10 | 0.994 | 0.979 | 1.010–1.014 |
| 3 | 0.992 | 0.946 | 1.023–1.034 |
| 1 | 0.994 | 0.883 | 1.029–1.041 |

At χ = 1 over time:
- m_s/1T: 0.80 at 0.125 ns, 0.88 at 0.25, 0.94 at 0.5, 0.97 at 1 ns (∝ t^{−1.0});
- heat-region p/1T: 0.96 at 0.125 ns, then 1.03 down to 1.013 (∝ t^{−0.9}).

**Reading:**
- **The heat side changes little** (front −0.6%, pressure +1–4%).
- **The shock is strongly behind, while the present pressure is *higher*.** The 2T shock deficit is set early, at t ≲ t_LTE where Λ ≲ 1 and the drive is weak (p/1T = 0.96 at 0.125 ns). After that it decays more slowly than a local O(1/Λ) term would (t^{−1.0}, against t^{−1.39}). This is the same mechanism as Test 3's permanent early-time entropy deficit (`test3_transparency`): a cold-start/coupling memory, not an O(1/Λ) quasi-static correction.

## 3. Heat-side O(1/Λ) correction (`poc3_heat.py`), first attempt

**Method.** The flux is driven by T_r = T_m(1 + θ) with κ_R(T_m). This adds a known source S_src = −(1/n)V^λ(4+α)Θ^{α/(4+α)}(Θ^{4/(4+α)}θ)′ to the flux relation of the POC-2 linear machinery, with the time shift γ_Λ = −32/23. The Dirichlet T_r gives T_m1 = −θ at the surface cut.

**Result at χ = 10, 0.25 ns**, δp/p at m/m_f = 0.1 / 0.3 / 0.5 / 0.7 / 0.85 / 0.95:

| | values |
|---|---|
| theory | +0.8 / +0.7 / +0.5 / +0.1 / −0.4 / −1.4% |
| simulation | +1.4 / +1.1 / +1.0 / +1.0 / +1.2 / +1.8% |

- In the inner half the sign and order are right.
- Toward the front the theory turns negative and the simulation does not.
- The heat front: theory +0.45%, simulation −0.56%.
- The cut-off dependence (y_cut = 0.02 vs 0.05) is ≤0.4%.

**Diagnosis:** the singular front layer (θ ≳ 1 within 1 − y ∼ Λ^{−0.94}) is fed into the linear problem as a divergent source. It needs its own inner solution: a radiation precursor into cold matter, matched to the outer O(1/Λ) solution. This is exactly the spec's §3.2 warning; the asymptotic exponent is now known (−1.07).

## 5. Universality: 2T depends on Λ only (`poc3_collapse.py`)

![collapse](../../results/theory_extensions/poc3/figures/poc3_collapse.png)

**Garnier point.** χ ∈ {0.3, 1, 3, 10, 100}, per-frame series to 0.25 ns, Λ ≡ χ · 112 · (t/ns)^{32/23} (the median t/t_eq of the 1T profile).

| Λ | p/p_1T at 0.5 m_f (χ = 0.3 / 1 / 3 / 10) | shock m_s/m_s,1T (χ = 0.3 / 1 / 3 / 10) |
|---|---|---|
| 3 | 0.875 / 0.876 / 0.870 / 0.877 | 0.747 / 0.742 / 0.746 / 0.758 |
| 10 | — / 1.011 / 1.009 / 1.018 | — / 0.845 / 0.843 / 0.860 |
| 30 | — / — / 1.029 / 1.029 | — / — / 0.922 / 0.921 |
| 100 | — / — / — / 1.014 (χ100: 1.013) | — / — / — / 0.971 (χ100: 0.975) |

- Drive pressure, front and shock all collapse to ≤2% on one curve of Λ.
- Only χ = 100 at Λ ≈ 3 deviates. That is t ≈ 1 ps, a cold-start and mesh artefact.
- **The 2T correction of the Shussman–Menahem solution is a universal function of Λ for a given drive (τ), whatever χ and t.**
- **τ = 0 (Tests 1 and 4)** also collapses on Λ = χ · 101 · (t/ns)^{79/96} (`poc3_tau0_scaling.py`; χ ∈ {0.3, 1, 3, 10} to 2 ns, Dirichlet). For example, at Λ ≈ 100 the Test 1 deficit is 2.72% (χ = 3, 0.25 ns) against 2.86% (χ = 1, 1 ns).
- **Test 4 lies on its own curve.** Its deficit is 0.55–0.6 of Test 1's at the same Λ, with the same slope. The heat-side 2T drive is target-independent; the shock's response to it is not.

## 6. The decay law: a criterion from the impulse integral

At large Λ, a drive perturbation δp/p ∼ κ/Λ ∝ t^{γ_Λ} changes the shock's impulse by ∫ t^{c_p+γ_Λ} dt.

- **If c_p + γ_Λ > −1**, the integral converges at early times. The deficit is *local*: δm_s/m_s ∝ 1/Λ.
- **If c_p + γ_Λ < −1**, it is dominated by t ∼ t_LTE (Λ ∼ 1). The deficit is *memory*: ∝ (t_LTE/t)^{1+c_p} ∝ Λ^{−(1+c_p)/|γ_Λ|}.

| drive | c_p + γ_Λ | predicted | measured |
|---|---|---|---|
| Garnier (τ = 10/23) | 16/23 − 32/23 = −0.70 | local, Λ^{−1} | slope −0.82 (Λ 30–100), −0.97 (100–300) |
| τ = 0 (Tests 1, 4) | −43/96 − 79/96 = −1.27 | memory, Λ^{−53/79} = Λ^{−0.67} | along each run −0.60 (χ = 0.3), −0.68 (χ = 1), −0.78 (χ = 10); Test 4 −0.76 |

**Reading:**
- For gold at constant T_s, the 2T shock error decays only as Λ^{−0.67} ∝ t^{−0.55}. That is the permanent early-time entropy error of the misalignment study (cause C), now with an exponent.
- Test 1 fit: deficit = 0.55/Λ + 0.46 Λ^{−0.67}, 9% rms over Λ = 10–1800.

## 7. Does 2T act on the shock only through the front pressure? (`poc3_drive_test.py`) — no, not at early times

**Test.** The exact POC-2 target, driven by the 1T coupled front pressure × the measured Φ(t) = p_χ/p_1T near the front, against the rad-hydro m_s ratio at 0.25 ns:

| χ | model | rad-hydro |
|---|---|---|
| 1 | 0.875–0.889 | 0.883 |
| 3 | 0.925 | 0.946 |
| 10 | 0.94 (3000 cells), 0.915 (12000 cells) | 0.979 |

- The model keeps an early-time deficit that the simulation forgets.
- Early on (Φ ≈ 0.3–0.7 at 1–10 ps, Λ ≲ 3) the drive is not a pressure on a sharp front. The heat front at Λ ≲ 1 is a radiation precursor, not a piston.
- **So the early phase must be modelled with its 2T structure, not as a front-pressure deficit.** For practical use, §5's universal curves are the reliable route: one χ sweep per drive gives the correction for every χ and t.

## 8. The fix for §7: start the target at the density peak (`poc3_ownfront.py`, `poc3_ownfront_tau0.py`)

**Why §7 failed.** In the 2T early phase, radiation keeps heating a layer *behind* the matter-temperature front. At χ = 1 and 0.05 ns, T_r = 0.083 against T_m = 0.027 HeV at m_heat. Matter there is not adiabatic, so a target that starts at m_heat is not pure hydro. The early stagnation point also sits deeper: 0.5–0.76 m_heat in 2T, against 0.75–0.86 in 1T. Past the density peak, T_m = T_r (no precursor), and the shocked matter is adiabatic.

**Test: the exact target driven by the run's own density-peak position and pressure.** m_s(2T)/m_s(1T):

| case | target | rad-hydro |
|---|---|---|
| Garnier χ = 10, 0.05–0.25 ns | 0.891 0.944 0.963 0.974 0.981 | 0.888 0.944 0.966 0.974 0.979 |
| Garnier χ = 1 | 0.708 0.786 0.831 0.862 0.884 | 0.699 0.783 0.830 0.860 0.883 |
| Test 1 χ = 1, 0.25–2 ns | 0.937 0.957 0.971 0.980 | 0.937 0.956 0.971 0.980 |
| Test 1 χ = 0.3 | 0.867 0.903 0.931 0.953 | 0.867 0.902 0.932 0.953 |

**2T reaches the shock only through the history of the adiabatic target's boundary:** its mass m_b(t) and pressure p_b(t). This holds to ≤1% (Garnier) and ≤0.1% (Test 1).

**Limit:** in Test 4 (ρ₀ ∝ x^{+1/2}) the density peak is not a usable marker, because the shocked density rises inward. A marker based on the end of radiative heating (T_r ≈ T_m) is needed there.

## 9. A predictive 2T model at the Garnier point (`poc3_universal_drive.py`)

**Model.** m_b = m_f,1T(t) · Ψ(Λ) and p_b = p₊,1T(t) · Φ(Λ), where:
- (m_f, p₊)_1T come from the POC-1 coupled solution;
- Ψ, Φ are universal tables in Λ, measured on χ = 1 and χ = 10 and normalised to the analytic 1T front;
- the drive goes into the exact target hydro.

**Prediction** of m_s(2T)/m_s(1T) at 0.15 / 0.2 / 0.25 ns:

| χ | model | rad-hydro | S–M (1T) error |
|---|---|---|---|
| 0.3 (out of sample) | 0.749 0.781 0.806 | 0.729 0.761 0.787 | 21% |
| 3 (out of sample) | 0.919 0.941 0.956 | 0.910 0.933 0.946 | 5.4% |
| 1 (training) | 0.844 0.873 0.893 | 0.830 0.860 0.883 | 12% |
| 10 (training) | 0.973 0.983 0.988 | 0.966 0.974 0.979 | 2.1% |

- The S–M error of 5–21% becomes **1–2.5%** for every χ, from one pair of tables.
- Normalising to the noisy 1T *simulated* density-peak track instead of the analytic front fails (errors of 3.5% at χ = 3–10). The normalisation matters.

**At τ = 0** (`poc3_transfer_tau0.py`), the same construction trained on Test 1 overestimates Test 1's own deficit by about 30% (2 ns, χ = 0.3: 0.935 against 0.952). The own-front test (§8) is exact, so the loss is in the tabulation of the noisy, under-resolved early track (1529 cells). Transfer to Test 4 is inconclusive for the marker reason above.

**What remains:** a theory for Φ(Λ) and Ψ(Λ). At large Λ, 1 − Φ ≈ 0.9/Λ at the Garnier point. The first-order heat-side calculation (§3) gives a coefficient 5× smaller, because its front layer is wrong.

## 10. A general adiabatic-interface marker, and τ = 0 tables from a χ sweep (`adiabatic_marker.py`, `poc3_tau0_tables.py`)

**The marker.** The first cell past the heat front where the local heating number drops below 0.01:

  Q = t χ c κ_P (aT_r⁴ − aT_m⁴)/e < 0.01

Q is the physical heating rate in units of e/t, independent of χ in the 1T limit. It needs no density peak.

| check (exact target driven by the run's own marker history) | result |
|---|---|
| Garnier χ = 10, 1 (2T/1T) | equal to the density-peak result within 0.3%; target/sim absolute 1.001–1.013 (better than the density peak) |
| Test 1, h/2 runs, χ = 1, 0.3 | target/sim absolute **0.99–1.00**; 2T/1T within 0.2–0.5% |
| Q_cut = 0.003 / 0.01 / 0.03 | same within 0.3% (0.03 slightly worse at χ = 1) |

**τ = 0 tables, built as the review suggested.** The tables come from the well-resolved Test 1 χ sweep (h/2; χ = 0.3, 1, 3), with the marker tracks normalised to the analytic S–M front and divided by the χ = 1000 track. In-sample m_s(2T)/m_s(1T), 0.25 / 0.5 / 1 / 2 ns:

| χ | model | rad-hydro |
|---|---|---|
| 0.3 | 0.858 0.896 0.926 0.949 | 0.866 0.902 0.931 0.953 |
| 1 | 0.938 0.958 0.971 0.981 | 0.937 0.957 0.971 0.981 |
| 3 | 0.975 0.984 0.989 0.993 | 0.972 0.981 0.988 0.992 |

The 30% overestimate of §9 is gone: errors are now ≤0.8% (deficits within 7–15% of their size).

## 11. Test 4: the shocked region *is* adiabatic; a flux-based marker (`adiabatic_marker.flux_markers`, `poc3_test4_frontflux.py`)

**Correction.** An earlier version of this section claimed that Test 4's shocked layer conducts radiation (local Q_F ≈ 0.1–0.4). That was wrong.
- The local Q_F is a second difference of a tiny radiation field. It oscillates in sign and nets to nothing.
- The *net* flux crossing the heat front into the target is F_b ≈ 10⁻⁴–10⁻⁵ of the surface flux. Over a time t it delivers ≤0.3% of the shocked layer's energy at 0.5 ns, and <0.05% after 1.5 ns.
- Adding implicit 1T radiative conduction to the target (`TargetHydro.cond`) changes the Test 4 POC-2 shock by <0.1% at every time.
- **So the S–M assumption of a pure-hydro shocked region holds in Test 4.** POC-2's remaining residual and the ε² front lead are not conduction. They remain attributed to the O(ε²) front structure (`02` §4).

**The same noise made the local-Q marker jumpy.** The robust interface uses an integral criterion: the first face past 0.7 m_heat where the radiative flux has fallen below 10⁻³ of the surface flux (with T_m < T_r(0)/2). Everything beyond it receives <0.1% of the drive's heating, so it is adiabatic by construction.

**Own-boundary test** with the flux marker (h/2 runs, `--store_every 10`):

| case | target/sim m_s (0.25 / 0.5 / 1 / 2 ns) | 2T/1T target vs sim |
|---|---|---|
| Test 1 χ = 1000 / 1 / 0.3 | 0.998–1.000 | χ = 1: 0.9374/0.9570/0.9709/0.9806 vs 0.9374/0.9565/0.9711/0.9806; χ = 0.3 within 0.03% |
| Test 4 χ = 1000 | 0.983 / 0.984 / 0.989 / 0.992 | — |
| Test 4 χ = 1 | 1.002 / 0.989 / 0.991 / 0.993 | 0.988/0.976/0.987/0.991 vs 0.970/0.972/0.985/0.990 |
| Test 4 χ = 0.3 | breaks after 0.25 ns | — |

**Why Test 4 at χ = 0.3 breaks.** Up to about 0.3 ns the 2T heat front reaches the shock (m_heat ≈ m_shock = 6.6×10⁻⁴ at 0.28 ns): the wave goes *supersonic*, as in Garnier's large-χ₀ branch. No adiabatic slab is left between front and shock, so the boundary reduction does not apply there. **Validity condition of the reduction: m_b < m_shock with margin.**

## 12. Test 3 (`poc3_test3.py`, `poc3_test3_ownfront.py`, `poc3_test3_predict.py`)

**Runs.** New cold-start Test 3 runs are not feasible in the shell available here: one picosecond does not finish within a 3-minute call. The misalignment study's runs were used instead: `misalignment/test3_on_the_solver`, Marshak paper bath, 30 K, χ = 1, 10, 100, 1000, frames from 10 ps.

1. **Collapse.** The Test 3 shock deficit is a function of Λ. It is small: 0.31–0.38 of Test 1's at the same Λ. For χ = 1 it is 1.8% at 0.5 ns and 1.0% at 2 ns. Test 3's 2T damage is in the adiabat of the early-shocked matter, not in the shock position.
2. **Reduction.** The exact target, driven by each run's own density-peak history, reproduces the 2T shock to **≤1%** (χ = 1: 0.990–0.996; χ = 10: 0.9998–1.0003). It reproduces the adiabat of the outer shocked mass (40–160 mg/cm²) to ≤2%.
   - It misses the inner bands (2–20 mg/cm²: target 0.43–0.78 of the sim at χ = 1).
   - That matter was shocked before about 30 ps, and the stored frames begin at 10 ps. The drive before then is extrapolated, and the uniform target mesh does not resolve m ≲ 1 mg/cm².
   - The data, not the reduction, limit this test. A run storing frames from 0.1 ps, plus a log-mass target mesh, is needed.
3. **Prediction from the Test 1 tables.** This overestimates Test 3's deficits by about 2× (m_s at χ = 1: model 0.980 against sim 0.990 at 2 ns; adiabat far too low inside). The tables come from Dirichlet runs, but the Test 3 runs used the Marshak paper bath, so the early drive differs; the Λ ≲ 1 part of the tables is also poorly sampled. A like-for-like test needs a Test 3 run with a Dirichlet surface temperature or tables built from Marshak runs.

## 13. The inner precursor layer, solved (`poc3_inner_precursor.py`)

![precursor](../../results/theory_extensions/poc3/figures/poc3_inner_precursor.png)

**Why it is needed.** The outer O(1/Λ) correction does not converge in its front start point (EPS_FRONT from 10⁻⁶ to 10⁻³ changes δP_f/P_f from −0.0011 to −0.0006). The front must be an inner problem.

**The inner problem.** Steady flow through the front at mass flux j and pressure ≈ P_f:
- energy: F = −j h, with h = (1 + 1/r) P_f V the matter enthalpy;
- radiation diffusion: dE/dm = 3κ_R j h/c;
- matter heating: j dh/dm = χ c κ_P (E − aT_m⁴).

With κ_P = κ_R (the code's gray law) the opacity cancels in the phase plane:

  dE/dh = B h/(E − aT_m(h)⁴),   B = 3j²/(χc²),   E(0) = 0.

That is **one curve E(T_m) per B, with no free parameter**:
- in the precursor (small h), E = √B h ≫ aT_m⁴;
- deep inside, E → aT_m⁴ plus the slaved gap.

**Test.** Garnier point, 0.25 ns, with j and P_f from the 1T coupled solution. T_r/T_m at given T_m/T_s, behind the heat front:

| T_m/T_s | 0.15 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 |
|---|---|---|---|---|---|---|
| χ = 1: simulation | 1.95 | 1.83 | 1.53 | 1.35 | 1.22 | 1.14 |
| χ = 1: inner layer | 2.26 | 1.94 | 1.58 | 1.37 | 1.24 | 1.15 |
| χ = 10: simulation | — | — | 1.17 | 1.08 | 1.035 | 1.018 |
| χ = 10: inner layer | — | — | 1.22 | 1.10 | 1.043 | 1.020 |

The precursor structure is reproduced **without fitting**: to 1–3% in T_r/T_m for T_m ≥ 0.3 T_s, and to 7–14% deepest in the precursor (where the steady-flow, constant-P assumptions are weakest).

**What remains for 1 − Φ ≈ 0.9/Λ.** The inner curve has to be matched to the outer O(1/Λ) solution. Its far field supplies the regularisation of the outer source (1−y)^{−1.6}, that is, the finite part. With the inner solution now in hand, this is a definite calculation.

## 14. Dense Test 3 runs: ingestion ready (`poc3_dense_ingest.py`)

`python poc3_dense_ingest.py test3 1 20000`:
- drives the exact target (20000 cells) by each run's own adiabatic-boundary history (flux marker / local-Q marker / density peak, whichever the run stored);
- reports the shock and the 2T/1T adiabat by mass band (0.5–160 mg/cm²).

**Validated on Test 1** (h/2, χ = 1, 2 ns):
- shock target/sim 0.999–1.000;
- 2T/1T adiabat at 2–6 / 6–12 / 12–20 mg/cm²: target 0.930 / 0.963 / 0.977 against sim 0.927 / 0.960 / 0.975.

**The early-time entropy deficit is reproduced** once the boundary history is resolved. The user's Test 3 runs (χ = 1000 and χ = 1, `--store_every 200`) had not landed yet; they will run through the same command.

## 16. Matching inner and outer: a composite 2T gap (`poc3_composite.py`)

**Method.** The 2T gap u = E − aT_m⁴ adds δF = −(c/3κ_R) du/dm to the flux.
- The outer gap (slaved θ) diverges at the front; the inner gap (§13) is finite there.
- A composite gap uses the inner curve near the front and the slaved gap inside, switched where they agree: y_m = 0.97 at χ = 10 (ratio 0.92), y_m = 0.93 at χ = 3 (0.86).
- It feeds the same linear machinery (flux source, γ_Λ = −32/23, Dirichlet T_r).

**Result**, Garnier point, 0.25 ns: heat-region δp/p at m/m_f = 0.1 / 0.2 / 0.3 / 0.5 / 0.7 / 0.85 / 0.95.

| | values |
|---|---|
| χ = 10, composite theory | +0.8 / +0.8 / +0.9 / +0.9 / +0.9 / +1.1 / **+1.5%** |
| χ = 10, simulation | +1.4 / +1.2 / +1.1 / +1.0 / +1.0 / +1.2 / **+1.8%** |
| χ = 10, outer-only (§3) | +0.8 / +0.8 / +0.7 / +0.5 / +0.1 / −0.4 / **−1.4%** |
| χ = 3, composite theory | +2.7 / +2.8 / +2.9 / +3.0 / +3.1 / +3.6 / **+4.2%** |
| χ = 3, simulation | +3.4 / +2.8 / +2.5 / +2.3 / +2.6 / +3.3 / **+4.1%** |

- **With the inner layer, the outer correction gets the right sign and shape**, including the rise toward the front, and the right size: within 0.2–0.6 points of the simulations.
- The front start still matters at the interior points (10⁻⁶ is the finest that runs in a shell call; 10⁻⁴ → 10⁻⁶ moves y = 0.1 from +0.2 to +0.8% at χ = 10, toward the simulation). The near-front values are stable.

**First analytic estimate of Φ.** Across the thin, steady precursor P + j²V is constant, so the shift of the front pressure carries to the density peak unchanged at this order: 1 − Φ ≈ −δP_f/P_f.
- The matched theory gives δP_f/P_f = −0.0028 at χ = 10 (Λ = 162) and −0.0092 at χ = 3 (Λ = 48.7). Both are **1 − Φ = 0.45/Λ**, exactly ∝ 1/Λ.
- The tables measure ≈ 0.9/Λ at these Λ.
- The front start converges slowly: −0.0015 / −0.0022 / −0.0028 at 10⁻³ / 10⁻⁴ / 10⁻⁶. Extrapolated, ≈ 0.5/Λ.
- So the theory has the scaling and is a factor ≈ 1.8 short in the coefficient. Candidates: the inner layer's time dependence (j and P_f change in time; the inner curve is quasi-steady), and the time shift applied to an inner gap that scales as Λ^{−1/2} in the precursor, not Λ^{−1}.

**Still to do:**
- **The density-peak pressure Φ** (coefficient). The model's δP_f is the heat-side front pressure; the adiabatic boundary sits at the density peak, past the precursor. 1 − Φ ≈ 0.9/Λ needs the inner layer's pressure balance across the precursor.
- **The heat-front shift.** The simulation's T_m = 0.3 T_s crossing moves *back* by 0.6–0.8%, because matter lags in the precursor. That follows from the inner curve's T_m(h) and is not yet evaluated.

## 17. What follows

0. **Queued:** the inner cold-precursor problem (T_m ≪ T_r), to derive the large-Λ slope 1 − Φ ≈ 0.9/Λ analytically.
1. **Front precursor layer.** Solve the 2T inner problem at the heat front (quasi-static radiation diffusion into matter with T_m ≪ T_r, κ ∝ T_m^{−α}) and match it, so the heat-side O(1/Λ) correction is finite.
2. **Early phase (Λ ≲ 3).** This needs the 2T structure, not a pressure deficit (§7). Candidate: Garnier's supersonic-then-subsonic picture with a radiation precursor.
   - Test: does the predicted m_s deficit follow the χ-sweep table and its t^{−1.0} decay?
   - A possible deeper reading: t^{−1.0} as the slowest decaying eigenmode of the linearised self-similar shock flow, an attractor-approach rate.
3. **Tests 1–4 at χ = 1** only after 1–2. For gold at τ = 0, t/t_eq ≥ 15 from 0.1 ns, so the interior correction is ≤0.5% by 1 ns. The early-time memory is what matters there too (`final_results`: relay starts remove it).
