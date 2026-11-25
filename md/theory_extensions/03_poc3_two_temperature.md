# POC-3: two-temperature (near-LTE) corrections, first steps

Branch `feat/theory-extensions`, 2026-11-25. Code: `src/theory_extensions/poc3_*.py`. Results: `results/theory_extensions/poc3/`. The spec is the user's (via Gemini), adopted with the notes in `02_poc2…` §6.

**Status:**
- steps 1 and 3a done;
- the interior theory is validated;
- the heat-side global correction is incomplete near the front;
- the shock-side 2T deficit turns out to be dominated by early-time history.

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

## 4. What follows

1. **Front precursor layer.** Solve the 2T inner problem at the heat front (quasi-static radiation diffusion into matter with T_m ≪ T_r, κ ∝ T_m^{−α}) and match it, so the heat-side O(1/Λ) correction is finite.
2. **Early-time memory on the shock.** Model the drive deficit during Λ ≲ 1 and propagate it through the target hydro. POC-2's target model is exact for any p_b(t).
   - Test: does the predicted m_s deficit follow the χ-sweep table and its t^{−1.0} decay?
   - A possible deeper reading: t^{−1.0} as the slowest decaying eigenmode of the linearised self-similar shock flow, an attractor-approach rate.
3. **Tests 1–4 at χ = 1** only after 1–2. For gold at τ = 0, t/t_eq ≥ 15 from 0.1 ns, so the interior correction is ≤0.5% by 1 ns. The early-time memory is what matters there too (`final_results`: relay starts remove it).
