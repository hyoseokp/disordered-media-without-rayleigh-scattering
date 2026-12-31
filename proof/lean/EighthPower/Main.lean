import EighthPower.Operator
/-! The scattering cross section of the finite patch is proportional to `k^8`. -/
open MeasureTheory Filter Topology Asymptotics
open scoped InnerProductSpace ComplexConjugate
noncomputable section
namespace EighthPower.Patch
variable (P : Patch)

instance far_finite_restrict : IsFiniteMeasure ((volume : Measure E3).restrict P.Ω) :=
  ⟨by simpa using P.Ω_bounded.measure_lt_top⟩

/-- A radius of the patch. -/
theorem far_exists_radius : ∃ ρ : ℝ, 0 ≤ ρ ∧ ∀ x ∈ P.Ω, ‖x‖ ≤ ρ := by
  obtain ⟨ρ, h⟩ := P.Ω_bounded.exists_norm_le
  exact ⟨max ρ 0, le_max_right _ _, fun x hx => (h x hx).trans (le_max_left _ _)⟩

theorem far_memLp_of_continuous {g : E3 → C3} (hg : Continuous g) :
    MemLp g 2 ((volume : Measure E3).restrict P.Ω) := by
  obtain ⟨C, hC⟩ := P.Ω_bounded.isCompact_closure.exists_bound_of_continuousOn hg.continuousOn
  exact MemLp.of_bound hg.aestronglyMeasurable C
    ((ae_restrict_mem P.Ω_open.measurableSet).mono fun x hx => hC x (subset_closure hx))

theorem far_coe_toH {g : E3 → C3} (hg : MemLp g 2 ((volume : Measure E3).restrict P.Ω)) :
    P.toH g =ᵐ[(volume : Measure E3).restrict P.Ω] g := by
  rw [toH, dite_eq_left hg]; exact hg.coeFn_toLp

theorem far_inner_toH {g h : E3 → C3} (hg : MemLp g 2 ((volume : Measure E3).restrict P.Ω))
    (hh : MemLp h 2 ((volume : Measure E3).restrict P.Ω)) :
    ⟪P.toH g, P.toH h⟫_ℂ = ∫ x in P.Ω, ⟪g x, h x⟫_ℂ := by
  rw [L2.inner_def]
  refine integral_congr_ae ?_
  filter_upwards [P.far_coe_toH hg, P.far_coe_toH hh] with x h1 h2
  rw [h1, h2]

/-- Uniform bound of the norm of a bounded field. -/
theorem far_exists_norm_toH_le : ∃ V : ℝ, 0 ≤ V ∧ ∀ (g : E3 → C3) (C : ℝ), Continuous g → 0 ≤ C →
    (∀ x ∈ P.Ω, ‖g x‖ ≤ C) → ‖P.toH g‖ ≤ V * C := by
  refine ⟨_, NNReal.coe_nonneg ((measureUnivNNReal ((volume : Measure E3).restrict P.Ω)) ^
    (2 : ENNReal).toReal⁻¹), fun g C hg h0 hC => ?_⟩
  refine Lp.norm_le_of_ae_bound h0 ?_
  filter_upwards [P.far_coe_toH (P.far_memLp_of_continuous hg),
    ae_restrict_mem P.Ω_open.measurableSet] with x h1 h2
  rw [h1]; exact hC x h2

theorem far_continuous_lin (s : E3) (w : C3) : Continuous fun x : E3 => ((⟪s, x⟫_ℝ : ℝ) : ℂ) • w := by
  fun_prop
theorem far_continuous_quad (s : E3) (w : C3) :
    Continuous fun x : E3 => ((⟪s, x⟫_ℝ ^ 2 : ℝ) : ℂ) • w := by fun_prop
theorem far_continuous_wave (k : ℝ) (s : E3) (w : C3) :
    Continuous fun x : E3 => Complex.exp (Complex.I * ((k * ⟪s, x⟫_ℝ : ℝ) : ℂ)) • w := by fun_prop

/-- Moments of the excess polarization in the form of inner products. -/
theorem far_inner_const_J (w p : C3) : ⟪P.const w, P.toH (P.J p)⟫_ℂ = 0 := by
  rw [const, P.far_inner_toH (P.far_memLp_of_continuous continuous_const) (P.memLp_J p),
    integral_inner ((P.memLp_J p).integrable (by norm_num)), P.integral_J, inner_zero_right]

theorem far_inner_lin_J (s : E3) (w p : C3) :
    ⟪P.toH (fun x => ((⟪s, x⟫_ℝ : ℝ) : ℂ) • w), P.toH (P.J p)⟫_ℂ = 0 := by
  rw [P.far_inner_toH (P.far_memLp_of_continuous (far_continuous_lin s w)) (P.memLp_J p)]
  have h : ∀ x, ⟪((⟪s, x⟫_ℝ : ℝ) : ℂ) • w, P.J p x⟫_ℂ = ⟪w, ((⟪s, x⟫_ℝ : ℝ) : ℂ) • P.J p x⟫_ℂ := by
    intro x; rw [inner_smul_left, inner_smul_right, Complex.conj_ofReal]
  simp_rw [h]
  by_cases hi : Integrable (fun x => ((⟪s, x⟫_ℝ : ℝ) : ℂ) • P.J p x) (volume.restrict P.Ω)
  · rw [integral_inner hi, P.integral_first_J, inner_zero_right]
  · exfalso; apply hi
    obtain ⟨ρ, h0, hρ⟩ := P.far_exists_radius
    refine ((P.memLp_J p).integrable (by norm_num)).bdd_smul (C := ‖s‖ * ρ)
      (φ := fun x => ((⟪s, x⟫_ℝ : ℝ) : ℂ))
      (Continuous.aestronglyMeasurable (by fun_prop)) ?_
    filter_upwards [ae_restrict_mem P.Ω_open.measurableSet] with x hx
    rw [Complex.norm_real]
    exact (norm_inner_le_norm s x).trans (by gcongr; exact hρ x hx)

theorem far_inner_quad_J (d : E3) (hd : ‖d‖ = 1) (p : C3) (hp : ‖p‖ = 1)
    (hdp : ∑ i, ((d i : ℝ) : ℂ) * p i = 0) :
    ⟪P.toH (fun x => ((⟪d, x⟫_ℝ ^ 2 : ℝ) : ℂ) • p), P.toH (P.J p)⟫_ℂ
      = ((-(2 * P.α * ∫ x, P.u x) : ℝ) : ℂ) := by
  rw [P.far_inner_toH (P.far_memLp_of_continuous (far_continuous_quad d p)) (P.memLp_J p),
    ← P.integral_second_J d hd p hp hdp]
  refine integral_congr_ae (.of_forall fun x => ?_)
  simp only [inner_smul_left, Complex.conj_ofReal]

namespace Green
variable {P} (Q : P.Green)

theorem far_integrable_field (v : P.H) (k : ℝ) (s : E3) :
    Integrable (fun x => Complex.exp (-Complex.I * ((k * ⟪s, x⟫_ℝ : ℝ) : ℂ)) • v x)
      (volume.restrict P.Ω) := by
  refine ((Lp.memLp v).integrable (by norm_num)).bdd_smul (C := 1)
    (φ := fun x => Complex.exp (-Complex.I * ((k * ⟪s, x⟫_ℝ : ℝ) : ℂ)))
    (Continuous.aestronglyMeasurable (by fun_prop)) ?_
  refine .of_forall fun x => le_of_eq ?_
  rw [Complex.norm_exp]; simp

theorem inner_moment (d : E3) (p : C3) (k : ℝ) (s : E3) (w : C3) :
    ⟪w, Q.moment d p k s⟫_ℂ = ⟪P.wave k s w, Q.T k (P.wave k d p)⟫_ℂ := by
  rw [moment, ← integral_inner (far_integrable_field _ k s), L2.inner_def]
  refine integral_congr_ae ?_
  filter_upwards [P.far_coe_toH (P.far_memLp_of_continuous (far_continuous_wave k s w))] with x h1
  have h2 : (P.wave k s w) x = Complex.exp (Complex.I * ((k * ⟪s, x⟫_ℝ : ℝ) : ℂ)) • w := h1
  rw [h2, inner_smul_left, inner_smul_right, ← Complex.exp_conj]
  simp

theorem continuous_moment (d : E3) (p : C3) (k : ℝ) : Continuous (Q.moment d p k) := by
  unfold moment
  refine continuous_of_dominated (bound := fun x => ‖(Q.T k (P.wave k d p)) x‖)
    (fun s => (far_integrable_field _ k s).aestronglyMeasurable) (fun s => .of_forall fun x => ?_)
    ((Lp.memLp _).integrable (by norm_num)).norm (.of_forall fun x => by fun_prop)
  rw [norm_smul, Complex.norm_exp]; simp

/-- Expansion of a quadratic form when the zeroth and first orders vanish. -/
theorem far_form_expansion {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (T0 T2 : H →L[ℂ] H) (P0 P1 P2 : H) {Cw Ct M : ℝ} (hCw : 0 ≤ Cw) (hCt : 0 ≤ Ct) (hM : 0 ≤ M) :
    ∃ C : ℝ, ∀ k : ℝ, 0 ≤ k → k ≤ 1 → ∀ (Tk : H →L[ℂ] H) (W0 W1 W2 a v : H) (N : ℝ), 0 ≤ N →
      ‖W0‖ ≤ M * N → ‖W1‖ ≤ M * N → ‖W2‖ ≤ M * N →
      ‖a - (W0 + (Complex.I * (k : ℂ)) • W1 - ((k ^ 2 / 2 : ℝ) : ℂ) • W2)‖ ≤ Cw * k ^ 3 * N →
      ‖v - (P0 + (Complex.I * (k : ℂ)) • P1 - ((k ^ 2 / 2 : ℝ) : ℂ) • P2)‖ ≤ Cw * k ^ 3 →
      ‖Tk - T0 - ((k ^ 2 : ℝ) : ℂ) • T2‖ ≤ Ct * k ^ 3 →
      ⟪W0, T0 P0⟫_ℂ = 0 → ⟪W1, T0 P0⟫_ℂ = 0 → ⟪W0, T0 P1⟫_ℂ = 0 →
      ‖⟪a, Tk v⟫_ℂ - ((k ^ 2 : ℝ) : ℂ) * (⟪W0, T2 P0⟫_ℂ + ⟪W1, T0 P1⟫_ℂ - (1 / 2) * ⟪W2, T0 P0⟫_ℂ
        - (1 / 2) * ⟪W0, T0 P2⟫_ℂ)‖ ≤ C * k ^ 3 * N := by
  set L := ‖P0‖ + ‖P1‖ + ‖P2‖ with hL
  set τ := ‖T0‖ + ‖T2‖ with hτ
  have hL0 : 0 ≤ L := by positivity
  have hτ0 : 0 ≤ τ := by positivity
  refine ⟨Cw * ((τ + Ct) * (L + Cw)) + 3 * M * (Ct * (L + Cw)) + 3 * M * (τ * Cw)
    + (2 * M * (‖T2‖ * L) + M * (‖T2‖ * L) + M * (‖T0‖ * L) + M * (‖T0‖ * L)), ?_⟩
  intro k hk hk1 Tk W0 W1 W2 a v N hN h0 h1 h2 ha hv hT z00 z10 z01
  have hk2 : k ^ 2 ≤ k := by nlinarith
  have hk3 : k ^ 3 ≤ 1 := pow_le_one₀ hk hk1
  have hk4 : k ^ 4 ≤ k ^ 3 := pow_le_pow_of_le_one hk hk1 (by norm_num)
  have n1 : ‖(Complex.I * (k : ℂ))‖ = k := by simp [abs_of_nonneg hk]
  have n2 : ‖((k ^ 2 / 2 : ℝ) : ℂ)‖ = k ^ 2 / 2 := by
    rw [Complex.norm_real, Real.norm_of_nonneg (by positivity)]
  have n3 : ‖((k ^ 2 : ℝ) : ℂ)‖ = k ^ 2 := by
    rw [Complex.norm_real, Real.norm_of_nonneg (by positivity)]
  have hMN : 0 ≤ M * N := by positivity
  set A1 := (Complex.I * (k : ℂ)) • W1 - ((k ^ 2 / 2 : ℝ) : ℂ) • W2 with hA1
  set V1 := (Complex.I * (k : ℂ)) • P1 - ((k ^ 2 / 2 : ℝ) : ℂ) • P2 with hV1
  have bA1 : ‖A1‖ ≤ k * (2 * (M * N)) := by
    refine (norm_sub_le _ _).trans ?_
    rw [norm_smul, norm_smul, n1, n2]
    have := mul_le_mul_of_nonneg_left h1 hk
    have := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ k ^ 2 / 2)
    nlinarith
  have bV1 : ‖V1‖ ≤ k * L := by
    refine (norm_sub_le _ _).trans ?_
    rw [norm_smul, norm_smul, n1, n2]
    have := mul_le_mul_of_nonneg_right hk2 (norm_nonneg P2)
    have := mul_nonneg hk (norm_nonneg P0)
    have := mul_nonneg hk (norm_nonneg P2)
    rw [hL]; nlinarith
  rw [add_sub_assoc, ← hA1] at ha
  rw [add_sub_assoc, ← hV1] at hv
  have bA : ‖W0 + A1‖ ≤ 3 * M * N := by
    refine (norm_add_le _ _).trans ?_
    nlinarith [mul_le_mul_of_nonneg_right hk1 hMN]
  have bV : ‖P0 + V1‖ ≤ L := by
    have : P0 + V1 = P0 + (Complex.I * (k : ℂ)) • P1 - ((k ^ 2 / 2 : ℝ) : ℂ) • P2 := by
      rw [hV1]; abel
    rw [this]
    refine (norm_sub_le _ _).trans ((add_le_add_left (norm_add_le _ _) _).trans ?_)
    rw [norm_smul, norm_smul, n1, n2]
    have := mul_le_mul_of_nonneg_right hk1 (norm_nonneg P1)
    have := mul_le_mul_of_nonneg_right (by linarith : k ^ 2 / 2 ≤ 1) (norm_nonneg P2)
    rw [hL]; linarith
  have bv : ‖v‖ ≤ L + Cw := by
    have := norm_le_norm_add_norm_sub (P0 + V1) v
    rw [norm_sub_rev] at this
    nlinarith
  set S := T0 + ((k ^ 2 : ℝ) : ℂ) • T2 with hS
  rw [sub_sub, ← hS] at hT
  have bS : ‖S‖ ≤ τ := by
    refine (norm_add_le _ _).trans ?_
    rw [norm_smul, n3, hτ]
    have := mul_le_mul_of_nonneg_right (hk2.trans hk1) (norm_nonneg T2)
    linarith
  have bT : ‖Tk‖ ≤ τ + Ct := by
    have := norm_le_norm_add_norm_sub S Tk
    rw [norm_sub_rev] at this
    nlinarith
  have hD : ∀ x, (Tk - S) x = Tk x - S x := fun _ => rfl
  have hSx : ∀ x, S x = T0 x + ((k ^ 2 : ℝ) : ℂ) • T2 x := fun _ => rfl
  have e : ⟪a, Tk v⟫_ℂ - ((k ^ 2 : ℝ) : ℂ) * (⟪W0, T2 P0⟫_ℂ + ⟪W1, T0 P1⟫_ℂ
        - (1 / 2) * ⟪W2, T0 P0⟫_ℂ - (1 / 2) * ⟪W0, T0 P2⟫_ℂ)
      = ⟪a - (W0 + A1), Tk v⟫_ℂ + ⟪W0 + A1, (Tk - S) v⟫_ℂ + ⟪W0 + A1, S (v - (P0 + V1))⟫_ℂ
        + (((k ^ 2 : ℝ) : ℂ) * ⟪A1, T2 (P0 + V1)⟫_ℂ + ((k ^ 2 : ℝ) : ℂ) * ⟪W0, T2 V1⟫_ℂ
          + ⟪(Complex.I * (k : ℂ)) • W1, T0 (-(((k ^ 2 / 2 : ℝ) : ℂ) • P2))⟫_ℂ
          + ⟪-(((k ^ 2 / 2 : ℝ) : ℂ) • W2), T0 V1⟫_ℂ) := by
    have e1 : ⟪a, Tk v⟫_ℂ = ⟪a - (W0 + A1), Tk v⟫_ℂ + ⟪W0 + A1, (Tk - S) v⟫_ℂ
        + ⟪W0 + A1, S (v - (P0 + V1))⟫_ℂ + ⟪W0 + A1, S (P0 + V1)⟫_ℂ := by
      simp only [map_sub, hD, inner_sub_left, inner_sub_right]
      ring
    have e2 : ⟪W0 + A1, S (P0 + V1)⟫_ℂ = ((k ^ 2 : ℝ) : ℂ) * (⟪W0, T2 P0⟫_ℂ + ⟪W1, T0 P1⟫_ℂ
        - (1 / 2) * ⟪W2, T0 P0⟫_ℂ - (1 / 2) * ⟪W0, T0 P2⟫_ℂ)
        + (((k ^ 2 : ℝ) : ℂ) * ⟪A1, T2 (P0 + V1)⟫_ℂ + ((k ^ 2 : ℝ) : ℂ) * ⟪W0, T2 V1⟫_ℂ
          + ⟪(Complex.I * (k : ℂ)) • W1, T0 (-(((k ^ 2 / 2 : ℝ) : ℂ) • P2))⟫_ℂ
          + ⟪-(((k ^ 2 / 2 : ℝ) : ℂ) • W2), T0 V1⟫_ℂ) := by
      rw [hSx, hA1, hV1]
      simp only [map_sub, map_add, map_neg, map_smul,
        inner_sub_left, inner_sub_right, inner_add_left,
        inner_add_right, inner_smul_left, inner_smul_right, inner_neg_left, inner_neg_right,
        z00, z10, z01, map_mul, Complex.conj_ofReal, Complex.conj_I]
      push_cast
      ring_nf
      simp only [Complex.I_sq]
      ring
    rw [e1, e2]; ring
  rw [e]
  have b1 : ‖⟪a - (W0 + A1), Tk v⟫_ℂ‖ ≤ (Cw * k ^ 3 * N) * ((τ + Ct) * (L + Cw)) := by
    refine (norm_inner_le_norm _ _).trans ?_
    gcongr
    exact (Tk.le_opNorm v).trans (by gcongr)
  have b2 : ‖⟪W0 + A1, (Tk - S) v⟫_ℂ‖ ≤ (3 * M * N) * ((Ct * k ^ 3) * (L + Cw)) := by
    refine (norm_inner_le_norm _ _).trans ?_
    gcongr
    exact ((Tk - S).le_opNorm v).trans (by gcongr)
  have b3 : ‖⟪W0 + A1, S (v - (P0 + V1))⟫_ℂ‖ ≤ (3 * M * N) * (τ * (Cw * k ^ 3)) := by
    refine (norm_inner_le_norm _ _).trans ?_
    gcongr
    exact (S.le_opNorm _).trans (by gcongr)
  have b4 : ‖((k ^ 2 : ℝ) : ℂ) * ⟪A1, T2 (P0 + V1)⟫_ℂ‖ ≤
      k ^ 2 * ((k * (2 * (M * N))) * (‖T2‖ * L)) := by
    rw [norm_mul, n3]
    gcongr
    refine (norm_inner_le_norm _ _).trans ?_
    gcongr
    exact (T2.le_opNorm _).trans (by gcongr)
  have b5 : ‖((k ^ 2 : ℝ) : ℂ) * ⟪W0, T2 V1⟫_ℂ‖ ≤ k ^ 2 * ((M * N) * (‖T2‖ * (k * L))) := by
    rw [norm_mul, n3]
    gcongr
    refine (norm_inner_le_norm _ _).trans ?_
    gcongr
    exact (T2.le_opNorm _).trans (by gcongr)
  have b6 : ‖⟪(Complex.I * (k : ℂ)) • W1, T0 (-(((k ^ 2 / 2 : ℝ) : ℂ) • P2))⟫_ℂ‖ ≤
      (k * (M * N)) * (‖T0‖ * (k ^ 2 * L)) := by
    refine (norm_inner_le_norm _ _).trans ?_
    gcongr
    · rw [norm_smul, n1]; gcongr
    · refine (T0.le_opNorm _).trans ?_
      gcongr
      rw [norm_neg, norm_smul, n2]
      gcongr
      · linarith [sq_nonneg k]
      · rw [hL]; linarith [norm_nonneg P0, norm_nonneg P1]
  have b7 : ‖⟪-(((k ^ 2 / 2 : ℝ) : ℂ) • W2), T0 V1⟫_ℂ‖ ≤ (k ^ 2 * (M * N)) * (‖T0‖ * (k * L)) := by
    refine (norm_inner_le_norm _ _).trans ?_
    gcongr
    · rw [norm_neg, norm_smul, n2]
      gcongr
      linarith [sq_nonneg k]
    · exact (T0.le_opNorm _).trans (by gcongr)
  refine (norm_add_le _ _).trans ((add_le_add norm_add₃_le norm_add₄_le).trans ?_)
  exact (add_le_add (add_le_add (add_le_add b1 b2) b3)
    (add_le_add (add_le_add (add_le_add b4 b5) b6) b7)).trans (le_of_eq (by ring))

end Green
end EighthPower.Patch

namespace EighthPower.Patch.Green
variable {P : Patch} (Q : P.Green)

/-- Coefficient of `k²` in `∫ exp(-i k s·x) w*·(m E) dx`. -/
def B (d : E3) (p : C3) (s : E3) (w : C3) : ℂ :=
  ⟪P.toH (P.J w), Q.G2 (P.toH (P.J p))⟫_ℂ
    + ⟪P.toH (fun x => ((⟪s, x⟫_ℝ : ℝ) : ℂ) • w), Q.T0 (P.toH fun x => ((⟪d, x⟫_ℝ : ℝ) : ℂ) • p)⟫_ℂ
    - (1 / 2) * ⟪P.toH (fun x => ((⟪s, x⟫_ℝ ^ 2 : ℝ) : ℂ) • w), P.toH (P.J p)⟫_ℂ
    - (1 / 2) * ⟪P.toH (P.J w), P.toH fun x => ((⟪d, x⟫_ℝ ^ 2 : ℝ) : ℂ) • p⟫_ℂ

/-- The terms of order `1` and `k` vanish, uniformly in the scattering direction. -/
theorem amplitude_expansion (d : E3) (hd : ‖d‖ = 1) (p : C3) (hp : ‖p‖ = 1) :
    ∃ C : ℝ, ∀ᶠ k : ℝ in 𝓝[>] 0, ∀ s : E3, ‖s‖ = 1 → ∀ w : C3,
      ‖⟪w, Q.moment d p k s⟫_ℂ - ((k ^ 2 : ℝ) : ℂ) * Q.B d p s w‖ ≤ C * k ^ 3 * ‖w‖ := by
  obtain ⟨Cw, hw⟩ := P.wave_expansion
  obtain ⟨Ct, hT⟩ := Q.T_expansion.bound
  obtain ⟨V, hV0, hV⟩ := P.far_exists_norm_toH_le
  obtain ⟨ρ, hρ0, hρ⟩ := P.far_exists_radius
  have b (s : E3) (hs : ‖s‖ = 1) (x : E3) (hx : x ∈ P.Ω) : |⟪s, x⟫_ℝ| ≤ 1 + ρ := by
    have := (abs_real_inner_le_norm s x).trans_eq (by rw [hs, one_mul])
    linarith [hρ x hx]
  have c1 : 1 ≤ (1 + ρ) ^ 2 := by nlinarith
  obtain ⟨C, hC⟩ := far_form_expansion Q.T0 (Q.T0 * Q.G2 * Q.T0) (P.const p)
    (P.toH fun x => ((⟪d, x⟫_ℝ : ℝ) : ℂ) • p) (P.toH fun x => ((⟪d, x⟫_ℝ ^ 2 : ℝ) : ℂ) • p)
    (abs_nonneg Cw) (abs_nonneg Ct) (by positivity : 0 ≤ V * (1 + ρ) ^ 2)
  refine ⟨C, ?_⟩
  filter_upwards [hT, Ioc_mem_nhdsGT (zero_lt_one' ℝ)] with k hTk hk s hs w
  have hk0 : 0 ≤ k := hk.1.le
  have key := hC k hk0 hk.2 (Q.T k) (P.const w) (P.toH fun x => ((⟪s, x⟫_ℝ : ℝ) : ℂ) • w)
    (P.toH fun x => ((⟪s, x⟫_ℝ ^ 2 : ℝ) : ℂ) • w) (P.wave k s w) (P.wave k d p) ‖w‖
    (norm_nonneg w) ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
  · rw [Q.T0_const] at key
    have e1 : ⟪P.const w, (Q.T0 * Q.G2 * Q.T0) (P.const p)⟫_ℂ
        = ⟪P.toH (P.J w), Q.G2 (P.toH (P.J p))⟫_ℂ := by
      change ⟪P.const w, Q.T0 (Q.G2 (Q.T0 (P.const p)))⟫_ℂ = _
      rw [← Q.T0_symm, Q.T0_const, Q.T0_const]
    rw [e1, ← Q.T0_symm (P.const w), Q.T0_const] at key
    rw [inner_moment]
    exact key
  · rw [mul_assoc]
    refine hV _ _ continuous_const (by positivity) fun x _ => ?_
    exact le_mul_of_one_le_left (norm_nonneg w) c1
  · rw [mul_assoc]
    refine hV _ _ (far_continuous_lin s w) (by positivity) fun x hx => ?_
    rw [norm_smul, Complex.norm_real, Real.norm_eq_abs]
    gcongr
    exact (b s hs x hx).trans (by nlinarith)
  · rw [mul_assoc]
    refine hV _ _ (far_continuous_quad s w) (by positivity) fun x hx => ?_
    rw [norm_smul, Complex.norm_real, Real.norm_eq_abs, abs_pow]
    gcongr
    exact b s hs x hx
  · refine (hw k ⟨hk0, hk.2⟩ s hs w).trans ?_
    gcongr
    exact le_abs_self Cw
  · refine (hw k ⟨hk0, hk.2⟩ d hd p).trans ?_
    rw [hp, mul_one]
    gcongr
    exact le_abs_self Cw
  · refine hTk.trans ?_
    rw [Real.norm_of_nonneg (by positivity : 0 ≤ k ^ 3)]
    gcongr
    exact le_abs_self Ct
  · rw [Q.T0_const]; exact P.far_inner_const_J w p
  · rw [Q.T0_const]; exact P.far_inner_lin_J s w p
  · rw [← Q.T0_symm, Q.T0_const, ← inner_conj_symm, P.far_inner_lin_J, map_zero]


theorem B_forward_add_backward (d : E3) (hd : ‖d‖ = 1) (p : C3) (hp : ‖p‖ = 1)
    (hdp : ∑ i, ((d i : ℝ) : ℂ) * p i = 0) :
    Q.B d p d p + Q.B d p (-d) p = ((2 * P.Beven p : ℝ) : ℂ) := by
  have h1 : (P.toH fun x => ((⟪-d, x⟫_ℝ : ℝ) : ℂ) • p)
      = -P.toH fun x => ((⟪d, x⟫_ℝ : ℝ) : ℂ) • p := by
    refine Lp.ext ?_
    filter_upwards [P.far_coe_toH (P.far_memLp_of_continuous (far_continuous_lin (-d) p)),
      P.far_coe_toH (P.far_memLp_of_continuous (far_continuous_lin d p)),
      Lp.coeFn_neg (P.toH fun x => ((⟪d, x⟫_ℝ : ℝ) : ℂ) • p)] with x h1 h2 h3
    rw [h1, h3, Pi.neg_apply, h2, inner_neg_left, Complex.ofReal_neg, neg_smul]
  have h2 := P.far_inner_quad_J d hd p hp hdp
  have h3 : ⟪P.toH (P.J p), P.toH fun x => ((⟪d, x⟫_ℝ ^ 2 : ℝ) : ℂ) • p⟫_ℂ
      = ((-(2 * P.α * ∫ x, P.u x) : ℝ) : ℂ) := by
    rw [← inner_conj_symm, h2, Complex.conj_ofReal]
  unfold B Beven
  rw [h1]
  simp only [inner_neg_left (𝕜 := ℝ), neg_sq]
  rw [inner_neg_left, h2, h3, Q.G2_form p hp]
  push_cast
  ring


/-- Vector of the coefficients of `k²` of the moment. -/
def Bvec (d : E3) (p : C3) (s : E3) : C3 :=
  WithLp.toLp 2 fun i => Q.B d p s (EuclideanSpace.single i 1)

theorem moment_expansion (d : E3) (hd : ‖d‖ = 1) (p : C3) (hp : ‖p‖ = 1) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ᶠ k : ℝ in 𝓝[>] 0, ∀ s : E3, ‖s‖ = 1 →
      ‖Q.moment d p k s - ((k ^ 2 : ℝ) : ℂ) • Q.Bvec d p s‖ ≤ C * k ^ 3 := by
  obtain ⟨C, hC⟩ := Q.amplitude_expansion d hd p hp
  refine ⟨2 * |C|, by positivity, ?_⟩
  filter_upwards [hC, self_mem_nhdsWithin] with k h hk s hs
  have hk0 : 0 ≤ k := le_of_lt hk
  refine abs_le_of_sq_le_sq' ?_ (by positivity) |>.2
  have hi (i : Fin 3) :
      ‖(Q.moment d p k s - ((k ^ 2 : ℝ) : ℂ) • Q.Bvec d p s) i‖ ^ 2 ≤ (|C| * k ^ 3) ^ 2 := by
    have := h s hs (EuclideanSpace.single i 1)
    rw [EuclideanSpace.inner_single_left, map_one, one_mul, PiLp.norm_single, norm_one,
      mul_one] at this
    refine pow_le_pow_left₀ (norm_nonneg _) (this.trans ?_) 2
    gcongr
    exact le_abs_self C
  rw [EuclideanSpace.norm_sq_eq]
  refine (Finset.sum_le_sum fun i _ => hi i).trans ?_
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  push_cast
  nlinarith [sq_nonneg (|C| * k ^ 3)]

theorem inner_Bvec (d : E3) (hd : ‖d‖ = 1) (p : C3) (hp : ‖p‖ = 1) (s : E3) (hs : ‖s‖ = 1)
    (w : C3) : ⟪w, Q.Bvec d p s⟫_ℂ = Q.B d p s w := by
  obtain ⟨C, hC⟩ := Q.amplitude_expansion d hd p hp
  obtain ⟨C', -, hC'⟩ := Q.moment_expansion d hd p hp
  rw [← sub_eq_zero, ← norm_eq_zero]
  refine le_antisymm (ge_of_tendsto (x := 𝓝[>] (0 : ℝ))
    (f := fun k : ℝ => (C + C') * ‖w‖ * k) ?_ ?_) (norm_nonneg _)
  · have : Tendsto (fun k : ℝ => (C + C') * ‖w‖ * k) (𝓝 0) (𝓝 ((C + C') * ‖w‖ * 0)) :=
      tendsto_id.const_mul _
    rw [mul_zero] at this
    exact this.mono_left nhdsWithin_le_nhds
  · filter_upwards [hC, hC', self_mem_nhdsWithin] with k h h' hk
    have hk0 : (0 : ℝ) < k := hk
    have h1 := h s hs w
    have h2 := (norm_inner_le_norm (𝕜 := ℂ) w _).trans
      (mul_le_mul_of_nonneg_left (h' s hs) (norm_nonneg w))
    rw [inner_sub_right, inner_smul_right] at h2
    have h3 := norm_sub_le
      (⟪w, Q.moment d p k s⟫_ℂ - ((k ^ 2 : ℝ) : ℂ) * Q.B d p s w)
      (⟪w, Q.moment d p k s⟫_ℂ - ((k ^ 2 : ℝ) : ℂ) * ⟪w, Q.Bvec d p s⟫_ℂ)
    rw [sub_sub_sub_cancel_left, ← mul_sub, norm_mul, Complex.norm_real,
      Real.norm_of_nonneg (by positivity)] at h3
    refine le_of_mul_le_mul_left ?_ (by positivity : 0 < k ^ 2)
    linarith

theorem continuous_Bvec (d : E3) (hd : ‖d‖ = 1) (p : C3) (hp : ‖p‖ = 1) :
    Continuous fun s : Metric.sphere (0 : E3) 1 => Q.Bvec d p s := by
  obtain ⟨C, hC0, hC⟩ := Q.moment_expansion d hd p hp
  refine continuous_of_uniform_approx_of_continuous fun U hU => ?_
  obtain ⟨ε, hε, hεU⟩ := Metric.mem_uniformity_dist.1 hU
  have hlim : ∀ᶠ k : ℝ in 𝓝[>] 0, C * k < ε := by
    have : Tendsto (fun k : ℝ => C * k) (𝓝 0) (𝓝 (C * 0)) := tendsto_id.const_mul _
    rw [mul_zero] at this
    exact (this.mono_left nhdsWithin_le_nhds).eventually_lt_const hε
  obtain ⟨k, ⟨h, hkε⟩, hk⟩ := ((hC.and hlim).and self_mem_nhdsWithin).exists
  have hk0 : (0 : ℝ) < k := hk
  refine ⟨fun s => (((k ^ 2)⁻¹ : ℝ) : ℂ) • Q.moment d p k s,
    (continuous_const_smul _).comp ((Q.continuous_moment d p k).comp continuous_subtypeVal),
    fun s => hεU ?_⟩
  have h1 := h s (by simp)
  have e : (((k ^ 2)⁻¹ : ℝ) : ℂ) • Q.moment d p k s - Q.Bvec d p s
      = (((k ^ 2)⁻¹ : ℝ) : ℂ) • (Q.moment d p k s - ((k ^ 2 : ℝ) : ℂ) • Q.Bvec d p s) := by
    rw [smul_sub, smul_smul, ← Complex.ofReal_mul, inv_mul_cancel₀ (by positivity),
      Complex.ofReal_one, one_smul]
  rw [dist_comm, dist_eq_norm, e, norm_smul, Complex.norm_real,
    Real.norm_of_nonneg (by positivity)]
  refine lt_of_le_of_lt ?_ hkε
  rw [inv_mul_le_iff₀ (by positivity)]
  linarith

/-- The direction `s` as a complex vector. -/
def cvec (s : E3) : C3 := WithLp.toLp 2 fun i => ((s i : ℝ) : ℂ)

theorem inner_cvec (s : E3) (v : C3) : ⟪cvec s, v⟫_ℂ = ∑ j, ((s j : ℝ) : ℂ) * v j := by
  simp [cvec, PiLp.inner_apply, mul_comm]

theorem norm_cvec (s : E3) : ‖cvec s‖ = ‖s‖ := by
  simp [cvec, EuclideanSpace.norm_eq]

theorem transverse_eq (s : E3) (v : C3) : transverse s v = v - ⟪cvec s, v⟫_ℂ • cvec s := by
  ext i
  rw [inner_cvec]
  simp [transverse, cvec, mul_comm]

theorem norm_transverse_le (s : E3) (hs : ‖s‖ = 1) (v : C3) : ‖transverse s v‖ ≤ 2 * ‖v‖ := by
  rw [transverse_eq]
  refine (norm_sub_le _ _).trans ?_
  have := norm_inner_le_norm (𝕜 := ℂ) (cvec s) v
  rw [norm_smul, norm_cvec, hs, mul_one]
  rw [norm_cvec, hs, one_mul] at this
  linarith

theorem transverse_sub (s : E3) (v w : C3) :
    transverse s (v - w) = transverse s v - transverse s w := by
  simp only [transverse_eq, inner_sub_right, sub_smul]; abel

theorem transverse_smul (s : E3) (c : ℂ) (v : C3) :
    transverse s (c • v) = c • transverse s v := by
  simp only [transverse_eq, inner_smul_right, smul_sub, smul_smul]

theorem continuous_transverse {X : Type*} [TopologicalSpace X] {s : X → E3} {v : X → C3}
    (hs : Continuous s) (hv : Continuous v) : Continuous fun x => transverse (s x) (v x) := by
  unfold transverse; fun_prop

/-- **Eighth-power law.** For every direction `d` and transverse polarization `p` of the incident wave,
`σ(k) = C k⁸ + o(k⁸)` with `C > 0`. -/
theorem crossSection_eighth_power (d : E3) (hd : ‖d‖ = 1) (p : C3) (hp : ‖p‖ = 1)
    (hdp : ∑ i, ((d i : ℝ) : ℂ) * p i = 0) :
    ∃ C : ℝ, 0 < C ∧ (fun k : ℝ => Q.crossSection d p k - C * k ^ 8) =o[𝓝[>] 0] fun k : ℝ => k ^ 8 := by
  set μ := (volume : Measure E3).toSphere with hμ
  set g : Metric.sphere (0 : E3) 1 → C3 := fun s => transverse s (Q.Bvec d p s) with hg
  have cg : Continuous g :=
    continuous_transverse continuous_subtypeVal (Q.continuous_Bvec d hd p hp)
  have cg2 : Continuous fun s => ‖g s‖ ^ 2 := cg.norm.pow 2
  have ig2 : Integrable (fun s => ‖g s‖ ^ 2) μ :=
    cg2.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
  -- one of the two directions `d`, `-d` has a transverse amplitude
  have hne : ∃ s, g s ≠ 0 := by
    have hpi : ∀ s : E3, (∑ i, ((s i : ℝ) : ℂ) * p i = 0) → ‖s‖ = 1 →
        ⟪p, transverse s (Q.Bvec d p s)⟫_ℂ = Q.B d p s p := by
      intro s h0 hs
      rw [transverse_eq, inner_sub_right, inner_smul_right, ← inner_conj_symm p (cvec s),
        inner_cvec s p, h0, map_zero, mul_zero, sub_zero, Q.inner_Bvec d hd p hp s hs]
    by_contra hall
    push Not at hall
    have h1 : transverse d (Q.Bvec d p d) = 0 := hall ⟨d, by simp [hd]⟩
    have h2 : transverse (-d) (Q.Bvec d p (-d)) = 0 := hall ⟨-d, by simp [hd]⟩
    have h3 := Q.B_forward_add_backward d hd p hp hdp
    rw [← hpi d hdp hd, ← hpi (-d) (by simpa using hdp) (by simpa using hd), h1, h2,
      inner_zero_right, add_zero] at h3
    have h4 := Complex.ofReal_eq_zero.1 h3.symm
    exact P.Beven_ne_zero p hp (by linarith)
  obtain ⟨s0, hs0⟩ := hne
  have hpos : 0 < ∫ s, ‖g s‖ ^ 2 ∂μ :=
    cg2.integral_pos_of_hasCompactSupport_nonneg_ne_zero (HasCompactSupport.of_compactSpace _)
      (fun s => by positivity) (x := s0) (by simpa using hs0)
  refine ⟨(1 / (4 * Real.pi)) ^ 2 * ∫ s, ‖g s‖ ^ 2 ∂μ, by positivity, ?_⟩
  obtain ⟨C, hC0, hC⟩ := Q.moment_expansion d hd p hp
  obtain ⟨M, hM⟩ : ∃ M, ∀ s, ‖g s‖ ≤ M := by
    obtain ⟨M, hM⟩ := isCompact_univ.exists_bound_of_continuousOn cg.continuousOn
    exact ⟨M, fun s => hM s (Set.mem_univ s)⟩
  have hM0 : 0 ≤ M := (norm_nonneg _).trans (hM s0)
  set K := (1 / (4 * Real.pi)) ^ 2 * (2 * C * (2 * C + 2 * M)) * μ.real Set.univ with hK
  have hO : (fun k : ℝ => Q.crossSection d p k
      - (1 / (4 * Real.pi)) ^ 2 * (∫ s, ‖g s‖ ^ 2 ∂μ) * k ^ 8) =O[𝓝[>] 0] fun k : ℝ => k ^ 9 := by
    refine IsBigO.of_bound K ?_
    filter_upwards [hC, Ioc_mem_nhdsGT (zero_lt_one' ℝ)] with k h hk
    have hk0 : 0 ≤ k := hk.1.le
    set t : Metric.sphere (0 : E3) 1 → C3 := fun s => transverse s (Q.moment d p k s) with ht
    have ct : Continuous t :=
      continuous_transverse continuous_subtypeVal
        ((Q.continuous_moment d p k).comp continuous_subtypeVal)
    have it2 : Integrable (fun s => ‖t s‖ ^ 2) μ :=
      (ct.norm.pow 2).integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
    have hcs : Q.crossSection d p k = (k ^ 2 / (4 * Real.pi)) ^ 2 * ∫ s, ‖t s‖ ^ 2 ∂μ := by
      rw [crossSection, ← integral_const_mul]
      refine integral_congr_ae (.of_forall fun s => ?_)
      simp only [farField, norm_smul, mul_pow, Complex.norm_real, Real.norm_eq_abs, sq_abs, ht]
    have e : Q.crossSection d p k - (1 / (4 * Real.pi)) ^ 2 * (∫ s, ‖g s‖ ^ 2 ∂μ) * k ^ 8
        = (1 / (4 * Real.pi)) ^ 2 * k ^ 4 * ∫ s, (‖t s‖ ^ 2 - k ^ 4 * ‖g s‖ ^ 2) ∂μ := by
      rw [integral_sub it2 (ig2.const_mul _), integral_const_mul, hcs]
      ring
    have hb : ‖∫ s, (‖t s‖ ^ 2 - k ^ 4 * ‖g s‖ ^ 2) ∂μ‖
        ≤ (2 * C * (2 * C + 2 * M) * k ^ 5) * μ.real Set.univ := by
      refine norm_integral_le_of_norm_le_const (.of_forall fun s => ?_)
      have hs : ‖(s : E3)‖ = 1 := by simp
      have d1 : ‖t s - ((k ^ 2 : ℝ) : ℂ) • g s‖ ≤ 2 * C * k ^ 3 := by
        rw [ht, hg]
        simp only
        rw [← transverse_smul, ← transverse_sub]
        refine (norm_transverse_le _ hs _).trans ?_
        linarith [h s hs]
      have d2 : ‖((k ^ 2 : ℝ) : ℂ) • g s‖ = k ^ 2 * ‖g s‖ := by
        rw [norm_smul, Complex.norm_real, Real.norm_of_nonneg (by positivity)]
      have d3 := (abs_norm_sub_norm_le (t s) (((k ^ 2 : ℝ) : ℂ) • g s)).trans d1
      rw [d2] at d3
      have hk32 : k ^ 3 ≤ k ^ 2 := pow_le_pow_of_le_one hk0 hk.2 (by norm_num)
      have d4 : k ^ 2 * ‖g s‖ ≤ k ^ 2 * M := by gcongr; exact hM s
      have d5 : ‖t s‖ + k ^ 2 * ‖g s‖ ≤ (2 * C + 2 * M) * k ^ 2 := by
        have := (abs_le.1 d3).2
        nlinarith [mul_le_mul_of_nonneg_left hk32 hC0]
      have d6 : ‖t s‖ ^ 2 - k ^ 4 * ‖g s‖ ^ 2
          = (‖t s‖ - k ^ 2 * ‖g s‖) * (‖t s‖ + k ^ 2 * ‖g s‖) := by ring
      rw [d6, norm_mul, Real.norm_eq_abs, Real.norm_of_nonneg (by positivity)]
      refine (mul_le_mul d3 d5 (by positivity) (by positivity)).trans (le_of_eq (by ring))
    rw [e, norm_mul, Real.norm_of_nonneg (by positivity : 0 ≤ (1 / (4 * Real.pi)) ^ 2 * k ^ 4),
      Real.norm_of_nonneg (by positivity : 0 ≤ k ^ 9)]
    refine (mul_le_mul_of_nonneg_left hb (by positivity)).trans (le_of_eq ?_)
    rw [hK]; ring
  refine hO.trans_isLittleO ?_
  exact (isLittleO_pow_pow (by norm_num : 8 < 9)).mono nhdsWithin_le_nhds

end EighthPower.Patch.Green
