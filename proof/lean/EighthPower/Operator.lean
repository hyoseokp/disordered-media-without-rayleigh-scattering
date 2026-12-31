import EighthPower.Obstacle
/-! The solution operator of the volume integral equation at low frequency. -/
open MeasureTheory Filter Topology Asymptotics
open scoped InnerProductSpace ComplexConjugate
noncomputable section
namespace EighthPower.Patch
variable {P : Patch}

/-- Constant field on the patch. -/
def const (P : Patch) (p : C3) : P.H := P.toH fun _ => p

instance operator_finite_restrict (P : Patch) : IsFiniteMeasure ((volume : Measure E3).restrict P.Ω) :=
  ⟨by rw [Measure.restrict_apply_univ]; exact P.Ω_bounded.measure_lt_top⟩

theorem toH_ae_eq {g : E3 → C3} (hg : MemLp g 2 ((volume : Measure E3).restrict P.Ω)) :
    ∀ᵐ x ∂((volume : Measure E3).restrict P.Ω), P.toH g x = g x := by
  rw [toH, dite_eq_left hg]
  exact hg.coeFn_toLp

/-- A continuous field is square integrable on the patch. -/
theorem memLp_patch_of_continuous {g : E3 → C3} (hg : Continuous g) :
    MemLp g 2 ((volume : Measure E3).restrict P.Ω) := by
  obtain ⟨C, hC⟩ := (P.Ω_bounded.isCompact_closure.image hg).isBounded.exists_norm_le
  refine MemLp.of_bound hg.aestronglyMeasurable C ?_
  filter_upwards [ae_restrict_mem P.Ω_open.measurableSet] with x hx
  exact hC _ ⟨x, subset_closure hx, rfl⟩

/-- Expansion of a plane wave, uniform in the direction and in the amplitude. -/
theorem wave_expansion (P : Patch) : ∃ C : ℝ, ∀ k ∈ Set.Icc (0 : ℝ) 1, ∀ s : E3, ‖s‖ = 1 → ∀ w : C3,
    ‖P.wave k s w - (P.const w + (Complex.I * (k : ℂ)) • P.toH (fun x => ((⟪s, x⟫_ℝ : ℝ) : ℂ) • w)
      - ((k ^ 2 / 2 : ℝ) : ℂ) • P.toH (fun x => ((⟪s, x⟫_ℝ ^ 2 : ℝ) : ℂ) • w))‖ ≤ C * k ^ 3 * ‖w‖ := by
  obtain ⟨R, hR⟩ := P.Ω_bounded.exists_norm_le
  have hR0 : 0 ≤ R := by
    obtain ⟨x, hx⟩ := P.Ω_nonempty
    exact (norm_nonneg x).trans (hR x hx)
  set V : ℝ := (((volume : Measure E3).restrict P.Ω) Set.univ).toReal ^ ((2 : ENNReal).toReal)⁻¹ with hV
  have hV0 : 0 ≤ V := by positivity
  refine ⟨V * (R ^ 3 * Real.exp R), fun k hk s hs w => ?_⟩
  have h1 := toH_ae_eq (P := P) (g := fun x => Complex.exp (Complex.I * ((k * ⟪s, x⟫_ℝ : ℝ) : ℂ)) • w)
    (memLp_patch_of_continuous (by fun_prop))
  have h2 := toH_ae_eq (P := P) (g := fun _ => w) (memLp_patch_of_continuous (by fun_prop))
  have h3 := toH_ae_eq (P := P) (g := fun x => ((⟪s, x⟫_ℝ : ℝ) : ℂ) • w)
    (memLp_patch_of_continuous (by fun_prop))
  have h4 := toH_ae_eq (P := P) (g := fun x => ((⟪s, x⟫_ℝ ^ 2 : ℝ) : ℂ) • w)
    (memLp_patch_of_continuous (by fun_prop))
  have hk0 := hk.1
  have key := Lp.norm_le_of_ae_bound (p := 2) (μ := (volume : Measure E3).restrict P.Ω)
    (f := P.wave k s w - (P.const w + (Complex.I * (k : ℂ)) • P.toH (fun x => ((⟪s, x⟫_ℝ : ℝ) : ℂ) • w)
      - ((k ^ 2 / 2 : ℝ) : ℂ) • P.toH (fun x => ((⟪s, x⟫_ℝ ^ 2 : ℝ) : ℂ) • w)))
    (C := R ^ 3 * Real.exp R * k ^ 3 * ‖w‖) (by positivity) ?_
  · refine key.trans (le_of_eq ?_)
    simp only [measureUnivNNReal, hV, ENNReal.coe_toNNReal_eq_toReal]
    ring
  · filter_upwards [h1, h2, h3, h4, ae_restrict_mem P.Ω_open.measurableSet,
      Lp.coeFn_sub (P.wave k s w) (P.const w + (Complex.I * (k : ℂ)) • P.toH (fun x => ((⟪s, x⟫_ℝ : ℝ) : ℂ) • w)
        - ((k ^ 2 / 2 : ℝ) : ℂ) • P.toH (fun x => ((⟪s, x⟫_ℝ ^ 2 : ℝ) : ℂ) • w)),
      Lp.coeFn_sub (P.const w + (Complex.I * (k : ℂ)) • P.toH (fun x => ((⟪s, x⟫_ℝ : ℝ) : ℂ) • w))
        (((k ^ 2 / 2 : ℝ) : ℂ) • P.toH (fun x => ((⟪s, x⟫_ℝ ^ 2 : ℝ) : ℂ) • w)),
      Lp.coeFn_add (P.const w) ((Complex.I * (k : ℂ)) • P.toH (fun x => ((⟪s, x⟫_ℝ : ℝ) : ℂ) • w)),
      Lp.coeFn_smul (Complex.I * (k : ℂ)) (P.toH (fun x => ((⟪s, x⟫_ℝ : ℝ) : ℂ) • w)),
      Lp.coeFn_smul (((k ^ 2 / 2 : ℝ) : ℂ)) (P.toH (fun x => ((⟪s, x⟫_ℝ ^ 2 : ℝ) : ℂ) • w))]
      with x a1 a2 a3 a4 hx b1 b2 b3 b4 b5
    rw [b1, Pi.sub_apply, b2, Pi.sub_apply, b3, Pi.add_apply, b4, b5, Pi.smul_apply, Pi.smul_apply,
      wave, const, a1, a2, a3, a4]
    have hsx : |⟪s, x⟫_ℝ| ≤ R := by
      have := abs_real_inner_le_norm s x
      rw [hs, one_mul] at this
      exact this.trans (hR x hx)
    generalize ⟪s, x⟫_ℝ = t at hsx
    set z : ℂ := Complex.I * ((k * t : ℝ) : ℂ) with hz
    have hn : ‖z‖ = k * |t| := by
      rw [hz, norm_mul, Complex.norm_I, one_mul, Complex.norm_real, Real.norm_eq_abs, abs_mul,
        abs_of_nonneg hk0]
    have e1 : Complex.exp z • w - (w + (Complex.I * (k : ℂ)) • ((t : ℝ) : ℂ) • w
        - ((k ^ 2 / 2 : ℝ) : ℂ) • ((t ^ 2 : ℝ) : ℂ) • w)
        = (Complex.exp z - ∑ m ∈ Finset.range 3, z ^ m / (m.factorial : ℂ)) • w := by
      have : ∑ m ∈ Finset.range 3, z ^ m / (m.factorial : ℂ)
          = 1 + Complex.I * k * t - ((k ^ 2 / 2 : ℝ) : ℂ) * ((t ^ 2 : ℝ) : ℂ) := by
        simp only [Finset.sum_range_succ, Finset.sum_range_zero, hz, mul_pow, Complex.I_sq]
        push_cast [Nat.factorial]
        ring
      rw [this]
      module
    rw [e1, norm_smul]
    refine mul_le_mul_of_nonneg_right ?_ (norm_nonneg w)
    refine (Complex.norm_exp_sub_sum_le_norm_mul_exp z 3).trans ?_
    have h5 : ‖z‖ ≤ R := by
      rw [hn]; nlinarith [abs_nonneg t, hk.2]
    have h6 : ‖z‖ ^ 3 ≤ R ^ 3 * k ^ 3 := by
      rw [hn, mul_comm k, mul_pow]; gcongr
    calc ‖z‖ ^ 3 * Real.exp ‖z‖ ≤ (R ^ 3 * k ^ 3) * Real.exp R := by gcongr
      _ = _ := by ring

namespace Green
variable (Q : P.Green)

/-- `1 + X Y` is invertible if `1 + Y X` is. -/
theorem isUnit_one_add_mul_swap {A : Type*} [Ring A] {X Y : A} (h : IsUnit (1 + Y * X)) :
    IsUnit (1 + X * Y) := by
  obtain ⟨w, hw1, hw2⟩ := isUnit_iff_exists.1 h
  refine isUnit_iff_exists.2 ⟨1 - X * w * Y, ?_, ?_⟩
  · calc (1 + X * Y) * (1 - X * w * Y) = 1 + X * Y - X * ((1 + Y * X) * w) * Y := by noncomm_ring
      _ = 1 := by rw [hw1]; noncomm_ring
  · calc (1 - X * w * Y) * (1 + X * Y) = 1 + X * Y - X * (w * (1 + Y * X)) * Y := by noncomm_ring
      _ = 1 := by rw [hw2]; noncomm_ring

/-- Lower bound of the contrast. -/
theorem m_lower (P : Patch) : ∃ c : ℝ, 0 < c ∧ c ≤ 1 ∧ ∀ x, c - 1 ≤ P.m x := by
  have he := P.epsStar_pos
  have hd := P.δ_gt
  refine ⟨min 1 (min 1 (1 + P.δ) / P.epsStar), ?_, min_le_left _ _, fun x => ?_⟩
  · exact lt_min one_pos (div_pos (lt_min one_pos (by linarith)) he)
  · unfold m
    have : min 1 (1 + P.δ) / P.epsStar ≤ (1 + P.δ * P.D.indicator 1 x) / P.epsStar := by
      gcongr
      by_cases hx : x ∈ P.D <;> simp [hx]
    linarith [min_le_right 1 (min 1 (1 + P.δ) / P.epsStar)]

theorem re_inner_M (c : ℝ) (hc : ∀ x, c - 1 ≤ P.m x) (v : P.H) :
    (c - 1) * ‖v‖ ^ 2 ≤ (⟪Q.M v, v⟫_ℂ).re := by
  have h1 : ‖v‖ ^ 2 = ∫ x in P.Ω, ‖v x‖ ^ 2 := by
    have := congrArg Complex.re (inner_self_eq_norm_sq_to_K (𝕜 := ℂ) v)
    rw [L2.inner_def] at this
    have h2 := integral_re (𝕜 := ℂ) (L2.integrable_inner (𝕜 := ℂ) v v)
    simp only [inner_self_eq_norm_sq_to_K] at h2 this
    simp only [Complex.coe_algebraMap, RCLike.re_to_complex, ← Complex.ofReal_pow, Complex.ofReal_re] at h2 this
    rw [← this, ← h2]
  have h3 := integral_re (𝕜 := ℂ) (L2.integrable_inner (𝕜 := ℂ) (Q.M v) v)
  rw [h1, L2.inner_def, ← integral_const_mul]
  refine le_trans ?_ h3.le
  refine integral_mono_ae ?_ (L2.integrable_inner (𝕜 := ℂ) (Q.M v) v).re ?_
  · exact ((Lp.memLp v).integrable_norm_pow (by norm_num)).const_mul _
  · filter_upwards [Q.M_spec v] with x hx
    rw [hx, inner_smul_left, inner_self_eq_norm_sq_to_K, Complex.conj_ofReal]
    simp only [Complex.coe_algebraMap, RCLike.re_to_complex, ← Complex.ofReal_pow, ← Complex.ofReal_mul,
      Complex.ofReal_re]
    exact mul_le_mul_of_nonneg_right (hc x) (by positivity)

/-- A nonnegative operator has a symmetric square root. -/
theorem exists_symm_sqrt {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℂ F] [CompleteSpace F]
    (A : F →L[ℂ] F) (hA : 0 ≤ A) : ∃ S : F →L[ℂ] F, S * S = A ∧ ∀ v w : F, ⟪S v, w⟫_ℂ = ⟪v, S w⟫_ℂ :=
  ⟨CFC.sqrt A, CFC.sqrt_mul_sqrt_self A hA,
    (ContinuousLinearMap.nonneg_iff_isPositive.1 (CFC.sqrt_nonneg A)).isSymmetric⟩

theorem isUnit_static : IsUnit (1 - Q.G0 * Q.M) := by
  obtain ⟨c, hc0, hc1, hc⟩ := m_lower P
  obtain ⟨S, hSS, hSsa⟩ := exists_symm_sqrt (-Q.G0) Q.G0_nonneg
  have e1 : 1 - Q.G0 * Q.M = 1 + S * (S * Q.M) := by
    rw [← mul_assoc, hSS, neg_mul, sub_eq_add_neg]
  rw [e1]
  apply isUnit_one_add_mul_swap
  refine ContinuousLinearMap.isUnit_of_forall_le_norm_inner_map _ (c := ⟨c, hc0.le⟩) hc0 fun v => ?_
  have hle : ‖S v‖ ^ 2 ≤ ‖v‖ ^ 2 := by
    have h1 := (ContinuousLinearMap.le_def.1 Q.G0_le_one).re_inner_nonneg_left v
    have h2 : ⟪(-Q.G0) v, v⟫_ℂ = ⟪S v, S v⟫_ℂ := by
      rw [← hSS, _root_.mul_apply_eq_comp, hSsa]
    rw [_root_.sub_apply, inner_sub_left, h2, _root_.one_apply_eq_self,
      inner_self_eq_norm_sq_to_K, inner_self_eq_norm_sq_to_K] at h1
    simp only [Complex.coe_algebraMap, RCLike.re_to_complex, ← Complex.ofReal_pow, ← Complex.ofReal_sub,
      Complex.ofReal_re] at h1
    linarith
  have h3 : (⟪(1 + S * Q.M * S) v, v⟫_ℂ).re = ‖v‖ ^ 2 + (⟪Q.M (S v), S v⟫_ℂ).re := by
    rw [_root_.add_apply, inner_add_left, _root_.one_apply_eq_self,
      _root_.mul_apply_eq_comp, _root_.mul_apply_eq_comp, hSsa, inner_self_eq_norm_sq_to_K,
      Complex.add_re]
    simp only [Complex.coe_algebraMap, ← Complex.ofReal_pow, Complex.ofReal_re]
  refine le_trans ?_ (Complex.re_le_norm _)
  rw [h3]
  have h4 := re_inner_M Q c hc (S v)
  change ‖v‖ ^ 2 * c ≤ _
  nlinarith

theorem G0_symm (v w : P.H) : ⟪Q.G0 v, w⟫_ℂ = ⟪v, Q.G0 w⟫_ℂ := by
  have h := (ContinuousLinearMap.nonneg_iff_isPositive.1 Q.G0_nonneg).isSymmetric v w
  simpa using h

theorem M_symm (v w : P.H) : ⟪Q.M v, w⟫_ℂ = ⟪v, Q.M w⟫_ℂ := by
  rw [L2.inner_def, L2.inner_def]
  refine integral_congr_ae ?_
  filter_upwards [Q.M_spec v, Q.M_spec w] with x h1 h2
  rw [h1, h2, inner_smul_left, inner_smul_right, Complex.conj_ofReal]

theorem T0_apply (a : P.H) : Q.T0 ((1 - Q.G0 * Q.M) a) = Q.M a := by
  rw [T0, ← _root_.mul_apply_eq_comp, mul_assoc, Ring.inverse_mul_cancel _ Q.isUnit_static, mul_one]

theorem T0_symm (v w : P.H) : ⟪Q.T0 v, w⟫_ℂ = ⟪v, Q.T0 w⟫_ℂ := by
  have hs : ∀ v : P.H, ∃ a, (1 - Q.G0 * Q.M) a = v := fun v =>
    ⟨Ring.inverse (1 - Q.G0 * Q.M) v, by
      rw [← _root_.mul_apply_eq_comp, Ring.mul_inverse_cancel _ Q.isUnit_static]; rfl⟩
  obtain ⟨a, rfl⟩ := hs v
  obtain ⟨b, rfl⟩ := hs w
  rw [T0_apply, T0_apply]
  simp only [_root_.sub_apply, _root_.one_apply_eq_self, _root_.mul_apply_eq_comp,
    inner_sub_left, inner_sub_right, M_symm, G0_symm]

/-- The field `(∇²u - Δu) p`, which has no divergence. -/
def divFree (P : Patch) (p : C3) (x : E3) : C3 := P.hessVec p x - ((P.lap x : ℝ) : ℂ) • p

theorem toH_J (p : C3) : P.toH (P.J p)
    = ((P.α : ℝ) : ℂ) • P.toH (divFree P p) - ((P.c : ℝ) : ℂ) • P.toH (P.hessVec p) := by
  have hv : MemLp (divFree P p) 2 ((volume : Measure E3).restrict P.Ω) :=
    (P.memLp_hessVec p).sub (P.memLp_lap p)
  refine Lp.ext ?_
  filter_upwards [toH_ae_eq (P.memLp_J p), toH_ae_eq hv, toH_ae_eq (P.memLp_hessVec p),
    Lp.coeFn_sub (((P.α : ℝ) : ℂ) • P.toH (divFree P p)) (((P.c : ℝ) : ℂ) • P.toH (P.hessVec p)),
    Lp.coeFn_smul ((P.α : ℝ) : ℂ) (P.toH (divFree P p)),
    Lp.coeFn_smul ((P.c : ℝ) : ℂ) (P.toH (P.hessVec p))] with x a1 a2 a3 b1 b2 b3
  rw [b1, Pi.sub_apply, b2, b3, Pi.smul_apply, Pi.smul_apply, a1, a2, a3, J, divFree]
  have hc : ((P.c : ℝ) : ℂ) = ((P.α : ℝ) : ℂ) * (1 + ((P.f * P.c : ℝ) : ℂ)) := by
    have : P.c = P.α * (1 + P.f * P.c) := by
      have h := P.epsStar_pos.ne'
      rw [α, ← epsStar, div_mul_cancel₀ _ h]
    exact_mod_cast this
  rw [hc]
  module

theorem G0_J (p : C3) : Q.G0 (P.toH (P.J p)) = ((P.c : ℝ) : ℂ) • P.toH (P.hessVec p) := by
  have h := Q.G0_div p
  change Q.G0 (P.toH (divFree P p)) = 0 at h
  rw [toH_J, map_sub, map_smul, map_smul, h, Q.G0_grad]
  simp

/-- Multiplication of the static field by the contrast gives the excess polarization. -/
theorem m_static (p : C3) : ∀ᵐ x ∂((volume : Measure E3).restrict P.Ω),
    ((P.m x : ℝ) : ℂ) • (p + ((P.c : ℝ) : ℂ) • P.hessVec p x) = P.J p x := by
  have hD : ∀ᵐ x ∂(volume : Measure E3), x ∈ P.D → ∀ i j, P.U i j x = if i = j then -P.b else 0 := by
    rw [← ae_restrict_iff' P.D_meas, ae_all_iff]
    exact fun i => ae_all_iff.2 fun j => P.hess_D i j
  have he := P.epsStar_pos.ne'
  have hb := P.one_add_b_pos.ne'
  filter_upwards [ae_restrict_of_ae hD, ae_restrict_of_ae P.laplace,
    ae_restrict_mem P.Ω_open.measurableSet] with x h1 h2 hx
  have h2' : P.lap x = P.f * P.Ω.indicator 1 x - P.D.indicator 1 x := h2
  by_cases hd : x ∈ P.D
  · have hh : P.hessVec p x = ((-P.b : ℝ) : ℂ) • p := by
      ext i
      simp only [hessVec, PiLp.smul_apply, smul_eq_mul]
      rw [Finset.sum_eq_single i]
      · rw [h1 hd]; simp
      · intro j _ hj
        rw [h1 hd, ite_eq_right (Ne.symm hj)]; simp
      · simp
    have hr : P.m x * (1 - P.c * P.b) = P.α * (-(P.f - 1) + P.f * P.c * P.b) := by
      have hc : P.c * (1 + P.b * P.δ) = P.δ := div_mul_cancel₀ _ hb
      have hm : P.m x = (1 + P.δ - P.epsStar) / P.epsStar := by
        rw [m, Set.indicator_of_mem hd]; field_simp; simp
      rw [hm, α, div_mul_eq_mul_div, div_mul_eq_mul_div]
      congr 1
      rw [epsStar]
      linear_combination (-1 : ℝ) * hc
    rw [J, hh, h2', Set.indicator_of_mem hx, Set.indicator_of_mem hd]
    have hr' := congrArg (fun r : ℝ => (r : ℂ)) hr
    push_cast at hr'
    calc _ = (((P.m x : ℝ) : ℂ) * (1 - P.c * P.b)) • p := by push_cast; module
      _ = _ := by rw [hr']; simp only [Pi.one_apply]; push_cast; module
  · have hm : P.m x = -(P.f * P.α) := by
      rw [m, Set.indicator_of_notMem hd, α]
      field_simp
      rw [epsStar]; ring
    rw [J, h2', Set.indicator_of_mem hx, Set.indicator_of_notMem hd, hm]
    simp only [Pi.one_apply]
    push_cast
    module

/-- The exact static solution: a uniform applied field induces the excess polarization `J p`. -/
theorem T0_const (p : C3) : Q.T0 (P.const p) = P.toH (P.J p) := by
  have hM : Q.M (P.const p + ((P.c : ℝ) : ℂ) • P.toH (P.hessVec p)) = P.toH (P.J p) := by
    refine Lp.ext ?_
    filter_upwards [Q.M_spec (P.const p + ((P.c : ℝ) : ℂ) • P.toH (P.hessVec p)), m_static (P := P) p,
      toH_ae_eq (P.memLp_J p), toH_ae_eq (P := P) (g := fun _ => p) (memLp_patch_of_continuous (by fun_prop)),
      toH_ae_eq (P.memLp_hessVec p),
      Lp.coeFn_add (P.const p) (((P.c : ℝ) : ℂ) • P.toH (P.hessVec p)),
      Lp.coeFn_smul ((P.c : ℝ) : ℂ) (P.toH (P.hessVec p))] with x a1 a2 a3 a4 a5 b1 b2
    rw [a1, b1, Pi.add_apply, b2, Pi.smul_apply, const, a4, a5, a2, a3]
  have h := Q.T0_apply (P.const p + ((P.c : ℝ) : ℂ) • P.toH (P.hessVec p))
  rw [_root_.sub_apply, _root_.mul_apply_eq_comp, hM, G0_J,
    _root_.one_apply_eq_self, add_sub_cancel_right] at h
  exact h

theorem inverse_mul_of_isUnit {A : Type*} [Ring A] {a b : A} (ha : IsUnit a) (hb : IsUnit b) :
    Ring.inverse (a * b) = Ring.inverse b * Ring.inverse a := by
  obtain ⟨a, rfl⟩ := ha
  obtain ⟨b, rfl⟩ := hb
  rw [← Units.val_mul, Ring.inverse_unit, Ring.inverse_unit, Ring.inverse_unit, mul_inv_rev, Units.val_mul]

/-- First-order expansion of the inverse near the identity. -/
theorem inverse_one_sub_isBigO {A : Type*} [NormedRing A] [HasSummableGeomSeries A] :
    (fun t : A => Ring.inverse (1 - t) - (1 + t)) =O[𝓝 0] fun t => ‖t‖ ^ 2 := by
  have h := (NormedRing.inverse_add_norm_diff_nth_order (1 : Aˣ) 2).comp_tendsto
    (show Tendsto (fun t : A => -t) (𝓝 0) (𝓝 0) by simpa using (continuous_neg (G := A)).tendsto 0)
  refine (h.congr_left fun t => ?_).congr_right fun t => ?_
  · simp [Finset.sum_range_succ, sub_eq_add_neg]
  · simp

theorem T_expansion :
    (fun k : ℝ => Q.T k - Q.T0 - ((k ^ 2 : ℝ) : ℂ) • (Q.T0 * Q.G2 * Q.T0)) =O[𝓝[>] 0] fun k : ℝ => k ^ 3 := by
  have hpow : ∀ {a b : ℕ}, a ≤ b → (fun k : ℝ => k ^ b) =O[𝓝[>] 0] fun k : ℝ => k ^ a := fun h => by
    refine IsBigO.of_bound 1 ?_
    filter_upwards [Ioc_mem_nhdsGT (one_pos : (0 : ℝ) < 1)] with k hk
    rw [one_mul, Real.norm_of_nonneg (pow_nonneg hk.1.le _), Real.norm_of_nonneg (pow_nonneg hk.1.le _)]
    exact pow_le_pow_of_le_one hk.1.le hk.2 h
  have hD : (fun k : ℝ => Q.G k - Q.G0) =O[𝓝[>] 0] fun k : ℝ => k ^ 2 := by
    have h1 : (fun k : ℝ => ((k ^ 2 : ℝ) : ℂ) • Q.G2) =O[𝓝[>] 0] fun k : ℝ => k ^ 2 := by
      refine IsBigO.of_bound ‖Q.G2‖ (Eventually.of_forall fun k => ?_)
      rw [norm_smul, Complex.norm_real, mul_comm]
    refine ((Q.expansion.trans (hpow (by norm_num))).add h1).congr_left fun k => ?_
    abel
  have hT : (fun _ : ℝ => Q.T0) =O[𝓝[>] 0] fun _ : ℝ => (1 : ℝ) := isBigO_const_const _ one_ne_zero _
  have hX : (fun k : ℝ => (Q.G k - Q.G0) * Q.T0) =O[𝓝[>] 0] fun k : ℝ => k ^ 2 := by
    simpa using hD.mul hT
  have hX0 : Tendsto (fun k : ℝ => (Q.G k - Q.G0) * Q.T0) (𝓝[>] 0) (𝓝 0) := by
    refine hX.trans_tendsto (tendsto_nhdsWithin_of_tendsto_nhds ?_)
    simpa using (continuous_pow 2 : Continuous fun k : ℝ => k ^ 2).tendsto 0
  have hI' : (fun k : ℝ => Ring.inverse (1 - (Q.G k - Q.G0) * Q.T0) - (1 + (Q.G k - Q.G0) * Q.T0))
      =O[𝓝[>] 0] fun k : ℝ => k ^ 3 := by
    have h2 : (fun k : ℝ => ‖(Q.G k - Q.G0) * Q.T0‖ ^ 2) =O[𝓝[>] 0] fun k : ℝ => k ^ 3 := by
      refine IsBigO.trans ?_ (hpow (show 3 ≤ 4 by norm_num))
      refine (hX.norm_left.pow 2).congr_right fun k => ?_
      ring
    exact (inverse_one_sub_isBigO.comp_tendsto hX0).trans h2
  have h4 := (hT.mul Q.expansion).mul hT
  have h5 := hT.mul hI'
  simp only [one_mul, mul_one] at h4 h5
  have h3 := h5.add h4
  refine h3.congr' ?_ EventuallyEq.rfl
  filter_upwards [hX0.eventually (Metric.ball_mem_nhds _ one_pos)] with k hk
  have hu : IsUnit (1 - (Q.G k - Q.G0) * Q.T0) := isUnit_one_sub_of_norm_lt_one (by simpa using hk)
  have hK : 1 - Q.G k * Q.M = (1 - (Q.G k - Q.G0) * Q.T0) * (1 - Q.G0 * Q.M) := by
    have : Q.T0 * (1 - Q.G0 * Q.M) = Q.M := by
      rw [T0, mul_assoc, Ring.inverse_mul_cancel _ Q.isUnit_static, mul_one]
    rw [sub_mul 1, mul_assoc, this, one_mul, sub_mul]
    abel
  have hTk : Q.T k = Q.T0 * Ring.inverse (1 - (Q.G k - Q.G0) * Q.T0) := by
    rw [T, hK, inverse_mul_of_isUnit hu Q.isUnit_static, T0, mul_assoc]
  rw [hTk]
  simp only [mul_sub, sub_mul, mul_add, mul_one, mul_smul_comm, smul_mul_assoc, mul_assoc]
  abel

theorem integrable_of_bdd {g : E3 → ℝ} (hm : AEStronglyMeasurable g (volume : Measure E3)) (C : ℝ)
    (hb : ∀ x ∈ P.Ω, ‖g x‖ ≤ C) (h0 : ∀ x ∉ P.Ω, g x = 0) : Integrable g := by
  refine IntegrableOn.integrable_of_forall_notMem_eq_zero (s := P.Ω) ?_ h0
  refine Measure.integrableOn_of_bounded P.Ω_bounded.measure_lt_top.ne hm (M := C) ?_
  filter_upwards [ae_restrict_mem P.Ω_open.measurableSet] with x hx using hb x hx

theorem bdd_of_continuous {g : E3 → ℝ} (hg : Continuous g) : ∃ C, ∀ x ∈ P.Ω, ‖g x‖ ≤ C := by
  obtain ⟨C, hC⟩ := (P.Ω_bounded.isCompact_closure.image hg).isBounded.exists_norm_le
  exact ⟨C, fun x hx => hC _ ⟨x, subset_closure hx, rfl⟩⟩

theorem continuous_h (i : Fin 3) : Continuous (P.h i) := (P.grad_lip i).continuous

theorem h_zero (i : Fin 3) {x : E3} (hx : x ∉ P.Ω) : P.h i x = 0 := by
  have : IsLocalMin P.u x := Eventually.of_forall fun y => by
    rw [P.u_zero x hx]
    by_cases hy : y ∈ P.Ω
    · exact (P.u_pos y hy).le
    · exact (P.u_zero y hy).ge
  rw [h, this.fderiv_eq_zero]; rfl

theorem integrable_u_U (i j : Fin 3) : Integrable fun x => P.u x * P.U i j x := by
  obtain ⟨C, hC⟩ := bdd_of_continuous (P := P) P.u_C1.continuous
  refine integrable_of_bdd (P := P) ?_ (C * (P.L * ‖e j‖)) (fun x hx => ?_) (fun x hx => ?_)
  · exact P.u_C1.continuous.aestronglyMeasurable.mul
      (measurable_lineDeriv (continuous_h i)).aestronglyMeasurable
  · rw [norm_mul]
    exact mul_le_mul (hC x hx) (norm_lineDeriv_le_of_lipschitz ℝ (P.grad_lip i)) (norm_nonneg _)
      ((norm_nonneg _).trans (hC x hx))
  · rw [P.u_zero x hx, zero_mul]

theorem integrable_h_h (i j : Fin 3) : Integrable fun x => P.h i x * P.h j x := by
  have hc := (continuous_h (P := P) i).mul (continuous_h (P := P) j)
  obtain ⟨C, hC⟩ := bdd_of_continuous (P := P) hc
  exact integrable_of_bdd (P := P) hc.aestronglyMeasurable C hC fun x hx => by
    rw [h_zero i hx, zero_mul]

theorem sum_norm_sq (p : C3) (hp : ‖p‖ = 1) : ∑ i, p i * starRingEnd ℂ (p i) = 1 := by
  have h := inner_self_eq_norm_sq_to_K (𝕜 := ℂ) p
  rw [hp, PiLp.inner_apply] at h
  simp only [RCLike.inner_apply] at h
  rw [h]; simp

theorem inner_divFree_u (p : C3) (hp : ‖p‖ = 1) :
    ⟪P.toH (divFree P p), P.toH fun x => ((P.u x : ℝ) : ℂ) • p⟫_ℂ
      = ((∫ x, (∑ i, P.h i x ^ 2 - ‖∑ i, p i * ((P.h i x : ℝ) : ℂ)‖ ^ 2) : ℝ) : ℂ) := by
  have hv : MemLp (divFree P p) 2 ((volume : Measure E3).restrict P.Ω) :=
    (P.memLp_hessVec p).sub (P.memLp_lap p)
  have hsum := sum_norm_sq p hp
  have e1 : ⟪P.toH (divFree P p), P.toH fun x => ((P.u x : ℝ) : ℂ) • p⟫_ℂ
      = ∫ x in P.Ω, (∑ i, ∑ j, p i * starRingEnd ℂ (p j) * ((P.u x * P.U i j x : ℝ) : ℂ)
          - ∑ i, ((P.u x * P.U i i x : ℝ) : ℂ)) := by
    rw [L2.inner_def]
    refine integral_congr_ae ?_
    filter_upwards [toH_ae_eq hv, toH_ae_eq (P.memLp_u p)] with x h1 h2
    rw [h1, h2, PiLp.inner_apply]
    simp only [divFree, hessVec, lap, PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul, RCLike.inner_apply,
      map_sub, map_sum, map_mul, Complex.conj_ofReal]
    have : ∑ i, ((P.u x * P.U i i x : ℝ) : ℂ)
        = (∑ i, p i * starRingEnd ℂ (p i)) * ∑ i, ((P.u x * P.U i i x : ℝ) : ℂ) := by rw [hsum, one_mul]
    rw [this]
    simp only [Fin.sum_univ_three]
    push_cast
    ring
  have i1 : ∀ i j, Integrable fun x => p i * starRingEnd ℂ (p j) * ((P.u x * P.U i j x : ℝ) : ℂ) :=
    fun i j => (integrable_u_U i j).ofReal.const_mul _
  have i2 : ∀ i, Integrable fun x => ((P.u x * P.U i i x : ℝ) : ℂ) := fun i => (integrable_u_U i i).ofReal
  have i3 : ∀ i j, Integrable fun x => p i * starRingEnd ℂ (p j) * ((P.h i x * P.h j x : ℝ) : ℂ) :=
    fun i j => (integrable_h_h i j).ofReal.const_mul _
  have i4 : ∀ i, Integrable fun x => ((P.h i x * P.h i x : ℝ) : ℂ) := fun i => (integrable_h_h i i).ofReal
  have e2 : ∀ x, ((∑ i, P.h i x ^ 2 - ‖∑ i, p i * ((P.h i x : ℝ) : ℂ)‖ ^ 2 : ℝ) : ℂ)
      = ∑ i, ((P.h i x * P.h i x : ℝ) : ℂ)
        - ∑ i, ∑ j, p i * starRingEnd ℂ (p j) * ((P.h i x * P.h j x : ℝ) : ℂ) := by
    intro x
    rw [Complex.ofReal_sub, Complex.ofReal_pow, ← Complex.mul_conj']
    simp only [Fin.sum_univ_three, map_add, map_mul, Complex.conj_ofReal]
    push_cast
    ring
  rw [e1, setIntegral_eq_integral_of_forall_compl_eq_zero (fun x hx => by simp [P.u_zero x hx]),
    ← integral_complex_ofReal]
  simp only [e2]
  rw [integral_sub (integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => i1 i j)
      (integrable_finsetSum _ fun i _ => i2 i),
    integral_sub (integrable_finsetSum _ fun i _ => i4 i)
      (integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => i3 i j),
    integral_finsetSum _ (fun i _ => integrable_finsetSum _ fun j _ => i1 i j),
    integral_finsetSum _ (fun i _ => integrable_finsetSum _ fun j _ => i3 i j),
    integral_finsetSum _ (fun i _ => i2 i), integral_finsetSum _ (fun i _ => i4 i)]
  simp only [integral_finsetSum _ (fun j _ => i1 _ j), integral_finsetSum _ (fun j _ => i3 _ j),
    integral_const_mul, integral_complex_ofReal, P.integral_u_U]
  simp only [Fin.sum_univ_three]
  push_cast
  ring

/-- Quadratic form of the second-order Green operator at the excess polarization. -/
theorem G2_form (p : C3) (hp : ‖p‖ = 1) : ⟪P.toH (P.J p), Q.G2 (P.toH (P.J p))⟫_ℂ
    = ((P.α ^ 2 * ∫ x, (∑ i, P.h i x ^ 2 - ‖∑ i, p i * ((P.h i x : ℝ) : ℂ)‖ ^ 2) : ℝ) : ℂ) := by
  have h2 : Q.G2 (P.toH (P.J p)) = ((P.α : ℝ) : ℂ) • (P.toH (fun x => ((P.u x : ℝ) : ℂ) • p)
      + Q.G0 (P.toH fun x => ((P.u x : ℝ) : ℂ) • p)) := by
    have h := Q.G2_div p
    change Q.G2 (P.toH (divFree P p)) = _ at h
    rw [toH_J, map_sub, map_smul, map_smul, h, Q.G2_grad, smul_zero, sub_zero]
  have h3 : P.toH (P.J p) + Q.G0 (P.toH (P.J p)) = ((P.α : ℝ) : ℂ) • P.toH (divFree P p) := by
    rw [G0_J, toH_J, sub_add_cancel]
  rw [h2, inner_smul_right, inner_add_right, ← G0_symm, ← inner_add_left, h3, inner_smul_left,
    Complex.conj_ofReal, inner_divFree_u p hp]
  push_cast
  ring

end Green
end EighthPower.Patch
