import EighthPower.Defs
/-! Integrals over the patch: moments of the Hessian of `u` and of the excess polarization, energy. -/
open MeasureTheory Filter Topology Asymptotics
open scoped InnerProductSpace ComplexConjugate
noncomputable section
namespace EighthPower.Patch
variable (P : Patch)

theorem b_pos : 0 < P.b := by
  have := P.f_lt
  unfold b; linarith
theorem one_add_b_pos : 0 < 1 + P.b * P.δ := by
  have h1 := P.b_pos
  have h2 : P.b < 1 := by have := P.f_pos; unfold b; linarith
  nlinarith [P.δ_gt]

theorem one_add_bf_pos : 0 < 1 + (P.b + P.f) * P.δ := by
  have h1 : 0 < P.b + P.f := add_pos P.b_pos P.f_pos
  have h2 : P.b + P.f < 1 := by have := P.f_lt; unfold b; linarith
  nlinarith [P.δ_gt]

theorem epsStar_eq : P.epsStar = (1 + (P.b + P.f) * P.δ) / (1 + P.b * P.δ) := by
  have := P.one_add_b_pos.ne'
  unfold epsStar c
  rw [eq_div_iff this, add_mul, mul_assoc P.f, div_mul_cancel₀ _ this]
  ring
theorem epsStar_pos : 0 < P.epsStar := by
  rw [epsStar_eq]; exact div_pos P.one_add_bf_pos P.one_add_b_pos

theorem alpha_eq : P.α = P.δ / (1 + (P.b + P.f) * P.δ) := by
  have h1 := P.one_add_b_pos.ne'
  unfold α
  rw [epsStar_eq]
  unfold c
  exact div_div_div_cancel_right₀ h1 _ _
theorem alpha_ne : P.α ≠ 0 := by
  rw [alpha_eq]; exact div_ne_zero P.δ_ne P.one_add_bf_pos.ne'

theorem u_nonneg (x : E3) : 0 ≤ P.u x := by
  by_cases hx : x ∈ P.Ω
  · exact (P.u_pos x hx).le
  · exact (P.u_zero x hx).ge

theorem h_zero (i : Fin 3) (x : E3) (hx : x ∉ P.Ω) : P.h i x = 0 := by
  have : IsLocalMin P.u x := Eventually.of_forall fun y => by
    rw [P.u_zero x hx]; exact P.u_nonneg y
  simp [h, this.fderiv_eq_zero]

/-- A Lipschitz function has zero derivative almost everywhere on its zero set. -/
theorem ae_lineDeriv_zero {g : E3 → ℝ} {C : NNReal} (hg : LipschitzWith C g) (v : E3) :
    ∀ᵐ x ∂(volume : Measure E3), g x = 0 → lineDeriv ℝ g x v = 0 := by
  have habs : LipschitzWith (1 * C) (fun x => ‖g x‖) := lipschitzWith_one_norm.comp hg
  filter_upwards [habs.ae_lineDifferentiableAt v] with x hx h0
  have h1 : HasDerivAt (fun t : ℝ => ‖g (x + t • v)‖) (lineDeriv ℝ (fun x => ‖g x‖) x v) 0 :=
    hx.hasLineDerivAt
  have hmin : IsLocalMin (fun t : ℝ => ‖g (x + t • v)‖) 0 :=
    Eventually.of_forall fun t => by simp [h0]
  rw [hmin.hasDerivAt_eq_zero h1] at h1
  have h2 : HasDerivAt (fun t : ℝ => g (x + t • v)) 0 0 := by
    rw [hasDerivAt_iff_isLittleO] at h1 ⊢
    simp only [zero_smul, add_zero, h0, norm_zero, sub_zero, smul_zero] at h1 ⊢
    exact h1.norm_left.congr_left (fun t => by simp) |>.of_norm_left
  exact h2.deriv

theorem exists_ball : ∃ R : ℝ, 0 < R ∧ P.Ω ⊆ Metric.ball 0 R := by
  obtain ⟨R, hR⟩ := P.Ω_bounded.subset_ball 0
  exact ⟨max R 1, by positivity, hR.trans (Metric.ball_subset_ball (le_max_left _ _))⟩

/-- Integration by parts for a Lipschitz function vanishing outside the patch. -/
theorem ibp {g : E3 → ℝ} {C : NNReal} (hg : LipschitzWith C g) (h0 : ∀ x ∉ P.Ω, g x = 0)
    {w : E3 → ℝ} (hw : ContDiff ℝ 1 w) (v : E3) :
    ∫ x, w x * lineDeriv ℝ g x v = -∫ x, fderiv ℝ w x v * g x := by
  obtain ⟨R, hR, hΩ⟩ := P.exists_ball
  let φ : ContDiffBump (0 : E3) := ⟨R, R + 1, hR, by linarith⟩
  have hG : ContDiff ℝ 1 (fun x => φ x * w x) := φ.contDiff.mul hw
  have hGc : HasCompactSupport (fun x => φ x * w x) := φ.hasCompactSupport.mul_right
  obtain ⟨D, hD⟩ := hG.lipschitzWith_of_hasCompactSupport hGc (by simp)
  have key := hg.integral_lineDeriv_mul_eq (μ := volume) hD hGc v
  rw [← integral_neg]
  calc _ = ∫ x, lineDeriv ℝ g x v * (φ x * w x) := by
        apply integral_congr_ae
        filter_upwards [ae_lineDeriv_zero hg v] with x hx
        by_cases hxΩ : x ∈ P.Ω
        · rw [φ.one_of_mem_closedBall (Metric.ball_subset_closedBall (hΩ hxΩ))]; ring
        · simp [hx (h0 x hxΩ)]
    _ = _ := key
    _ = _ := by
        congr 1; ext x
        by_cases hxΩ : x ∈ P.Ω
        · have he : (fun x => φ x * w x) =ᶠ[𝓝 x] w := by
            filter_upwards [P.Ω_open.mem_nhds hxΩ] with y hy
            rw [φ.one_of_mem_closedBall (Metric.ball_subset_closedBall (hΩ hy)), one_mul]
          rw [((hG.differentiable (by simp)) x).lineDeriv_eq_fderiv, he.fderiv_eq]
          simp
        · simp [h0 x hxΩ]

theorem h_lip (i : Fin 3) : LipschitzWith P.L (P.h i) := P.grad_lip i

theorem u_support : HasCompactSupport P.u := by
  obtain ⟨R, -, hΩ⟩ := P.exists_ball
  exact HasCompactSupport.intro (isCompact_closedBall (0 : E3) R) fun x hx =>
    P.u_zero x fun h => hx (Metric.ball_subset_closedBall (hΩ h))

theorem h_support (i : Fin 3) : HasCompactSupport (P.h i) := by
  obtain ⟨R, -, hΩ⟩ := P.exists_ball
  exact HasCompactSupport.intro (isCompact_closedBall (0 : E3) R) fun x hx =>
    P.h_zero i x fun h => hx (Metric.ball_subset_closedBall (hΩ h))

theorem U_ae_zero (i j : Fin 3) : ∀ᵐ x ∂(volume : Measure E3), x ∉ P.Ω → P.U i j x = 0 := by
  filter_upwards [ae_lineDeriv_zero (P.h_lip i) (e j)] with x hx hn
  exact hx (P.h_zero i x hn)

theorem integral_mul_U {w : E3 → ℝ} (hw : ContDiff ℝ 1 w) (i j : Fin 3) :
    ∫ x, w x * P.U i j x = -∫ x, fderiv ℝ w x (e j) * P.h i x :=
  P.ibp (P.h_lip i) (P.h_zero i) hw (e j)

theorem integral_mul_h {w : E3 → ℝ} (hw : ContDiff ℝ 1 w) (i : Fin 3) :
    ∫ x, w x * P.h i x = -∫ x, fderiv ℝ w x (e i) * P.u x := by
  obtain ⟨C, hC⟩ := P.u_C1.lipschitzWith_of_hasCompactSupport P.u_support (by simp)
  rw [← P.ibp hC P.u_zero hw (e i)]
  congr 1; ext x
  rw [((P.u_C1.differentiable (by simp)) x).lineDeriv_eq_fderiv]; rfl

theorem U_meas (i j : Fin 3) : Measurable (P.U i j) := measurable_lineDeriv (P.h_lip i).continuous

theorem U_bound (i j : Fin 3) (x : E3) : ‖P.U i j x‖ ≤ P.L := by
  have := norm_lineDeriv_le_of_lipschitz ℝ (x₀ := x) (v := e j) (P.h_lip i)
  simpa [U, e] using this

theorem finite_Ω : (volume : Measure E3) P.Ω < ⊤ := P.Ω_bounded.measure_lt_top

instance : IsFiniteMeasure ((volume : Measure E3).restrict P.Ω) :=
  ⟨by simpa using P.finite_Ω⟩

theorem memLp_U (i j : Fin 3) (v : C3) :
    MemLp (fun x => ((P.U i j x : ℝ) : ℂ) • v) 2 ((volume : Measure E3).restrict P.Ω) := by
  refine MemLp.of_bound (C := P.L * ‖v‖) ?_ (Eventually.of_forall fun x => ?_)
  · exact ((Complex.measurable_ofReal.comp (P.U_meas i j)).smul_const v).aestronglyMeasurable
  · rw [norm_smul, Complex.norm_real]
    exact mul_le_mul_of_nonneg_right (P.U_bound i j x) (norm_nonneg v)

theorem integrable_mul_U {w : E3 → ℝ} (hw : Continuous w) (i j : Fin 3) :
    Integrable (fun x => w x * P.U i j x) := by
  obtain ⟨R, -, hΩ⟩ := P.exists_ball
  obtain ⟨C, hC⟩ := (isCompact_closedBall (0 : E3) R).exists_bound_of_continuousOn hw.continuousOn
  have h1 : IntegrableOn (fun x => w x * P.U i j x) P.Ω := by
    refine Measure.integrableOn_of_bounded (M := C * P.L) P.finite_Ω.ne
      (hw.measurable.mul (P.U_meas i j)).aestronglyMeasurable ?_
    filter_upwards [ae_restrict_mem P.Ω_open.measurableSet] with x hx
    have h2 := hC x (Metric.ball_subset_closedBall (hΩ hx))
    rw [norm_mul]
    exact mul_le_mul h2 (P.U_bound i j x) (norm_nonneg _) ((norm_nonneg _).trans h2)
  refine h1.integrable_of_ae_notMem_eq_zero ?_
  filter_upwards [P.U_ae_zero i j] with x hx hn
  simp [hx hn]

theorem hessVec_eq (p : C3) :
    P.hessVec p = fun x => ∑ i, ∑ j, ((P.U i j x : ℝ) : ℂ) • EuclideanSpace.single i (p j) := by
  ext x k
  fin_cases k <;> simp [hessVec, Fin.sum_univ_three]

theorem memLp_hessVec (p : C3) : MemLp (P.hessVec p) 2 ((volume : Measure E3).restrict P.Ω) := by
  rw [hessVec_eq]
  exact memLp_finsetSum _ fun i _ => memLp_finsetSum _ fun j _ => P.memLp_U i j _
theorem memLp_lap (p : C3) :
    MemLp (fun x => ((P.lap x : ℝ) : ℂ) • p) 2 ((volume : Measure E3).restrict P.Ω) := by
  have : (fun x => ((P.lap x : ℝ) : ℂ) • p) = fun x => ∑ i, ((P.U i i x : ℝ) : ℂ) • p := by
    ext1 x; simp only [lap, Complex.ofReal_sum, Finset.sum_smul]
  rw [this]
  exact memLp_finsetSum _ fun i _ => P.memLp_U i i p
theorem memLp_J (p : C3) : MemLp (P.J p) 2 ((volume : Measure E3).restrict P.Ω) := by
  have := ((P.memLp_lap p).neg.sub ((P.memLp_hessVec p).const_smul ((P.f * P.c : ℝ) : ℂ))).const_smul
    ((P.α : ℝ) : ℂ)
  convert this using 1
  ext1 x
  simp [J]

/-- First two moments of the Hessian. -/
theorem integral_U (i j : Fin 3) : ∫ x, P.U i j x = 0 := by
  simpa using P.integral_mul_U (w := fun _ => 1) contDiff_const i j

theorem integral_h (i : Fin 3) : ∫ x, P.h i x = 0 := by
  simpa using P.integral_mul_h (w := fun _ => 1) contDiff_const i

theorem inner_e (d : E3) (j : Fin 3) : ⟪d, e j⟫_ℝ = d j := by
  simp [e, EuclideanSpace.inner_single_right]

theorem fderiv_inner (d x v : E3) : fderiv ℝ (fun x : E3 => ⟪d, x⟫_ℝ) x v = ⟪d, v⟫_ℝ := by
  have : HasFDerivAt (fun x : E3 => ⟪d, x⟫_ℝ) (innerSL ℝ d) x := (innerSL ℝ d).hasFDerivAt
  rw [this.fderiv]; rfl

theorem integral_inner_U (d : E3) (i j : Fin 3) : ∫ x : E3, ⟪d, x⟫_ℝ * P.U i j x = 0 := by
  rw [P.integral_mul_U (w := fun x => ⟪d, x⟫_ℝ) (contDiff_const.inner ℝ contDiff_id) i j]
  simp_rw [fderiv_inner, integral_const_mul, integral_h]
  simp

theorem integral_coord_U (k i j : Fin 3) : ∫ x : E3, x k * P.U i j x = 0 := by
  have := P.integral_inner_U (e k) i j
  simpa [e, EuclideanSpace.inner_single_left] using this
theorem integral_sq_U (d : E3) (i j : Fin 3) :
    ∫ x : E3, ⟪d, x⟫_ℝ ^ 2 * P.U i j x = 2 * d i * d j * ∫ x, P.u x := by
  rw [P.integral_mul_U (w := fun x => ⟪d, x⟫_ℝ ^ 2) ((contDiff_const.inner ℝ contDiff_id).pow 2) i j]
  have h1 (x : E3) : fderiv ℝ (fun x : E3 => ⟪d, x⟫_ℝ ^ 2) x (e j) = 2 * d j * ⟪d, x⟫_ℝ := by
    have : HasFDerivAt (fun x : E3 => ⟪d, x⟫_ℝ) (innerSL ℝ d) x := (innerSL ℝ d).hasFDerivAt
    rw [(this.pow 2).fderiv]
    simp [inner_e]; ring
  simp_rw [h1, mul_assoc, integral_const_mul]
  rw [P.integral_mul_h (w := fun x => ⟪d, x⟫_ℝ) (contDiff_const.inner ℝ contDiff_id) i]
  simp_rw [fderiv_inner, inner_e, integral_const_mul]
  ring

/-- Constant vectors in the expansion of `J p` in the entries of the Hessian. -/
def JC (p : C3) (i j : Fin 3) : C3 :=
  ((P.α : ℝ) : ℂ) • (-(if i = j then p else 0)
    - ((P.f * P.c : ℝ) : ℂ) • EuclideanSpace.single i (p j))

theorem J_eq (p : C3) (x : E3) : P.J p x = ∑ i, ∑ j, ((P.U i j x : ℝ) : ℂ) • P.JC p i j := by
  ext k
  fin_cases k <;> simp [J, JC, lap, hessVec, Fin.sum_univ_three] <;> ring

theorem integrable_smul_U {w : E3 → ℝ} (hw : Continuous w) (i j : Fin 3) (v : C3) :
    Integrable (fun x => ((w x * P.U i j x : ℝ) : ℂ) • v) :=
  (P.integrable_mul_U hw i j).ofReal.smul_const v

theorem smul_J_eq (w : E3 → ℝ) (p : C3) (x : E3) : ((w x : ℝ) : ℂ) • P.J p x
    = ∑ i, ∑ j, ((w x * P.U i j x : ℝ) : ℂ) • P.JC p i j := by
  simp only [J_eq, Finset.smul_sum, smul_smul, Complex.ofReal_mul]

theorem integrable_smul_J {w : E3 → ℝ} (hw : Continuous w) (p : C3) :
    Integrable (fun x => ((w x : ℝ) : ℂ) • P.J p x) := by
  simp_rw [smul_J_eq]
  exact integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ =>
    P.integrable_smul_U hw i j _

theorem integral_smul_J {w : E3 → ℝ} (hw : Continuous w) (p : C3) :
    ∫ x in P.Ω, ((w x : ℝ) : ℂ) • P.J p x
      = ∑ i, ∑ j, ((∫ x, w x * P.U i j x : ℝ) : ℂ) • P.JC p i j := by
  have h0 : ∀ᵐ x ∂(volume : Measure E3), x ∉ P.Ω → ((w x : ℝ) : ℂ) • P.J p x = 0 := by
    filter_upwards [ae_all_iff.2 fun i => ae_all_iff.2 fun j => P.U_ae_zero i j] with x hx hn
    simp [J_eq, fun i j => hx i j hn]
  rw [setIntegral_eq_integral_of_ae_compl_eq_zero h0]
  simp_rw [smul_J_eq]
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ =>
    P.integrable_smul_U hw i j _]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [integral_finsetSum _ fun j _ => P.integrable_smul_U hw i j _]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [integral_smul_const, integral_complex_ofReal]

/-- The excess polarization has no dipole moment and no first moment. -/
theorem integral_J (p : C3) : ∫ x in P.Ω, P.J p x = 0 := by
  have := P.integral_smul_J (w := fun _ => 1) continuous_const p
  simpa [integral_U] using this
theorem integral_first_J (s : E3) (p : C3) :
    ∫ x in P.Ω, ((⟪s, x⟫_ℝ : ℝ) : ℂ) • P.J p x = 0 := by
  rw [P.integral_smul_J (w := fun x => ⟪s, x⟫_ℝ) (by fun_prop) p]
  simp [integral_inner_U]
theorem integral_second_J (d : E3) (hd : ‖d‖ = 1) (p : C3) (hp : ‖p‖ = 1)
    (hdp : ∑ i, ((d i : ℝ) : ℂ) * p i = 0) :
    ∫ x in P.Ω, ((⟪d, x⟫_ℝ ^ 2 : ℝ) : ℂ) * ⟪p, P.J p x⟫_ℂ
      = ((-(2 * P.α * ∫ x, P.u x) : ℝ) : ℂ) := by
  have hw : Continuous fun x : E3 => ⟪d, x⟫_ℝ ^ 2 := by fun_prop
  have h1 := P.integral_smul_J hw p
  have h2 := integral_inner (𝕜 := ℂ) (P.integrable_smul_J hw p).integrableOn p (μ := volume.restrict P.Ω)
  simp_rw [inner_smul_right] at h2
  rw [h2, h1]
  simp_rw [integral_sq_U]
  have hd' : ((d 0 : ℝ) : ℂ) ^ 2 + ((d 1 : ℝ) : ℂ) ^ 2 + ((d 2 : ℝ) : ℂ) ^ 2 = 1 := by
    have := EuclideanSpace.real_norm_sq_eq d
    rw [hd, Fin.sum_univ_three] at this
    norm_cast; linarith
  have hp' : ⟪p, p⟫_ℂ = 1 := by rw [inner_self_eq_norm_sq_to_K, hp]; simp
  simp only [PiLp.inner_apply, RCLike.inner_apply, Fin.sum_univ_three] at hp'
  have hdp' : ((d 0 : ℝ) : ℂ) * p 0 + ((d 1 : ℝ) : ℂ) * p 1 + ((d 2 : ℝ) : ℂ) * p 2 = 0 := by
    simpa [Fin.sum_univ_three] using hdp
  simp only [JC, PiLp.inner_apply, RCLike.inner_apply, Fin.sum_univ_three]
  simp
  set S : ℂ := ((∫ x, P.u x : ℝ) : ℂ)
  linear_combination
    (-2 * S * P.α * (p 0 * (starRingEnd ℂ) (p 0) + p 1 * (starRingEnd ℂ) (p 1)
      + p 2 * (starRingEnd ℂ) (p 2))) * hd' + (-2 * S * P.α) * hp'
    - 2 * S * P.α * P.f * P.c * (d 0 * (starRingEnd ℂ) (p 0) + d 1 * (starRingEnd ℂ) (p 1)
      + d 2 * (starRingEnd ℂ) (p 2)) * hdp'

theorem integral_u_U (i j : Fin 3) : ∫ x, P.u x * P.U i j x = -∫ x, P.h i x * P.h j x := by
  rw [P.integral_mul_U P.u_C1 i j]
  congr 2; ext x
  exact mul_comm _ _
theorem memLp_u (p : C3) :
    MemLp (fun x => ((P.u x : ℝ) : ℂ) • p) 2 ((volume : Measure E3).restrict P.Ω) := by
  have hc : Continuous fun x => ((P.u x : ℝ) : ℂ) • p :=
    (Complex.continuous_ofReal.comp P.u_C1.continuous).smul continuous_const
  refine (hc.memLp_of_hasCompactSupport ?_).restrict _
  exact (P.u_support.comp_left (g := fun t : ℝ => (t : ℂ)) (by simp)).smul_right

theorem u_integrable : Integrable P.u :=
  P.u_C1.continuous.integrable_of_hasCompactSupport P.u_support
theorem integral_u_pos : 0 < ∫ x, P.u x := by
  obtain ⟨x, hx⟩ := P.Ω_nonempty
  exact P.u_C1.continuous.integral_pos_of_hasCompactSupport_nonneg_ne_zero P.u_support P.u_nonneg
    (P.u_pos x hx).ne'

theorem integrable_hh (i j : Fin 3) : Integrable fun x => P.h i x * P.h j x :=
  ((P.h_lip i).continuous.mul (P.h_lip j).continuous).integrable_of_hasCompactSupport
    (P.h_support i).mul_right
theorem energy_le : ∫ x, ∑ i, P.h i x ^ 2 ≤ (1 - P.f) * ∫ x, P.u x := by
  have h1 : ∫ x, ∑ i, P.h i x ^ 2 = -∫ x, P.u x * P.lap x := by
    simp only [lap, Finset.mul_sum, pow_two]
    rw [integral_finsetSum _ fun i _ => P.integrable_hh i i,
      integral_finsetSum _ fun i _ => P.integrable_mul_U P.u_C1.continuous i i,
      ← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun i _ => by rw [integral_u_U, neg_neg]
  have h2 : Integrable fun x => P.u x * P.lap x := by
    simp only [lap, Finset.mul_sum]
    exact integrable_finsetSum _ fun i _ => P.integrable_mul_U P.u_C1.continuous i i
  rw [h1, ← integral_neg, ← integral_const_mul]
  refine integral_mono_ae h2.neg (P.u_integrable.const_mul _) ?_
  filter_upwards [P.laplace] with x hx
  have h3 : P.lap x = P.f * P.Ω.indicator 1 x - P.D.indicator 1 x := hx
  have h4 := P.u_nonneg x
  have hf := P.f_lt
  simp only [h3]
  by_cases hΩ : x ∈ P.Ω
  · by_cases hD : x ∈ P.D
    · simp [hΩ, hD]; nlinarith
    · simp [hΩ, hD]; nlinarith
  · simp [P.u_zero x hΩ]

/-- Average of the forward and backward amplitudes, Eq. (Beven) of the note. -/
def Beven (p : C3) : ℝ :=
  2 * P.α * (∫ x, P.u x)
    + P.α ^ 2 * (∫ x, (∑ i, P.h i x ^ 2 - ‖∑ i, p i * ((P.h i x : ℝ) : ℂ)‖ ^ 2))
theorem Beven_ne_zero (p : C3) (hp : ‖p‖ = 1) : P.Beven p ≠ 0 := by
  have hS := P.integral_u_pos
  have hE := P.energy_le
  have hcs (x : E3) : ‖∑ i, p i * ((P.h i x : ℝ) : ℂ)‖ ^ 2 ≤ ∑ i, P.h i x ^ 2 := by
    have h1 : ‖∑ i, p i * ((P.h i x : ℝ) : ℂ)‖ ≤ ∑ i, ‖p i‖ * |P.h i x| :=
      (norm_sum_le _ _).trans_eq (by simp)
    have h2 := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun i => ‖p i‖) (fun i => |P.h i x|)
    have h3 : ∑ i, ‖p i‖ ^ 2 = 1 := by rw [← EuclideanSpace.norm_sq_eq, hp]; norm_num
    simp only [h3, sq_abs, one_mul] at h2
    exact (pow_le_pow_left₀ (norm_nonneg _) h1 2).trans h2
  have hi1 : Integrable fun x => ∑ i, P.h i x ^ 2 := by
    simp only [pow_two]
    exact integrable_finsetSum _ fun i _ => P.integrable_hh i i
  have hc : Continuous fun x => ‖∑ i, p i * ((P.h i x : ℝ) : ℂ)‖ ^ 2 := by
    have := fun i => (P.h_lip i).continuous
    fun_prop
  have hi2 : Integrable fun x => ‖∑ i, p i * ((P.h i x : ℝ) : ℂ)‖ ^ 2 :=
    hi1.mono' hc.aestronglyMeasurable (Eventually.of_forall fun x => by
      rw [Real.norm_of_nonneg (by positivity)]; exact hcs x)
  set I := ∫ x, (∑ i, P.h i x ^ 2 - ‖∑ i, p i * ((P.h i x : ℝ) : ℂ)‖ ^ 2) with hI
  have hI0 : 0 ≤ I := integral_nonneg fun x => sub_nonneg.2 (hcs x)
  have hI1 : I ≤ (1 - P.f) * ∫ x, P.u x :=
    (integral_mono (hi1.sub hi2) hi1 fun x => sub_le_self _ (sq_nonneg _)).trans hE
  have hB : P.Beven p = 2 * P.α * (∫ x, P.u x) + P.α ^ 2 * I := rfl
  rw [hB]
  set S := ∫ x, P.u x
  have hq := P.one_add_bf_pos
  have hα : P.α * (1 + (P.b + P.f) * P.δ) = P.δ := by
    rw [alpha_eq]; exact div_mul_cancel₀ _ hq.ne'
  rcases lt_or_gt_of_ne P.δ_ne with hδ | hδ
  · have ha : P.α < 0 := by rw [alpha_eq]; exact div_neg_of_neg_of_pos hδ hq
    have h2 : 0 < 2 + P.α * (1 - P.f) := by
      have : (2 + P.α * (1 - P.f)) * (1 + (P.b + P.f) * P.δ)
          = 2 + (5 + P.f) / 3 * P.δ := by
        have hb : P.b = (1 - P.f) / 3 := rfl
        rw [add_mul, mul_right_comm, hα, hb]; ring
      have h3 : 0 < 2 + (5 + P.f) / 3 * P.δ := by nlinarith [P.δ_gt, P.f_pos, P.f_lt]
      exact pos_of_mul_pos_left (this ▸ h3) hq.le
    have h4 : P.α ^ 2 * I ≤ P.α ^ 2 * ((1 - P.f) * S) :=
      mul_le_mul_of_nonneg_left hI1 (sq_nonneg _)
    have h5 : P.α * S * (2 + P.α * (1 - P.f)) < 0 :=
      mul_neg_of_neg_of_pos (mul_neg_of_neg_of_pos ha hS) h2
    apply ne_of_lt
    nlinarith
  · have ha : 0 < P.α := by rw [alpha_eq]; exact div_pos hδ hq
    have : 0 < 2 * P.α * S := mul_pos (by linarith) hS
    have := mul_nonneg (sq_nonneg P.α) hI0
    linarith

end EighthPower.Patch
