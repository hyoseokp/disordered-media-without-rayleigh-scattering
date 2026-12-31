import Mathlib

/-!
Finite patch of particles in a matched exterior: data of the obstacle problem, the volume integral
equation of Maxwell's equations, and the scattering cross section.
-/

open MeasureTheory Filter Topology Asymptotics
open scoped InnerProductSpace ComplexConjugate

noncomputable section

namespace EighthPower

/-- Physical space. -/
abbrev E3 := EuclideanSpace ℝ (Fin 3)
/-- Complex field vectors. -/
abbrev C3 := EuclideanSpace ℂ (Fin 3)

/-- Cartesian unit vector. -/
def e (i : Fin 3) : E3 := EuclideanSpace.single i 1

/-- Solution of the obstacle problem for a finite set of sites. The fields are the properties of the
minimizer `u`: it is `C^{1,1}`, positive exactly on the bounded set `Ω`, has the Hessian `-b I` with
`b = (1-f)/3` in the particles `D`, and `Δu = f` on `Ω` outside `D`. -/
structure Patch where
  f : ℝ
  δ : ℝ
  f_pos : 0 < f
  f_lt : f < 1
  δ_gt : -1 < δ
  δ_ne : δ ≠ 0
  Ω : Set E3
  D : Set E3
  Ω_nonempty : Ω.Nonempty
  Ω_bounded : Bornology.IsBounded Ω
  D_meas : MeasurableSet D
  D_sub : D ⊆ Ω
  u : E3 → ℝ
  u_C1 : ContDiff ℝ 1 u
  u_pos : ∀ x ∈ Ω, 0 < u x
  u_zero : ∀ x ∉ Ω, u x = 0
  L : NNReal
  grad_lip : ∀ i, LipschitzWith L (fun x => fderiv ℝ u x (e i))
  hess_D : ∀ i j, ∀ᵐ x ∂(volume.restrict D),
    lineDeriv ℝ (fun y => fderiv ℝ u y (e i)) x (e j) = if i = j then -((1 - f) / 3) else 0
  laplace : ∀ᵐ x ∂(volume : Measure E3),
    ∑ i, lineDeriv ℝ (fun y => fderiv ℝ u y (e i)) x (e i)
      = f * Ω.indicator 1 x - D.indicator 1 x

namespace Patch
variable (P : Patch)

theorem Ω_open : IsOpen P.Ω := by
  have h : P.Ω = {x | P.u x ≠ 0} := by
    ext x
    exact ⟨fun hx => (P.u_pos x hx).ne', fun hx => by_contra fun hn => hx (P.u_zero x hn)⟩
  rw [h]
  exact isOpen_ne_fun P.u_C1.continuous continuous_const

def b : ℝ := (1 - P.f) / 3
/-- Gradient of `u`. -/
def h (i : Fin 3) (x : E3) : ℝ := fderiv ℝ P.u x (e i)
/-- Hessian of `u` (exists almost everywhere, by Rademacher's theorem). -/
def U (i j : Fin 3) (x : E3) : ℝ := lineDeriv ℝ (P.h i) x (e j)
def lap (x : E3) : ℝ := ∑ i, P.U i i x
def c : ℝ := P.δ / (1 + P.b * P.δ)
/-- Permittivity of the exterior, equal to the effective permittivity. -/
def epsStar : ℝ := 1 + P.f * P.c
def α : ℝ := P.c / P.epsStar
/-- Relative permittivity contrast `ε/ε⋆ - 1` in the patch. -/
def m (x : E3) : ℝ := (1 + P.δ * P.D.indicator 1 x) / P.epsStar - 1

/-- Square integrable complex fields on the patch. -/
abbrev H := Lp C3 2 ((volume : Measure E3).restrict P.Ω)

open Classical in
/-- The element of `H` given by a function (zero if it is not square integrable). -/
def toH (g : E3 → C3) : P.H :=
  if hg : MemLp g 2 ((volume : Measure E3).restrict P.Ω) then hg.toLp g else 0

/-- Plane wave `w exp(i k s·x)` on the patch. -/
def wave (k : ℝ) (s : E3) (w : C3) : P.H :=
  P.toH fun x => Complex.exp (Complex.I * ((k * ⟪s, x⟫_ℝ : ℝ) : ℂ)) • w

/-- The gradient field `(∇²u) p`. -/
def hessVec (p : C3) (x : E3) : C3 :=
  WithLp.toLp 2 fun i => ∑ j, ((P.U i j x : ℝ) : ℂ) * p j

/-- The static excess polarization `J p`, with `J = α (-Δu I - f c ∇²u)`. -/
def J (p : C3) (x : E3) : C3 :=
  ((P.α : ℝ) : ℂ) • (-((P.lap x : ℝ) : ℂ) • p - ((P.f * P.c : ℝ) : ℂ) • P.hessVec p x)

/-- The operators of the volume integral equation. `M` is the multiplication by the contrast, `G k` the
restriction of the outgoing dyadic Green operator `k² + ∇∇·` to the patch. The fields state the
properties of the Green operator that the proof uses. -/
structure Green where
  M : P.H →L[ℂ] P.H
  M_spec : ∀ v : P.H, ∀ᵐ x ∂((volume : Measure E3).restrict P.Ω), M v x = ((P.m x : ℝ) : ℂ) • v x
  G : ℝ → P.H →L[ℂ] P.H
  G0 : P.H →L[ℂ] P.H
  G2 : P.H →L[ℂ] P.H
  /-- `-G0` is the compression of the projection onto longitudinal fields. -/
  G0_nonneg : 0 ≤ -G0
  G0_le_one : -G0 ≤ 1
  /-- The gradient of the compactly supported function `p·∇u` is longitudinal. -/
  G0_grad : ∀ p : C3, G0 (P.toH (P.hessVec p)) = -P.toH (P.hessVec p)
  /-- The field `(∇²u - Δu) p` has no divergence. -/
  G0_div : ∀ p : C3, G0 (P.toH fun x => P.hessVec p x - ((P.lap x : ℝ) : ℂ) • p) = 0
  /-- Low-frequency expansion of the Green operator in operator norm. -/
  expansion : (fun k : ℝ => G k - G0 - ((k ^ 2 : ℝ) : ℂ) • G2) =O[𝓝[>] 0] fun k : ℝ => k ^ 3
  /-- `G2` vanishes on the gradient of the compactly supported function `p·∇u`. -/
  G2_grad : ∀ p : C3, G2 (P.toH (P.hessVec p)) = 0
  /-- `G2` inverts `-Δ` on fields without divergence: `(∇²u - Δu) p` is mapped to the transverse part
  of `u p`. -/
  G2_div : ∀ p : C3, G2 (P.toH fun x => P.hessVec p x - ((P.lap x : ℝ) : ℂ) • p)
    = P.toH (fun x => ((P.u x : ℝ) : ℂ) • p) + G0 (P.toH fun x => ((P.u x : ℝ) : ℂ) • p)

namespace Green
variable {P} (Q : P.Green)

/-- `T k` maps the incident field to the polarization `m E`, by `E = E_inc + G k (m E)`. -/
def T (k : ℝ) : P.H →L[ℂ] P.H := Q.M * Ring.inverse (1 - Q.G k * Q.M)
def T0 : P.H →L[ℂ] P.H := Q.M * Ring.inverse (1 - Q.G0 * Q.M)

/-- `∫ exp(-i k s·x) m E dx` for the incident wave `p exp(i k d·x)`. -/
def moment (d : E3) (p : C3) (k : ℝ) (s : E3) : C3 :=
  ∫ x in P.Ω, Complex.exp (-Complex.I * ((k * ⟪s, x⟫_ℝ : ℝ) : ℂ)) • (Q.T k (P.wave k d p)) x

/-- Projection perpendicular to the direction `s`. -/
def transverse (s : E3) (v : C3) : C3 :=
  WithLp.toLp 2 fun i => v i - ((s i : ℝ) : ℂ) * ∑ j, ((s j : ℝ) : ℂ) * v j

/-- Far-field amplitude. -/
def farField (d : E3) (p : C3) (k : ℝ) (s : E3) : C3 :=
  ((k ^ 2 / (4 * Real.pi) : ℝ) : ℂ) • transverse s (Q.moment d p k s)

/-- Total scattering cross section. -/
def crossSection (d : E3) (p : C3) (k : ℝ) : ℝ :=
  ∫ s : Metric.sphere (0 : E3) 1, ‖Q.farField d p k s‖ ^ 2 ∂(volume : Measure E3).toSphere

end Green
end Patch
end EighthPower
