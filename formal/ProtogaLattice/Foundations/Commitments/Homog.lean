import ProtogaLattice.Foundations.Polynomials.Homog
import ProtogaLattice.Foundations.Commitments.Defs

/-!
# The homogenized accumulator relation of DR-001

DR-001 item 2 (`paper/decisions/DR-001-homogenized-fold.md`), next to Definition 6 (lines 326–330)
of `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

The accumulator instance gains a ring element `u` (`HAccInst`). Its equation becomes
`∑_i pow_i(β) f_i^h(u, x_RP, w) = e` (`HAccEq`), where `f_i^h = homogenize d f_i` and
`(u, x_RP, w)` is the point `Option.elim' u (Sum.elim x_RP w)`. `HAccRel` is Definition 6's
`Ξ^acc_{f,n,B,ϱ}` with that equation. Fresh instances keep Definition 6's `Ξ^fold`. Their `u` is
`1` implicitly, and `f^h(1, ·) = f` (`eval_homogenize_one`). At `u = 1` the homogenized relation is
Definition 6's `Ξ^acc` (`hAccRel_one_iff`).
-/

namespace ProtogaLattice.Relations

open ProtogaLattice.Math MvPolynomial Matrix

/-- DR-001 item 2: an accumulator instance `(t, x_RP, u, β, e)`. -/
structure HAccInst (R : Type*) (κ mRP t : ℕ) extends AccInst R κ mRP t where
  u : R

variable {R : Type*} [CommRing R] {κ m mRP n t : ℕ}

/-- DR-001 item 2: the accumulator equation `∑_i pow_i(β) f_i^h(u, x_RP, w) = e`, with
`f_i^h = homogenize d f_i`. -/
def HAccEq (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R) (d : ℕ) (inst : HAccInst R κ mRP t)
    (w : Fin m → R) : Prop :=
  ∑ i : Fin n, pow inst.β i * eval (Option.elim' inst.u (Sum.elim inst.x w)) (homogenize d (f i)) =
    inst.e

/-- DR-001 item 2: Definition 6's relaxed accumulator relation with the homogenized equation. -/
def HAccRel (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R) (d B ϱ : ℕ) (inst : HAccInst R κ mRP t)
    (wit : RelWit R m) : Prop :=
  N.opNorm wit.s ≤ ϱ ∧ A *ᵥ wit.w = inst.cm ∧ N.vecNorm (wit.s • wit.w) ≤ B ∧
    HAccEq f d inst wit.w

/-- With `deg f_i ≤ d`, an accumulator with `u = 1` is in the homogenized relation exactly when it
is in Definition 6's `Ξ^acc`. -/
theorem hAccRel_one_iff {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} {d B ϱ : ℕ} (hdeg : ∀ i, (f i).totalDegree ≤ d)
    (inst : AccInst R κ mRP t) (wit : RelWit R m) :
    HAccRel N A f d B ϱ ⟨inst, 1⟩ wit ↔ AccRel N A f B ϱ inst wit := by
  simp only [HAccRel, HAccEq, AccRel, eval_homogenize_one (hdeg _)]

end ProtogaLattice.Relations
