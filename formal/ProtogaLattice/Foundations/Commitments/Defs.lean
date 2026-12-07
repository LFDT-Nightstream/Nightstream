import ProtogaLattice.Foundations.Norms.Norm
import Mathlib.Algebra.MvPolynomial.Rename
import Mathlib.Data.Matrix.Basic

/-!
# The relations of Definitions 4, 5 and 6

Paper: Definition 4 (`pow_i`, line 280), Definition 5 (lines 294–302) and Definition 6
(lines 326–330).

Representation:

* the constraint map is one polynomial per row, `f : Fin n → MvPolynomial (Fin m_RP ⊕ Fin m) R`,
  and `f(x_RP, w)` is evaluation at `Sum.elim x_RP w`. Definition 5's fresh relation has no
  `x_RP`, so there `f : Fin n → MvPolynomial (Fin m) R`;
* rows are numbered `0, …, n − 1` and `β ∈ R^t`. `pow β i` is entry `i` of `⊗_ℓ (1, β_ℓ)`: the
  product of the `β_ℓ` over the bits `ℓ` set in `i`. The paper's `pow_1` is `pow β 0 = 1`;
* commitments are named `cm` (Section 2.6), since the paper's `t` is also `⌈log n⌉`;
* norm bounds use the vector norm `NormModel.vecNorm`, the paper's ℓ∞ norm.

Definition 6 does not exclude the slack `s = 0`. With `s = 0` the bound `‖s w‖ ≤ B` holds for
every `w` (ERR-PGL-012, `foldRel_zero_slack`, `accRel_zero_slack`). The definitions follow the
paper; `FoldRel` and `AccRel` are therefore the weakest reading of the extraction relations.
-/

namespace ProtogaLattice.Relations

open ProtogaLattice.Math MvPolynomial Matrix

/-- Definition 4: `pow_i(β)`, entry `i` of `⊗_ℓ (1, β_ℓ)`. -/
def pow {R : Type*} [CommRing R] {t : ℕ} (β : Fin t → R) (i : ℕ) : R :=
  ∏ l : Fin t, if i.testBit l then β l else 1

/-- `pow_i` commutes with ring maps, such as evaluating a seed `β + X δ⃗` at `X = α`. -/
theorem pow_map {R S : Type*} [CommRing R] [CommRing S] (φ : R →+* S) {t : ℕ} (β : Fin t → R)
    (i : ℕ) : φ (pow β i) = pow (fun l => φ (β l)) i := by
  simp only [pow, map_prod]
  exact Finset.prod_congr rfl fun l _ => by split_ifs <;> simp

/-- Definition 6: a fresh instance `(t, x_RP)`. -/
structure FoldInst (R : Type*) (κ mRP : ℕ) where
  cm : Fin κ → R
  x : Fin mRP → R

/-- Definition 6: an accumulator instance `(t, x_RP, β, e)`. -/
structure AccInst (R : Type*) (κ mRP t : ℕ) where
  cm : Fin κ → R
  x : Fin mRP → R
  β : Fin t → R
  e : R

/-- Definition 6: a relaxed witness `(w, s)`, an opening `w` with slack `s`. -/
structure RelWit (R : Type*) (m : ℕ) where
  w : Fin m → R
  s : R

variable {R : Type*} [CommRing R] {κ m mRP n t : ℕ}

/-- Definition 5: the fresh relation `Ξ_{f,n,B}`. -/
def FreshRel (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin m) R)
    (B : ℕ) (cm : Fin κ → R) (w : Fin m → R) : Prop :=
  A *ᵥ w = cm ∧ N.vecNorm w ≤ B ∧ ∀ i, eval w (f i) = 0

/-- Definition 6: the relaxed fresh relation `Ξ^fold_{f,n,B,ϱ}`. -/
def FoldRel (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R) (B ϱ : ℕ) (inst : FoldInst R κ mRP)
    (wit : RelWit R m) : Prop :=
  N.opNorm wit.s ≤ ϱ ∧ A *ᵥ wit.w = inst.cm ∧ N.vecNorm (wit.s • wit.w) ≤ B ∧
    ∀ i, eval (Sum.elim inst.x wit.w) (f i) = 0

/-- Definition 6: the relaxed accumulator relation `Ξ^acc_{f,n,B,ϱ}`. -/
def AccRel (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R) (B ϱ : ℕ) (inst : AccInst R κ mRP t)
    (wit : RelWit R m) : Prop :=
  N.opNorm wit.s ≤ ϱ ∧ A *ᵥ wit.w = inst.cm ∧ N.vecNorm (wit.s • wit.w) ≤ B ∧
    ∑ i : Fin n, pow inst.β i * eval (Sum.elim inst.x wit.w) (f i) = inst.e

/-- `Ξ_{f,n,B} ⊆ Ξ^fold_{f,n,B,1}` with an empty `x_RP` and slack `1`: Definition 7's
completeness direction when the range proof adds nothing. -/
theorem freshRel_foldRel {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R}
    {f : Fin n → MvPolynomial (Fin m) R} {B : ℕ} {cm : Fin κ → R} {w : Fin m → R}
    (h : FreshRel N A f B cm w) :
    FoldRel N A (fun i => rename Sum.inr (f i)) B 1 ⟨cm, Fin.elim0⟩ ⟨w, 1⟩ := by
  obtain ⟨hA, hB, hf⟩ := h
  exact ⟨N.opNorm_one_le, hA, by rwa [one_smul], fun i => by simpa [eval_rename] using hf i⟩

theorem vecNorm_zero_smul_le (N : NormModel R) (w : Fin m → R) (B : ℕ) :
    N.vecNorm ((0 : R) • w) ≤ B :=
  N.vecNorm_le_iff.mpr fun i => by simp [N.norm_zero]

/-- ERR-PGL-012: Definition 6 admits the slack `s = 0`, and then `‖s w‖ ≤ B` holds for every `w`.
So every opening of `t` that satisfies `f` lies in `Ξ^fold_{B,ϱ}` with slack `0`, for every bound
`B` and every `ϱ ≥ ‖0‖_op`, whatever its norm. Equation (1) gives `‖0‖_op = 0` in `R_q`.
`NormModel` has no law for `‖0‖_op`, so it is a hypothesis here. -/
theorem foldRel_zero_slack {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} {B ϱ : ℕ} {inst : FoldInst R κ mRP}
    {w : Fin m → R} (hϱ : N.opNorm 0 ≤ ϱ) (hA : A *ᵥ w = inst.cm)
    (hf : ∀ i, eval (Sum.elim inst.x w) (f i) = 0) : FoldRel N A f B ϱ inst ⟨w, 0⟩ :=
  ⟨hϱ, hA, vecNorm_zero_smul_le N w B, hf⟩

/-- ERR-PGL-012 for accumulators: every opening of `t` that satisfies the accumulator equation lies
in `Ξ^acc_{B,ϱ}` with slack `0`, for every bound `B` and every `ϱ ≥ ‖0‖_op`. -/
theorem accRel_zero_slack {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} {B ϱ : ℕ} {inst : AccInst R κ mRP t}
    {w : Fin m → R} (hϱ : N.opNorm 0 ≤ ϱ) (hA : A *ᵥ w = inst.cm)
    (he : ∑ i : Fin n, pow inst.β i * eval (Sum.elim inst.x w) (f i) = inst.e) :
    AccRel N A f B ϱ inst ⟨w, 0⟩ :=
  ⟨hϱ, hA, vecNorm_zero_smul_le N w B, he⟩

end ProtogaLattice.Relations
