import ProtogaLattice.Spec.CCS.Encoding.Coeff
import ProtogaLattice.Proofs.Folding.PGLFold.Seed
import ProtogaLattice.Foundations.Commitments.Homog
import PGLToMathlib.Algebra.MvPolynomial.SchwartzZippel

/-!
# DR-015: the accumulator with a carried point

Decision record: `paper/decisions/DR-015-merged-sumcheck.md`, sections 1 and 3. Paper: Definition 6
(lines 326–330) of `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`, with
`x_RP := Y`.

Setting as in `Spec.CCS.Encoding.Coeff`: `K = ℤ_q`, a `ℤ_q`-algebra `R`, an extension `E` with basis
`bE`, and a CCS over `ℤ_q` with as many rows as columns, `{0,1}^{ℓ₁}`, so that a position `j` is a
witness entry `w_{pos j}` and a matrix row. Column `0` is the constant.

* `ringValAt pos u w b` is value `b` with the slack: `u` for the constant column, `w_{pos b}`
  otherwise. `claimLVal cs l u w j` is `L_l(u, w)_j`: `w_{pos j}` for `l = 0`, and
  `(M_{l−1} w′)_j` with `w′_0 = u` for `l ≥ 1`, DR-015's `L_l` with its matrices numbered from `0`.
* `pointRow r i u Y w` is the claim row `(l, a)`, `i = νl + a`, at the carried point `r`:
  `∑_j coord_a(eq(r, j)) L_l(u, w)_j − Y_i`. `pointRows_eq_zero_iff`: the `ν` rows of claim `l`
  vanish exactly when `Y_l = ∑_j eq(r, j) L_l(u, w)_j` in `R ⊗ E`.
* The rows are linear in `(u, Y, w)` (`pointRow_add`, `pointRow_smul`) with no constant term
  (`pointRow_zero`). They are DR-001's homogenized rows of degree `1`: `pointRowPoly r i` has total
  degree at most `1` (`totalDegree_pointRowPoly_le`), and its homogenization at `(u, Y, w)` is
  `pointRow r i u Y w` (`eval_homogenize_pointRowPoly`).
* `PointAccRel` is the relation `A w = cm`, `‖w‖ ≤ γ` and `∑_i pow_i(β) row^r_i(u, Y, w) = e`. Its
  equation is DR-001's `HAccEq` for the rows `pointRowPoly r` at `d = 1` (`pointAccEq_iff`), and
  the all-zero accumulator holds at `w = 0` (`pointAccRel_zero`).
* `σ`'s lemma (section 3): with `σ⃗ = (σ, σ², σ⁴, …)`, `pow_i(σ⃗) = σ^i` (`pow_sigma`). If
  `∑_{i<n} σ^i v_i = 0` for `n` values of `σ` from a sampling set, every `v_i` is zero
  (`eq_zero_of_sigma`); if some `v_i ≠ 0`, at most `n − 1` values of `σ` give zero
  (`card_sigma_zeros_le`). `eq_zero_of_pow_seed` does not fit: it varies two challenges.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

section Homog

variable {R : Type*} [CommRing R] {σ : Type*}

/-- A polynomial of total degree at most `1` homogenizes to `f^h(u, ω) = u f(0) + (f(ω) − f(0))`. -/
theorem eval_homogenize_one_of_totalDegree_le {f : MvPolynomial σ R} (hf : f.totalDegree ≤ 1)
    (u : R) (ω : σ → R) :
    eval (Option.elim' u ω) (homogenize 1 f) = u * eval 0 f + (eval ω f - eval 0 f) := by
  have hsum := congrArg (eval ω) (sum_homogeneousComponent_of_le hf)
  rw [sum_range_succ, sum_range_one, map_add, homogeneousComponent_zero, eval_C] at hsum
  have h0 : eval 0 f = f.coeff 0 := by rw [eval_zero, constantCoeff_eq]
  rw [eval_homogenize, sum_range_succ, sum_range_one, homogeneousComponent_zero, eval_C, h0]
  linear_combination hsum

end Homog

section Rows

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {E : Type*} [Field E]
  [Algebra (ZMod q) E] {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E) {ℓ₁ m s : ℕ}
  (pos : (Fin ℓ₁ → Bool) ≃ Fin m)

/-- Value `b` with the slack `u`: `u` for the constant column, and `w_{pos b}` otherwise. -/
def ringValAt (u : R) (w : Fin m → R) (b : Fin ℓ₁ → Bool) : R :=
  if b = (fun _ => false) then u else w (pos b)

theorem ringValAt_one (w : Fin m → R) : ringValAt pos 1 w = ringValCoeff pos w :=
  rfl

theorem ringValAt_add (u u' : R) (w w' : Fin m → R) (b : Fin ℓ₁ → Bool) :
    ringValAt pos (u + u') (w + w') b = ringValAt pos u w b + ringValAt pos u' w' b := by
  unfold ringValAt
  split_ifs <;> simp

theorem ringValAt_smul (c u : R) (w : Fin m → R) (b : Fin ℓ₁ → Bool) :
    ringValAt pos (c * u) (c • w) b = c * ringValAt pos u w b := by
  unfold ringValAt
  split_ifs <;> simp

theorem ringValAt_zero (b : Fin ℓ₁ → Bool) : ringValAt pos (0 : R) 0 b = 0 := by
  unfold ringValAt
  split_ifs <;> simp

/-- `L_l(u, w)_j`: `w_{pos j}` for `l = 0`, and `(M_{l−1} w′)_j = ∑_b M_{l−1}(j, b) w′_b` with
`w′_0 = u` for `l ≥ 1`. -/
noncomputable def claimLVal (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (l : Fin (s + 1)) (u : R)
    (w : Fin m → R) (j : Fin ℓ₁ → Bool) : R :=
  Fin.cases (w (pos j)) (fun l' => ∑ b, algebraMap (ZMod q) R (cs.M l' j b) * ringValAt pos u w b) l

theorem claimLVal_zero_idx (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (u : R) (w : Fin m → R)
    (j : Fin ℓ₁ → Bool) : claimLVal pos cs 0 u w j = w (pos j) :=
  rfl

theorem claimLVal_succ (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (l : Fin s) (u : R) (w : Fin m → R)
    (j : Fin ℓ₁ → Bool) :
    claimLVal pos cs l.succ u w j = ∑ b, algebraMap (ZMod q) R (cs.M l j b) * ringValAt pos u w b :=
  rfl

theorem claimLVal_add (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (l : Fin (s + 1)) (u u' : R)
    (w w' : Fin m → R) (j : Fin ℓ₁ → Bool) :
    claimLVal pos cs l (u + u') (w + w') j =
      claimLVal pos cs l u w j + claimLVal pos cs l u' w' j := by
  refine Fin.cases ?_ (fun l => ?_) l
  · simp [claimLVal_zero_idx]
  · simp only [claimLVal_succ, ringValAt_add, mul_add, sum_add_distrib]

theorem claimLVal_smul (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (l : Fin (s + 1)) (c u : R)
    (w : Fin m → R) (j : Fin ℓ₁ → Bool) :
    claimLVal pos cs l (c * u) (c • w) j = c * claimLVal pos cs l u w j := by
  refine Fin.cases ?_ (fun l => ?_) l
  · simp [claimLVal_zero_idx]
  · simp only [claimLVal_succ, ringValAt_smul, mul_sum]
    exact sum_congr rfl fun b _ => by ring

theorem claimLVal_zero (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (l : Fin (s + 1)) (j : Fin ℓ₁ → Bool) :
    claimLVal pos cs l (0 : R) 0 j = 0 := by
  refine Fin.cases ?_ (fun l => ?_) l
  · simp [claimLVal_zero_idx]
  · simp only [claimLVal_succ, ringValAt_zero, mul_zero, sum_const_zero]

/-- DR-015's claim row `(l, a)` at the carried point `r`, numbered `i = νl + a`:
`row^r_{l,a}(u, Y, w) = ∑_j coord_a(eq(r, j)) L_l(u, w)_j − Y_i`. -/
noncomputable def pointRow (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (i : Fin ((s + 1) * ν)) (u : R) (Y : Fin ((s + 1) * ν) → R) (w : Fin m → R) : R :=
  ∑ j, algebraMap (ZMod q) R (bE.repr (eqVal (cube j) r) (finProdFinEquiv.symm i).2) *
    claimLVal pos cs (finProdFinEquiv.symm i).1 u w j - Y i

theorem pointRow_add (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E) (i : Fin ((s + 1) * ν))
    (u u' : R) (Y Y' : Fin ((s + 1) * ν) → R) (w w' : Fin m → R) :
    pointRow bE pos cs r i (u + u') (Y + Y') (w + w') =
      pointRow bE pos cs r i u Y w + pointRow bE pos cs r i u' Y' w' := by
  simp only [pointRow, claimLVal_add, mul_add, sum_add_distrib, Pi.add_apply]
  ring

theorem pointRow_smul (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E) (i : Fin ((s + 1) * ν))
    (c u : R) (Y : Fin ((s + 1) * ν) → R) (w : Fin m → R) :
    pointRow bE pos cs r i (c * u) (c • Y) (c • w) = c * pointRow bE pos cs r i u Y w := by
  simp only [pointRow, claimLVal_smul, Pi.smul_apply, smul_eq_mul, mul_sub, mul_sum]
  congr 1
  exact sum_congr rfl fun j _ => by ring

/-- The rows have no constant term. -/
theorem pointRow_zero (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E) (i : Fin ((s + 1) * ν)) :
    pointRow bE pos cs r i (0 : R) 0 0 = 0 := by
  simp only [pointRow, claimLVal_zero, mul_zero, sum_const_zero, Pi.zero_apply, sub_zero]

/-- The fold's combination: the rows at `ω_0 + c ω_1` are the rows at `ω_0` plus `c` times those
at `ω_1`. -/
theorem pointRow_add_smul (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (i : Fin ((s + 1) * ν)) (c u u' : R) (Y Y' : Fin ((s + 1) * ν) → R) (w w' : Fin m → R) :
    pointRow bE pos cs r i (u + c * u') (Y + c • Y') (w + c • w') =
      pointRow bE pos cs r i u Y w + c * pointRow bE pos cs r i u' Y' w' := by
  rw [pointRow_add, pointRow_smul]

theorem pointRow_affine (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E) (i : Fin ((s + 1) * ν))
    (u : R) (Y : Fin ((s + 1) * ν) → R) (w : Fin m → R) :
    pointRow bE pos cs r i u Y w = u * pointRow bE pos cs r i 1 0 0 +
      (pointRow bE pos cs r i 1 Y w - pointRow bE pos cs r i 1 0 0) := by
  have h1 := pointRow_add_smul bE pos cs r i u 0 1 Y 0 w 0
  have h2 := pointRow_add_smul bE pos cs r i 1 1 0 0 Y 0 w
  simp only [zero_add, mul_one, smul_zero, add_zero, one_mul, one_smul] at h1 h2
  rw [h1, h2]
  ring

/-! ## The rows as DR-001's homogenized rows of degree `1` -/

/-- `L_l(1, w)_j` as a polynomial in `(Y, w)`: the constant column is the constant `1`. -/
noncomputable def claimLPoly {mx : ℕ} (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (l : Fin (s + 1))
    (j : Fin ℓ₁ → Bool) : MvPolynomial (Fin mx ⊕ Fin m) R :=
  Fin.cases (X (Sum.inr (pos j)))
    (fun l' => ∑ b, C (algebraMap (ZMod q) R (cs.M l' j b)) * ringValPolyCoeff pos b) l

theorem eval_claimLPoly {mx : ℕ} (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (l : Fin (s + 1))
    (j : Fin ℓ₁ → Bool) (Y : Fin mx → R) (w : Fin m → R) :
    eval (Sum.elim Y w) (claimLPoly pos cs l j) = claimLVal pos cs l 1 w j := by
  refine Fin.cases ?_ (fun l => ?_) l
  · simp [claimLPoly, claimLVal_zero_idx]
  · simp only [claimLPoly, Fin.cases_succ, claimLVal_succ, map_sum, eval_mul, eval_C,
      eval_ringValPolyCoeff, ringValAt_one]

theorem totalDegree_claimLPoly_le {mx : ℕ} (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (l : Fin (s + 1))
    (j : Fin ℓ₁ → Bool) : (claimLPoly (R := R) (mx := mx) pos cs l j).totalDegree ≤ 1 := by
  refine Fin.cases ?_ (fun l => ?_) l
  · exact MvPolynomial.totalDegree_X_le _
  · exact totalDegree_finsetSum_le fun b _ => (totalDegree_mul _ _).trans
      (by rw [totalDegree_C, zero_add]; exact totalDegree_ringValPolyCoeff_le pos b)

/-- The claim row `(l, a)` at `r` before homogenization, as a polynomial in `(Y, w)` of degree
`1`: `∑_j coord_a(eq(r, j)) L_l(1, w)_j − Y_i`. -/
noncomputable def pointRowPoly (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (i : Fin ((s + 1) * ν)) : MvPolynomial (Fin ((s + 1) * ν) ⊕ Fin m) R :=
  ∑ j, C (algebraMap (ZMod q) R (bE.repr (eqVal (cube j) r) (finProdFinEquiv.symm i).2)) *
    claimLPoly pos cs (finProdFinEquiv.symm i).1 j - X (Sum.inl i)

theorem eval_pointRowPoly (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (i : Fin ((s + 1) * ν)) (Y : Fin ((s + 1) * ν) → R) (w : Fin m → R) :
    eval (Sum.elim Y w) (pointRowPoly bE pos cs r i) = pointRow bE pos cs r i 1 Y w := by
  simp only [pointRowPoly, pointRow, map_sub, map_sum, eval_mul, eval_C, eval_claimLPoly, eval_X,
    Sum.elim_inl]

theorem totalDegree_pointRowPoly_le (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (i : Fin ((s + 1) * ν)) : (pointRowPoly (R := R) bE pos cs r i).totalDegree ≤ 1 :=
  (totalDegree_sub _ _).trans (max_le (totalDegree_finsetSum_le fun j _ =>
    (totalDegree_mul _ _).trans (by
      rw [totalDegree_C, zero_add]
      exact totalDegree_claimLPoly_le pos cs _ j)) (MvPolynomial.totalDegree_X_le _))

/-- The homogenized row at `(u, Y, w)` is `row^r_i(u, Y, w)`. -/
theorem eval_homogenize_pointRowPoly (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (i : Fin ((s + 1) * ν)) (u : R) (Y : Fin ((s + 1) * ν) → R) (w : Fin m → R) :
    eval (Option.elim' u (Sum.elim Y w)) (homogenize 1 (pointRowPoly bE pos cs r i)) =
      pointRow bE pos cs r i u Y w := by
  have h0 : (0 : Fin ((s + 1) * ν) ⊕ Fin m → R) =
      Sum.elim (0 : Fin ((s + 1) * ν) → R) (0 : Fin m → R) := funext fun v => by
    cases v <;> rfl
  rw [eval_homogenize_one_of_totalDegree_le (totalDegree_pointRowPoly_le bE pos cs r i), h0,
    eval_pointRowPoly, eval_pointRowPoly, pointRow_affine bE pos cs r i u Y w]

/-- The `ν` rows of claim `l` vanish exactly when `Y_l = ∑_j eq(r, j) L_l(u, w)_j` in `R ⊗ E`,
with `Y_l = ∑_a e_a Y_{νl+a}` lifted to `E[X]`. -/
theorem pointRows_eq_zero_iff [Fact q.Prime] {D : ℕ} (cr : CoeffRep q R D)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E) (l : Fin (s + 1)) (u : R)
    (Y : Fin ((s + 1) * ν) → R) (w : Fin m → R) :
    (∀ a, pointRow bE pos cs r (finProdFinEquiv (l, a)) u Y w = 0) ↔
      liftECoeff cr bE (fun a => Y (finProdFinEquiv (l, a))) =
        ringEval (fun j => cr.rep (claimLVal pos cs l u w j)) r := by
  rw [liftECoeff_eq_ringEval_iff]
  refine forall_congr' fun a => ?_
  rw [pointRow, Equiv.symm_apply_apply, sub_eq_zero, eq_comm]

/-! ## The accumulator relation -/

/-- DR-015 section 1: an accumulator instance `(cm, r, Y, β, e, u)`, with the carried point
`r ∈ E^{ℓ₁}` and the claims `Y` at `r`, claim `l` in the coordinates `Y_{νl+a}`. -/
structure PointAccInst (R E : Type*) (κ ℓ₁ n t : ℕ) where
  cm : Fin κ → R
  r : Fin ℓ₁ → E
  Y : Fin n → R
  β : Fin t → R
  e : R
  u : R

/-- The instance as DR-001's homogenized accumulator for the fold, with `x_RP := Y`. -/
def PointAccInst.toHAcc {κ n t : ℕ} (inst : PointAccInst R E κ ℓ₁ n t) : HAccInst R κ n t :=
  ⟨⟨inst.cm, inst.Y, inst.β, inst.e⟩, inst.u⟩

/-- DR-015's accumulator relation: `A w = cm`, `‖w‖ ≤ γ` and
`∑_i pow_i(β) row^r_i(u, Y, w) = e`, for the rows of the CCS `cs`. -/
def PointAccRel {κ t : ℕ} (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (γ : ℕ) (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
    (w : Fin m → R) : Prop :=
  A *ᵥ w = inst.cm ∧ N.vecNorm w ≤ γ ∧
    ∑ i : Fin ((s + 1) * ν), pow inst.β i * pointRow bE pos cs inst.r i inst.u inst.Y w = inst.e

/-- The relation's equation is DR-001's homogenized equation for the rows `pointRowPoly r` at
`d = 1`. -/
theorem pointAccEq_iff {κ t : ℕ} (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t) (w : Fin m → R) :
    (∑ i : Fin ((s + 1) * ν), pow inst.β i * pointRow bE pos cs inst.r i inst.u inst.Y w =
      inst.e) ↔
      HAccEq (pointRowPoly bE pos cs inst.r) 1 inst.toHAcc w := by
  simp only [HAccEq, PointAccInst.toHAcc, eval_homogenize_pointRowPoly]

/-- The all-zero accumulator, with any carried point, holds at `w = 0`. -/
theorem pointAccRel_zero {κ t : ℕ} (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (γ : ℕ) (r : Fin ℓ₁ → E) :
    PointAccRel bE pos N A cs γ (⟨0, r, 0, 0, 0, 0⟩ : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t) 0 :=
  ⟨Matrix.mulVec_zero A, N.vecNorm_le_iff.mpr fun _ => by simp [N.norm_zero],
    by simp only [pointRow_zero, mul_zero, sum_const_zero]⟩

end Rows

/-! ## `σ`'s lemma -/

section Sigma

variable {R : Type*} [CommRing R]

/-- `pow_i(σ⃗) = σ^i` for `σ⃗ = (σ, σ², σ⁴, …, σ^{2^{t−1}})` and `i < 2^t`. -/
theorem pow_sigma (σ : R) :
    ∀ {t i : ℕ}, i < 2 ^ t → pow (fun l : Fin t => σ ^ 2 ^ (l : ℕ)) i = σ ^ i
  | 0, i, hi => by
    obtain rfl : i = 0 := by simpa using hi
    simp [Relations.pow]
  | t + 1, i, hi => by
    by_cases hit : i < 2 ^ t
    · rw [pow_castSucc_of_lt _ hit]
      exact pow_sigma σ hit
    · obtain ⟨i', rfl⟩ : ∃ i', i = 2 ^ t + i' := ⟨i - 2 ^ t, by omega⟩
      have hi' : i' < 2 ^ t := by rw [pow_succ] at hi; omega
      rw [pow_two_pow_add _ hi']
      simp only [Fin.val_castSucc, Fin.val_last]
      rw [pow_sigma σ hi', ← pow_add, add_comm]

/-- `∑_i pow_i(σ⃗) v_i = ∑_i σ^i v_i` for `n ≤ 2^t` rows. -/
theorem sum_pow_sigma {t n : ℕ} (hn : n ≤ 2 ^ t) (σ : R) (v : Fin n → R) :
    ∑ i : Fin n, pow (fun l : Fin t => σ ^ 2 ^ (l : ℕ)) i * v i = ∑ i : Fin n, σ ^ (i : ℕ) * v i :=
  sum_congr rfl fun i _ => by rw [pow_sigma σ (i.isLt.trans_le hn)]

/-- `σ`'s lemma: if `∑_{i<n} σ^i v_i = 0` for every `σ` of a sampling set with at least `n`
elements, every `v_i` is zero (Vandermonde). -/
theorem eq_zero_of_sigma {S : Finset R} (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R)
    {n : ℕ} (hn : n ≤ S.card) {v : Fin n → R} (h : ∀ σ ∈ S, ∑ i : Fin n, σ ^ (i : ℕ) * v i = 0)
    (i : Fin n) : v i = 0 := by
  set p : Polynomial R := ∑ i : Fin n, Polynomial.C (v i) * Polynomial.X ^ (i : ℕ)
  have hp : p = 0 := by
    refine Polynomial.eq_zero_of_eval_eq_zero hS ?_ fun σ hσ => ?_
    · refine lt_of_le_of_lt (Polynomial.natDegree_sum_le_of_forall_le _ _ fun i _ =>
        (Polynomial.natDegree_C_mul_X_pow_le _ _).trans (Nat.le_sub_one_of_lt i.isLt)) ?_
      have := i.isLt
      omega
    · rw [← h σ hσ]
      simp only [p, Polynomial.eval_finsetSum, Polynomial.eval_mul, Polynomial.eval_C,
        Polynomial.eval_pow, Polynomial.eval_X, mul_comm]
  have hi := congrArg (AddMonoidAlgebra.coeff · (i : ℕ)) hp
  simp only [p, Polynomial.finsetSum_coeff, Polynomial.coeff_C_mul_X_pow, Fin.val_inj,
    sum_ite_eq, mem_univ, ite_true, Polynomial.coeff_zero] at hi
  exact hi

/-- `σ`'s lemma counted: if some `v_{i₀} ≠ 0`, at most `n − 1` elements `σ` of a sampling set give
`∑_{i<n} σ^i v_i = 0`. -/
theorem card_sigma_zeros_le [DecidableEq R] {S : Finset R}
    (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) {n : ℕ} {v : Fin n → R}
    {i₀ : Fin n} (hv : v i₀ ≠ 0) : #{σ ∈ S | ∑ i : Fin n, σ ^ (i : ℕ) * v i = 0} ≤ n - 1 := by
  set p : Polynomial R := ∑ i : Fin n, Polynomial.C (v i) * Polynomial.X ^ (i : ℕ)
  have hp : p ≠ 0 := fun h => hv (by
    have hi := congrArg (AddMonoidAlgebra.coeff · (i₀ : ℕ)) h
    simpa only [p, Polynomial.finsetSum_coeff, Polynomial.coeff_C_mul_X_pow, Fin.val_inj,
      Finset.sum_ite_eq, mem_univ, ite_true, Polynomial.coeff_zero] using hi)
  have hdeg : p.natDegree ≤ n - 1 := Polynomial.natDegree_sum_le_of_forall_le _ _ fun i _ =>
    (Polynomial.natDegree_C_mul_X_pow_le _ _).trans (Nat.le_sub_one_of_lt i.isLt)
  refine le_trans (card_le_card fun σ hσ => ?_) ((Polynomial.card_roots_le_natDegree hS hp).trans
    hdeg)
  rw [mem_filter] at hσ ⊢
  refine ⟨hσ.1, ?_⟩
  rw [← hσ.2]
  simp only [p, Polynomial.eval_finsetSum, Polynomial.eval_mul, Polynomial.eval_C,
    Polynomial.eval_pow, Polynomial.eval_X, mul_comm]

end Sigma

end ProtogaLattice.Protocols
