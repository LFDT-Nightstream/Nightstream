import ProtogaLattice.Foundations.Sumcheck.Protocol
import Mathlib.Data.Int.Interval
import Mathlib.Data.ZMod.ValMinAbs
import Mathlib.Algebra.Field.ZMod
import Mathlib.Algebra.MvPolynomial.CommRing

/-!
# Π_NC, the norm check of Neo/SuperNeo, as a reduction `Ξ_norm → Ξ_eval`

Paper: Appendix C (lines 970–1056) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`: C.1's relations, equation (5),
equation (6) and C.2's protocol. The paper defers completeness and soundness to [NS26].

Setting: a base field `K` (the paper's `F_q`) and an extension `E` (`F_{q^ν}`), with
`[Algebra K E]`. A witness `w_i ∈ K^M`, `M = 2^ℓ`, is a function on `{0,1}^ℓ`, and `k` witnesses
are batched. Paper indices `i ∈ [k]` with `γ^{i−1}` are `i : Fin k` with `γ^i` here.

* `eqPoly α` is `eq(X, α) = ∏_j (α_j X_j + (1 − α_j)(1 − X_j))`, and `mle v` is the multilinear
  extension `ṽ(X) = ∑_{x ∈ {0,1}^ℓ} eq(X, x) v_x` over `E`.
* `ncPoly b γ w` is equation (6), `NC(X) = ∑_i γ^i ∏_{a=−b+1}^{b−1} (w̃_i(X) − a)`, and
  `ncQ b α γ w` is `Q(X) = eq(X, α) · NC(X)`, of degree at most `2b` in each variable.
* `ncAccepts` is the verifier: the sumcheck round checks with degree bound `2b` and claim `0`,
  and step 4's check `v = eq(r', α) · θ` with `θ = ∑_i γ^i ∏_a (y'_i − a)` (`ncTheta`).
* `NormRel` is `Ξ_norm` and `EvalRel` is `Ξ_eval`. The commitment `Com` is any function, since
  Π_NC passes the commitments through unchanged. Over a general field "in range" means
  `w_i(x) ∈ {−b+1, …, b−1}`. Over `ZMod q`, `natAbs_valMinAbs_lt_iff` is equation (5).

Results:
* `natAbs_valMinAbs_lt_iff`, equation (5): for a prime `q`, `x ∈ ZMod q` has centred
  representative of absolute value below `b` iff `∏_{a=−b+1}^{b−1} (x − a) = 0`. The paper's
  hypothesis `q > 2b − 1` is not needed.
* `nc_complete`: an input in `Ξ_norm` passes the verifier on every challenge path with the honest
  prover, and the output lies in `Ξ_eval`.
* `nc_sound`: let `S ⊆ E` be finite with `1 ≤ b`, `2b < |S|` and `k ≤ |S|`. If the verifier
  accepts on every path `(α, γ, r') ∈ S^ℓ × S × S^ℓ` and the output claims `y'_i = w̃_i(r')` hold,
  the input lies in `Ξ_norm`. The three grid-lemma steps are the sumcheck (`sumcheck_sound`,
  degree `2b`), the zero-check (`eq_zero_of_zeroCheck`, degree 1 in `α`) and the `γ`-batching
  (`eq_zero_of_batch`, degree `k − 1` in `γ`). On grids the bound does not involve `ℓ`. The
  probabilistic version would lose `2bℓ/|S|` in the sumcheck, `ℓ/|S|` in the zero-check and
  `(k − 1)/|S|` in the batching.
* `nc_sound_zmod`: over `K = ZMod q`, the conclusion is `‖w_i‖_∞ < b` in centred representation.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.RoK

section Norm

/-- Equation (5): for a prime `q`, `|x| < b` in centred representation iff
`∏_{a=−b+1}^{b−1} (x − a) = 0`. No bound on `q` is needed: `x.valMinAbs` has the smallest
absolute value among the integers that map to `x`. -/
theorem natAbs_valMinAbs_lt_iff {q : ℕ} [Fact q.Prime] (b : ℕ) (x : ZMod q) :
    x.valMinAbs.natAbs < b ↔ ∏ a ∈ Ioo (-(b : ℤ)) b, (x - a) = 0 := by
  rw [prod_eq_zero_iff]
  constructor
  · intro h
    refine ⟨x.valMinAbs, ?_, by rw [ZMod.coe_valMinAbs, sub_self]⟩
    rw [mem_Ioo]
    omega
  · rintro ⟨a, ha, hx⟩
    rw [sub_eq_zero] at hx
    have hmin := ZMod.natAbs_min_of_le_div_two q x.valMinAbs a (by rw [ZMod.coe_valMinAbs, hx])
      (ZMod.natAbs_valMinAbs_le x)
    rw [mem_Ioo] at ha
    omega

end Norm

variable {K E : Type*} [Field K] [Field E] [Algebra K E] {ℓ k : ℕ}

section Poly

/-- `eq(r, α) = ∏_j (α_j r_j + (1 − α_j)(1 − r_j))`. -/
def eqVal (α r : Fin ℓ → E) : E :=
  ∏ j, (α j * r j + (1 - α j) * (1 - r j))

/-- `eq(X, α)` as a polynomial in `X`. -/
noncomputable def eqPoly (α : Fin ℓ → E) : MvPolynomial (Fin ℓ) E :=
  ∏ j, (C (α j) * X j + (1 - C (α j)) * (1 - X j))

/-- The multilinear extension over `E` of `v : {0,1}^ℓ → K`: `ṽ(X) = ∑_x eq(X, x) v_x`. -/
noncomputable def mle (v : (Fin ℓ → Bool) → K) : MvPolynomial (Fin ℓ) E :=
  ∑ x, C (algebraMap K E (v x)) * eqPoly (cube x)

/-- `θ = ∑_i γ^i ∏_{a=−b+1}^{b−1} (y_i − a)`. -/
def ncTheta (b : ℕ) (γ : E) (y : Fin k → E) : E :=
  ∑ i : Fin k, γ ^ (i : ℕ) * ∏ a ∈ Ioo (-(b : ℤ)) b, (y i - a)

/-- Equation (6): `NC(X) = ∑_i γ^i ∏_{a=−b+1}^{b−1} (w̃_i(X) − a)`. -/
noncomputable def ncPoly (b : ℕ) (γ : E) (w : Fin k → (Fin ℓ → Bool) → K) :
    MvPolynomial (Fin ℓ) E :=
  ∑ i : Fin k, C (γ ^ (i : ℕ)) * ∏ a ∈ Ioo (-(b : ℤ)) b, (mle (w i) - C (a : E))

/-- Step 2's sumcheck polynomial `Q(X) = eq(X, α) · NC(X)`. -/
noncomputable def ncQ (b : ℕ) (α : Fin ℓ → E) (γ : E) (w : Fin k → (Fin ℓ → Bool) → K) :
    MvPolynomial (Fin ℓ) E :=
  eqPoly α * ncPoly b γ w

theorem eval_eqPoly (α r : Fin ℓ → E) : eval r (eqPoly α) = eqVal α r := by
  simp [eqPoly, eqVal]

/-- `eq` is symmetric: `eq(x, α) = eq(α, x)`. -/
theorem eqVal_comm (α r : Fin ℓ → E) : eqVal α r = eqVal r α :=
  prod_congr rfl fun _ _ => by ring

theorem eqVal_cube (x : Fin ℓ → Bool) (r : Fin ℓ → E) :
    eqVal (cube x) r = ∏ j, (if x j then r j else 1 - r j) :=
  prod_congr rfl fun j _ => by simp only [cube]; cases x j <;> simp

theorem eqVal_cube_cube (x y : Fin ℓ → Bool) :
    eqVal (cube y) (cube x : Fin ℓ → E) = if x = y then 1 else 0 := by
  rw [eqVal_cube]
  have h : ∀ j, (if y j then (cube x j : E) else 1 - cube x j) = if x j = y j then 1 else 0 :=
    fun j => by simp only [cube]; cases x j <;> cases y j <;> simp
  simp only [h, prod_boole, mem_univ, true_implies, funext_iff]

/-- At a cube point, `eq(X, x) = ∏_j (X_j if x_j = 1, else 1 − X_j)`. -/
theorem eqPoly_cube (x : Fin ℓ → Bool) :
    eqPoly (cube x : Fin ℓ → E) = ∏ j, (if x j then X j else 1 - X j) :=
  prod_congr rfl fun j _ => by simp only [cube]; cases x j <;> simp

theorem eval_mle (v : (Fin ℓ → Bool) → K) (r : Fin ℓ → E) :
    eval r (mle v) = ∑ x, algebraMap K E (v x) * ∏ j, (if x j then r j else 1 - r j) := by
  simp only [mle, map_sum, eval_mul, eval_C, eval_eqPoly, eqVal_cube]

theorem eval_cube_mle (v : (Fin ℓ → Bool) → K) (x : Fin ℓ → Bool) :
    eval (cube x) (mle (E := E) v) = algebraMap K E (v x) := by
  simp only [mle, map_sum, eval_mul, eval_C, eval_eqPoly, eqVal_cube_cube, mul_ite, mul_one,
    mul_zero, sum_ite_eq, mem_univ, ite_true]

theorem eval_ncPoly (b : ℕ) (γ : E) (w : Fin k → (Fin ℓ → Bool) → K) (r : Fin ℓ → E) :
    eval r (ncPoly b γ w) = ncTheta b γ fun i => eval r (mle (w i)) := by
  simp [ncPoly, ncTheta]

theorem eval_cube_ncPoly (b : ℕ) (γ : E) (w : Fin k → (Fin ℓ → Bool) → K) (x : Fin ℓ → Bool) :
    eval (cube x) (ncPoly b γ w) = ncTheta b γ fun i => algebraMap K E (w i x) := by
  rw [eval_ncPoly]
  simp only [eval_cube_mle]

theorem degreeOf_eqPoly_le (α : Fin ℓ → E) (j : Fin ℓ) : (eqPoly α).degreeOf j ≤ 1 := by
  classical
  have hX : ∀ i, (X i : MvPolynomial (Fin ℓ) E).degreeOf j = if j = i then 1 else 0 :=
    fun i => degreeOf_X j i
  have hf : ∀ i, (C (α i) * X i + (1 - C (α i)) * (1 - X i) : MvPolynomial (Fin ℓ) E).degreeOf j ≤
      if j = i then 1 else 0 := fun i => by
    refine (degreeOf_add_le _ _ _).trans (max_le ?_ ?_)
    · exact (degreeOf_mul_le _ _ _).trans (by rw [degreeOf_C, zero_add, hX])
    · have h1 := degreeOf_sub_le j (1 : MvPolynomial (Fin ℓ) E) (C (α i))
      have h2 := degreeOf_sub_le j (1 : MvPolynomial (Fin ℓ) E) (X i)
      rw [degreeOf_one, degreeOf_C, max_self] at h1
      rw [degreeOf_one, hX, max_eq_right (Nat.zero_le _)] at h2
      calc _ ≤ _ := degreeOf_mul_le _ _ _
        _ ≤ 0 + if j = i then 1 else 0 := add_le_add h1 h2
        _ = _ := zero_add _
  calc (eqPoly α).degreeOf j
      ≤ ∑ i, (C (α i) * X i + (1 - C (α i)) * (1 - X i) : MvPolynomial (Fin ℓ) E).degreeOf j :=
        degreeOf_prod_le _ _ _
    _ ≤ ∑ i : Fin ℓ, if j = i then 1 else 0 := sum_le_sum fun i _ => hf i
    _ = 1 := by simp

theorem degreeOf_mle_le (v : (Fin ℓ → Bool) → K) (j : Fin ℓ) : (mle (E := E) v).degreeOf j ≤ 1 :=
  (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun _ _ =>
    (degreeOf_C_mul_le _ _ _).trans (degreeOf_eqPoly_le _ j))

theorem degreeOf_ncQ_le {b : ℕ} (hb : 1 ≤ b) (α : Fin ℓ → E) (γ : E)
    (w : Fin k → (Fin ℓ → Bool) → K) (j : Fin ℓ) : (ncQ b α γ w).degreeOf j ≤ 2 * b := by
  have hcard : (Ioo (-(b : ℤ)) b).card = 2 * b - 1 := by
    rw [Int.card_Ioo]
    omega
  have hprod : ∀ i, (∏ a ∈ Ioo (-(b : ℤ)) b, (mle (E := E) (w i) - C (a : E))).degreeOf j ≤
      2 * b - 1 := fun i => by
    refine (degreeOf_prod_le _ _ _).trans ?_
    rw [← hcard, card_eq_sum_ones]
    exact sum_le_sum fun a _ => (degreeOf_sub_le _ _ _).trans
      (max_le (degreeOf_mle_le _ j) (by rw [degreeOf_C]; omega))
  have hnc : (ncPoly b γ w).degreeOf j ≤ 2 * b - 1 :=
    (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun i _ =>
      (degreeOf_C_mul_le _ _ _).trans (hprod i))
  calc (ncQ b α γ w).degreeOf j ≤ 1 + (2 * b - 1) :=
        (degreeOf_mul_le _ _ _).trans (add_le_add (degreeOf_eqPoly_le α j) hnc)
    _ = 2 * b := by omega

end Poly

section Steps

/-- The zero-check: let `S ⊆ E` be finite with `1 < |S|`. If `∑_x eq(x, α) f(x) = 0` for every
`α ∈ S^ℓ`, then `f` vanishes on `{0,1}^ℓ`. The sum is the multilinear extension of `f` at `α`, of
degree 1 in each variable, so the grid lemma makes it the zero polynomial. -/
theorem eq_zero_of_zeroCheck {S : Finset E} (hS : 1 < S.card) {f : (Fin ℓ → Bool) → E}
    (h : ∀ α : Fin ℓ → E, (∀ j, α j ∈ S) → ∑ x, eqVal α (cube x) * f x = 0) (x : Fin ℓ → Bool) :
    f x = 0 := by
  have hzero : mle (K := E) (E := E) f = 0 := by
    refine MvPolynomial.eq_zero_of_eval_grid (fun a _ a' _ ha => mem_nonZeroDivisors_of_ne_zero
      (sub_ne_zero.mpr ha)) hS (degreeOf_mle_le f) fun α hα => ?_
    rw [← h α hα]
    simp only [mle, map_sum, eval_mul, eval_C, eval_eqPoly, Algebra.algebraMap_self,
      RingHom.id_apply]
    exact sum_congr rfl fun y _ => by rw [mul_comm, eqVal_comm]
  have hx := eval_cube_mle (E := E) f x
  rw [hzero, map_zero, Algebra.algebraMap_self, RingHom.id_apply] at hx
  exact hx.symm

/-- The `γ`-batching: let `S ⊆ E` be finite with `k ≤ |S|`. If `∑_{i<k} γ^i c_i = 0` for every
`γ ∈ S`, then every `c_i = 0`. The sum is a polynomial in `γ` of degree below `k`. -/
theorem eq_zero_of_batch {S : Finset E} (hk : k ≤ S.card) {c : Fin k → E}
    (h : ∀ γ ∈ S, ∑ i : Fin k, γ ^ (i : ℕ) * c i = 0) (i : Fin k) : c i = 0 := by
  set p : Polynomial E := ∑ i : Fin k, Polynomial.C (c i) * Polynomial.X ^ (i : ℕ)
  have hp : p = 0 := by
    refine Polynomial.eq_zero_of_eval_eq_zero (S := S) (fun a _ a' _ ha => mem_nonZeroDivisors_of_ne_zero
      (sub_ne_zero.mpr ha)) ?_ fun γ hγ => ?_
    · refine lt_of_le_of_lt (Polynomial.natDegree_sum_le_of_forall_le _ _ fun i _ =>
        (Polynomial.natDegree_C_mul_X_pow_le _ _).trans (Nat.le_sub_one_of_lt i.isLt)) ?_
      have := i.isLt
      omega
    · rw [← h γ hγ]
      simp only [p, Polynomial.eval_finsetSum, Polynomial.eval_mul, Polynomial.eval_C,
        Polynomial.eval_pow, Polynomial.eval_X, mul_comm]
  have hi := congrArg (AddMonoidAlgebra.coeff · (i : ℕ)) hp
  simp only [p, Polynomial.finsetSum_coeff, Polynomial.coeff_C_mul_X_pow, Fin.val_inj,
    sum_ite_eq, mem_univ, ite_true, Polynomial.coeff_zero] at hi
  exact hi

end Steps

section Protocol

/-- Π_NC's verifier on one challenge path. With challenges `α, γ` and sumcheck challenges `r'`,
the prover's sumcheck messages `g` and claims `y'`: the sumcheck round checks for the claim `0`
with degree bound `2b`, and step 4's check `v = eq(r', α) · θ`. -/
def ncAccepts (b : ℕ) (α : Fin ℓ → E) (γ : E) (g : Fin ℓ → Polynomial E) (r : Fin ℓ → E)
    (y : Fin k → E) : Prop :=
  RoundChecks (2 * b) 0 g r ∧ reducedClaim 0 g r = eqVal α r * ncTheta b γ y

/-- A deterministic prover for Π_NC. The sumcheck prover depends on `α, γ`, and the claims `y'`
on `α, γ` and the sumcheck challenges `r'`. -/
structure NCProver (E : Type*) [Field E] (ℓ k : ℕ) where
  sc : (Fin ℓ → E) → E → SumcheckProver E ℓ
  y : (Fin ℓ → E) → E → (Fin ℓ → E) → Fin k → E

/-- The honest prover: the honest sumcheck prover for `Q = eq(X, α) · NC(X)`, and
`y'_i = w̃_i(r')`. -/
noncomputable def ncHonest (b : ℕ) (w : Fin k → (Fin ℓ → Bool) → K) : NCProver E ℓ k where
  sc α γ := honest (ncQ b α γ w)
  y _ _ r i := eval r (mle (w i))

/-- `Ξ_norm`: `t_i = Com(w_i)` and every coordinate of every `w_i` is one of `−b+1, …, b−1`. -/
def NormRel {Cm : Type*} (com : ((Fin ℓ → Bool) → K) → Cm) (b : ℕ) (t : Fin k → Cm)
    (w : Fin k → (Fin ℓ → Bool) → K) : Prop :=
  ∀ i, t i = com (w i) ∧ ∀ x, ∃ a ∈ Ioo (-(b : ℤ)) b, w i x = a

/-- `Ξ_eval`: `t_i = Com(w_i)` and `y'_i = w̃_i(r')`. -/
def EvalRel {Cm : Type*} (com : ((Fin ℓ → Bool) → K) → Cm) (t : Fin k → Cm) (r : Fin ℓ → E)
    (y : Fin k → E) (w : Fin k → (Fin ℓ → Bool) → K) : Prop :=
  ∀ i, t i = com (w i) ∧ y i = eval r (mle (w i))

/-- Completeness. For an input `((t_i); (w_i)) ∈ Ξ_norm` and every `α, γ, r'`, the honest prover
passes the verifier, and the output `((t_i), r', (y'_i); (w_i))` lies in `Ξ_eval`. -/
theorem nc_complete {Cm : Type*} {com : ((Fin ℓ → Bool) → K) → Cm} {b : ℕ} {t : Fin k → Cm}
    {w : Fin k → (Fin ℓ → Bool) → K} (h : NormRel com b t w) (α : Fin ℓ → E) (γ : E)
    (r : Fin ℓ → E) :
    ncAccepts b α γ (((ncHonest b w).sc α γ).msgs r) r ((ncHonest b w).y α γ r) ∧
      EvalRel com t r ((ncHonest b w).y α γ r) w := by
  have hz : ∀ x, ncTheta b γ (fun i => algebraMap K E (w i x)) = 0 := fun x =>
    sum_eq_zero fun i _ => by
      obtain ⟨a, ha, hx⟩ := (h i).2 x
      rw [prod_eq_zero ha (by simp only [hx, map_intCast, sub_self]), mul_zero]
  have hsum : cubeSum (ncQ b α γ w) = 0 :=
    sum_eq_zero fun x _ => by rw [ncQ, eval_mul, eval_cube_ncPoly, hz, mul_zero]
  have hdeg : ∀ j, (ncQ b α γ w).degreeOf j ≤ 2 * b := by
    rcases Nat.eq_zero_or_pos b with rfl | hb
    · have h0 : ncPoly 0 γ w = 0 := sum_eq_zero fun i _ => by
        obtain ⟨a, ha, -⟩ := (h i).2 fun _ => false
        simp at ha
      simp [ncQ, h0]
    · exact degreeOf_ncQ_le hb α γ w
  obtain ⟨hc, hv⟩ := sumcheck_complete hdeg r
  rw [hsum] at hc hv
  refine ⟨⟨hc, hv.trans ?_⟩, fun i => ⟨(h i).1, rfl⟩⟩
  rw [ncQ, eval_mul, eval_eqPoly, eval_ncPoly]
  rfl

/-- Deterministic soundness. Let `S ⊆ E` be finite with `1 ≤ b`, `2b < |S|` and `k ≤ |S|`. Take
any prover, and suppose that on every path `α ∈ S^ℓ`, `γ ∈ S`, `r' ∈ S^ℓ` the verifier accepts and
the output `((t_i), r', (y'_i); (w_i))` lies in `Ξ_eval`. Then `((t_i); (w_i)) ∈ Ξ_norm`.

The bounds are the three grid-lemma steps: the sumcheck (degree `2b` per variable), the
zero-check in `α` (degree 1) and the batching in `γ` (degree `k − 1`). The witnesses `w_i` are the
same on every path, as in `Ξ_eval`: Π_NC does not change them. -/
theorem nc_sound {Cm : Type*} {com : ((Fin ℓ → Bool) → K) → Cm} {b : ℕ} {S : Finset E}
    (hb : 1 ≤ b) (hcard : 2 * b < S.card) (hk : k ≤ S.card) {t : Fin k → Cm}
    {w : Fin k → (Fin ℓ → Bool) → K} (P : NCProver E ℓ k)
    (h : ∀ α : Fin ℓ → E, (∀ j, α j ∈ S) → ∀ γ ∈ S, ∀ r : Fin ℓ → E, (∀ j, r j ∈ S) →
      ncAccepts b α γ ((P.sc α γ).msgs r) r (P.y α γ r) ∧ EvalRel com t r (P.y α γ r) w) :
    NormRel com b t w := by
  have hS : ∀ a ∈ S, ∀ a' ∈ S, a ≠ a' → a - a' ∈ nonZeroDivisors E :=
    fun _ _ _ _ ha => mem_nonZeroDivisors_of_ne_zero (sub_ne_zero.mpr ha)
  obtain ⟨s, hs⟩ : S.Nonempty := card_pos.mp (by omega)
  have h1 : ∀ α : Fin ℓ → E, (∀ j, α j ∈ S) → ∀ γ ∈ S, cubeSum (ncQ b α γ w) = 0 :=
    fun α hα γ hγ => (sumcheck_sound hS hcard (degreeOf_ncQ_le hb α γ w) (P.sc α γ)
      fun r hr => by
        obtain ⟨⟨hc, hv⟩, hev⟩ := h α hα γ hγ r hr
        refine ⟨hc, ?_⟩
        rw [hv, ncQ, eval_mul, eval_eqPoly, eval_ncPoly]
        exact congrArg _ (congrArg _ (funext fun i => (hev i).2))).symm
  have h2 : ∀ γ ∈ S, ∀ x, ncTheta b γ (fun i => algebraMap K E (w i x)) = 0 := fun γ hγ =>
    eq_zero_of_zeroCheck (S := S) (by omega) fun α hα => by
      rw [← h1 α hα γ hγ]
      exact sum_congr rfl fun x _ => by rw [ncQ, eval_mul, eval_eqPoly, eval_cube_ncPoly]
  intro i
  refine ⟨((h (fun _ => s) (fun _ => hs) s hs (fun _ => s) fun _ => hs).2 i).1, fun x => ?_⟩
  have h3 := eq_zero_of_batch hk (fun γ hγ => h2 γ hγ x) i
  have h4 : algebraMap K E (∏ a ∈ Ioo (-(b : ℤ)) b, (w i x - a)) = 0 := by
    rw [← h3, map_prod]
    exact prod_congr rfl fun a _ => by rw [map_sub, map_intCast]
  obtain ⟨a, ha, hx⟩ := prod_eq_zero_iff.mp ((map_eq_zero_iff _ (algebraMap K E).injective).mp h4)
  exact ⟨a, ha, sub_eq_zero.mp hx⟩

/-- Soundness over `K = ZMod q`, `q` prime: every coordinate of every `w_i` has centred
representative of absolute value below `b`, the paper's `‖w_i‖_∞ < b`. -/
theorem nc_sound_zmod {q : ℕ} [Fact q.Prime] [Algebra (ZMod q) E] {Cm : Type*}
    {com : ((Fin ℓ → Bool) → ZMod q) → Cm} {b : ℕ} {S : Finset E} (hb : 1 ≤ b)
    (hcard : 2 * b < S.card) (hk : k ≤ S.card) {t : Fin k → Cm}
    {w : Fin k → (Fin ℓ → Bool) → ZMod q} (P : NCProver E ℓ k)
    (h : ∀ α : Fin ℓ → E, (∀ j, α j ∈ S) → ∀ γ ∈ S, ∀ r : Fin ℓ → E, (∀ j, r j ∈ S) →
      ncAccepts b α γ ((P.sc α γ).msgs r) r (P.y α γ r) ∧ EvalRel com t r (P.y α γ r) w)
    (i : Fin k) (x : Fin ℓ → Bool) : (w i x).valMinAbs.natAbs < b := by
  obtain ⟨a, ha, hx⟩ := ((nc_sound hb hcard hk P h) i).2 x
  exact (natAbs_valMinAbs_lt_iff b (w i x)).mpr (prod_eq_zero ha (by rw [hx, sub_self]))

end Protocol

end ProtogaLattice.Protocols
