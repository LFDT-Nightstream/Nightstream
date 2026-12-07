import ProtogaLattice.Foundations.Sumcheck.Computation.SumCheckTab
import ProtogaLattice.Proofs.Folding.Range.NC

/-!
# Π_NC's sumcheck polynomial and verifier, executable

Paper: Appendix C.2 (Π_NC, lines 996–1024) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`. The spec is
`Proofs.Folding.Range.NC`: `ncQ`, `ncAccepts` and `ncTheta`, over a field `E`.

* `ncVPoly b α γ T` is step 2's polynomial `Q(X) = eq(X, α) ∑_i γ^i ∏_{a=−b+1}^{b−1} (T̃_i(X) − a)`
  as a `VPoly`, with the witnesses given by their tables `T_i` in `E`. Its first factor is the
  table `x ↦ eq(x, α)` (`eqTab`), and the integers `−b+1, …, b−1` are listed by `rangeList`.
  For tables `T_i = algebraMap ∘ w_i` it denotes `ncQ b α γ w` (`toMv_ncVPoly`), so its prover
  is the honest prover of `ncHonest` (`toSpec_ncVPoly`).
* `ncTExpr b γ k` is `ncVPoly` over stored tables (`Foundations.Sumcheck.Computation.SumCheckTab`): table `0` is
  `eq(·, α)` (`eqVec`) and table `i + 1` is `T_i` (`eqTabs`). `toV_ncTExpr`: it denotes
  `ncVPoly`, so its prover denotes the same spec prover.
* `ncAcceptsC` is `ncAccepts` on coefficient lists (`ncAcceptsC_iff`): the round checks with
  degree bound `2b` and claim `0`, and step 4's `v = eq(r', α) · θ`.
-/

namespace ProtogaLattice.Exec

open MvPolynomial Finset ProtogaLattice.RoK ProtogaLattice.Protocols

/-- The integers `−b+1, …, b−1`, in increasing order. -/
def rangeList (b : ℕ) : List ℤ :=
  (List.range (2 * b - 1)).map fun i : ℕ => (i : ℤ) - b + 1

theorem rangeList_nodup (b : ℕ) : (rangeList b).Nodup :=
  (List.nodup_range).map fun i j h => by simpa using h

theorem toFinset_rangeList (b : ℕ) : (rangeList b).toFinset = Ioo (-(b : ℤ)) b := by
  ext a
  simp only [rangeList, List.mem_toFinset, List.mem_map, List.mem_range, mem_Ioo]
  constructor
  · rintro ⟨i, hi, rfl⟩
    omega
  · intro h
    exact ⟨(a + b - 1).toNat, by omega, by omega⟩

namespace VPoly

variable {R : Type*} [CommRing R] {n : ℕ}

/-- `∑_j e_j`. -/
def sumList (l : List (VPoly R n)) : VPoly R n :=
  l.foldr add (const 0)

/-- `∏_j e_j`. -/
def prodList (l : List (VPoly R n)) : VPoly R n :=
  l.foldr mul (const 1)

theorem toMv_sumList (l : List (VPoly R n)) : toMv (sumList l) = (l.map toMv).sum := by
  induction l with
  | nil => exact C_0
  | cons e l ih =>
    rw [sumList, List.foldr_cons, toMv_add, ← sumList, ih, List.map_cons, List.sum_cons]

theorem toMv_prodList (l : List (VPoly R n)) : toMv (prodList l) = (l.map toMv).prod := by
  induction l with
  | nil => exact C_1
  | cons e l ih =>
    rw [prodList, List.foldr_cons, toMv_mul, ← prodList, ih, List.map_cons, List.prod_cons]

end VPoly

namespace TExpr

variable {R : Type*} [CommRing R] {k : ℕ}

/-- `∑_j e_j`. -/
def sumList (l : List (TExpr R k)) : TExpr R k :=
  l.foldr add (const 0)

/-- `∏_j e_j`. -/
def prodList (l : List (TExpr R k)) : TExpr R k :=
  l.foldr mul (const 1)

theorem toV_sumList {n : ℕ} (T : Vector (Vector R (2 ^ n)) k) (l : List (TExpr R k)) :
    toV T (sumList l) = VPoly.sumList (l.map (toV T)) := by
  induction l with
  | nil => rfl
  | cons e l ih => exact congrArg (VPoly.add (toV T e)) ih

theorem toV_prodList {n : ℕ} (T : Vector (Vector R (2 ^ n)) k) (l : List (TExpr R k)) :
    toV T (prodList l) = VPoly.prodList (l.map (toV T)) := by
  induction l with
  | nil => rfl
  | cons e l ih => exact congrArg (VPoly.mul (toV T e)) ih

end TExpr

variable {E : Type*} [Field E] {ℓ k : ℕ}

/-- The table `x ↦ eq(x, α)`. -/
def eqTab (α : Fin ℓ → E) : (Fin ℓ → Bool) → E :=
  fun x => eqVal (cube x) α

/-- `eq(X, α)` is the multilinear extension of its table. -/
theorem tabPoly_eqTab (α : Fin ℓ → E) : VPoly.tabPoly (eqTab α) = eqPoly α := by
  have hfac : ∀ j, (C (α j) * X j + (1 - C (α j)) * (1 - X j) : MvPolynomial (Fin ℓ) E) =
      ∑ c : Bool, C (if c then α j else 1 - α j) * (if c then X j else 1 - X j) := fun j => by
    rw [Fintype.sum_bool]
    simp only [ite_true, Bool.false_eq_true, ite_false, map_sub, map_one]
  rw [eqPoly, prod_congr rfl fun j _ => hfac j, Fintype.prod_sum, VPoly.tabPoly]
  refine sum_congr rfl fun x _ => ?_
  rw [prod_mul_distrib, ← map_prod, eqTab, eqVal_cube]

/-- Step 2's polynomial `Q(X) = eq(X, α) ∑_i γ^i ∏_{a=−b+1}^{b−1} (T̃_i(X) − a)`. -/
def ncVPoly (b : ℕ) (α : Fin ℓ → E) (γ : E) (T : Fin k → (Fin ℓ → Bool) → E) : VPoly E ℓ :=
  .mul (.tab (eqTab α)) (VPoly.sumList (List.ofFn fun i => .mul (.const (γ ^ (i : ℕ)))
    (VPoly.prodList ((rangeList b).map fun a : ℤ => .add (.tab (T i)) (.const (-(a : E)))))))

/-- `ncVPoly` over tables by index: table `0` is `eq(·, α)`, table `i + 1` is `T_i`. -/
def ncTExpr (b : ℕ) (γ : E) (k : ℕ) : TExpr E (k + 1) :=
  .mul (.tab 0) (TExpr.sumList (List.ofFn fun i : Fin k => .mul (.const (γ ^ (i : ℕ)))
    (TExpr.prodList ((rangeList b).map fun a : ℤ => .add (.tab i.succ) (.const (-(a : E)))))))

/-- The tables of a zero-check, as `ncTExpr` reads them: `eq(·, α)`, then the `T_i`. -/
def eqTabs (α : Fin ℓ → E) (T : Fin k → Vector E (2 ^ ℓ)) : Vector (Vector E (2 ^ ℓ)) (k + 1) :=
  Vector.ofFn (Fin.cons (eqVec α) T)

@[simp] theorem getElem_eqTabs_zero (α : Fin ℓ → E) (T : Fin k → Vector E (2 ^ ℓ)) :
    (eqTabs α T)[(0 : Fin (k + 1))] = eqVec α := by
  simp only [eqTabs, Fin.getElem_fin, Vector.getElem_ofFn]
  rfl

@[simp] theorem getElem_eqTabs_succ (α : Fin ℓ → E) (T : Fin k → Vector E (2 ^ ℓ)) (l : Fin k) :
    (eqTabs α T)[l.succ] = T l := by
  simp only [eqTabs, Fin.getElem_fin, Vector.getElem_ofFn]
  exact Fin.cons_succ (α := fun _ => Vector E (2 ^ ℓ)) (eqVec α) T l

theorem cubeGet_eqVec_eqTab (α : Fin ℓ → E) : cubeGet (eqVec α) = eqTab α := by
  funext x
  rw [cubeGet_eqVec, eqTab, eqVal_cube]

/-- `ncTExpr` on `eqTabs` denotes `ncVPoly`. -/
theorem toV_ncTExpr (b : ℕ) (α : Fin ℓ → E) (γ : E) (T : Fin k → Vector E (2 ^ ℓ)) :
    TExpr.toV (eqTabs α T) (ncTExpr b γ k) = ncVPoly b α γ fun i => cubeGet (T i) := by
  simp only [ncTExpr, ncVPoly, TExpr.toV, TExpr.toV_sumList, TExpr.toV_prodList, List.map_ofFn,
    List.map_map, Function.comp_def, getElem_eqTabs_zero, getElem_eqTabs_succ, cubeGet_eqVec_eqTab]

variable {K : Type*} [Field K] [Algebra K E]

theorem tabPoly_algebraMap (v : (Fin ℓ → Bool) → K) :
    VPoly.tabPoly (fun x => algebraMap K E (v x)) = mle v := by
  rw [VPoly.tabPoly, mle]
  exact sum_congr rfl fun x _ => by rw [eqPoly_cube]

/-- `ncVPoly` on the tables of `w` denotes Π_NC's `ncQ`. -/
theorem toMv_ncVPoly (b : ℕ) (α : Fin ℓ → E) (γ : E) (w : Fin k → (Fin ℓ → Bool) → K) :
    VPoly.toMv (ncVPoly b α γ fun i x => algebraMap K E (w i x)) = ncQ b α γ w := by
  rw [ncVPoly, VPoly.toMv_mul, VPoly.toMv_tab, tabPoly_eqTab, VPoly.toMv_sumList, ncQ, ncPoly,
    List.map_ofFn, List.sum_ofFn]
  refine congrArg _ (sum_congr rfl fun i _ => ?_)
  rw [Function.comp_apply, VPoly.toMv_mul, VPoly.toMv_const, VPoly.toMv_prodList, List.map_map,
    ← List.prod_toFinset _ (rangeList_nodup b), toFinset_rangeList]
  refine congrArg _ (prod_congr rfl fun a _ => ?_)
  rw [Function.comp_apply, VPoly.toMv_add, VPoly.toMv_tab, VPoly.toMv_const, tabPoly_algebraMap,
    map_neg, ← sub_eq_add_neg]

/-- The executable prover of `ncVPoly` is Π_NC's honest sumcheck prover. -/
theorem toSpec_ncVPoly (b : ℕ) (w : Fin k → (Fin ℓ → Bool) → K) (α : Fin ℓ → E) (γ : E) :
    SumcheckProverC.toSpec (VPoly.prover (ncVPoly b α γ fun i x => algebraMap K E (w i x))) =
      (ncHonest b w).sc α γ := by
  rw [toSpec_prover, toMv_ncVPoly]
  rfl

variable [DecidableEq E]

/-- Π_NC's verifier on one path: the round checks with degree bound `2b` and claim `0`, and
step 4's `v = eq(r', α) · θ`. -/
def ncAcceptsC (b : ℕ) (α : Fin ℓ → E) (γ : E) (g : Fin ℓ → UPoly E) (r : Fin ℓ → E)
    (y : Fin k → E) : Bool :=
  roundChecksC (2 * b) 0 g r && decide (reducedClaimC 0 g r = eqVal α r * ncTheta b γ y)

theorem ncAcceptsC_iff (b : ℕ) (α : Fin ℓ → E) (γ : E) (g : Fin ℓ → UPoly E) (r : Fin ℓ → E)
    (y : Fin k → E) :
    ncAcceptsC b α γ g r y = true ↔ ncAccepts b α γ (fun i => (g i).toPoly) r y := by
  rw [ncAcceptsC, Bool.and_eq_true, roundChecksC_iff, decide_eq_true_iff, reducedClaimC_eq]
  rfl

end ProtogaLattice.Exec
