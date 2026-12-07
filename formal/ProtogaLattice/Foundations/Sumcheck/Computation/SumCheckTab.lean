import ProtogaLattice.Foundations.Sumcheck.Computation.SumCheck

/-!
# The sum-check prover on stored tables

`Foundations.Sumcheck.Computation.SumCheck`'s `VPoly.prover` holds each table as a function, and every round refolds it from
the start. Here the tables are vectors in the binary order of `{0,1}^n` (`binEquiv`, the first
variable is the low bit), and an expression names them by index: `TExpr R k` is a polynomial
built from constants and `k` table indices by `+` and `·`, so a table that occurs several times
is stored and folded once. `TExpr.prover T e` runs `VPoly.prover`'s rounds on the vectors `T`:

* fixing the first variable to `a` maps entries `2j, 2j + 1` to `(1 − a) T_{2j} + a T_{2j+1}`
  (`foldVec`);
* round 0's message sums the lines `T_{2j} + X (T_{2j+1} − T_{2j})` over `j` (`TExpr.line`).

The proofs:

* `binEquiv_cons`: the index of `(b, y)` is `2 · idx(y) + b`.
* `TExpr.toV T e` is the `VPoly` that `e` denotes on `T`. `fold_toV` and `line_eq`: a fold and a
  line on the vectors are `VPoly.fold` and `VPoly.line` on the functions.
* `toPoly_prover`: every message of `TExpr.prover T e` is `VPoly.prover (toV T e)`'s as a
  polynomial, so `toSpec_prover`: the two provers denote the same spec prover.
* `eqVec α` is the table `x ↦ ∏_j (α_j if x_j, else 1 − α_j)` in `O(2^n)` products
  (`cubeGet_eqVec`).
-/

namespace ProtogaLattice.Exec

open Finset

universe u

variable {R : Type u} [CommRing R]

/-! ## Tables in the binary order -/

theorem binEquiv_cons (n : ℕ) (b : Bool) (y : Fin n → Bool) :
    (binEquiv (n + 1) (Fin.cons b y) : ℕ) = 2 * binEquiv n y + (if b then 1 else 0) := by
  rw [val_binEquiv, val_binEquiv, Fin.sum_univ_succ, Finset.mul_sum, add_comm]
  simp only [Fin.cons_zero, Fin.cons_succ, Fin.val_zero, pow_zero, Fin.val_succ, pow_succ]
  congr 1
  refine sum_congr rfl fun s _ => ?_
  split <;> ring

theorem two_mul_lt {n : ℕ} (j : Fin (2 ^ n)) : 2 * j.val < 2 ^ (n + 1) := by
  have := j.isLt
  rw [Nat.pow_succ]
  omega

theorem two_mul_add_one_lt {n : ℕ} (j : Fin (2 ^ n)) : 2 * j.val + 1 < 2 ^ (n + 1) := by
  have := j.isLt
  rw [Nat.pow_succ]
  omega

/-- Entry `x` of a table stored in the binary order. -/
def cubeGet {n : ℕ} (v : Vector R (2 ^ n)) (x : Fin n → Bool) : R :=
  v[(binEquiv n x).val]

omit [CommRing R] in
theorem cubeGet_ofFn {n : ℕ} (f : (Fin n → Bool) → R) :
    cubeGet (Vector.ofFn fun j => f ((binEquiv n).symm j)) = f := by
  funext x
  simp [cubeGet]

omit [CommRing R] in
theorem cubeGet_cons_symm {n : ℕ} (v : Vector R (2 ^ (n + 1))) (j : Fin (2 ^ n)) :
    cubeGet v (Fin.cons false ((binEquiv n).symm j)) = v[2 * j.val]'(two_mul_lt j) ∧
      cubeGet v (Fin.cons true ((binEquiv n).symm j)) = v[2 * j.val + 1]'(two_mul_add_one_lt j) := by
  simp only [cubeGet, binEquiv_cons, Equiv.apply_symm_apply]
  exact ⟨rfl, rfl⟩

/-- The table with its first variable fixed to `a`: entry `j` is `(1 − a) v_{2j} + a v_{2j+1}`. -/
def foldVec {n : ℕ} (a : R) (v : Vector R (2 ^ (n + 1))) : Vector R (2 ^ n) :=
  Vector.ofFn fun j => (1 - a) * v[2 * j.val]'(two_mul_lt j) + a * v[2 * j.val + 1]'(two_mul_add_one_lt j)

theorem cubeGet_foldVec {n : ℕ} (a : R) (v : Vector R (2 ^ (n + 1))) (y : Fin n → Bool) :
    cubeGet (foldVec a v) y =
      (1 - a) * cubeGet v (Fin.cons false y) + a * cubeGet v (Fin.cons true y) := by
  obtain ⟨j, rfl⟩ := (binEquiv n).symm.surjective y
  rw [(cubeGet_cons_symm v j).1, (cubeGet_cons_symm v j).2]
  simp [cubeGet, foldVec]

/-- The table `x ↦ ∏_j (α_j if x_j, else 1 − α_j)`, built one variable at a time. -/
def eqVec : {n : ℕ} → (Fin n → R) → Vector R (2 ^ n)
  | 0, _ => ⟨#[1], rfl⟩
  | n + 1, α =>
    let v := eqVec (Fin.tail α)
    Vector.ofFn fun j => (if j.val % 2 = 1 then α 0 else 1 - α 0) *
      v[j.val / 2]'(by have h := j.isLt; have h2 : 2 ^ (n + 1) = 2 ^ n * 2 := Nat.pow_succ ..; omega)

theorem cubeGet_eqVec : ∀ {n : ℕ} (α : Fin n → R) (x : Fin n → Bool),
    cubeGet (eqVec α) x = ∏ j, if x j then α j else 1 - α j
  | 0, _, _ => by simp [cubeGet, eqVec]
  | n + 1, α, x => by
    obtain ⟨b, y, rfl⟩ : ∃ b y, x = Fin.cons b y := ⟨x 0, Fin.tail x, (Fin.cons_self_tail x).symm⟩
    have ih := cubeGet_eqVec (Fin.tail α) y
    rw [Fin.prod_univ_succ]
    simp only [Fin.cons_zero, Fin.cons_succ]
    rw [show (∏ j : Fin n, if y j = true then α j.succ else 1 - α j.succ) =
      cubeGet (eqVec (Fin.tail α)) y from ih.symm]
    simp only [cubeGet, eqVec, Vector.getElem_ofFn, binEquiv_cons]
    have h0 : (2 * (binEquiv n y).val + 0) % 2 = 0 ∧ (2 * (binEquiv n y).val + 0) / 2 = (binEquiv n y).val := by omega
    have h1 : (2 * (binEquiv n y).val + 1) % 2 = 1 ∧ (2 * (binEquiv n y).val + 1) / 2 = (binEquiv n y).val := by omega
    cases b
    · simp only [Bool.false_eq_true, ite_false, h0.1, h0.2]
      rfl
    · simp only [ite_true, h1.1, h1.2]

/-! ## Expressions over tables -/

/-- A polynomial built from constants and `k` tables, named by index, by `+` and `·`. -/
inductive TExpr (R : Type u) (k : ℕ) : Type u where
  | const : R → TExpr R k
  | tab : Fin k → TExpr R k
  | add : TExpr R k → TExpr R k → TExpr R k
  | mul : TExpr R k → TExpr R k → TExpr R k

namespace TExpr

variable {k : ℕ}

/-- The polynomial that `e` denotes on the tables `T`. -/
def toV {n : ℕ} (T : Vector (Vector R (2 ^ n)) k) : TExpr R k → VPoly R n
  | const c => .const c
  | tab i => .tab (cubeGet T[i])
  | add e f => .add (toV T e) (toV T f)
  | mul e f => .mul (toV T e) (toV T f)

/-- `X ↦ e(X, y)` at the point `y` of index `j`, as a coefficient list. -/
def line {n : ℕ} (T : Vector (Vector R (2 ^ (n + 1))) k) (j : Fin (2 ^ n)) : TExpr R k → UPoly R
  | const c => UPoly.C c
  | tab i => ⟨[T[i][2 * j.val]'(two_mul_lt j),
      T[i][2 * j.val + 1]'(two_mul_add_one_lt j) - T[i][2 * j.val]'(two_mul_lt j)]⟩
  | add e f => line T j e + line T j f
  | mul e f => line T j e * line T j f

/-- The first message `X ↦ ∑_y e(X, y)`. -/
def firstMsg {n : ℕ} (T : Vector (Vector R (2 ^ (n + 1))) k) (e : TExpr R k) : UPoly R :=
  Fin.foldr (2 ^ n) (fun j acc => line T j e + acc) 0

/-- The sumcheck prover for `e` on the tables `T`: `VPoly.prover`'s rounds, with every table
folded once per round. -/
def prover : {n : ℕ} → Vector (Vector R (2 ^ n)) k → TExpr R k → SumcheckProverC R n
  | 0, _, _, i, _ => i.elim0
  | _ + 1, T, e, ⟨0, _⟩, _ => firstMsg T e
  | _ + 1, T, e, ⟨i + 1, h⟩, pre =>
    prover (T.map (foldVec (pre 0))) e ⟨i, Nat.lt_of_succ_lt_succ h⟩ (Fin.tail pre)

/-! ### They are `VPoly`'s -/

theorem fold_toV {n : ℕ} (a : R) (T : Vector (Vector R (2 ^ (n + 1))) k) :
    ∀ e : TExpr R k, VPoly.fold a (toV T e) = toV (T.map (foldVec a)) e
  | const _ => rfl
  | tab i => by
    show VPoly.tab _ = VPoly.tab _
    congr 1
    funext y
    simp only [Fin.getElem_fin, Vector.getElem_map, cubeGet_foldVec]
  | add e f => by
    show VPoly.add _ _ = VPoly.add _ _
    rw [fold_toV a T e, fold_toV a T f]
  | mul e f => by
    show VPoly.mul _ _ = VPoly.mul _ _
    rw [fold_toV a T e, fold_toV a T f]

theorem line_eq {n : ℕ} (T : Vector (Vector R (2 ^ (n + 1))) k) (j : Fin (2 ^ n)) :
    ∀ e : TExpr R k, line T j e = VPoly.line ((binEquiv n).symm j) (toV T e)
  | const _ => rfl
  | tab i => by
    have h := cubeGet_cons_symm T[i] j
    simp only [line, toV, VPoly.line, h.1, h.2]
  | add e f => by
    show _ + _ = VPoly.line _ (toV T e) + VPoly.line _ (toV T f)
    rw [← line_eq T j e, ← line_eq T j f]
  | mul e f => by
    show _ * _ = VPoly.line _ (toV T e) * VPoly.line _ (toV T f)
    rw [← line_eq T j e, ← line_eq T j f]

theorem toPoly_foldr_add {α : Type*} (f : α → UPoly R) (acc : UPoly R) :
    ∀ l : List α, (l.foldr (fun x acc => f x + acc) acc).toPoly =
      (l.map fun x => (f x).toPoly).sum + acc.toPoly
  | [] => by simp
  | x :: l => by
    rw [List.foldr_cons, UPoly.toPoly_add, toPoly_foldr_add f acc l, List.map_cons, List.sum_cons,
      add_assoc]

theorem toPoly_firstMsg {n : ℕ} (T : Vector (Vector R (2 ^ (n + 1))) k) (e : TExpr R k) :
    (firstMsg T e).toPoly = (VPoly.firstMsg (toV T e)).toPoly := by
  rw [firstMsg, Fin.foldr_eq_finRange_foldr, toPoly_foldr_add, UPoly.toPoly_zero, add_zero,
    ← Fin.sum_univ_def, VPoly.firstMsg, map_sumCube UPoly.toPoly UPoly.toPoly_add,
    ← (binEquiv n).symm.sum_comp]
  exact sum_congr rfl fun j _ => by rw [line_eq]

theorem toPoly_prover : ∀ {n : ℕ} (T : Vector (Vector R (2 ^ n)) k) (e : TExpr R k) (i : Fin n)
    (pre : Fin i → R), (prover T e i pre).toPoly = (VPoly.prover (toV T e) i pre).toPoly
  | 0, _, _, i, _ => i.elim0
  | _ + 1, T, e, ⟨0, _⟩, _ => toPoly_firstMsg T e
  | _ + 1, T, e, ⟨i + 1, h⟩, pre => by
    show (prover (T.map (foldVec (pre 0))) e ⟨i, Nat.lt_of_succ_lt_succ h⟩ (Fin.tail pre)).toPoly =
      (VPoly.prover (VPoly.fold (pre 0) (toV T e)) ⟨i, Nat.lt_of_succ_lt_succ h⟩
        (Fin.tail pre)).toPoly
    rw [fold_toV, toPoly_prover]

/-- The prover on tables denotes `VPoly.prover`'s spec prover. -/
theorem toSpec_prover {n : ℕ} (T : Vector (Vector R (2 ^ n)) k) (e : TExpr R k) :
    SumcheckProverC.toSpec (prover T e) = SumcheckProverC.toSpec (VPoly.prover (toV T e)) :=
  funext fun i => funext fun pre => toPoly_prover T e i pre

end TExpr

end ProtogaLattice.Exec
