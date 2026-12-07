import ProtogaLattice.Implementation.Circuits.Rows.Rows
import Mathlib.FieldTheory.Finite.Basic

/-!
# Field gadgets: a bit, an equality, a zero test, a nonzero test and a selection

Decision record: `paper/decisions/DR-018-recursive-verifier.md`, Phase 3. The small gadgets that
`F'`'s base case uses, each a formal circuit over rows `a · b + s⁷ = c` with `s = 0`. Each row comes
from a builder of `Implementation.Circuits.Rows.Rows`, and each proof reads it through that builder's lemmas:

* `bitCircuit x`: the row `Row.bit x`, `x · x = x`, which holds exactly on bits.
* `eqCircuit x y`: the row `Row.equal x y`, `(x − y) · 1 = 0`; `condEqCircuit b x y`: the row
  `Row.zeroProduct b (x − y)`, so `b = 0` or `x = y`.
* `isZeroCircuit x`: `1` when `x = 0` and `0` otherwise, from the hint `x^(q−2)` and two rows,
  `Row.inverse`'s `inv · x = 1 − b` and `Row.zeroProduct`'s `x · b = 0`; the base case's test of
  `i = 0`.
* `nonZeroCircuit x`: `x ≠ 0`, from the same hint and one row `inv · x = 1`; `F'`'s check that
  `i + 1` does not wrap.
* `selectCircuit b x y`: `y + b (x − y)` in one `Row.product`, `x` when `b = 1` and `y` when
  `b = 0`.

Over a prime `q`, `a · a^(q−2) = 1` for `a ≠ 0` (`mul_pow_sub_two`), through `toZ` into `ZMod q`.
-/

namespace ProtogaLattice.Exec.Circuit

open Fin.CommRing

variable {q : ℕ} [NeZero q]

/-! ## `Fin q` at a prime -/

theorem toZ_pow (a : Fin q) : ∀ k, toZ (a ^ k) = toZ a ^ k
  | 0 => by rw [pow_zero, pow_zero, toZ_one]
  | k + 1 => by rw [pow_succ, toZ_mul, toZ_pow a k, pow_succ]

theorem mul_pow_sub_two [Fact q.Prime] {a : Fin q} (h : a ≠ 0) : a * a ^ (q - 2) = 1 := by
  apply toZ_injective
  have h2 := (Fact.out : q.Prime).two_le
  rw [toZ_mul, toZ_pow, toZ_one, ← pow_succ', show q - 2 + 1 = q - 1 by omega]
  exact ZMod.pow_card_sub_one_eq_one fun h₀ => h (toZ_injective (h₀.trans toZ_zero.symm))

/-- The hint `a^(q−2)` is the inverse of `a`, or `0` at `a = 0`. -/
theorem inverse_hint (a : Fin q) : a ^ (q - 2) * a = 1 - (1 - a * a ^ (q - 2)) := by
  rw [sub_sub_cancel, mul_comm]

/-! ## One row: a bit and an equality -/

/-- One row as a formal circuit: no columns, its forms depending only on the columns below the start,
its meaning `spec`, which it implies, holding wherever `pre` does. -/
def rowCircuit (r : Row q) (spec pre : Env q → Prop) (hs : ∀ env, r.Holds env → spec env)
    (hp : ∀ env, pre env → r.Holds env) : FormalCircuit q Unit where
  main := fun n => ((), n, [.row r])
  Assumptions n := r.DependsBelow n
  Spec _ env := spec env
  Pre _ env := pre env
  next_eq _ := rfl
  sound _ env _ h := hs env (h r (List.mem_singleton_self r))
  complete _ env _ hpre := ⟨fun _ _ => rfl, fun r' hr' => (List.mem_singleton.mp hr') ▸ hp env hpre⟩
  rows_depend _ ha _ hr' := by
    rw [List.mem_singleton.mp hr']
    exact ha.mono (Nat.le_add_right _ _)

/-- `x` is a bit: the row `x · x = x`. -/
def bitCircuit [Fact q.Prime] (x : Lin q) : FormalCircuit q Unit :=
  rowCircuit (Row.bit x) (fun env => x.eval env = 0 ∨ x.eval env = 1)
    (fun env => x.eval env = 0 ∨ x.eval env = 1)
    (fun env => (Row.bit_holds x env).mp) (fun env => (Row.bit_holds x env).mpr)

/-- `x = y`: the row `(x − y) · 1 = 0`. -/
def eqCircuit (x y : Lin q) : FormalCircuit q Unit :=
  rowCircuit (Row.equal x y) (fun env => x.eval env = y.eval env)
    (fun env => x.eval env = y.eval env)
    (fun env => (Row.equal_holds x y env).mp) (fun env => (Row.equal_holds x y env).mpr)

/-- `b = 0` or `x = y`: the row `b · (x − y) = 0`. The base case asks
`(1 − [i = 0]) (s_out − h_i) = 0`. -/
def condEqCircuit [Fact q.Prime] (b x y : Lin q) : FormalCircuit q Unit :=
  rowCircuit (Row.zeroProduct b (x - y)) (fun env => b.eval env = 0 ∨ x.eval env = y.eval env)
    (fun env => b.eval env = 0 ∨ x.eval env = y.eval env)
    (fun env h => by rwa [Row.zeroProduct_holds, Lin.eval_sub, sub_eq_zero] at h)
    (fun env h => by rwa [Row.zeroProduct_holds, Lin.eval_sub, sub_eq_zero])

theorem bitCircuit_assumptions [Fact q.Prime] {x : Lin q} {n : ℕ} (hx : x.DependsBelow n) :
    (bitCircuit x).Assumptions n :=
  Row.bit_dependsBelow hx

theorem eqCircuit_assumptions {x y : Lin q} {n : ℕ} (hx : x.DependsBelow n)
    (hy : y.DependsBelow n) : (eqCircuit x y).Assumptions n :=
  Row.equal_dependsBelow hx hy

theorem condEqCircuit_assumptions [Fact q.Prime] {b x y : Lin q} {n : ℕ} (hb : b.DependsBelow n)
    (hx : x.DependsBelow n) (hy : y.DependsBelow n) : (condEqCircuit b x y).Assumptions n :=
  Row.zeroProduct_dependsBelow hb (hx.sub hy)

/-! ## A zero test -/

section IsZero

variable (x : Lin q) (n : ℕ)

/-- `1` when `x = 0` and `0` otherwise: the hint `x^(q−2)` in column `n`, the result `b` in
`n + 1`, and the rows `inv · x = 1 − b` and `x · b = 0`. -/
def isZero : Program q (Lin q) :=
  Program.batch (fun _ => 2)
    (.exprs fun j => if j = 0 then .pow (.lin x) (q - 2)
      else .sub (.const 1) (.mul (.lin x) (.pow (.lin x) (q - 2))))
    (fun n => [Row.inverse x (.var n) (.var (n + 1)), Row.zeroProduct x (.var (n + 1))])
    (fun n => .var (n + 1))

theorem rows_isZero : rows ((isZero x).ops n) =
    [Row.inverse x (.var n) (.var (n + 1)), Row.zeroProduct x (.var (n + 1))] :=
  rows_batch _ _ _ _ n

theorem width_isZero : width ((isZero x).ops n) = 2 := width_batch _ _ _ _ n

theorem fill_isZero (env : Env q) (i : ℕ) : fill ((isZero x).ops n) env i =
    if n ≤ i ∧ i < n + 2 then
      (if i - n = 0 then x.eval env ^ (q - 2) else 1 - x.eval env * x.eval env ^ (q - 2))
    else env i := by
  refine (fill_batch _ _ _ _ n env i).trans ?_
  rw [Recipe.values_exprs]
  split_ifs <;> rfl

/-- The zero test as a formal circuit, for `x` depending only on the columns below its start. -/
def isZeroCircuit [Fact q.Prime] : FormalCircuit q (Lin q) where
  main := isZero x
  Assumptions n := x.DependsBelow n
  Spec n env := ((isZero x).output n).eval env = if x.eval env = 0 then 1 else 0
  next_eq n := next_batch _ _ _ _ n
  sound n env _ h := by
    rw [rows_isZero] at h
    have h₁ := (Row.inverse_holds ..).mp (h _ (List.mem_cons_self ..))
    have h₂ := (Row.zeroProduct_holds ..).mp
      (h _ (List.mem_cons_of_mem _ (List.mem_singleton_self _)))
    simp only [Lin.eval_var] at h₁ h₂
    rw [show (isZero x).output n = Lin.var (n + 1) from rfl, Lin.eval_var]
    split_ifs with hx
    · rw [hx, mul_zero] at h₁
      exact (sub_eq_zero.mp h₁.symm).symm
    · exact h₂.resolve_left hx
  complete n env hx _ := by
    refine ⟨agreesOutside_batch _ _ _ _ n env, ?_⟩
    have he : x.eval (fill ((isZero x).ops n) env) = x.eval env :=
      hx _ _ fun i hi => by rw [fill_isZero, ite_eq_right (by omega)]
    have h0 : fill ((isZero x).ops n) env n = x.eval env ^ (q - 2) := by
      rw [fill_isZero, ite_eq_left (by omega)]
      simp
    have h1 : fill ((isZero x).ops n) env (n + 1) = 1 - x.eval env * x.eval env ^ (q - 2) := by
      rw [fill_isZero, ite_eq_left (by omega)]
      simp
    rw [rows_isZero]
    intro r hr
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl
    · simp only [Row.inverse_holds, Lin.eval_var, he, h0, h1]
      exact inverse_hint (x.eval env)
    · simp only [Row.zeroProduct_holds, Lin.eval_var, he, h1]
      by_cases hx0 : x.eval env = 0
      · exact Or.inl hx0
      · exact Or.inr (by rw [mul_pow_sub_two hx0, sub_self])
  rows_depend n hx r hr := by
    rw [width_isZero]
    rw [rows_isZero] at hr
    have hx' := hx.mono (Nat.le_add_right n 2)
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl
    · exact Row.inverse_dependsBelow hx' (Lin.dependsBelow_var (by omega))
        (Lin.dependsBelow_var (by omega))
    · exact Row.zeroProduct_dependsBelow hx' (Lin.dependsBelow_var (by omega))

end IsZero

/-! ## A nonzero test -/

section NonZero

variable (x : Lin q) (n : ℕ)

/-- `x ≠ 0`: the hint `x^(q−2)` in column `n` and the row `inv · x = 1`. -/
def nonZero : Program q Unit :=
  Program.batch (fun _ => 1) (.exprs fun _ => .pow (.lin x) (q - 2))
    (fun n => [Row.inverse x (.var n) 0]) fun _ => ()

theorem rows_nonZero : rows ((nonZero x).ops n) = [Row.inverse x (.var n) 0] :=
  rows_batch _ _ _ _ n

theorem width_nonZero : width ((nonZero x).ops n) = 1 := width_batch _ _ _ _ n

theorem fill_nonZero (env : Env q) (i : ℕ) : fill ((nonZero x).ops n) env i =
    if n ≤ i ∧ i < n + 1 then x.eval env ^ (q - 2) else env i :=
  fill_batch _ _ _ _ n env i

/-- The nonzero test as a formal circuit, for `x` depending only on the columns below its start: its
row holds exactly when `x ≠ 0`. -/
def nonZeroCircuit [Fact q.Prime] : FormalCircuit q Unit where
  main := nonZero x
  Assumptions n := x.DependsBelow n
  Spec _ env := x.eval env ≠ 0
  Pre _ env := x.eval env ≠ 0
  next_eq n := next_batch _ _ _ _ n
  sound n env _ h := by
    rw [rows_nonZero] at h
    have h₁ := (Row.inverse_holds ..).mp (h _ (List.mem_singleton_self _))
    rw [Lin.eval_zero, sub_zero] at h₁
    intro hx
    rw [hx, mul_zero] at h₁
    have hq := (Fact.out : q.Prime).two_le
    have h₂ := congrArg Fin.val h₁
    rw [Fin.val_zero, Fin.val_one', Nat.mod_eq_of_lt (by omega)] at h₂
    exact absurd h₂ (by norm_num)
  complete n env hx hne := by
    refine ⟨agreesOutside_batch _ _ _ _ n env, ?_⟩
    have he : x.eval (fill ((nonZero x).ops n) env) = x.eval env :=
      hx _ _ fun i hi => by rw [fill_nonZero, ite_eq_right (by omega)]
    have h0 : fill ((nonZero x).ops n) env n = x.eval env ^ (q - 2) := by
      rw [fill_nonZero, ite_eq_left (by omega)]
    rw [rows_nonZero]
    intro r hr
    rw [List.mem_singleton.mp hr, Row.inverse_holds, Lin.eval_var, he, h0, Lin.eval_zero, sub_zero,
      inverse_hint, mul_pow_sub_two hne, sub_self, sub_zero]
  rows_depend n hx r hr := by
    rw [width_nonZero]
    rw [rows_nonZero] at hr
    rw [List.mem_singleton.mp hr]
    exact Row.inverse_dependsBelow (hx.mono (by omega)) (Lin.dependsBelow_var (by omega))
      (Lin.dependsBelow_zero _)

end NonZero

/-! ## A selection -/

section Select

variable (b x y : Lin q) (n : ℕ)

/-- `y + b (x − y)` in column `n`, with the row `(x − y) · b = out − y`. -/
def select : Program q (Lin q) :=
  Program.batch (fun _ => 1) (.exprs fun _ =>
      .add (.lin y) (.mul (.lin b) (.sub (.lin x) (.lin y))))
    (fun n => [Row.product (x - y) b (.var n - y)]) (fun n => .var n)

theorem rows_select : rows ((select b x y).ops n) = [Row.product (x - y) b (.var n - y)] :=
  rows_batch _ _ _ _ n

theorem width_select : width ((select b x y).ops n) = 1 := width_batch _ _ _ _ n

theorem fill_select (env : Env q) (i : ℕ) : fill ((select b x y).ops n) env i =
    if n ≤ i ∧ i < n + 1 then y.eval env + b.eval env * (x.eval env - y.eval env) else env i :=
  fill_batch _ _ _ _ n env i

/-- The selection as a formal circuit, for forms depending only on the columns below its start: its result
is `y + b (x − y)`, so `x` when `b = 1` and `y` when `b = 0`. -/
def selectCircuit : FormalCircuit q (Lin q) where
  main := select b x y
  Assumptions n := b.DependsBelow n ∧ x.DependsBelow n ∧ y.DependsBelow n
  Spec n env :=
    ((select b x y).output n).eval env =
      y.eval env + b.eval env * (x.eval env - y.eval env)
  next_eq n := next_batch _ _ _ _ n
  sound n env _ h := by
    rw [rows_select] at h
    have h₁ := (Row.product_holds ..).mp (h _ (List.mem_singleton_self _))
    simp only [Lin.eval_var, Lin.eval_sub] at h₁
    rw [show (select b x y).output n = Lin.var n from rfl, Lin.eval_var]
    linear_combination -h₁
  complete n env ha _ := by
    refine ⟨agreesOutside_batch _ _ _ _ n env, ?_⟩
    have hagree : ∀ i < n, fill ((select b x y).ops n) env i = env i := fun i hi => by
      rw [fill_select, ite_eq_right (by omega)]
    have hb := ha.1 _ _ hagree
    have hx := ha.2.1 _ _ hagree
    have hy := ha.2.2 _ _ hagree
    have h0 : fill ((select b x y).ops n) env n =
        y.eval env + b.eval env * (x.eval env - y.eval env) := by
      rw [fill_select, ite_eq_left (by omega)]
    rw [rows_select]
    intro r hr
    rw [List.mem_singleton.mp hr]
    simp only [Row.product_holds, Lin.eval_var, Lin.eval_sub, hb, hx, hy, h0]
    ring
  rows_depend n ha r hr := by
    rw [width_select]
    rw [rows_select] at hr
    rw [List.mem_singleton.mp hr]
    exact Row.product_dependsBelow ((ha.2.1.mono (by omega)).sub (ha.2.2.mono (by omega)))
      (ha.1.mono (by omega))
      ((Lin.dependsBelow_var (by omega)).sub (ha.2.2.mono (by omega)))

end Select

end ProtogaLattice.Exec.Circuit
