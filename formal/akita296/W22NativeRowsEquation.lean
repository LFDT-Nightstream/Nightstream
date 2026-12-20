import W22NativeRowsPolynomial

namespace ProtogaLattice.Exec.Memory.Joint.NativeRows

open Fin.CommRing

local notation "Q" => fieldModulus

abbrev Row := Circuit.Row Q
abbrev Block := Circuit.Block Q 4

/-- Each pair contributes its multiplier times the zero-based native row's A·B − C + S⁷. -/
abbrev Combination := List (ℕ × Expr)

def linear (wire : ℕ → Expr) (f : Circuit.Lin Q) : Expr :=
  .const f.const + Expr.sum (f.terms.map fun t => .const t.2 * wire t.1)

theorem linear_eval (v : Env) (wire : ℕ → Expr) (f : Circuit.Lin Q) :
    (linear wire f).eval v = f.eval (fun i => (wire i).eval v) := by
  simp only [linear, Expr.eval_hadd, Expr.eval_const, Expr.eval_sum, List.map_map,
    Function.comp_def, Expr.eval_hmul, Circuit.Lin.eval]

def power (x : Expr) : ℕ → Expr
  | 0 => 1
  | n+1 => power x n * x

theorem power_eval (v : Env) (x : Expr) (n : ℕ) :
    (power x n).eval v = x.eval v ^ n := by
  induction n with
  | zero => simp [power]
  | succ n ih => rw [power, Expr.eval_hmul, ih, pow_succ]

def quadratic (wire : ℕ → Expr) (r : Row) : Expr :=
  linear wire r.a * linear wire r.b - linear wire r.c

def residual (wire : ℕ → Expr) (r : Row) : Expr :=
  quadratic wire r + power (linear wire r.s) 7

theorem residual_zero (v : Env) (wire : ℕ → Expr) (r : Row) :
    (residual wire r).eval v = 0 ↔ r.Holds (fun i => (wire i).eval v) := by
  simp only [residual, quadratic, Expr.eval_hadd, Expr.eval_sub, Expr.eval_hmul, linear_eval,
    power_eval, Circuit.Row.Holds, sub_add_eq_add_sub, sub_eq_zero]

def native (i : ℕ) : Expr := if i = 0 then 1 else .var i

theorem native_zero {v : Env} (one : v 0 = 1) {r : Row} (h : r.Holds v) :
    (residual native r).eval v = 0 := by
  have eq : (fun i => (native i).eval v) = v := by
    funext i
    by_cases hi : i = 0 <;> simp [native, hi, one]
  rw [residual_zero, eq]
  exact h

def combine (rs : Array Row) : Combination → Option Expr
  | [] => some 0
  | (i, m) :: tail => do
    let row ← rs[i]?
    let rest ← combine rs tail
    return m * residual native row + rest

theorem combine_zero {v : Env} (one : v 0 = 1) {rs : List Row}
    (ok : Circuit.RowsHold v rs) (c : Combination) {e : Expr}
    (h : combine rs.toArray c = some e) : e.eval v = 0 := by
  induction c generalizing e with
  | nil =>
    simp only [combine, Option.some.injEq] at h
    rw [← h, Expr.eval_zero]
  | cons t ts ih =>
    obtain ⟨i, m⟩ := t
    rw [combine, List.getElem?_toArray] at h
    cases hi : rs[i]? with
    | none => simp [hi] at h
    | some r =>
      cases ht : combine rs.toArray ts with
      | none => simp [hi, ht] at h
      | some rest =>
        simp [hi, ht] at h
        rw [← h, Expr.eval_hadd, Expr.eval_hmul, native_zero one (ok r (List.mem_of_getElem? hi)),
          ih ht, mul_zero, zero_add]

def derives (rs : Array Row) (e : Expr) (c : Combination) : Bool :=
  match combine rs c with
  | none => false
  | some f => isZero (e - f)

theorem derives_sound {v : Env} (one : v 0 = 1) {rs : List Row}
    (ok : Circuit.RowsHold v rs) {e : Expr} {c : Combination}
    (h : derives rs.toArray e c = true) : e.eval v = 0 := by
  unfold derives at h
  split at h
  · contradiction
  · next f hf =>
    have eq := isZero_sound v h
    rwa [Expr.eval_sub, combine_zero one ok c hf, sub_zero] at eq

def matchesPower (rs : Array Row) (e : Expr) (c : Combination) : Bool :=
  match c, e with
  | [(i, .const a)], .add q (.mul prev base) =>
    match rs[i]? with
    | some s => a == 1 && decide (prev = power base 6) &&
      isZero (base - linear native s.s) && isZero (q - quadratic native s)
    | none => false
  | _, _ => false

theorem matchesPower_sound {v : Env} (one : v 0 = 1) {rs : List Row}
    (ok : Circuit.RowsHold v rs) {e : Expr} {c : Combination}
    (h : matchesPower rs.toArray e c = true) : e.eval v = 0 := by
  unfold matchesPower at h
  split at h
  · rw [List.getElem?_toArray] at h
    split at h
    · next s hs =>
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      obtain ⟨⟨⟨_, rfl⟩, same⟩, quad⟩ := h
      have eq := isZero_sound v same
      have eq' := isZero_sound v quad
      rw [Expr.eval_sub, sub_eq_zero] at eq eq'
      have hz := native_zero one (ok s (List.mem_of_getElem? hs))
      rw [Expr.eval_add, Expr.eval_mul, power_eval, ← pow_succ, eq, eq']
      simpa only [residual, Expr.eval_hadd, power_eval] using hz
    · contradiction
  · contradiction

def checkEquation (rs : Array Row) (e : Expr) (c : Combination) : Bool :=
  matchesPower rs e c || derives rs e c

theorem checkEquation_sound {v : Env} (one : v 0 = 1) {rs : List Row}
    (ok : Circuit.RowsHold v rs) {e : Expr} {c : Combination}
    (h : checkEquation rs.toArray e c = true) : e.eval v = 0 := by
  rcases Bool.or_eq_true_iff.mp h with fast | general
  · exact matchesPower_sound one ok fast
  · exact derives_sound one ok general

end ProtogaLattice.Exec.Memory.Joint.NativeRows
