import Batteries.Tactic.OpenPrivate
import scripts.Create.JointRows
import ProtogaLattice.Implementation.Nebula.Circuit.JointInputs

namespace CreateHistory.JointCircuit

open ProtogaLattice ProtogaLattice.Exec
open Circuit (Lin Row RowsHold)
open Memory (F ConstraintsHold)
open private bitColumn from scripts.Create.JointRows

private abbrev Term := Nat × F

private theorem filter_sum (z : Memory.Env) (ts : List Term) :
    (((ts.filter fun x => x.2 != 0).map fun t => t.2 * z t.1).sum) =
      (ts.map fun t => t.2 * z t.1).sum := by
  induction ts with
  | nil => rfl
  | cons x xs ih =>
    by_cases hx : x.2 = 0 <;> simp [hx, ih]

private def linearize : Memory.Expr → Option Linear
  | .const a => some (Lin.ofConst a)
  | .var i => some (Lin.var i)
  | .add x y => Option.map₂ (· + ·) (linearize x) (linearize y)
  | .mul (.const k) x => (linearize x).map (Lin.smul k)
  | .mul _ _ => none

private theorem linearize_eval (v : Memory.Env) (e : Memory.Expr) (a : Linear) (h : linearize e = some a) :
    e.eval v = a.eval v := by
  induction e generalizing a with
  | var i => simp [linearize] at h; rw [← h]; simp
  | const k => simp [linearize] at h; rw [← h]; simp
  | add x y hx hy =>
    cases ex : linearize x with
    | none => simp [linearize, ex] at h
    | some f =>
      cases ey : linearize y with
      | none => simp [linearize, ex, ey] at h
      | some g =>
        simp [linearize, ex, ey] at h
        rw [← h, Lin.eval_add, Memory.Expr.eval_add, hx _ ex, hy _ ey]
  | mul x y _ hy =>
    cases x <;> simp [linearize] at h
    obtain ⟨b, hb, rfl⟩ := h
    rw [Lin.eval_smul, Memory.Expr.eval_mul, Memory.Expr.eval_const, hy _ hb]

private def matchesForm (ρ : Nat → Nat) (e : Memory.Expr) (f : Linear) : Bool :=
  match linearize e with
  | none => false
  | some g => g.const == f.const &&
      (g.terms.filter fun t => t.2 != 0) == f.terms.map (fun t => (ρ t.1, t.2))

private theorem form_eval (v : Memory.Env) (ρ : Nat → Nat) (e : Memory.Expr) (f : Linear)
    (h : matchesForm ρ e f = true) : e.eval v = f.eval (v ∘ ρ) := by
  unfold matchesForm at h
  split at h
  · contradiction
  rename_i g hg
  rw [linearize_eval _ _ _ hg, Lin.eval, Lin.eval]
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  rw [h.1, ← filter_sum v g.terms, h.2, List.map_map]
  rfl

private def matchesRow (ρ : Nat → Nat) (r : Gate) : Memory.Expr → Bool
  | .add (.mul a b) (.mul (.const k) c) =>
    k == -1 && r.s.const == 0 && r.s.terms.isEmpty && matchesForm ρ c r.c &&
      ((matchesForm ρ a r.a && matchesForm ρ b r.b) ||
       (matchesForm ρ a r.b && matchesForm ρ b r.a))
  | _ => false

private theorem row_eval (v : Memory.Env) (ρ : Nat → Nat) (r : Gate) (e : Memory.Expr)
    (h : matchesRow ρ r e = true) : e.eval v = 0 ↔ r.Holds (v ∘ ρ) := by
  unfold matchesRow at h
  split at h
  · rename_i a b k c
    simp only [Bool.and_eq_true, beq_iff_eq, List.isEmpty_iff, Bool.or_eq_true] at h
    obtain ⟨⟨⟨⟨rfl, sc⟩, st⟩, hc⟩, hab⟩ := h
    have hs : r.s.eval (v ∘ ρ) = (0 : Linear).eval (v ∘ ρ) := by
      rw [Lin.eval_zero]
      simp [Lin.eval, sc, st]
    rw [Row.holds_congr (r := r) (env := v ∘ ρ)
      (r' := Row.product r.a r.b r.c) (env' := v ∘ ρ) rfl rfl rfl hs, Row.product_holds]
    change ((a * b - c : Memory.Expr).eval v) = 0 ↔ _
    rw [Memory.Expr.eval_sub, sub_eq_zero, Memory.Expr.eval_hmul, form_eval _ _ _ _ hc]
    rcases hab with ⟨ha, hb⟩ | ⟨ha, hb⟩
    · rw [form_eval _ _ _ _ ha, form_eval _ _ _ _ hb]
    · rw [form_eval _ _ _ _ ha, form_eval _ _ _ _ hb, mul_comm]
  · contradiction

private def matchesAt (expressions : Array Memory.Expr) (ρ : Nat → Nat) (order : Array Nat)
    (entry : Gate × Nat) : Bool :=
  match order[entry.2]? with
  | none => false
  | some j =>
    match expressions[j]? with
    | none => false
    | some e => matchesRow ρ entry.1 e

private def checkEquations (rows : List Gate) (es : List Memory.Expr) (ρ : Nat → Nat)
    (order : Array Nat) : Bool :=
  rows.zipIdx.all (matchesAt es.toArray ρ order)

private theorem rows_of_constraints {v : Memory.Env} {rows : List Gate} {es : List Memory.Expr}
    {ρ : Nat → Nat} {order : Array Nat} (checked : checkEquations rows es ρ order = true)
    (sat : ConstraintsHold v es) : RowsHold (v ∘ ρ) rows := by
  intro r hr
  obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp hr
  have h := List.all_eq_true.mp checked (r, i) (List.mem_zipIdx_iff_getElem?.mpr hi)
  unfold matchesAt at h
  split at h
  · contradiction
  split at h
  · contradiction
  rename_i e he
  exact (row_eval _ _ _ _ h).mp (sat e (List.mem_toArray.mp (Array.mem_of_getElem? he)))

private def inverse (order : Array Nat) (n : Nat) : Array Nat := Id.run do
  let mut result := Array.replicate n 0
  for j in order, i in [:order.size] do
    result := result.setIfInBounds j i
  return result

private def covers (order : Array Nat) (m n : Nat) : Bool :=
  let inv := inverse order n
  (List.range n).all fun j =>
    let i := inv.getD j 0
    i < m && order[i]? == some j

private theorem equations_iff {v : Memory.Env} {rows : List Gate} {es : List Memory.Expr}
    {ρ : Nat → Nat} {order : Array Nat} (checked : checkEquations rows es ρ order = true)
    (full : covers order rows.length es.length = true) :
    ConstraintsHold v es ↔ RowsHold (v ∘ ρ) rows := by
  refine ⟨rows_of_constraints checked, ?_⟩
  intro sat e he
  obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp he
  let i := (inverse order es.length).getD j 0
  have pick : i < rows.length ∧ order[i]? = some j := by
    have h := List.all_eq_true.mp full j (List.mem_range.mpr hj)
    simpa only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] using h
  obtain ⟨hi, index⟩ := pick
  have h := List.all_eq_true.mp checked (rows[i], i)
    (List.mem_zipIdx_iff_getElem?.mpr (List.getElem?_eq_getElem hi))
  simp only [matchesAt, index, List.getElem?_toArray, List.getElem?_eq_getElem hj] at h
  exact (row_eval _ _ _ _ h).mpr (sat _ (List.getElem_mem hi))

private def booleanColumn (row : List Form) : Option Nat :=
  match row with
  | [a,b,c] => bitColumn a b c
  | _ => none

private def indices (rows : Rows) (countCols : Nat) : Array Nat := Id.run do
  let columns := rows.map booleanColumn
  let mut counts := Array.replicate countCols 0
  for col in columns do
    if let some j := col then counts := counts.modify j (· + 1)
  let mut next := 0
  let mut remaining := Array.replicate countCols 0
  let mut order := Array.emptyWithCapacity rows.size
  for col in columns do
    match col with
    | none =>
      order := order.push next
      next := next + 1
    | some j =>
      let mut endIndex := remaining.getD j 0
      if endIndex = 0 then
        next := next + counts.getD j 0
        endIndex := next
      remaining := remaining.setIfInBounds j (endIndex - 1)
      order := order.push (endIndex - 1)
  return order

end CreateHistory.JointCircuit
