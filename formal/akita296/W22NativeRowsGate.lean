import W22NativeRowsEquation

namespace ProtogaLattice.Exec.Memory.Joint.NativeRows

open Fin.CommRing

abbrev Factors := Combination × Combination

def checkGate (rs : Array Row) (e : Expr) (c : Combination) (f : Factors) : Bool :=
  match e, c with
  | .mul x y, [(i, .const a)] =>
    match rs[i]? with
    | some r =>
      a == 1 && isZero (linear native r.c) && isZero (linear native r.s) &&
        derives rs (x - linear native r.a) f.1 && derives rs (y - linear native r.b) f.2
    | none => false
  | _, _ => false

theorem checkGate_sound {v : Env} (one : v 0 = 1) {rs : List Row}
    (ok : Circuit.RowsHold v rs) {e : Expr} {c : Combination} {f : Factors}
    (h : checkGate rs.toArray e c f = true) : e.eval v = 0 := by
  unfold checkGate at h
  split at h
  · rw [List.getElem?_toArray] at h
    split at h
    · next r hr =>
      simp only [Bool.and_eq_true] at h
      obtain ⟨⟨⟨⟨_, cz⟩, sz⟩, ha⟩, hb⟩ := h
      have left := derives_sound one ok ha
      have right := derives_sound one ok hb
      rw [Expr.eval_sub, sub_eq_zero] at left right
      rw [Expr.eval_mul, left, right]
      have hz := native_zero one (ok r (List.mem_of_getElem? hr))
      simpa only [residual, quadratic, Expr.eval_hadd, Expr.eval_sub, Expr.eval_hmul, power_eval,
        isZero_sound v cz, isZero_sound v sz, sub_zero, zero_pow (by decide : 7 ≠ 0), add_zero] using hz
    · contradiction
  · contradiction

def checkConstraint (rs : Array Row) (e : Expr) (c : Combination) : Option Factors → Bool
  | none => checkEquation rs e c
  | some f => checkGate rs e c f

theorem checkConstraint_sound {v : Env} (one : v 0 = 1) {rs : List Row}
    (ok : Circuit.RowsHold v rs) {e : Expr} {c : Combination} {f : Option Factors}
    (h : checkConstraint rs.toArray e c f = true) : e.eval v = 0 := by
  cases f with
  | none => exact checkEquation_sound one ok h
  | some _ => exact checkGate_sound one ok h

def checkEach {α β : Type} (f : α → β → Bool) : List α → List β → Bool
  | [], [] => true
  | a :: as, b :: bs => f a b && checkEach f as bs
  | _, _ => false

theorem checkEach_sound {α β : Type} {f : α → β → Bool} {xs : List α} {ys : List β}
    (ok : checkEach f xs ys = true) (a : α) (mem : a ∈ xs) : ∃ b, f a b = true := by
  induction xs generalizing ys with
  | nil => contradiction
  | cons x xs ih =>
    cases ys with
    | nil => contradiction
    | cons y ys =>
      rw [checkEach, Bool.and_eq_true] at ok
      rcases List.mem_cons.mp mem with rfl | tail
      · exact ⟨y, ok.1⟩
      · exact ih ok.2 tail

end ProtogaLattice.Exec.Memory.Joint.NativeRows
