import ProtogaLattice.Implementation.Nebula.Circuit.Basic
import ProtogaLattice.Proofs.Nebula.Memory.Routing
import ProtogaLattice.Foundations.Ring.Rq.Ring
import Mathlib.Algebra.Field.ZMod

/-!
# Circuit equations for recursive Waksman routing

DR-038. Each switch takes its first output from one witness column. The other
output is the sum of its inputs minus the first output.
-/

namespace ProtogaLattice.Exec.Memory.Joint

open ProtogaLattice.Protocols.Memory.Unified

local notation "K" => ZMod fieldModulus

def evalZ (env : Env) (e : Expr) : K := toZ (e.eval env)

def switchCount (n : ℕ) : ℕ :=
  if h : n < 2 then 0 else
    n / 2 + switchCount ((n + 1) / 2) + switchCount (n / 2) + (n - 1) / 2
termination_by n
decreasing_by all_goals omega

namespace Waksman

structure Fork where
  top : List Expr
  bottom : List Expr
  rows : List Expr

structure Stage where
  wires : List Expr
  rows : List Expr

def gate (i : ℕ) (a b : Expr) := (Expr.var i - a) * (Expr.var i - b)
def other (i : ℕ) (a b : Expr) := a + b - Expr.var i

def split (i : ℕ) : List Expr → Fork
  | [] => ⟨[], [], []⟩
  | [a] => ⟨[a], [], []⟩
  | a :: b :: xs =>
    let r := split (i+1) xs
    ⟨Expr.var i :: r.top, other i a b :: r.bottom, gate i a b :: r.rows⟩

variable {E : Env} {i : ℕ} {a b : Expr}

theorem gate_iff :
    (gate i a b).eval E = 0 ↔
    (toZ (E i) - evalZ E a) * (toZ (E i) - evalZ E b) = 0 := by
  rw [← toZ_injective.eq_iff (a := (gate i a b).eval E) (b := 0)]
  simp only [gate, evalZ, Expr.eval_hmul, Expr.eval_sub, Expr.eval_var, toZ_mul, toZ_sub, toZ_zero]

theorem other_eval :
    evalZ E (other i a b) = evalZ E a + evalZ E b - toZ (E i) := by
  simp only [other, evalZ, Expr.eval_sub, Expr.eval_hadd, Expr.eval_var, toZ_sub, toZ_add]

theorem holds_cons {g : Expr} {gs : List Expr} :
    ConstraintsHold E (g :: gs) ↔ g.eval E = 0 ∧ ConstraintsHold E gs := by
  simp [ConstraintsHold]

theorem holds_append {gs hs : List Expr} :
    ConstraintsHold E (gs ++ hs) ↔ ConstraintsHold E gs ∧ ConstraintsHold E hs := by
  simp [ConstraintsHold, or_imp, forall_and]

theorem split_sound {xs : List Expr} (h : ConstraintsHold E (split i xs).rows) :
    Layer false (xs.map (evalZ E)) ((split i xs).top.map (evalZ E))
      ((split i xs).bottom.map (evalZ E)) := by
  induction xs using List.twoStepInduction generalizing i with
  | nil => exact .empty
  | singleton => exact .odd _
  | cons_cons a b xs ih =>
    simp only [split, holds_cons, gate_iff] at h
    simp only [split, List.map_cons, other_eval]
    exact .pair _ _ _ _ (by simp) h.1 (by change toZ (E i) + _ = _; abel) (ih h.2)

theorem sizes {x a b : List K} {bypass : Bool} (h : Layer bypass x a b) :
    a.length = (x.length + 1) / 2 ∧ b.length = x.length / 2 := by
  induction h with
  | empty | odd | bypass => simp only [List.length_nil, List.length_cons]; norm_num
  | pair _ _ _ _ _ _ _ _ ih =>
    simp only [List.length_cons] at *
    omega

end Waksman

open Waksman

theorem match_iff {xs ys : List Expr} {env : Env} (len : xs.length = ys.length) :
    ConstraintsHold env (List.zipWith (· - ·) xs ys) ↔ xs.map (evalZ env) = ys.map (evalZ env) := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp_all [ConstraintsHold]
  | cons x xs ih =>
    cases ys with
    | nil => simp at len
    | cons y ys =>
      simp only [List.length_cons, Nat.succ.injEq] at len
      simp only [List.zipWith_cons_cons, holds_cons, ih len, List.map_cons, List.cons.injEq,
        Expr.eval_sub, sub_eq_zero, evalZ, toZ_injective.eq_iff]

namespace Waksman

def Assign (i n : ℕ) (goal : Env → Prop) : Prop :=
  ∃ r : Env, ∀ E : Env, (∀ j < n, E (i+j) = r j) → goal E

variable {i n m : ℕ} {P R : Env → Prop}

theorem Assign.map (a : Assign i n P) (f : ∀ E, P E → R E) : Assign i n R := by
  obtain ⟨r,h⟩ := a
  exact ⟨r,fun E tag => f E (h E tag)⟩

theorem Assign.join (a : Assign i n P) (b : Assign (i+n) m R) :
    Assign i (n+m) fun E => P E ∧ R E := by
  obtain ⟨r,h⟩ := a
  obtain ⟨s,k⟩ := b
  refine ⟨fun j => if j < n then r j else s (j-n), fun E tag => ⟨h E ?_, k E ?_⟩⟩
  · intro j hj
    simpa only [ite_eq_left hj] using tag j (by omega)
  · intro j hj
    rw [Nat.add_assoc]
    simpa only [ite_eq_right (show ¬n+j < n by omega), Nat.add_sub_cancel_left]
      using tag (n+j) (by omega)

theorem Assign.follow {j : ℕ} (a : Assign i n P) (b : Assign j m R) (next : i+n = j) :
    Assign i (n+m) fun E => P E ∧ R E :=
  a.join (next.symm ▸ b)

theorem one_wire (i : ℕ) (x : K) : Assign i 1 fun E => toZ (E i) = x := by
  refine ⟨fun _ => ofZ x, fun E tag => ?_⟩
  change toZ (E i) = x
  rw [show E i = ofZ x from tag 0 (by decide), toZ_ofZ]

theorem split_complete {bypass : Bool} {xs u v : List K}
    (h : Layer bypass xs u v) (hb : bypass = false) (i : ℕ) (source : List Expr) :
    Assign i (xs.length / 2) fun E => source.map (evalZ E) = xs →
      ConstraintsHold E (split i source).rows ∧
      (split i source).top.map (evalZ E) = u ∧ (split i source).bottom.map (evalZ E) = v := by
  induction h generalizing i source with
  | empty =>
    refine ⟨fun _ => 0, fun E _ eq => ?_⟩
    simp only [List.map_eq_nil_iff] at eq
    simp [eq, split, ConstraintsHold]
  | odd a =>
    refine ⟨fun _ => 0, fun E _ eq => ?_⟩
    obtain ⟨x, rfl, hx⟩ := List.map_eq_singleton_iff.mp eq
    simp [split, ConstraintsHold, hx]
  | bypass => contradiction
  | @pair _ a b x y tail top bottom _ root total _ ih =>
    obtain _ | ⟨a', _ | ⟨b', source⟩⟩ := source
    · exact ⟨fun _ => 0, fun E _ => by simp⟩
    · exact ⟨fun _ => 0, fun E _ => by simp⟩
    rw [show (a :: b :: tail).length / 2 = 1 + tail.length / 2 by
      simp only [List.length_cons]; omega]
    refine ((one_wire i x).join (ih hb (i+1) source)).map (fun E pair eq => ?_)
    simp only [List.map_cons, List.cons.injEq] at eq
    obtain ⟨tag,rest⟩ := pair
    obtain ⟨ha,hb,ht⟩ := eq
    obtain ⟨ok,up,down⟩ := rest ht
    have vx : evalZ E (.var i) = x := tag
    have vy : a + b - x = y := by rw [← total]; abel
    simp only [split, holds_cons, gate_iff, List.map_cons, other_eval, vx, tag, ha, hb, vy, ok,
      root, up, down, and_self]

theorem split_sizes (i : ℕ) (xs : List Expr) :
    (split i xs).top.length = (xs.length + 1) / 2 ∧
    (split i xs).bottom.length = xs.length / 2 := by
  induction xs using List.twoStepInduction generalizing i with
  | nil | singleton => simp [split]
  | cons_cons a b xs ih =>
    have h := ih (i+1)
    simp only [split, List.length_cons]
    omega

end Waksman

end ProtogaLattice.Exec.Memory.Joint
