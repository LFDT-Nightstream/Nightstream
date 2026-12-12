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

def merge (i : ℕ) : List Expr → List Expr → Stage
  | a :: as, b :: bs =>
    if as.isEmpty then ⟨[a,b], []⟩ else
      let r := merge (i+1) as bs
      ⟨Expr.var i :: other i a b :: r.wires, gate i a b :: r.rows⟩
  | as, bs => ⟨as ++ bs, []⟩

def build : ℕ → ℕ → List Expr → Stage
  | 0, _, xs => ⟨xs, []⟩
  | fuel+1, i, xs =>
    if xs.length < 2 then ⟨xs, []⟩ else
      let f := split i xs
      let left := i + xs.length / 2
      let top := build fuel left f.top
      let right := left + switchCount f.top.length
      let bottom := build fuel right f.bottom
      let out := merge (right + switchCount f.bottom.length) top.wires bottom.wires
      ⟨out.wires, f.rows ++ top.rows ++ bottom.rows ++ out.rows⟩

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

theorem merge_sound {as bs : List Expr} (lo : bs.length ≤ as.length)
    (hi : as.length ≤ bs.length + 1) (h : ConstraintsHold E (merge i as bs).rows) :
    Layer true ((merge i as bs).wires.map (evalZ E)) (as.map (evalZ E)) (bs.map (evalZ E)) := by
  induction as generalizing i bs with
  | nil =>
    have := List.eq_nil_of_length_eq_zero (show bs.length = 0 by simpa using lo)
    subst bs
    exact .empty
  | cons a as ih =>
    cases bs with
    | nil =>
      simp only [List.length_cons, List.length_nil] at hi
      obtain rfl := List.eq_nil_of_length_eq_zero (show as.length = 0 by omega)
      exact .odd _
    | cons b bs =>
      simp only [List.length_cons] at lo hi
      by_cases he : as = []
      · subst as
        simp only [List.length_nil] at lo
        obtain rfl := List.eq_nil_of_length_eq_zero (show bs.length = 0 by omega)
        exact .bypass _ _
      have ne : as.isEmpty = false := by simp [he]
      simp only [merge, ne, Bool.false_eq_true, ↓reduceIte, holds_cons, gate_iff] at h
      have l := ih (i := i+1) (bs := bs) (by omega) (by omega) h.2
      have nempty : (merge (i+1) as bs).wires.map (evalZ E) ≠ [] := by
        intro z
        have hs := (sizes l).1
        rw [z, List.length_nil, List.length_map] at hs
        exact he (List.eq_nil_of_length_eq_zero (by omega))
      simp only [merge, ne, Bool.false_eq_true, ↓reduceIte, List.map_cons, other_eval]
      have rev := gate_reverse h.1 (y := evalZ E a + evalZ E b - toZ (E i)) (by abel)
      exact .pair _ _ _ _ (fun _ => nempty) rev.1 rev.2 l

theorem build_sound {fuel : ℕ} {xs : List Expr} (enough : xs.length ≤ fuel)
    (h : ConstraintsHold E (build fuel i xs).rows) :
    Network (xs.map (evalZ E)) ((build fuel i xs).wires.map (evalZ E)) := by
  induction fuel generalizing xs i with
  | zero => exact .direct _ (by rw [List.length_map]; omega)
  | succ fuel ih =>
    by_cases sm : xs.length < 2
    · rw [build, ite_eq_left sm]
      exact .direct _ (by rw [List.length_map]; omega)
    rw [build, ite_eq_right sm] at h ⊢
    simp only [holds_append] at h
    have input := split_sound h.1.1.1
    have hs := sizes input
    simp only [List.length_map] at hs
    have top := ih (xs := (split i xs).top) (by omega) h.1.1.2
    have bot := ih (xs := (split i xs).bottom) (by omega) h.1.2
    have ht := (route_iff.mp (network_sound top)).length_eq
    have hb := (route_iff.mp (network_sound bot)).length_eq
    simp only [List.length_map] at ht hb
    exact .split (by rw [List.length_map]; omega) input top bot (merge_sound (by omega) (by omega) h.2)

end Waksman

open Waksman

def networkRows (offset : ℕ) (xs ys : List Expr) : List Expr :=
  let stage := build xs.length offset xs
  stage.rows ++ List.zipWith (· - ·) stage.wires ys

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

theorem networkRows_sound {offset : ℕ} {xs ys : List Expr} {env : Env}
    (len : xs.length = ys.length) (h : ConstraintsHold env (networkRows offset xs ys)) :
    Network (xs.map (evalZ env)) (ys.map (evalZ env)) := by
  obtain ⟨rows, outputs⟩ := holds_append.mp h
  have n := build_sound le_rfl rows
  have lengths := (route_iff.mp (network_sound n)).length_eq
  simp only [List.length_map] at lengths
  rwa [← (match_iff (lengths.symm.trans len)).mp outputs]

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

theorem merge_complete {bypass : Bool} {xs u v : List K}
    (h : Layer bypass xs u v) (hb : bypass = true) (i : ℕ) (as bs : List Expr) :
    Assign i ((xs.length - 1) / 2) fun E =>
      as.map (evalZ E) = u → bs.map (evalZ E) = v →
      ConstraintsHold E (merge i as bs).rows ∧ (merge i as bs).wires.map (evalZ E) = xs := by
  induction h generalizing i as bs with
  | empty =>
    refine ⟨fun _ => 0, fun E _ ha hb => ?_⟩
    simp only [List.map_eq_nil_iff] at ha hb
    simp [ha, hb, merge, ConstraintsHold]
  | odd a =>
    refine ⟨fun _ => 0, fun E _ ha hb => ?_⟩
    obtain ⟨x, rfl, hx⟩ := List.map_eq_singleton_iff.mp ha
    simp only [List.map_eq_nil_iff] at hb
    simp [hb, merge, ConstraintsHold, hx]
  | bypass a b =>
    refine ⟨fun _ => 0, fun E _ ha hb => ?_⟩
    obtain ⟨x, rfl, hx⟩ := List.map_eq_singleton_iff.mp ha
    obtain ⟨y, rfl, hy⟩ := List.map_eq_singleton_iff.mp hb
    simp [merge, ConstraintsHold, hx, hy]
  | @pair _ a b x y tail top bottom guard root total rest ih =>
    have pos := List.length_pos_iff.mpr (guard hb)
    rw [show ((a :: b :: tail).length - 1) / 2 = 1 + (tail.length - 1) / 2 by
      simp only [List.length_cons]; omega]
    cases as with
    | nil => exact ⟨fun _ => 0, fun E _ => by simp⟩
    | cons x' as =>
      cases bs with
      | nil => exact ⟨fun _ => 0, fun E _ => by simp⟩
      | cons y' bs =>
        refine ((one_wire i a).join (ih hb (i+1) as bs)).map (fun E pair ha hb => ?_)
        simp only [List.map_cons, List.cons.injEq] at ha hb
        have hlen := congrArg List.length ha.2
        rw [List.length_map, (sizes rest).1] at hlen
        have nonempty : as.isEmpty = false := by
          simp only [List.isEmpty_eq_false_iff]
          exact List.length_pos_iff.mp (by omega)
        obtain ⟨tag,next⟩ := pair
        obtain ⟨ok,eq⟩ := next ha.2 hb.2
        have va : evalZ E (.var i) = a := tag
        have vb : x + y - a = b := by rw [total]; abel
        have rev := (gate_reverse root total).1
        simp only [merge, nonempty, Bool.false_eq_true, ↓reduceIte, holds_cons, gate_iff,
          List.map_cons, other_eval, va, tag, ha.1, hb.1, vb, ok, rev, eq, and_self]

theorem split_sizes (i : ℕ) (xs : List Expr) :
    (split i xs).top.length = (xs.length + 1) / 2 ∧
    (split i xs).bottom.length = xs.length / 2 := by
  induction xs using List.twoStepInduction generalizing i with
  | nil | singleton => simp [split]
  | cons_cons a b xs ih =>
    have h := ih (i+1)
    simp only [split, List.length_cons]
    omega

theorem build_complete {xs ys : List K} (h : Network xs ys)
    (fuel i : ℕ) (source : List Expr) (len : source.length = xs.length)
    (room : xs.length ≤ fuel) :
    Assign i (switchCount xs.length) fun E =>
      source.map (evalZ E) = xs → ConstraintsHold E (build fuel i source).rows ∧
      (build fuel i source).wires.map (evalZ E) = ys := by
  induction h generalizing fuel i source with
  | direct xs sm =>
    refine ⟨fun _ => 0, fun E _ eq => ?_⟩
    cases fuel <;> simp [build, show source.length < 2 by omega, ConstraintsHold, eq]
  | @split xs ys a b c d large fork top bottom endLayer ih₁ ih₂ =>
    cases fuel with
    | zero => omega
    | succ fuel =>
      have len' := (layer_perm fork).length_eq
      have htop := (route_iff.mp (network_sound top)).length_eq
      have hbottom := (route_iff.mp (network_sound bottom)).length_eq
      have outlen := (layer_perm endLayer).length_eq
      simp only [List.length_append] at len' outlen
      have sy : ys.length = xs.length := by omega
      obtain ⟨ta,tb⟩ := sizes fork
      obtain ⟨sa,sb⟩ := split_sizes i source
      let left := i + xs.length / 2
      let right := left + switchCount a.length
      let last := right + switchCount b.length
      have r1 := split_complete fork rfl i source
      have r2 := ih₁ fuel left (split i source).top (by omega) (by omega)
      have r3 := ih₂ fuel right (split i source).bottom (by omega) (by omega)
      have r4 := merge_complete endLayer rfl last
        (build fuel left (split i source).top).wires
        (build fuel right (split i source).bottom).wires
      rw [sy] at r4
      rw [switchCount, dite_eq_right (show ¬xs.length < 2 by omega), ← ta, ← congrArg switchCount tb]
      have r := (r1.join r2).follow r3 (by unfold right left; omega)
      refine (r.follow r4 (by unfold last right left; omega)).map ?_
      intro E result inputs
      obtain ⟨⟨⟨first, l⟩, r⟩, out⟩ := result
      obtain ⟨hf,up,down⟩ := first inputs
      obtain ⟨hl,el⟩ := l up
      obtain ⟨hr,er⟩ := r down
      obtain ⟨ho,eo⟩ := out el er
      have sa' : (split i source).top.length = a.length := by omega
      have sb' : (split i source).bottom.length = b.length := by omega
      simp only [build, len, show ¬ xs.length < 2 by omega, ↓reduceIte, sa', sb', holds_append]
      exact ⟨⟨⟨⟨hf,hl⟩,hr⟩,ho⟩,eo⟩

end Waksman

theorem networkRows_complete {offset : ℕ} {xs ys : List Expr} {env : Env}
    (h : Network (xs.map (evalZ env)) (ys.map (evalZ env))) :
    ∃ route : Env, ∀ E : Env, (∀ i < switchCount xs.length, E (offset + i) = route i) →
      xs.map (evalZ E) = xs.map (evalZ env) → ys.map (evalZ E) = ys.map (evalZ env) →
      ConstraintsHold E (networkRows offset xs ys) := by
  have full := build_complete h xs.length offset xs (by simp) (by simp)
  rw [List.length_map] at full
  obtain ⟨route,assign⟩ := full
  refine ⟨route, fun E tag input output => ?_⟩
  obtain ⟨ok,eq⟩ := assign E tag input
  have same := eq.trans output.symm
  have len := congrArg List.length same
  simp only [List.length_map] at len
  exact holds_append.mpr ⟨ok, (match_iff len).mpr same⟩

end ProtogaLattice.Exec.Memory.Joint
