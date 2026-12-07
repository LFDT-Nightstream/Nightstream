import ProtogaLattice.Implementation.Circuits.Assembly.Block
import Mathlib.Algebra.BigOperators.Fin

/-!
# Finite search for witness histories of a CCS block

HyperNova Definition 29. A single transition fixes the successor-state columns
and searches only private columns. Longer paths share the suffix for each
intermediate state of a layer.
-/

namespace ProtogaLattice.Exec.Circuit.BlockHistorySearch

variable {q s : ℕ} [NeZero q]

abbrev State (q s : ℕ) := Fin s → Fin q
abbrev Witness (B : Block q s) := Fin (s+B.k) → Fin q

def scan {α : Type} {n : ℕ} (f : Fin n → Option α) : ℕ → ℕ → Option α
  | 0, _ => none
  | fuel+1, start =>
    if h : start < n then
      match f ⟨start,h⟩ with
      | some v => some v
      | none => scan f fuel (start+1)
    else none

def first {α : Type} {n : ℕ} (f : Fin n → Option α) := scan f n 0

theorem scan_some {α : Type} {n : ℕ} (f : Fin n → Option α) (fuel start : ℕ) {v : α}
    (hit : scan f fuel start = some v) : ∃ i, f i = some v := by
  induction fuel generalizing start with
  | zero => contradiction
  | succ fuel ih =>
    rw [scan] at hit
    split at hit
    · split at hit
      · cases hit
        exact ⟨_,‹_›⟩
      · exact ih _ hit
    · contradiction

theorem scan_none {α : Type} {n : ℕ} (f : Fin n → Option α) (fuel start : ℕ) (miss : scan f fuel start = none)
    (i : Fin n) (lo : start ≤ i.val) (hi : i.val < start+fuel) : f i = none := by
  induction fuel generalizing start with
  | zero => omega
  | succ fuel ih =>
    have inside : start < n := lt_of_le_of_lt lo i.isLt
    rw [scan,dite_eq_left inside] at miss
    cases atStart : f ⟨start,inside⟩ with
    | some a => simp [atStart] at miss
    | none =>
      by_cases eqn : i.val = start
      · exact (Fin.ext eqn : i = ⟨start,inside⟩) ▸ atStart
      · exact ih (start+1) (by simpa [atStart] using miss) (by omega) (by omega)

theorem first_some {α : Type} {n : ℕ} {f : Fin n → Option α} {v : α}
    (hit : first f = some v) : ∃ i, f i = some v := scan_some f n 0 hit

theorem first_none {α : Type} {n : ℕ} (f : Fin n → Option α) : first f = none ↔ ∀ i, f i = none := by
  constructor
  · intro miss i
    exact scan_none f n 0 miss i (Nat.zero_le _) (by simp)
  · intro all
    cases h : first f with
    | none => rfl
    | some a =>
      obtain ⟨i,hit⟩ := first_some h
      simp [all i] at hit

def check (B : Block q s) (x : State q s) (w : Witness B) : Bool :=
  B.rows.all fun r => decide (r.a.eval (B.env x w) * r.b.eval (B.env x w) + r.s.eval (B.env x w)^7 = r.c.eval (B.env x w))

theorem check_iff (B : Block q s) (x : State q s) (w : Witness B) : check B x w = true ↔ B.valid x w := by
  simp [check,Block.valid,RowsHold,Row.Holds]

def edge (B : Block q s) (x y : State q s) : Option (Witness B) :=
  first fun i : Fin (q^B.k) =>
    let w := Fin.append y (finFunctionFinEquiv.symm i)
    if check B x w then some w else none

theorem edge_sound (B : Block q s) (x y : State q s) {w : Witness B} (h : edge B x y = some w) :
    B.valid x w ∧ B.step x w = y := by
  obtain ⟨i,hit⟩ := first_some h
  dsimp only at hit
  split at hit
  · cases hit
    exact ⟨(check_iff ..).mp ‹_›,funext fun j => Fin.append_left ..⟩
  · contradiction

theorem edge_complete (B : Block q s) (x : State q s) (w : Witness B) (valid : B.valid x w) :
    edge B x (B.step x w) ≠ none := by
  intro missing
  let input := fun i : Fin B.k => w (Fin.natAdd s i)
  have join : Fin.append (B.step x w) input = w :=
    funext (Fin.addCases (fun i => Fin.append_left ..) (fun i => Fin.append_right ..))
  have test := (first_none _).mp missing (finFunctionFinEquiv input)
  simp only [Equiv.symm_apply_apply,join,(check_iff ..).mpr valid,ite_true,reduceCtorEq] at test

def Path (B : Block q s) (x : State q s) : List (Witness B) → State q s → Prop
  | [], y => x = y
  | w :: ws, y => B.valid x w ∧ Path B (B.step x w) ws y

abbrev Table (B : Block q s) := Vector (Option (List (Witness B))) (q^s)

def single (B : Block q s) (x y : State q s) := (edge B x y).map fun w => [w]

def extend (B : Block q s) (suffix : Table B) (x : State q s) : Option (List (Witness B)) :=
  first fun i : Fin (q^s) => do
    let tail ← suffix[i]
    let w ← edge B x (finFunctionFinEquiv.symm i)
    return w :: tail

def layer (B : Block q s) (y : State q s) : ℕ → Table B
  | 0 => Vector.ofFn fun i => single B (finFunctionFinEquiv.symm i) y
  | n+1 =>
    let suffix := layer B y n
    Vector.ofFn fun i => extend B suffix (finFunctionFinEquiv.symm i)

def search (B : Block q s) (x y : State q s) : ℕ → Option (List (Witness B))
  | 0 => if x = y then some [] else none
  | 1 => single B x y
  | n+2 => extend B (layer B y n) x

structure Correct (B : Block q s) (x y : State q s) (n : ℕ) (out : Option (List (Witness B))) : Prop where
  sound : ∀ ws, out = some ws → ws.length = n ∧ Path B x ws y
  complete : ∀ ws, ws.length = n → Path B x ws y → out ≠ none

theorem single_correct (B : Block q s) (x y : State q s) : Correct B x y 1 (single B x y) := by
  constructor
  · intro ws h
    cases hit : edge B x y with
    | none => simp [single,hit] at h
    | some w =>
      obtain rfl : [w] = ws := by simpa [single,hit] using h
      exact ⟨rfl,edge_sound B x y hit⟩
  · intro ws len valid
    rcases ws with _ | ⟨w,rest⟩
    · contradiction
    · have empty : rest = [] := List.length_eq_zero_iff.mp (Nat.succ.inj len)
      subst rest
      obtain ⟨ok,rfl⟩ := valid
      simpa [single] using edge_complete B x w ok

theorem extend_correct (B : Block q s) (x y : State q s) {n : ℕ} (suffix : Table B)
    (prior : ∀ i : Fin (q^s), Correct B (finFunctionFinEquiv.symm i) y n suffix[i]) :
    Correct B x y (n+1) (extend B suffix x) := by
  constructor
  · intro ws h
    obtain ⟨i,hit⟩ := first_some h
    simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at hit
    obtain ⟨tail,found,w,edgeOk,rfl⟩ := hit
    obtain ⟨ok,step⟩ := edge_sound B x _ edgeOk
    obtain ⟨len,valid⟩ := (prior i).sound _ found
    exact ⟨congrArg Nat.succ len,ok,step.symm ▸ valid⟩
  · intro ws len valid missing
    cases ws with
    | nil => contradiction
    | cons w rest =>
      let i := finFunctionFinEquiv (B.step x w)
      have eqn : finFunctionFinEquiv.symm i = B.step x w := Equiv.symm_apply_apply ..
      have tail := (prior i).complete rest (Nat.succ.inj len) (eqn ▸ valid.2)
      have someEdge := edge_complete B x w valid.1
      have absent := (first_none _).mp missing i
      cases hh : suffix[i] with
      | none => exact tail hh
      | some t =>
        rw [hh] at absent
        cases he : edge B x (B.step x w) with
        | none => exact someEdge he
        | some u => simp [eqn,he] at absent

theorem layer_correct (B : Block q s) (y : State q s) (n : ℕ) (i : Fin (q^s)) :
    Correct B (finFunctionFinEquiv.symm i) y (n+1) (layer B y n)[i] := by
  induction n generalizing i with
  | zero => simpa [layer] using single_correct B (finFunctionFinEquiv.symm i) y
  | succ n ih => simpa [layer] using extend_correct B (finFunctionFinEquiv.symm i) y (layer B y n) ih

theorem correct (B : Block q s) (x y : State q s) (n : ℕ) : Correct B x y n (search B x y n) := by
  match n with
  | 0 =>
    constructor
    · intro ws h
      by_cases eq : x = y
      · have empty : ws = [] := by simpa [search,eq] using h.symm
        subst ws
        exact ⟨rfl,eq⟩
      · simp [search,eq] at h
    · intro ws h p
      obtain rfl := List.length_eq_zero_iff.mp h
      simp [search,show x = y from p]
  | 1 => exact single_correct B x y
  | n+2 => exact extend_correct B x y (layer B y n) (layer_correct B y n)

end ProtogaLattice.Exec.Circuit.BlockHistorySearch
