import ProtogaLattice.Implementation.Machines.Cost.RandomizedTime
import Mathlib.Data.FinEnum

/-!
# Reading a bounded message prefix on the DR-018 finite machine
-/

namespace ProtogaLattice.Protocols.IVC.ReadPrefix

open Turing

abbrev Label (k : ℕ) := Fin (k + 1) ⊕ Bool

def machine (k : ℕ) : FinTM2 where
  K := Bool
  k₀ := false
  k₁ := false
  Γ _ := UInt8
  Λ := Label k
  main := .inl ⟨k, by omega⟩
  σ := Option UInt8
  initialState := none
  m
    | .inl i =>
      if h : i.val = 0 then .goto (fun _ => .inr false) else
        .pop false (fun _ c => c) <| .branch Option.isSome
          (.push true (fun c => c.getD 0) (.goto (fun _ => .inl ⟨i.val - 1, by omega⟩)))
          (.goto (fun _ => .inr false))
    | .inr false =>
      .pop false (fun _ c => c) <| .branch Option.isSome
        (.goto (fun _ => .inr false)) (.goto (fun _ => .inr true))
    | .inr true =>
      .pop true (fun _ c => c) <| .branch Option.isSome
        (.push false (fun c => c.getD 0) (.goto (fun _ => .inr true))) .halt

def cfg (k : ℕ) (l : Label k) (v : Option UInt8) (xs rev : List UInt8) : (machine k).Cfg :=
  ⟨some l, v, fun (b : Bool) => bif b then rev else xs⟩

theorem step_read_zero (k : ℕ) (v : Option UInt8) (xs rev : List UInt8) :
    (machine k).step (cfg k (.inl 0) v xs rev) = some (cfg k (.inr false) v xs rev) := rfl

theorem step_read_nil (k : ℕ) (i : Fin (k+1)) (h : i.val ≠ 0) (v : Option UInt8) (rev : List UInt8) :
    (machine k).step (cfg k (.inl i) v [] rev) = some (cfg k (.inr false) none [] rev) := by
  simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg, h]
  congr 2
  funext b
  cases b <;> rfl

theorem step_read_cons (k : ℕ) (i : Fin (k+1)) (h : i.val ≠ 0) (v : Option UInt8)
    (x : UInt8) (xs rev : List UInt8) :
    (machine k).step (cfg k (.inl i) v (x::xs) rev) =
      some (cfg k (.inl ⟨i.val - 1, by omega⟩) (some x) xs (x::rev)) := by
  simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg, h]
  congr 2
  funext b
  cases b <;> rfl

theorem step_clear_nil (k : ℕ) (v : Option UInt8) (rev : List UInt8) :
    (machine k).step (cfg k (.inr false) v [] rev) = some (cfg k (.inr true) none [] rev) := by
  simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg]
  congr 2
  funext b
  cases b <;> rfl

theorem step_clear_cons (k : ℕ) (v : Option UInt8) (x : UInt8) (xs rev : List UInt8) :
    (machine k).step (cfg k (.inr false) v (x::xs) rev) =
      some (cfg k (.inr false) (some x) xs rev) := by
  simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg]
  congr 2
  funext b
  cases b <;> rfl

theorem step_restore_nil (k : ℕ) (v : Option UInt8) (xs : List UInt8) :
    (machine k).step (cfg k (.inr true) v xs []) = some (haltList (machine k) xs) := by
  simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg, haltList]
  congr 2
  funext b
  cases b <;> rfl

theorem step_restore_cons (k : ℕ) (v : Option UInt8) (x : UInt8) (xs rev : List UInt8) :
    (machine k).step (cfg k (.inr true) v xs (x::rev)) =
      some (cfg k (.inr true) (some x) (x::xs) rev) := by
  simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg]
  congr 2
  funext b
  cases b <;> rfl

abbrev Halts (k : ℕ) (a : (machine k).Cfg) (out : List UInt8) (n : ℕ) : Prop :=
  (flip bind (machine k).step)^[n] (some a) = some (haltList (machine k) out)

theorem halts_of_step {k n : ℕ} {a b : (machine k).Cfg} {out : List UInt8}
    (step : (machine k).step a = some b) (next : Halts k b out n) : Halts k a out (n + 1) := by
  unfold Halts at *
  rw [Function.iterate_succ_apply]
  change (flip bind (machine k).step)^[n] ((machine k).step a) = _
  rw [step]
  exact next

theorem restore (k : ℕ) (v : Option UInt8) (xs rev : List UInt8) :
    Halts k (cfg k (.inr true) v xs rev) (rev.reverse ++ xs) (rev.length + 1) := by
  induction rev generalizing xs v with
  | nil => exact step_restore_nil k v xs
  | cons x rev ih =>
    simpa only [List.reverse_cons, List.append_assoc, List.singleton_append, List.length_cons] using
      halts_of_step (step_restore_cons k v x xs rev) (ih (some x) (x::xs))

theorem clear (k : ℕ) (v : Option UInt8) (xs rev : List UInt8) :
    Halts k (cfg k (.inr false) v xs rev) rev.reverse (xs.length + rev.length + 2) := by
  induction xs generalizing v with
  | nil =>
    simpa only [List.length_nil, Nat.zero_add, List.append_nil] using
      halts_of_step (step_clear_nil k v rev) (restore k none [] rev)
  | cons x xs ih =>
    simpa only [List.length_cons, Nat.succ_add] using
      halts_of_step (step_clear_cons k v x xs rev) (ih (some x))

theorem collect (k n : ℕ) (fits : n ≤ k) (v : Option UInt8) (xs rev : List UInt8) :
    Halts k (cfg k (.inl ⟨n, by omega⟩) v xs rev)
      (rev.reverse ++ xs.take n) (xs.length + rev.length + (min n xs.length) + 3) := by
  induction n generalizing xs rev v with
  | zero =>
    have iz : (⟨0, by omega⟩ : Fin (k+1)) = 0 := Fin.ext (by simp)
    rw [iz]
    simpa only [List.take_zero, List.append_nil, Nat.zero_min, Nat.add_zero] using
      halts_of_step (step_read_zero k v xs rev) (clear k v xs rev)
  | succ n ih =>
    cases xs with
    | nil =>
      simpa only [List.take_nil, List.length_nil, Nat.min_zero, Nat.add_zero, List.append_nil] using
        halts_of_step (step_read_nil k ⟨n+1, by omega⟩ (by simp) v rev) (clear k none [] rev)
    | cons x xs =>
      have run := halts_of_step (step_read_cons k ⟨n+1, by omega⟩ (by simp) v x xs rev)
        (ih (by omega) (some x) xs (x::rev))
      simpa only [List.length_cons, List.take_succ_cons, List.reverse_cons, List.append_assoc,
        List.singleton_append, Nat.succ_min_succ, Nat.succ_add, Nat.add_succ] using run

/-- A finite two-stack machine returns the first k bytes. Each excess byte costs one transition
to remove from the input stack as required by the designated TM2 halting configuration. -/
theorem take_cost (k : ℕ) (xs : List UInt8) :
    Nonempty (TM2OutputsInTime (machine k) xs (some (xs.take k)) (2*k + 3 + (xs.length - k))) := by
  have start : initList (machine k) xs = cfg k (.inl ⟨k, by omega⟩) none xs [] := by
    unfold initList cfg
    congr 1
    funext b
    cases b <;> rfl
  refine ⟨{ steps := xs.length + min k xs.length + 3, evals_in_steps := ?_, steps_le_m := by omega }⟩
  rw [start]
  change Halts k _ (xs.take k) _
  simpa only [List.length_nil, Nat.add_zero, List.reverse_nil, List.nil_append] using
    collect k k le_rfl none xs []

end ProtogaLattice.Protocols.IVC.ReadPrefix
