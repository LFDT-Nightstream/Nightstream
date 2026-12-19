import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowTransfer

/-! # Reached query charges and support of a stopped row search -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile FinalResponse
open Lazy (walkRows)
variable {X Y R : Type} (test : Y → Bool) (scan replay : Y → ℕ) (value : Y → R)

def step (y : Y) : Option R × ℕ :=
  if test y then (some (value y),scan y + replay y) else (none,scan y)

local notation "obs" => step test scan replay value
local notation "findRow" => Retry.search test
variable (n : ℕ) (t : Retry.Tape Y n)

theorem prefix_charge :
    prefixCost (fun y => (obs y).2) n t (findRow n t).2 =
      prefixCost scan n t (findRow n t).2 + ((findRow n t).1.map replay).getD 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨y,t⟩ := t
    cases h : test y <;> simp [Retry.search,h,prefixCost,step,prefix_zero,Nat.add_assoc]
    exact ih t

theorem walk_eq (L : ℕ) :
    walkRows (fun y => some (obs y)) n t L =
      if prefixCost (fun y => (obs y).2) n t (findRow n t).2 ≤ L
      then (findRow n t).1.map value else none := by
  induction n generalizing L with
  | zero => simp [Retry.search,walkRows,prefixCost]
  | succ n ih =>
    obtain ⟨y,t⟩ := t
    rw [walkRows,Option.bind_some,Retry.search]
    cases h : test y with
    | true =>
      simp only [ite_true,prefixCost,prefix_zero,Nat.add_zero,Option.map_some]
      rw [show obs y = (some (value y),scan y + replay y) by simp [step,h]]
    | false =>
      simp only [Bool.false_eq_true,ite_false,prefixCost]
      rw [show obs y = (none,scan y) by simp [step,h]]
      by_cases fits : scan y ≤ L
      · simp only [fits,ite_true,ih]
        split_ifs <;> first | rfl | omega
      · simp only [fits,ite_false]
        exact (ite_eq_right (by omega)).symm

theorem walk_support [Nonempty Y] (draw : X → Option (Option R × ℕ)) (view : Y → Option R × ℕ)
    (real : ∀ x z, draw x = some z → ∃ y, view y = z)
    (u : Retry.Tape X n) (L : ℕ) (v : R) (hit : walkRows draw n u L = some v) :
    ∃ t : Retry.Tape Y n, walkRows (fun y => some (view y)) n t L = some v := by
  induction n generalizing L with
  | zero => contradiction
  | succ n ih =>
    obtain ⟨x,u⟩ := u
    rw [walkRows] at hit
    obtain ⟨o,got,hit⟩ := Option.bind_eq_some_iff.mp hit
    obtain ⟨y,rfl⟩ := real x o got
    split at hit
    next fits =>
      cases h : (view y).1 with
      | none =>
        rw [h] at hit
        obtain ⟨t,eq⟩ := ih u _ hit
        exact ⟨(y,t),by rw [walkRows,Option.bind_some,ite_eq_left fits,h]; exact eq⟩
      | some r =>
        obtain ⟨t⟩ := (inferInstance : Nonempty (Retry.Tape Y n))
        rw [h] at hit
        exact ⟨(y,t),by rw [walkRows,Option.bind_some,ite_eq_left fits,h]; exact hit⟩
    next => contradiction

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
