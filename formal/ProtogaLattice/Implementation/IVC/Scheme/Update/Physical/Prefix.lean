import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.Fields

/-!
# Reading the running accumulator prefix for the recursive successor
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalUpdatePrefix

open Protocols.IVC Circuit PhysicalBitProgram PhysicalUpdateFields PhysicalChildFanout
open FoldProjectionMachine (frame)
attribute [local instance] fact_nonSquare_v1

def step {n : ℕ} (k : Fin (n+1)) (b : Bool) : Fin (n+1) × Option Bool :=
  (⟨k.val-1, by omega⟩,if k.val=0 then none else some b)

theorem take_output {n : ℕ} (k : Fin (n+1)) (xs : List Bool) :
    PhysicalBitFilter.output step k xs = xs.take k.val := by
  induction xs generalizing k with
  | nil => simp [PhysicalBitFilter.output]
  | cons b bs ih =>
    rw [PhysicalBitFilter.output,ih]
    cases h : k.val with
    | zero => simp [step,h]
    | succ j => simp [step,h]

noncomputable def takeControl (n : ℕ) := controlSize (PhysicalBitFilter.machine (Fin.last n) step).tm

theorem take_cost (n : ℕ) : takeControl n = 3*(n+1)+26 := by
  let M := (PhysicalBitFilter.machine (Fin.last n) step).tm
  have reg : Nat.card M.σ = (n+1)*3 := by
    change Nat.card (Fin (n+1) × Option Bool) = _
    simp [Nat.card_eq_fintype_card]
  have labels : Nat.card M.Λ = 2 := by change Nat.card Bool = 2; simp
  have stackCount : Nat.card M.K = 3 := by change Nat.card PhysicalBitFilter.Stack = 3; rw [Nat.card_eq_fintype_card]; decide
  have alph : (∑ k : PhysicalBitFilter.Stack, Nat.card (PhysicalBitFilter.Γ k)) = 7 := by
    have per (k : PhysicalBitFilter.Stack) : Nat.card (PhysicalBitFilter.Γ k) = if k = .input then 3 else 2 := by
      cases k <;> simp [PhysicalBitFilter.Γ,Nat.card_eq_fintype_card]
    simp only [per]
    decide
  have sizes : (∑ l : Bool, statementSize M (M.m l)) = 14 := by rw [Fintype.sum_bool]; rfl
  change Nat.card M.σ + Nat.card M.Λ + Nat.card M.K + (∑ k : PhysicalBitFilter.Stack, Nat.card (PhysicalBitFilter.Γ k)) +
    (∑ l : Bool, statementSize M (M.m l)) = _
  rw [reg,labels,stackCount,alph,sizes]
  omega

theorem takeMachine (n : ℕ) : Nonempty (PhysicalTapeUpdate.AffineMachine (takeControl n) 2 2 raw raw (List.take n)) :=
  PhysicalBitFilter.affine (Fin.last n) step raw raw (List.take n) (fun xs => take_output (Fin.last n) xs)

theorem key_size : runningBits = 126592 ∧ takeControl runningBits = 379805 ∧ inputBits = 4295222541 := by
  rw [take_cost]
  decide

noncomputable def takeRunning (e : Expr) : Expr :=
  .charged (takeControl runningBits) 2 2 (List.take runningBits) (takeMachine runningBits) e

variable (a : Application) (seed : List UInt8)
private abbrev T := (a.lane seed).types

theorem running_prefix (proof : FinalProof (T a seed) (T a seed).RunningWitness) :
    (seedBits ((a.lane seed).clearProofBytes proof)).take runningBits =
      seedBits (laneAccBytes proof.running) := by
  have len : (seedBits (laneAccBytes proof.running)).length = runningBits := by
    rw [seedBits_length,LaneCost.accumulator_size]
    rfl
  have takeHead (bs tail : List UInt8) :
      (seedBits (bs++tail)).take (seedBits bs).length = seedBits bs := by
    simp only [seedBits,List.flatMap_append,List.take_left]
  rw [← len]
  unfold LaneIVC.clearProofBytes
  simp only [List.append_assoc]
  rw [takeHead]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalUpdatePrefix
