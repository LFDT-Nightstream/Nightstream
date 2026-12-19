import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowDraw
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowWalk
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowCap

/-! # Identical reports and reservations for ideal completions in the metered loop -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointPermutation (Block)
open CheckpointPairFuel (limit)
open CheckpointFullOutput (blockCodec)
open HistoryFoldCollision FinalResponse
open Restoration (selection reading)
open Lazy (Saved joinSaved)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d : ℕ)
local notation "V" => visited a seed A slack m
local notation "P" => pick a seed A slack m
local notation "front" => scan a seed A slack m
local notation "back" => replay a seed A slack m
local notation "readAt" => read a seed A slack m
variable (k : VisitKey) (i : Sample slack m)
noncomputable def snapshot (j : pool V k) := view a seed A slack m k j.val

local notation "obs" => snapshot a seed A slack m k
local notation "coins" => Coins slack m N d
local notation "privateDraw" => draw a seed A slack m N d k
local notation "searchAt" => seek V P n k
local notation "T" => ReturnTape a seed A slack m n k
open Lazy (walkRows)

noncomputable def finish {a : Application} {seed : List UInt8} (r : Reply a seed)
    (s : Option (Reply a seed)) : Option (ReturnProof a seed) :=
  s.bind fun v => r.bind fun x => v.bind (joinSaved x)

noncomputable def spent (t : T) :=
  prefixCost (fun j : pool V k => ((obs) j).2) n t (searchAt t).2

theorem as_step : (obs) =
    step (returns V P k) (fun j => front j.val) (fun j => back j.val) (fun j => readAt j.val) := by
  funext j
  by_cases h : P j.val = some k <;> simp [snapshot,step,returns,reached,view,h]

theorem charge_eq (t : T) :
    front i + back i + spent a seed A slack m n k t = calls a seed A slack m n k i t := by
  unfold spent calls rowCalls seek
  rw [as_step a seed A slack m k,prefix_charge]
  omega

theorem walk_value (t : T) (l : ℕ) :
    walkRows (fun j => some ((obs) j)) n t l =
      if spent a seed A slack m n k t ≤ l then (searchAt t).1.map (fun j => readAt j.val)
      else none := by
  unfold spent seek
  rw [as_step a seed A slack m k,walk_eq]

theorem ideal_eq (t : T) (L : ℕ) (fits : front i + back i ≤ L) :
    finish (readAt i) (walkRows (fun j => some ((obs) j)) n t (L - (front i + back i))) =
      within a seed A slack m n k i L t := by
  rw [walk_value,within,← charge_eq]
  simp only [Nat.le_sub_iff_add_le fits,Nat.add_comm (spent ..)]
  split
  · unfold finish run
    cases (searchAt t).1 <;> rfl
  · rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
