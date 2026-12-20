import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowReserve
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowWord

/-! # A mismatched row leaves every private ring coin available -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile
open CheckpointBlockChosen (Producer)
open CheckpointPermutation (Block)
open Restoration (selection reading)
open CheckpointNestedBlock (Coin)
open Lazy (Demand Plan)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m : ℕ)

noncomputable def readingPlan : Demand (Coin slack) Block (Reply a seed) m :=
  (Demand.pair a seed A slack m).map (Option.map (Lazy.saveReading a seed))

noncomputable def originalPlan : Demand (Coin slack) Block (Option (VisitKey × Reply a seed)) m :=
  Demand.thenDo (selection a seed A) fun
    | none => .pure none
    | some h => (readingPlan a seed A slack m).map fun r => some (h,r)

noncomputable def trialPlan (k : VisitKey) : Demand (Coin slack) Block (Option (Reply a seed)) m :=
  Demand.thenDo (selection a seed A) fun h =>
    if h = some k then (readingPlan a seed A slack m).map some else .pure none

theorem original_plan (b : Bits slack m) :
    ((originalPlan a seed A slack m).supply b).erase = start a seed A slack m b := by
  rw [originalPlan,Demand.supply_then,Plan.erase_then,start]
  apply congrArg (RoK.OracleComp.bind _)
  funext h
  cases h with
  | none => rfl
  | some k =>
    simp only [readingPlan,Demand.supply_map,Demand.supply_pair,Plan.erase_map,Plan.erase_pair,reading]

theorem trial_plan (k : VisitKey) (b : Bits slack m) :
    ((trialPlan a seed A slack m k).supply b).erase = probe a seed A slack m k b := by
  rw [trialPlan,Demand.supply_then,Plan.erase_then,probe]
  apply congrArg (RoK.OracleComp.bind _)
  funext h
  split
  · simp only [readingPlan,Demand.supply_map,Demand.supply_pair,Plan.erase_map,Plan.erase_pair,reading]
  · rfl

theorem miss_keeps_coins (k : VisitKey) :
    Demand.Leaves (fun x j => x = none → j = m) (trialPlan a seed A slack m k) := by
  apply Demand.leaves_then
  intro h
  split
  · exact Demand.leaves_map _ _ _ (fun _ _ eq => nomatch eq)
  · exact fun _ => rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
