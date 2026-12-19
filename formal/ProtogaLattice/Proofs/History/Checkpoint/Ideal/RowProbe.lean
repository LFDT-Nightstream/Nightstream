import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowCost
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PrivatePair

/-! # One private scan and conditional replay sharing a permutation cache -/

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
abbrev Reply (a : Application) (seed : List UInt8) := Option (Saved a seed)

noncomputable def probe (b : Bits slack m) : RoK.OracleComp Block Block (Option (Reply a seed)) :=
  (selection a seed A).bind fun h =>
    if h = some k then some <$> reading a seed A slack m b else .pure none

noncomputable def view : Option (Reply a seed) × ℕ :=
  if P i = some k then (some (readAt i),front i + back i) else (none,front i)

theorem replay_calls (hit : P i = some k) :
    ((reading a seed A slack m i.2).trace i.1).length = back i := by
  obtain ⟨_,_,clean,_⟩ := (selected_row a seed A slack m k i).mp hit
  rw [replay,Restoration.readCost,ite_eq_right clean]

local notation "trial" => probe a seed A slack m k

theorem observed :
    (((trial) i.2).run i.1,(((trial) i.2).trace i.1).length) = view a seed A slack m k i := by
  rw [probe,RoK.OracleComp.run_bind,RoK.OracleComp.trace_bind,List.length_append,view]
  by_cases hit : P i = some k
  · rw [ite_eq_left hit]
    unfold pick at hit
    simp only [hit,ite_true,RoK.OracleComp.run_map,RoK.OracleComp.trace_map]
    rw [replay_calls a seed A slack m k i hit]
    rfl
  · rw [ite_eq_right hit]
    unfold pick at hit
    simp only [ite_eq_right hit,RoK.OracleComp.trace,RoK.OracleComp.run,List.length_nil,Nat.add_zero]
    rfl

theorem selects (j : pool V k) :
    (view a seed A slack m k j.val).1.isSome = returns V P k j := by
  by_cases h : P j.val = some k <;> simp [view,returns,reached,h]

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem probe_bound :
    (((trial) i.2).trace i.1).length ≤ N + limit N m := by
  have eq := congrArg Prod.snd (observed a seed A slack m k i)
  change (((trial) i.2).trace i.1).length = _ at eq
  rw [eq,view]
  split
  · exact Nat.add_le_add (scan_bound a seed A slack m i N budget) (replay_bound a seed A slack m i N budget)
  · exact (scan_bound a seed A slack m i N budget).trans (Nat.le_add_right ..)

theorem prefix_bound (hit : P i = some k) : k.2.length ≤ N := by
  obtain ⟨e,_,rfl⟩ := mem_image.mp (cover a seed A slack m i k hit)
  unfold visitKey
  dsimp only
  split
  next s found =>
    rw [RoK.SelectedCheckpoint.inspect,ite_eq_right (by simp)] at found
    simpa only [List.length_nil,zero_add] using CheckpointBlockChosen.found_length _
      (CheckpointBlockChosen.checkedProgram a seed A) [] i.1 s N
        (CheckpointBlockWork.mixed_bound a seed _ N budget) found
  exact Nat.zero_le _

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
