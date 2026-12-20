import ProtogaLattice.Proofs.History.Checkpoint.Ideal.CompleteLog
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ObservedPrefix

/-! # Recognizing the original route from a sampled trace -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointFullOutput CheckpointPairFuel

open CheckpointInitialBlock (rawInput)
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m : ℕ)
local notation "O" => observe a seed A slack m
local notation "S" => route a seed A slack m
local notation "R" => retained a seed A slack m

def rebuild (v : View a seed slack m) : Sample slack m := (extend v.2.2,v.1)

theorem replay_log (i : Sample slack m) : O (rebuild a seed slack m (O i)) = O i :=
  congrArg (Prod.mk i.2) (record_extend (CheckpointPairProgram.run a seed A slack m i.2) i.1)

theorem kept_rows (i : Sample slack m) (clean : ¬ escape a seed A i.1) :
    (R i).map (fun x => x.val.first) = (O i).2.1.map (fun r => r.original) := by
  change _ = ((CheckpointPairProgram.run a seed A slack m i.2).run i.1).map _
  rw [CheckpointPairProgram.value,retained,ite_eq_right clean]
  unfold suppliedPair replayWorld
  cases h : (CheckpointPhysicalPair.counted a seed A slack m i.2 i.1).1 with
  | none => simp [idle]
  | some z =>
    let fork : Fork a seed A := ⟨_,counted_fork a seed A slack m i.1 i.2 clean z h⟩
    rw [(attempt_iff A (environment a seed i.1) (environment a seed z.2.1) fork).mpr ⟨rfl,rfl⟩]
    rfl

theorem route_preserved (i j : Sample slack m) (same : O i = O j) : S i = S j := by
  have log := checked_log a seed A slack m i j same
  have esc : escape a seed A i.1 ↔ escape a seed A j.1 := by unfold escape; rw [log]
  by_cases clean : escape a seed A i.1
  · simp [route,retained,clean,esc.mp clean]
  have rows := kept_rows a seed A slack m i clean
  rw [same,← kept_rows a seed A slack m j (mt esc.mpr clean)] at rows
  unfold route
  cases hi : R i <;> cases hj : R j <;> simp only [hi,hj,Option.map_none,Option.map_some,
    Option.some.injEq,reduceCtorEq] at rows ⊢
  next x y =>
    unfold keyOf
    rw [← rows]
    exact key_from_log a seed A i.1 j.1 x.val.first log (retained_origin a seed A slack m i x hi).2.1 clean

noncomputable def select : Rule a seed slack m :=
  fun key _ v => reached S (rebuild a seed slack m v) key

theorem recognizes : Recognizes a seed A slack m (select a seed A slack m) := by
  intro i key hit j
  unfold select returns reached
  simp only [route_preserved a seed A slack m _ j.val (replay_log a seed A slack m j.val)]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
