import ProtogaLattice.Proofs.History.Checkpoint.Ideal.CachedPlan
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.MeterExample

/-! # Stopping on the same private trial with a shared immutable starting cache -/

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

theorem until_within {X Y : Type} (f g : X → Option Y × ℕ) (test : Y → Bool)
    (ok : ∀ x, Within (f x) (g x)) (n : ℕ) (t : Retry.Tape X n) :
    Within (untilMatch f test n t) (untilMatch g test n t) := by
  induction n with
  | zero => exact ⟨rfl,le_rfl⟩
  | succ n ih =>
    obtain ⟨x,t⟩ := t
    simp only [untilMatch,(ok x).1]
    split
    · exact ok x
    · exact ⟨(ih t).1,Nat.add_le_add (ok x).2 (ih t).2⟩

attribute [local irreducible] Good candidate joinForks retained visitKey
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N k : ℕ)
local notation "S" => route a seed A slack m
local notation "R" => retained a seed A slack m
local notation "T" => Retry.Tape (Coins slack m N k) n
local notation "rate" => treePrice 1024 k
local notation "rule" => select a seed A slack m

noncomputable def cachedDraw (base : Cache Block) (c : Coins slack m N k) :=
  let plan := Plan.pair a seed A slack m c.1
  let out := Cache.execute blockCodec block_fits k plan base (limit N m) c.2
  (out.1.map (Prod.mk c.1),out.2)

theorem cached_search (key : VisitKey) (i : Sample slack m) (t : T) :
    Within (untilMatch (cachedDraw a seed A slack m N k (Cache.load blockCodec block_fits key.2).1)
      (rule key i) n t) (untilMatch (measuredDraw a seed A slack m N k rate key) (rule key i) n t) := by
  apply until_within
  intro c
  have step := Cache.execute_le blockCodec block_fits k (Plan.pair a seed A slack m c.1)
    (Cache.load_matches blockCodec block_fits key.2) (limit N m) c.2
  exact ⟨congrArg (Option.map (Prod.mk c.1)) step.1,step.2.trans (Nat.le_add_left _ _)⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
