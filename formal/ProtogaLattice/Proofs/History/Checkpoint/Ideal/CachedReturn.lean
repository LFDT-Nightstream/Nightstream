import ProtogaLattice.Proofs.History.Checkpoint.Ideal.CachedSearch

/-! # Loading a reached prefix once and discarding each private trial's updates -/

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
attribute [local irreducible] Good candidate joinForks retained visitKey
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N k : ℕ)
local notation "S" => route a seed A slack m
local notation "R" => retained a seed A slack m
local notation "T" => Retry.Tape (Coins slack m N k) n
local notation "rate" => treePrice 1024 k
local notation "rule" => select a seed A slack m

def loadBound (N : ℕ) := N * (4*(1024+1))

noncomputable def cachedReturn (key : VisitKey) (i : Sample slack m) (t : T) :
    Option (ReturnProof a seed) × ℕ :=
  match (R i).bind (fun x => joinForks x x) with
  | some e => (some e,0)
  | none =>
    let base := Cache.load blockCodec block_fits key.2
    let found := untilMatch (cachedDraw a seed A slack m N k base.1) (rule key i) n t
    (found.1.bind (joinLog a seed A slack m i),base.2 + found.2)

noncomputable def cachedRecover (i : Sample slack m) (t : T) : Option (ReturnProof a seed) × ℕ :=
  match S i with
  | none => (none,0)
  | some key => cachedReturn a seed A slack m n N k key i t

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem cache_recovery (i : Sample slack m) (t : T) :
    let ref := recover a seed A slack m n N k rate i t
    Within (cachedRecover a seed A slack m n N k i t) (ref.1,loadBound N + ref.2) := by
  unfold cachedRecover recover
  dsimp only
  cases hit : S i with
  | none => exact ⟨rfl,Nat.zero_le _⟩
  | some key =>
    unfold cachedReturn returnRun
    cases (R i).bind (fun x => joinForks x x) with
    | some => exact ⟨rfl,Nat.zero_le _⟩
    | none =>
      have start : (Cache.load blockCodec block_fits key.2).2 ≤ loadBound N := by
        rw [Cache.load_cost]
        exact Nat.mul_le_mul_right _ (saved_size a seed A slack m i key hit N budget)
      have found := cached_search a seed A slack m n N k key i t
      exact ⟨congrArg (fun v => v.bind (joinLog a seed A slack m i)) found.1,
        Nat.add_le_add start (found.2.trans (Nat.le_add_left _ _))⟩

theorem cache_sound (i : Sample slack m) (t : T) (e : ReturnProof a seed)
    (got : (cachedRecover a seed A slack m n N k i t).1 = some e) :
    ∃ row, result A (initial a seed slack m i) = some row ∧ Proves (statement a seed row.1) e :=
  recover_sound a seed A slack m n N k rate i t e
    ((cache_recovery a seed A slack m n N k budget i t).1.symm.trans got)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
