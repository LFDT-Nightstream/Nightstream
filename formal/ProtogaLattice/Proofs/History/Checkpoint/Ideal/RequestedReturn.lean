import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RequestedSearch

/-! # Stopping immediately on original evidence and restarting from one saved cache -/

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
local notation "rate" => bitPrice slack k
local notation "rule" => select a seed A slack m
local notation "trial" => measuredDraw a seed A slack m N k rate
local notation "u" => 320+slack
local notation "v" => 1024*k
local notation "original" => originalPrice a seed A slack m rate

noncomputable def streamReturn (i : Sample slack m) : BitSource slack k (Option (ReturnProof a seed)) :=
  match S i with
  | none => .finish none
  | some key =>
    match (R i).bind (fun x => joinForks x x) with
    | some e => .finish (some e)
    | none => streamSearch a seed A slack m N k key i (loadKey key) n

attribute [local irreducible] streamSearch route returnRun

theorem return_law (i : Sample slack m) (g : Option (ReturnProof a seed) → ℕ → ℝ) :
    (streamReturn a seed A slack m n N k i).law u v (fun x d => g x (original i+d)) =
      𝔼 t : T, g (recover a seed A slack m n N k rate i t).1 (recover a seed A slack m n N k rate i t).2 := by
  unfold streamReturn recover
  dsimp only
  cases hit : S i with
  | none => simp [Source.law]
  | some key =>
    simp only [returnRun]
    cases (R i).bind (fun x => joinForks x x) with
    | some => simp [Source.law]
    | none => exact search_law a seed A slack m n N k key i hit _

theorem return_same (p : World) (t r : Bits slack m) (eq : R (p,r) = R (p,t)) :
    streamReturn a seed A slack m n N k (p,r) = streamReturn a seed A slack m n N k (p,t) := by
  have addr : S (p,r) = S (p,t) := by
    unfold route
    rw [eq]
    rfl
  unfold streamReturn
  rw [addr,eq]
  cases S (p,t) with
  | none => rfl
  | some key =>
    have same : privateStream a seed A slack m N k key (p,r) =
        privateStream a seed A slack m N k key (p,t) := by
      funext base
      have dec : decideReturn a seed A slack m key (p,r) = decideReturn a seed A slack m key (p,t) := by
        funext z
        unfold decideReturn joinLog select
        rw [eq]
      rw [privateStream,privateStream,dec]
    cases (R (p,t)).bind (fun x => joinForks x x) with
    | some => rfl
    | none =>
      induction n with
      | zero => simp only [streamSearch]
      | succ j ih =>
        simp only [streamSearch,same]
        apply congrArg (Source.bind _)
        funext e
        cases e with
        | none => exact ih
        | some => rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
