import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RequestedReturn
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RequestedStart

/-! # One request stream for the original search and all private returns -/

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
local notation "P" => Demand.pair a seed A slack m
local notation "full" => recover a seed A slack m n N k rate
local notation "rest" => streamReturn a seed A slack m n N k

noncomputable def recoveryStream (p : World) : BitSource slack k (Option (ReturnProof a seed)) :=
  let first := ((P).original (D := Packet 1024 k) p).record (blankCoins slack m)
  (Source.stream (first.map Prod.fst)).bind fun t => rest (p,t)

variable (p : World)
local notation "replay" => recoveryStream a seed A slack m n N k p
attribute [local irreducible] streamReturn recover

theorem recovery_law (g : Option (ReturnProof a seed) → ℕ → ℝ) :
    (replay).law u v g =
      𝔼 r, 𝔼 t : T, g (full (p,r) t).1 (full (p,r) t).2 := by
  unfold recoveryStream
  dsimp only
  rw [Source.law_bind,Demand.original_law]
  apply expect_congr rfl
  intro r _
  rw [Demand.supply_pair,Plan.retries_pair]
  have same := retained_splice a seed A slack m (p,r) (blankCoins slack m)
  dsimp only [pairDraws] at same
  rw [return_same a seed A slack m n N k p _ _ same]
  have law := return_law a seed A slack m n N k (p,r) g
  simp only [originalPrice,bitPrice,Nat.zero_mul,Nat.zero_add,pairDraws] at law
  exact law

noncomputable def limited (cap : ℕ) := (replay).cap u v cap

theorem limited_fits (cap : ℕ) : (limited a seed A slack m n N k p cap).Fits u v cap :=
  Source.cap_fits _ _ _ _

theorem limited_law (cap : ℕ) (g : Option (Option (ReturnProof a seed)) → ℝ) :
    (limited a seed A slack m n N k p cap).law u v (fun x _ => g x) =
      𝔼 r, 𝔼 t : T, g (if (full (p,r) t).2 ≤ cap then some (full (p,r) t).1 else none) := by
  unfold limited
  rw [Source.cap_law,recovery_law]
  apply expect_congr rfl
  intro r _
  apply expect_congr rfl
  intro t _
  split <;> rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
