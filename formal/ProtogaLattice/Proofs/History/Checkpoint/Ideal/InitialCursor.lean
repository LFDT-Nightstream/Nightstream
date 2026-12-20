import ProtogaLattice.Proofs.History.Checkpoint.Ideal.InitialCoins
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LoggedReturn

/-! # Resuming the private continuation after precisely the used initial coins -/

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
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N k : ℕ)
local notation "coinCode" => Equiv.refl (Coin slack)
local notation "packetCode" => Source.packetBits 1024 k
local notation "rest" => streamReturn a seed A slack m n N k
attribute [local irreducible] retained streamReturn Demand.pair

def firstCoins {b : ℕ} (t : Word b) : Bits slack m :=
  Source.decodeCoins coinCode m (blankCoins slack m) b t

theorem cursor (p : World) (b : ℕ) (t : Word b) :
    singleTape a seed A slack m n N k p b t =
      let i : Sample slack m := (p,firstCoins slack m t)
      Source.resume coinCode packetCode (rest i) (pairDraws a seed A slack m i) b t := by
  rw [singleTape,limited,Source.consume_cap,recoveryStream]
  dsimp only
  rw [Source.coins_then coinCode packetCode _ (blankCoins slack m)]
  dsimp only
  erw [Supply.run_map,Supply.run_record]
  dsimp only
  erw [Demand.original_cost,one_mul,Demand.supply_pair,Plan.retries_pair]
  have same := retained_splice a seed A slack m (p,firstCoins slack m t) (blankCoins slack m)
  exact congrArg (fun s => Source.resume coinCode packetCode s (pairDraws a seed A slack m (p,firstCoins slack m t)) b t)
    (return_same a seed A slack m n N k p _ _ same)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
