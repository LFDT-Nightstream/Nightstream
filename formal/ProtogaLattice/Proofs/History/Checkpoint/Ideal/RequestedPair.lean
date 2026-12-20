import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RequestedCost
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.CachedSearch

/-! # Price and recorded prefix of a private pair requested from independent sources -/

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

def loadKey (key : VisitKey) := (Cache.load blockCodec block_fits key.2).1

def blankCoins (slack : ℕ) : (i : ℕ) → Bits slack i
  | 0 => ()
  | i+1 => (fun _ => false,blankCoins slack i)

noncomputable def privateSupply (base : Cache Block) :=
  (Demand.pair a seed A slack m).request blockCodec block_fits k base (limit N m)

noncomputable def requestedPair (base : Cache Block) :
    Supply (Coin slack) (Packet 1024 k) (Option (View a seed slack m)) m (limit N m) :=
  ((privateSupply a seed A slack m N k base).record (blankCoins slack m)).map fun z =>
    z.2.1.map (Prod.mk z.1)

variable (key : VisitKey) (c : Coins slack m N k)
local notation "P" => privateSupply a seed A slack m N k (loadKey key)

theorem private_cost (x y : ℕ) :
    ((P).run x y c.1 c.2).2 =
      (measuredDraw a seed A slack m N k ⟨0,0,y,x⟩ key c).2 := by
  unfold privateSupply measuredDraw loadKey
  dsimp only
  rw [Demand.request_cost blockCodec block_fits k x y _
    (Cache.load_matches blockCodec block_fits key.2),Demand.supply_pair,Nat.zero_add]

theorem private_value :
    ((P).run u v c.1 c.2).1.1.map (Prod.mk c.1) = (trial key c).1 := by
  unfold privateSupply measuredDraw loadKey
  rw [Demand.request_value,Demand.supply_pair]
  have ok := (Cache.loaded_plan blockCodec block_fits k (Plan.pair a seed A slack m c.1)
    key.2 (limit N m) c.2).2.1
  rw [ok,Plan.execute_value]
  dsimp only
  rw [Plan.execute_value]

theorem requested_eq :
    (requestedPair a seed A slack m N k (loadKey key)).run u v c.1 c.2 =
      ((trial key c).1.map (fun z => refill z (blankCoins slack m)
        (measuredDraw a seed A slack m N k probePrice key c).2),(trial key c).2) := by
  unfold requestedPair
  rw [Supply.run_map,Supply.run_record]
  dsimp only
  rw [private_cost a seed A slack m N k key c 1 0,private_cost a seed A slack m N k key c u v,
    ← private_value a seed A slack m N k key c,Option.map_map]
  rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
