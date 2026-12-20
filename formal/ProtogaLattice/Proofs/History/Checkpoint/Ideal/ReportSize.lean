import ProtogaLattice.Proofs.History.Checkpoint.Ideal.WitnessMass
import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.OpeningParts

/-! # Canonical bit lengths and tag bits of reports from the one-step return -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open PhysicalOpeningParts
local notation "pack" => CheckpointPhysicalReport.encode

def rawReport (wire : Option (List UInt8)) : List Bool := (wire.map seedBits).getD []
def accBits (x : Acc) := seedBits (laneAccBytes x)
def accWidth := 15824 * 8

theorem acc_size (x : Acc) : (accBits x).length = accWidth := by
  rw [accBits,seedBits_length,LaneCost.accumulator_size]
  rfl

theorem digest_bits (x y : Acc) :
    rawReport (some (pack (.digest x y))) = seedBits [0] ++ (accBits x ++ accBits y) := by
  change seedBits (0 :: laneAccBytes x ++ laneAccBytes y) = _
  simp only [accBits,seedBits,List.flatMap_cons,List.flatMap_nil,List.append_nil,List.flatMap_append,List.append_assoc]

theorem kernel_bits (z : Kernel) :
    rawReport (some (pack (.msis z))) = seedBits [1] ++ vecBytes z :=
  broken z

theorem report_sizes (x y : Acc) (z : Kernel) :
    (rawReport (some (pack (.digest x y)))).length = 253192 ∧
    (rawReport (some (pack (.msis z)))).length = 2^31 + 8 := by
  rw [digest_bits,kernel_bits]
  simp only [List.length_append,seedBits_length,List.length_cons,List.length_nil,acc_size,vec_length]
  exact ⟨rfl,rfl⟩

theorem report_bound {a : Application} {seed : List UInt8} (e : Option (ReturnProof a seed)) :
    (rawReport (reportBytes e)).length ≤ 2^31 + 8 := by
  unfold reportBytes
  split
  · rw [kernel_bits,List.length_append,seedBits_length,vec_length]; exact le_rfl
  · rw [digest_bits,List.length_append,List.length_append,seedBits_length,acc_size,acc_size]
    decide
  · exact Nat.zero_le _

theorem digest_split (x y : Acc) :
    let body := (rawReport (some (pack (.digest x y)))).drop 8
    body.take accWidth = accBits x ∧ body.drop accWidth = accBits y := by
  have len : (seedBits [0]).length = 8 := by rw [seedBits_length]; rfl
  simp only [digest_bits,← len,List.drop_left,← acc_size x,List.take_left,and_self]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
