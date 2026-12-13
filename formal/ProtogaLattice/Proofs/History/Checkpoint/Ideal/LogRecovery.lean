import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LogDecode

/-! # Reconstructing a representative execution from the observer input alone -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointPermutation (Block)
open SeededRecursiveUpdate (Seed seedWire)

def takeSeed (bits : List Bool) := seedWire.decode (bits.take 256)

theorem seed_prefix (z : Seed) (tail : List Bool) :
    takeSeed (seedBits (List.ofFn z) ++ tail) = some z ∧
    (seedBits (List.ofFn z) ++ tail).drop 256 = tail := by
  have size : (seedBits (List.ofFn z)).length = 256 := by
    rw [seedBits_length,List.length_ofFn]
  rw [takeSeed,List.take_left' size,List.drop_left' size]
  exact ⟨(seedWire.canonical _ z).mpr rfl,rfl⟩

def readTrial (b cap : ℕ) (xs : List Bool) : Option (Trial b cap) := do
  let z ← takeSeed xs
  let (t,ys) ← takeWord b (xs.drop 256)
  let (u,bs) ← takeWord cap ys
  let log ← readLog (bs.length / 2048) bs
  return (z,t,extend log,u)

variable {b cap J : ℕ}
theorem read_observation (obs : Observer b cap J) (z : Seed) (t : Word b) (p : World) (u : Word cap) :
    readTrial b cap (observed obs (z,t,p,u)) =
      some (z,t,extend ((obs z t u).val.trace p),u) := by
  have len (log : List (Block × Block)) : (logBits log).length / 2048 = log.length := by
    rw [log_size,Nat.mul_div_cancel_left _ (by decide)]
  simp only [readTrial,observed,List.append_assoc,(seed_prefix z _).1,(seed_prefix z _).2,
    word_prefix,len,log_roundtrip,Option.bind_eq_bind,Option.bind_some]
  rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
