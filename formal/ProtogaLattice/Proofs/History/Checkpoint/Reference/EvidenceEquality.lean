import ProtogaLattice.Proofs.History.Checkpoint.Reference.EvidenceCost
import ProtogaLattice.Implementation.Machines.Tapes.FramedEqual

/-! # Finite-machine comparison of reference evidence messages and four-word digests -/

namespace ProtogaLattice.Exec.IVC.CheckpointEvidenceEquality
open AdaptiveFoldGame Protocols.IVC FoldProjectionMachine Turing
local notation "F" => Fin Params.v1Modulus

def encode (xs : List F) := seedBits (Duplex.bytesOfElems xs)

theorem injective : Function.Injective encode := by
  intro x y eqn
  have octets := congrArg readOctets eqn
  simp only [encode,readOctets_seedBits,Option.some.injEq] at octets
  have words := congrArg (Duplex.elemsOfBytes (q := Params.v1Modulus)) octets
  simpa only [Circuit.elemsOfBytes_bytesOfElems (by decide : Params.v1Modulus ≤ 2^64)] using words

theorem length (xs : List F) : (encode xs).length = 64 * xs.length := by
  rw [encode,seedBits_length,Circuit.length_bytesOfElems]
  omega

def input (x y : List F) := machineInput (frame (encode x) (encode y)) []

theorem equal (x y : List F) :
    Nonempty (TM2OutputsInTime FramedEqual.machine.tm (input x y) (some [decide (x=y)])
      (64 * max x.length y.length + 64*y.length + 64*x.length + 3)) := by
  let steps := (FramedEqual.tally (encode x).reverse (encode y).reverse + ((encode y).length+1)) + ((encode x).length+1)
  refine ⟨{steps := steps, evals_in_steps := ?_, steps_le_m := ?_}⟩
  · change FramedEqual.Steps steps (initList _ (input x y)) (haltList _ [decide (x=y)])
    simpa only [steps,input,injective.eq_iff] using FramedEqual.steps (encode x) (encode y)
  · simp only [steps,FramedEqual.tally,List.length_reverse,length]
    omega

theorem digest (tag : F × F) (x y : List F) (different : x ≠ y) :
    let left := Duplex.hash Duplex.v1 tag x 4
    let right := Duplex.hash Duplex.v1 tag y 4
    Nonempty (TM2OutputsInTime FramedEqual.machine.tm (input left right)
      (some [(CheckpointEvidenceCost.compare tag x y).run Duplex.v1.permute]) 771) := by
  dsimp only
  have eqn : (CheckpointEvidenceCost.compare tag x y).run Duplex.v1.permute =
      decide (Duplex.hash Duplex.v1 tag x 4 = Duplex.hash Duplex.v1 tag y 4) := by
    apply Bool.eq_iff_iff.mpr
    rw [CheckpointEvidenceCost.value,decide_eq_true_iff,and_iff_right different]
  rw [eqn]
  simpa only [length_hash,max_self] using equal (Duplex.hash Duplex.v1 tag x 4) (Duplex.hash Duplex.v1 tag y 4)

end ProtogaLattice.Exec.IVC.CheckpointEvidenceEquality
