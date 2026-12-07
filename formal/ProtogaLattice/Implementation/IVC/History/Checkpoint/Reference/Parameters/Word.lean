import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.ReverseWriter
import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.OpeningParts
import ProtogaLattice.Implementation.IVC.Scheme.Update.Fresh.Counter
import ProtogaLattice.Proofs.Compiler.Field.Bits

/-! # Streaming canonical argument words onto the key-request tape -/

namespace ProtogaLattice.Exec.IVC.CheckpointParameterWord
open Turing Protocols.IVC AdaptiveFoldGame PhysicalBitProgram PhysicalTapeUpdate CompilerModel CompilerCCS
theorem numeral (n : ℕ) (pos : 0 < n) :
    n.bits.reverse.map CompilerAig.ascii = CellReader.digits n := by
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    by_cases small : n < 2
    · interval_cases n; rfl
    · have h : 2 ≤ n := by omega
      rw [FieldBits.digit_succ n h]
      have eqn : Nat.bit (n.testBit 0) (n/2) = n := Nat.bit_bodd_div2 n
      have nz : n/2 ≠ 0 := by omega
      have decomp : n.bits = n.testBit 0 :: (n/2).bits := by
        conv_lhs => rw [←eqn]
        exact Nat.bits_append_bit _ _ (by omega)
      rw [decomp,List.reverse_cons,List.map_append,ih (n/2) (Nat.div_lt_self pos (by decide)) (by omega)]
      rfl

def format : CheckpointReverseWriter.Format :=
  ⟨fun b => seedBits [CompilerAig.ascii b],seedBits [44],seedBits [48]⟩

noncomputable def word := CheckpointReverseWriter.writer format

theorem chunks (xs : List Bool) : CheckpointReverseWriter.chunks format xs = seedBits (xs.reverse.map CompilerAig.ascii) := by
  simp only [CheckpointReverseWriter.chunks,format,seedBits,List.flatMap_cons,List.flatMap_nil,List.append_nil,List.flatMap_map]

theorem word_eval (n : ℕ) :
    word.eval (CanonicalStageWire.nat.encode n) = seedBits (CompilerModel.bits [n]) := by
  rw [FreshCounter.canonical_bits]
  change CheckpointReverseWriter.result format n.bits = _
  by_cases zero : n = 0
  · subst n; rfl
  · obtain ⟨pre,nonempty⟩ := FreshCounter.last_one n zero
    have someDigits : n.bits.isEmpty = false := by simp [nonempty]
    simp only [CheckpointReverseWriter.result,someDigits,Bool.false_eq_true,ite_false,chunks,numeral n (by omega)]
    change seedBits (CellReader.digits n) ++ seedBits [44] = seedBits ((CellReader.digits n ++ [44]) ++ [])
    rw [List.append_nil]
    exact (List.flatMap_append ..).symm

end ProtogaLattice.Exec.IVC.CheckpointParameterWord
