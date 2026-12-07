import ProtogaLattice.Implementation.IVC.Scheme.Update.Witness.Stream
import ProtogaLattice.Implementation.IVC.Scheme.Update.Fresh.ColumnMachine
import ProtogaLattice.Implementation.Machines.Bytecode.CompiledByteProgram

/-! # Decoding either DR-033 span with a single tagged byte machine
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveSpanMachine
open Protocols.IVC Turing FreshColumnMachine CompilerModel.CompilerCCS
open Circuit AdaptiveWitnessStream

def branch (n : ℕ) := BytePipeline.thenRun (unpackProgram n false) (BytePipeline.BlockFold.program FreshDigitArithmetic.program 64 64)

def compiled (n : ℕ) := BytePipeline.Compiled.ofProgram (branch n)
def selected := (compiled 1).choice (compiled 41)
def program : BytePipeline.Program selected.K selected.L selected.V := selected.body

theorem computes (a : Application) (seed : List UInt8) (x : FreshColumnBatch.Pair) (j : Fin a.spans.length) :
    Nonempty (TM2OutputsInTime program.tm
      (UInt8.ofNat a.spans[j].word :: columnBytes a (column a j) (.inl x))
      (some (FieldMachine.packed (((a.relation seed).read x.2).1.witness (AdaptiveWitnessStream.index a j)))) 131) := by
  have run := decoder_time a (column a j) seed x.1 x.2
  unfold decoder at run
  rw [decide_eq_false (nonzero a j),column_width] at run
  have eqn := FreshStateWitness.witness_read a seed x (AdaptiveWitnessStream.index a j)
  change _ = (a.lane seed).lay.decodeAt x.2 (column a j) at eqn
  rw [eqn]
  cases h : a.spans[j] with
  | lane => rw [h] at run; exact ByteChoice.choose_left _ _ _ _ _ run
  | field => rw [h] at run; exact ByteChoice.choose_right _ _ _ _ _ run

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveSpanMachine
