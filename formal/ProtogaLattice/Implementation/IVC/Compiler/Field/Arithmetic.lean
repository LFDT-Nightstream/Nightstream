import ProtogaLattice.Proofs.Compiler.Field.Codec
import ProtogaLattice.Implementation.Machines.Bytecode.AfterBytePrefix

/-!
# Source-gate field arithmetic on the compiler's canonical wire encoding
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.FieldArithmetic

open Turing Protocols.IVC BytePipeline
open MatrixReader (word)

def bitProgram (mul : Bool) : BytePipeline.Program (LaneCost.ByteProgram.StackId ((FieldCircuit.graph mul).aig.decls.size+(64+64)))
    Unit UInt8 := ⟨.inr false,(),0,(FieldMachine.machine mul).m⟩

def packPair := thenRun (FieldCodec.program true) (AfterBytePrefix.program (FieldCodec.program true) 64)

def program (mul : Bool) := thenRun (thenRun packPair (bitProgram mul)) (FieldCodec.program false)

set_option synthInstance.maxSize 512 in
/-- Consume two comma-delimited canonical operands and return their reduced sum or product,
with every trailing byte preserved. Both operations have the same uniform bound. -/
theorem compute_time (mul : Bool) (x y : F) (tail : List UInt8) :
    Nonempty (TM2OutputsInTime (program mul).tm (word x.val ++ (word y.val ++ tail))
      (some (word (FieldCircuit.value mul x y).val ++ tail)) 659) := by
  have left := FieldCodec.pack_time x (word y.val ++ tail)
  have right := FieldCodec.pack_time y tail
  have second := AfterBytePrefix.map_time (FieldCodec.program true) (FieldMachine.packed x) _ _ 195 right
  have len : (FieldMachine.packed x).length=64 := List.length_ofFn
  rw [len] at second
  have packed := thenRun_time (FieldCodec.program true) (AfterBytePrefix.program (FieldCodec.program true) 64)
    _ _ _ _ _ left second
  have arithmetic : Nonempty (TM2OutputsInTime (bitProgram mul).tm (FieldMachine.packed x ++ (FieldMachine.packed y ++ tail))
      (some (FieldMachine.packed (FieldCircuit.value mul x y) ++ tail)) 1) :=
    ⟨{ steps := 1,steps_le_m := le_rfl,evals_in_steps := FieldMachine.steps mul x y tail }⟩
  have evaluated := thenRun_time packPair (bitProgram mul) _ _ _ _ _ packed arithmetic
  exact thenRun_time (thenRun packPair (bitProgram mul)) (FieldCodec.program false) _ _ _ _ _
      evaluated (FieldCodec.unpack_time (FieldCircuit.value mul x y) tail)

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.FieldArithmetic
