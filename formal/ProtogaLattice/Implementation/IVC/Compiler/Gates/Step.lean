import ProtogaLattice.Implementation.IVC.Compiler.Field.Arithmetic
import ProtogaLattice.Implementation.IVC.Compiler.Gates.Operands
import ProtogaLattice.Implementation.Machines.Bytecode.CompiledByteProgram

/-!
# Evaluating a source gate against the current wire table on a finite byte machine
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.GateStep

open Turing Protocols.IVC LaneBlockCompiler
open MatrixReader (word)

def passthrough : BytePipeline.Program Unit Unit Unit := ⟨(),(),(),fun _ => .halt⟩

set_option synthInstance.maxSize 512 in
def field (mul : Bool) := BytePipeline.Compiled.ofProgram (FieldArithmetic.program mul)

def arithmeticMachine := (field false).choice (field true)
def arithmetic : BytePipeline.Program arithmeticMachine.K arithmeticMachine.L arithmeticMachine.V := arithmeticMachine.body

def dispatchMachine := (BytePipeline.Compiled.ofProgram passthrough).choice arithmeticMachine
def dispatch : BytePipeline.Program dispatchMachine.K dispatchMachine.L dispatchMachine.V := dispatchMachine.body

def compiled := (BytePipeline.Compiled.ofProgram GateOperands.program).sequence dispatchMachine
def program : BytePipeline.Program compiled.K compiled.L compiled.V := compiled.body

def table (wires : List F) := bits (wires.map Fin.val)

def result (g : Gate) (wires : List F) := gateValue g (fun i => wires[i]?.getD 0)

theorem passthrough_time (xs : List UInt8) : Nonempty (TM2OutputsInTime passthrough.tm xs (some xs) 1) :=
  ⟨{ steps := 1,evals_in_steps := rfl,steps_le_m := le_rfl }⟩

theorem dispatch_time (mul : Bool) (x y : F) (tail : List UInt8) :
    Nonempty (TM2OutputsInTime dispatch.tm ((1 : UInt8)::GateOperands.flag mul::(word x.val ++ (word y.val ++ tail)))
      (some (word (FieldCircuit.value mul x y).val ++ tail)) 663) := by
  apply ByteChoice.choose_right passthrough arithmetic
  cases mul with
  | false => exact ByteChoice.choose_left (field false).body (field true).body _ _ _ (FieldArithmetic.compute_time false x y tail)
  | true => exact ByteChoice.choose_right (field false).body (field true).body _ _ _ (FieldArithmetic.compute_time true x y tail)

theorem two (mul : Bool) (i j : ℕ) (ws : List F) (hi : i<ws.length) (hj : j<ws.length) (tail : List UInt8) :
    let tape := word (GateOperands.binaryTag mul) ++ (word i ++ (word j ++ (table ws ++ tail)))
    Nonempty (TM2OutputsInTime program.tm tape
      (some (word (FieldCircuit.value mul ws[j] ws[i]).val ++ (table ws ++ tail))) (6*tape.length^2+40*tape.length+695)) := by
  have input := GateOperands.binary_time mul i j (ws.map Fin.val) (by simpa using hi) (by simpa using hj) tail
  simp only [List.getElem_map] at input
  obtain ⟨run⟩ := BytePipeline.thenRun_time GateOperands.program dispatch _ _ _ _ _ input (dispatch_time mul ws[j] ws[i] (table ws ++ tail))
  refine ⟨{steps := run.steps,evals_in_steps := run.evals_in_steps,steps_le_m := ?_}⟩
  exact run.steps_le_m

/-- On a well-indexed source gate, return its canonical field result before the entire
unaltered table. The serialized gate, its binary indices and the table are charged to input length. -/
theorem gate_time (g : Gate) (wires : List F) (valid : ReadsBelow g wires.length) (tail : List UInt8) :
    let tape := bits g.words ++ (table wires ++ tail)
    Nonempty (TM2OutputsInTime program.tm tape (some (word (result g wires).val ++ (table wires ++ tail)))
      (6*tape.length^2+40*tape.length+695)) := by
  cases g with
  | constant x =>
    obtain ⟨run⟩ := BytePipeline.thenRun_time GateOperands.program dispatch _ _ _ _ _
      (GateOperands.constant_time x.val (table wires ++ tail))
      (ByteChoice.choose_left passthrough arithmetic _ _ _ (passthrough_time (word x.val ++ (table wires ++ tail))))
    refine ⟨{steps := run.steps,evals_in_steps := ?_,steps_le_m := run.steps_le_m.trans (by omega)}⟩
    have eq : bits (Gate.constant x).words ++ (table wires ++ tail) = word 0 ++ (word x.val ++ (table wires ++ tail)) := by
      simp [Gate.words,bits,List.append_assoc,word,CellReader.digits]
    erw [eq]; exact run.evals_in_steps
  | add i j =>
    obtain ⟨hi,hj⟩ := valid
    have run := two false i j wires hi hj tail
    have input : bits (Gate.add i j).words ++ (table wires ++ tail) =
        word (GateOperands.binaryTag false) ++ (word i ++ (word j ++ (table wires ++ tail))) := by
      simp only [Gate.words,ShapeMatrix.bits_cons,show bits []=[] from rfl,List.append_nil,List.append_assoc]; rfl
    have value : result (.add i j) wires = FieldCircuit.value false wires[j] wires[i] := by
      simp [result,gateValue,hi,hj,FieldCircuit.value,add_comm]
    dsimp only; rw [input,value]; exact run
  | mul i j =>
    obtain ⟨hi,hj⟩ := valid
    have run := two true i j wires hi hj tail
    have input : bits (Gate.mul i j).words ++ (table wires ++ tail) =
        word (GateOperands.binaryTag true) ++ (word i ++ (word j ++ (table wires ++ tail))) := by
      simp only [Gate.words,ShapeMatrix.bits_cons,show bits []=[] from rfl,List.append_nil,List.append_assoc]; rfl
    have value : result (.mul i j) wires = FieldCircuit.value true wires[j] wires[i] := by
      simp [result,gateValue,hi,hj,FieldCircuit.value,mul_comm]
    dsimp only; rw [input,value]; exact run

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.GateStep
