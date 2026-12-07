import ProtogaLattice.Proofs.Compiler.Assignment.Segments
import ProtogaLattice.Proofs.Compiler.Assignment.Words
import ProtogaLattice.Proofs.Compiler.Gates.ExtractGates
import ProtogaLattice.Implementation.Machines.Cost.MapBytePrefixTime

/-!
# Polynomial-time evaluation and serialization of the complete v1 assignment
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.AssignmentTime

open Turing Protocols.IVC BytePipeline
open CellReader (Byte digits)
open MatrixReader (word)

def publicBytes (t : Trace) := bits (fieldWords t.x ++ fieldWords t.y)
def remaining (t : Trace) := GateStep.table ((AssignmentWords.wires t).drop 4)
def extracted (t : Trace) := GateLoop.stream t.program.val.gates ++ 255 :: bits (TraceInput.suffix t)
def gateInput (t : Trace) := GateLoop.tape t.program.val.gates (AssignmentWords.inputs t)
def framed (t : Trace) := gateInput t ++ 254 :: publicBytes t
def evaluated (t : Trace) := GateStep.table (AssignmentWords.wires t) ++ 254 :: publicBytes t

def extract := MapBytePrefix.program ExtractGates.program 255
def gateProgram := GateLoop.program GateStep.compiled
def evaluate := MapBytePrefix.program gateProgram 254

theorem extract_run : extract.Computes TraceInput.tape extracted :=
  MapBytePrefix.computes ExtractGates.program 255 (fun t => bits (TraceInput.suffix t))
    (fun t => TracePayload.separator_absent t.program.val.words) ExtractGates.program_run

theorem prepare_run : AssignmentSegments.prepareProgram.Computes extracted framed := by
  refine ⟨Polynomial.C 3 * Polynomial.X + Polynomial.C 7, fun t => ?_⟩
  obtain ⟨r⟩ := AssignmentSegments.prepare_time (GateLoop.stream t.program.val.gates) t.x t.y
    (bits (fieldWords t.w)) (TracePayload.separator_absent _)
  simpa only [extracted,TraceInput.suffix,ShapeMatrix.bits_append,framed,gateInput,GateLoop.tape,
    GateStep.table,AssignmentWords.inputs,publicBytes,fieldWords,List.map_append,List.append_assoc,
    List.cons_append,Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_C,Polynomial.eval_X] using
    (Nonempty.intro r)

theorem gate_run : gateProgram.Computes gateInput (fun t => GateStep.table (AssignmentWords.wires t)) := by
  let x := Polynomial.X (R := ℕ)
  let n := Polynomial.C 67 * x
  refine ⟨(x+Polynomial.C 1)*(Polynomial.C 6*n^2+Polynomial.C 50*n+Polynomial.C 840+Polynomial.C 1)+
    Polynomial.C 2*x+Polynomial.C 4, fun t => ?_⟩
  simpa only [n,x,Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_pow,Polynomial.eval_C,Polynomial.eval_X,
    GateLoop.budget,GateLoop.stage,gateProgram,gateInput,AssignmentWords.wires] using GateLoop.evaluator_time t.program.val.gates (AssignmentWords.inputs t)
      (AssignmentWords.valid t)

theorem delimiter_digits (n : ℕ) : (254 : Byte) ∉ digits n := by
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    rcases lt_or_ge n 2 with small | large
    · interval_cases n <;> decide
    · have h := ih (n/2) (Nat.div_lt_self (by omega) (by decide))
      rw [FieldBits.digit_succ n large]
      cases n.testBit 0 <;> simp [CompilerAig.ascii,h]

theorem delimiter_absent (ws : List ℕ) : (254 : Byte) ∉ bits ws := by
  induction ws with
  | nil => simp [bits]
  | cons w ws ih => simp [ShapeMatrix.bits_cons,word,delimiter_digits,ih]

theorem evaluate_run : evaluate.Computes framed evaluated :=
  MapBytePrefix.computes gateProgram 254 publicBytes (fun t => by
    simp [gateInput,GateLoop.tape,GateLoop.stream,GateStep.table,delimiter_absent]) gate_run

theorem output_run : AssignmentSegments.outputProgram.Computes evaluated TraceWriter.fields := by
  refine ⟨Polynomial.C 3 * Polynomial.X + Polynomial.C 6,fun t => ?_⟩
  have initialWires : GateStep.table (AssignmentWords.wires t) = bits (fieldWords t.x) ++ remaining t := by
    calc
      _ = GateStep.table (List.ofFn t.x ++ (AssignmentWords.wires t).drop 4) :=
        congrArg GateStep.table (AssignmentWords.wires_prefix t)
      _ = _ := by simp only [GateStep.table,remaining,fieldWords,List.map_append,ShapeMatrix.bits_append]
  have out : publicBytes t ++ (word 1 ++ (publicBytes t ++ remaining t)) = TraceWriter.fields t := by
    simpa only [publicBytes,remaining,ShapeMatrix.bits_cons,show bits [] = [] from rfl,
      List.append_nil,List.append_assoc] using AssignmentWords.equation t
  rw [evaluated,initialWires,List.append_assoc,←out]
  simpa only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_C,Polynomial.eval_X] using
    AssignmentSegments.output_time t.x (remaining t) (publicBytes t) (delimiter_absent _)

def evaluation := Compiled.ofProgram evaluate
def finish := evaluation.sequence (.ofProgram AssignmentSegments.outputProgram)
def prepare := (Compiled.ofProgram AssignmentSegments.prepareProgram).sequence finish
def compiled := (Compiled.ofProgram extract).sequence prepare
def program : BytePipeline.Program compiled.K compiled.L compiled.V := compiled.body

theorem finish_run : finish.body.Computes framed TraceWriter.fields :=
  Program.Computes.thenRun evaluation.body AssignmentSegments.outputProgram evaluate_run output_run

theorem prepared_run : prepare.body.Computes extracted TraceWriter.fields :=
  prepare_run.thenRun AssignmentSegments.prepareProgram finish.body finish_run

theorem program_run : program.Computes TraceInput.tape TraceWriter.fields :=
  extract_run.thenRun extract prepare.body prepared_run

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.AssignmentTime
