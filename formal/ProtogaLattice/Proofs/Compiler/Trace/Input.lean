import ProtogaLattice.Proofs.Compiler.Trace.Split

/-!
# Separating the source program from public and private inputs before trace encoding
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.TraceInput

open Turing Protocols.IVC BytePipeline

def wordZero (append : Bool) : BytePipeline.Program Unit Unit Unit where
  io := ()
  main := ()
  init := ()
  code _ := if append then .push () (fun _ => 44) (.push () (fun _ => 48) .halt)
    else .pop () (fun _ _ => ()) (.pop () (fun _ _ => ()) .halt)

theorem prefix_run (xs : List UInt8) :
    Nonempty (TM2OutputsInTime (wordZero true).tm xs (some (48 :: 44 :: xs : List UInt8)) 1) := by
  refine ⟨{ steps := 1, steps_le_m := le_rfl, evals_in_steps := ?_ }⟩
  change some (TM2.stepAux _ _ _) = some (haltList _ _)
  simp [wordZero, BytePipeline.Program.tm, TM2.stepAux, haltList, Function.update]
  congr 2

theorem drop_run (xs : List UInt8) :
    Nonempty (TM2OutputsInTime (wordZero false).tm (48 :: 44 :: xs : List UInt8) (some xs) 1) := by
  refine ⟨{ steps := 1, steps_le_m := le_rfl, evals_in_steps := ?_ }⟩
  change some (TM2.stepAux _ _ _) = some (haltList _ _)
  simp [wordZero, BytePipeline.Program.tm, TM2.stepAux, haltList, Function.update]
  congr 2

def suffix (t : Trace) := fieldWords t.x ++ fieldWords t.y ++ fieldWords t.w

def tape (t : Trace) := bits t.program.val.words ++ 255 :: bits (suffix t)

def padded (t : Trace) := (48 : UInt8) :: 44 :: traceBytes t

def separated (t : Trace) := (48 : UInt8) :: 44 :: tape t

theorem pad : (wordZero true).Computes traceBytes padded :=
  ⟨1, fun t => by rw [Polynomial.eval_one]; exact prefix_run (traceBytes t)⟩

theorem drop : (wordZero false).Computes separated tape :=
  ⟨1, fun t => by rw [Polynomial.eval_one]; exact drop_run (tape t)⟩

theorem split : TraceSplit.program.Computes padded separated := by
  refine ⟨Polynomial.C 3*Polynomial.X^2 + Polynomial.C 18*Polynomial.X + Polynomial.C 24, fun t => ?_⟩
  let p := t.program.val
  let rest := p.gates.length :: p.gates.flatMap Gate.words ++ List.ofFn p.outputs
  have count : (suffix t).length = 8 + p.advice := by simp [suffix, fieldWords, p]; omega
  have run := TraceSplit.split_time 0 p.advice rest (suffix t) count
  have hdr : bits (0 :: p.advice :: rest) = (48 : UInt8) :: 44 :: bits p.words := rfl
  have data : traceBytes t = bits p.words ++ bits (suffix t) := by
    simp only [traceBytes, suffix, ShapeMatrix.bits_append, List.append_assoc, p]
  simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_pow, Polynomial.eval_C,
    Polynomial.eval_X, padded, separated, tape, data]
  simp only [hdr, List.cons_append] at run
  exact run

def program := thenRun (thenRun (wordZero true) TraceSplit.program) (wordZero false)

theorem program_run : program.Computes traceBytes tape := (pad.thenRun _ _ split).thenRun _ _ drop

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.TraceInput
