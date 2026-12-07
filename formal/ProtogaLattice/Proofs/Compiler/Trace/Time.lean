import ProtogaLattice.Proofs.Compiler.Trace.Split
import ProtogaLattice.Implementation.IVC.Compiler.Structure.Time
import ProtogaLattice.Implementation.Machines.Bytecode.MapBytePrefix

/-!
# Polynomial-time trace decoding for the reversible v1 CCS compiler
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.TraceTime

open Turing Protocols.IVC

variable {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]

def payload : BytePipeline.Program TracePayload.Stack TracePayload.Label (Option UInt8) :=
  ⟨.main,.tag,none,TracePayload.machine.m⟩

theorem framed_run (p : BytePipeline.Program K L V)
    (computed : p.Computes shapeBytes (fun s => optionalBytes (fun src : Source => bits src.val.words) (readShape s))) :
    (MapBytePrefix.program p 255).Computes TraceSplit.tape TracePayload.tape := by
  obtain ⟨q,h⟩ := computed
  refine ⟨q + Polynomial.C 4*Polynomial.X + Polynomial.C 6,fun e => ?_⟩
  let pre := shapeBytes e.shape
  let out := optionalBytes (fun src : Source => bits src.val.words) (readShape e.shape)
  let suffix := bits (fieldWords e.instanceWords ++ fieldWords e.assignment)
  have safe : (255 : UInt8) ∉ pre := TracePayload.separator_absent (ccsWords e.shape.ccs)
  obtain ⟨run⟩ := MapBytePrefix.map_time p 255 pre out suffix safe _ (h e.shape)
  refine ⟨{ steps := run.steps, evals_in_steps := run.evals_in_steps, steps_le_m := run.steps_le_m.trans ?_ }⟩
  have sized : pre.length ≤ (TraceSplit.tape e).length := by
    change pre.length ≤ (pre ++ 255::suffix).length
    simp only [List.length_append]; omega
  have monotone := BytePipeline.monotone_eval q sized
  have bounded : out.length ≤ pre.length+1 := readShape_bytes_bound e.shape
  simp only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_C,Polynomial.eval_X]
  change q.eval pre.length+2*pre.length+2*out.length+4 ≤ q.eval (TraceSplit.tape e).length+4*(TraceSplit.tape e).length+6
  change q.eval pre.length ≤ q.eval (TraceSplit.tape e).length at monotone
  omega

theorem payload_run : payload.Computes TracePayload.tape TracePayload.output := by
  refine ⟨Polynomial.C 3*Polynomial.X^2 + Polynomial.C 18*Polynomial.X + Polynomial.C 22,fun e => ?_⟩
  obtain ⟨run⟩ := TracePayload.trace_time e
  refine ⟨{steps := run.steps,evals_in_steps := run.evals_in_steps,steps_le_m := ?_}⟩
  simpa only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_pow,Polynomial.eval_C,Polynomial.eval_X]
    using run.steps_le_m

theorem decoder_of_reader (p : BytePipeline.Program K L V)
    (computed : p.Computes shapeBytes (fun s => optionalBytes (fun src : Source => bits src.val.words) (readShape s))) :
    polytime encodedBytes (optionalBytes traceBytes) readTrace :=
  HeadedMetadata.polytime_of_run (BytePipeline.thenRun (BytePipeline.thenRun TraceSplit.program (MapBytePrefix.program p 255)) payload) _ _ _
    ((TraceSplit.program_run.thenRun _ _ (framed_run p computed)).thenRun _ _ payload_run)

theorem decoder_of_validator (p : BytePipeline.Program K L V)
    (tested : p.Computes HeadedMetadata.tape StructureReader.validByte) :
    polytime encodedBytes (optionalBytes traceBytes) readTrace :=
  decoder_of_reader (StructureReader.reader p) (StructureReader.readShape_run p tested)

/-- HyperNova Definition 12. On every encoded assignment, the finite machine returns
the source, public state and advice of the decoded trace, or the canonical rejection tag. -/
theorem readTrace_polytime : polytime encodedBytes (optionalBytes traceBytes) readTrace :=
  decoder_of_validator StructureTime.validator StructureTime.validator_run

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.TraceTime
