import ProtogaLattice.Proofs.Compiler.Writers.Primitives
import ProtogaLattice.Proofs.Compiler.Trace.Input
import ProtogaLattice.Implementation.Machines.Bytecode.DropSeparator

/-!
# Assembling the shape, public instance and assignment in the forward trace encoder
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.TraceWriter

open Protocols.IVC BytePipeline

def source (p : Source) := bits p.val.words
def fields (t : Trace) := bits (fieldWords (encode t).instanceWords ++ fieldWords (encode t).assignment)
def inputWithFields (t : Trace) := source t.program ++ 255 :: fields t
def shapeWithFields (t : Trace) := shapeBytes (shape t.program) ++ 255 :: fields t

variable {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]

theorem preserve_source (p : BytePipeline.Program K L V) (runs : p.Computes TraceInput.tape fields) :
    (KeepHeader.keep p 255 true).Computes TraceInput.tape inputWithFields := by
  obtain ⟨q,h⟩ := runs
  refine ⟨q + Polynomial.C 3 * Polynomial.X + Polynomial.C 5, fun t => ?_⟩
  have run := KeepHeader.keep_delimited p 255 (source t.program) (bits (TraceInput.suffix t)) (fields t)
    (TracePayload.separator_absent _) _ (h t)
  obtain ⟨cert⟩ := run
  refine ⟨{steps := cert.steps, evals_in_steps := cert.evals_in_steps, steps_le_m := cert.steps_le_m.trans ?_}⟩
  have le : (source t.program).length ≤ (TraceInput.tape t).length := by
    simp [source,TraceInput.tape]
  simp only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_C,Polynomial.eval_X]
  omega

theorem replace_source (p : BytePipeline.Program K L V)
    (runs : p.Computes source (fun x => shapeBytes (shape x))) :
    (MapBytePrefix.program p 255).Computes inputWithFields shapeWithFields := by
  obtain ⟨q,h⟩ := runs
  refine ⟨q+Polynomial.C 4*Polynomial.X+Polynomial.C 2*q*Polynomial.C (controlSize p.tm)+4,
    fun t => ?_⟩
  let pre := source t.program
  let out := shapeBytes (shape t.program)
  obtain ⟨cert⟩ := h t.program
  have length := outputs_length_le p.tm cert
  obtain ⟨mapped⟩ := MapBytePrefix.map_time p 255 pre out (fields t) (TracePayload.separator_absent _) _ ⟨cert⟩
  refine ⟨{steps := mapped.steps, evals_in_steps := mapped.evals_in_steps, steps_le_m := mapped.steps_le_m.trans ?_}⟩
  have len : pre.length ≤ (inputWithFields t).length := by simp [pre,inputWithFields]
  have time := monotone_eval q len
  change q.eval pre.length ≤ q.eval (inputWithFields t).length at time
  have prod := Nat.mul_le_mul_right (controlSize p.tm) time
  simp only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_C,Polynomial.eval_X,Polynomial.eval_ofNat]
  change out.length ≤ pre.length + q.eval pre.length * controlSize p.tm at length
  change q.eval pre.length + 2*pre.length + 2*out.length + 4 ≤ _
  rw [Nat.mul_assoc 2]
  omega

theorem assemble : (DropSeparator.program 255).Computes shapeWithFields (fun t => encodedBytes (encode t)) := by
  refine ⟨Polynomial.C 2*Polynomial.X+2, fun t => ?_⟩
  let pre := shapeBytes (shape t.program)
  obtain ⟨cert⟩ := DropSeparator.drop_time 255 pre (fields t) (TracePayload.separator_absent _)
  refine ⟨{steps := cert.steps, evals_in_steps := cert.evals_in_steps, steps_le_m := cert.steps_le_m.trans ?_}⟩
  simp [pre,shapeWithFields,Polynomial.eval_add,Polynomial.eval_mul]

theorem encode_of_split (p : BytePipeline.Program K L V)
    (run : p.Computes TraceInput.tape (fun t => encodedBytes (encode t))) : polytime traceBytes encodedBytes encode :=
  HeadedMetadata.polytime_of_run (thenRun TraceInput.program p) _ _ _ (TraceInput.program_run.thenRun _ _ run)

variable {K' L' V' : Type} [DecidableEq K'] [Fintype K'] [Fintype L'] [Fintype V']

theorem encode_polytime (writeShape : BytePipeline.Program K L V) (evaluate : BytePipeline.Program K' L' V')
    (shapes : writeShape.Computes source (fun p => shapeBytes (shape p)))
    (assignments : evaluate.Computes TraceInput.tape fields) : polytime traceBytes encodedBytes encode := by
  have last := (replace_source writeShape shapes).thenRun _ _ assemble
  have middle := (preserve_source evaluate assignments).thenRun _ _ last
  exact encode_of_split (thenRun (KeepHeader.keep evaluate 255 true)
    (thenRun (MapBytePrefix.program writeShape 255) (DropSeparator.program 255))) middle

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.TraceWriter
