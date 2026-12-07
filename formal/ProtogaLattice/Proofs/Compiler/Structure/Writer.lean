import ProtogaLattice.Proofs.Compiler.Rows.Linear.Writer
import ProtogaLattice.Proofs.Compiler.Forward

/-!
# Polynomial-time encoding of the complete sparse CCS structure
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.StructureWriter

open Protocols.IVC BytePipeline

def linear : Routine := ⟨LinearWriter.program⟩
def writer := ShapeWriter.program linear

theorem writer_run : ShapeWriter.Computes writer ShapeWriter.source (fun p => shapeBytes (shape p)) :=
  ShapeWriter.program_run linear LinearWriter.c_run

theorem shape_time : polytime ShapeWriter.source shapeBytes shape :=
  Forward.shape_of_c linear LinearWriter.c_run

theorem partial_encodings : PartialEncodings encoding := Forward.partial_of_c linear LinearWriter.c_run

theorem compatible_of_evaluator (evaluator : Routine)
    (evaluate : ShapeWriter.Computes evaluator TraceInput.tape TraceWriter.fields) :
    ∃ E : Encoding, CircuitEncoding E ∧ PartialEncodings E ∧ monotone_constraints E :=
  Forward.compatible_of_c_eval linear evaluator LinearWriter.c_run evaluate

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.StructureWriter
