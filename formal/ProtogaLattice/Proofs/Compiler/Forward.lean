import ProtogaLattice.Implementation.IVC.Compiler.Shape.Writer
import ProtogaLattice.Proofs.Compiler.Trace.Writer

/-!
# Forward compiler bounds from the linear matrix and gate evaluator
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.Forward

open Protocols.IVC BytePipeline ShapeWriter

theorem factor_payloads : Computes a source (payload 0) ∧
    Computes ⟨FactorWriter.program true⟩ source (payload 1) := ⟨a_payload,b_payload⟩

theorem shape_of_c (c : Routine) (write : Computes c source (payload 2)) :
    polytime source shapeBytes shape := by
  let s := ShapeWriter.program c
  let := s.kDec
  let := s.kFin
  let := s.lFin
  let := s.vFin
  exact HeadedMetadata.polytime_of_run s.program source shapeBytes shape (program_run c write)

theorem partial_of_c (c : Routine) (write : Computes c source (payload 2)) : PartialEncodings encoding :=
  partial_encodings_of_writer (shape_of_c c write)

theorem compatible_of_c_eval (c evaluator : Routine) (write : Computes c source (payload 2))
    (evaluate : Computes evaluator TraceInput.tape TraceWriter.fields) :
    ∃ E : Encoding, CircuitEncoding E ∧ PartialEncodings E ∧ monotone_constraints E := by
  let s := ShapeWriter.program c
  let := s.kDec
  let := s.kFin
  let := s.lFin
  let := s.vFin
  let := evaluator.kDec
  let := evaluator.kFin
  let := evaluator.lFin
  let := evaluator.vFin
  exact compatible_of_writers
    (TraceWriter.encode_polytime s.program evaluator.program (program_run c write) evaluate) (shape_of_c c write)

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.Forward
