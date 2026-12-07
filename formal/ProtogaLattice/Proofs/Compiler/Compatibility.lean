import ProtogaLattice.Proofs.Compiler.Structure.Writer
import ProtogaLattice.Implementation.IVC.Compiler.Assignment.Time

/-!
# A single v1 encoding satisfying the circuit, partial-encoding and monotonicity requirements

HyperNova Definition 12, specialized to the four-state-word straight-line field language.
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel

abbrev circuit_encoding := CircuitEncoding

def compatible_compiler : Prop :=
  ∃ E : Encoding, CircuitEncoding E ∧ PartialEncodings E ∧ monotone_constraints E

namespace CompilerCCS

theorem complete_trace_time : polytime traceBytes encodedBytes encode := by
  let s := StructureWriter.writer
  let := s.kDec
  let := s.kFin
  let := s.lFin
  let := s.vFin
  exact TraceWriter.encode_polytime s.program AssignmentTime.program StructureWriter.writer_run AssignmentTime.program_run

theorem complete_circuit_encoding : CircuitEncoding encoding := circuit_encoding_of_writer complete_trace_time

theorem compatible_compiler_proved : compatible_compiler :=
  compatible_of_writers complete_trace_time StructureWriter.shape_time

end CompilerCCS
end ProtogaLattice.Exec.IVC.CompilerModel
