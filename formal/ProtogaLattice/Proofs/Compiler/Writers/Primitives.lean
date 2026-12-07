import ProtogaLattice.Proofs.Compiler.Trace.Time

/-!
# Remaining forward machine bounds in HyperNova Definition 12
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS

theorem circuit_encoding_of_writer (write : polytime traceBytes encodedBytes encode) : CircuitEncoding encoding :=
  ⟨encode_valid, readTrace_valid, readTrace_encode, write, TraceTime.readTrace_polytime⟩

theorem partial_encodings_of_writer (write : polytime (fun p : Source => bits p.val.words) shapeBytes shape) :
    PartialEncodings encoding :=
  ⟨fun _ => ⟨rfl,rfl⟩, readShape_shape, readPublic_packPublic, write, StructureTime.readShape_polytime,
    packPublic_polytime, readPublic_polytime⟩

theorem compatible_of_writers (trace : polytime traceBytes encodedBytes encode)
    (structureWriter : polytime (fun p : Source => bits p.val.words) shapeBytes shape) :
    ∃ E : Encoding, CircuitEncoding E ∧ PartialEncodings E ∧ monotone_constraints E :=
  ⟨encoding, circuit_encoding_of_writer trace, partial_encodings_of_writer structureWriter, monotone⟩

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS
