import ProtogaLattice.Proofs.Compression.Heterogeneous.Create
import tests.Meta.AxiomAudit

/-!
# Rejoining five extracted steps into a live create transaction
-/


namespace ProtogaLattice.Tests.ExecHeterogeneousCreate

open ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.HeterogeneousCreate ProtogaLattice.Exec.Memory

example (C : Create) :
    C.runFor 0 = C.coord ∧ C.runFor 1 = C.coord ∧
    C.runFor 2 = C.utxo ∧ C.runFor 3 = C.utxo ∧ C.runFor 4 = C.interleaving :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

example {Meta : Type}
    {codec : PieceWire.Interfaces Meta (PieceWire.InnerProof fieldModulus)}
    {ctx : PieceWire.Context Meta Digest fieldModulus} {bytes : PieceWire.Bytes}
    (v : PieceWire.VerifiedBytes codec ctx bytes) :
    (v.checked.statements 4).steps = 1 :=
  v.checked.interleavingShape.1

end ProtogaLattice.Tests.ExecHeterogeneousCreate

#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousCreate.Run.twoPieces
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousCreate.Run.readState
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousCreate.Run.onePiece
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousCreate.Run.carryLink
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousCreate.Create.wireMatches
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousCreate.Create.join
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousCreate.Create.circuitSound
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousCreate.Create.extraction_common_tape
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousCreate.Create.extraction_wire_common_tape
