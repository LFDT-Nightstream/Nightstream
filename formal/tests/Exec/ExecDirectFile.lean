import ProtogaLattice.Implementation.Compression.Files.DirectReplay
import tests.Meta.AxiomAudit

/-! # DR-041 direct file framing and replay on registered v1 one-step lanes -/

namespace ProtogaLattice.Tests.ExecDirectFile

open ProtogaLattice.Exec.IVC.Lane CompressedArgument CompressedTranscript DirectFile

/-- DR-041. At the native Small create layout, a passing kind-17 file is exactly its
canonical encoding, binds three one-step statements, contains a W23 commitment,
and passes the supplied terminal predicate on the recomputed replay. -/
def V1JointDirectFile : Prop :=
  ∀ (st : Fin 3 → CompressedPrefix.Statement) (key : Key) (pp : Fin 3 → CompressedPrefix.State)
    (terminal : File 3 live valid23 → Replay → Bool) (bs : Bytes)
    (f : File 3 live valid23) (d : Replay),
    verify live valid23 st key pp terminal bs = some (f,d) →
      bs = header ++ (codec 3 live valid23).encode f ∧ (∀ i, (st i).steps = 1) ∧
      f.main.1.val = 23 ∧ (∃ xs, f.witnessCommitment.val.2.val = CompressedProfile.encode w23 xs) ∧
      replay key pp st f = some d ∧ terminal f d = true

theorem v1JointDirectFile : V1JointDirectFile := by
  intro st key pp terminal bs f d ok
  obtain ⟨decoded,draws,passes⟩ := verified live valid23 st key pp terminal bs f d ok
  obtain ⟨encoded,⟨_,steps⟩,main,_⟩ := (DirectFile.canonical live valid23 st bs f).mp decoded
  exact ⟨encoded,steps,main,(valid23_iff _).mp f.witnessCommitment.property,draws,passes⟩

end ProtogaLattice.Tests.ExecDirectFile

#audit_axioms ProtogaLattice.Tests.ExecDirectFile.v1JointDirectFile
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.valid23_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.canonical
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.trailing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.squeeze_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.verified
