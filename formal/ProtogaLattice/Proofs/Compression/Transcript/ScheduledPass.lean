import ProtogaLattice.Proofs.Compression.Transcript.Incremental
import ProtogaLattice.Proofs.Compression.Transcript.ScheduledProver

/-! # One-pass table senders for the registered kind-15 producer -/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs

open Circuit CompressedTranscript Online CompressedVerifiedFile
open ScheduledFile (pinnedSeed)
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

variable {e k : ℕ} (x : Inputs e k)
  (wr wf : Fin k → Fin (2^19) → RqC Params.v1Modulus 64)

noncomputable def plan : (x.prover wr wf).Plan where
  perRun _ _ _ := Pass.tables 9 _ _
  main _ _ := Pass.tables 4 _ _
  key _ _ _ := Pass.tables 3 _ _

variable (a : (x.prover wr wf).Plan)

noncomputable def bytesOnce :=
  Prover.encodeOnce x.fits (by decide) x.st x.parts x.pp (x.prover wr wf) a x.blobs x.key

theorem bytesOnce_eq : x.bytesOnce wr wf a = x.bytes (x.prover wr wf) :=
  Prover.encodeOnce_eq _ _ _ _ _ _ _ _ _

theorem readOnce (ok : x.Honest wr wf) (regular : x.Regular wr wf) :
    CompressedVerifiedFile.read x.st x.key x.pp (x.bytesOnce wr wf a) =
      some (x.file wr wf) ∧ x.Passes (x.file wr wf) := by
  rw [bytesOnce_eq]
  exact ⟨x.decoded wr wf,x.passes wr wf ok regular⟩

theorem checkedOnce (ok : x.Honest wr wf) (regular : x.Regular wr wf)
    (verify : VerifyOpening)
    (openingOK : let f := x.file wr wf
      verify x.key x.row f.draws.sessionBytes
        (f.requests x.st x.size pinnedSeed x.blocks x.spans x.setup rfl rfl x.key)
        f.arg.opening.2.val = true) :
    CompressedVerifiedFile.checked x.st x.size pinnedSeed x.blocks x.spans x.setup rfl rfl x.key verify
      (x.bytesOnce wr wf a) = some (x.file wr wf) := by
  rw [bytesOnce_eq, ← x.bytes_eq wr wf (x.prover wr wf).unchanged]
  exact x.checked wr wf _ ok regular verify openingOK

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs
