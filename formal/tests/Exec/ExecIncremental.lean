import ProtogaLattice.Proofs.Compression.Transcript.ScheduledPass
import tests.Meta.AxiomAudit

/-! # Retaining the producer state through every kind-15 round -/

namespace ProtogaLattice.Tests.ExecIncremental

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.CompressedArgument
open CompressedTranscript Online
attribute [local instance] Circuit.fact_nonSquare_v1

def IncrementalRounds : Prop :=
  ∀ {k n : ℕ} {e : TExpr E k} {State : ℕ → Type} (a : TExpr.Steps e State)
    (st : State n) (t : TExpr.Columns E k n), a.represents st t →
      (∀ i pre, (a.prover st i pre).toPoly = (TExpr.prover t e i pre).toPoly) ∧
      (∀ xs, (a.batch st xs).get = (a.prover st).msgs xs) ∧
      ∀ w s, advance w a st s = collect w (TExpr.prover t e) s

theorem incrementalRounds : IncrementalRounds :=
  fun a st _ ok => ⟨a.agree ok,a.batch_eq st,fun w => (Pass.ofSteps w a st ok).agree⟩

def IncrementalFile : Prop :=
  ∀ {e k : ℕ} (x : Registered.Inputs e k) (wr wf : Fin k → Fin (2^19) → RqC Params.v1Modulus 64),
    let bs := x.bytesOnce wr wf (x.plan wr wf)
    let f := x.file wr wf
    bs = x.bytes (x.prover wr wf) ∧ CompressedVerifiedFile.read x.st x.key x.pp bs = some f ∧
    (x.Honest wr wf → x.Regular wr wf → x.Passes f ∧
      ∀ verify : CompressedVerifiedFile.VerifyOpening,
        verify x.key x.row f.draws.sessionBytes
          (f.requests x.st x.size ScheduledFile.pinnedSeed x.blocks x.spans x.setup rfl rfl x.key)
          f.arg.opening.2.val = true →
        CompressedVerifiedFile.checked x.st x.size ScheduledFile.pinnedSeed x.blocks x.spans
          x.setup rfl rfl x.key verify bs = some f)

theorem incrementalFile : IncrementalFile := by
  intro e k x wr wf bs f
  refine ⟨x.bytesOnce_eq wr wf _, ?_, fun honest regular =>
    ⟨x.passes wr wf honest regular,x.checkedOnce wr wf _ honest regular⟩⟩
  rw [show bs = _ from x.bytesOnce_eq wr wf (x.plan wr wf)]
  exact x.decoded wr wf

end ProtogaLattice.Tests.ExecIncremental
#audit_axioms ProtogaLattice.Tests.ExecIncremental.incrementalRounds
#audit_axioms ProtogaLattice.Tests.ExecIncremental.incrementalFile
#audit_axioms ProtogaLattice.Exec.TExpr.Steps.agree
#audit_axioms ProtogaLattice.Exec.TExpr.Steps.batch_succ
#audit_axioms ProtogaLattice.Exec.TExpr.Steps.batch_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.advance_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover.sendFresh_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover.produce_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover.sendOnce_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover.encodeOnce_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs.bytesOnce_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs.readOnce
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs.checkedOnce
