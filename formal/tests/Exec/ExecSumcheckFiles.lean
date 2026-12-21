import ProtogaLattice.Proofs.Compression.Verifier.ScheduledOptimization
import ProtogaLattice.Proofs.Compression.Fresh.Direct.PairFile
import tests.Meta.AxiomAudit

/-! # Simultaneous substitutions in both compression formats -/

namespace ProtogaLattice.Tests.ExecSumcheckFiles

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "q" => Params.v1Modulus

/-- Four-point fresh, split main and pair-fold key preserve the bytes and pass the
scheduled reader and all three sum-checks on the original honest inputs. -/
def Scheduled : Prop :=
  ∀ {e k : ℕ} (x : Registered.Inputs e k) (wr wf : Fin k → Fin (2^19) → RqC q 64)
    (ok : x.Honest wr wf), x.Regular wr wf →
    ∀ (c : Fin (claimCount x.steps)) (bits split : ℕ),
    let p := x.prover wr wf
    let data := x.bytes (p.replace (x.optimize wr wf ok c bits split))
    data = x.bytes p ∧ CompressedVerifiedFile.read x.st x.key x.pp data = some (x.file wr wf) ∧
      x.Passes (x.file wr wf)

theorem scheduled : Scheduled := @Registered.Inputs.optimized_file

/-- Splitting DirectFresh and changing the scalar fold together preserve the whole file. -/
def Direct : Prop :=
  ∀ {budget : ℕ} (r : DirectFresh.Joint.Registered budget) (W : ℕ → ZMod q)
    {bytes : ℕ} {valid : Bytes → Bool} (file : DirectFile.File r.k (r.fileProfile bytes) valid)
    (fits : r.profile.wVars < q),
    r.fileWith W file fits (r.splitSend (fun i => r.columns i W)) (DirectFile.Scalar.pair r.profile.wVars) =
      r.withScalar W file fits

theorem direct : Direct := @DirectFresh.Joint.Registered.pair_file

end ProtogaLattice.Tests.ExecSumcheckFiles

#audit_axioms ProtogaLattice.Tests.ExecSumcheckFiles.scheduled
#audit_axioms ProtogaLattice.Tests.ExecSumcheckFiles.direct
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs.bound_small
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs.optimized_file
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Scalar.pair_correct
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.pair_file
