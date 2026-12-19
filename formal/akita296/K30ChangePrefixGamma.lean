import K30ChangePrefixPage

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Prefix

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
open ProtogaLattice.Compression
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Fresh24 K30Challenges
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Compression.Verifier Compression.Algebra Exec.Compress.Lane

variable {P : Verifier.Params Base E}

def zeroGamma (ch : Challenges P) : Challenges P :=
  ((ch.mu, ch.omega, ch.delta, 0), ch.2)

def withWeights {arg : Wire.Argument} (agg : AggregateDraws arg P) (ch : Challenges P) :
    AggregateDraws arg P := {agg with challenges := ch}

theorem checkedGamma {arg : Wire.Argument} {agg : AggregateDraws arg P} {vf : VerifierData P}
    {st : Statement P} {four : P.lookups = 4} {main last : E}
    (matrix : MatrixSpec vf) (empty : ∀ c, (P.shape c).publicCells = 0)
    (ok : CheckedAggregate arg agg vf four st main last)
    (ch : Challenges P) (same : zeroGamma ch = agg.challenges) :
    CheckedAggregate arg (withWeights agg ch) vf four st main last := by
  have target : claimedSum P st ch = claimedSum P st agg.challenges := by
    rw [← same]
    simp only [claimedSum, claimTarget, empty, Finset.range_zero, Finset.sum_empty]
    rfl
  refine ⟨ok.witnessCount, ok.keyCount, ?_, ok.keyRounds, ?_⟩
  · change checkRounds arg.rounds.2 agg.rho (claimedSum P st ch) = some main
    rw [target]
    exact ok.witnessRounds
  have length : (List.ofFn agg.rho).length = P.witnessVars :=
    List.length_ofFn.trans ok.witnessCount
  have closed : closedPart P st agg.tau ch (List.ofFn agg.rho) =
      closedPart P st agg.tau (zeroGamma ch) (List.ofFn agg.rho) := by
    simp only [closedPart, empty, Finset.range_zero, Finset.sum_empty]
    rfl
  have h := ok.terminal
  change ScalarChecks vf arg four st agg.tau ch (List.ofFn agg.rho) (List.ofFn agg.zeta) main last
  rw [← same] at h
  unfold ScalarChecks at h ⊢
  rw [matrix _ _ _ length] at h
  rw [matrix _ _ _ length, closed]
  exact h

variable (d : Deployment) {ends : Ends} (f : File ends)

def weights (r : ℕ → Reply) :=
  sample Reply (Challenges (d.plan.setup.argParams d.steps)) (r 109)

theorem aggregate (ok : Checks d f) (ch : Challenges (d.plan.setup.argParams d.steps))
    (same : zeroGamma ch = (path d f).aggregate.challenges) :
    CheckedAggregate f.arg (withWeights (path d f).aggregate ch) (d.plan.setup.vf d.steps)
      rfl (statement d f) (path d f).mainValue (path d f).keyFinal :=
  checkedGamma (matrixSpec_laneVerifier _ _ _ _ _ _ _ _ _ _) (fun _ => rfl) ok.aggregate ch same

end
end ProtogaLattice.Akita.K30.Change.Wire.Prefix

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.checkedGamma
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.aggregate
