import ProtogaLattice.Proofs.Nebula.Memory.WholeRun.Game
import ProtogaLattice.Implementation.Nebula.Circuit.Field

/-! # Frequency of unbalanced whole runs -/

namespace ProtogaLattice.Claims.Nebula

open ProtogaLattice.Protocols.Memory

variable {E Digest σ : Type} [CommRing E]

/-- DR-037's whole-run challenge game. For a valid plan whose words fit the field, consider an
accepted run whose transcript input matches the prover's commitment, made before the run's one
challenge. The frequency of such runs passing an unbalanced product test at that challenge is at
most `(runMaxTuples / |K|)^copies` plus the average retry-disagreement term. -/
theorem wholeRun_bad_frequency {K Coins : Type} [CommRing K] [IsDomain K] [Fintype K]
    [DecidableEq K] {q copies : ℕ} [CharP K q] [Fintype Coins]
    (ctx : Context (Fin copies → K) Digest) (app : Application ctx.plan.toGeometry σ)
    (g : WholeRun.ChallengeGame (Fin copies → K) Digest σ Coins)
    (valid : ctx.plan.Valid) (fits : ctx.plan.FitsWord q) :
    freq (g.Bad ctx app) ≤
      ((ctx.plan.runMaxTuples : ℚ≥0) / Fintype.card K) ^ copies + g.retryTerm ctx app :=
  g.bad_frequency ctx app valid fits

open ProtogaLattice.Exec.Memory Fin.CommRing in
/-- DR-037's whole-run challenge game at v1: three copies over `F = F_q` (DR-033, item 2) with the
Poseidon2 chains. For a valid plan whose words and lanes fit the field and whose whole run has at
most 87,040 tuples a side, an accepted run whose transcript input matches the prover's commitment
passes an unbalanced product test at most `2^−142` plus the average retry-disagreement term of the
time. Each retry disagreement is a Poseidon2 transcript collision between the chain inputs of two
accepted runs for the same commitment. -/
theorem wholeRun_bad_frequency_v1 {Coins : Type} [Fintype Coins]
    (ctx : Context (Fin 3 → F) Exec.Memory.Digest) (app : Application ctx.plan.toGeometry σ)
    (g : WholeRun.ChallengeGame (Fin 3 → F) Exec.Memory.Digest σ Coins)
    (concrete : ctx.hash = hash) (valid : ctx.plan.Valid)
    (fitsWord : ctx.plan.FitsWord fieldModulus) (fitsField : ctx.plan.FitsField fieldModulus)
    (small : ctx.plan.runMaxTuples ≤ 87040) :
    freq (g.Bad ctx app) ≤ 1 / 2 ^ 142 + g.retryTerm ctx app ∧
      ∀ c : Coins, ∀ r ∈ disagreements (g.play ctx app c) (WholeRun.Unbalanced ctx),
        ∃ v v', g.play ctx app c r.1 = some v ∧ g.play ctx app c r.2 = some v' ∧
          ∃ a ∈ v.chainInputs ctx, ∃ b ∈ v'.chainInputs ctx,
            TranscriptCollision (blocks a) (blocks b) :=
  field_wholeRun_bad_frequency ctx app g concrete valid fitsWord fitsField small

end ProtogaLattice.Claims.Nebula
