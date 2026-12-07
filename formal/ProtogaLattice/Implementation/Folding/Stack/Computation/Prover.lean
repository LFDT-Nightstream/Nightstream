import ProtogaLattice.Implementation.Folding.Merged.Computation.Prover
import ProtogaLattice.Implementation.Folding.Stack.Computation.Acc
import ProtogaLattice.Spec.Folding.Stack.FrontEnd

/-!
# A prover of the step's front end, executable

Decision record: `paper/decisions/DR-027-stacked-claims.md`, sections 2 and 5. The step on the lane
cube's honest prover (`Implementation.Folding.Lane.Computation.Prover`) is one.

* `StackProverC` sends the sum-check's messages after `(α, β_lo, γ)`, the values `v_1` of the fresh
  instance and `v_0` of the accumulator, and the stacked claims; `StackProverC.toSpec` reads it as
  the spec's prover.
-/

namespace ProtogaLattice.Exec

open Finset ProtogaLattice.Math ProtogaLattice.RoK ProtogaLattice.Protocols

/-- An executable prover for the stacked step: the sum-check's messages after `(α, β_lo, γ)`, the
values `v_1` of the fresh input's `J` readings and `v_0` of the accumulator's after the sum-check's
point, the claims `Ŷ_1` and `Ŷ_0` after `λ⃗`, and the fold's `F_1, …, F_t` after the path, `σ` and
`δ`. -/
structure StackProverC (q r N ℓ₀ ℓ ℓ₂ J t : ℕ) where
  sc : (Fin ℓ → Fq2 q r) → (Fin ℓ₀ → Fq2 q r) → Fq2 q r → SumcheckBox (Fq2 q r) ℓ
  v1 : (Fin ℓ → Fq2 q r) → (Fin ℓ₀ → Fq2 q r) → Fq2 q r → (Fin ℓ → Fq2 q r) → Fin J → Fq2 q r
  v0 : (Fin ℓ → Fq2 q r) → (Fin ℓ₀ → Fq2 q r) → Fq2 q r → (Fin ℓ → Fq2 q r) → Fin J → Fq2 q r
  Y1 : (Fin ℓ → Fq2 q r) → (Fin ℓ₀ → Fq2 q r) → Fq2 q r → (Fin ℓ → Fq2 q r) →
    (Fin ℓ₂ → Fq2 q r) → Fin 2 → RqC q N
  Y0 : (Fin ℓ → Fq2 q r) → (Fin ℓ₀ → Fq2 q r) → Fq2 q r → (Fin ℓ → Fq2 q r) →
    (Fin ℓ₂ → Fq2 q r) → Fin 2 → RqC q N
  F : StackPath (Fq2 q r) ℓ₀ ℓ ℓ₂ → RqC q N → RqC q N → Fin t → RqC q N

variable {q r N M : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] {κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ}

/-- The spec's front-end prover that `P` denotes. -/
noncomputable def StackProverC.toSpec {ℓ J : ℕ} (P : StackProverC q r N ℓ₀ ℓ ℓ₂ J t) :
    StackProver (NegaQ q N) (Fq2 q r) ℓ₀ ℓ ℓ₂ J 2 where
  sc α βlo γ := (P.sc α βlo γ).run.toSpec
  v1 := P.v1
  v0 := P.v0
  Y1 α βlo γ ρ lam c := RqC.toRq (P.Y1 α βlo γ ρ lam c)
  Y0 α βlo γ ρ lam c := RqC.toRq (P.Y0 α βlo γ ρ lam c)

/-- DR-003's basis `bE` of `E = F_q[u]/(u^2 − r)`: `1, u`. -/
local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))

/-- The representative of `R_q` (`Protocols.negaCoeffRep`). -/
local notation "crT" => negaCoeffRep q N

/-- The constant-term identity of `X^N + 1` over `E` (`Protocols.negaCtTwist`). -/
local notation "ctwT" => negaCtTwist (Fq2 q r) N

/-- The ring twist of `X^N + 1` (`Protocols.negaRingTwist`). -/
local notation "rtT" => negaRingTwist q N

end ProtogaLattice.Exec
