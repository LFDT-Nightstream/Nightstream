import ProtogaLattice.Spec.IVC.Scheme.StackV1
import ProtogaLattice.Spec.IVC.Scheme.V1

/-!
# DR-018's targets over the step on the lane cube in one slot

Decision records: `paper/decisions/DR-030-hybrid-encoding.md`, unit H4, and
`paper/decisions/DR-018-recursive-verifier.md`, items 3 and 5, as DR-027's `Exec.IVC.StackTargets`
for `LaneIVC`. None is proved here. Lemma 17's statement is `IVCLemma17`, which no
scheme's details enter.

* `V1LaneCircuitSound`: `F'`'s soundness for its layout gives `CircuitSound` at every bound.
* `V1LaneFinalCheckRelaxes`: the final check after `k ≤ L` folds implies the running relation at
  any `γ k ≥ k T (b − 1)`.
* `V1LaneStateHashBinds`: two different inputs of the state hash with iterations below `q` and one
  hash give a collision of DR-008's sponge on their own two inputs, or of the accumulator digest on
  two different accumulators.
* `V1LaneVerifyAccepts`: the executable final verifier is the scheme's `Accepts`.
* `V1LaneIVCComplete`: with `F'` complete for its layout, the honest prover's final proof is
  accepted for every valid run of at most `L` steps.
* `V1LaneIVCNonVacuous`: under the same hypotheses with `1 ≤ L`, one honest step with a valid
  witness is accepted and starts the reverse extraction, and the final check implies the running
  relation.
* `V1LaneFPrimeEncodes`: what `F'` over the step on the lane cube and its layout must satisfy,
  `FPrimeSound` and `FPrimeComplete` together, with state width `4`.
-/

namespace ProtogaLattice.Exec.IVC

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC

/-- Lemma 17's statement holds for every scheme of one function, every relation, every decider
part with its decider and extractor, every admission and efficiency predicate, and both
errors. -/
def IVCLemma17 : Prop :=
  ∀ (T : Types) (S : Scheme T) (R : Relations T) (P : Type) (decide : ℕ → T.Running → P → Prop)
    (ext : ℕ → T.Running → P → T.RunningWitness) (Admitted : NifsAdversary T → Prop)
    (StageAdmitted : Stage T P → Prop)
    (Efficient : (A : NifsAdversary T) → NifsExtractor A → Prop) (ε δ : ℝ),
    S.KnowledgeSound R decide ext Admitted StageAdmitted Efficient ε δ

/-- Over the step on the lane cube in one slot, `F'`'s soundness for its layout gives
Construction 2's `CircuitSound` for the relations at any bounds. -/
def V1LaneCircuitSound : Prop :=
  ∀ (q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ) [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (lay : X.Layout) (γ : ℕ → ℕ) (βf β : ℕ),
    X.FPrimeSound lay → X.scheme.CircuitSound (X.relations γ βf β lay)

/-- The final check after `k` folds implies the running relation after `k` folds at any bounds
`γ k ≥ k T (b − 1)` for `k ≤ L`. -/
def V1LaneFinalCheckRelaxes : Prop :=
  ∀ (q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ) [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (γ : ℕ → ℕ),
    (∀ k ≤ X.L, k * X.T * (X.b - 1) ≤ γ k) →
    ∀ k U W, X.finalCheck k U W → laneDecide X.lay X.idx X.bits X.dk.cs X.key (γ k) U W = true

/-- Two different inputs of the state hash with iterations below `q` and one hash give a collision
of DR-008's sponge under the state hash's tag on their own two inputs, or a collision of the
accumulator digest on two different accumulators. -/
def V1LaneStateHashBinds : Prop :=
  ∀ (q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ) [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (a b : HashInput X.types),
    a ≠ b → a.iteration < q → b.iteration < q → X.stateHash a = X.stateHash b →
    (X.stateElems a ≠ X.stateElems b ∧
      Duplex.hash X.sponge X.stateTag (X.stateElems a) X.dk.cs.w =
        Duplex.hash X.sponge X.stateTag (X.stateElems b) X.dk.cs.w) ∨
      (a.running ≠ b.running ∧ X.xof.digest a.running = X.xof.digest b.running)

/-- The executable final verifier accepts exactly what the scheme's `Accepts` accepts. -/
def V1LaneVerifyAccepts : Prop :=
  ∀ (q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ) [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t), X.VerifyAccepts

/-- IVC completeness over the step on the lane cube in one slot: with `F'` complete for its
layout, every valid run of at most `L` steps is accepted, for `q ≤ 2^64` with `5 ≤ q`, `N ≤ M`,
`b ≥ 2`, a challenge set that holds every challenge the sampler draws with `T` at least its own,
and `L < q`. -/
def V1LaneIVCComplete : Prop :=
  ∀ (q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ) [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (lay : X.Layout) (Ch : ChallengeSet (negaNorm q N)),
    q ≤ 2 ^ 64 → 5 ≤ q → N ≤ M → 2 ≤ X.b →
    (∀ x ∈ negaChallenges q N 2, x ∈ Ch.C) → Ch.T ≤ X.T → X.L < q →
    X.FPrimeComplete lay → X.Complete lay

/-- Under `V1LaneIVCComplete`'s hypotheses, `1 ≤ L` and bounds `γ k ≥ k T (b − 1)` for `k ≤ L`:
one honest step with a witness valid at `z_0` is accepted and starts the reverse extraction, and
the final check implies the running relation. -/
def V1LaneIVCNonVacuous : Prop :=
  ∀ (q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ) [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (lay : X.Layout) (Ch : ChallengeSet (negaNorm q N))
    (γ : ℕ → ℕ),
    q ≤ 2 ^ 64 → 5 ≤ q → N ≤ M → 2 ≤ X.b →
    (∀ x ∈ negaChallenges q N 2, x ∈ Ch.C) → Ch.T ≤ X.T → X.L < q → 1 ≤ X.L →
    (∀ k ≤ X.L, k * X.T * (X.b - 1) ≤ γ k) → X.FPrimeComplete lay → X.NonVacuous lay γ

/-- What `F'` over the step on the lane cube and its layout must satisfy: state width `4`,
soundness and completeness. -/
def V1LaneFPrimeEncodes {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    [Fact (NonSquare q r)] [NeZero N] (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (lay : X.Layout) :
    Prop :=
  X.dk.cs.w = 4 ∧ X.FPrimeSound lay ∧ X.FPrimeComplete lay

end ProtogaLattice.Exec.IVC
