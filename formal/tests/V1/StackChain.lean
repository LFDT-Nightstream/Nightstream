import ProtogaLattice.Spec.Folding.Stack.Schedule
import tests.Meta.AxiomAudit

/-!
# DR-027: the stacked light chain

Decision record: `paper/decisions/DR-027-stacked-claims.md`, "Dropping the refresh" and unit B1 of
"The plan": the stacked light step alone, one slot, at most `64` folds per accumulator. v1's step
is DR-030's on the lane cube, whose chain `tests/V1/LaneRun.lean` states at v1. The
target names the library's model, `Proofs.Folding.Stack.Chain`: `StackChain`, `StackTree`,
`StackTuple`, `StackPick`, `stackExt`, `Accepts`, `AllZero`, `CollOK`, `FreshOK` and
`ValidStrategy`.

* `StackChainExtraction`: extraction backwards over a run of stacked folds, `StackChain.extract`
  over any ring setting, `MergedChainExtraction`'s counterpart. At every node whose subtrees have
  only zero collisions, every collision is `0` or a solution of `MSIS_{6Tγ}` for the children's
  bound `γ = γ_max + L'T(b − 1)`; if every collision is `0`, the extracted witness is in
  `StackAccRel` at the input's carried point and multipliers with bound `γ_max + LT(b − 1)`, and
  every fresh opening is valid.
-/

namespace ProtogaLattice.Tests.StackChain

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK ProtogaLattice.Protocols
open scoped Matrix

universe u

/-- Extraction backwards over a run of stacked folds (`MergedChainExtraction`'s counterpart), over
any ring with a coefficient representation and a norm that is the largest centred coefficient.
Setting: a run (`StackChain`: `MergedChain`'s ring setting with the ring twist `rt` and the
readings' points `bits`, the key `A`, the CCS with public columns `P`, `b`, the front end's grid
`S`, which is also the grid of `λ⃗`, the grid of `σ`, `δ`, `α_f` and `c`, and `γ_max`), `1 ≤ b`,
`D ≤ M`, `ν ≤ 2^t` stacked rows, the grid inside the challenge set `C` with at least `ν` and
`t + 1` elements, `S` with at least `3` elements and more than `max(2b, deg + 1)`, and a strategy
whose choices `((π_0, σ_0), δ_0, α_0, c, c')` lie in the grids with `c ≠ c'`. For every tree of
`L` stacked folds accepted from the accumulator `inst`, each child's accumulator at its own point
`r'_hi` and multipliers `G'`:

* `CollOK`: at every node whose subtrees have only zero collisions, every collision of the node is
  `0` or a nonzero kernel vector of `A` of norm at most `6T(γ_max + L' T (b − 1))`, for a node with
  `L'` folds below it;
* if every collision is `0`, the extracted witness is in `StackAccRel` at the input's carried
  point `r` and multipliers `G` with bound `γ_max + L T (b − 1)`, and every fresh opening of every
  node is in `CCSFreshRelCoeff` with bound `b − 1` (`FreshOK`). -/
def StackChainExtraction : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R E : Type u) [CommRing R] [Algebra (ZMod q) R] [Field E]
    [Algebra (ZMod q) E] (D ℓ₀ M ν ℓ₁ ℓ₂ m s κ t : ℕ) (C : StackChain q R E D ℓ₀ M ν ℓ₁ ℓ₂ m s κ)
    (Ch : ChallengeSet C.N)
    (st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂),
    (∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B) → 1 ≤ C.b → D ≤ M →
    ν ≤ 2 ^ t → C.grid ⊆ Ch.C → ν ≤ #C.grid → t + 1 ≤ #C.grid → 3 ≤ #C.S →
    max (2 * C.b) (C.cs.degree + 1) < #C.S →
    (∀ h, (st h).τ.1 ∈ mergedPaths C.S ℓ₀ (ℓ₀ + ℓ₁) ×ˢ Fintype.piFinset (fun _ : Fin ℓ₂ => C.S) ∧
      (st h).τ.2 ∈ C.grid ∧ (st h).δ ∈ C.grid ∧ (st h).α ∈ C.grid ∧ (st h).c ∈ C.grid ∧
      (st h).c' ∈ C.grid ∧ (st h).c ≠ (st h).c') →
    ∀ (L : ℕ) (tr : StackTree q R E κ ℓ₀ ℓ₁ ℓ₂ m (s + 2) ν t L)
      (h : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂)) (inst : StackAccInst R E κ ℓ₁ s D ν t),
      C.Accepts inst tr →
      C.CollOK st (fun j => 6 * Ch.T * (C.γmax + j * Ch.T * (C.b - 1))) h inst tr ∧
        (C.AllZero st h inst tr →
          StackAccRel C.bE C.rt C.pos C.N C.A (C.cs.priv C.P) (C.γmax + L * Ch.T * (C.b - 1)) inst
              (stackExt C st h inst tr) ∧
            C.FreshOK st h inst tr)

theorem stackChainExtraction : StackChainExtraction.{u} := by
  intro q _ R E _ _ _ _ D ℓ₀ M ν ℓ₁ ℓ₂ m s κ t C Ch st hN hb hDM hn hgrid hσ hα hS3 hSd hst L tr h
    inst hA
  exact C.extract hN hb hDM hn Ch hgrid hσ hα hS3 hSd hst tr h inst hA

/-! ## Axiom audit: the targets and every library theorem of the run and its chain -/

#audit_axioms ProtogaLattice.Tests.StackChain.stackChainExtraction

-- Proofs.Folding.Stack.Chain
#audit_axioms ProtogaLattice.Protocols.stepOut1_stackNodeProver
#audit_axioms ProtogaLattice.Protocols.bindExtract_stackNodeProver_one
#audit_axioms ProtogaLattice.Protocols.bindExtract_stackNodeProver_zero
#audit_axioms ProtogaLattice.Protocols.bindCollision_stackNodeProver
#audit_axioms ProtogaLattice.Protocols.stackStepOut_stackNodeProver
#audit_axioms ProtogaLattice.Protocols.stackNext_eq
#audit_axioms ProtogaLattice.Protocols.mem_stackTree_const
#audit_axioms ProtogaLattice.Protocols.StackChain.CollOK.mono
#audit_axioms ProtogaLattice.Protocols.StackChain.stepTreeLeaf_iff
#audit_axioms ProtogaLattice.Protocols.StackAccRel.mono
#audit_axioms ProtogaLattice.Protocols.StackChain.extract_fold
#audit_axioms ProtogaLattice.Protocols.StackChain.extract
-- Spec.Folding.Stack.Schedule
#audit_axioms ProtogaLattice.Protocols.scanl_eq_cons_tail
#audit_axioms ProtogaLattice.Protocols.StackChain.honestTree_accepts
#audit_axioms ProtogaLattice.Protocols.StackChain.run_complete
#audit_axioms ProtogaLattice.Protocols.StackChain.run_complete_zero

end ProtogaLattice.Tests.StackChain
