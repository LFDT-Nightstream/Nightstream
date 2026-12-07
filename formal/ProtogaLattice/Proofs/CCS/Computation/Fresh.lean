import ProtogaLattice.Implementation.CCS.Computation.Prover
import ProtogaLattice.Foundations.Ring.Rq.Ajtai
import ProtogaLattice.Foundations.Sumcheck.Computation.SumCheck
import ProtogaLattice.Proofs.Folding.Range.Nega

/-!
# An honest fresh witness is in the fresh relation

Decision records: `paper/decisions/DR-015-merged-sumcheck.md`, section 6, and
`paper/decisions/DR-027-stacked-claims.md`, unit A5, which moved it here from `Exec.Run.RunSpec`
so that the stacked run's completeness (`Exec.Stack.RunSpec`) builds on it without the merged run.

* `freshRel_of_honest`: over the executable ring `RqC q μ`, read over `R_q` through `RqC.toRq`, a
  fresh witness of norm below `b` whose decoding satisfies a square CCS `cs` over `ℤ_q` is in
  `CCSFreshRelCoeff` with bound `b − 1`, for the commitment `A w` and the public state its decoding
  holds.
-/

namespace ProtogaLattice.Exec

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
open scoped Matrix

variable {q r μ M κ ℓ₀ ℓ₁ s t : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero μ]

/-- The representative of `R_q` (`Protocols.negaCoeffRep`). -/
local notation "crT" => negaCoeffRep q μ

omit [Fact (NonSquare q r)] in
/-- A fresh witness of norm below `b` whose decoding satisfies the CCS is in `CCSFreshRelCoeff`
with bound `b − 1`, for the commitment `A w` and the public state its decoding holds. -/
theorem freshRel_of_honest (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q μ)) {b : ℕ} {w : Fin (2 ^ ℓ₁) → RqC q μ}
    (hw : ∀ j, RqC.infNorm (w j) ≤ b - 1) (hsat : cs.satC (decodeC w) = true) :
    CCSFreshRelCoeff crT (binEquiv ℓ₁) (negaNorm q μ) (A.map RqC.toRq) cs.toSpec cs.pubSet
      (cs.pubVals (cs.pubOf (decodeC w))) (b - 1) (fun i => RqC.toRq ((A *ᵥ w) i))
      fun j => RqC.toRq (w j) := by
  have hdec : (fun x => toZ (decodeC w (binEquiv ℓ₁ x))) =
      Protocols.decodeCoeff crT (binEquiv ℓ₁) fun i => RqC.toRq (w i) :=
    funext (toZ_decodeC w)
  refine ⟨funext fun i => ?_, (negaNorm q μ).vecNorm_le_iff.mpr fun j => ?_, ?_⟩
  · rw [← RqC.toRq_commit, RqC.commit_eq_mulVec]
  · rw [negaNorm_norm, ← RqC.infNorm_eq_negaInfNorm]
    exact hw j
  · rw [← hdec, cs.pubSubst_pubVals rfl]
    exact (FqCCS.satC_iff cs _).mp hsat

end ProtogaLattice.Exec
