import ProtogaLattice.Spec.Compression.Argument
import tests.Meta.AxiomAudit

/-!
# The compression verifier: its game and its soundness bound with ideal openings

Decision record: `paper/decisions/DR-028-akita-compression.md`, section 7 and unit C2.
The compression verifier is ported from SuperNeo at `b4e170d` (`NOTICE`). The target states the
theorem of the library as it is, over any finite fields `F ⊆ K`, with `error` written out.

* `CompressionSoundness`: the verifier game's soundness bound. The verifier of SuperNeo's
  `ns_compress::verify` is a public-coin game with ideal Akita openings (`game`). A prover that
  makes `q` oracle queries in the state-restoration experiment names an accepted proof whose
  committed `W` does not satisfy `Relation` with probability at most `q · error` (`soundness`),
  where `error = Σ_tables ((N + T) / |F|)^L + (s − 1 + E + max(D − 1, m − 1)) / |K|
  + (2 + span) / |K| + 3 / |K| + cv / |K| + 2 / |K|`. Akita's knowledge error is not in it (units
  C3 and C4).
-/

namespace ProtogaLattice.Tests.CompressionVerifier

open ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Compression.Verifier

/-- The verifier game's soundness bound with ideal Akita openings. `error` is the largest bad-set
density of a draw: the lookups' `tauError`, the batch's `challengeError`, `3 / |K|` for the first
sum-check, `cv / |K|` for the column point and `2 / |K|` for the key sum-check. On a well-formed
layout with nonzero counts, the matrix part as the honest weights give it, and the columns, rows
and key blocks within their variables, a prover with `q` queries in the state-restoration
experiment names an accepted proof whose committed `W` does not satisfy `Relation` with probability
at most `q · error`. -/
def CompressionSoundness : Prop :=
  ∀ (F K : Type) [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
    [Algebra F K] (P : Params F K) (vf : VerifierData P),
    tauError P = ∑ c : Fin P.claims, (if (P.shape c).lookup then
      (((2 ^ (P.shape c).witness.vars + (2 * (P.shape c).bound + 1) : ℕ) : ℝ) /
        Fintype.card F) ^ P.lookups else 0) ∧
    challengeError P =
      ((P.claims - 1 + (P.equations + max (P.lanes - 1) (maxPublic P - 1)) : ℕ) : ℝ) /
        Fintype.card K + ((2 + P.spanVars : ℕ) : ℝ) / Fintype.card K ∧
    error vf = tauError P + challengeError P + 3 / Fintype.card K +
      vf.columnVars / Fintype.card K + 2 / Fintype.card K ∧
    (WellFormed P → CountsNonzero P → MatrixSpec vf → P.lookups ≤ 2 ^ vf.columnVars →
      P.rows ≤ 2 ^ P.rowVars → (∀ c, (P.shape c).witness.vars - P.laneVars ≤ P.keyBlockVars) →
      ∀ (s : Strategy (Option (Option (Statement P × (ℕ → F))))) (q : ℕ),
        prob s (restore (game vf) q [])
            (fun r => ¬ ∀ a, r = some a → ∀ o, a = some o → Relation P o.1 o.2) ≤
          q * error vf)

theorem compressionSoundness : CompressionSoundness := by
  intro F K _ _ _ _ _ _ _ P vf
  exact ⟨rfl, rfl, rfl, soundness vf⟩

/-! ## Axiom audit: compression verifier -/

#audit_axioms ProtogaLattice.Tests.CompressionVerifier.compressionSoundness
#audit_axioms ProtogaLattice.Compression.Verifier.density_biUnion_le
#audit_axioms ProtogaLattice.Compression.Verifier.density_univ_one
#audit_axioms ProtogaLattice.Compression.Verifier.density_take_le
#audit_axioms ProtogaLattice.Compression.Verifier.density_tauBad_le
#audit_axioms ProtogaLattice.Compression.Verifier.density_lookupBatch_le
#audit_axioms ProtogaLattice.Compression.Verifier.density_ringBatch_le
#audit_axioms ProtogaLattice.Compression.Verifier.density_columnBad_le
#audit_axioms ProtogaLattice.Compression.Verifier.density_challengeBad_le
#audit_axioms ProtogaLattice.Compression.Verifier.tauError_nonneg
#audit_axioms ProtogaLattice.Compression.Verifier.challengeError_nonneg
#audit_axioms ProtogaLattice.Compression.Verifier.error_nonneg
#audit_axioms ProtogaLattice.Compression.Verifier.game_densityLe
#audit_axioms ProtogaLattice.Compression.Verifier.soundness
#audit_axioms ProtogaLattice.Compression.Verifier.lookup_complete
#audit_axioms ProtogaLattice.Compression.Verifier.honest_sum
#audit_axioms ProtogaLattice.Compression.Verifier.key_check_honest
#audit_axioms ProtogaLattice.Compression.Verifier.main_check_honest
#audit_axioms ProtogaLattice.Compression.Verifier.mainComb_degree
#audit_axioms ProtogaLattice.Compression.Verifier.groupSum_join
#audit_axioms ProtogaLattice.Compression.Verifier.groupSum_foldl
#audit_axioms ProtogaLattice.Compression.Verifier.groupSum_groups
#audit_axioms ProtogaLattice.Compression.Verifier.eqAt_split
#audit_axioms ProtogaLattice.Compression.Verifier.sum_mul_conjugate
#audit_axioms ProtogaLattice.Compression.Verifier.sum_list_mul
#audit_axioms ProtogaLattice.Compression.Verifier.window_eq
#audit_axioms ProtogaLattice.Compression.Verifier.slotValue_eq
#audit_axioms ProtogaLattice.Compression.Verifier.blockForm_zero
#audit_axioms ProtogaLattice.Compression.Verifier.sum_run
#audit_axioms ProtogaLattice.Compression.Verifier.sum_entry
#audit_axioms ProtogaLattice.Compression.Verifier.sum_form
#audit_axioms ProtogaLattice.Compression.Verifier.rowWeight_eq
#audit_axioms ProtogaLattice.Compression.Verifier.groupValue_eq
#audit_axioms ProtogaLattice.Compression.Verifier.claimPass_eq
#audit_axioms ProtogaLattice.Compression.Verifier.matrixPass_spec
#audit_axioms ProtogaLattice.Compression.Verifier.game_costLe
#audit_axioms ProtogaLattice.Compression.Verifier.run_soundness
#audit_axioms ProtogaLattice.Compression.Verifier.Slice.sum_place
#audit_axioms ProtogaLattice.Compression.Verifier.Slice.mle_place
#audit_axioms ProtogaLattice.Compression.Verifier.sum_eqAt
#audit_axioms ProtogaLattice.Compression.Verifier.mle_inverse_point
#audit_axioms ProtogaLattice.Compression.Verifier.relation_of_good
#audit_axioms ProtogaLattice.Compression.Verifier.main_truth_nil
#audit_axioms ProtogaLattice.Compression.Verifier.main_truth_final
#audit_axioms ProtogaLattice.Compression.Verifier.game_avoids
#audit_axioms ProtogaLattice.Compression.Verifier.sum_range_ite_mul
#audit_axioms ProtogaLattice.Compression.Verifier.sum_weightTable
#audit_axioms ProtogaLattice.Compression.Verifier.sum_checkTable
#audit_axioms ProtogaLattice.Compression.Verifier.sum_sumTable
#audit_axioms ProtogaLattice.Compression.Verifier.lookupBatch_comm
#audit_axioms ProtogaLattice.Compression.Verifier.sum_sub_claimed
#audit_axioms ProtogaLattice.Compression.Verifier.mle_blocks
#audit_axioms ProtogaLattice.Compression.Verifier.mle_claimWeights
#audit_axioms ProtogaLattice.Compression.Verifier.equations_split
#audit_axioms ProtogaLattice.Compression.Verifier.mle_weightTable
#audit_axioms ProtogaLattice.Compression.Verifier.mle_checkTable
#audit_axioms ProtogaLattice.Compression.Verifier.mle_sumTable
#audit_axioms ProtogaLattice.Compression.Verifier.mle_inverseTable
#audit_axioms ProtogaLattice.Compression.Verifier.mle_aTable
#audit_axioms ProtogaLattice.Compression.Verifier.mle_bTable
#audit_axioms ProtogaLattice.Compression.Verifier.mle_V_opening

end ProtogaLattice.Tests.CompressionVerifier
