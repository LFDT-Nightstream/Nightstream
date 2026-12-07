import ProtogaLattice.Spec.Compression.Argument
import tests.Meta.AxiomAudit

/-!
# The compression libraries: cubes, roots, densities, sum-check rounds and logUp

Decision record: `paper/decisions/DR-028-akita-compression.md`, unit C2. `Proofs/Compression/Lib/` is
ported from SuperNeo at `b4e170d` (`NOTICE`). The target states the theorems of the library as
they are, over any finite field `K`.

* `LogUpSound`: logUp's soundness. For `L` challenges, the bad set `lookupBad` has density at most
  `((N + T) / |K|)^L` (`density_lookupBad_le`). With nonzero counts below `N` in `K`, a challenge
  vector outside it at which every lookup has no pole and balances
  `Σ_x 1/(τ − w x) = Σ_t m t/(τ − value t)` shows that every cell below `N` is a value below `T`
  (`lookup_sound`).
-/

namespace ProtogaLattice.Tests.CompressionLib

open ProtogaLattice.Compression.Lib

/-- logUp's soundness, Haböck's lookup as SuperNeo's `lookup` runs it: the bad challenges of `L`
lookups of one table have density at most `((N + T) / |K|)^L`, and outside them a balanced lookup
with no pole puts every cell `w x`, `x < N`, among the values `value t`, `t < T`. -/
def LogUpSound : Prop :=
  ∀ (K : Type) [Field K] [DecidableEq K] [Fintype K] (L N T : ℕ) (w value m : ℕ → K),
    density (lookupBad L N T w value m) ≤ (((N + T : ℕ) : ℝ) / Fintype.card K) ^ L ∧
    ((∀ n : ℕ, 0 < n → n ≤ N → (n : K) ≠ 0) → ∀ τ ∉ lookupBad L N T w value m,
      (∀ k, (∀ y < N, τ k ≠ w y) ∧ ∀ t < T, τ k ≠ value t) →
      (∀ k, ∑ y ∈ Finset.range N, 1 / (τ k - w y) =
        ∑ t ∈ Finset.range T, m t / (τ k - value t)) →
      ∀ x < N, ∃ t < T, w x = value t)

theorem logUpSound : LogUpSound := by
  intro K _ _ _ L N T w value m
  exact ⟨density_lookupBad_le L N T w value m, lookup_sound L N T w value m⟩

/-- A fresh round with a known equality factor and `n` transmitted quotient coefficients
has degree at most `n + 1`. Its Boolean sum determines the omitted quotient constant for
every equality coordinate. -/
def FactoredRoundEncoding : Prop :=
  ∀ (K : Type) [Field K] (n : ℕ) (tail : Fin n → K) (α q₀ claim : K),
    let t := coeffPoly tail
    let p := factoredRound α q₀ t
    p.natDegree ≤ n + 1 ∧
      (p.eval 0 + p.eval 1 = claim → factoredRound α (claim - α * t.eval 1) t = p)

theorem factoredRoundEncoding : FactoredRoundEncoding := by
  intro K _ n tail α q₀ claim
  exact ⟨factoredRound_degree α q₀ tail, factoredRound_restore α q₀ claim _⟩

/-! ## Axiom audit: the target and every theorem of `Proofs/Compression/Lib/` -/

#audit_axioms ProtogaLattice.Tests.CompressionLib.logUpSound
#audit_axioms ProtogaLattice.Tests.CompressionLib.factoredRoundEncoding
#audit_axioms ProtogaLattice.Compression.Lib.lineAt_eval
#audit_axioms ProtogaLattice.Compression.Lib.lineAt_natDegree
#audit_axioms ProtogaLattice.Compression.Lib.natDegree_aeval_le
#audit_axioms ProtogaLattice.Compression.Lib.eval_aeval
#audit_axioms ProtogaLattice.Compression.Lib.eval_congr
#audit_axioms ProtogaLattice.Compression.Lib.eval_cubeSum
#audit_axioms ProtogaLattice.Compression.Lib.natDegree_cubeSum_le
#audit_axioms ProtogaLattice.Compression.Lib.combRound_truth
#audit_axioms ProtogaLattice.Compression.Lib.combTruth_final
#audit_axioms ProtogaLattice.Compression.Lib.combTruth_nil
#audit_axioms ProtogaLattice.Compression.Lib.product_truth_nil
#audit_axioms ProtogaLattice.Compression.Lib.product_truth_final
#audit_axioms ProtogaLattice.Compression.Lib.productComb_degree
#audit_axioms ProtogaLattice.Compression.Lib.cubeSum_add
#audit_axioms ProtogaLattice.Compression.Lib.cubeSum_zero
#audit_axioms ProtogaLattice.Compression.Lib.cubeSum_mul_left
#audit_axioms ProtogaLattice.Compression.Lib.map_cubeSum
#audit_axioms ProtogaLattice.Compression.Lib.fold_append
#audit_axioms ProtogaLattice.Compression.Lib.fold_append_single
#audit_axioms ProtogaLattice.Compression.Lib.mle_append
#audit_axioms ProtogaLattice.Compression.Lib.mle_cons
#audit_axioms ProtogaLattice.Compression.Lib.bindLow_add
#audit_axioms ProtogaLattice.Compression.Lib.bindLow_mul_left
#audit_axioms ProtogaLattice.Compression.Lib.bindLow_sub
#audit_axioms ProtogaLattice.Compression.Lib.fold_add
#audit_axioms ProtogaLattice.Compression.Lib.fold_mul_left
#audit_axioms ProtogaLattice.Compression.Lib.fold_sub
#audit_axioms ProtogaLattice.Compression.Lib.fold_const
#audit_axioms ProtogaLattice.Compression.Lib.mle_add
#audit_axioms ProtogaLattice.Compression.Lib.mle_mul_left
#audit_axioms ProtogaLattice.Compression.Lib.mle_sub
#audit_axioms ProtogaLattice.Compression.Lib.mle_const
#audit_axioms ProtogaLattice.Compression.Lib.fold_congr
#audit_axioms ProtogaLattice.Compression.Lib.mle_congr
#audit_axioms ProtogaLattice.Compression.Lib.mle_eq_cubeSum
#audit_axioms ProtogaLattice.Compression.Lib.mle_eqAt
#audit_axioms ProtogaLattice.Compression.Lib.fold_shift
#audit_axioms ProtogaLattice.Compression.Lib.mle_append_top
#audit_axioms ProtogaLattice.Compression.Lib.mle_append_split
#audit_axioms ProtogaLattice.Compression.Lib.mle_delta
#audit_axioms ProtogaLattice.Compression.Lib.mle_low_support
#audit_axioms ProtogaLattice.Compression.Lib.mle_append_zeros
#audit_axioms ProtogaLattice.Compression.Lib.cubeSum_eq_sum_range
#audit_axioms ProtogaLattice.Compression.Lib.mle_finset_sum
#audit_axioms ProtogaLattice.Compression.Lib.mle_swap
#audit_axioms ProtogaLattice.Compression.Lib.density_nonneg
#audit_axioms ProtogaLattice.Compression.Lib.density_mono
#audit_axioms ProtogaLattice.Compression.Lib.density_union_le
#audit_axioms ProtogaLattice.Compression.Lib.density_empty
#audit_axioms ProtogaLattice.Compression.Lib.density_le_one
#audit_axioms ProtogaLattice.Compression.Lib.density_congr
#audit_axioms ProtogaLattice.Compression.Lib.density_product
#audit_axioms ProtogaLattice.Compression.Lib.density_prod_le
#audit_axioms ProtogaLattice.Compression.Lib.density_prod_le'
#audit_axioms ProtogaLattice.Compression.Lib.density_zeros_le
#audit_axioms ProtogaLattice.Compression.Lib.density_linePoly_le
#audit_axioms ProtogaLattice.Compression.Lib.density_pi_mem
#audit_axioms ProtogaLattice.Compression.Lib.density_linear_le
#audit_axioms ProtogaLattice.Compression.Lib.density_mle_zero_le
#audit_axioms ProtogaLattice.Compression.Lib.residuePoly_natDegree
#audit_axioms ProtogaLattice.Compression.Lib.residuePoly_eval_pole
#audit_axioms ProtogaLattice.Compression.Lib.residuePoly_ne_zero
#audit_axioms ProtogaLattice.Compression.Lib.fraction_sum_mul
#audit_axioms ProtogaLattice.Compression.Lib.fraction_sum_bad
#audit_axioms ProtogaLattice.Compression.Lib.lookupPoly_natDegree
#audit_axioms ProtogaLattice.Compression.Lib.lookup_fraction_sum
#audit_axioms ProtogaLattice.Compression.Lib.lookup_root
#audit_axioms ProtogaLattice.Compression.Lib.density_lookupBad_le
#audit_axioms ProtogaLattice.Compression.Lib.lookup_sound
#audit_axioms ProtogaLattice.Compression.Lib.zeros_card_le
#audit_axioms ProtogaLattice.Compression.Lib.eval_ne_of_not_mem_zeros
#audit_axioms ProtogaLattice.Compression.Lib.zeros_card_le_of_natDegree_le
#audit_axioms ProtogaLattice.Compression.Lib.card_biUnion_le_mul
#audit_axioms ProtogaLattice.Compression.Lib.linePoly_eval
#audit_axioms ProtogaLattice.Compression.Lib.linePoly_natDegree
#audit_axioms ProtogaLattice.Compression.Lib.linePoly_ne_zero
#audit_axioms ProtogaLattice.Compression.Lib.twoPow_roots_card_le
#audit_axioms ProtogaLattice.Compression.Lib.twoPow_ne_neg_one
#audit_axioms ProtogaLattice.Compression.Lib.rowPoint_degenerate_card_le
#audit_axioms ProtogaLattice.Compression.Lib.coeffPoly_natDegree
#audit_axioms ProtogaLattice.Compression.Lib.coeffPoly_eval
#audit_axioms ProtogaLattice.Compression.Lib.coeffPoly_coeff
#audit_axioms ProtogaLattice.Compression.Lib.coeffPoly_check
#audit_axioms ProtogaLattice.Compression.Lib.factoredRound_sum
#audit_axioms ProtogaLattice.Compression.Lib.factoredRound_restore
#audit_axioms ProtogaLattice.Compression.Lib.factoredRound_degree
#audit_axioms ProtogaLattice.Compression.Lib.factoredRound_injective

end ProtogaLattice.Tests.CompressionLib
