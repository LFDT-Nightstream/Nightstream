import ProtogaLattice.Spec.Compression.Argument
import tests.Meta.AxiomAudit

/-!
# The compression algebra: ring equations at a point, batching and the committed key

Decision record: `paper/decisions/DR-028-akita-compression.md`, decision 4 and unit C2.
The compression algebra is ported from SuperNeo at `b4e170d` (`NOTICE`). The target states
theorems of the library as they are, over any field `K`.

* `CompressionKeyReduction`: the key reduction. The verifier reads no element of the Ajtai key.
  The sum over the cube of the weights `weightTable` times `F` is the key's part of the public
  weights, `keyPart` (`key_sum`). At the key sum-check's end point `(λ, β′)` the weights are
  `weightAt` (`weightAt_spec`), and `F = Σ_{i < κ} ω^i A(i, ·, ·)` is `rowScale` times one value of
  the key polynomial `keyTable` at the point and the row point (`folded_at`).
-/

namespace ProtogaLattice.Tests.CompressionAlgebra

open ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Algebra

/-- The key reduction (DR-028 decision 4, SuperNeo's `key.rs`): one sum-check reduces the key's
part of the weights to one value of the committed key polynomial. Its sum is `keyPart`, its weights
at the end point are `weightAt`, and the folded key there is `rowScale r ω` times the key polynomial
at the point followed by the row point, when no `1 + ω^(2^k)` vanishes. -/
def CompressionKeyReduction : Prop :=
  ∀ (K : Type) [Field K],
    (∀ (s D b : ℕ) (u : ℕ → K) (uses : Fin s → Use K) (F : ℕ → K),
      (∀ c, (uses c).blocks ≤ 2 ^ b) → 0 < D →
        ∑ x ∈ Finset.range (D * 2 ^ b), weightTable D u uses x * F x = keyPart D u uses F) ∧
    (∀ (s d b : ℕ) (u : ℕ → K) (uses : Fin s → Use K) (point : List K),
      point.length = d + b →
      (∀ c, (uses c).point.length ≤ b ∧ (uses c).blocks ≤ 2 ^ (uses c).point.length) →
        mle point (weightTable (2 ^ d) u uses) = weightAt (2 ^ d) d u uses point) ∧
    ∀ (D b κ r : ℕ) (A : ℕ → ℕ → ℕ → K) (ω : K) (point : List K),
      2 ^ point.length = D * 2 ^ b → κ ≤ 2 ^ r → (∀ k < r, 1 + ω ^ 2 ^ k ≠ 0) →
        mle point (folded D κ A ω) = rowScale r ω * mle (point ++ rowPoint r ω) (keyTable D b κ A)

theorem compressionKeyReduction : CompressionKeyReduction := by
  intro K _
  exact ⟨fun _ => key_sum, fun _ => weightAt_spec, folded_at⟩

/-! ## Axiom audit: compression algebra -/

#audit_axioms ProtogaLattice.Tests.CompressionAlgebra.compressionKeyReduction
#audit_axioms ProtogaLattice.Compression.Algebra.claim_difference
#audit_axioms ProtogaLattice.Compression.Algebra.coeffPoly_coeff_eq
#audit_axioms ProtogaLattice.Compression.Algebra.density_poly_zero_le
#audit_axioms ProtogaLattice.Compression.Algebra.density_batch_le
#audit_axioms ProtogaLattice.Compression.Algebra.claimBatch_eq
#audit_axioms ProtogaLattice.Compression.Algebra.density_univ_eq_one
#audit_axioms ProtogaLattice.Compression.Algebra.value_zero_density
#audit_axioms ProtogaLattice.Compression.Algebra.density_claimBatch_le
#audit_axioms ProtogaLattice.Compression.Algebra.density_claims_le
#audit_axioms ProtogaLattice.Compression.Algebra.sum_range_mul
#audit_axioms ProtogaLattice.Compression.Algebra.sum_range_ite
#audit_axioms ProtogaLattice.Compression.Algebra.key_sum
#audit_axioms ProtogaLattice.Compression.Algebra.weightAt_spec
#audit_axioms ProtogaLattice.Compression.Algebra.folded_at
#audit_axioms ProtogaLattice.Compression.Algebra.rowPoint_length
#audit_axioms ProtogaLattice.Compression.Algebra.rowPoint_spec
#audit_axioms ProtogaLattice.Compression.Algebra.sum_range_double
#audit_axioms ProtogaLattice.Compression.Algebra.sum_eqProd_cons
#audit_axioms ProtogaLattice.Compression.Algebra.sum_eqProd_full
#audit_axioms ProtogaLattice.Compression.Algebra.prefixLoop_spec
#audit_axioms ProtogaLattice.Compression.Algebra.eqAt_mul_eqAt
#audit_axioms ProtogaLattice.Compression.Algebra.eqAt_zero
#audit_axioms ProtogaLattice.Compression.Algebra.eqAt_append_low
#audit_axioms ProtogaLattice.Compression.Algebra.prefixEquality_spec
#audit_axioms ProtogaLattice.Compression.Algebra.monomial_comm
#audit_axioms ProtogaLattice.Compression.Algebra.value_add
#audit_axioms ProtogaLattice.Compression.Algebra.value_sub
#audit_axioms ProtogaLattice.Compression.Algebra.value_smul
#audit_axioms ProtogaLattice.Compression.Algebra.value_sum
#audit_axioms ProtogaLattice.Compression.Algebra.lanes_eq_monomial
#audit_axioms ProtogaLattice.Compression.Algebra.lanes_eq_split
#audit_axioms ProtogaLattice.Compression.Algebra.lanes_eq_normalized
#audit_axioms ProtogaLattice.Compression.Algebra.value_mul
#audit_axioms ProtogaLattice.Compression.Algebra.value_mul_comm
#audit_axioms ProtogaLattice.Compression.Algebra.mul_conjugate_zero

end ProtogaLattice.Tests.CompressionAlgebra
