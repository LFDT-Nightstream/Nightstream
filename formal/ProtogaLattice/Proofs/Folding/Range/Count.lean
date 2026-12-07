import ProtogaLattice.Proofs.Folding.Range.Coeff
import ProtogaLattice.Foundations.Sumcheck.Count

/-!
# Π_NC's zero-sets on a fixed witness, counted

Paper: Appendix C.2 (Π_NC, lines 996–1024) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`; DR-003 and DR-015.

`nc_sound` needs acceptance on every path. When the witness is fixed before the challenges, as in
DR-015's merged front end on fixed openings (`Proofs.Folding.Merged.Count`), the challenges on which a
check passes can be counted.

* `sampling_field`: every finite set of a field is a sampling set.
* `card_batch_zeros_le`: the batched value `∑_i γ^i c_i` with some `c_{i₀} ≠ 0` vanishes for at
  most `k − 1` values of `γ`.
* `card_zeroCheck_zeros_le`: for a function `h` with `h(x₀) ≠ 0`, `∑_x eq(x, α) h(x)` vanishes
  for at most `ℓ |S|^{ℓ−1}` of the `α ∈ S^ℓ`, since it is the multilinear extension of `h` at `α`.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset Fintype ProtogaLattice.Math ProtogaLattice.RoK
open scoped Matrix

section Field

variable {E : Type*} [Field E] {ℓ k : ℕ}

theorem sampling_field (S : Finset E) :
    ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors E :=
  fun _ _ _ _ hab => mem_nonZeroDivisors_of_ne_zero (sub_ne_zero.mpr hab)

open Classical in
/-- The `γ`-batching, counted: `∑_{i<k} γ^i c_i` vanishes for at most `k − 1` values of `γ` when
some `c_i` is nonzero. -/
theorem card_batch_zeros_le (S : Finset E) {c : Fin k → E} {i₀ : Fin k} (hc : c i₀ ≠ 0) :
    #{γ ∈ S | ∑ i : Fin k, γ ^ (i : ℕ) * c i = 0} ≤ k - 1 := by
  set p : Polynomial E := ∑ i : Fin k, Polynomial.C (c i) * Polynomial.X ^ (i : ℕ)
  have hp : p ≠ 0 := fun h => hc (by
    have hi := congrArg (AddMonoidAlgebra.coeff · (i₀ : ℕ)) h
    simpa only [p, Polynomial.finsetSum_coeff, Polynomial.coeff_C_mul_X_pow, Fin.val_inj,
      Finset.sum_ite_eq, mem_univ, ite_true, Polynomial.coeff_zero] using hi)
  have hdeg : p.natDegree ≤ k - 1 := Polynomial.natDegree_sum_le_of_forall_le _ _ fun i _ =>
    (Polynomial.natDegree_C_mul_X_pow_le _ _).trans (Nat.le_sub_one_of_lt i.isLt)
  refine le_trans (card_le_card fun γ hγ => ?_) ((Polynomial.card_roots_le_natDegree (sampling_field S)
    hp).trans hdeg)
  rw [mem_filter] at hγ ⊢
  refine ⟨hγ.1, ?_⟩
  rw [← hγ.2]
  simp only [p, Polynomial.eval_finsetSum, Polynomial.eval_mul, Polynomial.eval_C,
    Polynomial.eval_pow, Polynomial.eval_X, mul_comm]

open Classical in
/-- The zero-check, counted: if `h(x₀) ≠ 0`, then `∑_x eq(x, α) h(x)` vanishes for at most
`ℓ |S|^{ℓ−1}` of the `α ∈ S^ℓ`. -/
theorem card_zeroCheck_zeros_le (S : Finset E) {h : (Fin ℓ → Bool) → E} {x₀ : Fin ℓ → Bool}
    (hx₀ : h x₀ ≠ 0) :
    #{α ∈ piFinset (fun _ : Fin ℓ => S) | ∑ x, eqVal α (cube x) * h x = 0} ≤
      ℓ * #S ^ (ℓ - 1) := by
  have hmle : ∀ α, eval α (mle (K := E) (E := E) h) = ∑ x, eqVal α (cube x) * h x := fun α => by
    simp only [mle, map_sum, eval_mul, eval_C, eval_eqPoly, Algebra.algebraMap_self,
      RingHom.id_apply]
    exact sum_congr rfl fun y _ => by rw [mul_comm, eqVal_comm]
  have hne : mle (K := E) (E := E) h ≠ 0 := fun h0 => hx₀ (by
    have hx := eval_cube_mle (E := E) h x₀
    rw [h0, map_zero, Algebra.algebraMap_self, RingHom.id_apply] at hx
    exact hx.symm)
  have hz := MvPolynomial.card_zeros_le_of_degreeOf_le (sampling_field S) hne (degreeOf_mle_le h)
  rw [one_mul] at hz
  refine le_trans (card_le_card fun α hα => ?_) hz
  rw [mem_filter] at hα ⊢
  exact ⟨hα.1, by rw [hmle]; exact hα.2⟩

end Field

end ProtogaLattice.Protocols
