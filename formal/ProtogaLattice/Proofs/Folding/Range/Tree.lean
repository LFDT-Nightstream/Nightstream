import ProtogaLattice.Proofs.Folding.Range.NC
import ProtogaLattice.Foundations.Sumcheck.Tree

/-!
# Π_NC on a tree of transcripts

Paper: Appendix C.2 (lines 1012–1024) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`; DR-003.

Π_NC's verifier sends `α ∈ E^ℓ` and `γ ∈ E` in one message, then runs the sumcheck. AFK22's
special soundness (Attema, Fehr, Klooß, J. Cryptology 36(4), article 36, 2023, Definitions 6 and
7) has one challenge per round, and a set of distinct tuples `(α, γ)` does not determine a
multilinear polynomial in `α`. So the first message is split into the rounds `γ`, `α_1`, …, `α_ℓ`,
with empty prover messages between them; the verifier's distribution is unchanged. The tree has
`k` values of `γ` at the root, under each a tree of `α`'s with `2` children per node (`Tα γ`), and
under each `α` a sumcheck tree with `2b + 1` children per node (`Tr γ α`). The arities are the
degrees of `nc_sound`'s three grid steps plus one: `k − 1` in `γ`, `1` in each `α_j` and `2b` in
each sumcheck variable. The argument reads the tree from the leaves: the sumcheck at each
`(γ, α)` (`sumcheck_sound_tree`), the zero-check below each `γ` (`eq_zero_of_zeroCheck_tree`), then
the batching over the `γ`'s (`eq_zero_of_batch`). With constant sets this is `nc_sound`.

As in `nc_sound`, the witnesses `w_i` are the same at every leaf; in a composed protocol the
commitments' binding supplies this.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.RoK

variable {K E : Type*} [Field K] [Field E] [Algebra K E] {ℓ k : ℕ}

/-- The zero-check on a tree: if every node of `T` has at least two children and
`∑_x eq(x, α) f(x) = 0` on every path `α` of `T`, then `f` vanishes on `{0,1}^ℓ`. -/
theorem eq_zero_of_zeroCheck_tree (T : ChallengeTree E ℓ) (hT : ∀ i pre, 1 < (T i pre).card)
    {f : (Fin ℓ → Bool) → E} (h : ∀ α, T.IsPath α → ∑ x, eqVal α (cube x) * f x = 0)
    (x : Fin ℓ → Bool) : f x = 0 := by
  have hzero : mle (K := E) (E := E) f = 0 := by
    refine eq_zero_of_eval_tree T (fun i pre => ⟨fun a _ a' _ ha =>
      mem_nonZeroDivisors_of_ne_zero (sub_ne_zero.mpr ha), hT i pre⟩) (degreeOf_mle_le f)
      fun α hα => ?_
    rw [← h α hα]
    simp only [mle, map_sum, eval_mul, eval_C, eval_eqPoly, Algebra.algebraMap_self,
      RingHom.id_apply]
    exact sum_congr rfl fun y _ => by rw [mul_comm, eqVal_comm]
  have hx := eval_cube_mle (E := E) f x
  rw [hzero, map_zero, Algebra.algebraMap_self, RingHom.id_apply] at hx
  exact hx.symm

/-- Π_NC's deterministic soundness on a tree. Let `1 ≤ b`, let `Sγ ⊆ E` have at least `k`
elements, every node of every `Tα γ` at least `2` children, and every node of every `Tr γ α` more
than `2b` children. Take any prover, and suppose that at every leaf `(γ, α, r')` of the tree the
verifier accepts and the output `((t_i), r', (y'_i); (w_i))` lies in `Ξ_eval`. Then
`((t_i); (w_i)) ∈ Ξ_norm`. -/
theorem nc_sound_tree {Cm : Type*} {com : ((Fin ℓ → Bool) → K) → Cm} {b : ℕ} (hb : 1 ≤ b)
    {t : Fin k → Cm} {w : Fin k → (Fin ℓ → Bool) → K} (P : NCProver E ℓ k) {Sγ : Finset E}
    (hγ : k ≤ Sγ.card) {Tα : E → ChallengeTree E ℓ} (hα : ∀ γ i pre, 1 < (Tα γ i pre).card)
    {Tr : E → (Fin ℓ → E) → ChallengeTree E ℓ} (hr : ∀ γ α i pre, 2 * b < (Tr γ α i pre).card)
    (h : ∀ γ ∈ Sγ, ∀ α, (Tα γ).IsPath α → ∀ r, (Tr γ α).IsPath r →
      ncAccepts b α γ ((P.sc α γ).msgs r) r (P.y α γ r) ∧ EvalRel com t r (P.y α γ r) w) :
    NormRel com b t w := by
  have hsamp : ∀ (S : Finset E), ∀ a ∈ S, ∀ a' ∈ S, a ≠ a' → a - a' ∈ nonZeroDivisors E :=
    fun _ _ _ _ _ ha => mem_nonZeroDivisors_of_ne_zero (sub_ne_zero.mpr ha)
  have h1 : ∀ γ ∈ Sγ, ∀ α, (Tα γ).IsPath α → cubeSum (ncQ b α γ w) = 0 :=
    fun γ hγ' α hα' => (sumcheck_sound_tree (Tr γ α) (fun i pre => ⟨hsamp _, hr γ α i pre⟩)
      (degreeOf_ncQ_le hb α γ w) (P.sc α γ) fun r hr' => by
        obtain ⟨⟨hc, hv⟩, hev⟩ := h γ hγ' α hα' r hr'
        refine ⟨hc, ?_⟩
        rw [hv, ncQ, eval_mul, eval_eqPoly, eval_ncPoly]
        exact congrArg _ (congrArg _ (funext fun i => (hev i).2))).symm
  have h2 : ∀ γ ∈ Sγ, ∀ x, ncTheta b γ (fun i => algebraMap K E (w i x)) = 0 := fun γ hγ' =>
    eq_zero_of_zeroCheck_tree (Tα γ) (hα γ) fun α hα' => by
      rw [← h1 γ hγ' α hα']
      exact sum_congr rfl fun x _ => by rw [ncQ, eval_mul, eval_eqPoly, eval_cube_ncPoly]
  intro i
  obtain ⟨γ₀, hγ₀⟩ : Sγ.Nonempty := card_pos.mp (by have := i.isLt; omega)
  obtain ⟨α₀, hα₀⟩ := (Tα γ₀).exists_isPath fun j pre => card_pos.mp (by
    have := hα γ₀ j pre; omega)
  obtain ⟨r₀, hr₀⟩ := (Tr γ₀ α₀).exists_isPath fun j pre => card_pos.mp (by
    have := hr γ₀ α₀ j pre; omega)
  refine ⟨((h γ₀ hγ₀ α₀ hα₀ r₀ hr₀).2 i).1, fun x => ?_⟩
  have h3 := eq_zero_of_batch hγ (fun γ hγ' => h2 γ hγ' x) i
  have h4 : algebraMap K E (∏ a ∈ Ioo (-(b : ℤ)) b, (w i x - a)) = 0 := by
    rw [← h3, map_prod]
    exact prod_congr rfl fun a _ => by rw [map_sub, map_intCast]
  obtain ⟨a, ha, hx⟩ := prod_eq_zero_iff.mp ((map_eq_zero_iff _ (algebraMap K E).injective).mp h4)
  exact ⟨a, ha, sub_eq_zero.mp hx⟩

end ProtogaLattice.Protocols
