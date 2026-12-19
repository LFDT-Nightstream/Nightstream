import ProtogaLattice.Spec.Compression.Verifier.Game

/-! # Rejection probabilities for lookup and row denominators -/

namespace ProtogaLattice.Compression.Verifier

open Finset Lib
open scoped Classical

variable {F K : Type} (P : Params F K)

def SafeLookup [Field F] (τ : Fin P.lookups → F) : Prop :=
  ∀ c, (P.shape c).lookup = true → ∀ k, ∀ v < 2 * (P.shape c).bound + 1,
    τ k ≠ tableValue (P.shape c).bound v

def RegularKey [Field K] (ch : Challenges P) : Prop :=
  ∀ i < P.rowVars, 1 + ch.omega ^ 2 ^ i ≠ 0

theorem safeLookup_rejection [Field F] [Fintype F] (b : ℕ)
    (bound : ∀ c, (P.shape c).lookup = true → (P.shape c).bound ≤ b) :
    density (univ.filter fun τ => ¬ SafeLookup P τ) ≤
      ((P.lookups * (2*b+1) : ℕ) : ℝ) / Fintype.card F := by
  let hit (p : Fin P.lookups × Fin (2*b+1)) :=
    univ.filter fun τ : Fin P.lookups → F => τ p.1 = tableValue b p.2
  have cover : (univ.filter fun τ => ¬ SafeLookup P τ) ⊆ univ.biUnion hit := by
    intro τ member
    have bad := (mem_filter.mp member).2
    unfold SafeLookup at bad
    push Not at bad
    obtain ⟨c, hc, k, v, hv, same⟩ := bad
    have hb := bound c hc
    let w : Fin (2*b+1) := ⟨v + (b - (P.shape c).bound), by omega⟩
    refine mem_biUnion.mpr ⟨(k,w), mem_univ _, mem_filter.mpr ⟨mem_univ _, ?_⟩⟩
    change τ k = tableValue b w.val
    rw [same]
    simp only [w, tableValue, Nat.cast_add, Nat.cast_sub hb]
    ring
  have each (p : Fin P.lookups × Fin (2*b+1)) : density (hit p) ≤ 1 / Fintype.card F := by
    have linear := density_linear_le P.lookups (fun j => if j = p.1 then (1:F) else 0)
      (tableValue b p.2) ⟨p.1, by simp⟩
    simpa [hit] using linear
  refine (density_mono cover).trans ((density_biUnion_le _ _).trans ?_)
  refine (sum_le_sum fun p _ => each p).trans_eq ?_
  rw [sum_const, card_univ, Fintype.card_prod, Fintype.card_fin, Fintype.card_fin,
    nsmul_eq_mul, ← mul_div_assoc, mul_one]

theorem regularKey_rejection [Field K] [Fintype K] :
    density (univ.filter fun ch => ¬ RegularKey P ch) ≤
      ((2 ^ P.rowVars : ℕ) : ℝ) / Fintype.card K := by
  let roots (i : ℕ) := univ.filter fun ω : K => ω ^ 2 ^ i = -1
  let bad := (range P.rowVars).biUnion roots
  have size : bad.card ≤ 2 ^ P.rowVars := by
    refine card_biUnion_le.trans ((sum_le_sum fun i _ => twoPow_roots_card_le i).trans ?_)
    suffices ∀ n : ℕ, (∑ i ∈ range n, 2 ^ i) + 1 = (2:ℕ)^n from
      Nat.le_of_lt (this P.rowVars).le
    intro n
    induction n with
    | zero => simp
    | succ n ih => rw [sum_range_succ, pow_succ]; omega
  have cover : (univ.filter fun ch => ¬ RegularKey P ch) ⊆
      (univ ×ˢ (bad ×ˢ univ)) ×ˢ univ := by
    intro ch member
    have fail := (mem_filter.mp member).2
    unfold RegularKey at fail
    push Not at fail
    obtain ⟨i, hi, zero⟩ := fail
    simp only [mem_product, mem_univ, true_and, and_true]
    exact mem_biUnion.mpr ⟨i, mem_range.mpr hi,
      mem_filter.mpr ⟨mem_univ _, eq_neg_of_add_eq_zero_right zero⟩⟩
  refine (density_mono cover).trans ?_
  rw [density_product, density_product, density_product, density_univ_one, density_univ_one,
    density_univ_one, mul_one, mul_one, one_mul]
  exact div_le_div_of_nonneg_right (Nat.cast_le.mpr size) (by positivity)

end ProtogaLattice.Compression.Verifier
