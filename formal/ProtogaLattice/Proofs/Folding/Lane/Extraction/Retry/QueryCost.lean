import ProtogaLattice.Proofs.Folding.Lane.Extraction.Retry.Blocks
import ProtogaLattice.Proofs.Security.Oracle.PairwiseQueryCost

/-!
# Expected query count for one v1 retry block on sampled private bits
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.RetryBlocks

open Finset Fintype RoK.PairwiseRetry
open scoped BigOperators

set_option maxRecDepth 6000

attribute [local irreducible] paths PathIndex.unrank

local instance : NeZero paths.card := ⟨(card_pos.mpr paths_nonempty).ne'⟩

open Classical in
noncomputable def pathQueries (b : Finset ↥paths) (t : Tape paths.card) (e : Fin 121) : ℕ :=
  RoK.searchCost (· ∈ b) fun j => pathAt t e ((bitIndex 122).symm j)

theorem pathQueries_eq (b : Finset ↥paths) (t : Tape paths.card) (e : Fin 121) :
    pathQueries b t e = blockSearchCost (goodIndices b) (bitIndex 122).symm (t e) := by
  classical
  simpa only [pathQueries, pathAt, goodIndices, Equiv.symm_symm] using
    blockSearchCost_map b PathIndex.unrank.symm (bitIndex 122).symm (t e)

theorem mean_block {n : ℕ} [NeZero n] (e : Fin 121) (f : Seed (Fin n) 122 → ℝ) :
    (𝔼 t : Tape n, f (t e)) = 𝔼 s, f s := by
  let split := (Equiv.piCongrLeft' (fun _ => Seed (Fin n) 122) (finSuccEquiv' e)).trans Equiv.piOptionEquivProd
  have equal := Fintype.expect_equiv split (fun t => f (t e)) (fun p => f p.1) (fun t => by
    simp [split, finSuccEquiv'_symm_none])
  rw [equal, ← univ_product_univ, expect_product]
  simp

theorem ideal_index_cost {n : ℕ} [NeZero n] (b : Finset (Fin n)) (e : Fin 121) :
    ((b.card : ℝ) / n) * (𝔼 t : Tape n, (blockSearchCost b (bitIndex 122).symm (t e) : ℝ)) ≤
      (b.card : ℝ) / n + 122 := by
  rw [mean_block e (fun s => (blockSearchCost b (bitIndex 122).symm s : ℝ))]
  have bound := mean_search_cost b (bitIndex 122).symm
  have lift := (Rat.cast_le (K := ℝ)).mpr bound
  norm_num only [density, Fintype.card_fin, Rat.cast_add, Rat.cast_mul, Rat.cast_div,
    Rat.cast_natCast, Rat.cast_ofNat, Fintype.expect_eq_sum_div_card, Rat.cast_sum] at lift ⊢
  exact lift

theorem ideal_query_cost (b : Finset ↥paths) (e : Fin 121) :
    ((b.card : ℝ) / paths.card) * (𝔼 t : Tape paths.card, (pathQueries b t e : ℝ)) ≤
      (b.card : ℝ) / paths.card + 122 := by
  simpa only [goodIndices, card_map, pathQueries_eq] using ideal_index_cost (goodIndices b) e

theorem sampled_index_cost {n : ℕ} [NeZero n] (b : Finset (Fin n)) (e : Fin 121) :
    let d := (b.card : ℝ) / n
    d * (𝔼 bits, (blockSearchCost b (bitIndex 122).symm (sample (NeZero.pos n) bits e) : ℝ)) ≤
      d + 122 + d / 2^6 := by
  intro d
  let cap : ℝ := 2^122
  let cost (t : Tape n) := (blockSearchCost b (bitIndex 122).symm (t e) : ℝ)
  let test (i : Fin (choices n)) := cost ((pack n).symm i) / cap
  have cap_pos : 0 < cap := by positivity
  have low (i : Fin (choices n)) : 0 ≤ test i := by unfold test cost; positivity
  have high (i : Fin (choices n)) : test i ≤ 1 := by
    apply (div_le_one cap_pos).mpr
    have limit := blockSearchCost_le_cap b (bitIndex 122).symm (((pack n).symm i) e)
    simpa only [cost, cap, Nat.cast_pow, Nat.cast_ofNat] using (Nat.cast_le (α := ℝ)).mpr limit
  have bias := modSample_bias (choices_pos (NeZero.pos n)) 128 test low high
  have ideal : (𝔼 i, test i) = (𝔼 t, cost t) / cap :=
    (Fintype.expect_equiv (pack n).symm _ _ (fun _ => rfl)).trans (expect_div _ _ _).symm
  have sampled : (𝔼 bits, test (modSample (choices_pos (NeZero.pos n)) _ bits)) =
      (𝔼 bits, cost (sample (NeZero.pos n) bits)) / cap := (expect_div _ _ _).symm
  have error : (𝔼 bits, cost (sample (NeZero.pos n) bits)) / cap -
      (𝔼 t, cost t) / cap ≤ 1 / 2^128 := by
    rw [← ideal, ← sampled]
    simpa only [Fintype.expect_eq_sum_div_card, Fintype.card_fun, Fintype.card_bool,
      Fintype.card_fin, Nat.cast_pow, Nat.cast_ofNat] using (abs_le.mp bias).2
  rw [← sub_div, div_le_iff₀ cap_pos] at error
  have d_nonneg : 0 ≤ d := by unfold d; positivity
  have extra : 1 / (2 : ℝ)^128 * cap = 1 / 2^6 := by norm_num [cap]
  rw [extra] at error
  have scaled := mul_le_mul_of_nonneg_left error d_nonneg
  change d * (𝔼 bits, cost (sample (NeZero.pos n) bits)) ≤ d + 122 + d / 2^6
  have bound : d * (𝔼 t, cost t) ≤ d + 122 := ideal_index_cost b e
  linarith only [scaled, bound]

theorem sampled_query_cost (b : Finset ↥paths) (e : Fin 121) :
    let d := (b.card : ℝ) / paths.card
    d * (𝔼 bits, (pathQueries b (sample (card_pos.mpr paths_nonempty) bits) e : ℝ)) ≤
      d + 122 + d / 2^6 := by
  simpa only [goodIndices, card_map, pathQueries_eq] using sampled_index_cost (goodIndices b) e

end ProtogaLattice.Exec.IVC.InteractiveGame.RetryBlocks
