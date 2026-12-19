import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.CheckpointBudget

/-! # Uniform challenge coordinates for one v1 checkpoint -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.ChallengeWords

open Math Finset Fintype
open scoped Classical BigOperators

local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "C" => Params.nega64ChallengeSet.C
attribute [local irreducible] fieldChallenges Params.nega64ChallengeSet

noncomputable section

abbrev Vectors (k : ℕ) := ↥(piFinset fun _ : Fin k => fieldChallenges)

abbrev Word := Vectors 25 × Vectors 6 × Vectors 3 × ↥fieldChallenges × ↥C

def high (w : Word) : Fin 25 → E := w.1.val
def low (w : Word) : Fin 6 → E := w.2.1.val
def mix (w : Word) : Fin 3 → E := w.2.2.1.val
def scalar (w : Word) : E := w.2.2.2.1.val
def ringValue (w : Word) : NegaQ Q 64 := w.2.2.2.2.val

private theorem field_pos : 0 < fieldChallenges.card := by
  rw [card_fieldChallenges]
  decide

local instance (k : ℕ) : Nonempty (Vectors k) := by
  apply Fintype.card_pos_iff.mp
  rw [Fintype.card_coe, card_piFinset_const]
  exact pow_pos field_pos _

local instance : Nonempty ↥fieldChallenges :=
  Fintype.card_pos_iff.mp (by rw [Fintype.card_coe]; exact field_pos)

local instance : Nonempty ↥C :=
  Fintype.card_pos_iff.mp (by
    rw [Fintype.card_coe, Params.nega64ChallengeSet_C, Params.card_nega64Challenges]
    decide)

instance : Nonempty Word := inferInstanceAs
  (Nonempty (Vectors 25 × Vectors 6 × Vectors 3 × ↥fieldChallenges × ↥C))

private theorem count_le {α : Type} [DecidableEq α] (domain set : Finset α) (n : ℕ)
    (small : set.card ≤ n) :
    (𝔼 x : ↥domain, if x.val ∈ set then (1:ℝ) else 0) ≤ (n:ℝ) / domain.card := by
  rw [Fintype.expect_eq_sum_div_card, Fintype.card_coe, ← sum_filter, sum_const,
    nsmul_eq_mul, mul_one]
  apply div_le_div_of_nonneg_right _ (by positivity)
  apply Nat.cast_le.mpr
  exact le_trans (card_le_card_of_injOn Subtype.val (fun _ h => (mem_filter.mp h).2)
    Subtype.val_injective.injOn) small

private theorem vector_le (k : ℕ) (hk : 0 < k) (set : Finset (Fin k → E)) (n : ℕ)
    (small : set.card ≤ n * fieldChallenges.card^(k-1)) :
    (𝔼 x : Vectors k, if x.val ∈ set then (1:ℝ) else 0) ≤ (n:ℝ) / (Q:ℝ)^2 := by
  refine (count_le (piFinset fun _ : Fin k => fieldChallenges) set _ small).trans_eq ?_
  rw [card_piFinset_const, show fieldChallenges.card^k = fieldChallenges.card^(k-1) * fieldChallenges.card by
    rw [← pow_succ, Nat.sub_add_cancel hk], mul_comm _ fieldChallenges.card, Nat.cast_mul,
    Nat.cast_mul, mul_div_mul_right _ _ (by exact_mod_cast (pow_pos field_pos (k-1)).ne'),
    card_fieldChallenges, Nat.cast_pow]

theorem high_le (set : Finset (Fin 25 → E)) (n : ℕ)
    (small : set.card ≤ n * fieldChallenges.card^(25-1)) :
    (𝔼 w : Word, if high w ∈ set then (1:ℝ) else 0) ≤ (n:ℝ) / (Q:ℝ)^2 := by
  have marginal (f : (Fin 25 → E) → ℝ) :
      (𝔼 w : Word, f (high w)) = 𝔼 x : Vectors 25, f x.val := by
    simp only [Word, high, ← univ_product_univ, expect_product, Fintype.expect_const]
  rw [marginal (fun x => if x ∈ set then 1 else 0)]
  exact vector_le 25 (by decide) set n small

theorem low_le (set : Finset (Fin 6 → E)) (n : ℕ)
    (small : set.card ≤ n * fieldChallenges.card^(6-1)) :
    (𝔼 w : Word, if low w ∈ set then (1:ℝ) else 0) ≤ (n:ℝ) / (Q:ℝ)^2 := by
  have marginal (f : (Fin 6 → E) → ℝ) :
      (𝔼 w : Word, f (low w)) = 𝔼 x : Vectors 6, f x.val := by
    simp only [Word, low, ← univ_product_univ, expect_product, Fintype.expect_const]
  rw [marginal (fun x => if x ∈ set then 1 else 0)]
  exact vector_le 6 (by decide) set n small

theorem mix_le (set : Finset (Fin 3 → E)) (n : ℕ)
    (small : set.card ≤ n * fieldChallenges.card^(3-1)) :
    (𝔼 w : Word, if mix w ∈ set then (1:ℝ) else 0) ≤ (n:ℝ) / (Q:ℝ)^2 := by
  have marginal (f : (Fin 3 → E) → ℝ) :
      (𝔼 w : Word, f (mix w)) = 𝔼 x : Vectors 3, f x.val := by
    simp only [Word, mix, ← univ_product_univ, expect_product, Fintype.expect_const]
  rw [marginal (fun x => if x ∈ set then 1 else 0)]
  exact vector_le 3 (by decide) set n small

theorem scalar_le (set : Finset E) (n : ℕ) (small : set.card ≤ n) :
    (𝔼 w : Word, if scalar w ∈ set then (1:ℝ) else 0) ≤ (n:ℝ) / (Q:ℝ)^2 := by
  have marginal (f : E → ℝ) :
      (𝔼 w : Word, f (scalar w)) = 𝔼 x : ↥fieldChallenges, f x.val := by
    simp only [Word, scalar, ← univ_product_univ, expect_product, Fintype.expect_const]
  rw [marginal (fun x => if x ∈ set then 1 else 0)]
  simpa only [card_fieldChallenges, Nat.cast_pow] using count_le fieldChallenges set n small

theorem ringValue_le (set : Finset (NegaQ Q 64)) (n : ℕ) (small : set.card ≤ n) :
    (𝔼 w : Word, if ringValue w ∈ set then (1:ℝ) else 0) ≤ (n:ℝ) / (5:ℝ)^64 := by
  have marginal (f : NegaQ Q 64 → ℝ) :
      (𝔼 w : Word, f (ringValue w)) = 𝔼 x : ↥C, f x.val := by
    simp only [Word, ringValue, ← univ_product_univ, expect_product, Fintype.expect_const]
  rw [marginal (fun x => if x ∈ set then 1 else 0)]
  have bound := count_le C set n small
  rw [show #C = 5^64 by rw [Params.nega64ChallengeSet_C, Params.card_nega64Challenges],
    Nat.cast_pow, Nat.cast_ofNat] at bound
  exact bound

end

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.ChallengeWords
