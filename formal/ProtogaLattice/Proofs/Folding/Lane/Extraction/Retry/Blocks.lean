import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.TapeSize
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.PathIndex
import ProtogaLattice.Proofs.Security.Oracle.PairwiseSearch
import Mathlib.Algebra.Group.Fin.Basic

/-!
# Short private tapes for hitting dense sets of alternative v1 public paths

Every block generates its retry indices with pairwise independence. Independent blocks amplify
the hit probability. The query and machine-time costs of using those indices are separate.
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.RetryBlocks

open Finset Fintype RoK.PairwiseRetry
open scoped BigOperators

abbrev Tape (n : ℕ) := Fin 121 → Seed (Fin n) 122

def choices (n : ℕ) := (n*n^122)^121

def pack (n : ℕ) : Tape n ≃ Fin (choices n) :=
  (Equiv.piCongrRight fun _ : Fin 121 => ((Equiv.refl (Fin n)).prodCongr
    (finFunctionFinEquiv (m := n) (n := 122))).trans finProdFinEquiv).trans finFunctionFinEquiv

theorem paths_upper : paths.card ≤ 2^8448 := by
  have q : Params.v1Modulus^2 ≤ 2^128 := by decide
  have c : 5^64 ≤ 2^192 := by decide
  rw [path_count]
  calc
    _ ≤ (2^128)^60*(2^192)^4 := Nat.mul_le_mul (Nat.pow_le_pow_left q 60) (Nat.pow_le_pow_left c 4)
    _ = 2^8448 := by rw [← pow_mul,← pow_mul,← pow_add]

theorem log_choices (n width : ℕ) (upper : n ≤ 2^width) : Nat.log 2 (choices n) ≤ width*123*121 := by
  have block : n*n^122 ≤ (2^width)^123 := by
    calc
      _ ≤ 2^width*(2^width)^122 := Nat.mul_le_mul upper (Nat.pow_le_pow_left upper 122)
      _ = _ := (pow_succ' (2^width) 122).symm
  have all : choices n ≤ 2^(width*123*121) := by
    simpa only [choices,← pow_mul] using Nat.pow_le_pow_left block 121
  exact (Nat.log_mono_right (b := 2) all).trans_eq (Nat.log_pow (by decide) _)

theorem bits_limit (n : ℕ) (upper : n ≤ 2^8448) : sampleWidth (choices n) 128 < 2^27 := by
  have size := log_choices n 8448 upper
  unfold sampleWidth
  omega

theorem tape_bits : sampleWidth (choices paths.card) 128 < 2^27 := bits_limit _ paths_upper

theorem choices_pos {n : ℕ} (h : 0<n) : 0 < choices n := by unfold choices; positivity

def sample {n : ℕ} (h : 0<n) (bits : Fin (sampleWidth (choices n) 128) → Bool) : Tape n :=
  (pack n).symm (modSample (choices_pos h) _ bits)

theorem ideal_bound {n : ℕ} [NeZero n] (good : Finset (Fin n))
    (large : (1 : ℚ)/2^121 ≤ (good.card : ℚ)/n) :
    (𝔼 t : Tape n, failedBlocks good univ t) ≤ (1 : ℚ)/2^121 := by
  have lower : 2 ≤ (((univ : Finset (Fin 122 → Bool)).card : ℚ)*density good) := by
    simp only [card_univ,Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,Nat.cast_pow,Nat.cast_ofNat,density]
    nlinarith
  simpa only [div_pow,one_pow] using amplified good univ 121 lower

theorem random_bound {n : ℕ} [NeZero n] (good : Finset (Fin n))
    (large : (1 : ℚ)/2^121 ≤ (good.card : ℚ)/n) :
    (𝔼 bits, (failedBlocks good univ (sample (NeZero.pos n) bits) : ℝ)) ≤
      (1 : ℝ)/2^121 + 1/2^128 := by
  let test (i : Fin (choices n)) : ℝ := failedBlocks good univ ((pack n).symm i)
  have bounded (i : Fin (choices n)) : 0 ≤ test i ∧ test i ≤ 1 := by
    unfold test failedBlocks; split <;> norm_num
  have bias := modSample_bias (choices_pos (NeZero.pos n)) 128 test (fun i => (bounded i).1) (fun i => (bounded i).2)
  dsimp only at bias
  have exactMean : (𝔼 i, test i) = 𝔼 t : Tape n, (failedBlocks good univ t : ℝ) := by
    exact Fintype.expect_equiv (pack n).symm _ _ (fun _ => rfl)
  have ideal := ideal_bound good large
  simp only [Fintype.expect_eq_sum_div_card] at ideal exactMean ⊢
  have realIdeal : (∑ t : Tape n, (failedBlocks good univ t : ℝ)) / Fintype.card (Tape n) ≤ (1 : ℝ)/2^121 := by
    have lift := (Rat.cast_le (K := ℝ)).mpr ideal
    simpa only [Rat.cast_div,Rat.cast_sum,Rat.cast_natCast,Rat.cast_one,Rat.cast_pow,Rat.cast_ofNat] using lift
  rw [Fintype.card_fin] at exactMean
  have high := (abs_le.mp bias).2
  simp only [Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,Nat.cast_pow,Nat.cast_ofNat,sample]
  dsimp only [test] at high exactMean
  linarith

local instance : NeZero paths.card := ⟨(card_pos.mpr paths_nonempty).ne'⟩

noncomputable def goodIndices (b : Finset ↥paths) : Finset (Fin paths.card) := b.map PathIndex.unrank.symm.toEmbedding

noncomputable def pathAt (s : Tape paths.card) (e : Fin 121) (i : Fin 122 → Bool) : ↥paths :=
  PathIndex.unrank (draw i (s e))

open Classical in
noncomputable def miss (b : Finset ↥paths) (s : Tape paths.card) : ℚ :=
  if ∀ e i, pathAt s e i ∉ b then 1 else 0

theorem outside {α β : Type*} (e : α ≃ β) (b : Finset α) (i : β) :
    i ∉ b.map e.toEmbedding ↔ e.symm i ∉ b := by
  simp [Finset.mem_map_equiv]

theorem miss_eq (b : Finset ↥paths) (s : Tape paths.card) : miss b s = failedBlocks (goodIndices b) univ s := by
  classical
  unfold miss failedBlocks pathAt goodIndices
  simp only [mem_univ,forall_const,outside,Equiv.symm_symm]

theorem sampled_miss (b : Finset ↥paths) (large : (1 : ℚ)/2^121 ≤ (b.card : ℚ)/paths.card) :
    (𝔼 bits, (miss b (sample (card_pos.mpr paths_nonempty) bits) : ℝ)) ≤ (1 : ℝ)/2^121 + 1/2^128 := by
  simp only [miss_eq]
  exact random_bound (goodIndices b) (by simpa only [goodIndices,card_map] using large)

end ProtogaLattice.Exec.IVC.InteractiveGame.RetryBlocks
