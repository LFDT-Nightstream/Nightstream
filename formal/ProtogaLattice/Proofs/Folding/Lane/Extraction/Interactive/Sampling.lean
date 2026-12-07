import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Binding
import ProtogaLattice.Proofs.Transcript.Encoding.Law

/-!
# Finite bit sampling of public-coin paths and rewind randomness
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame

open RoK Finset Fintype
open scoped BigOperators

def bitIndex (n : ℕ) : (Fin n → Bool) ≃ Fin (2 ^ n) :=
  (Equiv.piCongrRight fun _ => finTwoEquiv.symm).trans finFunctionFinEquiv

def modSample {m : ℕ} (hm : 0 < m) (n : ℕ) (bits : Fin n → Bool) : Fin m :=
  ⟨(bitIndex n bits).val % m, Nat.mod_lt _ hm⟩

theorem modSample_fiber {m : ℕ} (hm : 0 < m) (n : ℕ) (i : Fin m) :
    Nat.card {bits : Fin n → Bool // modSample hm n bits = i} =
      2 ^ n / m + if i.val < 2 ^ n % m then 1 else 0 := by
  rw [Nat.card_congr ((bitIndex n).subtypeEquiv
    (q := fun x : Fin (2 ^ n) => x.val % m = i.val) (fun _ => Fin.ext_iff)),
    ← count_mod_eq hm (2 ^ n) i.isLt, Nat.count_eq_card_filter_range, Nat.card_eq_fintype_card,
    Fintype.card_subtype, ← Nat.Iio_eq_range, ← Fin.map_valEmbedding_univ, filter_map, card_map]
  rfl

def sampleWidth (m slack : ℕ) := (Nat.log 2 m + 1) + slack

theorem modSample_bias {m : ℕ} (hm : 0 < m) (slack : ℕ) (test : Fin m → ℝ)
    (lo : ∀ i, 0 ≤ test i) (hi : ∀ i, test i ≤ 1) :
    let n := sampleWidth m slack
    |(∑ bits : Fin n → Bool, test (modSample hm n bits)) / (2 : ℝ) ^ n -
      (∑ i, test i) / m| ≤ 1 / 2 ^ slack := by
  classical
  intro n
  have weighted : (∑ bits : Fin n → Bool, test (modSample hm n bits)) =
      ∑ i, ((2 ^ n / m : ℕ) + if i.val < 2 ^ n % m then 1 else 0 : ℝ) * test i := by
    rw [← sum_fiberwise univ (modSample hm n) (fun bits => test (modSample hm n bits))]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_congr rfl fun x hx => by rw [(mem_filter.mp hx).2], sum_const, nsmul_eq_mul]
    congr 1
    have fib := modSample_fiber hm n i
    rw [Nat.card_eq_fintype_card, Fintype.card_subtype] at fib
    rw [fib]
    push_cast
    split_ifs <;> simp
  rw [weighted]
  have bound := abs_weighted_mean_sub_le m (2 ^ n) (2 ^ n / m) (2 ^ n % m) hm (by positivity)
    (by rw [Nat.mul_comm, Nat.div_add_mod]) (Nat.mod_lt _ hm).le test lo hi
  rw [Nat.cast_pow, Nat.cast_ofNat] at bound
  apply bound.trans
  have product : m * 2 ^ slack ≤ 2 ^ n := by
    unfold n sampleWidth
    rw [pow_add]
    exact Nat.mul_le_mul_right _ (Nat.lt_pow_succ_log_self (by decide : 1 < 2) m).le
  have remainder : 2 ^ n % m ≤ m := (Nat.mod_lt _ hm).le
  have num : (2 ^ n % m * (m - 2 ^ n % m)) * 2 ^ slack ≤ m * 2 ^ n := by
    rw [Nat.mul_assoc]
    exact Nat.mul_le_mul remainder ((Nat.mul_le_mul_right _ (Nat.sub_le _ _)).trans product)
  rw [div_le_div_iff₀ (by positivity) (by positivity), one_mul]
  exact_mod_cast num

def sampleSet {α : Type} {S : Finset α} (nonempty : S.Nonempty)
    (enumerate : Fin S.card ≃ S) (slack : ℕ)
    (bits : Fin (sampleWidth S.card slack) → Bool) : S :=
  enumerate (modSample (card_pos.mpr nonempty) _ bits)

theorem sampleSet_bias {α : Type} {S : Finset α} (nonempty : S.Nonempty)
    (enumerate : Fin S.card ≃ S) (slack : ℕ) (test : S → ℝ)
    (lo : ∀ a, 0 ≤ test a) (hi : ∀ a, test a ≤ 1) :
    |(𝔼 bits, test (sampleSet nonempty enumerate slack bits)) - (𝔼 a, test a)| ≤ 1 / 2 ^ slack := by
  have h := modSample_bias (card_pos.mpr nonempty) slack (fun i => test (enumerate i))
    (fun i => lo _) (fun i => hi _)
  dsimp only at h
  rw [Equiv.sum_comp enumerate test] at h
  simpa only [Fintype.expect_eq_sum_div_card, Fintype.card_fun, Fintype.card_fin,
    Fintype.card_bool, Nat.cast_pow, Nat.cast_ofNat, Fintype.card_coe, sampleSet] using h

local notation "R" => Math.NegaQ Params.v1Modulus 64
local notation "C" => Params.nega64ChallengeSet.C

abbrev PrivateTape := (Fin (Finset.card C) → R) × (Fin Params.v1BindCap → Path)

noncomputable def privateTapes : Finset PrivateTape :=
  colOrders C ×ˢ piFinset fun _ => paths

theorem privateTapes_nonempty : privateTapes.Nonempty :=
  (colOrders_nonempty _).product paths_nonempty.piFinset_const

def joinTape (path : Path) (privateTape : PrivateTape) : BindTape :=
  (((path.1, path.2.1, path.2.2.1), path.2.2.2, privateTape.1), privateTape.2)

def originalPath (t : BindTape) : Path := (t.1.1.1, t.1.1.2.1, t.1.1.2.2, t.1.2.1)

theorem joinTape_mem (path : Path) (coins : PrivateTape) :
    joinTape path coins ∈ bindTapes ↔ path ∈ paths ∧ coins ∈ privateTapes := by
  simp only [joinTape, bindTapes, gameCoins, paths, Protocols.stepTuples, privateTapes,
    fieldChallenges, mem_product, and_assoc]

def splitTape : bindTapes ≃ (↥paths × ↥privateTapes) where
  toFun t :=
    let p := originalPath t.val
    let coins := (t.val.1.2.2, t.val.2)
    let good := (joinTape_mem p coins).mp (by rw [show joinTape p coins = t.val from rfl]; with_reducible exact t.property)
    by with_reducible exact (⟨p, good.1⟩, ⟨coins, good.2⟩)
  invFun t := by with_reducible exact ⟨joinTape t.1.val t.2.val, (joinTape_mem _ _).mpr ⟨t.1.property, t.2.property⟩⟩
  left_inv _ := rfl
  right_inv _ := rfl

/-- The input path remains the original prover interaction. Only the final-column order and
the retry paths come from the extractor's private bits. An enumeration supplies their decoder. -/
noncomputable def sampleRewind (enumerate : Fin privateTapes.card ≃ privateTapes) (slack : ℕ) (path : ↥paths)
    (bits : Fin (sampleWidth privateTapes.card slack) → Bool) : ↥bindTapes :=
  splitTape.symm (path, sampleSet privateTapes_nonempty enumerate slack bits)

theorem sampleRewind_original (enumerate : Fin privateTapes.card ≃ privateTapes) (slack : ℕ) (path : ↥paths)
    (bits : Fin (sampleWidth privateTapes.card slack) → Bool) :
    originalPath (sampleRewind enumerate slack path bits).val = path.val := rfl

/-- For each original path and each bounded test, fixed-width extractor coins suffice to
approximate the ideal rewind distribution. This bound does not depend on the enumeration. -/
theorem sampleRewind_bias (enumerate : Fin privateTapes.card ≃ privateTapes) (slack : ℕ) (path : ↥paths)
    (test : ↥bindTapes → ℝ) (lo : ∀ t, 0 ≤ test t) (hi : ∀ t, test t ≤ 1) :
    |(𝔼 bits, test (sampleRewind enumerate slack path bits)) -
      (𝔼 coins : ↥privateTapes, test (splitTape.symm (path, coins)))| ≤ 1 / 2 ^ slack := by
  unfold sampleRewind
  with_reducible exact sampleSet_bias privateTapes_nonempty enumerate slack (fun coins => test (splitTape.symm (path, coins))) (fun _ => lo _) (fun _ => hi _)

theorem mean_bias {α : Type} [Fintype α] [Nonempty α] (f g : α → ℝ) (δ : ℝ)
    (bound : ∀ a, |f a - g a| ≤ δ) : |(𝔼 a, f a) - (𝔼 a, g a)| ≤ δ := by
  rw [← Finset.expect_sub_distrib, abs_le]
  exact ⟨le_expect univ_nonempty (fun a _ => (abs_le.mp (bound a)).1),
    expect_le univ_nonempty (fun a _ => (abs_le.mp (bound a)).2)⟩

/-- Two independent finite bit strings sample the original path and the extractor's private
coins. Every bounded test on the full ideal extraction experiment changes by at most the sum
of the two modular-sampling errors. -/
theorem sample_experiment_bias (publicEnum : Fin paths.card ≃ paths)
    (privateEnum : Fin privateTapes.card ≃ privateTapes) (slack : ℕ)
    (test : ↥bindTapes → ℝ) (lo : ∀ t, 0 ≤ test t) (hi : ∀ t, test t ≤ 1) :
    |(𝔼 pub, 𝔼 priv, test (sampleRewind privateEnum slack
        (sampleSet paths_nonempty publicEnum slack pub) priv)) -
      (𝔼 t, test t)| ≤ 2 * (1 / 2 ^ slack) := by
  have : Nonempty ↥privateTapes := privateTapes_nonempty.to_subtype
  let f : ↥paths → ℝ := fun path => 𝔼 coins : ↥privateTapes, test (splitTape.symm (path, coins))
  have per := mean_bias (fun pub => 𝔼 priv, test (sampleRewind privateEnum slack
      (sampleSet paths_nonempty publicEnum slack pub) priv))
    (fun pub => f (sampleSet paths_nonempty publicEnum slack pub)) _
    (fun pub => sampleRewind_bias privateEnum slack _ test lo hi)
  have outer := sampleSet_bias paths_nonempty publicEnum slack f
    (fun p => expect_nonneg (fun _ _ => lo _))
    (fun p => expect_le univ_nonempty (fun _ _ => hi _))
  have joint : (𝔼 t, test t) = 𝔼 p, f p := by
    rw [Fintype.expect_equiv splitTape test (fun t => test (splitTape.symm t))
      (fun t => by rw [Equiv.symm_apply_apply]), ← Finset.univ_product_univ, Finset.expect_product]
  rw [joint, two_mul]
  exact (abs_sub_le _ _ _).trans (add_le_add per outer)

open Classical in
noncomputable def missIndicator (seed : List UInt8) (s : Statement seed) (pr : Strategy) (t : ↥bindTapes) : ℝ :=
  if accepts seed s pr (originalPath t.val) ∧ ¬ bindWin seed s pr t.val then 1 else 0

open Classical in
theorem indicator_mean {α : Type} (S : Finset α) (P : α → Prop) :
    (𝔼 x : ↥S, if P x.val then (1 : ℝ) else 0) = ((S.filter P).card : ℝ) / S.card := by
  rw [Fintype.expect_eq_sum_div_card, Finset.sum_coe_sort S (fun a => if P a then (1 : ℝ) else 0),
    Finset.sum_boole, Fintype.card_coe]

open Classical in
theorem ideal_miss_mean (seed : List UInt8) (s : Statement seed) (pr : Strategy) (cap : s.2.folds < 64) :
    (𝔼 t, missIndicator seed s pr t) = (acceptanceRate seed s pr : ℝ) - (bindWinRate seed s pr : ℝ) := by
  have : Nonempty ↥privateTapes := privateTapes_nonempty.to_subtype
  let a := fun p : Path => if accepts seed s pr p then (1 : ℝ) else 0
  let w := fun t : BindTape => if bindWin seed s pr t then (1 : ℝ) else 0
  have point (t : ↥bindTapes) : missIndicator seed s pr t = a (originalPath t.val) - w t.val := by
    unfold missIndicator a w
    by_cases win : bindWin seed s pr t.val
    · have accepted : accepts seed s pr (originalPath t.val) := ⟨cap, win.1.1⟩
      simp [accepted, win]
    · simp [win]
  simp_rw [point]
  rw [Finset.expect_sub_distrib]
  have original : (𝔼 t : ↥bindTapes, a (originalPath t.val)) = 𝔼 p : ↥paths, a p.val := by
    rw [Fintype.expect_equiv splitTape (fun t => a (originalPath t.val)) (fun p => a p.1.val) (fun _ => rfl),
      ← Finset.univ_product_univ, Finset.expect_product]
    exact Finset.expect_congr rfl fun p _ => Fintype.expect_const (ι := ↥privateTapes) (a p.val)
  rw [original]
  unfold a w
  rw [indicator_mean paths, indicator_mean bindTapes]
  push_cast [acceptanceRate, bindWinRate]
  rfl

/-- With 129 extra bits per sampled index, the accepted original paths without a winning
rewind have probability at most the v1 binding threshold plus 2⁻¹²⁸. The enumeration of the
private tapes covers both the final-column permutation and all capped retry paths. -/
theorem sampled_rewind_misses (publicEnum : Fin paths.card ≃ paths)
    (privateEnum : Fin privateTapes.card ≃ privateTapes)
    (seed : List UInt8) (s : Statement seed) (pr : Strategy) (cap : s.2.folds < 64) :
    (𝔼 pub, 𝔼 priv, missIndicator seed s pr (sampleRewind privateEnum 129
        (sampleSet paths_nonempty publicEnum 129 pub) priv)) ≤ (Params.v1BindThreshold 236 : ℝ) + 1 / 2 ^ 128 := by
  have bias := sample_experiment_bias publicEnum privateEnum 129 (missIndicator seed s pr)
    (fun _ => by unfold missIndicator; split <;> norm_num)
    (fun _ => by unfold missIndicator; split <;> norm_num)
  have h := (capped_recovery seed s pr cap).2.1
  have bounded : (acceptanceRate seed s pr : ℝ) - (bindWinRate seed s pr : ℝ) ≤
      (Params.v1BindThreshold 236 : ℝ) := by exact_mod_cast h
  rw [ideal_miss_mean seed s pr cap] at bias
  have lim := (abs_le.mp bias).2
  rw [show 2 * (1 / 2 ^ 129 : ℝ) = 1 / 2 ^ 128 by norm_num] at lim
  linarith

end ProtogaLattice.Exec.IVC.InteractiveGame
