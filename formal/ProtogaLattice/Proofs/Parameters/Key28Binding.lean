import ProtogaLattice.Implementation.Folding.Stack.Nega
import ProtogaLattice.Proofs.Folding.Lane.Bind
import ProtogaLattice.Proofs.Parameters.Adps16Gate
import ProtogaLattice.Proofs.Transcript.BoundedNonce
import ProtogaLattice.Spec.Parameters.Binding

/-! # Binding-route knowledge for the key28 lane fold -/

namespace ProtogaLattice.Params.Key28Binding

open Finset Fintype Math Relations RoK Protocols Exec
open scoped Matrix

universe v

def cap : ℕ := 3 * 2 ^ 120 + 1

def threshold : ℚ := 3 / cap

theorem bounds :
    threshold < 1 / 2 ^ 120 ∧ threshold * cap = 3 ∧
    6 * 128 * 24576 * 4096 < adps16Ceiling := by
  norm_num [threshold, cap, adps16Ceiling]

theorem digit_bound {q N : ℕ} [Fact (1 < q)] [NeZero N] (d : Fin N → Fin 5) :
    (negaNorm q N).opNorm (challengeOfDigits d) ≤ N * 2 :=
  negaOpNorm_le_of_mem (challengeOfDigits_mem d)

open Classical in
/-- The Q15 grid at spectral threshold 27, with the box bound for the coefficient norm. -/
noncomputable def q15 : ChallengeSet (negaNorm v1Modulus 64) where
  C := (boxQ15ChallengeSet 27 (by decide)).C
  T := 128
  opNorm_le := by
    intro c hc
    change c ∈ (boxQ15Accept 27).image (challengeOfDigits (q := v1Modulus)) at hc
    obtain ⟨d, _, rfl⟩ := mem_image.mp hc
    exact digit_bound (q := v1Modulus) d
  isUnit_sub := (boxQ15ChallengeSet 27 (by decide)).isUnit_sub

theorem q15_card : 35 * 5 ^ 64 / 100 ≤ #q15.C := by
  change _ ≤ #(boxQ15ChallengeSet 27 (by decide)).C
  rw [boxQ15ChallengeSet_card]
  have h : ((35 * 5 ^ 64 / 100 : ℕ) : ℝ) ≤ (boxQ15Accept 27).card :=
    le_trans (by norm_num) boxQ15Accept_27_card_ge
  exact_mod_cast h

theorem error_lt {c s u : ℕ} (hc : 35 * 5 ^ 64 / 100 ≤ c) (hs : s = v1Modulus ^ 2)
    (hu : u ≤ 255) : (3 : ℚ) / c + (u : ℚ) / s < threshold := by
  subst s
  have h : ((35 * 5 ^ 64 / 100 : ℕ) : ℚ) ≤ c := by exact_mod_cast hc
  refine lt_of_le_of_lt (add_le_add
    (div_le_div_of_nonneg_left (by norm_num) (by norm_num) h)
    (div_le_div_of_nonneg_right (show (u : ℚ) ≤ 255 by exact_mod_cast hu) (by positivity))) ?_
  norm_num [v1Modulus, threshold, cap]

theorem success {ε e d : ℚ} (hd : 3 * d ≤ e) (he : e < threshold)
    (he0 : 0 ≤ e) (hε : threshold ≤ ε) (h1 : ε ≤ 1) :
    ε - threshold ≤ (ε - d) * (1 - (1 - (ε - e)) ^ cap) := by
  have hΔ : 0 ≤ ε - e := by linarith
  have hpow := one_sub_pow_mul_le hΔ (by linarith) cap
  have hpos : 0 ≤ (1 - (ε - e)) ^ cap := pow_nonneg (by linarith) _
  have hM : 1 ≤ (threshold - d) * cap := by
    have := mul_le_mul_of_nonneg_right (show 3 * d ≤ threshold by linarith)
      (Nat.cast_nonneg cap : (0 : ℚ) ≤ _)
    linarith [bounds.2.1]
  have h : ε - d ≤ (threshold - d) * (1 + cap * (ε - e)) := by
    linarith [mul_le_mul_of_nonneg_right hM hΔ]
  linarith [mul_le_mul_of_nonneg_right h hpos,
    mul_le_mul_of_nonneg_left hpow (show 0 ≤ threshold - d by linarith)]

/-- The truncated geometric sum of query counts with a misses and b hits out of s choices. -/
theorem geometric (a b s : ℕ) (hs : 0 < s) (hab : a + b = s) (n : ℕ) :
    (2 * s + n * b) * (∑ i ∈ range (n + 1), a ^ i * s ^ (n + 1 - i)) ≤
      2 * (n + 1) * s * s ^ (n + 1) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ']
    simp only [Nat.add_sub_add_right, pow_zero, one_mul, Nat.sub_zero, pow_succ a, ← sum_mul,
      mul_right_comm (a ^ _) a]
    apply Nat.le_of_mul_le_mul_left _ (show 0 < 2 * s + n * b by positivity)
    generalize ∑ i ∈ range (n + 1), a ^ i * s ^ (n + 1 - i) = z at *
    rw [pow_succ s (n + 1)]
    generalize s ^ (n + 1) = p at *
    calc
      _ = (2 * s + (n + 1) * b) * (a * ((2 * s + n * b) * z) + (2 * s + n * b) * p * s) := by ring
      _ ≤ (2 * s + (n + 1) * b) * (a * (2 * (n + 1) * s * p) + (2 * s + n * b) * p * s) := by
        gcongr
      _ ≤ _ := by
        rw [← hab]
        refine (Nat.le_add_right _ ((n + 1) * (n + 2) * b ^ 2 * p * (a + b))).trans ?_
        exact le_of_eq (by ring)

open Classical in
theorem search_cost {α : Type*} (B : α → Prop) [DecidablePred B] (X : Finset α) {acc bc M : ℕ}
    (hX : 0 < #X) (hM : 3 ≤ M) (hbc : bc * M ≤ 3 * #X)
    (hb : acc - bc ≤ #{x ∈ X | B x}) :
    acc * (∑ xs ∈ piFinset (fun _ : Fin M => X), searchCost B xs) ≤ 3 * #X * #X ^ M := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (show M ≠ 0 by omega)
  let b := #{x ∈ X | B x}
  let a := #{x ∈ X | ¬ B x}
  have hab : a + b = #X := (add_comm _ _).trans (card_filter_add_card_filter_not _)
  have hsum : ∑ xs ∈ piFinset (fun _ : Fin (n + 1) => X), searchCost B xs =
      ∑ i ∈ range (n + 1), a ^ i * #X ^ (n + 1 - i) := by
    rw [← Fin.sum_univ_eq_sum_range]
    simp only [searchCost, card_filter]
    rw [sum_comm]
    exact sum_congr rfl fun i _ => by
      simpa only [a, card_filter] using card_miss_before B X i
  rw [hsum]
  have ha : acc ≤ bc + b := by unfold b; omega
  have hc : 2 * (n + 1) * acc ≤ 3 * (2 * #X + n * b) := by
    have hn : 2 * (n + 1) ≤ 3 * n := by omega
    linarith only [Nat.mul_le_mul_left (2 * (n + 1)) ha, Nat.mul_le_mul_right b hn, hbc]
  apply Nat.le_of_mul_le_mul_left _ (show 0 < 2 * (n + 1) by positivity)
  rw [← mul_assoc]
  exact (Nat.mul_le_mul_right _ hc).trans (by
    rw [mul_assoc 3]
    exact (Nat.mul_le_mul_left 3 (geometric a b #X hX hab n)).trans_eq (by rw [Nat.succ_eq_add_one]; ring))

open Classical in
theorem calls_le {α β : Type*} (W Good : α → Prop) [DecidablePred W] [DecidablePred Good]
    (cost : α → ℕ) (Bad : α → β → Prop) [∀ ω, DecidablePred (Bad ω)]
    (coins : Finset α) (X : Finset β) {acc bc K M : ℕ}
    (hX : 0 < #X) (hM : 3 ≤ M) (hbc : bc * M ≤ 3 * #X) (ha : 0 < acc)
    (hcoins : #coins = #X * K) (hw : #{ω ∈ coins | W ω} ≤ acc * K)
    (hc : ∑ ω ∈ coins, cost ω ≤ 2 * #coins)
    (hb : ∀ ω ∈ coins, W ω → ¬ Good ω → acc - bc ≤ #{x ∈ X | Bad ω x}) :
    let Ω := coins ×ˢ piFinset fun _ : Fin M => X
    ((∑ ω ∈ Ω, extractCost W cost Good Bad ω : ℕ) : ℚ) / #Ω ≤ 5 := by
  intro Ω
  let Y := piFinset fun _ : Fin M => X
  have hy : #Y = #X ^ M := by rw [card_piFinset, prod_const, card_univ, Fintype.card_fin]
  have hsearch : acc * (∑ ω ∈ coins, ∑ xs ∈ Y,
      if W ω ∧ ¬ Good ω then searchCost (Bad ω) xs else 0) ≤
      acc * (3 * #coins * #Y) := by
    rw [mul_sum]
    calc
      _ ≤ ∑ ω ∈ coins, if W ω then 3 * #X * #X ^ M else 0 := by
        refine sum_le_sum fun ω hω => ?_
        by_cases h : W ω ∧ ¬ Good ω
        · simp only [ite_eq_left h, ite_eq_left h.1]
          exact search_cost _ X hX hM hbc (hb ω hω h.1 h.2)
        · simp only [ite_eq_right h, sum_const_zero, mul_zero, Nat.zero_le]
      _ ≤ _ := by
        rw [← sum_filter, sum_const, smul_eq_mul, hcoins, hy]
        exact (Nat.mul_le_mul_right _ hw).trans_eq (by ring)
  have total : ∑ ω ∈ Ω, extractCost W cost Good Bad ω ≤ 5 * #Ω := by
    rw [sum_product, card_product]
    simp only [extractCost, sum_add_distrib, sum_const, smul_eq_mul, ← mul_sum]
    have hs := Nat.le_of_mul_le_mul_left hsearch ha
    change #Y * _ + _ ≤ 5 * (#coins * #Y)
    linarith only [hs, Nat.mul_le_mul_left (#Y) hc]
  by_cases h : #Ω = 0
  · rw [h, Nat.cast_zero, div_zero]; norm_num
  rw [div_le_iff₀ (by positivity : (0 : ℚ) < #Ω)]
  exact_mod_cast total

open Classical in
/-- On uniform coins every win yields valid radix-7 openings or a short MSIS solution on A.
The expected calls are bounded for all provers and success loses at most the threshold. -/
def Knowledge {q : ℕ} [Fact q.Prime] {E : Type v} [Field E] [Algebra (ZMod q) E]
    (S : Finset E) (Ch : ChallengeSet (negaNorm q 64)) {ℓ₁ ℓz s : ℕ} (ℓ₂ : ℕ)
    (cs : FieldCCS (ZMod q) (6 + ℓ₁) ℓz s) : Prop :=
  ∀ (bE : Module.Basis (Fin 2) (ZMod q) E) (n' κ γ : ℕ)
    (idx : (Fin 6 → Bool) ≃ Fin 64) (pos : (Fin ℓ₁ → Bool) ≃ Fin n') (lay : Layout q ℓz n' 64)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (A : Matrix (Fin κ) (Fin n') (NegaQ q 64))
    (inst : StackAccInst (NegaQ q 64) E κ (6 + ℓ₁) s 64 2 1) (cm1 : Fin κ → NegaQ q 64)
    (pr : StackStepProver (NegaQ q 64) E 6 (6 + ℓ₁) ℓ₂ (s + 2) 2 n' 1),
    let G := stackPaths S 6 (6 + ℓ₁) ℓ₂ ×ˢ Ch.C
    let Acc := LaneStepAccepts (negaCoeffRep q 64) (negaCtTwist E 64) idx bE (negaRingTwist q 64)
      pos lay bits (negaNorm q 64) A 4 γ cs P x inst cm1 pr
    let H : (StackPath E 6 (6 + ℓ₁) ℓ₂ × NegaQ q 64) × NegaQ q 64 × NegaQ q 64 → NegaQ q 64 →
        Prop := fun τ c => Acc (τ.1, τ.2.1, τ.2.2, c)
    let Ω₁ := gameCoins (G ×ˢ Ch.C ×ˢ Ch.C) Ch.C
    let X := stepTuples G Ch.C
    let Good : ((StackPath E 6 (6 + ℓ₁) ℓ₂ × NegaQ q 64) × NegaQ q 64 × NegaQ q 64) ×
        NegaQ q 64 × (Fin #Ch.C → NegaQ q 64) → Prop := fun ω₁ =>
      LaneBindValid (negaCoeffRep q 64) bE (negaRingTwist q 64) pos lay (negaNorm q 64) A cs P x
        4 γ Ch.T inst cm1 (bindExtract pr ω₁.1.1 ω₁.1.2.1 ω₁.1.2.2 ω₁.2.1 (gameSecond H ω₁))
    let Bad : ((StackPath E 6 (6 + ℓ₁) ℓ₂ × NegaQ q 64) × NegaQ q 64 × NegaQ q 64) ×
        NegaQ q 64 × (Fin #Ch.C → NegaQ q 64) →
        (StackPath E 6 (6 + ℓ₁) ℓ₂ × NegaQ q 64) × NegaQ q 64 × NegaQ q 64 × NegaQ q 64 → Prop :=
      fun ω₁ y => Acc y ∧ bindCollision pr ω₁.1.1 ω₁.1.2.1 ω₁.1.2.2 ω₁.2.1 (gameSecond H ω₁) y ≠ 0
    let Ω := Ω₁ ×ˢ piFinset fun _ : Fin cap => X
    let ε : ℚ := (#{y ∈ X | Acc y} : ℚ) / #X
    let calls : ℚ :=
      ((∑ ω ∈ Ω, extractCost (GameWins H) (gameCost H) Good Bad ω : ℕ) : ℚ) / #Ω
    (∀ ω ∈ Ω, ExtractWins (GameWins H) Good Bad ω →
      Good ω.1 ∨ ∃ i, IsMSISSolution (negaNorm q 64) A (6 * Ch.T * γ)
        (bindCollision pr ω.1.1.1 ω.1.1.2.1 ω.1.1.2.2 ω.1.2.1 (gameSecond H ω.1) (ω.2 i))) ∧
      calls ≤ 2 + threshold * cap ∧
      (threshold ≤ ε →
        ε - threshold ≤
            (#{ω ∈ Ω | ExtractWins (GameWins H) Good Bad ω} : ℚ) / #Ω ∧
          calls ≤ 5)

set_option maxHeartbeats 1000000 in
open Classical in
theorem knowledge {q : ℕ} [Fact q.Prime] {E : Type v} [Field E] [Algebra (ZMod q) E]
    (S : Finset E) (Ch : ChallengeSet (negaNorm q 64)) {ℓ₁ ℓz s : ℕ} (ℓ₂ : ℕ)
    (cs : FieldCCS (ZMod q) (6 + ℓ₁) ℓz s)
    (hS : #S = v1Modulus ^ 2) (hC : 35 * 5 ^ 64 / 100 ≤ #Ch.C)
    (hU : laneUnits 6 ℓ₁ 4 cs.degree + ℓ₂ ≤ 255) :
    Knowledge S Ch ℓ₂ cs := by
  intro bE n' κ γ idx pos lay bits P x A inst cm1 pr G Acc H Ω₁ X Good Bad Ω ε calls
  let e : ℚ := 3 / #Ch.C + ((laneUnits 6 ℓ₁ 4 cs.degree + ℓ₂ : ℕ) : ℚ) / #S
  have he : e < threshold := error_lt hC hS hU
  obtain ⟨hout, hany, hfrac⟩ := lane_bind_extractor (negaCoeffRep q 64) (negaCtTwist E 64) idx bE
    (negaRingTwist q 64) pos lay bits negaNorm_norm_le_iff (b := 4) (by decide) le_rfl
    (by decide) Ch S A cs P x inst cm1 pr γ cap
  have hlarge : threshold ≤ ε →
      ε - threshold ≤ (#{ω ∈ Ω | ExtractWins (GameWins H) Good Bad ω} : ℚ) / #Ω ∧
        calls ≤ 5 := by
    intro hε
    have hgt : e < ε := he.trans_le hε
    refine ⟨?_, ?_⟩
    · have hε1 : ε ≤ 1 := div_le_one_of_le₀ (by exact_mod_cast card_filter_le _ _) (Nat.cast_nonneg _)
      have hd : (3 : ℚ) * (1 / #Ch.C) ≤ e := by
        rw [mul_one_div]
        exact le_add_of_nonneg_right (by positivity)
      exact (success hd he (by unfold e; positivity) hε hε1).trans (hfrac hgt).1
    let bc := bindCount 1 2 1
      ((laneUnits 6 ℓ₁ 4 cs.degree + ℓ₂) * #S ^ (2 * (6 + ℓ₁) + 6 + ℓ₂) * #Ch.C) #G #Ch.C
    let acc := #{y ∈ X | Acc y}
    have hS0 : 0 < #S := by rw [hS]; norm_num [v1Modulus]
    have hC0 : 0 < #Ch.C := lt_of_lt_of_le (by decide) hC
    have hG0 : 0 < #G := by rw [card_product, card_stackPaths]; positivity
    have hX : 0 < #X := by rw [card_stepTuples]; positivity
    have hXq : (0 : ℚ) < #X := by exact_mod_cast hX
    have hbc : (bc : ℚ) / #X = e := by
      unfold bc X
      rw [card_stepTuples, Nat.cast_mul, Nat.cast_pow, bindCount_div hG0 hC0]
      unfold G
      rw [lane_bindError_eq (by decide : 1 ≤ 2) S hS0 hC0]
      rfl
    have hacc : bc < acc := by
      have h : (bc : ℚ) / #X < (acc : ℚ) / #X := hbc.trans_lt hgt
      exact_mod_cast (div_lt_div_iff_of_pos_right hXq).mp h
    have hbudget : bc * cap ≤ 3 * #X := by
      have h := hbc.trans_lt he
      rw [threshold, div_lt_div_iff₀ hXq (by norm_num [cap])] at h
      exact_mod_cast h.le
    have haff : ∀ y, Acc y → IsAffOpening (negaNorm q 64) A γ
        (Fin.cons inst.cm fun _ => cm1 : Fin (1 + 1) → Fin κ → NegaQ q 64) (fun _ => y.2.2.2)
        (stepOut1 pr y) := fun y hy => hy.isAffOpening
    have hpairs : #G * #Ch.C ^ 2 ≤ bc := by
      unfold bc bindCount
      rw [one_mul]
      exact Nat.le_add_right _ _
    have hext := (aff_bind_extract Ch pr haff
      (fun o ho0 ho1 hinv => lane_step_bind_count (negaCoeffRep q 64) (negaCtTwist E 64) idx bE
        (negaRingTwist q 64) pos lay bits negaNorm_norm_le_iff (b := 4) (by decide) le_rfl
        (by decide) Ch S A cs P x inst cm1 pr ho0 ho1 hinv) hpairs hacc).2
    unfold calls Ω
    refine calls_le (M := cap) (acc := acc) (bc := bc) (K := #(colOrders Ch.C))
      (GameWins (C := Ch.C) H) Good (gameCost (C := Ch.C) H) Bad Ω₁ X
      hX (by norm_num [cap]) hbudget (Nat.zero_lt_of_lt hacc) ?_ ?_ (sum_gameCost_le H _ _) ?_
    · rw [card_gameCoins, card_product, card_product Ch.C Ch.C, card_stepTuples]
      ring
    · exact (card_gameWins_le H _ _).trans_eq
        (congrArg (· * #(colOrders Ch.C)) (card_ones_eq (G := G) (C := Ch.C) Acc))
    · intro ω hω hw hg
      obtain ⟨hc, hne, hsecond⟩ := gameSecond_spec H hω hw
      exact (hext _ _ _ _ _ (mem_product.mp (mem_product.mp hω).2).1 hc
        (Ne.symm hne) hw.1 hsecond).2.2 hg
  refine ⟨hout, ?_, hlarge⟩
  by_cases h : threshold ≤ ε
  · rw [bounds.2.1]
    exact (hlarge h).2.trans_eq (by norm_num)
  · exact hany.trans (add_le_add le_rfl (mul_le_mul_of_nonneg_right (le_of_not_ge h) (by positivity)))

theorem q15_knowledge {E : Type v} [Field E] [Algebra (ZMod v1Modulus) E]
    (S : Finset E) {ℓ₁ ℓz s : ℕ} (cs : FieldCCS (ZMod v1Modulus) (6 + ℓ₁) ℓz s)
    (hS : #S = v1Modulus ^ 2) (hℓ : ℓ₁ ≤ 18) (hd : cs.degree ≤ 7) :
    Knowledge S q15 3 cs := by
  apply knowledge S q15 3 cs hS q15_card
  unfold laneUnits
  rw [max_eq_left (by omega : cs.degree + 1 ≤ 2 * 4)]
  omega

end ProtogaLattice.Params.Key28Binding
