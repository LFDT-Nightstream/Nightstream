import ProtogaLattice.Spec.Transcript.BoundedNonce
import ProtogaLattice.Proofs.Security.Oracle.Collision

/-!
# Acceptance, honest failure and random-oracle bounds for bounded nonces
-/

namespace ProtogaLattice.Exec

open Finset Nat ProtogaLattice.Math Circuit

local notation "Q" => Params.v1Modulus

noncomputable section

private theorem five_le_v1 : 5 ≤ Q := by norm_num [Params.v1Modulus]

theorem boxSpectralAccept_subset_q15 {T : ℕ} (hT : 1 ≤ T) :
    boxSpectralAccept ((T : ℝ) - 182 / 2 ^ 15) ⊆ boxQ15Accept T := fun d hd =>
  mem_boxQ15Accept.mpr fun k =>
    q15_threshold_complete T hT (boxCoeffs d) (boxCoeffs_abs_le d) k
      (mem_boxSpectralAccept.mp hd k)

/-- A moment certificate `32 · r! · 128^r ≤ ε · (T - 182/2^15)^(2r)` bounds the rejected share of
`[-2, 2]^64` by `ε`. -/
theorem boxQ15Accept_card_ge {T : ℕ} (hT : 1 ≤ T) (r : ℕ) (ε : ℝ)
    (hcert : 32 * ((r ! : ℝ) * 128 ^ r) ≤ ε * ((T : ℝ) - 182 / 2 ^ 15) ^ (2 * r)) :
    (1 - ε) * 5 ^ 64 ≤ ((boxQ15Accept T).card : ℝ) := by
  have hT' : (1 : ℝ) ≤ (T : ℝ) := by exact_mod_cast hT
  have hτ : (0 : ℝ) < (T : ℝ) - 182 / 2 ^ 15 := by norm_num; linarith
  have hrej := box_spectral_reject_card_mul_le _ hτ.le r
  have hsub : ((boxSpectralAccept ((T : ℝ) - 182 / 2 ^ 15)).card : ℝ) ≤ (boxQ15Accept T).card := by
    exact_mod_cast card_le_card (boxSpectralAccept_subset_q15 hT)
  have hpow : 0 < ((T : ℝ) - 182 / 2 ^ 15) ^ (2 * r) := by positivity
  have h1 : ((5 : ℝ) ^ 64 - (boxSpectralAccept ((T : ℝ) - 182 / 2 ^ 15)).card) *
      ((T : ℝ) - 182 / 2 ^ 15) ^ (2 * r) ≤ ε * 5 ^ 64 * ((T : ℝ) - 182 / 2 ^ 15) ^ (2 * r) := by
    calc _ ≤ 32 * (5 ^ 64 * (r ! : ℝ) * 128 ^ r) := hrej
      _ = 5 ^ 64 * (32 * ((r ! : ℝ) * 128 ^ r)) := by ring
      _ ≤ 5 ^ 64 * (ε * ((T : ℝ) - 182 / 2 ^ 15) ^ (2 * r)) :=
          mul_le_mul_of_nonneg_left hcert (by positivity)
      _ = _ := by ring
  have h2 := le_of_mul_le_mul_right h1 hpow
  linarith

/-- At `T = 27` at least `35%` of `[-2, 2]^64` passes the Q15 check. -/
theorem boxQ15Accept_27_card_ge : (35 / 100 : ℝ) * 5 ^ 64 ≤ ((boxQ15Accept 27).card : ℝ) := by
  have h := boxQ15Accept_card_ge (T := 27) (by norm_num) 5 (65 / 100)
    (by norm_num [Nat.factorial])
  have h35 : (1 - 65 / 100 : ℝ) = 35 / 100 := by norm_num
  rwa [h35] at h

/-- At `T = 26` at least `6%` of `[-2, 2]^64` passes the Q15 check. -/
theorem boxQ15Accept_26_card_ge : (6 / 100 : ℝ) * 5 ^ 64 ≤ ((boxQ15Accept 26).card : ℝ) := by
  have h := boxQ15Accept_card_ge (T := 26) (by norm_num) 5 (94 / 100)
    (by norm_num [Nat.factorial])
  have h6 : (1 - 94 / 100 : ℝ) = 6 / 100 := by norm_num
  rwa [h6] at h

theorem boxQ15ChallengeSet_T (T : ℕ) (hT : 1 ≤ T) : (boxQ15ChallengeSet T hT).T = T := rfl

theorem challengeOfDigits_mem_boxQ15ChallengeSet {T : ℕ} (hT : 1 ≤ T) (d : Fin 64 → Fin 5) :
    challengeOfDigits (q := Q) d ∈ (boxQ15ChallengeSet T hT).C ↔ d ∈ boxQ15Accept T := by
  classical
  constructor
  · intro h
    obtain ⟨d', hd', heq⟩ := mem_image.mp h
    rwa [← challengeOfDigits_injective five_le_v1 heq]
  · exact fun h => mem_image_of_mem _ h

theorem boxQ15ChallengeSet_card (T : ℕ) (hT : 1 ≤ T) :
    (boxQ15ChallengeSet T hT).C.card = (boxQ15Accept T).card := by
  classical
  exact card_image_of_injective _ (challengeOfDigits_injective five_le_v1)

/-- Every accepted challenge has exact Euclidean operator norm at most `T`. -/
theorem boxQ15ChallengeSet_opNorm_le (T : ℕ) (hT : 1 ≤ T) {c : NegaQ Q 64}
    (hc : c ∈ (boxQ15ChallengeSet T hT).C) : exactL2NormModel.opNorm c ≤ T :=
  (boxQ15ChallengeSet T hT).opNorm_le c hc

private theorem card_subtype_pi_const {γ : Type*} [Finite γ] (P : γ → Prop) (M : ℕ) :
    Nat.card {F : Fin M → γ // ∀ n, P (F n)} = Nat.card {x : γ // P x} ^ M := by
  rw [Nat.card_congr (Equiv.subtypePiEquivPi (p := fun (_ : Fin M) (x : γ) => P x)), Nat.card_fun,
    Nat.card_eq_fintype_card (α := Fin M), Fintype.card_fin]

private theorem card_subtype_add_compl {γ : Type*} [Finite γ] (P : γ → Prop) :
    Nat.card {x : γ // P x} + Nat.card {x : γ // ¬ P x} = Nat.card γ := by
  classical
  have := Fintype.ofFinite γ
  rw [Nat.card_eq_fintype_card, Nat.card_eq_fintype_card, Nat.card_eq_fintype_card,
    Fintype.card_subtype_compl]
  have := Fintype.card_subtype_le P
  omega

private theorem nat_card_draws : Nat.card (Fin 5 → Fin Q) = Q ^ 5 := by
  rw [Nat.card_eq_fintype_card, Fintype.card_fun, Fintype.card_fin, Fintype.card_fin]

private theorem nat_card_tables (M : ℕ) : Nat.card (Fin M → Fin 5 → Fin Q) = (Q ^ 5) ^ M := by
  rw [Nat.card_fun, nat_card_draws, Nat.card_eq_fintype_card, Fintype.card_fin]

private theorem nat_card_tables_real (M : ℕ) :
    (Nat.card (Fin M → Fin 5 → Fin Q) : ℝ) = ((Q : ℝ) ^ 5) ^ M := by
  rw [nat_card_tables, Nat.cast_pow, Nat.cast_pow]

private theorem q5_pos : (0 : ℝ) < (Q : ℝ) ^ 5 := by
  have : (0 : ℝ) < (Q : ℝ) := by exact_mod_cast Params.v1_prime.pos
  positivity

open Classical in
/-- Every digit vector has at least `⌊q^5 / 5^64⌋` five-word draws. -/
theorem card_draws_of_digits_ge (A : Finset (Fin 64 → Fin 5)) :
    Q ^ 5 / 5 ^ 64 * A.card ≤ Nat.card {x : Fin 5 → Fin Q //
      RqC.toRq (challengeOfDraw x) ∈ A.image (challengeOfDigits (q := Q))} := by
  induction A using Finset.induction_on with
  | empty => simp
  | insert d A hd ih =>
    have hsplit : Nat.card {x : Fin 5 → Fin Q //
          RqC.toRq (challengeOfDraw x) ∈ (insert d A).image (challengeOfDigits (q := Q))} =
        Nat.card {x : Fin 5 → Fin Q // RqC.toRq (challengeOfDraw x) = challengeOfDigits d} +
          Nat.card {x : Fin 5 → Fin Q //
            RqC.toRq (challengeOfDraw x) ∈ A.image (challengeOfDigits (q := Q))} := by
      rw [Nat.card_congr (Equiv.subtypeEquivRight
        (q := fun x : Fin 5 → Fin Q => RqC.toRq (challengeOfDraw x) = challengeOfDigits d ∨
          RqC.toRq (challengeOfDraw x) ∈ A.image (challengeOfDigits (q := Q)))
        fun x => by rw [image_insert, mem_insert])]
      simp only [Nat.card_eq_fintype_card]
      refine Fintype.card_subtype_or_disjoint _ _ (Pi.disjoint_iff.mpr fun x =>
        Prop.disjoint_iff.mpr fun h => ?_)
      obtain ⟨d', hd', heq⟩ := mem_image.mp h.2
      exact hd (challengeOfDigits_injective five_le_v1 (heq.trans h.1) ▸ hd')
    rw [hsplit, card_insert_of_notMem hd, card_fiber_challengeOfDraw five_le_v1 d]
    calc Q ^ 5 / 5 ^ 64 * (A.card + 1) = Q ^ 5 / 5 ^ 64 + Q ^ 5 / 5 ^ 64 * A.card := by
          rw [Nat.mul_succ, Nat.add_comm]
      _ ≤ _ := Nat.add_le_add (Nat.le_add_right _ _) ih

private theorem floor_draws_ge :
    (Q : ℝ) ^ 5 * (1 - 1 / 2 ^ 171) ≤ ((Q ^ 5 / 5 ^ 64 : ℕ) : ℝ) * 5 ^ 64 := by
  have exact : Q ^ 5 * 2 ^ 171 ≤ Q ^ 5 / 5 ^ 64 * 5 ^ 64 * 2 ^ 171 + Q ^ 5 := by decide
  have exactReal : (Q : ℝ) ^ 5 * 2 ^ 171 ≤
      ((Q ^ 5 / 5 ^ 64 : ℕ) : ℝ) * 5 ^ 64 * 2 ^ 171 + (Q : ℝ) ^ 5 := by exact_mod_cast exact
  have hsplit : (Q : ℝ) ^ 5 * (1 - 1 / 2 ^ 171) =
      ((Q : ℝ) ^ 5 * 2 ^ 171 - (Q : ℝ) ^ 5) / 2 ^ 171 := by field_simp
  rw [hsplit, div_le_iff₀ (by positivity)]
  linarith

private theorem bias_le : (((Q ^ 5 / 5 ^ 64 + 1 : ℕ) : ℝ)) / (Q : ℝ) ^ 5 ≤
    (1 + 1 / 2 ^ 171) / 5 ^ 64 := by
  have exact : (Q ^ 5 / 5 ^ 64 + 1) * 5 ^ 64 * 2 ^ 171 ≤ Q ^ 5 * 2 ^ 171 + Q ^ 5 := by decide
  have exactReal : (((Q ^ 5 / 5 ^ 64 + 1 : ℕ) : ℝ) * 5 ^ 64 * 2 ^ 171 ≤
      (Q : ℝ) ^ 5 * 2 ^ 171 + (Q : ℝ) ^ 5) := by exact_mod_cast exact
  rw [div_le_div_iff₀ q5_pos (by positivity)]
  have hsplit : (1 + 1 / 2 ^ 171 : ℝ) * (Q : ℝ) ^ 5 =
      ((Q : ℝ) ^ 5 * 2 ^ 171 + (Q : ℝ) ^ 5) / 2 ^ 171 := by field_simp
  rw [hsplit, le_div_iff₀ (by positivity)]
  linarith

theorem nonceMissCount_eq (C : Finset (NegaQ Q 64)) (M : ℕ) :
    nonceMissCount C M =
      Nat.card {x : Fin 5 → Fin Q // RqC.toRq (challengeOfDraw x) ∉ C} ^ M :=
  card_subtype_pi_const (fun x : Fin 5 → Fin Q => RqC.toRq (challengeOfDraw x) ∉ C) M

open Classical in
private theorem card_miss_draws_le (A : Finset (Fin 64 → Fin 5)) (ρ : ℝ) (hρ0 : 0 ≤ ρ)
    (hρ : ρ * 5 ^ 64 ≤ (A.card : ℝ)) :
    (Nat.card {x : Fin 5 → Fin Q //
      RqC.toRq (challengeOfDraw x) ∉ A.image (challengeOfDigits (q := Q))} : ℝ) ≤
      (Q : ℝ) ^ 5 * (1 - ρ * (1 - 1 / 2 ^ 171)) := by
  have hadd : Nat.card {x : Fin 5 → Fin Q //
        RqC.toRq (challengeOfDraw x) ∈ A.image (challengeOfDigits (q := Q))} +
      Nat.card {x : Fin 5 → Fin Q //
        RqC.toRq (challengeOfDraw x) ∉ A.image (challengeOfDigits (q := Q))} = Q ^ 5 := by
    rw [← nat_card_draws]
    exact card_subtype_add_compl _
  have haddR : (Nat.card {x : Fin 5 → Fin Q //
        RqC.toRq (challengeOfDraw x) ∈ A.image (challengeOfDigits (q := Q))} : ℝ) +
      (Nat.card {x : Fin 5 → Fin Q //
        RqC.toRq (challengeOfDraw x) ∉ A.image (challengeOfDigits (q := Q))} : ℝ) =
      (Q : ℝ) ^ 5 := by exact_mod_cast hadd
  have hacc : ((Q ^ 5 / 5 ^ 64 : ℕ) : ℝ) * (A.card : ℝ) ≤
      (Nat.card {x : Fin 5 → Fin Q //
        RqC.toRq (challengeOfDraw x) ∈ A.image (challengeOfDigits (q := Q))} : ℝ) := by
    exact_mod_cast card_draws_of_digits_ge A
  have hfloor := floor_draws_ge
  have hfl0 : (0 : ℝ) ≤ ((Q ^ 5 / 5 ^ 64 : ℕ) : ℝ) := Nat.cast_nonneg _
  have h1 : ((Q ^ 5 / 5 ^ 64 : ℕ) : ℝ) * (ρ * 5 ^ 64) ≤ ((Q ^ 5 / 5 ^ 64 : ℕ) : ℝ) * (A.card : ℝ) :=
    mul_le_mul_of_nonneg_left hρ hfl0
  have h2 : ρ * ((Q : ℝ) ^ 5 * (1 - 1 / 2 ^ 171)) ≤ ρ * (((Q ^ 5 / 5 ^ 64 : ℕ) : ℝ) * 5 ^ 64) :=
    mul_le_mul_of_nonneg_left hfloor hρ0
  linarith

open Classical in
/-- Over uniform tables of `M` draws, all `M` nonces are rejected with probability at most
`(1 - ρ (1 - 2^-171))^M` when at least a share `ρ` of `[-2, 2]^64` is accepted. -/
theorem nonce_miss_fraction_le (A : Finset (Fin 64 → Fin 5)) (ρ : ℝ) (hρ0 : 0 ≤ ρ)
    (hρ : ρ * 5 ^ 64 ≤ (A.card : ℝ)) (M : ℕ) :
    (nonceMissCount (A.image (challengeOfDigits (q := Q))) M : ℝ) /
      (Nat.card (Fin M → Fin 5 → Fin Q) : ℝ) ≤ (1 - ρ * (1 - 1 / 2 ^ 171)) ^ M := by
  have hQ := q5_pos
  rw [nat_card_tables_real, nonceMissCount_eq, Nat.cast_pow, ← div_pow]
  refine pow_le_pow_left₀ (div_nonneg (Nat.cast_nonneg _) hQ.le) ?_ M
  rw [div_le_iff₀ hQ]
  have hmiss := card_miss_draws_le A ρ hρ0 hρ
  linarith

private theorem miss_base_nonneg {ρ : ℝ} (hρ1 : ρ ≤ 1) : 0 ≤ 1 - ρ * (1 - 1 / 2 ^ 171) := by
  have h : (1 - 1 / 2 ^ 171 : ℝ) ≤ 1 := by norm_num
  have h0 : (0 : ℝ) ≤ 1 - 1 / 2 ^ 171 := by norm_num
  nlinarith

private theorem pow_block_le {y c : ℝ} (hy0 : 0 ≤ y) {s : ℕ} (hys : y ^ s ≤ c)
    (hc : c ^ 128 ≤ 1 / ((2 ^ 128 + 1 : ℕ) : ℝ)) {M : ℕ} (hM : M = s * 128) :
    y ^ M ≤ 1 / ((2 ^ 128 + 1 : ℕ) : ℝ) := by
  rw [hM, pow_mul]
  exact (pow_le_pow_left₀ (pow_nonneg hy0 s) hys 128).trans hc

open Classical in
private theorem nonce_miss_lt_of_base (A : Finset (Fin 64 → Fin 5)) (ρ : ℝ) (hρ0 : 0 ≤ ρ)
    (hρ1 : ρ ≤ 1) (hρ : ρ * 5 ^ 64 ≤ (A.card : ℝ)) (M : ℕ) (y : ℝ)
    (hy : 1 - ρ * (1 - 1 / 2 ^ 171) ≤ y) (hyM : y ^ M ≤ 1 / ((2 ^ 128 + 1 : ℕ) : ℝ)) :
    (nonceMissCount (A.image (challengeOfDigits (q := Q))) M : ℝ) /
      (Nat.card (Fin M → Fin 5 → Fin Q) : ℝ) < 1 / ((2 ^ 128 : ℕ) : ℝ) := by
  refine lt_of_le_of_lt (((nonce_miss_fraction_le A ρ hρ0 hρ M).trans
    (pow_le_pow_left₀ (miss_base_nonneg hρ1) hy M)).trans hyM) ?_
  norm_num

open Classical in
/-- The accepted share each nonce width needs for an honest failure below `2^-128`: `30%` at
`b = 8`, `16%` at `b = 9` and `2.2%` at `b = 12`. -/
theorem nonce_honest_failure_thresholds (A : Finset (Fin 64 → Fin 5)) :
    ((30 / 100 : ℝ) * 5 ^ 64 ≤ (A.card : ℝ) →
      (nonceMissCount (A.image (challengeOfDigits (q := Q))) (2 ^ 8) : ℝ) /
        (Nat.card (Fin (2 ^ 8) → Fin 5 → Fin Q) : ℝ) < 1 / ((2 ^ 128 : ℕ) : ℝ)) ∧
    ((16 / 100 : ℝ) * 5 ^ 64 ≤ (A.card : ℝ) →
      (nonceMissCount (A.image (challengeOfDigits (q := Q))) (2 ^ 9) : ℝ) /
        (Nat.card (Fin (2 ^ 9) → Fin 5 → Fin Q) : ℝ) < 1 / ((2 ^ 128 : ℕ) : ℝ)) ∧
    ((22 / 1000 : ℝ) * 5 ^ 64 ≤ (A.card : ℝ) →
      (nonceMissCount (A.image (challengeOfDigits (q := Q))) (2 ^ 12) : ℝ) /
        (Nat.card (Fin (2 ^ 12) → Fin 5 → Fin Q) : ℝ) < 1 / ((2 ^ 128 : ℕ) : ℝ)) := by
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_⟩
  · exact nonce_miss_lt_of_base A (30 / 100) (by norm_num) (by norm_num) h (2 ^ 8)
      (7001 / 10000) (by norm_num) (by norm_num)
  · exact nonce_miss_lt_of_base A (16 / 100) (by norm_num) (by norm_num) h (2 ^ 9)
      (8401 / 10000) (by norm_num)
      (pow_block_le (c := 4982 / 10000) (s := 4) (by norm_num) (by norm_num) (by norm_num)
        (by norm_num))
  · exact nonce_miss_lt_of_base A (22 / 1000) (by norm_num) (by norm_num) h (2 ^ 12)
      (97801 / 100000) (by norm_num)
      (pow_block_le (c := 491 / 1000) (s := 32) (by norm_num) (by norm_num) (by norm_num)
        (by norm_num))

/-- At `T = 27` an honest prover with `2^8` nonces fails with probability below `2^-128`. -/
theorem uniform_t27_nonce8_honest_failure_lt :
    (nonceMissCount (boxQ15ChallengeSet 27 (by decide)).C (2 ^ 8) : ℝ) /
      (Nat.card (Fin (2 ^ 8) → Fin 5 → Fin Q) : ℝ) < 1 / ((2 ^ 128 : ℕ) : ℝ) :=
  (nonce_honest_failure_thresholds (boxQ15Accept 27)).1
    (le_trans (by norm_num) boxQ15Accept_27_card_ge)

/-- At `T = 26` an honest prover with `2^11` nonces fails with probability below `2^-128`. -/
theorem uniform_t26_nonce11_honest_failure_lt :
    (nonceMissCount (boxQ15ChallengeSet 26 (by decide)).C (2 ^ 11) : ℝ) /
      (Nat.card (Fin (2 ^ 11) → Fin 5 → Fin Q) : ℝ) < 1 / ((2 ^ 128 : ℕ) : ℝ) :=
  nonce_miss_lt_of_base (boxQ15Accept 26) (6 / 100) (by norm_num) (by norm_num)
    boxQ15Accept_26_card_ge (2 ^ 11) (9401 / 10000) (by norm_num)
    (pow_block_le (c := 38 / 100) (s := 16) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num))

/-- A prover that may pick any of `M` nonces lands in `B` with probability at most
`M (1 + 2^-171) |B| / 5^64`: grinding multiplies the single-draw bound by at most `M`. -/
theorem bounded_nonce_grinding_static_le (B : Finset (NegaQ Q 64)) (M : ℕ) :
    (nonceHitCount B M : ℝ) / (Nat.card (Fin M → Fin 5 → Fin Q) : ℝ) ≤
      M * ((1 + 1 / 2 ^ 171) * B.card / 5 ^ 64) := by
  have hQ := q5_pos
  rw [nat_card_tables_real]
  obtain ⟨bad, hbad⟩ : ∃ bad : ℕ, bad =
      Nat.card {x : Fin 5 → Fin Q // RqC.toRq (challengeOfDraw x) ∈ B} := ⟨_, rfl⟩
  obtain ⟨rej, hrej⟩ : ∃ rej : ℕ, rej =
      Nat.card {x : Fin 5 → Fin Q // RqC.toRq (challengeOfDraw x) ∉ B} := ⟨_, rfl⟩
  have hadd1 : bad + rej = Q ^ 5 := by
    rw [hbad, hrej, ← nat_card_draws]
    exact card_subtype_add_compl _
  have hmiss : nonceMissCount B M = rej ^ M := by rw [hrej]; exact nonceMissCount_eq B M
  have hcompl : Nat.card {F : Fin M → Fin 5 → Fin Q //
      ¬ ∃ n, RqC.toRq (challengeOfDraw (F n)) ∈ B} = nonceMissCount B M :=
    Nat.card_congr (Equiv.subtypeEquivRight fun F => not_exists)
  have hadd : nonceHitCount B M + Nat.card {F : Fin M → Fin 5 → Fin Q //
      ¬ ∃ n, RqC.toRq (challengeOfDraw (F n)) ∈ B} = Nat.card (Fin M → Fin 5 → Fin Q) :=
    card_subtype_add_compl _
  rw [hcompl, hmiss, nat_card_tables] at hadd
  have hbadle : bad ≤ (Q ^ 5 / 5 ^ 64 + 1) * B.card :=
    hbad ▸ card_challengeOfDraw_mem_le five_le_v1 B
  obtain ⟨hit, hhit⟩ : ∃ hit : ℕ, hit = nonceHitCount B M := ⟨_, rfl⟩
  rw [← hhit] at hadd ⊢
  have haddR : (hit : ℝ) + (rej : ℝ) ^ M = ((Q : ℝ) ^ 5) ^ M := by exact_mod_cast hadd
  have hadd1R : (bad : ℝ) + (rej : ℝ) = (Q : ℝ) ^ 5 := by exact_mod_cast hadd1
  have hβ : (bad : ℝ) / (Q : ℝ) ^ 5 ≤ (1 + 1 / 2 ^ 171) * B.card / 5 ^ 64 := by
    have hb : (bad : ℝ) ≤ ((Q ^ 5 / 5 ^ 64 + 1 : ℕ) : ℝ) * (B.card : ℝ) := by exact_mod_cast hbadle
    calc (bad : ℝ) / (Q : ℝ) ^ 5 ≤ ((Q ^ 5 / 5 ^ 64 + 1 : ℕ) : ℝ) * (B.card : ℝ) / (Q : ℝ) ^ 5 :=
          div_le_div_of_nonneg_right hb hQ.le
      _ = ((Q ^ 5 / 5 ^ 64 + 1 : ℕ) : ℝ) / (Q : ℝ) ^ 5 * (B.card : ℝ) := by ring
      _ ≤ (1 + 1 / 2 ^ 171) / 5 ^ 64 * (B.card : ℝ) :=
          mul_le_mul_of_nonneg_right bias_le (Nat.cast_nonneg _)
      _ = _ := by ring
  have hrej0 : (0 : ℝ) ≤ (rej : ℝ) := Nat.cast_nonneg _
  obtain ⟨β, hβdef⟩ : ∃ β : ℝ, β = (bad : ℝ) / (Q : ℝ) ^ 5 := ⟨_, rfl⟩
  rw [← hβdef] at hβ
  have hβ1 : β ≤ 1 := by
    rw [hβdef, div_le_one hQ]
    linarith
  have hbern := one_add_mul_le_pow (a := -β) (by linarith) M
  have hrejdiv : (rej : ℝ) / (Q : ℝ) ^ 5 = 1 + -β := by
    rw [hβdef, ← sub_eq_add_neg, eq_sub_iff_add_eq, ← add_div, add_comm, hadd1R, div_self hQ.ne']
  have hfrac : (hit : ℝ) / ((Q : ℝ) ^ 5) ^ M = 1 - ((rej : ℝ) / (Q : ℝ) ^ 5) ^ M := by
    rw [div_pow, eq_sub_iff_add_eq, ← add_div, haddR, div_self (by positivity)]
  rw [hfrac, hrejdiv]
  have hM : (0 : ℝ) ≤ (M : ℝ) := Nat.cast_nonneg _
  linarith [mul_le_mul_of_nonneg_left hβ hM]

theorem mem_badDraws {B : Finset (NegaQ Q 64)} {x : Fin 5 → Fin Q} :
    x ∈ badDraws B ↔ RqC.toRq (challengeOfDraw x) ∈ B := by
  simp only [badDraws, mem_filter, mem_univ, true_and]

theorem card_badDraws_le (B : Finset (NegaQ Q 64)) :
    (badDraws B).card ≤ (Q ^ 5 / 5 ^ 64 + 1) * B.card := by
  have h := card_challengeOfDraw_mem_le five_le_v1 B
  rwa [Nat.card_eq_fintype_card, Fintype.card_subtype] at h

attribute [local irreducible] badDraws

/-- The adaptive random-oracle form: the oracle maps `(transcript, nonce)` to five words. A prover
making at most `Qn` queries finds a query whose challenge lies in the bad set of its transcript,
of at most `K` challenges, with probability at most `Qn (1 + 2^-171) K / 5^64`. A prover that
grinds all `2^b` nonces of `Qt` transcripts has `Qn = Qt · 2^b`. -/
theorem bounded_nonce_grinding_adaptive_le {Tr α : Type*} [Fintype Tr] [DecidableEq Tr] (b : ℕ)
    (Bad : Tr → Finset (NegaQ Q 64)) (K : ℕ) (hK : ∀ τ, (Bad τ).card ≤ K)
    (A : RoK.OracleComp (Tr × Fin (2 ^ b)) (Fin 5 → Fin Q) α) (Qn : ℕ) (hQ : A.QueryBound Qn) :
    (Nat.card {O : Tr × Fin (2 ^ b) → Fin 5 → Fin Q //
        A.Escapes (fun t _ => badDraws (Bad t.1)) O} : ℝ) /
      (Nat.card (Tr × Fin (2 ^ b) → Fin 5 → Fin Q) : ℝ) ≤
      Qn * ((1 + 1 / 2 ^ 171) * K / 5 ^ 64) := by
  have hQpos := q5_pos
  have hesc := RoK.card_escapes_le
    (fun (t : Tr × Fin (2 ^ b)) (_ : Tr × Fin (2 ^ b) → Fin 5 → Fin Q) => badDraws (Bad t.1))
    (fun _ _ _ => rfl) (b := (Q ^ 5 / 5 ^ 64 + 1) * K)
    (fun t _ => (card_badDraws_le (Bad t.1)).trans (Nat.mul_le_mul_left _ (hK t.1))) hQ
  rw [← Fintype.card_subtype, ← Nat.card_eq_fintype_card, ← Nat.card_eq_fintype_card,
    ← Nat.card_eq_fintype_card, nat_card_draws] at hesc
  obtain ⟨esc, hescdef⟩ : ∃ esc : ℕ, esc = Nat.card {O : Tr × Fin (2 ^ b) → Fin 5 → Fin Q //
      A.Escapes (fun t _ => badDraws (Bad t.1)) O} := ⟨_, rfl⟩
  obtain ⟨tot, htot⟩ : ∃ tot : ℕ, tot = Nat.card (Tr × Fin (2 ^ b) → Fin 5 → Fin Q) := ⟨_, rfl⟩
  rw [← hescdef, ← htot] at hesc ⊢
  have hescR : (esc : ℝ) * (Q : ℝ) ^ 5 ≤
      (Qn : ℝ) * (((Q ^ 5 / 5 ^ 64 + 1 : ℕ) : ℝ) * (K : ℝ)) * (tot : ℝ) := by exact_mod_cast hesc
  have hTpos : (0 : ℝ) < (tot : ℝ) := by
    rw [htot]
    exact_mod_cast Nat.card_pos
  rw [div_le_iff₀ hTpos]
  have hbias := bias_le
  rw [div_le_iff₀ hQpos] at hbias
  have hK0 : (0 : ℝ) ≤ (K : ℝ) := Nat.cast_nonneg _
  have hQn0 : (0 : ℝ) ≤ (Qn : ℝ) := Nat.cast_nonneg _
  have hstep : (Qn : ℝ) * (((Q ^ 5 / 5 ^ 64 + 1 : ℕ) : ℝ) * (K : ℝ)) * (tot : ℝ) ≤
      (Qn : ℝ) * ((1 + 1 / 2 ^ 171) / 5 ^ 64 * (Q : ℝ) ^ 5 * (K : ℝ)) * (tot : ℝ) :=
    mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hbias hK0) hQn0) hTpos.le
  refine le_of_mul_le_mul_right ?_ hQpos
  calc (esc : ℝ) * (Q : ℝ) ^ 5 ≤
        (Qn : ℝ) * ((1 + 1 / 2 ^ 171) / 5 ^ 64 * (Q : ℝ) ^ 5 * (K : ℝ)) * (tot : ℝ) :=
        hescR.trans hstep
    _ = _ := by ring

/-- With `b ≤ 20` nonce bits a single bad challenge is found with probability at most `2^-128`
for each transcript, and at most `2^-140` with `b = 8`. -/
theorem bounded_nonce_grinding_bits :
    (∀ b : ℕ, b ≤ 20 → ((2 ^ b : ℕ) : ℝ) * ((1 + 1 / 2 ^ 171) * ((1 : ℕ) : ℝ) / 5 ^ 64) ≤
      1 / ((2 ^ 128 : ℕ) : ℝ)) ∧
    ((2 ^ 8 : ℕ) : ℝ) * ((1 + 1 / 2 ^ 171) * ((1 : ℕ) : ℝ) / 5 ^ 64) ≤
      1 / ((2 ^ 140 : ℕ) : ℝ) := by
  have hbase : ((1 + 1 / 2 ^ 171) * ((1 : ℕ) : ℝ) / 5 ^ 64 : ℝ) ≤ 1 / 2 ^ 148 := by norm_num
  have hpos : (0 : ℝ) ≤ (1 + 1 / 2 ^ 171) * ((1 : ℕ) : ℝ) / 5 ^ 64 := by positivity
  refine ⟨fun b hb => ?_, ?_⟩
  · have hpow : ((2 ^ b : ℕ) : ℝ) ≤ 2 ^ 20 := by
      rw [Nat.cast_pow]
      exact pow_le_pow_right₀ (by norm_num) hb
    calc ((2 ^ b : ℕ) : ℝ) * ((1 + 1 / 2 ^ 171) * ((1 : ℕ) : ℝ) / 5 ^ 64)
        ≤ 2 ^ 20 * (1 / 2 ^ 148) := mul_le_mul hpow hbase hpos (by positivity)
      _ = 1 / ((2 ^ 128 : ℕ) : ℝ) := by norm_num
  · calc ((2 ^ 8 : ℕ) : ℝ) * ((1 + 1 / 2 ^ 171) * ((1 : ℕ) : ℝ) / 5 ^ 64)
        ≤ ((2 ^ 8 : ℕ) : ℝ) * (1 / 2 ^ 148) :=
          mul_le_mul_of_nonneg_left hbase (Nat.cast_nonneg _)
      _ = 1 / ((2 ^ 140 : ℕ) : ℝ) := by norm_num

theorem bounded_nonce_four_sequential :
    4 * (2 : ℝ) ^ 8 * (1 + 1 / 2 ^ 171) / 5 ^ 64 ≤ 1 / 2 ^ 138 ∧
    ∀ b : ℕ, b ≤ 20 → 4 * (2 : ℝ) ^ b * (1 + 1 / 2 ^ 171) / 5 ^ 64 ≤ 1 / 2 ^ 126 := by
  refine ⟨by norm_num, fun b hb => ?_⟩
  calc
    _ ≤ 4 * (2 : ℝ) ^ 20 * (1 + 1 / 2 ^ 171) / 5 ^ 64 := by
      gcongr
      norm_num
    _ ≤ _ := by norm_num

end

end ProtogaLattice.Exec
