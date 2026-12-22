import ProtogaLattice.Proofs.FPrime.ChallengeBind
import tests.Meta.AxiomAudit

/-!
# Bounded-nonce sampler, Q15 constraints and F′ transition audits
-/

namespace ProtogaLattice.Tests.ExecSamplerV2

open ProtogaLattice.Math ProtogaLattice.Exec ProtogaLattice.Exec.Circuit

local notation "Q" => Params.v1Modulus

/-- At least 35% of the box passes at T = 27 and 6% at T = 26, with failure below 2⁻¹²⁸ for uniform independent draws at (27, 8) and (26, 11). -/
def BoundedNonceQ15Completeness : Prop :=
  ((35 / 100 : ℝ) * 5 ^ 64 ≤ ((boxQ15Accept 27).card : ℝ)) ∧
  ((6 / 100 : ℝ) * 5 ^ 64 ≤ ((boxQ15Accept 26).card : ℝ)) ∧
  ((nonceMissCount (boxQ15ChallengeSet 27 (by decide)).C (2 ^ 8) : ℝ) /
      (Nat.card (Fin (2 ^ 8) → Fin 5 → Fin Q) : ℝ) < 1 / ((2 ^ 128 : ℕ) : ℝ)) ∧
  ((nonceMissCount (boxQ15ChallengeSet 26 (by decide)).C (2 ^ 11) : ℝ) /
      (Nat.card (Fin (2 ^ 11) → Fin 5 → Fin Q) : ℝ) < 1 / ((2 ^ 128 : ℕ) : ℝ))

theorem boundedNonceQ15Completeness : BoundedNonceQ15Completeness :=
  ⟨boxQ15Accept_27_card_ge,
   boxQ15Accept_26_card_ge,
   uniform_t27_nonce8_honest_failure_lt,
   uniform_t26_nonce11_honest_failure_lt⟩

/-- Static nonce tables and adaptive random-oracle queries satisfy the stated bounds, with a single bad challenge per transcript costing at most 2⁻¹⁴⁰ for eight bits and 2⁻¹²⁸ for up to twenty bits. -/
def BoundedNonceGrindingBound : Prop :=
  (∀ (B : Finset (NegaQ Q 64)) (M : ℕ),
    (nonceHitCount B M : ℝ) / (Nat.card (Fin M → Fin 5 → Fin Q) : ℝ) ≤
      M * ((1 + 1 / 2 ^ 171) * B.card / 5 ^ 64)) ∧
  (∀ {Tr α : Type*} [Fintype Tr] [DecidableEq Tr] (b : ℕ)
    (Bad : Tr → Finset (NegaQ Q 64)) (K : ℕ) (_ : ∀ τ, (Bad τ).card ≤ K)
    (A : RoK.OracleComp (Tr × Fin (2 ^ b)) (Fin 5 → Fin Q) α) (Qn : ℕ) (_ : A.QueryBound Qn),
    (Nat.card {O : Tr × Fin (2 ^ b) → Fin 5 → Fin Q //
        A.Escapes (fun t _ => badDraws (Bad t.1)) O} : ℝ) /
      (Nat.card (Tr × Fin (2 ^ b) → Fin 5 → Fin Q) : ℝ) ≤
      Qn * ((1 + 1 / 2 ^ 171) * K / 5 ^ 64)) ∧
  ((∀ b : ℕ, b ≤ 20 → ((2 ^ b : ℕ) : ℝ) * ((1 + 1 / 2 ^ 171) * ((1 : ℕ) : ℝ) / 5 ^ 64) ≤
      1 / ((2 ^ 128 : ℕ) : ℝ)) ∧
    ((2 ^ 8 : ℕ) : ℝ) * ((1 + 1 / 2 ^ 171) * ((1 : ℕ) : ℝ) / 5 ^ 64) ≤
      1 / ((2 ^ 140 : ℕ) : ℝ))

theorem boundedNonceGrindingBound : BoundedNonceGrindingBound :=
  ⟨bounded_nonce_grinding_static_le,
   @bounded_nonce_grinding_adaptive_le,
   bounded_nonce_grinding_bits⟩

/-- Q15 table accuracy and integer slack bounds certify soundness and completeness of the 864 spectral rows for 25 ternary digits per root. -/
def SpectralQ15GadgetSoundness : Prop :=
  (∀ (m : Fin 128),
    |(cosQ15 m : ℝ) / 2 ^ 15 - Real.cos (Real.pi * m.val / 64)| ≤ 1 / (2 * 2 ^ 15) ∧
    |(sinQ15 m : ℝ) / 2 ^ 15 - Real.sin (Real.pi * m.val / 64)| ≤ 1 / (2 * 2 ^ 15)) ∧
  (∀ (c : Fin 64 → ℤ) (_ : ∀ i, |c i| ≤ 2) (k : Fin 32)
    (B slack R : ℕ) (_ : B < Q) (_ : slack < R) (_ : 2 ^ 45 + R < Q)
    (_ : (eval32ReQ15 c k : ZMod Q) ^ 2 + (eval32ImQ15 c k : ZMod Q) ^ 2 + (slack : ZMod Q) =
      (B : ZMod Q)),
    eval32SqQ15 c k + (slack : ℤ) = (B : ℤ) ∧ eval32SqQ15 c k ≤ (B : ℤ)) ∧
  (∀ (T : ℕ) (_ : 1 ≤ T) (c : Fin 64 → ℤ) (_ : ∀ i, |c i| ≤ 2)
    (_ : ∀ k : Fin 32, eval32SqQ15 c k ≤ (q15ThresholdSq T : ℤ)) (k : Fin 32),
    ‖spectral_exact c k‖ ≤ (T : ℝ)) ∧
  (∀ (T : ℕ) (_ : 1 ≤ T) (c : Fin 64 → ℤ) (_ : ∀ i, |c i| ≤ 2)
    (k : Fin 32) (_ : ‖spectral_exact c k‖ ≤ (T : ℝ) - 182 / 2 ^ 15),
    eval32SqQ15 c k ≤ (q15ThresholdSq T : ℤ)) ∧
  ((q15ThresholdSq 21 < 3 ^ 25 ∧ q15ThresholdSq 26 < 3 ^ 25 ∧ q15ThresholdSq 27 < 3 ^ 25) ∧
    (q15ThresholdSq 21 < Q ∧ q15ThresholdSq 26 < Q ∧ q15ThresholdSq 27 < Q) ∧
    2 ^ 45 + 3 ^ 25 < Q ∧ 2 ^ 20 < Q ∧
    ∀ cCol aux B : ℕ, (spectral32Rows cCol aux 25 B).length = 864) ∧
  (∀ (env : Env Q) (cCol sCol auxStart numDigits B T : ℕ)
    (_ : 1 ≤ T) (_ : B ≤ q15ThresholdSq T) (_ : B < Q)
    (_ : 2 ^ 45 + 3 ^ numDigits < Q)
    (_ : RowsHold env (quinaryBlockRows cCol sCol))
    (_ : RowsHold env (spectral32Rows cCol auxStart numDigits B)),
    let c := decodeQuinary env cCol
    (∀ j : Fin 64, |c j| ≤ 2) ∧
    (∀ k : Fin 32, ‖spectral_exact c k‖ ≤ (T : ℝ)) ∧
    exactL2OpNorm (negaOfIntCoeffs (q := Q) c) ≤ T) ∧
  (∀ (env : Env Q) (cCol auxStart numDigits B : ℕ)
    (c : Fin 64 → ℤ) (_ : B < 3 ^ numDigits)
    (_ : ∀ k : Fin 32, eval32SqQ15 c k ≤ (B : ℤ))
    (_ : ∀ j : Fin 64, env (cCol + j.val) = ofInt (c j))
    (_ : ∀ k : Fin 32,
      env (auxStart + k.val * (1 + numDigits)) = ofInt (eval32ReQ15 c k ^ 2))
    (_ : ∀ (k : Fin 32) (i : ℕ), i < numDigits →
      env (auxStart + k.val * (1 + numDigits) + 1 + i) =
        Fin.ofNat Q (((B : ℤ) - eval32SqQ15 c k).toNat / 3 ^ i % 3)),
    RowsHold env (spectral32Rows cCol auxStart numDigits B))

theorem spectralQ15GadgetSoundness : SpectralQ15GadgetSoundness :=
  ⟨cosQ15_table_accurate,
   q15_no_wraparound_of_zmod,
   q15_threshold_certified,
   q15_threshold_complete,
   bounded_nonce_q15_rows,
   spectral32Rows_sound,
   spectral32Rows_complete⟩

/-- Both one-nonce gadgets bind the byte-derived challenge, fill all rows under honest advice and lift the F′ specification to a lane transition with all four replayed operator norms bounded by 27 or 21. -/
def FPrimeBoundedNonceContract : Prop :=
  v2SamplerT27B8.BoundedProfile 27 ∧ v2SamplerT21B9.BoundedProfile 21

theorem fPrimeBoundedNonceContract : FPrimeBoundedNonceContract :=
  ⟨v2SamplerT27B8.boundedProfile 27 rfl rfl v2SamplerT27B8_transition,
   v2SamplerT21B9.boundedProfile 21 rfl rfl v2SamplerT21B9_transition⟩

end ProtogaLattice.Tests.ExecSamplerV2

#audit_axioms ProtogaLattice.Math.geom_sum_root_int private_in ProtogaLattice.Foundations.Norms.BoxMoments
#audit_axioms ProtogaLattice.Math.avg_re_pow_even
#audit_axioms ProtogaLattice.Math.avg_re_pow_even_lt
#audit_axioms ProtogaLattice.Math.boxCoeffs_abs_le
#audit_axioms ProtogaLattice.Math.digitMoment_eq
#audit_axioms ProtogaLattice.Math.digitMoment_odd
#audit_axioms ProtogaLattice.Math.digitMoment_even_nonneg
#audit_axioms ProtogaLattice.Math.factorial_mul_digit_nat private_in ProtogaLattice.Foundations.Norms.BoxMoments
#audit_axioms ProtogaLattice.Math.factorial_mul_digitMoment_le
#audit_axioms ProtogaLattice.Math.boxMoment_even_nonneg
#audit_axioms ProtogaLattice.Math.sum_sum_add_pow private_in ProtogaLattice.Foundations.Norms.BoxMoments
#audit_axioms ProtogaLattice.Math.boxMoment_succ
#audit_axioms ProtogaLattice.Math.sum_range_even private_in ProtogaLattice.Foundations.Norms.BoxMoments
#audit_axioms ProtogaLattice.Math.factorial_mul_boxMoment_le
#audit_axioms ProtogaLattice.Math.spectral_root_norm private_in ProtogaLattice.Foundations.Norms.BoxMoments
#audit_axioms ProtogaLattice.Math.spectral_root_pow_64 private_in ProtogaLattice.Foundations.Norms.BoxMoments
#audit_axioms ProtogaLattice.Math.sum_spectral_root_sq_pow private_in ProtogaLattice.Foundations.Norms.BoxMoments
#audit_axioms ProtogaLattice.Math.re_sq_eq private_in ProtogaLattice.Foundations.Norms.BoxMoments
#audit_axioms ProtogaLattice.Math.sum_sq_re_rot_spectral_root
#audit_axioms ProtogaLattice.Math.re_rot_spectral_exact_boxCoeffs
#audit_axioms ProtogaLattice.Math.sum_norm_spectral_exact_pow_le
#audit_axioms ProtogaLattice.Math.mem_boxSpectralAccept
#audit_axioms ProtogaLattice.Math.card_box_digits
#audit_axioms ProtogaLattice.Math.box_spectral_reject_card_mul_le

#audit_axioms ProtogaLattice.Exec.Circuit.cosQ15_near_cosQ30 private_in ProtogaLattice.Implementation.Circuits.Gadgets.SpectralQ15
#audit_axioms ProtogaLattice.Exec.Circuit.cosQ15_abs_le private_in ProtogaLattice.Implementation.Circuits.Gadgets.SpectralQ15
#audit_axioms ProtogaLattice.Exec.Circuit.sinQ15_abs_le private_in ProtogaLattice.Implementation.Circuits.Gadgets.SpectralQ15
#audit_axioms ProtogaLattice.Exec.Circuit.cosQ15_table_accurate
#audit_axioms ProtogaLattice.Exec.Circuit.sum_fin64_even_odd_q15 private_in ProtogaLattice.Implementation.Circuits.Gadgets.SpectralQ15
#audit_axioms ProtogaLattice.Exec.Circuit.cosQ15_sinQ15_pair_symm private_in ProtogaLattice.Implementation.Circuits.Gadgets.SpectralQ15
#audit_axioms ProtogaLattice.Exec.Circuit.paired16_q15_eq_max_eval32
#audit_axioms ProtogaLattice.Exec.Circuit.root_pow_phase_q15 private_in ProtogaLattice.Implementation.Circuits.Gadgets.SpectralQ15
#audit_axioms ProtogaLattice.Exec.Circuit.complex_rounding_error_q15 private_in ProtogaLattice.Implementation.Circuits.Gadgets.SpectralQ15
#audit_axioms ProtogaLattice.Exec.Circuit.q15_spectral_approximation
#audit_axioms ProtogaLattice.Exec.Circuit.approx_q15_norm_sq_eq private_in ProtogaLattice.Implementation.Circuits.Gadgets.SpectralQ15
#audit_axioms ProtogaLattice.Exec.Circuit.q15_threshold_certified
#audit_axioms ProtogaLattice.Exec.Circuit.q15_threshold_complete
#audit_axioms ProtogaLattice.Exec.Circuit.eval32ReQ15_abs_le
#audit_axioms ProtogaLattice.Exec.Circuit.eval32ImQ15_abs_le
#audit_axioms ProtogaLattice.Exec.Circuit.eval32SqQ15_bounds
#audit_axioms ProtogaLattice.Exec.Circuit.q15_no_wraparound_of_zmod
#audit_axioms ProtogaLattice.Exec.Circuit.spectral32Rows_length
#audit_axioms ProtogaLattice.Exec.Circuit.toZ_list_sum private_in ProtogaLattice.Implementation.Circuits.Gadgets.SpectralQ15
#audit_axioms ProtogaLattice.Exec.Circuit.decodeQuinary_spec private_in ProtogaLattice.Implementation.Circuits.Gadgets.SpectralQ15
#audit_axioms ProtogaLattice.Exec.Circuit.toZ_reLinQ15 private_in ProtogaLattice.Implementation.Circuits.Gadgets.SpectralQ15
#audit_axioms ProtogaLattice.Exec.Circuit.toZ_imLinQ15 private_in ProtogaLattice.Implementation.Circuits.Gadgets.SpectralQ15
#audit_axioms ProtogaLattice.Exec.Circuit.wsum_ternary_lt private_in ProtogaLattice.Implementation.Circuits.Gadgets.SpectralQ15
#audit_axioms ProtogaLattice.Exec.Circuit.spectralRootRows_sound private_in ProtogaLattice.Implementation.Circuits.Gadgets.SpectralQ15
#audit_axioms ProtogaLattice.Exec.Circuit.spectral32Rows_sound
#audit_axioms ProtogaLattice.Exec.Circuit.spectral32Rows_q15_of_coeffs
#audit_axioms ProtogaLattice.Exec.Circuit.wsum_ternary_digits private_in ProtogaLattice.Implementation.Circuits.Gadgets.SpectralQ15
#audit_axioms ProtogaLattice.Exec.Circuit.spectral32Rows_complete
#audit_axioms ProtogaLattice.Exec.Circuit.spectralAuxFill_below
#audit_axioms ProtogaLattice.Exec.Circuit.aux_index private_in ProtogaLattice.Implementation.Circuits.Gadgets.SpectralQ15
#audit_axioms ProtogaLattice.Exec.Circuit.spectralAuxFill_square
#audit_axioms ProtogaLattice.Exec.Circuit.spectralAuxFill_digit
#audit_axioms ProtogaLattice.Exec.Circuit.spectral32Rows_fill_complete
#audit_axioms ProtogaLattice.Exec.Circuit.spectralBatch_fill
#audit_axioms ProtogaLattice.Exec.Circuit.spectral32Rows_depends

#audit_axioms ProtogaLattice.Exec.mem_boxQ15Accept
#audit_axioms ProtogaLattice.Exec.boxQ15Accept_subset_spectral

#audit_axioms ProtogaLattice.Exec.five_le_v1 private_in ProtogaLattice.Proofs.Transcript.BoundedNonce
#audit_axioms ProtogaLattice.Exec.boxSpectralAccept_subset_q15
#audit_axioms ProtogaLattice.Exec.boxQ15Accept_card_ge
#audit_axioms ProtogaLattice.Exec.boxQ15Accept_27_card_ge
#audit_axioms ProtogaLattice.Exec.boxQ15Accept_26_card_ge
#audit_axioms ProtogaLattice.Exec.boxQ15ChallengeSet_T
#audit_axioms ProtogaLattice.Exec.challengeOfDigits_mem_boxQ15ChallengeSet
#audit_axioms ProtogaLattice.Exec.boxQ15ChallengeSet_card
#audit_axioms ProtogaLattice.Exec.boxQ15ChallengeSet_opNorm_le
#audit_axioms ProtogaLattice.Exec.card_subtype_pi_const private_in ProtogaLattice.Proofs.Transcript.BoundedNonce
#audit_axioms ProtogaLattice.Exec.card_subtype_add_compl private_in ProtogaLattice.Proofs.Transcript.BoundedNonce
#audit_axioms ProtogaLattice.Exec.nat_card_draws private_in ProtogaLattice.Proofs.Transcript.BoundedNonce
#audit_axioms ProtogaLattice.Exec.nat_card_tables private_in ProtogaLattice.Proofs.Transcript.BoundedNonce
#audit_axioms ProtogaLattice.Exec.nat_card_tables_real private_in ProtogaLattice.Proofs.Transcript.BoundedNonce
#audit_axioms ProtogaLattice.Exec.q5_pos private_in ProtogaLattice.Proofs.Transcript.BoundedNonce
#audit_axioms ProtogaLattice.Exec.card_draws_of_digits_ge
#audit_axioms ProtogaLattice.Exec.floor_draws_ge private_in ProtogaLattice.Proofs.Transcript.BoundedNonce
#audit_axioms ProtogaLattice.Exec.bias_le private_in ProtogaLattice.Proofs.Transcript.BoundedNonce
#audit_axioms ProtogaLattice.Exec.nonceMissCount_eq
#audit_axioms ProtogaLattice.Exec.card_miss_draws_le private_in ProtogaLattice.Proofs.Transcript.BoundedNonce
#audit_axioms ProtogaLattice.Exec.nonce_miss_fraction_le
#audit_axioms ProtogaLattice.Exec.miss_base_nonneg private_in ProtogaLattice.Proofs.Transcript.BoundedNonce
#audit_axioms ProtogaLattice.Exec.pow_block_le private_in ProtogaLattice.Proofs.Transcript.BoundedNonce
#audit_axioms ProtogaLattice.Exec.nonce_miss_lt_of_base private_in ProtogaLattice.Proofs.Transcript.BoundedNonce
#audit_axioms ProtogaLattice.Exec.nonce_honest_failure_thresholds
#audit_axioms ProtogaLattice.Exec.uniform_t27_nonce8_honest_failure_lt
#audit_axioms ProtogaLattice.Exec.uniform_t26_nonce11_honest_failure_lt
#audit_axioms ProtogaLattice.Exec.bounded_nonce_grinding_static_le
#audit_axioms ProtogaLattice.Exec.mem_badDraws
#audit_axioms ProtogaLattice.Exec.card_badDraws_le
#audit_axioms ProtogaLattice.Exec.bounded_nonce_grinding_adaptive_le
#audit_axioms ProtogaLattice.Exec.bounded_nonce_grinding_bits

#audit_axioms ProtogaLattice.Exec.Circuit.five_le_q private_in ProtogaLattice.Proofs.FPrime.ChallengeBind
#audit_axioms ProtogaLattice.Exec.Circuit.toRq_challengeOfDraw_drawDigits
#audit_axioms ProtogaLattice.Exec.Circuit.challengeOfDraw_mem_boxQ15ChallengeSet_iff
#audit_axioms ProtogaLattice.Exec.Circuit.toZ_challenge_columns
#audit_axioms ProtogaLattice.Exec.Circuit.challenge_columns_eq
#audit_axioms ProtogaLattice.Exec.Circuit.challengeBindFC_output
#audit_axioms ProtogaLattice.Exec.Circuit.challengeBindFC_next
#audit_axioms ProtogaLattice.Exec.Circuit.le_challengeCol
#audit_axioms ProtogaLattice.Exec.Circuit.challengeBindFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.challengeBindFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.fprime_challenge_bind_sound
#audit_axioms ProtogaLattice.Exec.Circuit.fprime_challenge_bind_complete
#audit_axioms ProtogaLattice.Exec.Circuit.bounded_nonce_q15_rows
#audit_axioms ProtogaLattice.Exec.Circuit.boundedNonceSeed_eval
#audit_axioms ProtogaLattice.Exec.Circuit.boundedNonceSeed_depends
#audit_axioms ProtogaLattice.Exec.Circuit.boundedNonceProgram_next
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.sampledTranscriptFC_bound
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.boundedTransition
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.boundedProfile
#audit_axioms ProtogaLattice.Exec.Circuit.v2SamplerT27B8_transition
#audit_axioms ProtogaLattice.Exec.Circuit.v2SamplerT21B9_transition

#audit_axioms ProtogaLattice.Tests.ExecSamplerV2.boundedNonceQ15Completeness
#audit_axioms ProtogaLattice.Tests.ExecSamplerV2.boundedNonceGrindingBound
#audit_axioms ProtogaLattice.Tests.ExecSamplerV2.spectralQ15GadgetSoundness
#audit_axioms ProtogaLattice.Tests.ExecSamplerV2.fPrimeBoundedNonceContract
