import ProtogaLattice.Implementation.Circuits.Lane.OutputColumns
import ProtogaLattice.Implementation.Folding.Lane.Computation.RadixLayout
import ProtogaLattice.Proofs.Folding.Lane.WholeL2Extract
import ProtogaLattice.Proofs.FPrime.SamplerHook
import ProtogaLattice.Spec.Compression.ProfileFamily
import tests.Meta.AxiomAudit

/-!
# Balanced spans, whole-witness extraction, challenge sampling and compression schedules
-/

namespace ProtogaLattice.Tests.ExecGroundwork

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.RoK ProtogaLattice.Exec ProtogaLattice.Exec.Circuit
open scoped Matrix

local notation "Q" => Params.v1Modulus

/-- Odd balanced spans encode fitting CCS solutions at digit bound B, agree with ternary at base three and require exactly 23 base-seven digits for the v1 field. -/
def RadixSpanLayout : Prop :=
  (∀ {q D ℓz m ℓn s κ radix B : ℕ} [Fact q.Prime] [NeZero q]
      {R : Type} [CommRing R] [Algebra (ZMod q) R] (cr : CoeffRep q R D) (N : NormModel R),
    radix = 2 * B + 1 →
    (∀ x b, N.norm x ≤ b ↔ ∀ i : Fin D, cabs ((cr.rep x).coeff i) ≤ b) →
    ∀ (L : SpanLayout ℓz m D) (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) ℓn ℓz s)
      (P : Finset (Fin ℓz → Bool)) (x z : (Fin ℓz → Bool) → ZMod q),
    z (fun _ => false) = 1 → (∀ c ∈ P, z c = x c) → cs.Sat z →
    (∀ c, c ∉ P → c ≠ (fun _ => false) →
      (z c).valMinAbs.natAbs ≤ B * ∑ i ∈ range (L.width c), radix ^ i) →
    ∃ w, pubSubst P x (decodeLane cr (L.toLayoutBase radix q) w) = z ∧
      CCSFreshRelLane cr N A (L.toLayoutBase radix q) cs P x B (A *ᵥ w) w) ∧
  (∀ {q ℓz m N : ℕ} [Fact q.Prime] (L : LaneLayoutC ℓz m N),
    L.span.toLayoutBase 3 q = L.span.toLayout q ∧
    L.weightAtBase (q := q) 3 = L.weightAt ∧ L.decodeAtBase (q := q) 3 = L.decodeAt ∧
    L.encodeLaneCBase (q := q) 3 = L.encodeLaneC ∧
    ∀ (b : ℕ) (z : Fin (2 ^ ℓz) → Fin q) (c : Fin ℓz → Bool),
      c ≠ (fun _ => false) → 1 ≤ L.span.width c →
      L.decodeLaneCBase b (L.encodeLaneCBase b z) (binEquiv ℓz c) = z (binEquiv ℓz c)) ∧
  Q < 7 ^ 23 ∧ 7 ^ 22 < Q ∧ (Q - 1) / 2 ≤ 3 * ∑ i ∈ range 23, 7 ^ i ∧
    3 * ∑ i ∈ range 22, 7 ^ i < (Q - 1) / 2

theorem radixSpanLayout : RadixSpanLayout := by
  refine ⟨?_, ?_, modulus_lt_seven_pow_23, seven_pow_22_lt_modulus, base_seven_reach_23,
    base_seven_short_22⟩
  · intro q D ℓz m ℓn s κ radix B _ _ R _ _ cr N hr hN L A cs P x z hz hx sat fit
    exact exists_ccsFreshLane_base cr hr hN L A cs P x hz hx sat fit
  · intro q ℓz m N _ L
    exact ⟨L.span.toLayoutBase_three q, L.weightAtBase_three, L.decodeAtBase_three,
      L.encodeLaneCBase_three, L.decodeLaneCBase_encodeLaneCBase⟩

open ProtogaLattice.Compression.Lib in
/-- A balanced, pole-free LogUp check covering all coefficients outside its bad set bounds the leaf, and an accepting lane tree with unit challenge differences gives whole-witness MSIS bounds at each extraction depth. -/
def WholeL2LogUpExtraction : Prop :=
  (∀ {m γ L N T : ℕ} (w : Fin m → NegaQ Q 64)
      (cells table mult : ℕ → ZMod Q) (τ : Fin L → ZMod Q),
    (∀ j i, ∃ x < N, cells x = Nega.cf (ZMod Q) 64 (w j) i) →
    (∀ a < T, (table a).valMinAbs.natAbs ≤ γ) →
    (∀ n : ℕ, 0 < n → n ≤ N → (n : ZMod Q) ≠ 0) →
    τ ∉ lookupBad L N T cells table mult →
    (∀ k, (∀ y < N, τ k ≠ cells y) ∧ ∀ a < T, τ k ≠ table a) →
    (∀ k, ∑ y ∈ range N, 1 / (τ k - cells y) = ∑ a ∈ range T, mult a / (τ k - table a)) →
    LeafInfBound γ w ∧ wholeVecL2Real w ≤ (γ : ℝ) * Real.sqrt (64 * (m : ℝ))) ∧
  ∀ {E : Type} [Field E] [Algebra (ZMod Q) E] {ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t γ : ℕ}
    (C : LaneChain Q (NegaQ Q 64) E 64 ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)
    (Ch : ChallengeSet exactL2NormModel)
    (st : List (StackTuple (NegaQ Q 64) E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) →
      StackPick (NegaQ Q 64) E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂),
    C.cr = negaCoeffRep Q 64 → 1 ≤ C.b → 64 ≤ M → ν ≤ 2 ^ t →
    C.grid ⊆ Ch.C → ν ≤ #C.grid → t + 1 ≤ #C.grid → 3 ≤ #C.S →
    max (2 * C.b) (C.cs.degree + 1) < #C.S → C.ValidStrategy st →
    ∀ {L : ℕ} (tr : LaneTree Q (NegaQ Q 64) E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t L)
      (h) (inst : StackAccInst (NegaQ Q 64) E κ (ℓ₀ + ℓ₁) s 64 ν t),
      AcceptsWithLeafBound C (LeafInfBound γ) inst tr →
      CollOKWholeL2 C st (fun j => 6 * (Ch.T : ℝ) *
        ((γ : ℝ) + (j : ℝ) * (Ch.T : ℝ) * ((C.b - 1 : ℕ) : ℝ)) * Real.sqrt (64 * (m : ℝ))) h inst tr

theorem wholeL2LogUpExtraction : WholeL2LogUpExtraction := by
  constructor
  · intro m γ L N T w cells table mult τ covers bound count good noPole balanced
    have leaf := leafInfBound_of_logUp w cells table mult τ covers bound count good noPole balanced
    exact ⟨leaf, wholeVecL2Real_le_of_infNorm w leaf⟩
  · intro E _ _ ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t γ C Ch st cr hb hM hn grid hσ hα h3 hd valid L tr h inst accepted
    exact (wholeL2_lane_chain_extract_of_linf_leaf C cr hb hM hn Ch grid hσ hα h3 hd valid tr h inst accepted).1

/-- The DR-023 compact sampler needs no auxiliary columns, fills every row and returns the byte-derived challenge with Euclidean operator bound 128 and unit differences. -/
def FPrimeSamplerContractV1 : Prop :=
  v1SamplerContract.auxWidth = 0 ∧ v1SamplerContract.opNormBound = 128 ∧
  (∀ a ∈ v1SamplerContract.challenges.C, ∀ b ∈ v1SamplerContract.challenges.C,
    a ≠ b → IsUnit (a - b)) ∧
  ∀ (ys : List (Lin Q)) (m : ℕ) (env : Env Q),
    let g := v1SamplerContract.gadget ys Fin.elim0
    let ops := g.main.ops m
    g = chalNFC .seventhPower le_rfl ys ∧
    (g.Spec m env → let c := (g.main.output m).eval env
                    c = sampleChallenge Q 64 (drawBytes (ys.map (·.eval env))) ∧
                      exactL2OpNorm (RqC.toRq c) ≤ 128) ∧
    ((∀ y ∈ ys, y.DependsBelow m) →
      AgreesOutside env (fill ops env) m (width ops) ∧ RowsHold (fill ops env) (rows ops))

theorem fPrimeSamplerContractV1 : FPrimeSamplerContractV1 :=
  ⟨v1SamplerContract_no_aux, v1SamplerContract_bound, v1SamplerContract.challenges.isUnit_sub,
    fun ys m env => ⟨rfl, v1SamplerContract_sound ys m env, v1SamplerContract_complete ys m env⟩⟩

open ProtogaLattice.Exec.IVC.Lane CompressedArgument CompressedPrefix

/-- The 30-variable family uses five row variables and 25 key rounds and gives exactly the registered profile and round checks for every argument. -/
def ProfileFamilyV1 : Prop :=
  v1Key30Family.keyVars = 30 ∧ v1Key30Family.rowVars = 5 ∧ v1Key30Family.keyRounds = 25 ∧
  v1Key30Family.catalog = CompressedProfile.catalog ∧
  (∀ {k : ℕ} {steps : Fin k → ℕ} {valid : Bytes → Bool} (row : ℕ × ℕ) (arg : Argument steps valid),
    v1Key30Family.check row arg = CompressedProfile.check row arg) ∧
  ∀ {k : ℕ} (st : Fin k → Statement) (valid : Bytes → Bool) (row : ℕ × ℕ)
    (arg : Argument (Statement.steps ∘ st) valid),
    v1Key30Family.roundCounts row arg = ScheduledFile.roundCounts st valid row arg

theorem profileFamilyV1 : ProfileFamilyV1 :=
  ⟨rfl, rfl, rfl, rfl, @ScheduleFamily.v1_check, fun st _ => ScheduleFamily.v1_roundCounts st⟩

end ProtogaLattice.Tests.ExecGroundwork

#audit_axioms ProtogaLattice.Math.spectral_diff_linf_exact_invertible_bound
#audit_axioms ProtogaLattice.Math.root_pow_phase private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.complex_rounding_error private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.spectral_approximation
#audit_axioms ProtogaLattice.Math.cosQ50_certificate private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.cos_phase_mod private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.cos_half_angle_interval private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.cosQ50_step private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.cosQ50_accurate private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.cosQ30_accurate private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.spectral_cos_q30_table_accurate
#audit_axioms ProtogaLattice.Math.spectral_concrete_table_spectral_error
#audit_axioms ProtogaLattice.Math.spectral_threshold_15_certified
#audit_axioms ProtogaLattice.Math.box2_difference_isUnit
#audit_axioms ProtogaLattice.Math.oddRoot64_pow_64 private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.oddRoot64_mul_conj private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.oddRoot64_orthogonality private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.oddRoot64_parseval
#audit_axioms ProtogaLattice.Math.sum_negaSign_oddRoot64 private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.negaIntConv_eval_oddRoot64
#audit_axioms ProtogaLattice.Math.oddRoot64_eval_upper_half private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.integer_spectral_l2_sq_bound
#audit_axioms ProtogaLattice.Math.negaL2Sq_nonneg
#audit_axioms ProtogaLattice.Math.negaL2Norm_nonneg
#audit_axioms ProtogaLattice.Math.abs_valMinAbs_intCast_le private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.modular_spectral_l2_bound
#audit_axioms ProtogaLattice.Math.negaL2Norm_add_le
#audit_axioms ProtogaLattice.Math.spectral_exact_sub_le private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.euclidean_rewind_collision
#audit_axioms ProtogaLattice.Math.valMinAbs_neg_v1
#audit_axioms ProtogaLattice.Math.negaL2Norm_zero private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.negaL2Norm_neg private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.euclideanNorm_zero private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.euclideanNorm_neg private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.euclideanNorm_add_le private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.negaOfIntCoeffs_valMinAbs
#audit_axioms ProtogaLattice.Math.euclideanNorm_mul_le_of_spectral private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.spectral_root_norm_eq_one private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.spectral_exact_norm_le_bound
#audit_axioms ProtogaLattice.Math.inducedOpNorm_set_nonempty private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.inducedOpNorm_mul_spec private_in ProtogaLattice.Foundations.Norms.Spectral
#audit_axioms ProtogaLattice.Math.euclideanNorm_le_of_coeff_bound
#audit_axioms ProtogaLattice.Math.inducedOpNorm_le_of_spectral
#audit_axioms ProtogaLattice.Math.wholeVecL2Sq_nonneg
#audit_axioms ProtogaLattice.Math.wholeVecL2Real_nonneg
#audit_axioms ProtogaLattice.Math.wholeVecL2Real_sq
#audit_axioms ProtogaLattice.Math.wholeVecL2Sq_zero
#audit_axioms ProtogaLattice.Math.wholeVecL2Real_zero
#audit_axioms ProtogaLattice.Math.wholeVecL2Norm_zero
#audit_axioms ProtogaLattice.Math.negaL2Sq_neg private_in ProtogaLattice.Foundations.Norms.WholeWitnessL2
#audit_axioms ProtogaLattice.Math.wholeVecL2Sq_neg
#audit_axioms ProtogaLattice.Math.wholeVecL2Real_neg
#audit_axioms ProtogaLattice.Math.wholeVecL2Norm_neg
#audit_axioms ProtogaLattice.Math.wholeVecL2Real_add_le
#audit_axioms ProtogaLattice.Math.wholeVecL2Real_sub_le
#audit_axioms ProtogaLattice.Math.wholeVecL2Norm_add_le
#audit_axioms ProtogaLattice.Math.wholeVecL2Norm_sub_le
#audit_axioms ProtogaLattice.Math.wholeVecL2Sq_smul_le_of_spectral
#audit_axioms ProtogaLattice.Math.wholeVecL2Real_smul_le_of_spectral
#audit_axioms ProtogaLattice.Math.wholeVecL2Norm_smul_le_of_spectral
#audit_axioms ProtogaLattice.Math.exactL2OpNorm_set_nonempty private_in ProtogaLattice.Foundations.Norms.WholeWitnessL2
#audit_axioms ProtogaLattice.Math.exactL2OpNorm_mul_real_le
#audit_axioms ProtogaLattice.Math.exactL2OpNorm_le_of_spectral
#audit_axioms ProtogaLattice.Math.wholeVecL2Real_smul_le
#audit_axioms ProtogaLattice.Math.wholeVecL2Norm_smul_le
#audit_axioms ProtogaLattice.Math.exactL2OpNorm_one_le
#audit_axioms ProtogaLattice.Math.exactL2OpNorm_add_le
#audit_axioms ProtogaLattice.Math.exactL2OpNorm_neg
#audit_axioms ProtogaLattice.Math.exactL2OpNorm_mul_le
#audit_axioms ProtogaLattice.Math.negaL2Norm_le_wholeVecL2Real
#audit_axioms ProtogaLattice.Math.exactL2NormModel_vecNorm_le_of_wholeVecL2Real
#audit_axioms ProtogaLattice.Math.exactL2NormModel_vecNorm_le_wholeVecL2Norm
#audit_axioms ProtogaLattice.Math.wholeVecL2Real_le_of_exactL2_vecNorm
#audit_axioms ProtogaLattice.Math.wholeVecL2Real_le_of_support_coeff_bound
#audit_axioms ProtogaLattice.Math.wholeVecL2Real_le_of_infNorm
#audit_axioms ProtogaLattice.Math.wholeL2_binding_collision
#audit_axioms ProtogaLattice.Math.wholeL2_weakOpening_collision
#audit_axioms ProtogaLattice.Math.wholeL2_affine_msis
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.toZ_weightCBase
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.toZ_decodeLaneCBase
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.coeff_encodeLaneCBase_lane
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.decodeLaneCBase_encodeLaneCBase
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.infNorm_encodeLaneCBase_le
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.encodeLaneCBase_fresh
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.weightAtBase_three
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.weightCBase_three
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.decodeAtBase_three
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.encodeLaneCBase_three
#audit_axioms ProtogaLattice.Exec.Circuit.v1_challenge_norm
#audit_axioms ProtogaLattice.Exec.Circuit.draw_mem_challenges private_in ProtogaLattice.Proofs.FPrime.SamplerHook
#audit_axioms ProtogaLattice.Exec.Circuit.v1SamplerContract_bound
#audit_axioms ProtogaLattice.Exec.Circuit.v1SamplerContract_no_aux
#audit_axioms ProtogaLattice.Exec.Circuit.v1SamplerContract_sound
#audit_axioms ProtogaLattice.Exec.Circuit.v1SamplerContract_complete
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.replay_v1
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.sampledTranscriptFC_v1
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.sampledTranscriptFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.replay_requests_v1
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.verify_v1
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.sampledVerifierFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.fPrimeFC_v1
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.foldStepFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.transition
#audit_axioms ProtogaLattice.Protocols.SpanLayout.toLayoutBase_three
#audit_axioms ProtogaLattice.Protocols.SpanLayout.decodeLane_span_base
#audit_axioms ProtogaLattice.Protocols.SpanLayout.fits_of_le_base
#audit_axioms ProtogaLattice.Protocols.SpanLayout.exists_encodeLane_base
#audit_axioms ProtogaLattice.Protocols.exists_ccsFreshLane_base
#audit_axioms ProtogaLattice.Protocols.modulus_lt_seven_pow_23
#audit_axioms ProtogaLattice.Protocols.seven_pow_22_lt_modulus
#audit_axioms ProtogaLattice.Protocols.base_seven_reach_23
#audit_axioms ProtogaLattice.Protocols.base_seven_short_22
#audit_axioms ProtogaLattice.Protocols.freshNC_coeff_bound
#audit_axioms ProtogaLattice.Protocols.freshNC_imp_vecNorm_scaled
#audit_axioms ProtogaLattice.Protocols.lane_step_tree_extract_split
#audit_axioms ProtogaLattice.Protocols.lane_step_tree_extract_scaled
#audit_axioms ProtogaLattice.Protocols.LaneChain.extract_fold_scaled private_in ProtogaLattice.Proofs.Folding.Lane.WholeL2Extract
#audit_axioms ProtogaLattice.Protocols.LaneChain.extract_scaled
#audit_axioms ProtogaLattice.Protocols.bindCollision_wholeVecL2Real_le private_in ProtogaLattice.Proofs.Folding.Lane.WholeL2Extract
#audit_axioms ProtogaLattice.Protocols.wholeL2_lane_chain_extract_support
#audit_axioms ProtogaLattice.Protocols.wholeL2_lane_chain_extract
#audit_axioms ProtogaLattice.Protocols.accepts_iff_leafInfBound
#audit_axioms ProtogaLattice.Protocols.leafInfBound_of_logUp
#audit_axioms ProtogaLattice.Protocols.wholeL2_lane_chain_extract_of_linf_leaf
#audit_axioms ProtogaLattice.Exec.IVC.Lane.ScheduleFamily.v1_check
#audit_axioms ProtogaLattice.Exec.IVC.Lane.ScheduleFamily.v1_roundCounts
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.isUnit_sub
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.sound_bound
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.complete
#audit_axioms ProtogaLattice.Tests.ExecGroundwork.radixSpanLayout
#audit_axioms ProtogaLattice.Tests.ExecGroundwork.wholeL2LogUpExtraction
#audit_axioms ProtogaLattice.Tests.ExecGroundwork.fPrimeSamplerContractV1
#audit_axioms ProtogaLattice.Tests.ExecGroundwork.profileFamilyV1
#audit_axioms ProtogaLattice.Exec.Circuit.FreshOutputFields.fold_block_of
#audit_axioms ProtogaLattice.Exec.Circuit.FreshOutputFields.hash_forms_of
#audit_axioms ProtogaLattice.Exec.Circuit.FreshOutputFields.output_block_of
