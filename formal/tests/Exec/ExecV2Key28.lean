import ProtogaLattice.Proofs.IVC.Scheme.Septenary
import ProtogaLattice.Claims.Compression.KeyBinding
import ProtogaLattice.Claims.FPrime.V2Key28
import ProtogaLattice.Claims.FPrime.BoundedNonce
import ProtogaLattice.Claims.IVC.V2Key28Completeness
import ProtogaLattice.Claims.IVC.V2Key28KnowledgeSoundness
import ProtogaLattice.Implementation.Export.Circuits.LanePackageKey28Vectors
import tests.Meta.AxiomAudit

/-! # Rank-16 balanced radix-7 circuit, folding and compressed extraction -/

namespace ProtogaLattice.Tests.ExecV2Key28

open Exec Exec.Circuit Exec.IVC Params Protocols Math
open ProtogaLattice.Compression.Verifier (VerifierData error)

attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
local notation "Q" => v1Modulus

/-- Parameter words, dimensions, interactive errors for the full box and accepted grid and both whole-witness
bounds compared with the externally supplied ceiling. -/
def V2Key28ParamsAndAdps16Gate : Prop :=
  (v2Key28.words = [v1Modulus, 64, 16, 2 ^ 18, 8, 1, 1, 2, 64, 3, 2, 27] ∧
    v2Key28Ternary.words = [v1Modulus, 64, 16, 2 ^ 18, 8, 1, 1, 2, 64, 1, 2, 27] ∧
    4096 ^ 2 = v2Key28.m * v2Key28.N ∧ v2Key28.gammaInf = 24576 ∧ v2Key28Ternary.gammaInf = 8192 ∧
    2 * v2Key28.gammaInf + 1 < 2 ^ 16 ∧
    v2Key28.wholeL2MSIS = ⟨16, 2 ^ 18, 64, v1Modulus, 19747307520⟩ ∧
    v2Key28Ternary.wholeL2MSIS = ⟨16, 2 ^ 18, 64, v1Modulus, 6582435840⟩ ∧
    v2Key28.bNC = 4 ∧ v2Key28.laneProofBits = 5824 * 8 ∧ v2Key28.laneAccElems = 1912 ∧
    RoK.treeSize (v2Key28.laneRoundList 18) = 2 ^ 37 * 3 * 9 ^ 24) ∧
  RoK.knowledgeError (v2Key28.laneRoundList 18) < 1 / 2 ^ 120 ∧
  RoK.knowledgeError (Exec.IVC.Key28.gridRounds (boxQ15ChallengeSet 27 (by decide)).C.card) <
    1 / 2 ^ 120 ∧
  (nonceMissCount (boxQ15ChallengeSet 27 (by decide)).C (2 ^ 8) : ℝ) /
    (Nat.card (Fin (2 ^ 8) → Fin 5 → Fin Q) : ℝ) < 1 / ((2 ^ 128 : ℕ) : ℝ) ∧
  ((2 ^ 8 : ℕ) : ℝ) * ((1 + 1 / 2 ^ 171) * ((1 : ℕ) : ℝ) / 5 ^ 64) ≤
    1 / ((2 ^ 140 : ℕ) : ℝ) ∧
  adps16Ceiling = 83800000000 ∧
  v2Key28.wholeL2MSIS.β < adps16Ceiling ∧ v2Key28Ternary.wholeL2MSIS.β < adps16Ceiling

theorem paramsAndGate : V2Key28ParamsAndAdps16Gate :=
  ⟨v2Key28_parameters, v2Key28_step_knowledgeError_lt, Exec.IVC.Key28.grid_error,
    uniform_t27_nonce8_honest_failure_lt, bounded_nonce_grinding_bits.2, rfl,
    v2Key28_bounds_below_ceiling⟩

/-- For at most 128 claims on the rank-16 lane cube within the lookup and span bounds,
the radix-7 verifier's error per query is at most two to the negative 120. -/
def V2Key28CompressError : Prop :=
  ∀ {ℓz n : ℕ} (A : Matrix (Fin 16) (Fin (2 ^ 18)) (NegaQ Q (2 ^ 6)))
    (L : Fin n → SpanLayout ℓz (2 ^ 18) (2 ^ 6))
    (cs : Fin n → FieldCCS (ZMod Q) (6 + 18) ℓz 4)
    (bound : Fin n → ℕ) (table : Fin n → Bool) (layout : Compress.Layout n)
    (vf : VerifierData (Exec.IVC.Key28.compression A L cs bound table layout)),
    Exec.IVC.Key28.Fits A L cs bound table layout vf → error vf ≤ 1 / 2 ^ 120

theorem compressError : V2Key28CompressError := Claims.KeyBinding.v2Key28_compress_error

/-- Satisfying assignments imply the byte verifier's transition. All four accepted challenges
have Euclidean operator norm at most 27. -/
def V2Key28LaneFPrime : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8),
    (17 ≤ ℓz → Circuit.Key28Claims.Key28Base h8 seed) ∧
    ∀ (B : Block Q 4) (spans : List Span), V2Key28LaneFits h8 B spans →
      let X := v2Key28LaneIVC h8 seed B spans
      Circuit.Key28Claims.Key28Augmented h8 seed B spans ∧
      (v2Key28LaneScheme h8 seed B spans).CircuitSound (v2Key28LaneRelations h8 seed B spans) ∧
      (∀ π a, (Circuit.Key28.encode X π a).length = 5856) ∧
      ∀ x bs U, v2Key28FsVerify X x bs = some U →
        ∃ π a, Circuit.Key28.decode X bs = some (π, a) ∧
          v2SamplerT27B8.HonestRequests 28 (SamplerContract.requestsWith X a x π) a ∧
          SamplerContract.ReplayBound (ℓ₁ := 18) 27
            (Circuit.Key28.replay 18 a (SamplerContract.requestsWith X a x π))

set_option maxRecDepth 20000 in
theorem laneFPrime : V2Key28LaneFPrime := by
  intro ℓz h8 seed
  refine ⟨Claims.FPrime.v2Key28_base h8 seed, ?_⟩
  intro B spans fits X
  refine ⟨Claims.FPrime.v2Key28_augmented h8 seed B spans fits,
    v2Key28Lane_circuitSound h8 seed B spans fits, ?_, ?_⟩
  · exact Claims.FPrime.v2Key28_encode_length X (key28_profile h8 seed B spans)
  · intro x bs U h
    exact (Claims.FPrime.v2Key28FsVerify_bound X x h).2

/-- For a fitting circuit, a valid run of up to 64 steps is accepted when nonce search succeeds at its base and every fold. -/
def V2Key28LaneComplete : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    Key28Complete h8 seed B spans ∧
      (V2Key28LaneFits h8 B spans → B.FitsSpans spans → Key28Terminal h8 seed B spans)

theorem laneComplete : V2Key28LaneComplete := by
  intro ℓz h8 seed B spans
  exact ⟨Claims.IVC.v2Key28Lane_complete h8 seed B spans,
    Claims.IVC.v2Key28Lane_terminal h8 seed B spans⟩

/-- Whole-witness tree extraction and reverse extraction with fold knowledge and closure. -/
def V2Key28LaneKnowledgeSound : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    V2Key28LaneFits h8 B spans → Key28Knowledge h8 seed B spans

theorem laneKnowledgeSound : V2Key28LaneKnowledgeSound := by
  intro ℓz h8 seed B spans fits
  exact ⟨Claims.IVC.v2Key28Lane_extraction _ rfl, fun _ => Claims.IVC.v2Key28Lane_beta,
    v2Key28_bounds_below_ceiling.1, Claims.FPrime.v2SamplerT27B8_transition,
    Claims.IVC.v2Key28Lane_circuitSound h8 seed B spans fits,
    Claims.IVC.v2Key28Lane_knowledgeSound h8 seed B spans fits⟩

/-- The rank-16 layout supports up to 64 runs and 128 claims with the registered rows as minimum sizes. -/
def V2Key28MultiRunLayout : Prop :=
  ∀ {k n : ℕ} (X : Key28.Shape n) (idx : X.idx = binEquiv 6), X.b = 4 → 1 ≤ k → k ≤ 64 →
    ∀ (st : Fin k → Lane.Key28File.Statement) (row : ℕ × ℕ), row ∈ Key28.registeredRows →
    ∀ (commitment prefixes wire : List UInt8) (size : ℕ),
      Key28.ReadyLayout X (Key28.registered st row commitment prefixes size) wire idx ∧
      ∀ steps : Fin k → ℕ, Lane.claimCount steps ≤ 128

theorem multiRunLayout : V2Key28MultiRunLayout := by
  intro k n X idx hb lo hi st row _ commitment prefixes wire size
  exact ⟨Key28.readyLayout_registered_multi X wire idx hb lo hi st row commitment prefixes size,
    fun steps => Key28.claims_le steps hi⟩

#guard
  let steps := fun _ : Fin 64 => 64
  let layout := Key28.registeredLayout 28 steps
  Lane.claimCount steps == 128 && layout.witnessVars == 32 && layout.spanVars == 30

#guard
  let steps := fun _ : Fin 64 => 1
  let layout := Key28.registeredLayout 26 steps
  Lane.claimCount steps == 64 && layout.witnessVars == 30 && layout.spanVars == 0

/-- For any selected run in the kind-15 batch, the split-decider extraction bound holds under opening
knowledge with admission of the chosen simulator, the layout conditions, fold knowledge and closure. -/
def V2Key28LaneCompressedKnowledgeSound : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    V2Key28LaneFits h8 B spans → Key28CompressedKnowledge h8 seed B spans

theorem laneCompressedKnowledgeSound : V2Key28LaneCompressedKnowledgeSound :=
  fun h8 seed B spans fits _ c cfg wire =>
    Claims.IVC.v2Key28Lane_knowledgeSound_compressed h8 seed B spans c cfg wire fits

private def oneBlock : Circuit.Key28.Shape 16 0 4 where
  sponge := Duplex.v1
  params := (Circuit.Key28.profile 0).words
  dk := ⟨[], compile 64 16 4 [], by decide⟩
  lay := spanLayoutC 4 1 64 23 1 []
  layWords := spanWords 1 []
  b := 4
  L := 64
  T := 27
  idx := binEquiv 6
  bits := Protocols.binBits (by decide : 4 + 2 ≤ 2 ^ 3)
  zw := 4
  app := ⟨0, []⟩

#guard Exec.IVC.Key28.NoncesFound oneBlock 0 (fun _ _ _ => 0) [0]

end ProtogaLattice.Tests.ExecV2Key28

#audit_axioms ProtogaLattice.Exec.Circuit.laneChallenges_eq_ops_of_oracle
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.map_boundedStackOps
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.boundedStackOps_depend
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.erase_ops
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.calls_shape
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.decode_eq_some_iff
#audit_axioms ProtogaLattice.Exec.bounded_nonce_four_sequential
#audit_axioms ProtogaLattice.Exec.IVC.Key28.prefix_eq private_in ProtogaLattice.Proofs.IVC.Scheme.Key28Prover
#audit_axioms ProtogaLattice.Exec.IVC.Key28.replay_prefix private_in ProtogaLattice.Proofs.IVC.Scheme.Key28Prover
#audit_axioms ProtogaLattice.Exec.IVC.Key28.finalCheck_running
#audit_axioms ProtogaLattice.Exec.IVC.Key28.readyLayout_registered_multi
#audit_axioms ProtogaLattice.Exec.IVC.Key28.claims_le
#audit_axioms ProtogaLattice.Exec.Septenary.product_eq private_in ProtogaLattice.Proofs.IVC.Scheme.Septenary
#audit_axioms ProtogaLattice.Exec.Septenary.inv7_divisible
#audit_axioms ProtogaLattice.Exec.Septenary.inv7_candidates
#audit_axioms ProtogaLattice.Exec.Septenary.inv7_centre
#audit_axioms ProtogaLattice.Exec.Septenary.septenary_step
#audit_axioms ProtogaLattice.Exec.Septenary.inv7Test_iff
#audit_axioms ProtogaLattice.Exec.Septenary.wordProduct_eq
#audit_axioms ProtogaLattice.Exec.Septenary.wordTest_eq
#audit_axioms ProtogaLattice.Exec.Septenary.wordTest_candidate
#audit_axioms ProtogaLattice.Exec.Septenary.inv7_select
#audit_axioms ProtogaLattice.Exec.Septenary.septenary_balDigits

#audit_axioms ProtogaLattice.Exec.Circuit.Key28Claims.v2Key28_augmented
#audit_axioms ProtogaLattice.Exec.Circuit.Key28Claims.v2Key28_base

#audit_axioms ProtogaLattice.Export.LanePackageKey28.xc_eq

#audit_axioms ProtogaLattice.Exec.Circuit.Key28.circuit_eq

#audit_axioms ProtogaLattice.Exec.Circuit.Key28.lanePubSize_linked_key28
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.gadget_sized
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.transcript_sized
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.verifier_sized
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.sized

#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.read_agree
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.transcript_pre
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.verifier_pre
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.fold_pre
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.fPrime_pre

#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.AuxBelow.mono
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.absorbs_depend
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.transcript_depends
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.verifier_depends
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.fold_depends
#audit_axioms ProtogaLattice.Exec.Circuit.SamplerContract.fPrime_depends

#audit_axioms ProtogaLattice.Exec.Circuit.v2Key28_chainApp_fits
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.depends
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.transition
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.nonce_read
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.first_read
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.pre_with_slots
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.pre_from_eval
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.pre
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.dimensions
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.block_zi
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.witness_step
#audit_axioms ProtogaLattice.Exec.Circuit.v2Key28_fprime_sound
#audit_axioms ProtogaLattice.Exec.Circuit.v2Key28_fprime_encodes
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.reach
#audit_axioms ProtogaLattice.Exec.Circuit.v2Key28_radix_encoding
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.baseTransition
#audit_axioms ProtogaLattice.Exec.Circuit.v2Key28_fprime_base

#audit_axioms ProtogaLattice.Exec.IVC.Key28.error_withForm
#audit_axioms ProtogaLattice.Exec.IVC.Key28.error_le

#audit_axioms ProtogaLattice.Exec.IVC.Key28.grid_error
#audit_axioms ProtogaLattice.Exec.IVC.Key28.grid_card
#audit_axioms ProtogaLattice.Exec.IVC.Key28.beta_le
#audit_axioms ProtogaLattice.Exec.IVC.Key28.extraction

#audit_axioms ProtogaLattice.Exec.IVC.Key28.fresh_write
#audit_axioms ProtogaLattice.Exec.IVC.Key28.running_bound
#audit_axioms ProtogaLattice.Exec.IVC.Key28.transition
#audit_axioms ProtogaLattice.Exec.IVC.Key28.sound
#audit_axioms ProtogaLattice.Exec.IVC.Key28.complete_on
#audit_axioms ProtogaLattice.Exec.IVC.v2Key28Lane_circuitSound
#audit_axioms ProtogaLattice.Exec.IVC.v2Key28Lane_run
#audit_axioms ProtogaLattice.Exec.IVC.v2Key28Lane_reverse
#audit_axioms ProtogaLattice.Exec.IVC.v2Key28Lane_terminal
#audit_axioms ProtogaLattice.Exec.IVC.v2Key28Lane_complete
#audit_axioms ProtogaLattice.Exec.IVC.v2Key28Lane_knowledgeSound
#audit_axioms ProtogaLattice.Exec.IVC.v2Key28Lane_knowledgeSound_compressed

#audit_axioms ProtogaLattice.Params.v2Key28_bounds_below_ceiling
#audit_axioms ProtogaLattice.Exec.Compress.Lane.error_le_key28
#audit_axioms ProtogaLattice.Exec.Compress.Lane.v2Key28_compress_error_128

#audit_axioms ProtogaLattice.Params.v2Key28_parameters
#audit_axioms ProtogaLattice.Params.v2Key28_step_knowledgeError_lt

#audit_axioms ProtogaLattice.Tests.ExecV2Key28.paramsAndGate
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.compressError
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.laneFPrime
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.laneComplete
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.laneKnowledgeSound
#audit_axioms ProtogaLattice.Tests.ExecV2Key28.laneCompressedKnowledgeSound
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.advice_sound
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.circuit_valid
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.decode_encode
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.fprime_valid
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.gadget_pass
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.honest_initial
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.inputStatement_pos
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.passes_iff
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.replay_bound
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.replay_eq
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.stmt_eval
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.transcript_valid
#audit_axioms ProtogaLattice.Exec.Circuit.Key28.valid_read
#audit_axioms ProtogaLattice.Exec.Circuit.q15Passes_iff
#audit_axioms ProtogaLattice.Exec.Circuit.v2Key28FsVerify_bound
#audit_axioms ProtogaLattice.Exec.Circuit.v2Key28FsVerify_encode
#audit_axioms ProtogaLattice.Exec.Compress.Lane.cells_laneEntryBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.claim_ringsBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.claim_soundBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.form_evalABase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.form_evalKBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshCheck_truthBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshRowBase_binEquiv
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshTruthBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshTruthBase_final
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshTruthBase_start
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshBase_valid
#audit_axioms ProtogaLattice.Exec.Compress.Lane.laneFormBase_point
#audit_axioms ProtogaLattice.Exec.Compress.Lane.laneRowsBase_val
#audit_axioms ProtogaLattice.Exec.Compress.Lane.matrixSpec_laneVerifierBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.mle_freshRowBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.right_commitBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.right_evalABase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.right_evalKBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.ringLeft_commitBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.ringLeft_evalABase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.ringLeft_evalKBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.runRowsBase_entry
#audit_axioms ProtogaLattice.Exec.Compress.Lane.runRowsBase_rows
#audit_axioms ProtogaLattice.Exec.IVC.Key28.advance_ready
#audit_axioms ProtogaLattice.Exec.IVC.Key28.adversary_steps
#audit_axioms ProtogaLattice.Exec.IVC.Key28.challenges_eq
#audit_axioms ProtogaLattice.Exec.IVC.Key28.fold_complete
#audit_axioms ProtogaLattice.Exec.IVC.Key28.fold_ready
#audit_axioms ProtogaLattice.Exec.IVC.Key28.frame_advice
#audit_axioms ProtogaLattice.Exec.IVC.Key28.freshTree_of_whole
#audit_axioms ProtogaLattice.Exec.IVC.Key28.fresh_of_tree
#audit_axioms ProtogaLattice.Exec.IVC.Key28.fresh_read
#audit_axioms ProtogaLattice.Exec.IVC.Key28.gate_bound
#audit_axioms ProtogaLattice.Exec.IVC.Key28.nc7_bound
#audit_axioms ProtogaLattice.Exec.IVC.Key28.premises
#audit_axioms ProtogaLattice.Exec.IVC.Key28.ready_transition
#audit_axioms ProtogaLattice.Exec.IVC.Key28.run_ready
#audit_axioms ProtogaLattice.Exec.IVC.Key28.start_ready
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RadixCompressSetup.clear_of_layout
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RadixCompressSetup.game_avoids
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RadixCompressSetup.game_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RadixCompressSetup.game_ends
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RadixCompressSetup.sound
#audit_axioms ProtogaLattice.Exec.IVC.Lane.radixFreshOK_of
#audit_axioms ProtogaLattice.Exec.IVC.key28_clear
#audit_axioms ProtogaLattice.Exec.IVC.key28_decider
#audit_axioms ProtogaLattice.Exec.IVC.key28_encodes
#audit_axioms ProtogaLattice.Exec.IVC.key28_link
#audit_axioms ProtogaLattice.Exec.IVC.key28_profile
#audit_axioms ProtogaLattice.Exec.IVC.key28_transition
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.toRq_entryCBase
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.toRq_rowValCBase
#audit_axioms ProtogaLattice.Exec.freshRelLane_of_honestBase
#audit_axioms ProtogaLattice.Exec.laneDecideBase_iff
#audit_axioms ProtogaLattice.Exec.laneInitAcc_validBase
#audit_axioms ProtogaLattice.Exec.toLaneAcc_laneOut_honestBase
#audit_axioms ProtogaLattice.Exec.toMv_laneVPolyBase
#audit_axioms ProtogaLattice.Exec.toRq_laneRowsCBase
#audit_axioms ProtogaLattice.Exec.toRq_laneValCBase
#audit_axioms ProtogaLattice.Exec.toSpec_laneHonestClaimsCBase
#audit_axioms ProtogaLattice.Exec.toSpec_laneScCBase
#audit_axioms ProtogaLattice.Exec.toZ_pubZCBase
#audit_axioms ProtogaLattice.Exec.IVC.key28_transfer
#audit_axioms ProtogaLattice.Exec.IVC.Key28.terminal
#audit_axioms ProtogaLattice.Exec.IVC.Key28.terminal_for

#audit_axioms ProtogaLattice.Tests.ExecV2Key28.multiRunLayout
#audit_axioms ProtogaLattice.Exec.Compress.Lane.claimCheck_honestBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.claims_completeBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.claims_decideBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.claims_soundBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.compress_soundBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.countsNonzero_paramsBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.entryCellsBase_three
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshBase_zero
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshCCSTableBase_three
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshCheck_honestBase
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshRowBase_three
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshTablesBase_three
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshZBase_three
#audit_axioms ProtogaLattice.Exec.Compress.Lane.honestValuesBase_three
#audit_axioms ProtogaLattice.Exec.Compress.Lane.laneFormBase_three
#audit_axioms ProtogaLattice.Exec.Compress.Lane.laneRowsBase_three
#audit_axioms ProtogaLattice.Exec.Compress.Lane.laneVerifierBase_three
#audit_axioms ProtogaLattice.Exec.Compress.Lane.paramsBase_three
#audit_axioms ProtogaLattice.Exec.Compress.Lane.runRowsBase_three
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.Premises.toRadix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.game_three
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RadixCompressSetup.clear_of_checks
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RadixCompressSetup.complete
#audit_axioms ProtogaLattice.Exec.IVC.Lane.radixFreshOK_spec
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.colDigCBase_three
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.colDigC_eqBase
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.colValCBase_three
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.entryCBase_three
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.rowValCBase_three
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.rowValC_eq_mulVecRingBase
#audit_axioms ProtogaLattice.Exec.LaneLayoutC.rowVal_foldrBase
#audit_axioms ProtogaLattice.Exec.laneDecideBase_three
#audit_axioms ProtogaLattice.Exec.laneDecide_initBase
#audit_axioms ProtogaLattice.Exec.laneHonestClaimsCBase_three
#audit_axioms ProtogaLattice.Exec.laneRowsCBase_three
#audit_axioms ProtogaLattice.Exec.laneScCBase_three
#audit_axioms ProtogaLattice.Exec.laneValCBase_three
#audit_axioms ProtogaLattice.Exec.pubZCBase_three
