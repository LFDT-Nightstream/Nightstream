import ProtogaLattice.Claims.FPrime.V2Key28
import ProtogaLattice.Claims.IVC.V2Key28KnowledgeSoundness
import ProtogaLattice.Implementation.Export.Circuits.LanePackageKey28Vectors
import tests.Exec.ExecCompressionBinding
import tests.Meta.AxiomAudit

/-! # Rank-16 balanced radix-7 circuit, folding and compressed extraction -/

namespace ProtogaLattice.Tests.ExecV2Key28

open Exec Exec.Circuit Exec.IVC Params Protocols Math
open ProtogaLattice.Compression.Verifier (VerifierData error)
open ExecCompressionBinding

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

theorem compressError : V2Key28CompressError := Exec.IVC.Key28.error_le

/-- Fitting blocks give sound transitions and honest encodings. The reference block fits
at 17 column variables and its base step round-trips on the lane cube. -/
def V2Key28LaneFPrime : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8),
    (17 ≤ ℓz → Claims.FPrime.Key28Base h8 seed) ∧
    ∀ (B : Block Q 4) (spans : List Span), V2Key28LaneFits h8 B spans →
      Claims.FPrime.Key28Augmented h8 seed B spans

theorem laneFPrime : V2Key28LaneFPrime :=
  fun h8 seed => ⟨Claims.FPrime.v2Key28_base h8 seed, Claims.FPrime.v2Key28_augmented h8 seed⟩

/-- Up to 64 valid fresh inputs with honest nonce draws fold from zero within the LogUp bound. -/
def V2Key28LaneComplete : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    Exec.IVC.Key28.Complete (v2Key28LaneIVC h8 seed B spans) ∧ Key28Terminal h8 seed B spans

theorem laneComplete : V2Key28LaneComplete := Claims.IVC.v2Key28Lane_complete

/-- Whole-witness tree extraction and reverse extraction with fold knowledge and closure. -/
def V2Key28LaneKnowledgeSound : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    V2Key28LaneFits h8 B spans → Key28Knowledge h8 seed B spans

theorem laneKnowledgeSound : V2Key28LaneKnowledgeSound := Claims.IVC.v2Key28Lane_knowledgeSound

/-- VK2 binding, wire-kind separation and the split-decider extraction bound under opening
knowledge, verifier shape and matrix hypotheses, fold knowledge and closure. -/
def V2Key28LaneCompressedKnowledgeSound : Prop :=
  CompressionKeyV2Binding ∧ FreshOnlyWireKindSeparation ∧
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    V2Key28LaneFits h8 B spans → Key28CompressedKnowledge h8 seed B spans

theorem laneCompressedKnowledgeSound : V2Key28LaneCompressedKnowledgeSound :=
  ⟨compressionKeyV2Binding, freshOnlyWireKindSeparation, Claims.IVC.v2Key28Lane_knowledgeSound_compressed⟩

end ProtogaLattice.Tests.ExecV2Key28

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
#audit_axioms ProtogaLattice.Exec.IVC.Key28.transfer

#audit_axioms ProtogaLattice.Exec.IVC.Key28.grid_error
#audit_axioms ProtogaLattice.Exec.IVC.Key28.grid_card
#audit_axioms ProtogaLattice.Exec.IVC.Key28.beta_le
#audit_axioms ProtogaLattice.Exec.IVC.Key28.extraction

#audit_axioms ProtogaLattice.Exec.IVC.Key28.fresh_write
#audit_axioms ProtogaLattice.Exec.IVC.Key28.output_hash
#audit_axioms ProtogaLattice.Exec.IVC.Key28.running_bound
#audit_axioms ProtogaLattice.Exec.IVC.Key28.transition
#audit_axioms ProtogaLattice.Exec.IVC.Key28.sound
#audit_axioms ProtogaLattice.Exec.IVC.Key28.complete
#audit_axioms ProtogaLattice.Exec.IVC.v2Key28Lane_circuitSound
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
