import Mathlib.Data.Fintype.CardEmbedding
import tests.AxiomAudit
import NightstreamFPrime.Spec.Sponge
import NightstreamFPrime.Export.BoundedDepth.IdentityBinding
import NightstreamFPrime.Export.DomainSeparation
import NightstreamFPrime.Export.BoundedDepth.EtaSponge
import NightstreamFPrime.Export.BoundedDepth.FoldSponge
import NightstreamFPrime.Lifecycle.RandomOracle.ByteWords
import NightstreamFPrime.Lifecycle.RandomOracle.WordSchema
import NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity
import NightstreamFPrime.Lifecycle.RandomOracle.Pieces
import NightstreamFPrime.Export.BoundedDepth.CompressionSponge

open NightstreamFPrime.Spec in
example : Sponge.duplexError (2 ^ 61) < 1 / 2 ^ 128 ∧
    1 / 2 ^ 128 < Sponge.duplexError (2 ^ 62) ∧ 1 < Sponge.duplexError (2 ^ 126) := by
  norm_num [Sponge.duplexError, Poseidon2.width, Poseidon2.rate, fieldModulus]

open NightstreamFPrime.Spec in
example : 30 * 25 * ((2 : ℝ) ^ 128) ^ 2 / (fieldModulus : ℝ) ^ 5 < 1 / 2 ^ 54 := by
  norm_num [fieldModulus]

namespace NightstreamFPrime.Tests.WasmHashWork

open Spec

def calls : ℕ := 2 ^ 128 + 2 ^ 64

def batchLoss (start count : ℕ) (inverseRange : ℚ) : ℚ :=
  count * (2 * (start : ℚ) + count) * inverseRange / 2

def jointBirthday (half outputs : ℕ) : ℚ :=
  let u : ℚ := 1 / ((fieldModulus : ℚ) ^ outputs)
  1 - (1 - batchLoss 0 half u) * (1 - batchLoss half half u)

private theorem batch_survives (s n : ℕ) (u : ℚ) (nonneg : 0 ≤ u)
    (fits : ((s : ℚ) + n) * u ≤ 1) :
    1 - batchLoss s n u ≤ ∏ i ∈ Finset.range n, (1 - ((s : ℚ) + i) * u) := by
  induction n with
  | zero => simp [batchLoss]
  | succ n ih =>
    have fits' : ((s : ℚ) + n) * u ≤ 1 := by push_cast at fits; nlinarith
    have term : 0 ≤ 1 - ((s : ℚ) + n) * u := by linarith
    have cross := mul_nonneg (show 0 ≤ batchLoss s n u by unfold batchLoss; positivity)
      (show 0 ≤ ((s : ℚ) + n) * u by positivity)
    rw [Finset.prod_range_succ]
    refine le_trans ?_ (mul_le_mul_of_nonneg_right (ih fits') term)
    unfold batchLoss at *
    push_cast
    nlinarith only [cross, nonneg]

private theorem distinct_fraction (m n : ℕ) (positive : 0 < m) (fits : n ≤ m) :
    (m.descFactorial n : ℚ) / (m : ℚ)^n =
      ∏ i ∈ Finset.range n, (1 - (i : ℚ) * (1 / (m : ℚ))) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have inside : n ≤ m := by omega
    rw [Nat.descFactorial_succ, Nat.cast_mul, Nat.cast_sub inside, pow_succ,
      Finset.prod_range_succ, ← ih inside]
    have nz : (m : ℚ) ≠ 0 := by exact_mod_cast positive.ne'
    field_simp

theorem jointBirthday_le_of_uniform_fresh_answers (half outputs : ℕ)
    (fits : half + half ≤ fieldModulus ^ outputs)
    (first : batchLoss 0 half (1 / ((fieldModulus : ℚ) ^ outputs)) ≤ 1) :
    1 - (Fintype.card (Fin (half + half) ↪ Fin (fieldModulus ^ outputs)) : ℚ) /
      Fintype.card (Fin (half + half) → Fin (fieldModulus ^ outputs)) ≤ jointBirthday half outputs := by
  let m := fieldModulus ^ outputs
  have positive : 0 < m := pow_pos (by decide : 0 < fieldModulus) _
  let u : ℚ := 1 / (m : ℚ)
  have hpos : (0 : ℚ) < m := by exact_mod_cast positive
  have hu : 0 ≤ u := by unfold u; positivity
  have full : ((half : ℚ) + half) * u ≤ 1 := by
    change ((half : ℚ) + half) * (1 / (m : ℚ)) ≤ 1
    rw [mul_one_div, div_le_one hpos]
    exact_mod_cast fits
  have small : (0 + (half : ℚ)) * u ≤ 1 := by
    have h := mul_nonneg (show 0 ≤ (half : ℚ) by positivity) hu
    linarith
  have a := batch_survives 0 half u hu (by simpa using small)
  have b := batch_survives half half u hu full
  have afloat : 0 ≤ 1 - batchLoss 0 half u := by
    have := first
    simpa [u, m, Nat.cast_pow] using sub_nonneg.mpr this
  have bfloat : 0 ≤ ∏ i ∈ Finset.range half, (1 - ((half : ℚ) + i) * u) := by
    apply Finset.prod_nonneg
    intro i hi
    have le : (i : ℚ) ≤ half := by exact_mod_cast (Finset.mem_range.mp hi).le
    have bound := mul_le_mul_of_nonneg_right (add_le_add_left le (half : ℚ)) hu
    linarith
  have combined := mul_le_mul_of_nonneg_right a bfloat
  have both := (mul_le_mul_of_nonneg_left b afloat).trans combined
  change 1 - (Fintype.card (Fin (half + half) ↪ Fin m) : ℚ) /
    Fintype.card (Fin (half + half) → Fin m) ≤ _
  rw [Fintype.card_embedding_eq, Fintype.card_fun]
  simp only [Fintype.card_fin, Nat.cast_pow]
  rw [distinct_fraction m (half + half) positive fits, Finset.prod_range_add]
  apply sub_le_sub_left
  simpa [jointBirthday, u, m, Nat.cast_pow, add_comm, Nat.cast_add] using both

def separateFinderCharge (depth retryFinders finalDuplex capacity outputs : ℕ) (n : ℕ) : ℚ :=
  let capacitySpace := (fieldModulus : ℚ) ^ capacity
  let outputSpace := (fieldModulus : ℚ) ^ outputs
  let sponge := (n : ℚ)^2 / capacitySpace
  let finder := ((n + 2 : ℕ) : ℚ)^2 / (2 * outputSpace) + sponge
  (3 * depth + 2 + retryFinders : ℕ) * finder +
    (25 * (depth + finalDuplex) + 1 : ℕ) * sponge

example : let half := (calls + 2) / 2
    half + half = calls + 2 ∧ half + half ≤ fieldModulus ^ 4 ∧
    batchLoss 0 half (1 / (fieldModulus : ℚ)^4) ≤ 1 ∧
    jointBirthday half 4 < 453126 / 1000000 ∧
    (1 / 2 : ℚ) < ((calls : ℚ)^2 - calls) / (2 * (fieldModulus : ℚ)^4) := by
  decide +kernel

example : separateFinderCharge 30 1 1 5 5 calls < 1 / 2^54 ∧
    1 / 2 < separateFinderCharge 30 1 1 5 4 calls ∧
    1 / 2 < separateFinderCharge 30 1 1 4 5 calls ∧
    separateFinderCharge 30 1 1 5 5 (2^154) < 1 / 4 ∧
    1 / 2 < separateFinderCharge 30 1 1 5 5 (2^155) := by
  decide +kernel

example : let fullCost := 2 * 2^128 + 2^64
    separateFinderCharge 30 1 1 5 5 (35487115 * fullCost) < 1/4 ∧
    1/4 ≤ separateFinderCharge 30 1 1 5 5 (35487116 * fullCost) := by
  decide +kernel

theorem replay_envelope (runs : ℕ)
    (cutoff : 2 * (7 * 2^127 + 124) < runs) :
    2^256 < runs * 2^127 := by
  calc 2^256 < (2 * (7 * 2^127 + 124)) * 2^127 := by decide +kernel
       _ ≤ _ := Nat.mul_le_mul_right _ cutoff.le

example : let n : ℚ := 2^256
    (1 / 2 : ℚ) < n^2 / (fieldModulus : ℚ)^8 ∧
    (1 / 2 : ℚ) < (n + 2)^2 / (2 * (fieldModulus : ℚ)^8) ∧
    2 * 9 > Poseidon2.width ∧
    separateFinderCharge 30 1 1 9 9 (2^269) < 1 / 2^28 := by
  decide +kernel

end NightstreamFPrime.Tests.WasmHashWork

#audit_axioms NightstreamFPrime.Tests.WasmHashWork.replay_envelope
#audit_axioms NightstreamFPrime.Tests.WasmHashWork.jointBirthday_le_of_uniform_fresh_answers

#audit_axioms NightstreamFPrime.Spec.Sponge.spongeError_nonneg
#audit_axioms NightstreamFPrime.Spec.Sponge.hash_eq_digest
#audit_axioms NightstreamFPrime.Spec.Sponge.collision_blocks
#audit_axioms NightstreamFPrime.Spec.Sponge.blocks_ne_of_differ
#audit_axioms NightstreamFPrime.Spec.Sponge.padded_ne_of_differ
#audit_axioms NightstreamFPrime.Spec.Sponge.transfer_le
#audit_axioms NightstreamFPrime.Spec.Sponge.collisionChance_le
#audit_axioms NightstreamFPrime.Spec.Sponge.collisionConditions
#audit_axioms NightstreamFPrime.Spec.Sponge.collision_le

#audit_axioms NightstreamFPrime.Export.BoundedDepth.IdentityBinding.nodes_tag_le
#audit_axioms NightstreamFPrime.Export.BoundedDepth.IdentityBinding.words_injective
#audit_axioms NightstreamFPrime.Export.BoundedDepth.IdentityBinding.flatMap_words_injective
#audit_axioms NightstreamFPrime.Export.BoundedDepth.IdentityBinding.nodes_append_inj
#audit_axioms NightstreamFPrime.Export.BoundedDepth.IdentityBinding.valuePreimage_injective
#audit_axioms NightstreamFPrime.Export.BoundedDepth.IdentityBinding.identity_binds
#audit_axioms NightstreamFPrime.Export.DomainSeparation.differs_spec
#audit_axioms NightstreamFPrime.Export.DomainSeparation.tags_differ
#audit_axioms NightstreamFPrime.Export.DomainSeparation.separated
#audit_axioms NightstreamFPrime.Export.DomainSeparation.Separated.symm
#audit_axioms NightstreamFPrime.Export.DomainSeparation.separated_of_mem
#audit_axioms NightstreamFPrime.Export.DomainSeparation.hash_owns
#audit_axioms NightstreamFPrime.Export.DomainSeparation.statePreimage_starts
#audit_axioms NightstreamFPrime.Export.DomainSeparation.identityInput_starts
#audit_axioms NightstreamFPrime.Export.DomainSeparation.circuitKey_owns
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.CircuitKeyDigest.digest_length
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.CircuitKeyDigest.domain_prefix
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.CircuitKeyDigest.input_injective
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.CircuitKeyDigest.digest_binds
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.CircuitKeyDigest.keys_shaped
#audit_axioms NightstreamFPrime.Export.DomainSeparation.applicationIdentity_owns
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.WordSchema.PrefixFree.injective
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.WordSchema.PrefixFree.comap
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.WordSchema.word_prefixFree
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.WordSchema.fieldWord_prefixFree
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.WordSchema.flag_prefixFree
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.WordSchema.PrefixFree.pair
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.WordSchema.PrefixFree.sized
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.WordSchema.PrefixFree.counted
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.WordSchema.PrefixFree.array
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.WordSchema.fieldWords_val
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.WordSchema.fieldWords_injective
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.term_prefixFree
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.Linear.words_prefixFree
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.RecordRow.words_prefixFree
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.Block.words_prefixFree
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.Row.words_prefixFree
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.indexedRow_prefixFree
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.FusionGroup.words_prefixFree
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.Bit.words_prefixFree
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.PackingGroup.words_prefixFree
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.Product.words_prefixFree
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.ZeroProduct.words_prefixFree
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.Slot.words_prefixFree
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.Layout.words_prefixFree
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.Application.body_prefixFree
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.Application.words_injective
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.Application.tagWords_canonical
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.Application.domain_prefix
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.Application.input_val
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.Application.input_injective
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.Application.identity_length
#audit_axioms NightstreamFPrime.Lifecycle.BoundedDepth.ApplicationIdentity.Application.identity_binds
#audit_axioms NightstreamFPrime.Export.DomainSeparation.prefix_absorbCalls
#audit_axioms NightstreamFPrime.Export.DomainSeparation.fold_owns
#audit_axioms NightstreamFPrime.Export.DomainSeparation.chunks_eq_absorbCalls
#audit_axioms NightstreamFPrime.Export.DomainSeparation.nebula_owns
#audit_axioms NightstreamFPrime.Export.BoundedDepth.EtaSponge.chunks_length
#audit_axioms NightstreamFPrime.Export.BoundedDepth.EtaSponge.blockChunks_eta_length
#audit_axioms NightstreamFPrime.Export.BoundedDepth.EtaSponge.reads_injective
#audit_axioms NightstreamFPrime.Export.BoundedDepth.EtaSponge.etaUse_mem
#audit_axioms NightstreamFPrime.Export.BoundedDepth.EtaSponge.reads_owned
#audit_axioms NightstreamFPrime.Export.BoundedDepth.EtaSponge.separated_eta
#audit_axioms NightstreamFPrime.Export.BoundedDepth.EtaSponge.conditions
#audit_axioms NightstreamFPrime.Export.BoundedDepth.EtaSponge.unbalanced_le
#audit_axioms NightstreamFPrime.Export.BoundedDepth.FoldSponge.conditions
#audit_axioms NightstreamFPrime.Export.BoundedDepth.FoldSponge.light_conditions
#audit_axioms NightstreamFPrime.Export.BoundedDepth.FoldSponge.refresh_conditions
#audit_axioms NightstreamFPrime.Export.BoundedDepth.FoldSponge.light_knowledge_le
#audit_axioms NightstreamFPrime.Export.BoundedDepth.FoldSponge.refresh_knowledge_le
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.Sponge.absorbCalls_append_inj
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.Sponge.absorbCalls_not_injective
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.Sponge.Piece.alike_of_length
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.Sponge.calls_injective
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.Schedule.pieces_alike
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.Schedule.calls_pieces
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.Sponge.absorbCalls_word
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.Sponge.absorbCalls_append_word
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.Sponge.Piece.alike_of_counted
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.Sponge.byteWords_length
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.Sponge.ofNat_injective
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.Sponge.packWord_injective
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.Sponge.byteWords_injective_of_length
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.Sponge.byteWords_injective
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.Sponge.byteWords_alike
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.Sponge.le8_injective
#audit_axioms NightstreamFPrime.Lifecycle.RandomOracle.Sponge.sessionBytes_injective
#audit_axioms NightstreamFPrime.Export.BoundedDepth.CompressionSponge.Claim.words_length
#audit_axioms NightstreamFPrime.Export.BoundedDepth.CompressionSponge.Claim.words_injective
#audit_axioms NightstreamFPrime.Export.BoundedDepth.CompressionSponge.Fits.words
#audit_axioms NightstreamFPrime.Export.BoundedDepth.CompressionSponge.Fits.bytes
#audit_axioms NightstreamFPrime.Export.BoundedDepth.CompressionSponge.Fits.reads
#audit_axioms NightstreamFPrime.Export.BoundedDepth.CompressionSponge.Fits.alike
#audit_axioms NightstreamFPrime.Export.BoundedDepth.CompressionSponge.alike_of_fits
#audit_axioms NightstreamFPrime.Export.BoundedDepth.CompressionSponge.scheduleCalls_eq
#audit_axioms NightstreamFPrime.Export.BoundedDepth.CompressionSponge.argumentPieces_fit
#audit_axioms NightstreamFPrime.Export.BoundedDepth.CompressionSponge.pieces_alike
#audit_axioms NightstreamFPrime.Export.BoundedDepth.CompressionSponge.pieces_injective
#audit_axioms NightstreamFPrime.Export.BoundedDepth.CompressionSponge.calls_injective
#audit_axioms NightstreamFPrime.Export.BoundedDepth.CompressionSponge.session_binds
#audit_axioms NightstreamFPrime.Export.DomainSeparation.compression_owns
