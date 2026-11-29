import AkitaOpeningRequests

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.TerminalGuards

theorem key {claim scale polynomial weight} (h : verifier.key_agrees claim scale polynomial weight = .ok true) :
    decodeNative claim = decodeNative scale * decodeNative polynomial * decodeNative weight := by
  unfold verifier.key_agrees at h
  simp only [coordinate_projection, bind_ok] at h
  obtain ⟨_, product, h⟩ := returned h
  obtain ⟨_, total, h⟩ := returned h
  exact (decode_word_agrees h).symm.trans (by rw [decode_word_mul total, decode_word_mul product]; rfl)

theorem main {claim proof matrices closed low denominator numerator check sum}
    (h : verifier.main_agrees claim proof matrices closed low denominator numerator check sum = .ok true) :
    decodeNative claim = decodeNative proof.witness_value *
      (decodeNative proof.key_part + decodeNative matrices + decodeNative closed) +
      (decodeNative low * decodeNative proof.shared_inverse) * (decode check * decode denominator + decode sum * decode numerator) := by
  unfold verifier.main_agrees at h
  simp only [coordinate_projection, bind_ok] at h
  obtain ⟨_, w1, h⟩ := returned h
  obtain ⟨_, w2, h⟩ := returned h
  obtain ⟨_, inverse, h⟩ := returned h
  obtain ⟨_, product, h⟩ := returned h
  obtain ⟨_, checked, h⟩ := returned h
  obtain ⟨_, summed, h⟩ := returned h
  obtain ⟨_, lookupSum, h⟩ := returned h
  obtain ⟨_, weighted, h⟩ := returned h
  obtain ⟨_, total, h⟩ := returned h
  exact (decode_word_agrees h).symm.trans (by
    rw [decode_word_add total, decode_word_mul product, decode_word_add w2, decode_word_add w1,
      decode_word_mul weighted, decode_word_mul inverse, decode_word_add lookupSum,
      decode_word_mul checked, decode_word_mul summed]
    rfl)

private abbrev Native := p3_field.extension.binomial_extension.BinomialExtensionField
  neo_math.field.Fq neo_math.field.Fq 2#usize

structure Operands (e : verifier.Evaluations) (shape : layout.Layout) (st : Slice Statement) (p : Proof) where
  uses : weights.Uses
  keyWeight : Native
  suffix : Slice Native
  low : Native
  denominator : akita.requests.Word
  numerator : akita.requests.Word
  check : akita.requests.Word
  sum : akita.requests.Word
  closed : Native
  matrices : Native
  madeUses : weights.Uses.new shape e.challenges e.rho.deref = .ok uses
  weighedKey : ns_compress.key.weight_at uses e.key_point.deref = .ok keyWeight
  readSuffix : alloc.vec.Vec.index (core.slice.index.SliceIndexRangeFromUsizeSlice Native) e.rho
    ⟨shape.table_witness_vars⟩ = .ok suffix
  lowAt : layout.CellSlice.selector ⟨0#usize, 0#usize⟩ suffix = .ok low
  lookupAt : verifier.lookup_weights e.challenges p.witness_value = .ok (denominator, numerator)
  tableAt : verifier.table_weights shape e.challenges e.rho.deref = .ok (check, sum)
  closedAt : weights.closed_part st shape e.challenges uses e.rho.deref = .ok (.Ok closed)
  matrixAt : weights.matrix_part st e.challenges uses = .ok (.Ok matrices)
  keyEquation : decodeNative e.key_claim =
    decodeNative e.scale * decodeNative p.key_polynomial_value * decodeNative keyWeight
  mainEquation : decodeNative e.value = decodeNative p.witness_value *
      (decodeNative p.key_part + decodeNative matrices + decodeNative closed) +
      (decodeNative low * decodeNative p.shared_inverse) * (decode check * decode denominator + decode sum * decode numerator)

theorem checked {e : verifier.Evaluations} {start shape st p times}
    (h : e.check start shape st p = .ok (.Ok times)) : Nonempty (Operands e shape st p) := by
  unfold verifier.Evaluations.check at h
  obtain ⟨uses, madeUses, h⟩ := returned h
  obtain ⟨keyWeight, weighedKey, h⟩ := returned h
  obtain ⟨accepted, keyOk, h⟩ := returned h
  cases accepted with
  | false => simp at h
  | true =>
    dsimp only at h
    obtain ⟨suffix, readSuffix, h⟩ := returned h
    obtain ⟨low, lowAt, h⟩ := returned h
    obtain ⟨⟨denominator, numerator⟩, lookupAt, h⟩ := returned h
    obtain ⟨⟨check, sum⟩, tableAt, h⟩ := returned h
    obtain ⟨closedResult, closedAt, h⟩ := returned h
    cases closedResult with
    | Err _ => simp [core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
    | Ok closed =>
      simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
      obtain ⟨_, _, h⟩ := returned h
      obtain ⟨_, _, h⟩ := returned h
      obtain ⟨matrixResult, matrixAt, h⟩ := returned h
      cases matrixResult with
      | Err _ => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
      | Ok matrices =>
        simp only [bind_ok] at h
        obtain ⟨accepted, mainOk, h⟩ := returned h
        cases accepted with
        | false => simp at h
        | true =>
          exact ⟨⟨uses, keyWeight, suffix, low, denominator, numerator, check, sum, closed, matrices,
            madeUses, weighedKey, readSuffix, lowAt, lookupAt, tableAt, closedAt, matrixAt,
            key keyOk, main mainOk⟩⟩

end Nightstream.TerminalGuards
