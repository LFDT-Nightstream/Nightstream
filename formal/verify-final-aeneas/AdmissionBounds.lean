import SourceResult
import VerifyFinal

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open lifecycle.bounded_depth lifecycle.bounded_depth.compression

namespace Nightstream.Admission

private theorem quotientBits (x : U128) (hx : x.val < 2^119) :
    (core.num.U32.saturating_sub 127#u32 (core.num.U128.leading_zeros x)).val ≤ 118 := by
  have loglt : Nat.log 2 x.val < 119 := Nat.log_lt_of_lt_pow' (by decide) hx
  change ((max 0 (127 - (BitVec.ofNat 32 (BitVec.leadingZeros x.bv)).toNat)) % 2^32) ≤ 118
  simp only [BitVec.leadingZeros, BitVec.toNat_ofNat, Nat.zero_max]
  change ((127 - ((if x.bv = 0 then 128 else 128 - Nat.log 2 x.val - 1) % 2^32)) % 2^32) ≤ 118
  split <;> omega

theorem sourceBits {l matrices bits} (run : error_bits l 320#usize matrices = .ok bits)
    (counted : ∀ t, error_terms l matrices = .ok (some t) → 193 ≤ t.val) :
    bits.val ≤ 118 := by
  unfold error_bits at run
  obtain ⟨terms, termsOk, run⟩ := returned run
  cases terms with
  | none => cases Result.ok.injEq.mp run; decide
  | some t =>
    simp only [lift, bind_ok] at run
    have degree : core.cmp.impls.OrdUsize.max 63#usize
        (core.num.Usize.saturating_sub 320#usize 1#usize) = 319#usize := by
      have sub : core.num.Usize.saturating_sub 320#usize 1#usize = 319#usize := by
        apply UScalar.eq_of_val_eq
        change 319 % 2^System.Platform.numBits = 319
        rcases System.Platform.numBits_eq with h | h <;> simp [h]
      rw [sub]
      simp [core.cmp.impls.OrdUsize.max]
    rw [degree] at run
    obtain ⟨q, divide, done⟩ := returned run
    cases Result.ok.injEq.mp done
    apply quotientBits
    let count := (UScalar.cast .U128 t).wrapping_add (UScalar.cast .U128 (319#usize))
    have t64 : t.val < 2^64 := by
      have h := t.hSize
      simp only [UScalar.size_UScalarTyUsize, Usize.size, Usize.numBits, UScalarTy.Usize_numBits_eq] at h
      rcases System.Platform.numBits_eq with bit | bit <;> rw [bit] at h <;> omega
    have countVal : count.val = t.val + 319 := by
      dsimp only [count]
      rw [UScalar.wrapping_add_val_eq, UScalar.cast_val_eq, UScalar.cast_val_eq]
      simp only [UScalar.size_UScalarTyU128, U128.size, U128.numBits, UScalarTy.U128_numBits_eq]
      change ((t.val % 2^128) + 319) % 2^128 = _
      rw [Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
    let numerator := U128.wrapping_mul (core.convert.num.FromU128U64.from neo_math.field.Q) (core.convert.num.FromU128U64.from neo_math.field.Q)
    have checked := UScalar.div_spec (x := numerator) (y := count) (by rw [countVal]; omega)
    obtain ⟨res, ok, value⟩ := checked
    change UScalar.div numerator count = Result.ok q at divide
    cases Result.ok.injEq.mp (divide.symm.trans ok)
    rw [value, countVal]
    apply Nat.div_lt_of_lt_mul
    have h : numerator.val < 2^128 := by
      simpa only [UScalar.size_UScalarTyU128, U128.size, U128.numBits, UScalarTy.U128_numBits_eq] using numerator.hSize
    have lower := counted t termsOk
    exact lt_of_lt_of_le h (by omega)

theorem acceptedLayout {self : BoundedDepth} {k pc depths l}
    (run : BoundedDepth.compression_layout self k pc depths = .ok (.Ok l))
    (counted : ∀ claims, BoundedDepth.compression_claims self pc depths = .ok claims →
      layout.Layout.new claims.deref k = .ok (.Ok l) →
      ∀ t, error_terms l MATRICES = .ok (some t) → 193 ≤ t.val) :
    self.minimum_security_bits.val ≤ 118 := by
  unfold BoundedDepth.compression_layout at run
  obtain ⟨claims, described, run⟩ := returned run
  obtain ⟨r, placed, run⟩ := returned run
  cases r with
  | Err _ =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at run
    obtain ⟨_, _, bad⟩ := returned run
    cases Result.ok.injEq.mp bad
  | Ok layout =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at run
    obtain ⟨cells, observed, run⟩ := returned run
    obtain ⟨bits, bitRead, run⟩ := returned run
    split at run
    · cases Result.ok.injEq.mp run
    next enough =>
      have same : layout = l := by simpa only [Result.ok.injEq, core.result.Result.Ok.injEq] using run
      subst l
      unfold nightstream_fprime.package.v1_2.PUBLIC_WORDS
        nightstream_fprime.package.v1_2.PUBLIC_RING_COLUMNS nightstream_fprime.package.v1_2.RING_DEGREE at observed
      have mul := UScalar.mul_spec (x := 5#usize) (y := 64#usize) (by scalar_tac)
      rw [observed, WP.spec_ok] at mul
      have eq : cells = 320#usize := UScalar.eq_of_val_eq (by simpa using mul)
      subst cells
      exact (Nat.le_of_not_gt enough).trans (sourceBits bitRead (counted claims described placed))

end Nightstream.Admission
