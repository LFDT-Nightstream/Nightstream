import SlotCells
import RowWeightTable

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

namespace Nightstream.BlockEquality
open SlotEvaluation (canonicalCoordinate)

theorem wordCanonical {w : akita.requests.Word} {v : ClaimRows.Coord}
    (h : key.Word.coordinate w = .ok v) : canonicalCoordinate v := by
  have second := RowWeight.coordinateCanonical h
  refine ⟨?_, second⟩
  unfold key.Word.coordinate at h
  obtain ⟨a, ha, h⟩ := returned h
  obtain ⟨b, _, h⟩ := returned h
  simp only [p3_field.extension.binomial_extension.BinomialExtensionField.new, massert,
    show 2#usize > 1#usize by decide, ite_true, bind_ok] at h
  cases Result.ok.injEq.mp h
  change (Array.make 2#usize [a,b]).val[0]!.val < fieldModulus
  rw [Array.make_val]
  change a.val < fieldModulus
  rw [fq_new_value ha]
  exact Nat.mod_lt _ (by decide)

theorem borrow (x y : U64) : U64.overflowing_sub x y = (U64.wrapping_sub x y, decide (x < y)) := by
  rfl

private theorem difference {a b out : U64} (ha : a.val < fieldModulus) (hb : b.val < fieldModulus)
    (h : neo_math.field.Fq.Insts.CoreOpsArithSubFqFq.sub a b = .ok out) :
    out.val < fieldModulus ∧ (out.val : F) = (a.val:F) - (b.val:F) := by
  have q : neo_math.field.Q.val = fieldModulus := by unfold neo_math.field.Q neo_params.nightstream_p64_k14.Q; decide
  have size : UScalar.size .U64 = 2^64 := by rw [UScalar.size_def]; rfl
  have fits : fieldModulus < 2^64 := by decide
  unfold neo_math.field.Fq.Insts.CoreOpsArithSubFqFq.sub at h
  simp only [lift, bind_ok] at h
  split at h
  next less =>
    change a.val < b.val at less
    cases Result.ok.injEq.mp h
    have eq : ((a.wrapping_sub b).wrapping_add neo_math.field.Q).val = a.val + fieldModulus - b.val := by
      have sub : (a.wrapping_sub b).val = a.val + (2^64 - b.val) := by
        rw [U64.wrapping_sub_val_eq, size, Nat.mod_eq_of_lt (by omega)]
      rw [U64.wrapping_add_val_eq, sub, size, q]
      rw [show a.val + (2^64 - b.val) + fieldModulus = (a.val + fieldModulus - b.val) + 2^64 by omega,
        Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    rw [eq, Nat.cast_sub (by omega : b.val ≤ a.val + fieldModulus), Nat.cast_add]
    have zero : (fieldModulus : F) = 0 := ZMod.natCast_self fieldModulus
    rw [zero, add_zero]
    exact ⟨by omega, rfl⟩
  next enough =>
    change ¬ a.val < b.val at enough
    cases Result.ok.injEq.mp h
    rw [U64.wrapping_sub_val_eq, size, show a.val + (2^64 - b.val) = (a.val - b.val) + 2^64 by omega,
      Nat.add_mod_right, Nat.mod_eq_of_lt (by omega), Nat.cast_sub (by omega : b.val ≤ a.val)]
    exact ⟨by omega, rfl⟩

private theorem limbs (v : ClaimRows.Coord) :
    neo_math.field.coefficients v = .ok (Array.make 2#usize [v.value.val[0]!, v.value.val[1]!]) := by
  have len := v.value.property
  simp [neo_math.field.coefficients, Array.index_usize, len]

theorem split {a x lo hi : ClaimRows.Coord} (ca : canonicalCoordinate a) (cx : canonicalCoordinate x)
    (h : weights.split_weight a x = .ok (lo, hi)) :
    canonicalCoordinate lo ∧ canonicalCoordinate hi ∧ decodeNative lo = decodeNative a - decodeNative a * decodeNative x ∧
      decodeNative hi = decodeNative a * decodeNative x := by
  unfold weights.split_weight at h
  obtain ⟨s, init, h⟩ := returned h
  obtain ⟨s', add, h⟩ := returned h
  obtain ⟨one, value, h⟩ := returned h
  have start := PhysicalRows.initial init
  have update := PhysicalRows.added start.1 (by decide) cx.2 add
  have finish := PhysicalRows.finished value
  have hone : decodeNative one = decodeNative a * decodeNative x := by
    rw [finish.1, update.2, start.2, zero_add]
  simp only [limbs, bind_ok] at h
  have ix (a b : U64) : (Array.make 2#usize [a,b]).index_usize 0#usize = .ok a ∧
      (Array.make 2#usize [a,b]).index_usize 1#usize = .ok b := by
    simp [Array.index_usize, Array.make_val]
  simp only [(ix _ _).1, (ix _ _).2, bind_ok] at h
  obtain ⟨c0, sub0, h⟩ := returned h
  obtain ⟨c1, sub1, h⟩ := returned h
  simp only [p3_field.extension.binomial_extension.BinomialExtensionField.new, massert,
    show 2#usize > 1#usize by decide, ite_true, bind_ok] at h
  cases Result.ok.injEq.mp h
  have h0 := difference ca.1 finish.2.1 sub0
  have h1 := difference ca.2 finish.2.2 sub1
  have at0 : (Array.make 2#usize [c0,c1]).val[0]! = c0 := by rw [Array.make_val]; rfl
  have at1 : (Array.make 2#usize [c0,c1]).val[1]! = c1 := by rw [Array.make_val]; rfl
  refine ⟨by simpa only [canonicalCoordinate, at0, at1] using And.intro h0.1 h1.1, finish.2, ?_, hone⟩
  rw [← hone]
  simp only [decodeNative, at0, at1]
  change K.mk (c0.val:F) (c1.val:F) = K.mk _ _
  rw [h0.2, h1.2]
  rfl

end Nightstream.BlockEquality
