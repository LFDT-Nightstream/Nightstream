import CompilerRingWeights

open compiler_delivery
open Aeneas Aeneas.Std Result ControlFlow CompressionTrace
open nightstream_fprime bounded_depth bounded_depth.expand neo_math.field
open NightstreamFPrime.Spec
open scoped NightstreamFPrime.Spec.Compression.Production

namespace Nightstream.CompilerRingForms
open CompilerRingWeights (word)

def value (w : Nat → F) (r : Linear) : F := w 0 * word r.constant + PortRows.input w r.terms.val

theorem product {x y z : U64} (h : Fq.Insts.CoreOpsArithMulFqFq.mul x y = .ok z) :
    z.val < fieldModulus ∧ word z = word x * word y := CompilerRingWeights.multiplied h

theorem scaledSum (xs : List CompilerPush.Entry) (c : U64) (w : Nat → F) :
    PortRows.input w (xs.map (CompilerPush.scale c)) = word c * PortRows.input w xs := by
  induction xs with
  | nil => simp [PortRows.input]
  | cons e xs ih =>
    have mul : word (CompilerPush.scale c e).2 = word e.2 * word c := by
      unfold word
      rw [← Nat.cast_mul]
      apply Fin.ext
      exact Nat.mod_mod _ _
    change w e.1.val * word (CompilerPush.scale c e).2 + PortRows.input w (xs.map (CompilerPush.scale c)) = _
    rw [mul, ih]
    change _ = word c * (w e.1.val * word e.2 + PortRows.input w xs)
    ring

theorem addScaled {x y z : Linear} {k : U64} (valid : x.constant.val < fieldModulus)
    (h : add_scaled x y k = .ok z) :
    z.constant.val < fieldModulus ∧ ∀ w, value w z = value w x + word k * value w y := by
  unfold add_scaled at h
  obtain ⟨prod, hp, h⟩ := returned h
  obtain ⟨sum, hs, h⟩ := returned h
  obtain ⟨terms, ht, h⟩ := returned h
  cases Result.ok.injEq.mp h
  obtain ⟨hpBound, hpVal⟩ := product hp
  obtain ⟨hsBound, hsVal⟩ := PortRows.added valid hpBound hs
  change word sum = word x.constant + word prod at hsVal
  have termsEq := CompilerPush.scaled ht
  change terms.val = x.terms.val ++ y.terms.deref.val.map (CompilerPush.scale k) at termsEq
  refine ⟨hsBound, fun w => ?_⟩
  change w 0 * word sum + PortRows.input w terms.val = _
  rw [hsVal, hpVal, termsEq]
  have append (a b : List CompilerPush.Entry) :
      PortRows.input w (a ++ b) = PortRows.input w a + PortRows.input w b := by simp [PortRows.input]
  rw [append, scaledSum]
  have same : y.terms.deref.val = y.terms.val := by simp [alloc.vec.Vec.deref, Slice.from_val]
  rw [same]
  unfold value
  ring

theorem negative {x y : U64} (bound : x.val < fieldModulus)
    (h : Fq.Insts.CoreOpsArithNegFq.neg x = .ok y) : word y = -word x := by
  unfold Fq.Insts.CoreOpsArithNegFq.neg at h
  split at h
  next zero =>
    cases Result.ok.injEq.mp h
    simp_all [word]
  next nonzero =>
    simp only [lift, bind_ok, Result.ok.injEq] at h
    subst y
    have q : neo_math.field.Q.val = fieldModulus := by unfold neo_math.field.Q neo_params.nightstream_p64_k14.Q; decide
    have size : fieldModulus < UScalar.size .U64 := by rw [UScalar.size_def]; decide
    have v : (neo_math.field.Q.wrapping_sub x).val = fieldModulus - x.val := by
      rw [U64.wrapping_sub_val_eq, q, show fieldModulus + (UScalar.size .U64 - x.val) =
        (fieldModulus - x.val) + UScalar.size .U64 by omega, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    rw [word, v, Nat.cast_sub bound.le, show (fieldModulus : F) = 0 by decide, zero_sub]
    rfl

theorem pushTerm {r : Linear} {ts : alloc.vec.Vec CompilerPush.Entry} {i : Usize} {v : U64}
    (h : r.terms.push (i,v) = .ok ts) (w : Nat → F) :
    value w {r with terms := ts} = value w r + w i.val * word v := by
  simp [value, PortRows.input, pushValue h, word, add_assoc]

end Nightstream.CompilerRingForms
