import PhysicalAccumulator
import PerClaimTarget

open Aeneas Aeneas.Std Result ControlFlow nightstream CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.PhysicalRows

open neo_math.field (ProductSum)
open neo_reductions.superneo_eval.factored (port_sum port_sum_loop)

def dot (slots : List U32) (coefficients : List U64) (slot : ℕ → K) : K :=
  ((slots.zip coefficients).map fun (s,c) => algebraMap F K (ClaimRows.lane c) * slot s.val).sum

private theorem sizeUsize : UScalar.size .Usize ≤ 2^64 := by
  rw [UScalar.size_def, UScalarTy.Usize_numBits_eq]
  rcases System.Platform.numBits_eq with h | h
  · rw [h]; decide
  · rw [h]

private theorem portTail (slots : Slice U32) (coefficients : Slice U64) (values : Slice ClaimRows.Coord)
    (slot : ℕ → K) (read : ∀ i v, values.val[i]? = some v → decodeNative v = slot i)
    (i : Usize) (s t : ProductSum) (sameLength : slots.val.length = coefficients.val.length)
    (n : counted s i.val) (h : port_sum_loop slots coefficients values s i = .ok t) :
    value t = value s + dot (slots.val.drop i.val) (coefficients.val.drop i.val) slot := by
  unfold port_sum_loop loop at h
  obtain ⟨_, step, tail⟩ := returned h
  unfold port_sum_loop.body at step
  dsimp only at step
  split at step
  next inside =>
    change i.val < slots.val.length at inside
    have ic : i < coefficients.len := by change i.val < coefficients.val.length; omega
    rw [ite_eq_left ic] at step
    obtain ⟨f, cf, step⟩ := returned step
    obtain ⟨address, sl, step⟩ := returned step
    simp only [lift, bind_ok] at step
    obtain ⟨v, vs, step⟩ := returned step
    obtain ⟨next, update, step⟩ := returned step
    cases Result.ok.injEq.mp step
    have room : i.val+1 < 2^64 := by
      have lim := slots.len.hSize
      change slots.val.length < _ at lim
      have := sizeUsize
      omega
    obtain ⟨hc, hv⟩ := scaled n room update
    have hi := sliceNextIndex slots i inside
    have suffix :=  portTail slots coefficients values slot read (i.wrapping_add 1#usize) next t sameLength (by rwa [hi]) tail
    rw [hi, hv] at suffix
    rw [suffix, dot, dot, List.drop_eq_getElem_cons inside, List.drop_eq_getElem_cons (show i.val < coefficients.val.length from ic),
      List.zip_cons_cons, List.map_cons, List.sum_cons, add_assoc]
    have getS := MatrixDispatch.readSlice sl
    have getF := MatrixDispatch.readSlice cf
    rw [List.getElem?_eq_getElem inside, Option.some.injEq] at getS
    rw [List.getElem?_eq_getElem (show i.val < coefficients.val.length from ic), Option.some.injEq] at getF
    have getV := MatrixDispatch.readSlice vs
    rw [U32.cast_Usize_val_eq] at getV
    rw [getS, getF]
    rw [read _ _ getV]
  next outside =>
    change ¬i.val < slots.val.length at outside
    cases Result.ok.injEq.mp step
    cases Result.ok.injEq.mp tail
    rw [List.drop_eq_nil_of_le (by omega : slots.val.length ≤ i.val)]
    simp [dot]
termination_by slots.val.length - i.val
decreasing_by rw [sliceNextIndex _ _ inside]; omega

theorem portSum (slots : Slice U32) (coefficients : Slice U64) (values : Slice ClaimRows.Coord)
    (out : ClaimRows.Coord) (slot : ℕ → K) (read : ∀ i v, values.val[i]? = some v → decodeNative v = slot i)
    (sameLength : slots.val.length = coefficients.val.length)
    (run : port_sum slots coefficients values = .ok out) :
    decodeNative out = dot slots.val coefficients.val slot ∧ out.value.val[1]!.val < fieldModulus := by
  unfold port_sum at run
  obtain ⟨s, start, run⟩ := returned run
  obtain ⟨t, looped, stop⟩ := returned run
  obtain ⟨hc, hv⟩ := initial start
  obtain ⟨done, _, canonical⟩ := finished stop
  have h := portTail _ _ _ slot read _ _ _ sameLength hc looped
  exact ⟨by simpa only [done, hv, zero_add, show (0#usize).val = 0 by decide, List.drop_zero] using h, canonical⟩

#print axioms portSum
end Nightstream.PhysicalRows
