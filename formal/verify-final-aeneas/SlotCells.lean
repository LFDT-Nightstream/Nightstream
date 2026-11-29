import PhysicalAccumulator

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.SlotEvaluation
open neo_math.field (Fq)

def canonicalCoordinate (a : ClaimRows.Coord) : Prop :=
  a.value.val[0]!.val < fieldModulus ∧ a.value.val[1]!.val < fieldModulus

private theorem limbs (v : ClaimRows.Coord) :
    neo_math.field.coefficients v = .ok (Array.make 2#usize [v.value.val[0]!, v.value.val[1]!]) := by
  have len := v.value.property
  simp [neo_math.field.coefficients, Array.index_usize, len]

private theorem multiplyAdd (a x power u v : U64) (canonical : a.val < fieldModulus)
    (product : Fq.Insts.CoreOpsArithMulFqFq.mul x power = .ok u)
    (add : Fq.Insts.CoreOpsArithAddFqFq.add a u = .ok v) :
    v.val < fieldModulus ∧ (v.val:F) = (a.val:F) + (x.val:F) * (power.val:F) := by
  have hu := PoseidonReplay.mul_value _ _ _ product
  have hv := PoseidonReplay.add_value _ _ _ canonical (hu ▸ Nat.mod_lt _ (by decide)) add
  rw [hu, Nat.add_mod_mod] at hv
  refine ⟨hv ▸ Nat.mod_lt _ (by decide), ?_⟩
  rw [← Nat.cast_mul, ← Nat.cast_add]
  apply Fin.ext
  change v.val % fieldModulus = _ % fieldModulus
  rw [hv, Nat.mod_mod]

theorem extend {previous form out : ClaimRows.Coord} {power : U64} (canon : canonicalCoordinate previous)
    (run : weights.extend_cell previous form power = .ok out) :
    canonicalCoordinate out ∧ decodeNative out =
      decodeNative previous + decodeNative form * algebraMap F K (ClaimRows.lane power) := by
  unfold weights.extend_cell at run
  simp only [limbs, bind_ok] at run
  have ix (a b : U64) : (Array.make 2#usize [a,b]).index_usize 0#usize = .ok a ∧
      (Array.make 2#usize [a,b]).index_usize 1#usize = .ok b := by
    simp [Array.index_usize, Array.make_val]
  simp only [(ix _ _).1, (ix _ _).2, bind_ok] at run
  obtain ⟨u, prod0, run⟩ := returned run
  obtain ⟨x, add0, run⟩ := returned run
  obtain ⟨v, prod1, run⟩ := returned run
  obtain ⟨y, add1, run⟩ := returned run
  obtain ⟨cx, hx⟩ := multiplyAdd _ _ _ _ _ canon.1 prod0 add0
  obtain ⟨cy, hy⟩ := multiplyAdd _ _ _ _ _ canon.2 prod1 add1
  unfold p3_field.extension.binomial_extension.BinomialExtensionField.new at run
  simp only [massert, show 2#usize > 1#usize by decide, ↓reduceIte, bind_ok] at run
  cases Result.ok.injEq.mp run
  have at0 : (Array.make 2#usize [x,y]).val[0]! = x := by rw [Array.make_val]; rfl
  have at1 : (Array.make 2#usize [x,y]).val[1]! = y := by rw [Array.make_val]; rfl
  refine ⟨?_, ?_⟩
  · simpa only [canonicalCoordinate, at0, at1] using And.intro cx cy
  · simp only [decodeNative, at0, at1, FieldExtensionRing.add_eq, FieldExtensionRing.mul_eq, K.add, K.mul]
    change K.mk (x.val:F) (y.val:F) = ⟨_ + (_ * (power.val:F) + 2 * _ * 0), _ + (_ * 0 + _ * (power.val:F))⟩
    simp only [mul_zero, add_zero, zero_add, hx, hy]
    rfl

#print axioms extend
end Nightstream.SlotEvaluation
