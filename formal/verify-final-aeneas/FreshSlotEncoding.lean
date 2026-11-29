import AdmissionSource

open Aeneas Aeneas.Std nightstream
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust (decodeNative)
open scoped NightstreamFPrime.Spec.Compression.Production

noncomputable section
namespace Nightstream.FreshSlotEncoding

variable {logicalWidth : ℕ}
  {publicFits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth logicalWidth}

def fromValues (v : Verifier.ClaimValues F K) (depth : ℕ) : List F :=
  (List.finRange 18).flatMap (fun e => (List.finRange 64).map fun l => v.commitment e.val l.val) ++
  ((List.finRange 64).flatMap (fun l => serializeK (v.evalK l.val)) ++
    (List.finRange 4).flatMap (fun m => (List.finRange 64).flatMap fun l => serializeK (v.evalA m.val l.val))) ++
  v.point.flatMap serializeK ++
  (List.finRange 320).map (fun y => v.publicInput y.val) ++ [natWord depth]

theorem ofClaim (cl : SlotData logicalWidth publicFits) :
    serializeSlot cl = fromValues (CompressionSlot.claimValues cl.1) cl.2 := by
  let v := CompressionSlot.claimValues cl.1
  have c (e : Fin 18) (l : Fin 64) : v.commitment e l = cl.1.commitment e l := by
    simp [v, CompressionSlot.claimValues, Claim.cell, show e.val < productionProfile.commitmentWidth from e.isLt,
      show l.val < ringDegree from l.isLt]
    rfl
  have x (y : Fin 320) : v.publicInput y = cl.1.publicInput y := by
    simp [v, CompressionSlot.claimValues, Claim.cell, show y.val < (FullShape logicalWidth publicFits).publicWidth from y.isLt]
    rfl
  have k (l : Fin 64) : v.evalK l = cl.1.evaluations.pad l := by
    simp [v, CompressionSlot.claimValues, Claim.cell, show l.val < productionShape.coefficientCount from l.isLt]
    rfl
  have a (j : Fin 4) (l : Fin 64) : v.evalA j l = cl.1.evaluations.matrix j l := by
    simp [v, CompressionSlot.claimValues, Claim.cell, show j.val < productionProfile.ccsMatrices from j.isLt,
      show l.val < productionShape.coefficientCount from l.isLt]
    rfl
  change serializeSlot cl = fromValues v cl.2
  simp only [fromValues, c, x, k, a]
  rfl

theorem ofPadded (v : Verifier.ClaimValues F K) (d : ℕ) :
    fromValues (ClaimedSumModel.padded v 4 320) d = fromValues v d := by
  simp [fromValues, ClaimedSumModel.padded]

private theorem rangeFn {α : Type} {n : ℕ} (f : ℕ → α) :
    (List.finRange n).map (fun i => f i.val) = (List.range n).map f := by
  apply List.ext_getElem (by simp)
  intros; simp

private theorem grid {α : Type} (n width : ℕ) (f : ℕ → α) :
    (List.range n).flatMap (fun r => (List.range width).map fun l => f (r*width+l)) =
      (List.range (n*width)).map f := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.flatMap_append, ih, Nat.succ_mul, List.range_add, List.map_append]
    simp [List.map_map, Function.comp_def]

private theorem prefixMap {α β : Type} (xs : List α) (f : α → β) (n : ℕ) (fallback : β)
    (fits : n ≤ xs.length) :
    (List.range n).map (fun i => (xs[i]?.map f).getD fallback) = (xs.take n).map f := by
  apply List.ext_getElem (by simp [List.length_take, Nat.min_eq_left fits])
  intro i a _
  have l : i < n := by simpa using a
  simp [List.getElem?_eq_getElem (lt_of_lt_of_le l fits)]

def publicWords (c : ClaimRows.CE) (cells : List U64) :=
  (List.range 320).map fun y => (PerClaimTarget.values c cells).publicInput y

def evalCoords (c : ClaimRows.CE) :=
  c.eval_k.val.take 64 ++ c.eval_a.val.flatMap (fun f => f.val.take 64)

private theorem rangeFlat {α : Type} {n : ℕ} (f : ℕ → List α) :
    (List.finRange n).flatMap (fun i => f i.val) = (List.range n).flatMap f := by
  simpa [List.flatMap] using congrArg List.flatten (rangeFn f (n := n))

private theorem extPrefix (xs : List ClaimRows.Coord) (fits : 64 ≤ xs.length) :
    (List.range 64).flatMap (fun i => serializeK (PerClaimTarget.extAt xs i)) =
    (xs.take 64).flatMap (serializeK ∘ decodeNative) := by
  change List.flatten (List.map (serializeK ∘ fun i => (xs[i]?.map decodeNative).getD 0) _) = _
  rw [← List.map_map, prefixMap xs decodeNative 64 0 fits]
  simp [List.flatMap, List.map_map]

theorem ofSource (c : ClaimRows.CE) (d : ℕ) (cells : List U64)
    (commit : c.c.data.val.length = 1152) (families : c.eval_a.val.length = 4)
    (pad : 64 ≤ c.eval_k.val.length) (lanes : ∀ row ∈ c.eval_a.val, 64 ≤ row.val.length) :
    fromValues (PerClaimTarget.values c cells) d =
      SpongeAbsorb.decode c.c.data.val ++ (evalCoords c).flatMap (serializeK ∘ decodeNative) ++
      c.r.val.flatMap (serializeK ∘ decodeNative) ++ publicWords c cells ++ [natWord d] := by
  have com : (List.finRange 18).flatMap (fun e => (List.finRange 64).map fun l =>
      PerClaimTarget.baseAt c.c.data.val (e.val * 64 + l.val)) = SpongeAbsorb.decode c.c.data.val := by
    let f := PerClaimTarget.baseAt c.c.data.val
    have lanes' (e : ℕ) := rangeFn (fun l => f (e*64+l)) (n := 64)
    change (List.finRange 18).flatMap (fun e => (List.finRange 64).map fun l => f (e.val*64+l.val)) = _
    simp only [lanes']
    rw [rangeFlat (fun e => (List.range 64).map (fun l => f (e*64+l))), grid]
    rw [show 18*64 = c.c.data.val.length by omega]
    exact (prefixMap _ _ _ 0 (Nat.le_refl _)).trans (by simp; rfl)
  have family (i : ℕ) (inside : i ∈ List.range 4) :
      (List.range 64).flatMap (fun l => serializeK (((c.eval_a.val[i]?).map (fun (f : ClaimRows.Family) => PerClaimTarget.extAt f.val l)).getD 0)) =
      ((c.eval_a.val[i]'(families ▸ List.mem_range.mp inside)).val.take 64).flatMap (serializeK ∘ decodeNative) := by
    have hi : i < c.eval_a.val.length := families ▸ List.mem_range.mp inside
    simp only [List.getElem?_eq_getElem hi, Option.map_some, Option.getD_some]
    exact extPrefix _ (lanes _ (List.getElem_mem _))
  let row (i l : ℕ) := serializeK (((c.eval_a.val[i]?).map (fun f => PerClaimTarget.extAt f.val l)).getD 0)
  have rowRange (i : ℕ) := rangeFlat (row i) (n := 64)
  have allRows : (List.finRange 4).flatMap (fun i => (List.finRange 64).flatMap (fun l => row i.val l.val)) =
      (c.eval_a.val.flatMap (fun f => f.val.take 64)).flatMap (serializeK ∘ decodeNative) := by
    simp only [rowRange]
    rw [rangeFlat (fun i => (List.range 64).flatMap (row i))]
    rw [List.flatMap_assoc, List.flatMap, List.flatMap]
    congr 1
    apply List.ext_getElem (by simp [families])
    intro i h _
    simp only [List.length_map, List.length_range] at h
    simpa only [List.getElem_map, List.getElem_range] using family i (List.mem_range.mpr h)
  unfold fromValues
  simp only [PerClaimTarget.values]
  rw [com, rangeFlat (fun i => serializeK (PerClaimTarget.extAt c.eval_k.val i)), extPrefix _ pad, allRows]
  unfold publicWords
  rw [rangeFn (fun y => PerClaimTarget.baseAt cells ((y%64)*c.X.cols.val+y/64))]
  simp [evalCoords, PerClaimTarget.values, List.flatMap_map, List.append_assoc, Function.comp_def]

theorem zeroWords : serializeSlot ((defaultSlot,0) : SlotData logicalWidth publicFits) =
    List.replicate 2169 0 := by
  apply List.eq_replicate_iff.mpr
  refine ⟨serializeSlot_length_eq _, ?_⟩
  intro x hx
  simp [serializeSlot, serializeCommitment, serializeRingF, serializeEvaluations, serializeEvalA, serializeEvalK,
    serializePoint, serializePublicInput, serializeK, defaultSlot, defaultRunning, zeroPoint, ringFZero,
    natWord, List.mem_flatMap] at hx
  change _ ∨ _ ∨ _ ∨ _ ∨ _ ∨ x = (0 : F) at hx
  have z0 : K.zero.c0 = 0 := rfl
  have z1 : K.zero.c1 = 0 := rfl
  rw [z0, z1] at hx
  tauto

end Nightstream.FreshSlotEncoding
