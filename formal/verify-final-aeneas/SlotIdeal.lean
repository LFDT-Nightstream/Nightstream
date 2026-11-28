import SlotTables

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.SlotEvaluation

private theorem wellFormed {form : Row} {ratio : F} {n : ℕ} {w : Window}
    (valid : correctWindow form ratio n w) : canonical w := by
  intro r hr x hx
  obtain ⟨t,read⟩ := List.mem_iff_getElem?.mp hr
  obtain ⟨l,found⟩ := List.mem_iff_getElem?.mp hx
  exact (valid.2 _ _ read _ _ found).1.2

private theorem cellValue {form : Row} {ratio : F} {n t h : ℕ} {w : Window}
    (valid : correctWindow form ratio n w) (inRow : t < w.val.length) (lane : h < 64) :
    cell w t h = Verifier.window 64 ratio (PerClaimTarget.extAt form.val) n t h := by
  have hr := List.getElem?_eq_getElem inRow
  let r := w.val[t]
  have inside : h < r.val.length := by rw [r.property]; exact lane
  have hx := List.getElem?_eq_getElem inside
  have eq := (valid.2 _ r hr _ _ hx).2
  unfold cell
  rw [hr]
  change ((r.val[h]?).map decodeNative).getD 0 = _
  rw [hx]
  exact eq

theorem slotIdeal {start : U32} {width : U8} {blocks : Slice ClaimRows.Coord} {widths : Slice U8}
    {form : Row} {ratio : U64} {tables : Tables} {out : ClaimRows.Coord} {β : List K}
    (made : weights.slot_windows widths ratio form = .ok tables)
    (blockValues : ∀ i < blocks.val.length, PerClaimTarget.extAt blocks.val i = Lib.eqAt β i)
    (ok : weights.slot_value start width blocks tables.slice = .ok out) :
    decodeNative out = Verifier.slotValue 64 blocks.val.length β (ClaimRows.lane ratio)
      (PerClaimTarget.extAt form.val) start.val width.val := by
  have gen := generated made
  have c : ∀ w ∈ tables.val, canonical w := by
    intro w mem
    obtain ⟨i, found⟩ := List.mem_iff_getElem?.mp mem
    exact wellFormed (gen _ _ found)
  obtain ⟨w, found, checked⟩ := computed _ _ _ _ _ c ok
  have valid := gen _ _ found
  unfold Verifier.slotValue
  rw [checked]
  unfold fromTables
  let b := start.val / 64
  let h := start.val % 64
  let hi := (h + width.val + 63) / 64
  let count := min (min hi w.val.length) (blocks.val.length - b)
  have h64 : h < 64 := Nat.mod_lt _ (by decide)
  have ceil : (start.val % 64 + width.val + 64 - 1) / 64 = hi := by dsimp [hi,h]
  rw [ceil]
  change (∑ t ∈ Finset.range count, PerClaimTarget.extAt blocks.val (b+t) * cell w t h) =
    ∑ t ∈ Finset.range hi, (if b+t < blocks.val.length then Lib.eqAt β (b+t) else 0) *
      Verifier.window 64 (ClaimRows.lane ratio) (PerClaimTarget.extAt form.val) width.val t h
  calc
    _ = ∑ t ∈ Finset.range count, (if b+t < blocks.val.length then Lib.eqAt β (b+t) else 0) *
          Verifier.window 64 (ClaimRows.lane ratio) (PerClaimTarget.extAt form.val) width.val t h := by
      apply Finset.sum_congr rfl
      intro t mem
      have inBound := Finset.mem_range.mp mem
      dsimp [count] at inBound
      rw [ite_eq_left (by omega), blockValues _ (by omega), cellValue valid (by omega) h64]
    _ = _ := by
      apply Finset.sum_subset (Finset.range_mono (by dsimp [count]; omega))
      intro t inHi missing
      have high := Finset.mem_range.mp inHi
      have low : ¬t < count := by simpa only [Finset.mem_range] using missing
      by_cases inside : b+t < blocks.val.length
      · rw [ite_eq_left inside]
        have short : w.val.length ≤ t := by dsimp [count] at low; omega
        rw [valid.1] at short
        rw [show Verifier.window 64 (ClaimRows.lane ratio) (PerClaimTarget.extAt form.val) width.val t h = 0
          from outside _ _ short h64, mul_zero]
      · simp [inside]

#print axioms slotIdeal
end Nightstream.SlotEvaluation
