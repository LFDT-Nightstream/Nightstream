import MatrixGroups

open Aeneas Aeneas.Std Result nightstream CompressionTrace
open nightstream.neo_ccs.sparse
open NightstreamFPrime.Spec

noncomputable section
namespace Nightstream.PhysicalRows

private def ranges (ports : FactoredPorts) (i : ℕ) : Option (ℕ × ℕ × ℕ × ℕ) := do
  match ports with
  | .Offsets offsets =>
    let start ← offsets.val[i]?
    let stop ← offsets.val[i + 1]?
    return (start.val, stop.val, start.val, stop.val)
  | .Shared ports _ =>
    let p ← ports.val[i]?
    return (p.slot_start.val, p.slot_start.val + p.len.val,
      p.coefficient_start.val, p.coefficient_start.val + p.len.val)

def entries (e : FactoredEntries) (i : ℕ) : List (ℕ × F) := Id.run do
  let some (a,b,c,d) := ranges e.ports i | return []
  let slots := (e.slots.val.drop a).take (b - a)
  let coefficients := (e.coefficients.val.drop c).take (d - c)
  return (slots.zip coefficients).map fun (slot,v) => (slot.val, ClaimRows.lane v)

private theorem add_without_wrap (a b : Usize) (h : a.val ≤ (a.wrapping_add b).val) :
    (a.wrapping_add b).val = a.val + b.val := by
  rw [Usize.wrapping_add_val_eq] at h ⊢
  let m := UScalar.size .Usize
  have ha := a.hSize
  have hb := b.hSize
  by_cases room : a.val + b.val < m
  · exact Nat.mod_eq_of_lt room
  · have rem : a.val + b.val - m < m := by change a.val + b.val - UScalar.size .Usize < UScalar.size .Usize; omega
    rw [Nat.mod_eq_sub_mod (by omega : m ≤ a.val + b.val), Nat.mod_eq_of_lt rem] at h
    change a.val ≤ a.val + b.val - UScalar.size .Usize at h
    omega

private theorem rangeRead {α : Type} {s out : Slice α} {a b : Usize}
    (h : core.slice.index.SliceIndexRangeUsizeSlice.index ⟨a,b⟩ s = .ok out) :
    a.val ≤ b.val ∧ b.val ≤ s.val.length ∧ out.val = (s.val.drop a.val).take (b.val - a.val) := by
  unfold core.slice.index.SliceIndexRangeUsizeSlice.index at h
  split at h
  next room =>
    cases Result.ok.injEq.mp h
    exact ⟨room.1, room.2, by rw [Slice.from_val]; rfl⟩
  next => simp at h

private theorem boundsRead (p : FactoredPorts) (i a b c d : Usize)
    (ok : p.bounds i = .ok (a,b,c,d)) (spanSlots : a.val ≤ b.val) (spanCoeffs : c.val ≤ d.val) :
    ranges p i.val = some (a.val, b.val, c.val, d.val) ∧ b.val - a.val = d.val - c.val := by
  cases p with
  | Offsets offsets =>
    unfold FactoredPorts.bounds at ok
    obtain ⟨start, startOk, ok⟩ := returned ok
    simp only [lift, bind_ok] at ok
    obtain ⟨stop, stopOk, ok⟩ := returned ok
    cases Result.ok.injEq.mp ok
    have left := MatrixDispatch.readSlice startOk
    have right := MatrixDispatch.readSlice stopOk
    have room : i.val < offsets.val.length := List.getElem?_eq_some_iff.mp left |>.1
    rw [sliceNextIndex offsets i room] at right
    simp [ranges, left, right]
  | Shared ports count =>
    unfold FactoredPorts.bounds at ok
    obtain ⟨record, read, ok⟩ := returned ok
    simp only [lift, bind_ok] at ok
    cases Result.ok.injEq.mp ok
    have ls := add_without_wrap _ _ spanSlots
    have cs := add_without_wrap _ _ spanCoeffs
    simp only [U32.cast_Usize_val_eq] at ls cs
    simp [ranges, MatrixDispatch.readSlice read, ls, cs]

theorem port (e : FactoredEntries) (i : Usize) {slots : Slice U32} {coefficients : Slice U64}
    (ok : e.port i = .ok (slots, coefficients)) :
    (slots.val.zip coefficients.val).map (fun (slot,v) => (slot.val, ClaimRows.lane v)) = entries e i.val
    ∧ slots.val.length = coefficients.val.length := by
  unfold FactoredEntries.port at ok
  obtain ⟨⟨a,b,c,d⟩, bounds, rest⟩ := returned ok
  obtain ⟨s, ss, rest⟩ := returned rest
  obtain ⟨t, ts, rest⟩ := returned rest
  cases Result.ok.injEq.mp rest
  obtain ⟨hs, sroom, hs'⟩ := rangeRead ss
  obtain ⟨ht, troom, ht'⟩ := rangeRead ts
  obtain ⟨rr, len⟩ := boundsRead _ _ _ _ _ _ bounds hs ht
  constructor
  · simp [entries, rr, hs', ht']
  · rw [hs', ht']
    simp only [List.length_take, List.length_drop]
    omega

open neo_reductions.superneo_eval.factored (FactoredRows)

def matrix (rows : FactoredRows) : Compression.Verifier.Factored F where
  rows := rows.shape.rows.val
  columns := rows.shape.columns.val
  entries m r := entries rows.entries (rows.shape.matrices.val * r + m)
  start i := (rows.slots.starts.val[i]?.map UScalar.val).getD 0
  width i := (rows.slots.widths.val[i]?.map UScalar.val).getD 0
  ratio := ClaimRows.lane rows.slots.ratio

theorem rowPort (rows : FactoredRows) (row matrix : Usize) {slots : Slice U32} {coefficients : Slice U64}
    (fits : rows.shape.matrices.val * row.val + matrix.val < UScalar.size .Usize)
    (ok : rows.port row matrix = .ok (slots, coefficients)) :
    (slots.val.zip coefficients.val).map (fun (slot,v) => (slot.val, ClaimRows.lane v)) =
      (PhysicalRows.matrix rows).entries matrix.val row.val
    ∧ slots.val.length = coefficients.val.length := by
  unfold FactoredRows.port at ok
  simp only [lift, bind_ok] at ok
  have h := port _ _ ok
  rw [Usize.wrapping_add_val_eq, Usize.wrapping_mul_val_eq,
    Nat.mod_eq_of_lt (by omega : rows.shape.matrices.val * row.val < _), Nat.mod_eq_of_lt fits] at h
  exact h

#print axioms port
#print axioms rowPort
end Nightstream.PhysicalRows
