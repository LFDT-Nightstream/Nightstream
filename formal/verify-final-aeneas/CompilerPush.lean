import DeliverySource
import FieldWordArithmetic
import SourceResult

open compiler_delivery
open Aeneas Aeneas.Std Result ControlFlow CompressionTrace NightstreamFPrime.Spec
open nightstream_fprime bounded_depth bounded_depth.expand package.matrix_program

namespace Nightstream.CompilerPush

abbrev Entry := Usize × U64

def scale (coefficient : U64) (entry : Entry) : Entry :=
  (entry.1, U64.ofNatCore ((entry.2.val * coefficient.val) % fieldModulus)
    (lt_trans (Nat.mod_lt _ (by decide)) (by decide)))

theorem product {factor coefficient value : U64}
    (h : neo_math.field.Fq.Insts.CoreOpsArithMulFqFq.mul factor coefficient = .ok value) :
    value.val = (factor.val * coefficient.val) % fieldModulus := by
  have q : neo_math.field.Q = 18446744073709551557#u64 := by
    unfold neo_math.field.Q neo_params.nightstream_p64_k14.Q
    rfl
  have folded : neo_math.field.TWO_POW_64_MOD_Q = 59#u64 := by
    unfold neo_math.field.TWO_POW_64_MOD_Q
    rw [q]
    rfl
  apply FieldWordArithmetic.mul_value
  simp only [neo_math.field.Fq.Insts.CoreOpsArithMulFqFq.mul, neo_math.field.Fq.reduce128, folded,
    FieldWordArithmetic.mul, FieldWordArithmetic.reduce, FieldWordArithmetic.foldedWord,
    FieldWordArithmetic.correction, lift, bind_ok] at h ⊢
  exact h

private theorem scaledLoop (it : core.slice.iter.Iter Entry) {port out : alloc.vec.Vec Entry} {c : U64}
    (h : append_scaled_loop it port c = .ok out) :
    out.val = port.val ++ (it.slice.val.drop it.i).map (scale c) := by
  unfold append_scaled_loop loop at h
  obtain ⟨step, tick, h⟩ := returned h
  change append_scaled_loop.body c it port = .ok step at tick
  unfold append_scaled_loop.body core.slice.iter.IteratorSliceIter.next at tick
  by_cases room : it.i < it.slice.val.length
  · rw [dite_eq_left (show it.i < it.slice.len from room)] at tick
    simp only [bind_ok] at tick
    obtain ⟨value, multiplied, tick⟩ := returned tick
    obtain ⟨next, pushed, tick⟩ := returned tick
    cases Result.ok.injEq.mp tick
    have after := scaledLoop {it with i := it.i + 1} h
    rw [after, pushValue pushed]
    change (port.val ++ [(it.slice.val[it.i].1, value)]) ++ (it.slice.val.drop (it.i + 1)).map (scale c) = _
    have cell : value = (scale c it.slice.val[it.i]).2 := UScalar.eq_of_val_eq (product multiplied)
    rw [List.drop_eq_getElem_cons room, List.map_cons, List.append_assoc, List.singleton_append, cell]
    rfl
  · rw [dite_eq_right (show ¬ it.i < it.slice.len from room)] at tick
    simp at tick
    subst step
    cases Result.ok.injEq.mp h
    simp [List.drop_eq_nil_of_le (by omega : it.slice.val.length ≤ it.i)]
termination_by it.slice.val.length - it.i

theorem scaled {port out : alloc.vec.Vec Entry} {entries : Slice Entry} {c : U64}
    (h : append_scaled port entries c = .ok out) :
    out.val = port.val ++ entries.val.map (scale c) := by
  unfold append_scaled at h
  simp only [core.slice.Slice.iter, bind_ok] at h
  simpa using scaledLoop ⟨entries,0⟩ h

noncomputable def lookup (b : Builder) (column : Usize) : Result (Option (alloc.vec.Vec Entry)) :=
  std.collections.hash.map.HashMap.get core.cmp.EqUsize Usize.Insts.CoreHashHash
    std.hash.random.RandomState.Insts.CoreHashBuildHasherDefaultHasher (core.borrow.Borrow.Blanket Usize)
    Usize.Insts.CoreHashHash core.cmp.EqUsize b.forms column

def expansion (column : Usize) (coefficient : U64) : Option (alloc.vec.Vec Entry) → List Entry
  | none => [(column, coefficient)]
  | some form => form.val.map (scale coefficient)

def substitute (read : Usize → Result (Option (alloc.vec.Vec Entry))) : List Entry → Result (List Entry)
  | [] => .ok []
  | (column, coefficient) :: cs => do
    let form ← read column
    let rest ← substitute read cs
    .ok (expansion column coefficient form ++ rest)

theorem push {b out : Builder} {column : Usize} {coefficient : U64}
    (h : Builder.push b column coefficient = .ok (.Ok (), out)) :
    column.val < b.width.val ∧ ∃ form, lookup b column = .ok form ∧ out = { b with port := out.port } ∧
      out.port.val = b.port.val ++ expansion column coefficient form := by
  unfold Builder.push at h
  split at h
  · obtain ⟨err, _, h⟩ := returned h
    cases Result.ok.injEq.mp h
  rename_i room
  obtain ⟨form, read, h⟩ := returned h
  refine ⟨by simpa using room, form, read, ?_⟩
  cases form with
  | none =>
    obtain ⟨next, wrote, h⟩ := returned h
    cases Result.ok.injEq.mp h
    exact ⟨rfl, pushValue wrote⟩
  | some entries =>
    obtain ⟨next, wrote, h⟩ := returned h
    cases Result.ok.injEq.mp h
    exact ⟨rfl, by simpa [expansion, alloc.vec.Vec.deref] using scaled (entries := entries.deref) wrote⟩

end Nightstream.CompilerPush
