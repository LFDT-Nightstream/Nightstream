import DeliverySource

open Aeneas Aeneas.Std Result
open compiler_delivery.nightstream_fprime.bounded_depth.expand

namespace Nightstream.ResolvedRead

abbrev Entries := alloc.vec.Vec (Usize × U64)
abbrev Bucket := alloc.vec.Vec (Usize × Entries)
abbrev Buckets := alloc.vec.Vec Bucket

def read (bs : Buckets) (c : Usize) : Option Entries :=
  ((bs.val[c.val % bs.val.length]?).map (·.val) |>.getD []).foldl
    (fun old pair => if pair.1 = c then some pair.2 else old) none

private theorem indexAt {α : Type} (v : alloc.vec.Vec α) (i : Usize) (room : i.val < v.val.length) :
    v.index_usize i = .ok v.val[i.val] := by
  unfold alloc.vec.Vec.index_usize
  change (match v.val[i.val]? with | none => Result.fail .arrayOutOfBounds | some x => Result.ok x) = _
  rw [List.getElem?_eq_getElem room]

private theorem scan (bucket : Bucket) (c i : Usize) (bound : i.val ≤ bucket.val.length) :
    ResolvedForms.get_loop c bucket i = .ok ((bucket.val.take i.val).foldl
      (fun old pair => if pair.1 = c then some pair.2 else old) none) := by
  unfold ResolvedForms.get_loop loop
  by_cases zero : i = 0#usize
  · subst i
    simp [ResolvedForms.get_loop.body]
  have positive : i.val ≠ 0 := fun h => zero (UScalar.eq_of_val_eq h)
  let j := i.wrapping_sub 1#usize
  have decrement : j.val + 1 = i.val := by
    change (i.wrapping_sub 1#usize).val + 1 = _
    rw [Usize.wrapping_sub_val_eq]
    have limit := i.hSize
    rw [show (1#usize).val = 1 by rfl,
      show i.val + (UScalar.size .Usize - 1) = (i.val - 1) + UScalar.size .Usize by omega,
      Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    omega
  have room : j.val < bucket.val.length := by omega
  have idx : bucket.index (core.slice.index.SliceIndexUsizeSlice _) j = .ok bucket.val[j.val] := by
    rw [alloc.vec.Vec.index_slice_index]
    exact indexAt _ _ room
  have takeEntries : bucket.val.take i.val = bucket.val.take j.val ++ [bucket.val[j.val]] := by
    rw [← decrement, List.take_succ_eq_append_getElem room]
  simp only [takeEntries, List.foldl_append, List.foldl_cons, List.foldl_nil]
  have step : ResolvedForms.get_loop.body c bucket i = .ok
      (if bucket.val[j.val].1 = c then .done (some bucket.val[j.val].2) else .cont j) := by
    simp only [ResolvedForms.get_loop.body, bne_iff_ne, lift, bind_ok]
    rw [ite_eq_left zero]
    rw (config := { transparency := .all }) [idx, bind_ok]
    obtain ⟨key, form, pair⟩ : ∃ key form, bucket.val[j.val] = (key,form) := ⟨_,_,Prod.eta _⟩
    rw (config := { transparency := .all }) [pair]
    by_cases same : key = c <;> simp [same, j]
  rw [step, bind_ok]
  by_cases hit : bucket.val[j.val].1 = c
  · simp [hit]
  · simp only [ite_eq_right hit]
    exact scan bucket c j (by omega)
termination_by i.val
decreasing_by change j.val < i.val; omega

theorem get (bs : Buckets) (c : Usize) :
    ResolvedForms.get (.Reference bs) c = .ok (read bs c) := by
  unfold ResolvedForms.get
  dsimp only
  by_cases empty : bs.len = 0#usize
  · rw [ite_eq_left empty]
    have zero : bs.val = [] := List.length_eq_zero_iff.mp (congrArg UScalar.val empty)
    simp [read, zero]
  · rw [ite_eq_right empty]
    have nz : bs.len.val ≠ 0 := fun h => empty (UScalar.eq_of_val_eq h)
    have hr := UScalar.rem_spec c nz
    cases reduced : (c % bs.len : Result Usize) with
    | div => simp [reduced] at hr
    | vis => simp [reduced] at hr
    | ret index =>
      rw [reduced, WP.spec_ok] at hr
      have value : index.val = c.val % bs.val.length := hr
      have pos : 0 < bs.val.length := Nat.pos_of_ne_zero nz
      have room : index.val < bs.val.length := value ▸ Nat.mod_lt _ pos
      have idx : bs.index (core.slice.index.SliceIndexUsizeSlice _) index = .ok bs.val[index.val] := by
        rw [alloc.vec.Vec.index_slice_index]
        exact indexAt _ _ room
      simp only [bind_ok]
      rw (config := { transparency := .all }) [idx, bind_ok, scan _ c _ (by rfl)]
      simp [read, ← value, List.getElem?_eq_getElem room]

open Lean Elab Command compiler_delivery in
run_cmd do
  let native := [``std.collections.hash.map.HashMap.get, ``Usize.Insts.CoreHashHash,
    ``std.hash.random.RandomState.Insts.CoreHashBuildHasherDefaultHasher]
  let mut allowed := [``propext, ``Quot.sound, ``Classical.choice]
  for decl in native do
    allowed := (← liftCoreM <| collectAxioms decl).toList ++ allowed
  let deps ← liftCoreM <| collectAxioms ``get
  let extra := deps.toList.filter fun d => !allowed.contains d
  unless extra.isEmpty do throwError "unexpected reference bucket read assumptions {extra}"

end Nightstream.ResolvedRead
