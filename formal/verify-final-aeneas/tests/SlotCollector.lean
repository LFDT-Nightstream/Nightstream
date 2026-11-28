import MatrixDelivery

open Aeneas Aeneas.Std Result nightstream ns_compress Nightstream

namespace Nightstream.SlotCollectorTest

private abbrev Collector := ∀ {A : Type}, core.ops.function.Fn A (U32 × U8) ClaimRows.Coord →
  Slice U32 → Slice U8 → A → Result (alloc.vec.Vec ClaimRows.Coord)

private def Ordered (collect : Collector) : Prop :=
  ∀ {A : Type} (op : core.ops.function.Fn A (U32 × U8) ClaimRows.Coord) starts widths arg out,
    collect op starts widths arg = .ok out →
    List.Forall₂ (fun p v => op.call arg p = .ok v) (starts.val.zip widths.val) out.val

example : Ordered (@weights.map_slots) ↔ MatrixDelivery.CompleteCollect := Iff.rfl

private def coord (x : U64) : ClaimRows.Coord := ⟨Array.make 2#usize [x, 0#u64], ()⟩
private def zeroFilled : Collector := fun _ starts widths _ =>
  ok (alloc.vec.Vec.from (List.replicate (min starts.val.length widths.val.length) (coord 0#u64)) (by
    simpa only [List.length_replicate] using (min_le_left _ widths.val.length).trans (Slice.property starts)))

example {A : Type} (op : core.ops.function.Fn A (U32 × U8) ClaimRows.Coord) starts widths arg out
    (returned : zeroFilled op starts widths arg = .ok out) :
    out.val.length = min starts.val.length widths.val.length := by
  cases Result.ok.injEq.mp returned
  simp only [alloc.vec.Vec.from_val, List.length_replicate]

private abbrev fieldOne := coord 1#u64
private def unitRow := Array.make 64#usize (List.replicate 64 fieldOne)
private def window : SlotEvaluation.Window := alloc.vec.Vec.from [unitRow] (by scalar_tac)
private def capture : weights.slot_values.closure :=
  (Slice.from [fieldOne] (by scalar_tac), alloc.vec.Vec.from [alloc.vec.Vec.new _, window] (by scalar_tac))
private abbrev callback := weights.slot_values.closure.Insts.CoreOpsFunctionFnPairU32U8BinomialExtensionFieldFqFq2

private theorem callback_returns_one : callback.call capture (0#u32, 1#u8) = .ok fieldOne := by
  change weights.slot_value _ _ _ _ = .ok _
  unfold weights.slot_value neo_math.ring.D
  simp only [lift, bind_ok]
  have c0 : UScalar.cast .Usize (0#u32) = 0#usize := by scalar_tac
  have c1 : core.convert.num.FromUsizeU8.from (1#u8) = 1#usize := by scalar_tac
  rw [c0, c1]
  have d : (0#usize / 64#usize : Result Usize) = .ok (0#usize) := by rfl
  have r : (0#usize % 64#usize : Result Usize) = .ok (0#usize) := by rfl
  simp only [d, r, bind_ok]
  have index : capture.2.deref.index_usize 1#usize = .ok window := by rfl
  have suffix : core.slice.index.Slice.index (core.slice.index.SliceIndexRangeFromUsizeSlice _) capture.1 ⟨0#usize⟩ = .ok capture.1 := by rfl
  have hi : core.num.Usize.div_ceil (Usize.wrapping_add 0#usize 1#usize) 64#usize = .ok (1#usize) := by
    change UScalar.div_ceil _ _ = _
    simp [UScalar.div_ceil, UScalar.eq_equiv, Usize.wrapping_add_val_eq, Nat.ceilDiv_eq_add_pred_div]
    have small : 1 < Usize.size := by simpa using (1#usize).hSize
    rw [Nat.mod_eq_of_lt small]
  dsimp only [capture] at index suffix
  simp only [index, suffix, hi, bind_ok]
  let zero : neo_math.field.UnreducedProducts := ⟨0#u128, 0#u64⟩
  let one : neo_math.field.UnreducedProducts := ⟨1#u128, 0#u64⟩
  let initial : neo_math.field.ProductSum := Array.make 2#usize [zero, zero]
  let final : neo_math.field.ProductSum := Array.make 2#usize [one, zero]
  have nextIx : Usize.wrapping_add 0#usize 1#usize = 1#usize := by
    apply UScalar.eq_of_val_eq
    simpa [Usize.wrapping_add_val_eq] using Usize.val_mod_size_eq (1#usize)
  have init : neo_math.field.ProductSum.Insts.CoreDefaultDefault.default = .ok initial := by
    simp [neo_math.field.ProductSum.Insts.CoreDefaultDefault.default, core.default.DefaultArray.default,
      neo_math.field.UnreducedProducts.Insts.CoreDefaultDefault.default, initial, zero, Array.repeat, Array.make]
  have added : initial.add fieldOne fieldOne = .ok final := by
    simp [U64.size, U64.numBits, U128.size, U128.numBits, UScalarTy.numBits, neo_math.field.ProductSum.add,
      neo_math.field.Q, neo_params.nightstream_p64_k14.Q,
      initial, final, zero, one, fieldOne, coord, Array.index_usize, Array.make_val, lift, bind_ok]
    all_goals try rfl
  have reduce (x : U128) (v : U64) (eq : (x = 0#u128 ∧ v = 0#u64) ∨ (x = 1#u128 ∧ v = 1#u64)) :
      neo_math.field.Fq.reduce128 x = .ok v := by
    rcases eq with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
      unfold neo_math.field.Fq.reduce128 neo_math.field.TWO_POW_64_MOD_Q neo_math.field.Q neo_params.nightstream_p64_k14.Q <;>
      simp only [lift, bind_ok] <;> rfl
  have r0 := reduce 0#u128 0#u64 (Or.inl ⟨rfl, rfl⟩)
  have r1 := reduce 1#u128 1#u64 (Or.inr ⟨rfl, rfl⟩)
  have p128 : neo_math.field.TWO_POW_128_MOD_Q = .ok 3481#u64 := by
    unfold neo_math.field.TWO_POW_128_MOD_Q neo_math.field.TWO_POW_64_MOD_Q neo_math.field.Q neo_params.nightstream_p64_k14.Q
    rfl
  have mul0 : U128.wrapping_mul (UScalar.cast .U128 (0#u64)) (UScalar.cast .U128 (3481#u64)) = 0#u128 := by rfl
  have fin : final.value = .ok fieldOne := by
    simp [neo_math.field.ProductSum.value, neo_math.field.UnreducedProducts.value, r0, r1, mul0, p128,
      neo_math.field.Q, neo_params.nightstream_p64_k14.Q,
      U64.size, U64.numBits, UScalarTy.numBits, final, zero, one, fieldOne, coord, Array.index_usize, Array.make_val, lift, bind_ok]
    all_goals try rfl
  simp only [init, bind_ok]
  change (do let t ← weights.slot_value_loop 0#usize window capture.1 1#usize initial 0#usize; t.value) = _
  have b0 : weights.slot_value_loop.body 0#usize window capture.1 1#usize initial 0#usize =
      .ok (ControlFlow.cont (final, 1#usize)) := by
    unfold weights.slot_value_loop.body
    have pos : 0#usize < 1#usize := by decide
    simp only [pos, ite_true]
    have hb : capture.1.index_usize 0#usize = .ok fieldOne := rfl
    have hr : alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice _) window 0#usize = .ok unitRow := rfl
    have hv : unitRow.index_usize 0#usize = .ok fieldOne := rfl
    simp only [hb, hr, hv, added, bind_ok, lift]
    rw [nextIx]
  have b1 : weights.slot_value_loop.body 0#usize window capture.1 1#usize final 1#usize =
      .ok (ControlFlow.done final) := by
    unfold weights.slot_value_loop.body
    simp
  unfold weights.slot_value_loop loop
  simp only [b0, bind_ok]
  rw [loop]
  simp only [b1, bind_ok]
  exact (bind_ok final neo_math.field.ProductSum.value).trans fin

private theorem wrongSlot : ¬ Ordered @zeroFilled := by
  intro h
  let starts := Slice.from [0#u32] (by scalar_tac)
  let widths := Slice.from [1#u8] (by scalar_tac)
  have paired := h callback starts widths capture _ rfl
  simp only [starts, widths, Slice.from_val, List.zip_cons_cons, List.zip_nil_left, alloc.vec.Vec.from_val,
    List.length_cons, List.length_nil, min_self] at paired
  have call := paired.get (i := 0) (by decide) (by decide)
  change callback.call capture (0#u32, 1#u8) = .ok (coord 0#u64) at call
  have eq := Result.ok.injEq.mp (callback_returns_one.symm.trans call)
  have unequal : fieldOne ≠ coord 0#u64 := by
    intro h
    have value := congrArg (fun v : ClaimRows.Coord => v.value.val[0]!.val) h
    exact (by decide : (1 : Nat) ≠ 0) value
  exact unequal eq

open Lean Elab Command in
run_cmd do
  let deps ← liftCoreM <| collectAxioms ``wrongSlot
  let extra := deps.toList.filter (fun d => !([``propext, ``Classical.choice, ``Quot.sound].contains d))
  unless extra.isEmpty do throwError "Unexpected assumptions in the slot counterexample: {extra}"

end Nightstream.SlotCollectorTest
