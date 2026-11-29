import ResolvedBlock
import ResolvedInit

open Aeneas Aeneas.Std Result CompressionTrace
open compiler_delivery compiler_delivery.nightstream_fprime bounded_depth expand

namespace Nightstream.ResolvedStorage

open ResolvedRead (Buckets read)

private def selection (column position : Nat) (xs : List Piece) (prior : Option (Nat × Nat)) :=
  ((blockStarts xs).zipIdx position).foldl (fun old p => OutputSelection.applyBlock column p.1 p.2 old) prior

private theorem selection_cons (column position : Nat) (p : Piece) (xs : List Piece) (prior) :
    selection column position (p :: xs) prior =
      selection column (position + (blockStarts [p]).length) xs (selection column position [p] prior) := by
  have starts : blockStarts (p :: xs) = blockStarts [p] ++ blockStarts xs := by cases p <;> rfl
  simp only [selection, starts, List.zipIdx_append, List.foldl_append]

attribute [local simp] core.result.Result.Insts.CoreOpsTry.branch
  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual

private theorem fillLoop (iter : core.slice.iter.Iter Piece) (sbox width pos col : Usize)
    (bs out : Buckets) (prior : Option (Nat × Nat))
    (count : pos.val ≤ iter.i) (size : bs.val.length = iter.slice.val.length)
    (old : Cell sbox.val width prior (read bs col))
    (h : fill_outputs_loop iter sbox width bs pos = .ok (.Ok (),out)) :
    Cell sbox.val width (selection col.val pos.val (iter.slice.val.drop iter.i) prior) (read out col) := by
  unfold fill_outputs_loop loop at h
  obtain ⟨result, step, rest⟩ := returned h
  change fill_outputs_loop.body sbox width iter bs pos = .ok result at step
  unfold fill_outputs_loop.body core.slice.iter.IteratorSliceIter.next at step
  by_cases more : iter.i < iter.slice.val.length
  · rw [dite_eq_left (show iter.i < iter.slice.len from more)] at step
    simp only [bind_ok] at step
    obtain ⟨⟨res, mid⟩, wrote, step⟩ := returned step
    cases res with
    | Err e =>
      simp at step
      subst result
      cases Result.ok.injEq.mp rest
    | Ok next =>
      simp at step
      subst result
      have room : pos.val + 1 < UScalar.size .Usize := by
        have limit := iter.slice.len.hSize
        change iter.slice.val.length < _ at limit
        omega
      let p := iter.slice.val[iter.i]
      have advance := piece (p := p) room (by omega) old wrote
      obtain ⟨position, length, cell⟩ := advance
      have single : (blockStarts [p]).length ≤ 1 := by cases p <;> simp [blockStarts]
      rw [List.drop_eq_getElem_cons more, selection_cons, ← position]
      exact fillLoop {iter with i := iter.i + 1} sbox width next col mid out _ (by dsimp; omega)
        (length.trans size) cell rest
  · rw [dite_eq_right (show ¬iter.i < iter.slice.len from more)] at step
    simp at step
    subst result
    cases Result.ok.injEq.mp rest
    simpa [selection, blockStarts, List.drop_eq_nil_of_le (by omega : iter.slice.val.length ≤ iter.i)] using old
termination_by iter.slice.val.length - iter.i
decreasing_by omega

theorem reference {p : StepPackage} {forms : ResolvedForms} (native : p.native = none)
    (run : expand.StepPackage.resolved_forms p = .ok (.Ok forms)) (column : Usize) :
    ∃ actual, ResolvedForms.get forms column = .ok actual ∧
      Cell p.sbox_start.val p.width (OutputSelection.select (blockStarts p.pieces.val) column.val) actual := by
  simp only [expand.StepPackage.resolved_forms, native, core.option.Option.is_none] at run
  unfold expand.StepPackage.reference_forms at run
  obtain ⟨bs, fresh, run⟩ := returned run
  obtain ⟨⟨r,out⟩, fill, run⟩ := returned run
  cases r with
  | Err e => simp at run
  | Ok u =>
    cases u
    simp at run
    subst forms
    obtain ⟨size, empty⟩ := ResolvedInit.empty fresh
    refine ⟨_, ResolvedRead.get out column, ?_⟩
    unfold fill_outputs at fill
    simp only [core.slice.Slice.iter, bind_ok] at fill
    have initial : Cell p.sbox_start.val p.width none (read bs column) := by
      rw [emptyRead empty]
      trivial
    have trace := fillLoop ⟨p.pieces.deref,0⟩ _ _ 0#usize column bs out none (Nat.zero_le _)
      (by simpa [alloc.vec.Vec.deref, Slice.from_val] using size) initial fill
    simpa only [List.drop_zero, alloc.vec.Vec.deref, Slice.from_val, selection, OutputSelection.select,
      show (0#usize).val = 0 from rfl] using trace

open Lean Elab Command in
run_cmd do
  let mut allowed := [``propext, ``Classical.choice, ``Quot.sound]
  for source in [``expand.StepPackage.resolved_forms, ``ResolvedForms.get] do
    allowed := (← liftCoreM <| collectAxioms source).toList ++ allowed
  let deps ← liftCoreM <| collectAxioms ``reference
  let extra := deps.toList.filter fun d => !allowed.contains d
  unless extra.isEmpty do throwError "unexpected resolved table assumptions {extra}"

end Nightstream.ResolvedStorage
