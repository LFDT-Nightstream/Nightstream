import TerminalFactors

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.TerminalKey

private abbrev Native := ClaimRows.Coord
private abbrev W := akita.requests.Word

def useAt (u : weights.Use) : Algebra.Use K :=
  ⟨decodeNative u.coefficient, u.point.val.map decodeNative, u.blocks.val⟩

def cellUse (point : List K) (power : K) (cell : layout.Cells) : Algebra.Use K :=
  ⟨power * (⟨cell.witness.offset.val, cell.witness.vars.val⟩ : Verifier.Slice).selector point,
    (point.take cell.witness.vars.val).drop 6, cell.blocks.val⟩

private theorem copyLoop (xs : Slice Native) (acc out : alloc.vec.Vec Native)
    (h : weights.copy_point_loop xs acc = .ok out) : out.val = acc.val ++ xs.val.drop acc.val.length := by
  unfold weights.copy_point_loop loop at h
  obtain ⟨_, body, go⟩ := returned h
  unfold weights.copy_point_loop.body at body
  dsimp only at body
  split at body
  next room =>
    change acc.val.length < xs.val.length at room
    obtain ⟨v, read, body⟩ := returned body
    obtain ⟨next, push, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have ix := Slice.index_usize_spec xs acc.len room
    rw [read, WP.spec_ok] at ix
    change v = xs.val[acc.val.length] at ix
    have add := pushValue push
    have more : next.val.length = acc.val.length + 1 := by simp [add]
    rw [copyLoop xs next out go, more, add, List.drop_eq_getElem_cons room, ix]
    simp
  next stop =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp go
    change ¬acc.val.length < xs.val.length at stop
    simp [List.drop_eq_nil_of_le (Nat.le_of_not_lt stop)]
termination_by xs.val.length - acc.val.length

theorem copyPoint {xs : Slice Native} {out : alloc.vec.Vec Native} (h : weights.copy_point xs = .ok out) :
    out.val = xs.val := by
  have eq := copyLoop xs _ out h
  change out.val = [] ++ xs.val.drop 0 at eq
  simpa only [List.drop_zero, List.nil_append] using eq

theorem six {i : Usize} (h : layout.LANE_VARS = .ok i) : i = 6#usize := by
  unfold layout.LANE_VARS at h
  obtain ⟨_, _, h⟩ := returned h
  obtain ⟨_, _, h⟩ := returned h
  exact (Result.ok.injEq.mp h).symm

private theorem blockPoint {rho s : Slice Native} {vars : Usize}
    (h : core.slice.index.Slice.index (core.slice.index.SliceIndexRangeUsizeSlice Native) rho
      ⟨6#usize, vars⟩ = .ok s) : s.val.map decodeNative = ((rho.val.map decodeNative).take vars.val).drop 6 := by
  change core.slice.index.SliceIndexRangeUsizeSlice.index _ _ = _ at h
  unfold core.slice.index.SliceIndexRangeUsizeSlice.index at h
  split at h
  next ok =>
    cases Result.ok.injEq.mp h
    change (6 : ℕ) ≤ vars.val ∧ _ at ok
    simp [Slice.from_val, List.slice, List.map_take, List.map_drop, List.take_drop, Nat.add_sub_of_le ok.1]
  next => exact (fail_not_ok h).elim

private def rowUses (rho : List K) (mu power : K) : List layout.Cells → List (Algebra.Use K)
  | [] => []
  | c :: cs => cellUse rho power c :: rowUses rho mu (power * mu) cs

private theorem useLoop (rho : Slice Native) (cells : Slice layout.Cells) (acc : alloc.vec.Vec weights.Use)
    (mu power : W) (out : alloc.vec.Vec weights.Use)
    (h : weights.claim_uses_loop rho cells acc mu power = .ok out) :
    out.val.map useAt = acc.val.map useAt ++ rowUses (rho.val.map decodeNative)
      (decode mu) (decode power) (cells.val.drop acc.val.length) := by
  unfold weights.claim_uses_loop loop at h
  obtain ⟨_, body, go⟩ := returned h
  unfold weights.claim_uses_loop.body at body
  dsimp only at body
  split at body
  next room =>
    change acc.val.length < cells.val.length at room
    obtain ⟨cell, read, body⟩ := returned body
    obtain ⟨sel, selected, body⟩ := returned body
    simp only [coordinate_projection, bind_ok] at body
    obtain ⟨coeff, product, body⟩ := returned body
    obtain ⟨v, converted, body⟩ := returned body
    obtain ⟨lanes, sixLanes, body⟩ := returned body
    obtain ⟨s, cut, body⟩ := returned body
    obtain ⟨pt, copy, body⟩ := returned body
    obtain ⟨next, push, body⟩ := returned body
    obtain ⟨p', mult, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have ix := Slice.index_usize_spec cells acc.len room
    rw [read, WP.spec_ok] at ix
    change cell = cells.val[acc.val.length] at ix
    have add := pushValue push
    have more : next.val.length = acc.val.length + 1 := by simp [add]
    have sel' := TerminalFactors.selector selected
    have coeff' := (decode_coordinate converted).trans (decode_word_mul product)
    have pt' := blockPoint (six sixLanes ▸ cut)
    rw [useLoop rho cells next mu p' out go, more, add, List.map_append, decode_word_mul mult,
      List.drop_eq_getElem_cons room, ← ix, rowUses]
    simp [useAt, cellUse, coeff', show decode (coordinateWord sel) = decodeNative sel by rfl, sel',
      copyPoint copy, pt']
  next stop =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp go
    change ¬acc.val.length < cells.val.length at stop
    simp [List.drop_eq_nil_of_le (Nat.le_of_not_lt stop), rowUses]
termination_by cells.val.length - acc.val.length

private theorem indexed (rho : List K) (mu : K) (n : ℕ) (cells : List layout.Cells) :
    rowUses rho mu (mu ^ n) cells =
      List.ofFn (fun i : Fin cells.length => cellUse rho (mu ^ (n + i.val)) (cells.get i)) := by
  induction cells generalizing n with
  | nil => simp [rowUses]
  | cons c cs ih =>
    rw [rowUses, ← pow_succ, ih, List.ofFn_succ]
    simp only [Fin.val_zero, Nat.add_zero, List.get_eq_getElem, List.getElem_cons_zero, Fin.val_succ,
      List.getElem_cons_succ, List.cons.injEq, true_and]
    congr 1
    funext i
    rw [show n + 1 + i.val = n + (i.val + 1) by omega]

theorem claim_uses {rho : Slice Native} {cells : Slice layout.Cells} {mu : Native} {out : alloc.vec.Vec weights.Use}
    (h : weights.claim_uses rho cells mu = .ok out) :
    out.val.map useAt = List.ofFn (fun i : Fin cells.val.length =>
      cellUse (rho.val.map decodeNative) (decodeNative mu ^ i.val) (cells.val.get i)) := by
  unfold weights.claim_uses at h
  simp only [coordinate_projection, bind_ok] at h
  have eq := useLoop rho cells _ _ _ out h
  change out.val.map useAt = [] ++ rowUses (rho.val.map decodeNative) (decodeNative mu) (decode akita.requests.Word.ONE)
    (cells.val.drop 0) at eq
  simp only [List.nil_append, List.drop_zero, show decode akita.requests.Word.ONE = 1 by unfold akita.requests.Word.ONE; rfl] at eq
  refine eq.trans ?_
  simpa only [pow_zero, Nat.zero_add] using indexed (rho.val.map decodeNative) (decodeNative mu) 0 cells.val

theorem uses_claims {layout : layout.Layout} {ch : weights.Challenges} {rho : Slice Native} {u : weights.Uses}
    (h : weights.Uses.new layout ch rho = .ok u) :
    u.claims.val.map useAt = List.ofFn (fun i : Fin layout.cells.val.length =>
      cellUse (rho.val.map decodeNative) (decodeNative ch.mu ^ i.val) (layout.cells.val.get i)) := by
  unfold weights.Uses.new at h
  obtain ⟨_, _, h⟩ := returned h
  obtain ⟨_, _, h⟩ := returned h
  obtain ⟨_, _, h⟩ := returned h
  obtain ⟨claims, made, h⟩ := returned h
  cases Result.ok.injEq.mp h
  let rows (cs : List ns_compress.layout.Cells) := List.ofFn (fun i : Fin cs.length =>
    cellUse (rho.val.map decodeNative) (decodeNative ch.mu ^ i.val) (cs.get i))
  have same : layout.cells.deref.val = layout.cells.val := by simp [alloc.vec.Vec.deref]
  exact (claim_uses made).trans (congrArg rows same)

end Nightstream.TerminalKey
