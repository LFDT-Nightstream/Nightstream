import ResolvedInit
import SourceResult
import OutputSelection

open Aeneas Aeneas.Std Result ControlFlow CompressionTrace
open compiler_delivery compiler_delivery.nightstream_fprime bounded_depth expand

namespace Nightstream.ResolvedStorage

open ResolvedRead (Bucket Buckets Entries read)

def blockStarts : List Piece → List Nat
  | [] => []
  | .Rows _ :: rest | .Ring .. :: rest => blockStarts rest
  | .Block start _ :: rest => start.val :: blockStarts rest

def Cell (sboxStart : Nat) (width : Usize) : Option (Nat × Nat) → Option Entries → Prop
  | none, none => True
  | some (pos, lane), some entries => lane < 16 ∧ ∃ first index : Usize,
      first.val = sboxStart + pos * 150 + 134 ∧ index.val = lane ∧
      output_lane.output_lane first index width = .ok (.Ok entries)
  | _, _ => False

private theorem appended {bs next : Buckets} {index : Usize} {bucket fresh : Bucket}
    {back : Bucket → Buckets} {key : Usize} {form : Entries}
    (inside : index.val < bs.val.length) (address : index.val = key.val % bs.val.length)
    (mutable : bs.index_mut (core.slice.index.SliceIndexUsizeSlice Bucket) index = .ok (bucket,back))
    (pushed : bucket.push (key,form) = .ok fresh) (after : next = back fresh) :
    next.val.length = bs.val.length ∧ ∀ query, read next query =
      if key = query then some form else read bs query := by
  rw [alloc.vec.Vec.index_mut_slice_index] at mutable
  have spec := alloc.vec.Vec.index_mut_usize_spec bs index inside
  rw [mutable, WP.spec_ok] at spec
  obtain ⟨rfl,rfl⟩ := spec
  subst next
  have appended := pushValue pushed
  simp only [alloc.vec.Vec.set_val_eq, List.length_set, true_and]
  intro query
  unfold ResolvedRead.read
  simp only [alloc.vec.Vec.set_val_eq, List.length_set, List.getElem?_set]
  by_cases same : index.val = query.val % bs.val.length
  · rw [← same]
    simp [inside, appended, List.foldl_append]
  · have diff : key ≠ query := fun h => same (h ▸ address)
    simp [same, diff]

theorem emptyRead {bs : Buckets} (empty : ∀ b ∈ bs.val, b.val = []) (c : Usize) :
    read bs c = none := by
  unfold ResolvedRead.read
  cases h : bs.val[c.val % bs.val.length]? with
  | none => rfl
  | some b => simp [empty b (List.mem_of_getElem? h)]

attribute [local simp] core.result.Result.Insts.CoreOpsTry.branch
  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual

private theorem lanes (bs out : Buckets) (start first width count lane col : Usize)
    (sbox pos : Nat) (prev : Option (Nat × Nat))
    (fits : start.val + 1096 ≤ UScalar.size .Usize) (address : first.val = sbox + pos * 150 + 134)
    (size : bs.val.length = count.val) (nonzero : count.val ≠ 0) (old : Cell sbox width prev (read bs col))
    (run : output_block_loop bs start first width count lane = .ok (.Ok (),out)) :
    out.val.length = bs.val.length ∧
      Cell sbox width (OutputSelection.selectLanes col.val start.val pos lane.val prev) (read out col) := by
  unfold output_block_loop loop at run
  obtain ⟨outcome,tick,tail⟩ := returned run
  change output_block_loop.body start first width count bs lane = .ok outcome at tick
  unfold output_block_loop.body at tick
  split at tick
  next inside =>
    unfold BLOCK_LANES at inside
    change lane.val < 16 at inside
    simp only [lift,bind_ok] at tick
    obtain ⟨r,laneRun,tick⟩ := returned tick
    cases r with
    | Err e =>
      simp at tick
      subst outcome
      cases Result.ok.injEq.mp tail
    | Ok form =>
      simp only [core.result.Result.Insts.CoreOpsTry.branch,bind_ok] at tick
      obtain ⟨index,mod,tick⟩ := returned tick
      obtain ⟨⟨b,back⟩,borrow,tick⟩ := returned tick
      obtain ⟨fresh,pushed,tick⟩ := returned tick
      cases Result.ok.injEq.mp tick
      let key := (start.wrapping_add package.v1_2.BLOCK_OUTPUTS).wrapping_add lane
      have keyVal : key.val = start.val + 1080 + lane.val := by
        dsimp only [key]
        rw [Usize.wrapping_add_val_eq, Usize.wrapping_add_val_eq,
          show package.v1_2.BLOCK_OUTPUTS.val = 1080 by unfold package.v1_2.BLOCK_OUTPUTS; rfl,
          Nat.mod_eq_of_lt (by omega : start.val + 1080 < UScalar.size .Usize), Nat.mod_eq_of_lt (by omega)]
      have bucketIdx := Usize.rem_spec key nonzero
      rw [mod, WP.spec_ok] at bucketIdx
      have bounded : index.val < bs.val.length := by rw [bucketIdx, size]; exact Nat.mod_lt _ (by omega)
      have ⟨length,write⟩ := appended (next := back fresh) bounded (size ▸ bucketIdx) borrow pushed rfl
      let desc := if col.val = start.val + 1080 + lane.val then some (pos,lane.val) else prev
      have now : Cell sbox width desc (read (back fresh) col) := by
        rw [write]
        change Cell sbox width desc (if key = col then some form else read bs col)
        by_cases equal : key = col
        · have hit : col.val = start.val + 1080 + lane.val := equal ▸ keyVal
          simp only [desc,ite_eq_left hit,ite_eq_left equal,Cell]
          exact ⟨inside,first,lane,address,rfl,laneRun⟩
        · have miss : col.val ≠ start.val + 1080 + lane.val :=
            fun h => equal (UScalar.eq_of_val_eq (keyVal.trans h.symm))
          simpa [desc,miss,equal] using old
      have succLane : (lane.wrapping_add 1#usize).val = lane.val+1 := by
        rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt (by change lane.val + 1 < _; omega)]
        rfl
      have ⟨height,result⟩ := lanes (back fresh) out start first width count _ col sbox pos desc fits address
        (length.trans size) nonzero now tail
      refine ⟨height.trans length, ?_⟩
      rw [OutputSelection.selectLanes_step _ _ _ _ _ inside, ← succLane]
      exact result
  next done =>
    cases Result.ok.injEq.mp tick
    cases Result.ok.injEq.mp tail
    unfold BLOCK_LANES at done
    rw [OutputSelection.selectLanes_done _ _ _ _ _ (Nat.le_of_not_gt done)]
    exact ⟨rfl,old⟩
termination_by 16 - lane.val
decreasing_by omega

private theorem block {bs out : Buckets} {start first width col : Usize} {sbox pos : Nat} {prev : Option (Nat × Nat)}
    (address : first.val = sbox + pos * 150 + 134) (nonzero : 0 < bs.val.length)
    (old : Cell sbox width prev (read bs col))
    (run : output_block bs start first width = .ok (.Ok (),out)) :
    out.val.length = bs.val.length ∧
      Cell sbox width (OutputSelection.applyBlock col.val start.val pos prev) (read out col) := by
  unfold output_block at run
  simp only [lift,bind_ok] at run
  split at run
  next =>
    obtain ⟨_,_,bad⟩ := returned run
    cases Result.ok.injEq.mp bad
  next guard =>
    have limit : ((core.num.Usize.MAX.wrapping_sub
        (package.v1_2.BLOCK_OUTPUTS.wrapping_add BLOCK_LANES)).val) + 1097 = UScalar.size .Usize := by
      unfold package.v1_2.BLOCK_OUTPUTS BLOCK_LANES
      rw [Usize.wrapping_sub_val_eq, Usize.wrapping_add_val_eq]
      rw [show core.num.Usize.MAX.val = UScalar.size .Usize - 1 by
        change Usize.max = _
        rw [Usize.max, Usize.numBits, UScalar.size_def,UScalarTy.Usize_numBits_eq]]
      change ((UScalar.size .Usize - 1 + (UScalar.size .Usize - ((1080+16) % UScalar.size .Usize))) %
        UScalar.size .Usize) + 1097 = _
      rw [UScalar.size_def, UScalarTy.Usize_numBits_eq]
      rcases System.Platform.numBits_eq with bits | bits <;> rw [bits] <;> decide
    have fit : start.val + 1096 ≤ UScalar.size .Usize := by
      change ¬ _ < start.val at guard
      omega
    have walk := lanes bs out start first width bs.len 0#usize col sbox pos prev fit address
      rfl (Nat.ne_of_gt nonzero) old run
    exact ⟨walk.1, (OutputSelection.selectLanes_zero _ _ _ _) ▸ walk.2⟩

theorem piece {p : Piece} {sbox width pos next col : Usize} {bs out : Buckets} {prev : Option (Nat × Nat)}
    (room : pos.val + 1 < UScalar.size .Usize) (nonnull : 0 < bs.val.length)
    (old : Cell sbox.val width prev (read bs col))
    (h : output_piece p sbox width pos bs = .ok (.Ok next,out)) :
    next.val = pos.val + (blockStarts [p]).length ∧ out.val.length = bs.val.length ∧
      Cell sbox.val width (((blockStarts [p]).zipIdx pos.val).foldl
        (fun previous x => OutputSelection.applyBlock col.val x.1 x.2 previous) prev) (read out col) := by
  cases p with
  | Rows rows =>
    simp only [output_piece, Result.ok.injEq, Prod.mk.injEq, core.result.Result.Ok.injEq] at h
    obtain ⟨rfl,rfl⟩ := h
    exact ⟨by simp [blockStarts], rfl, old⟩
  | Ring n start q lanes =>
    simp only [output_piece, Result.ok.injEq, Prod.mk.injEq, core.result.Result.Ok.injEq] at h
    obtain ⟨rfl,rfl⟩ := h
    exact ⟨by simp [blockStarts], rfl, old⟩
  | Block start es =>
    unfold output_piece at h
    obtain ⟨maybe,hf,h⟩ := returned h
    obtain ⟨_,_,h⟩ := returned h
    cases maybe with
    | none => simp [core.option.Option.ok_or] at h
    | some f =>
      simp only [core.option.Option.ok_or, core.result.Result.Insts.CoreOpsTry.branch,bind_ok] at h
      obtain ⟨⟨r,bs'⟩,hr,h⟩ := returned h
      cases r with
      | Err => simp at h
      | Ok u =>
        cases u
        simp [lift] at h
        obtain ⟨rfl,rfl⟩ := h
        have ⟨len,cells⟩ := block (ResolvedInit.first hf) nonnull old hr
        refine ⟨?_,len,?_⟩
        · change (pos.wrapping_add 1#usize).val = pos.val + 1
          rw [Usize.wrapping_add_val_eq, show (1#usize).val = 1 by rfl, Nat.mod_eq_of_lt room]
        · simpa only [blockStarts,List.zipIdx_cons,List.zipIdx_nil,List.foldl_cons,List.foldl_nil] using cells

end Nightstream.ResolvedStorage
