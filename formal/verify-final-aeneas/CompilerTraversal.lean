import CompilerRingRows
import CompilerStorage
import SourceResult

open compiler_delivery
open Aeneas Aeneas.Std Result ControlFlow CompressionTrace
open nightstream_fprime nightstream_fprime.bounded_depth nightstream_fprime.bounded_depth.expand

noncomputable section
namespace Nightstream.CompilerTraversal

private abbrev Edits := alloc.collections.btree.map.BTreeMap Usize (alloc.vec.Vec Row) alloc.alloc.Global
private abbrev P := bounded_depth.StepPackage

inductive Blocks (p : P) : List Piece → Nat → Builder → Builder → Prop where
  | nil (j b) : Blocks p [] j b b
  | rows {xs j b out} (rows) : Blocks p xs j b out → Blocks p (.Rows rows :: xs) j b out
  | ring {xs j b out} (n s q lanes) :
      Blocks p xs j b out → Blocks p (.Ring n s q lanes :: xs) j b out
  | block {xs b mid out} (j : Usize) (start lanes) :
      expand.StepPackage.append_block p b j lanes.deref = .ok (.Ok (),mid) →
      Blocks p xs (j.val + 1) mid out → Blocks p (.Block start lanes :: xs) j.val b out

private theorem readVector {α : Type} {v : alloc.vec.Vec α} {i : Usize} {x : α}
    (h : v.index (core.slice.index.SliceIndexUsizeSlice α) i = .ok x) : v.val[i.val]? = some x := by
  rw [alloc.vec.Vec.index_slice_index] at h
  unfold alloc.vec.Vec.index_usize at h
  split at h
  · simp at h
  · cases Result.ok.injEq.mp h; assumption

attribute [local simp] core.result.Result.Insts.CoreOpsTry.branch
  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual

private theorem blockLoop (p : P) (b out : Builder) (i j : Usize) (bound : j.val ≤ i.val)
    (h : expand.StepPackage.append_blocks_loop p b i j = .ok (.Ok (),out)) :
    Blocks p (p.pieces.val.drop i.val) j.val b out := by
  unfold expand.StepPackage.append_blocks_loop loop at h
  obtain ⟨outcome, tick, tail⟩ := returned h
  unfold expand.StepPackage.append_blocks_loop.body at tick
  dsimp only at tick
  split at tick
  next inside =>
    change i.val < p.pieces.val.length at inside
    have ni := sliceNextIndex p.pieces.deref i (by simpa [alloc.vec.Vec.deref, Slice.from_val] using inside)
    have nj := sliceNextIndex p.pieces.deref j (by simpa [alloc.vec.Vec.deref, Slice.from_val] using lt_of_le_of_lt bound inside)
    obtain ⟨piece,read,tick⟩ := returned tick
    have hit := readVector read
    rw [List.getElem?_eq_getElem inside, Option.some.injEq] at hit
    rw [List.drop_eq_getElem_cons inside, hit]
    cases piece with
    | Rows rows =>
      simp only [lift, bind_ok] at tick
      cases Result.ok.injEq.mp tick
      apply Blocks.rows
      rw [← ni]
      exact blockLoop p b out _ j (by omega) tail
    | Ring n s q lanes =>
      simp only [lift, bind_ok] at tick
      cases Result.ok.injEq.mp tick
      apply Blocks.ring
      rw [← ni]
      exact blockLoop p b out _ j (by omega) tail
    | Block start lanes =>
      obtain ⟨⟨st, mid⟩, add, tick⟩ := returned tick
      cases st with
      | Err e =>
        simp at tick
        subst outcome
        cases Result.ok.injEq.mp tail
      | Ok u =>
        cases u
        simp [lift] at tick
        subst outcome
        apply Blocks.block j start lanes add
        rw [← ni, ← nj]
        exact blockLoop p mid out _ _ (by omega) tail
  next outside =>
    cases Result.ok.injEq.mp tick
    cases Result.ok.injEq.mp tail
    rw [List.drop_eq_nil_of_le (Nat.le_of_not_lt outside)]
    exact .nil _ _
termination_by p.pieces.val.length - i.val
decreasing_by all_goals omega

def PieceAction (p : P) (ed : Edits) (b : Builder) (i : Usize) (out : Builder) : Piece → Prop
  | .Rows rows => if p.native.isNone then CompilerOrdinaryRows.RowPorts b rows.val out
      else expand.StepPackage.append_ordinary p b rows.deref i true ed = .ok (.Ok (),out)
  | .Block _ _ => out = b
  | .Ring cells start quotient lanes =>
    ∃ first last mid ranges, PlanRows.row_count b.rows = .ok first ∧
      CompilerRingRows.Walk (CompilerRingRows.Cell cells start quotient lanes.deref) cells.val 0 b mid ∧
      PlanRows.row_count mid.rows = .ok last ∧
      ranges.val = mid.rows.rings.val ++ [({start := first, «end» := last} : core.ops.range.Range Usize)] ∧
      out = {mid with rows := {mid.rows with rings := ranges}}

private theorem pieceAction {p : P} {ed : Edits} {b out : Builder} {i : Usize} {piece : Piece}
    (h : expand.StepPackage.append_piece p b piece i true ed = .ok (.Ok (), out)) :
    PieceAction p ed b i out piece := by
  cases piece with
  | Block _ _ => exact (congrArg Prod.snd (Result.ok.injEq.mp h)).symm
  | Rows rows =>
    unfold expand.StepPackage.append_piece at h
    obtain ⟨⟨st,mid⟩,read,h⟩ := returned h
    cases st with
    | Err e => simp at h
    | Ok u =>
      cases u
      simp at h
      cases h
      cases native : p.native with
      | none => simpa [PieceAction, native] using CompilerOrdinaryRows.ordinary native read
      | some _ => simpa [PieceAction, native] using read
  | Ring cells start quotient lanes =>
    unfold expand.StepPackage.append_piece at h
    obtain ⟨first,hf,h⟩ := returned h
    obtain ⟨⟨st,mid⟩,run,h⟩ := returned h
    cases st with
    | Err e => simp at h
    | Ok u =>
      cases u
      simp at h
      obtain ⟨last,hl,h⟩ := returned h
      obtain ⟨ranges,hr,h⟩ := returned h
      exact ⟨first,last,mid,ranges,hf,CompilerRingRows.traversal run,hl,pushValue hr,(congrArg Prod.snd (Result.ok.injEq.mp h)).symm⟩

inductive Pieces (p : P) (edits : Edits) : List Piece → Nat → Builder → Builder → Prop where
  | nil (i b) : Pieces p edits [] i b b
  | cons {xs piece b mid out} (i first last : Usize) :
      PlanRows.row_count b.rows = .ok first →
      PieceAction p edits b i mid piece →
      PlanRows.row_count mid.rows = .ok last →
      ∀ ranges, ranges.val = mid.rows.piece_ranges.val ++ [({start := first, «end» := last} : core.ops.range.Range Usize)] →
      Pieces p edits xs (i.val + 1) {mid with rows := {mid.rows with piece_ranges := ranges}} out →
      Pieces p edits (piece :: xs) i.val b out

private abbrev pieceLoopCall (p : P) (b : Builder) (ed : Edits) (i : Usize) :=
  expand.StepPackage.append_pieces_loop p.circuit p.public_columns p.width p.first_fresh p.sbox_start
    p.pieces p.witness p.slots p.application p.native p.packed_booleans p.field_lowering p.guard_fusion
    p.word_packing b true ed i

private theorem pieceLoop (p : P) (b out : Builder) (ed : Edits) (i : Usize)
    (h : pieceLoopCall p b ed i = .ok (.Ok (),out)) :
    Pieces p ed (p.pieces.val.drop i.val) i.val b out := by
  unfold pieceLoopCall expand.StepPackage.append_pieces_loop loop at h
  obtain ⟨outcome, tick, tail⟩ := returned h
  unfold expand.StepPackage.append_pieces_loop.body at tick
  dsimp only at tick
  split at tick
  next inside =>
    change i.val < p.pieces.val.length at inside
    have ni := sliceNextIndex p.pieces.deref i (by simpa [alloc.vec.Vec.deref, Slice.from_val] using inside)
    obtain ⟨piece,read,tick⟩ := returned tick
    obtain ⟨first,count,tick⟩ := returned tick
    obtain ⟨⟨st,mid⟩,add,tick⟩ := returned tick
    have hit := readVector read
    rw [List.getElem?_eq_getElem inside, Option.some.injEq] at hit
    rw [List.drop_eq_getElem_cons inside, hit]
    cases st with
    | Err e =>
      simp at tick
      subst outcome
      cases Result.ok.injEq.mp tail
    | Ok u =>
      cases u
      simp [lift] at tick
      obtain ⟨last, ending, tick⟩ := returned tick
      obtain ⟨ranges, push, tick⟩ := returned tick
      simp at tick
      subst outcome
      apply Pieces.cons i first last count (pieceAction add) ending ranges (pushValue push)
      rw [← ni]
      exact pieceLoop p _ out ed _ tail
  next outside =>
    cases Result.ok.injEq.mp tick
    cases Result.ok.injEq.mp tail
    rw [List.drop_eq_nil_of_le (Nat.le_of_not_lt outside)]
    exact .nil _ _
termination_by p.pieces.val.length - i.val
decreasing_by omega

theorem physicalRowCount {rows : PlanRows} {count : Usize}
    (h : rows.row_count = .ok count)
    (valid : rows.shared_ports = none → 0 < rows.offsets.val.length) :
    count.val = (match rows.shared_ports with
      | some (ports, _) => ports.val.length
      | none => rows.offsets.val.length - 1) / 4 := by
  unfold PlanRows.row_count at h
  cases ports : rows.shared_ports with
  | none =>
    rw [ports] at h
    let n := rows.offsets.len
    have pos : 0 < n.val := valid ports
    have sz := n.hSize
    have sub : (n.wrapping_sub 1#usize).val = n.val - 1 := by
      rw [Usize.wrapping_sub_val_eq, show (1#usize).val = 1 by rfl,
        show n.val + (UScalar.size .Usize - 1) = (n.val - 1) + UScalar.size .Usize by omega,
        Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    obtain ⟨q,div,eq⟩ := UScalar.div_spec (n.wrapping_sub 1#usize) (y := PORTS) (by unfold PORTS; decide)
    simp only [bind_ok] at h
    rw [div] at h
    cases Result.ok.injEq.mp h
    simpa [sub, n, PORTS] using eq
  | some pair =>
    rcases pair with ⟨vec,entries⟩
    rw [ports] at h
    obtain ⟨q,div,eq⟩ := UScalar.div_spec vec.len (y := PORTS) (by unfold PORTS; decide)
    dsimp only at h
    simp [lift, alloc.boxed.Box.deref] at h
    rw [div] at h
    cases Result.ok.injEq.mp h
    simpa [PORTS] using eq

def Traversal (p : P) (out : PlanRows) : Prop :=
    ∃ (initial ordinary blocks : Builder) (ed : Edits) (height : Usize),
      initial.width = p.width ∧ initial.port.val = [] ∧ initial.rows.offsets.val = [0#usize] ∧
      initial.rows.columns.val = [] ∧ initial.rows.coefficients.val = [] ∧
      expand.StepPackage.resolved_forms p = .ok (.Ok initial.forms) ∧
      bounded_depth.word_packing.WordPacking.edits p.word_packing = .ok ed ∧
      Pieces p ed p.pieces.val 0 initial ordinary ∧ PlanRows.row_count ordinary.rows = .ok height ∧
      Blocks p p.pieces.val 0 {ordinary with rows := {ordinary.rows with ordinary := height}} blocks ∧
      PlanRows.shrink_to_fit blocks.rows = .ok out ∧ CompilerStorage.Preserves blocks.rows out

theorem planRows {p : P} {out : PlanRows} (run : expand.StepPackage.plan_rows p = .ok (.Ok out)) :
    Traversal p out := by
  unfold expand.StepPackage.plan_rows expand.StepPackage.rows at run
  obtain ⟨r,_,run⟩ := returned run
  cases r with
  | Err e => simp at run
  | Ok u =>
    cases u
    simp at run
    obtain ⟨r,forms,run⟩ := returned run
    cases r with
    | Err e => simp at run
    | Ok f =>
      simp at run
      obtain ⟨offsets, initOffsets, run⟩ := returned run
      have initSpec := alloc.vec.from_elem_global_spec core.clone.CloneUsize 0#usize 1#usize (by rfl)
      rw [initOffsets, WP.spec_ok] at initSpec
      have firstOffset : offsets.val = [0#usize] := by simpa using initSpec.1
      obtain ⟨⟨st,ordinary⟩, pcs, run⟩ := returned run
      cases st with
      | Err e => simp at run
      | Ok u =>
        cases u
        simp at run
        obtain ⟨height, count, run⟩ := returned run
        obtain ⟨⟨st,blocks⟩, bs, run⟩ := returned run
        cases st with
        | Err e => simp at run
        | Ok u =>
          cases u
          simp at run
          obtain ⟨o,compact,h⟩ := returned run
          cases Result.ok.injEq.mp h
          unfold expand.StepPackage.append_pieces at pcs
          obtain ⟨ed, fromEd, pass⟩ := returned pcs
          have walked := pieceLoop p _ ordinary ed 0#usize pass
          refine ⟨_,ordinary,blocks,ed,height,?_,?_,?_,?_,?_,?_,fromEd,walked,count,?_,compact,CompilerStorage.compacted compact⟩
          all_goals first | rfl | exact forms | exact firstOffset | exact blockLoop p _ _ 0#usize 0#usize (by decide) bs

theorem expandedRows {p : P} {out : ExpandedPackage} (run : p.expand = .ok (.Ok out)) :
    Traversal p out.rows := by
  unfold bounded_depth.StepPackage.expand at run
  obtain ⟨r, assembled, run⟩ := returned run
  cases r with
  | Err e => simp at run
  | Ok data =>
    obtain ⟨rows, products, slots⟩ := data
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at run
    obtain ⟨⟨_, _⟩, _, run⟩ := returned run
    obtain ⟨_, _, run⟩ := returned run
    obtain ⟨_, _, run⟩ := returned run
    obtain ⟨_, _, run⟩ := returned run
    cases Result.ok.injEq.mp run
    unfold bounded_depth.StepPackage.compiled_rows at assembled
    obtain ⟨r, hrows, assembled⟩ := returned assembled
    obtain ⟨l, _, assembled⟩ := returned assembled
    cases r <;> cases l <;> simp at assembled
    obtain ⟨_, _, assembled⟩ := returned assembled
    cases Result.ok.injEq.mp assembled
    exact planRows hrows

open Lean Elab Command in
run_cmd do
  let core := [``propext, ``Classical.choice, ``Quot.sound]
  let storage := [``package.PackageError, ``nightstream_fprime.package.IdentityKind,
    ``compiler_delivery.serde_json.error.Error, ``compiler_delivery.core.io.error.Error, ``bounded_depth.expand.COLUMN_OUTSIDE_PLAN,
    ``compiler_delivery.Usize.Insts.CoreHashHash.hash, ``compiler_delivery.std.hash.random.DefaultHasher,
    ``compiler_delivery.std.collections.hash.map.HashMap.get,
    ``compiler_delivery.std.hash.random.DefaultHasher.Insts.CoreHashHasher.finish,
    ``compiler_delivery.std.hash.random.DefaultHasher.Insts.CoreHashHasher.write,
    ``compiler_delivery.std.hash.random.RandomState.Insts.CoreHashBuildHasherDefaultHasher.build_hasher, ``compiler_delivery.alloc.rcs.arc.Arc,
    ``guard_fusion.GuardFusion, ``word_packing.WordPacking, ``compiler_delivery.std.fs.File,
    ``compiler_delivery.std.path.PathBuf, ``INVALID_RING_LANES, ``PlanRows.sharing_plan,
    ``expand.StepPackage.append_block, ``expand.StepPackage.append_application_rows,
    ``expand.StepPackage.check_lanes, ``expand.StepPackage.resolved_forms,
    ``word_packing.WordPacking.edits, ``compiler_delivery.std.hash.random.RandomState,
    ``compiler_delivery.alloc.collections.btree.map.BTreeMap, ``compiler_delivery.alloc.collections.btree.set.BTreeSet,
    ``compiler_delivery.std.collections.hash.map.HashMap, ``compiler_delivery.std.collections.hash.map.HashMapKVRandomStateGlobal.new]
  let constructor := [``compiler_delivery.alloc.vec.Vec.into_boxed_slice, ``layout.LogicalLayout, ``layout.StepPackage.layout, ``witness.StepPackage.fresh_product_rows,
    ``guard_fusion.GuardFusion.Insts.CoreDefaultDefault.default, ``word_packing.WordPacking.Insts.CoreDefaultDefault.default,
    ``compiler_delivery.MutAVec.Insts.CoreIterTraitsCollectIntoIteratorMutATIterMut.into_iter]
  for (thm, external) in [(``physicalRowCount, []), (``planRows, storage), (``expandedRows, storage ++ constructor)] do
    let deps ← liftCoreM <| collectAxioms thm
    let unexpected := deps.toList.filter fun d => !core.contains d && !external.contains d
    unless unexpected.isEmpty do throwError "{thm} has unexpected axiom dependencies {unexpected}"

end Nightstream.CompilerTraversal
