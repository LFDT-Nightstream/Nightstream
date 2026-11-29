import TypedReplay
import StartingShape
import NightstreamFPrime.Spec.Compression.Production

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.CompressionSponge (Claim)

namespace Nightstream.TerminalLayout

def norm (c : layout.Cells) : Norm :=
  match c.table with
  | none => .BoundByCaller
  | some (bound, _) => .Table bound

def placement (c : layout.Cells) := (c.blocks, norm c)

def slice (s : layout.CellSlice) : Verifier.Slice := ⟨s.offset.val, s.vars.val⟩

def production (l : layout.Layout) : Production.Layout l.cells.val.length where
  witness i := slice (l.cells.val.get i).witness
  counts i := (((l.cells.val.get i).table).map (fun p => slice p.2)).getD ⟨0, 0⟩
  witnessVars := l.witness_vars.val
  spanVars := l.table_witness_vars.val
  keyBlockVars := l.key_vars.val - 6 - 5

def forSlots {n : ℕ} (shape : layout.Layout) (size : shape.cells.val.length = n + 1) :
    Production.Layout (n + 1) where
  witness i := (production shape).witness (i.cast size.symm)
  counts i := (production shape).counts (i.cast size.symm)
  witnessVars := shape.witness_vars.val
  spanVars := shape.table_witness_vars.val
  keyBlockVars := shape.key_vars.val - 6 - 5

private theorem collected {T : Type} (access : CheckClaim T) (st : Slice T)
    (acc out : alloc.vec.Vec (Usize × Norm)) (h : place_statements_loop access st acc = .ok out) :
    ∃ tail, out.val = acc.val ++ tail ∧
      List.Forall₂ (fun s p => access.placement s = .ok p) (st.val.drop acc.val.length) tail := by
  unfold place_statements_loop loop at h
  obtain ⟨_, body, go⟩ := returned h
  unfold place_statements_loop.body at body
  dsimp only at body
  split at body
  next room =>
    change acc.val.length < st.val.length at room
    obtain ⟨s, read, body⟩ := returned body
    obtain ⟨p, made, body⟩ := returned body
    obtain ⟨next, push, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have ix := Slice.index_usize_spec st acc.len room
    rw [read, WP.spec_ok] at ix
    have add := pushValue push
    have progress : next.val.length = acc.val.length + 1 := by simp [add]
    obtain ⟨tail, outEq, rel⟩ := collected access st next out go
    rw [progress] at rel
    refine ⟨p :: tail, by simp [outEq, add], ?_⟩
    rw [List.drop_eq_getElem_cons room]
    exact .cons (ix ▸ made) rel
  next stopped =>
    change ¬ acc.val.length < st.val.length at stopped
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp go
    exact ⟨[], by simp, by simp [List.drop_eq_nil_of_le (Nat.le_of_not_gt stopped)]⟩
termination_by st.val.length - acc.val.length

private theorem cellLoop (xs : Slice (Usize × Norm)) (ws : Slice (Option layout.CellSlice))
    (cs : Slice layout.CellSlice) (acc out : alloc.vec.Vec layout.Cells) (k : Usize)
    (h : layout.claim_cells_loop xs ws cs acc k = .ok out) :
    out.val.map placement = acc.val.map placement ++ xs.val.drop acc.val.length := by
  unfold layout.claim_cells_loop loop at h
  obtain ⟨_, body, go⟩ := returned h
  unfold layout.claim_cells_loop.body at body
  dsimp only at body
  split at body
  next room =>
    change acc.val.length < xs.val.length at room
    obtain ⟨⟨blocks, tag⟩, read, body⟩ := returned body
    obtain ⟨⟨k', tbl⟩, ht, body⟩ := returned body
    obtain ⟨_, _, body⟩ := returned body
    obtain ⟨w, _, body⟩ := returned body
    obtain ⟨next, push, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have tagEq : placement ⟨w, blocks, tbl⟩ = (blocks, tag) := by
      cases tag with
      | BoundByCaller => cases Result.ok.injEq.mp ht; rfl
      | Table bound =>
        obtain ⟨_, _, ht⟩ := returned ht
        simp only [lift, bind_ok] at ht
        cases Result.ok.injEq.mp ht
        rfl
    have ix := Slice.index_usize_spec xs acc.len room
    rw [read, WP.spec_ok] at ix
    have add := pushValue push
    have progress : next.val.length = acc.val.length + 1 := by simp [add]
    change (blocks, tag) = xs.val[acc.val.length] at ix
    rw [cellLoop xs ws cs next out k' go, progress, add, List.map_append, List.map_cons, List.map_nil,
      tagEq, List.append_assoc, List.singleton_append, List.drop_eq_getElem_cons room, ← ix]
  next stopped =>
    change ¬ acc.val.length < xs.val.length at stopped
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp go
    simp [List.drop_eq_nil_of_le (Nat.le_of_not_gt stopped)]
termination_by xs.val.length - acc.val.length

theorem layoutOrigin {xs : Slice (Usize × Norm)} {key shape}
    (h : layout.Layout.new xs key = .ok (.Ok shape)) :
    shape.cells.val.map placement = xs.val ∧ ∃ s cursor span,
      akita.Schedules.of_blocks key = .ok (some s) ∧ shape.key_vars = s.key_vars ∧
        layout.Schedules.dimensions s cursor span = .ok (.Ok (shape.witness_vars, shape.inverse_vars)) := by
  unfold layout.Layout.new at h
  obtain ⟨o, schedule, h⟩ := returned h
  obtain ⟨r, present, h⟩ := returned h
  cases r with
  | Err _ => simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
  | Ok s =>
    have selected : o = some s := by cases o <;> simp_all only [core.option.Option.ok_or, Result.ok.injEq, reduceCtorEq, core.result.Result.Ok.injEq]
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
    obtain ⟨r, _, h⟩ := returned h
    cases r with
    | Err _ => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
    | Ok _ =>
      simp only [bind_ok] at h
      obtain ⟨r, _, h⟩ := returned h
      cases r with
      | Err _ => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
      | Ok p =>
        rcases p with ⟨counts,cursor⟩
        simp only [bind_ok] at h
        obtain ⟨cells, built, h⟩ := returned h
        obtain ⟨r, dimensions, h⟩ := returned h
        cases r with
        | Err _ => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
        | Ok p =>
          rcases p with ⟨w,v⟩
          simp only [bind_ok] at h
          obtain ⟨_, _, h⟩ := returned h
          cases Result.ok.injEq.mp h
          exact ⟨cellLoop xs _ _ _ cells 0#usize built, s, cursor, _, selected ▸ schedule, rfl, dimensions⟩

theorem ordered {st : Slice Statement} {key shape}
    (h : ns_compress.layout st key = .ok (.Ok shape)) :
    List.Forall₂ (fun s c => Statement.blocks s = .ok c.blocks ∧ s.norm = norm c) st.val shape.cells.val := by
  unfold ns_compress.layout at h
  obtain ⟨valid, _, h⟩ := returned h
  cases valid with
  | false => simp at h
  | true =>
    unfold place_statements at h
    obtain ⟨xs, collectedOk, built⟩ := returned h
    obtain ⟨tail, order, rel⟩ := collected _ st _ xs collectedOk
    change xs.val = [] ++ tail at order
    simp only [List.nil_append] at order
    subst tail
    have cellOrder := (layoutOrigin built).1
    simp only [alloc.vec.Vec.deref, Slice.from_val] at cellOrder
    change List.Forall₂ _ st.val xs.val at rel
    rw [← cellOrder, List.forall₂_map_right_iff] at rel
    apply rel.imp
    intro s c h
    change Statement.Insts.Ns_compressCheckClaim.placement s = .ok (placement c) at h
    unfold Statement.Insts.Ns_compressCheckClaim.placement at h
    obtain ⟨b, read, h⟩ := returned h
    have matchCell := Result.ok.injEq.mp h
    exact ⟨congrArg (fun p : Usize × Norm => Result.ok p.1) matchCell ▸ read, congrArg Prod.snd matchCell⟩

abbrev MatrixShape := neo_reductions.superneo_eval.matrix_rows.MatrixShape

structure MatrixInputs {n : ℕ} (st : Slice Statement) (shape : layout.Layout)
    (size : shape.cells.val.length = n + 1) where
  statements : st.val.length = n + 1
  dimensions : Fin (n + 1) → MatrixShape
  read : ∀ i, Statement.shape (st.val.get (i.cast statements.symm)) = .ok (dimensions i)
  blocks : ∀ i, (dimensions i).columns.val / 64 = (shape.cells.val.get (i.cast size.symm)).blocks.val

def MatrixInputs.matrices {n : ℕ} {st shape size} (d : MatrixInputs (n := n) st shape size)
    (entry : Fin (n + 1) → ℕ → ℕ → ℕ → NightstreamFPrime.Spec.F) (i : Fin (n + 1)) :
    Verifier.Matrices NightstreamFPrime.Spec.F :=
  ⟨(d.dimensions i).rows.val, (d.dimensions i).columns.val, entry i⟩

theorem matrixInputs {n : ℕ} {st : Slice Statement} {key shape}
    (h : ns_compress.layout st key = .ok (.Ok shape)) (size : shape.cells.val.length = n + 1) :
    Nonempty (MatrixInputs st shape size) := by
  have source := ordered h
  let len := source.length_eq.trans size
  have dims (i : Fin (n+1)) : ∃ d, Statement.shape (st.val.get (i.cast len.symm)) = .ok d ∧
      d.columns.val / 64 = (shape.cells.val.get (i.cast size.symm)).blocks.val := by
    rcases i with ⟨i, bound⟩
    let j : Fin (n+1) := ⟨i, bound⟩
    have hb := (source.get (j.cast len.symm).isLt (j.cast size.symm).isLt).1
    unfold Statement.blocks at hb
    obtain ⟨d, read, hb⟩ := returned hb
    have spec := Usize.div_spec d.columns (y := neo_math.ring.D) (by unfold neo_math.ring.D; decide)
    rw [hb, WP.spec_ok] at spec
    exact ⟨d, read, by simpa only [neo_math.ring.D, show (64#usize).val = 64 by rfl, Fin.val_cast, Fin.cast_mk, j] using spec.symm⟩
  exact ⟨⟨len, fun i => Classical.choose (dims i), fun i => (Classical.choose_spec (dims i)).1,
    fun i => (Classical.choose_spec (dims i)).2⟩⟩

private theorem typedPlacement {s : Statement} {typed : Claim} {c : layout.Cells}
    (source : TypedReplay.FromStatement s typed)
    (placed : Statement.Insts.Ns_compressCheckClaim.placement s = .ok (placement c)) :
    typed.blocks = c.blocks.val ∧ typed.norm = (ClaimRows.normHeader (norm c)).val := by
  obtain ⟨ce, blocks, n, cells, _, actual, tag, _, _, rfl⟩ := source
  change .ok s.norm = Result.ok n at tag
  cases Result.ok.injEq.mp tag
  unfold Statement.Insts.Ns_compressCheckClaim.placement at placed
  rw [actual, bind_ok] at placed
  have same := Result.ok.injEq.mp placed
  exact ⟨congrArg (fun (p : Usize × Norm) => p.1.val) same,
    congrArg (fun (p : Usize × Norm) => (ClaimRows.normHeader p.2).val) same⟩

def SameCells (shape : layout.Layout) (typed : List Claim) : Prop :=
  List.Forall₂ (fun c t => t.blocks = c.blocks.val ∧ t.norm = (ClaimRows.normHeader (norm c)).val)
    shape.cells.val typed

theorem typed {st : Slice Statement} {key shape claims}
    (h : ns_compress.layout st key = .ok (.Ok shape)) (source : List.Forall₂ TypedReplay.FromStatement st.val claims) :
    SameCells shape claims := by
  have actual := ordered h
  refine List.forall₂_iff_get.mpr ⟨actual.length_eq.symm.trans source.length_eq, ?_⟩
  intro i hc ht
  have hs : i < st.val.length := actual.length_eq.symm ▸ hc
  obtain ⟨blocks, tag⟩ := actual.get hs hc
  apply typedPlacement (source.get hs ht)
  simp only [Statement.Insts.Ns_compressCheckClaim.placement, blocks, bind_ok, tag]
  rfl

theorem slotTags {st : Slice Statement} {key shape slots fresh}
    (h : ns_compress.layout st key = .ok (.Ok shape)) (rows : StartingShape.SourceRows st slots fresh) :
    shape.cells.val.map (fun c => c.table.isSome) = List.replicate slots.length true ++ [false] := by
  have order := ordered h
  have tags {ss : List Statement} {cs : List layout.Cells}
      (related : List.Forall₂ (fun s c => Statement.blocks s = .ok c.blocks ∧ s.norm = norm c) ss cs) :
      cs.map (fun c => c.table.isSome) = ss.map (fun s => (StartingShape.observed s).2) := by
    induction related with
    | nil => rfl
    | @cons s c _ _ same _ ih =>
      simp only [List.map_cons, ih, List.cons.injEq, and_true]
      obtain ⟨_, tag⟩ := same
      unfold StartingShape.observed
      rw [tag]
      cases c with | mk w b opt =>
        cases opt with
        | none => rfl
        | some pair => cases pair; rfl
  rw [tags order]
  have src := congrArg (List.map Prod.snd) rows.ordered
  simpa [List.map_map, Function.comp_def] using src

end Nightstream.TerminalLayout
