import TerminalInverse

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.TerminalFactors

private abbrev Native := ClaimRows.Coord
private abbrev W := akita.requests.Word

def cellSlice (s : layout.CellSlice) : Verifier.Slice := ⟨s.offset.val,s.vars.val⟩

def tableSum (f : ℕ → layout.CellSlice → K) (k : ℕ) : List layout.Cells → K
  | [] => 0
  | c :: cs =>
    if c.table.isSome then f k c.witness + tableSum f (k+1) cs else tableSum f k cs

def checkTerm (ch : weights.Challenges) (rho : Slice Native) (k : ℕ) (s : layout.CellSlice) : K :=
  ext ch.xi.val k * Lib.eqEval ((ch.beta.val.map decodeNative).take s.vars.val)
    ((rho.val.map decodeNative).take s.vars.val) * (cellSlice s).selector (rho.val.map decodeNative)

def sumTerm (ch : weights.Challenges) (rho : Slice Native) (k : ℕ) (s : layout.CellSlice) : K :=
  ext ch.lambda.val k * (cellSlice s).selector (rho.val.map decodeNative)

private theorem takeRight (n : ℕ) (xs ys : List K) :
    Lib.eqEval (xs.take n) ys = Lib.eqEval (xs.take n) (ys.take n) := by
  induction n generalizing xs ys with
  | zero => simp [Lib.eqEval]
  | succ n ih =>
    cases xs <;> cases ys <;> simp only [List.take_succ_cons, List.take_nil, Lib.eqEval]
    rw [ih]

private theorem vecRead {α : Type} {xs : alloc.vec.Vec α} {i : Usize} {v : α}
    (h : alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice α) xs i = .ok v) :
    xs.val[i.val]? = some v := by
  change Slice.index_usize xs.slice i = .ok v at h
  have read {s : Slice α} {v : α} (ok : s.index_usize i = .ok v) : s.val[i.val]? = some v := by
    unfold Slice.index_usize at ok
    cases eq : s.val[i.val]? <;> simp_all
  exact read h

private theorem cutBeta {xs : alloc.vec.Vec Native} {span : Usize} {s : Slice Native}
    (h : alloc.vec.Vec.index (core.slice.index.SliceIndexRangeToUsizeSlice Native) xs ⟨span⟩ = .ok s) :
    s.val = xs.val.take span.val := by
  change core.slice.index.SliceIndexRangeToUsizeSlice.index ⟨span⟩ xs.slice = _ at h
  unfold core.slice.index.SliceIndexRangeToUsizeSlice.index at h
  split at h
  · cases Result.ok.injEq.mp h
    simp [List.slice, alloc.vec.Vec.val]
  · exact (fail_not_ok h).elim

private theorem addTable (cell : layout.Cells) (ch : weights.Challenges) (rho : Slice Native) (k : Usize)
    (a b : W) (k' : Usize) (a' b' : W)
    (h : verifier.add_table cell ch rho k a b = .ok (k',a',b')) :
    if cell.table.isSome then k'.val = k.val + 1 ∧
      decode a' = decode a + checkTerm ch rho k.val cell.witness ∧
      decode b' = decode b + sumTerm ch rho k.val cell.witness
    else k' = k ∧ a' = a ∧ b' = b := by
  unfold verifier.add_table at h
  cases tag : cell.table with
  | none =>
    simp only [tag, core.option.Option.is_none] at h
    cases Result.ok.injEq.mp h
    simp
  | some table =>
    simp only [tag, core.option.Option.is_none] at h
    obtain ⟨sel, selected, h⟩ := returned h
    simp only [coordinate_projection, bind_ok] at h
    obtain ⟨bs, cut, h⟩ := returned h
    obtain ⟨eq, eqAt, h⟩ := returned h
    obtain ⟨xi, readXi, h⟩ := returned h
    obtain ⟨lam, readLam, h⟩ := returned h
    simp only [lift, bind_ok] at h
    obtain ⟨_, q, h⟩ := returned h
    obtain ⟨_, qsel, h⟩ := returned h
    obtain ⟨_, addQ, h⟩ := returned h
    obtain ⟨_, lsel, h⟩ := returned h
    obtain ⟨_, addL, h⟩ := returned h
    cases Result.ok.injEq.mp h
    have xiIx := vecRead readXi
    have lamIx := vecRead readLam
    have len : k.val < ch.xi.val.length := (List.getElem?_eq_some_iff.mp xiIx).1
    have next := sliceNextIndex ch.xi.slice k len
    have eq' := equality eqAt
    rw [cutBeta cut, List.map_take, takeRight] at eq'
    have sel' := selector selected
    simp only [Option.isSome_some, ↓reduceIte]
    refine ⟨next, ?_, ?_⟩
    · rw [decode_word_add addQ, decode_word_mul qsel, decode_word_mul q]
      change decode a + decodeNative xi * decode eq * decodeNative sel = _
      simp [checkTerm, ext, eq', sel', xiIx, cellSlice]
    · rw [decode_word_add addL, decode_word_mul lsel]
      change decode b + decodeNative lam * decodeNative sel = _
      simp [sumTerm, ext, sel', lamIx, cellSlice]

private theorem tablesLoop (shape : layout.Layout) (ch : weights.Challenges) (rho : Slice Native)
    (a b : W) (i k : Usize) (out : W × W)
    (h : verifier.table_weights_loop shape ch rho a b i k = .ok out) :
    decode out.1 = decode a + tableSum (checkTerm ch rho) k.val (shape.cells.val.drop i.val) ∧
    decode out.2 = decode b + tableSum (sumTerm ch rho) k.val (shape.cells.val.drop i.val) := by
  unfold verifier.table_weights_loop loop at h
  obtain ⟨_, body, tail⟩ := returned h
  unfold verifier.table_weights_loop.body at body
  dsimp only at body
  split at body
  next room =>
    change i.val < shape.cells.val.length at room
    obtain ⟨cell, read, body⟩ := returned body
    obtain ⟨⟨k',a',b'⟩, step, body⟩ := returned body
    simp only [lift, bind_ok] at body
    cases Result.ok.injEq.mp body
    have ix := vecRead read
    have cellEq : shape.cells.val[i.val] = cell := (List.getElem?_eq_some_iff.mp ix).2
    have next := sliceNextIndex shape.cells.slice i room
    have dec : shape.cells.val.length - (i.wrapping_add 1#usize).val < shape.cells.val.length - i.val := by omega
    obtain ⟨q,r⟩ := tablesLoop shape ch rho a' b' _ k' out tail
    rw [next] at q r
    rw [List.drop_eq_getElem_cons room, cellEq, tableSum, tableSum]
    have add := addTable cell ch rho k a b k' a' b' step
    cases tag : cell.table <;> simp only [tag, Option.isSome_none, Option.isSome_some, ↓reduceIte] at add ⊢
    · obtain ⟨rfl,rfl,rfl⟩ := add
      exact ⟨q,r⟩
    · obtain ⟨inc, plusQ, plusR⟩ := add
      simpa [inc, plusQ, plusR, add_assoc] using And.intro q r
  next done =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    change ¬i.val < shape.cells.val.length at done
    simp [List.drop_eq_nil_of_le (Nat.le_of_not_lt done), tableSum]
termination_by shape.cells.val.length - i.val
decreasing_by exact dec

theorem table_weights {shape : layout.Layout} {ch : weights.Challenges} {rho : Slice Native} {a b : W}
    (h : verifier.table_weights shape ch rho = .ok (a,b)) :
    decode a = tableSum (checkTerm ch rho) 0 shape.cells.val ∧
    decode b = tableSum (sumTerm ch rho) 0 shape.cells.val := by
  simpa only [show (0#usize).val = 0 by rfl, List.drop_zero,
    show decode akita.requests.Word.ZERO = 0 by unfold akita.requests.Word.ZERO; rfl, zero_add] using
    tablesLoop shape ch rho _ _ 0#usize 0#usize (a,b) h

theorem tableSum_slots (f : ℕ → layout.CellSlice → K) (k : ℕ) (cells : List layout.Cells)
    (n : ℕ) (tags : cells.map (fun c => c.table.isSome) = List.replicate n true ++ [false]) :
    tableSum f k cells = ∑ i : Fin n, f (k + i.val)
      (cells[i.val]'(by have sz := congrArg List.length tags; simp at sz; omega)).witness := by
  induction n generalizing cells k with
  | zero =>
    cases cells with
    | nil => simp at tags
    | cons c cs =>
      simp only [List.map_cons, List.replicate_zero, List.nil_append, List.cons.injEq] at tags
      obtain ⟨off, empty⟩ := tags
      have nil : cs = [] := List.map_eq_nil_iff.mp empty
      simp [tableSum, off, nil]
  | succ n ih =>
    cases cells with
    | nil => simp at tags
    | cons c cs =>
      simp only [List.map_cons, List.replicate_succ, List.cons_append, List.cons.injEq] at tags
      obtain ⟨on, rest⟩ := tags
      rw [tableSum, ite_eq_left on, ih (k+1) cs rest, Fin.sum_univ_succ]
      simp only [Fin.val_zero, Nat.add_zero, List.getElem_cons_zero, Fin.val_succ, List.getElem_cons_succ]
      congr 1
      apply Finset.sum_congr rfl
      intro j _
      rw [show k + 1 + j.val = k + (j.val + 1) by omega]

end Nightstream.TerminalFactors
