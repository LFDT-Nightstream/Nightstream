import TerminalUseClaims

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.MatrixDispatch

abbrev Group := weights.matrix.Group
abbrev Payload := K × List K
abbrev Batch := ℕ × List Payload

def payload (s : Statement) (u : weights.Use) : Payload :=
  (decodeNative u.coefficient, s.claim.r.val.map decodeNative)

def readTerm (t : weights.matrix.Term) : Payload :=
  (decodeNative t.coefficient, t.point.val.map decodeNative)

def batch (g : Group) : Batch := (g.first.val, g.terms.val.map readTerm)

def pairAt (st : Slice Statement) (u : weights.Uses) (i : ℕ) : Option (Statement × weights.Use) := do
  let s ← st.val[i]?
  let c ← u.claims.val[i]?
  return (s,c)

def sameSource (st : Slice Statement) (u : weights.Uses) (s : Statement) (c : weights.Use) (g : Batch) : Bool :=
  match pairAt st u g.1 with
  | none => false
  | some (s', c') => open Classical in decide (weights.matrix.same s' c' s c = .ok true)

def place (bs : List Batch) (slot row : ℕ) (t : Payload) : List Batch :=
  let bs := if slot = bs.length then bs ++ [(row, [])] else bs
  bs.modify slot (fun g => (g.1, g.2 ++ [t]))

def addRow (st : Slice Statement) (u : weights.Uses) (bs : List Batch) (row : ℕ) : List Batch :=
  match pairAt st u row with
  | none => bs
  | some (s, c) => place bs (bs.findIdx (sameSource st u s c)) row (payload s c)

def plan (st : Slice Statement) (u : weights.Uses) : List Batch :=
  (List.range (min st.val.length u.claims.val.length)).foldl (addRow st u) []

theorem readSlice {T : Type} {x : T} {s : Slice T} {i : Usize} (h : s.index_usize i = .ok x) :
    s.val[i.val]? = some x := by
  unfold Slice.index_usize at h
  cases ix : s.val[i.val]? <;> simp_all

theorem readVec {T : Type} {x : T} {s : alloc.vec.Vec T} {i : Usize}
    (h : s.index (core.slice.index.SliceIndexUsizeSlice T) i = .ok x) : s.val[i.val]? = some x := by
  rw [alloc.vec.Vec.index_slice_index] at h
  exact readSlice (s := s.slice) h

private theorem pointTail (p q : Slice ClaimRows.Coord) (i : Usize) (len : p.val.length = q.val.length)
    (run : weights.matrix.same_point_loop p q i = .ok true) :
    (p.val.drop i.val).map decodeNative = (q.val.drop i.val).map decodeNative := by
  unfold weights.matrix.same_point_loop loop at run
  obtain ⟨_, body, tail⟩ := returned run
  unfold weights.matrix.same_point_loop.body at body
  dsimp only at body
  split at body
  next room =>
    change i.val < p.val.length at room
    have roomQ : i.val < q.val.length := by omega
    obtain ⟨a, atP, body⟩ := returned body
    simp only [coordinate_projection, bind_ok] at body
    obtain ⟨b, atQ, body⟩ := returned body
    obtain ⟨agrees, both, body⟩ := returned body
    cases agrees with
    | true =>
      simp only [lift, bind_ok] at body
      cases Result.ok.injEq.mp body
      have h := pointTail p q _ len tail
      rw [sliceNextIndex p i room] at h
      have ix := Slice.index_usize_spec p i room
      have iy := Slice.index_usize_spec q i roomQ
      rw [atP, WP.spec_ok] at ix
      rw [atQ, WP.spec_ok] at iy
      rw [List.drop_eq_getElem_cons room, List.drop_eq_getElem_cons roomQ, ← ix, ← iy, List.map_cons, List.map_cons]
      exact congrArg₂ List.cons (decode_word_agrees both) h
    | false =>
      cases Result.ok.injEq.mp body
      simp at tail
  next stop =>
    change ¬i.val < p.val.length at stop
    rw [List.drop_eq_nil_of_le (by omega : p.val.length ≤ i.val),
      List.drop_eq_nil_of_le (by omega : q.val.length ≤ i.val)]
termination_by p.val.length - i.val
decreasing_by rw [sliceNextIndex _ _ room]; omega

theorem samePoint {p q : Slice ClaimRows.Coord} (run : weights.matrix.same_point p q = .ok true) :
    p.val.map decodeNative = q.val.map decodeNative := by
  unfold weights.matrix.same_point at run
  dsimp only at run
  split at run
  next => simp at run
  next hn =>
    have len : p.val.length = q.val.length := by simpa using hn
    simpa only [show (0#usize).val = 0 by rfl, List.drop_zero] using pointTail p q 0#usize len run

theorem sameRowsAndPoint {l r : Statement} {a b : weights.Use} (run : weights.matrix.same l a r b = .ok true) :
    weights.matrix.same_rows l.rows r.rows = .ok true ∧ a.point.val.map decodeNative = b.point.val.map decodeNative := by
  unfold weights.matrix.same at run
  obtain ⟨v, identical, run⟩ := returned run
  cases v with
  | false => simp at run
  | true =>
    exact ⟨identical, by simpa only [alloc.vec.Vec.deref, Slice.from_val] using samePoint run⟩

private theorem locate {st : Slice Statement} {uses : weights.Uses} {groups : Slice Group}
    {row g out : Usize} {s : Statement} {c : weights.Use} (cur : pairAt st uses row.val = some (s,c))
    (h : weights.matrix.locate st uses groups row g = .ok out) :
    out.val = g.val + ((groups.val.drop g.val).map batch).findIdx (sameSource st uses s c) := by
  rw [weights.matrix.locate.eq_1] at h
  split at h
  next endAt =>
    cases Result.ok.injEq.mp h
    have stop : g.val = groups.val.length := congrArg UScalar.val endAt
    simp [stop]
  next notEnd =>
    obtain ⟨group, hg, h⟩ := returned h
    obtain ⟨first, hf, h⟩ := returned h
    obtain ⟨uc, hu, h⟩ := returned h
    obtain ⟨atRow, hs, h⟩ := returned h
    obtain ⟨used, hc, h⟩ := returned h
    obtain ⟨b, hb, h⟩ := returned h
    have here : pairAt st uses row.val = some (atRow,used) := by simp [pairAt, readSlice hs, readVec hc]
    rw [cur] at here
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj here)
    have key : sameSource st uses s c (batch group) = b := by
      cases b <;> simp [sameSource, batch, pairAt, readSlice hf, readVec hu, hb]
    obtain ⟨inside, ix⟩ := List.getElem?_eq_some_iff.mp (readSlice hg)
    rw [List.drop_eq_getElem_cons inside, ix, List.map_cons, List.findIdx_cons, key]
    cases b with
    | true =>
      cases Result.ok.injEq.mp h
      simp
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, lift, bind_ok] at h ⊢
      have next := sliceNextIndex groups g inside
      rw [locate cur h, next]
      omega
termination_by groups.val.length - g.val
decreasing_by rw [sliceNextIndex _ _ inside]; omega

private theorem term {s : Statement} {u : weights.Use} {t : weights.matrix.Term}
    (h : weights.matrix.term s u = .ok t) : readTerm t = payload s u := by
  unfold weights.matrix.term at h
  simp only [Statement.impl.claim, bind_ok] at h
  obtain ⟨v, read, h⟩ := returned h
  cases Result.ok.injEq.mp h
  have xs := TerminalKey.copyPoint read
  simp only [alloc.vec.Vec.deref, Slice.from_val] at xs
  simp [readTerm, payload, xs]

private theorem modified {xs : alloc.vec.Vec Group} {k : Usize} {g : Group} {back : Group → alloc.vec.Vec Group}
    {t : weights.matrix.Term} {terms : alloc.vec.Vec weights.matrix.Term}
    (ix : xs.index_mut (core.slice.index.SliceIndexUsizeSlice Group) k = .ok (g,back))
    (push : g.terms.push t = .ok terms) :
    (back {g with terms := terms}).val.map batch =
      (xs.val.map batch).modify k.val (fun b => (b.1,b.2 ++ [readTerm t])) := by
  rw [alloc.vec.Vec.index_mut_slice_index] at ix
  have room : k.val < xs.val.length := by
    by_contra! bad
    simp [alloc.vec.Vec.index_mut_usize, alloc.vec.Vec.index_usize, List.getElem?_eq_none bad] at ix
  have checked := alloc.vec.Vec.index_mut_usize_spec xs k room
  rw [ix, WP.spec_ok] at checked
  rcases checked with ⟨rfl, rfl⟩
  rw [alloc.vec.Vec.set_val_eq]
  rw [List.map_set, List.modify_eq_set]
  have access : ((xs.val.map batch)[k.val]?).getD default = batch xs.val[k.val] := by simp [List.getElem?_map, List.getElem?_eq_getElem room]
  rw [access]
  simp [batch, pushValue push]

private theorem collect {st : Slice Statement} {u : weights.Uses} {gs out : alloc.vec.Vec Group} {row : Usize}
    (bound : row.val ≤ min st.val.length u.claims.val.length)
    (h : weights.matrix.collect st u gs row = .ok out) :
    out.val.map batch =
      (List.range' row.val (min st.val.length u.claims.val.length - row.val)).foldl (addRow st u) (gs.val.map batch) := by
  rw [weights.matrix.collect.eq_1] at h
  dsimp only at h
  split at h
  next endAt =>
    have stop : row.val = st.val.length := congrArg UScalar.val endAt
    cases Result.ok.injEq.mp h
    rw [Nat.sub_eq_zero_of_le (by omega)]
    rfl
  next _ =>
    split at h
    next endAt =>
      have stop : row.val = u.claims.val.length := congrArg UScalar.val endAt
      cases Result.ok.injEq.mp h
      rw [Nat.sub_eq_zero_of_le (by omega)]
      rfl
    next _ =>
      obtain ⟨g, located, h⟩ := returned h
      obtain ⟨s, rs, h⟩ := returned h
      obtain ⟨c, rc, h⟩ := returned h
      obtain ⟨t, made, h⟩ := returned h
      have cur : pairAt st u row.val = some (s,c) := by simp [pairAt, readSlice rs, readVec rc]
      have whereAt := locate cur located
      simp only [alloc.vec.Vec.deref, Slice.from_val, show (0#usize).val = 0 by rfl, Nat.zero_add, List.drop_zero] at whereAt
      have inside := (List.getElem?_eq_some_iff.mp (readSlice rs)).choose
      have insideU := (List.getElem?_eq_some_iff.mp (readVec rc)).choose
      have next := sliceNextIndex st row inside
      have bound' : (row.wrapping_add 1#usize).val ≤ min st.val.length u.claims.val.length := by omega
      have rem : min st.val.length u.claims.val.length - row.val =
          (min st.val.length u.claims.val.length - (row.val + 1)) + 1 := by omega
      rw [rem, List.range'_succ, List.foldl_cons]
      simp only [addRow, cur, ← whereAt, place, List.length_map]
      split at h
      next fresh =>
        have eq : g.val = gs.val.length := congrArg UScalar.val fresh
        obtain ⟨larger, grow, h⟩ := returned h
        obtain ⟨⟨gr,back⟩, ix, h⟩ := returned h
        obtain ⟨v, push, h⟩ := returned h
        simp only [lift, bind_ok] at h
        rw [collect bound' h, next, modified ix push, pushValue grow, List.map_append, term made]
        simp [eq, batch]
      next old =>
        have ne : g.val ≠ gs.val.length := by simpa [UScalar.eq_equiv] using old
        obtain ⟨⟨gr,back⟩, ix, h⟩ := returned h
        obtain ⟨v, push, h⟩ := returned h
        simp only [lift, bind_ok] at h
        rw [collect bound' h, next, modified ix push, term made]
        simp [ne]
termination_by st.val.length - row.val
decreasing_by all_goals rw [sliceNextIndex _ _ inside]; omega

theorem groups {st : Slice Statement} {uses : weights.Uses} {gs : alloc.vec.Vec Group}
    (run : weights.matrix.groups st uses = .ok gs) : gs.val.map batch = plan st uses := by
  have h := collect (by simp : (0#usize).val ≤ min st.val.length uses.claims.val.length) run
  simpa [plan, List.range_eq_range'] using h


def tally {M : Type} [AddCommMonoid M] (f : ℕ → Payload → M) (gs : List Batch) : M :=
  (gs.map fun b => (b.2.map (f b.1)).sum).sum

private theorem tallyModify {M : Type} [AddCommMonoid M] (f : ℕ → Payload → M) (t : Payload)
    (gs : List Batch) (i : ℕ) (hi : i < gs.length) :
    tally f (gs.modify i (fun g => (g.1, g.2 ++ [t]))) = tally f gs + f gs[i].1 t := by
  induction gs generalizing i with
  | nil => simp at hi
  | cons x xs ih =>
    cases i with
    | zero => simp [tally, List.modify, add_right_comm]
    | succ i =>
      simp only [List.length_cons, Nat.succ_lt_succ_iff] at hi
      have smaller := ih i hi
      simp only [tally, List.modify_succ_cons, List.map_cons, List.sum_cons] at smaller ⊢
      rw [smaller, add_assoc]
      rfl

private theorem tallyPlace {M : Type} [AddCommMonoid M] (f : ℕ → Payload → M) (t : Payload)
    (gs : List Batch) (p : Batch → Bool) (row : ℕ)
    (same : ∀ b, p b → f b.1 t = f row t) :
    tally f (place gs (gs.findIdx p) row t) = tally f gs + f row t := by
  unfold place
  split
  next endAt =>
    rw [endAt, tallyModify f t _ _ (by simp)]
    simp [tally]
  next notEnd =>
    have room := Nat.lt_of_le_of_ne List.findIdx_le_length notEnd
    rw [tallyModify f t _ _ room, same _ (List.findIdx_getElem (w := room))]

theorem keyedCoverage {M : Type} [AddCommMonoid M] (f : ℕ → Payload → M)
    (st : Slice Statement) (u : weights.Uses)
    (merges : ∀ row s c g, pairAt st u row = some (s,c) → sameSource st u s c g →
      f g.1 (payload s c) = f row (payload s c)) :
    tally f (plan st u) = ((List.range (min st.val.length u.claims.val.length)).map fun i =>
      (pairAt st u i).elim 0 (fun (s,c) => f i (payload s c))).sum := by
  have fold (rows : List ℕ) (gs : List Batch) :
      tally f (rows.foldl (addRow st u) gs) = tally f gs +
        (rows.map fun i => (pairAt st u i).elim 0 (fun (s,c) => f i (payload s c))).sum := by
    induction rows generalizing gs with
    | nil => simp
    | cons i is ih =>
      rw [List.foldl_cons, ih, List.map_cons, List.sum_cons]
      cases got : pairAt st u i with
      | none => simp [addRow, got]
      | some pair =>
        rcases pair with ⟨s,c⟩
        simp only [addRow, got, Option.elim_some]
        rw [tallyPlace _ _ _ _ _ (fun b h => merges i s c b got h), add_assoc]
  simpa only [plan, tally, List.map_nil, List.sum_nil, zero_add] using fold (List.range _) []

theorem coverage {M : Type} [AddCommMonoid M] (f : Payload → M) (st : Slice Statement) (u : weights.Uses) :
    ((plan st u).map (fun b => (b.2.map f).sum)).sum =
      ((List.range (min st.val.length u.claims.val.length)).map fun i =>
        (pairAt st u i).elim 0 (fun (s,c) => f (payload s c))).sum := by
  exact keyedCoverage (fun _ => f) st u (by intros; rfl)

end Nightstream.MatrixDispatch
