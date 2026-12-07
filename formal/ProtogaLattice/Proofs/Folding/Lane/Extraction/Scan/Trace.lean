import ProtogaLattice.Proofs.Folding.Lane.Extraction.ShortTape.Scan

/-!
# Ordered transcript queries of the sequential v1 scan
-/

namespace ProtogaLattice.RoK.SequentialProbe

def trace {α β : Type*} : (n : ℕ) → (Fin n → Probe α) → (Fin n → β) → List β
  | 0, _, _ => []
  | n+1, f, query => match f 0 with
    | .skip => trace n (Fin.tail f) (Fin.tail query)
    | .miss => query 0 :: trace n (Fin.tail f) (Fin.tail query)
    | .hit _ => [query 0]

theorem trace_length {α β : Type*} {n : ℕ} (f : Fin n → Probe α) (query : Fin n → β) :
    (trace n f query).length = (scan n f).calls := by
  induction n with
  | zero => rfl
  | succ n ih =>
    cases h : f 0 <;> simp only [trace, scan, h, List.length_cons, List.length_nil, ih]

theorem trace_mem {α β : Type*} {n : ℕ} (f : Fin n → Probe α) (query : Fin n → β)
    (y : β) (h : y ∈ trace n f query) : ∃ i, y = query i := by
  induction n with
  | zero => simp [trace] at h
  | succ n ih =>
    cases e : f 0 with
    | skip =>
      obtain ⟨i, hi⟩ := ih (Fin.tail f) (Fin.tail query) (by simpa only [trace, e] using h)
      exact ⟨i.succ, hi⟩
    | miss =>
      rw [trace, e, List.mem_cons] at h
      rcases h with h | h
      · exact ⟨0, h⟩
      · obtain ⟨i, hi⟩ := ih (Fin.tail f) (Fin.tail query) h
        exact ⟨i.succ, hi⟩
    | hit a =>
      rw [trace, e, List.mem_singleton] at h
      exact ⟨0, h⟩

end ProtogaLattice.RoK.SequentialProbe

namespace ProtogaLattice.Exec.IVC.InteractiveGame.ShortScan

open RoK RoK.SequentialProbe ShortExtraction

set_option maxRecDepth 3000
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths Params.nega64ChallengeSet

local notation "R" => Math.NegaQ Params.v1Modulus 64
local notation "C" => Params.nega64ChallengeSet.C

local instance : NeZero (Finset.card C) := ⟨by rw [Cycle.count]; positivity⟩

open Classical in
noncomputable def finishQueries (read : Read) (seed : List UInt8) (s : Statement seed) (b : Coins)
    (c d : R) (a z : Transcript) : List Path :=
  if valid seed s (pair c d a.opening.w z.opening.w) then [] else
    trace _ (attempt read seed s b c d a z) (fun i => (retry b i).val)

theorem finishQueries_length (read : Read) (seed : List UInt8) (s : Statement seed) (b : Coins)
    (c d : R) (a z : Transcript) :
    (finishQueries read seed s b c d a z).length = (finish read seed s b c d a z).2 := by
  unfold finishQueries finish
  dsimp only
  by_cases ok : valid seed s (pair c d a.opening.w z.opening.w)
  · rw [ite_eq_left ok, ite_eq_left ok]
    rfl
  · rw [ite_eq_right ok, ite_eq_right ok]
    exact trace_length _ _

noncomputable def columnQueries (read : Read) (seed : List UInt8) (s : Statement seed)
    (p : Prefix) (x : Column) : List Path :=
  let t := Cycle.rewind p x
  trace _ (column read seed s t) (fun i => atColumn t.1 (t.2.2 i))

noncomputable def afterQueries (read : Read) (seed : List UInt8) (s : Statement seed) (b : Coins)
    (p : Prefix) (x : Column) (a : Transcript) : List Path :=
  let t := Cycle.rewind p x
  columnQueries read seed s p x ++
    ((scan _ (column read seed s t)).answer.elim [] (fun v => finishQueries read seed s b t.2.1 v.1 a v.2))

theorem combine_queries_length (r : Result Saved) (columns : List Path)
    (next : Saved → List Bool × ℕ) (nextQueries : Saved → List Path)
    (columnLength : columns.length = r.calls) (nextLength : ∀ v, (nextQueries v).length = (next v).2) :
    1 + (columns ++ r.answer.elim [] nextQueries).length =
      (combine r next).columnCalls + (combine r next).retryCalls := by
  unfold combine
  cases r.answer <;> simp only [Option.elim_none, Option.elim_some, List.length_append, List.length_nil,
    columnLength, nextLength, Nat.add_assoc]

theorem afterQueries_length (read : Read) (seed : List UInt8) (s : Statement seed) (b : Coins)
    (p : Prefix) (x : Column) (a : Transcript) :
    1 + (afterQueries read seed s b p x a).length =
      (afterOriginal read seed s b p x a).columnCalls + (afterOriginal read seed s b p x a).retryCalls := by
  let t := Cycle.rewind p x
  let f := column read seed s t
  let q (i : Column) := atColumn t.1 (t.2.2 i)
  let next (v : Saved) := finish read seed s b t.2.1 v.1 a v.2
  let nextQueries (v : Saved) := finishQueries read seed s b t.2.1 v.1 a v.2
  exact combine_queries_length (scan (Finset.card C) f) (trace (Finset.card C) f q) next nextQueries
    (trace_length f q) (fun v => finishQueries_length read seed s b t.2.1 v.1 a v.2)

open Classical in
noncomputable def queries (read : Read) (seed : List UInt8) (s : Statement seed) (y : Path) (b : Coins) : List Path :=
  let a := read y
  y :: (if Replay.checks seed s y a then
    if good : y.2.2.2 ∈ C then
      afterQueries read seed s b (rowOf y) (PathIndex.rankRing ⟨y.2.2.2,good⟩) a
    else [] else [])

theorem queries_length (read : Read) (seed : List UInt8) (s : Statement seed) (y : Path) (b : Coins) :
    (queries read seed s y b).length = (run read seed s y b).columnCalls + (run read seed s y b).retryCalls := by
  let report := run read seed s y b
  change (queries read seed s y b).length = report.columnCalls + report.retryCalls
  by_cases check : Replay.checks seed s y (read y)
  · by_cases good : y.2.2.2 ∈ C
    · let x := PathIndex.rankRing ⟨y.2.2.2, good⟩
      have whole : report = afterOriginal read seed s b (rowOf y) x (read y) := by
        change run read seed s y b = _
        rw [run, ite_eq_left check, dite_eq_left good]
      have calls : queries read seed s y b = y :: afterQueries read seed s b (rowOf y) x (read y) := by
        rw [queries, ite_eq_left check, dite_eq_left good]
      rw [whole, calls, List.length_cons, Nat.add_comm _ 1]
      exact afterQueries_length read seed s b (rowOf y) x (read y)
    · have whole : report = ⟨[],1,0⟩ := by
        change run read seed s y b = _
        rw [run, ite_eq_left check, dite_eq_right good]
      have calls : queries read seed s y b = [y] := by rw [queries, ite_eq_left check, dite_eq_right good]
      rw [whole, calls]
      rfl
  · have whole : report = ⟨[],1,0⟩ := by
      change run read seed s y b = _
      rw [run, ite_eq_right check]
    have calls : queries read seed s y b = [y] := by rw [queries, ite_eq_right check]
    rw [whole, calls]
    rfl

theorem finishQueries_mem (read : Read) (seed : List UInt8) (s : Statement seed) (b : Coins)
    (c d : R) (a z : Transcript) (q : Path) (h : q ∈ finishQueries read seed s b c d a z) :
    q ∈ paths := by
  unfold finishQueries at h
  by_cases ok : valid seed s (pair c d a.opening.w z.opening.w)
  · rw [ite_eq_left ok] at h
    exact False.elim (List.not_mem_nil h)
  · rw [ite_eq_right ok] at h
    have mem : q ∈ trace _ (attempt read seed s b c d a z) (fun i => (retry b i).val) := h
    obtain ⟨i, eq⟩ := trace_mem (attempt read seed s b c d a z) (fun i => (retry b i).val) q mem
    exact eq ▸ (retry b i).property

theorem columnQueries_mem (read : Read) (seed : List UInt8) (s : Statement seed)
    (y : Path) (within : y ∈ paths) (x : Column) (q : Path)
    (h : q ∈ columnQueries read seed s (rowOf y) x) : q ∈ paths := by
  unfold columnQueries at h
  obtain ⟨i, rfl⟩ := trace_mem _ _ _ h
  rw [PathIndex.path_set] at within ⊢
  simp only [Protocols.stepTuples, Finset.mem_product] at within ⊢
  exact ⟨within.1, within.2.1, within.2.2.1, (Cycle.challenge (x+i)).property⟩

theorem afterQueries_mem (read : Read) (seed : List UInt8) (s : Statement seed) (b : Coins)
    (y : Path) (within : y ∈ paths) (x : Column) (a : Transcript) (q : Path)
    (h : q ∈ afterQueries read seed s b (rowOf y) x a) : q ∈ paths := by
  unfold afterQueries at h
  rcases List.mem_append.mp h with col | retry
  · exact columnQueries_mem read seed s y within x q col
  · cases e : (scan _ (column read seed s (Cycle.rewind (rowOf y) x))).answer with
    | none => simp only [e, Option.elim_none, List.not_mem_nil] at retry
    | some v =>
      simp only [e, Option.elim_some] at retry
      exact finishQueries_mem _ _ _ _ _ _ _ _ _ retry

theorem queries_mem (read : Read) (seed : List UInt8) (s : Statement seed) (y : Path)
    (within : y ∈ paths) (b : Coins) (q : Path) (h : q ∈ queries read seed s y b) : q ∈ paths := by
  unfold queries at h
  rcases List.mem_cons.mp h with rfl | h
  · exact within
  · by_cases check : Replay.checks seed s y (read y)
    · rw [ite_eq_left check] at h
      by_cases good : y.2.2.2 ∈ C
      · rw [dite_eq_left good] at h
        exact afterQueries_mem _ _ _ _ _ within _ _ _ h
      · rw [dite_eq_right good] at h
        exact False.elim (List.not_mem_nil h)
    · rw [ite_eq_right check] at h
      exact False.elim (List.not_mem_nil h)

noncomputable def typedQueries (read : Read) (seed : List UInt8) (s : Statement seed)
    (y : ↥paths) (b : Coins) : List ↥paths :=
  (queries read seed s y.val b).attach.map fun q =>
    ⟨q.val, queries_mem read seed s y.val y.property b q.val q.property⟩

theorem typedQueries_length (read : Read) (seed : List UInt8) (s : Statement seed)
    (y : ↥paths) (b : Coins) :
    (typedQueries read seed s y b).length = (run read seed s y.val b).columnCalls + (run read seed s y.val b).retryCalls := by
  simp only [typedQueries, List.length_map, List.length_attach, queries_length]

end ProtogaLattice.Exec.IVC.InteractiveGame.ShortScan
