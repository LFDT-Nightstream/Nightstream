import ProtogaLattice.Implementation.Compression.Transcript.Replay

/-! # Witness and lookup slices for v1 kind-15 schedules (compress/layout.rs::place) -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredLayout

open CompressedSchedule CompressedTranscript Compression.Verifier

/-- The ideal game requires dimensions even when no registered row fits.
The file reader still requires a successful `pick`. -/
def widths (xs : List ℕ) : ℕ × ℕ :=
  (pick xs).getD (Nat.clog 2 (dimensions xs).1, tableSpan xs + 2)

def countSlice (cursor n : ℕ) : Slice :=
  let w := tableWidth n
  ⟨cursor + (w - cursor % w) % w, Nat.clog 2 (2 * (128 * (n-1)) + 1)⟩

def layout {k : ℕ} (steps : Fin k → ℕ) : Compress.Layout (claimCount steps) where
  witness i := ⟨i.val * 2^25,25⟩
  counts i :=
    let earlier := (longRuns (List.ofFn steps)).take i.val
    countSlice (tableEnd (claimCount steps * 2^25) earlier) (steps (claimAt steps i).1)
  witnessVars := (widths (List.ofFn steps)).1
  spanVars := tableSpan (List.ofFn steps)
  keyBlockVars := 19

theorem covered (xs : List ℕ) : (dimensions xs).1 ≤ 2 ^ (widths xs).1 := by
  unfold widths
  cases h : pick xs with
  | none => exact Nat.le_pow_clog (by decide) _
  | some row =>
    unfold pick at h
    split at h
    · contradiction
    have ok := List.find?_some h
    exact (of_decide_eq_true ok).1

theorem end_ge (ns : List ℕ) (cursor : ℕ) : cursor ≤ tableEnd cursor ns := by
  induction ns generalizing cursor with
  | nil => exact le_rfl
  | cons n ns ih =>
    exact le_trans (by unfold afterTable; omega : cursor ≤ afterTable cursor (tableWidth n)) (ih _)

theorem table_at (ns : List ℕ) (cursor i : ℕ) (h : i < ns.length) :
    afterTable (tableEnd cursor (ns.take i)) (tableWidth ns[i]) ≤ tableEnd cursor ns := by
  induction ns generalizing cursor i with
  | nil => simp at h
  | cons n ns ih =>
    cases i with
    | zero => exact end_ge ns _
    | succ i => exact ih (afterTable cursor (tableWidth n)) i (by simpa using h)

theorem count_aligned (cursor n : ℕ) :
    2 ^ (countSlice cursor n).vars ∣ (countSlice cursor n).offset := by
  let w := tableWidth n
  have pos : 0 < w := Nat.two_pow_pos _
  change w ∣ cursor + (w - cursor % w) % w
  by_cases h : cursor % w = 0
  · rw [h, Nat.sub_zero, Nat.mod_self, Nat.add_zero]
    exact Nat.dvd_iff_mod_eq_zero.mpr h
  have rem := Nat.mod_lt cursor pos
  rw [Nat.mod_eq_of_lt (show w - cursor % w < w by omega)]
  refine ⟨cursor / w + 1, ?_⟩
  rw [Nat.mul_add, Nat.mul_one]
  have := Nat.mod_add_div cursor w
  omega

theorem fits (s : Slice) (v : ℕ) (align : 2 ^ s.vars ∣ s.offset)
    (size : s.offset + 2 ^ s.vars ≤ 2 ^ v) : s.Fits v :=
  ⟨align,size,(Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp
    ((Nat.le_add_left _ _).trans size)⟩

variable {k : ℕ} (steps : Fin k → ℕ)

theorem room : claimCount steps * 2^25 ≤ 2 ^ (layout steps).witnessVars := by
  apply le_trans _ (covered (List.ofFn steps))
  simp only [dimensions,List.length_ofFn,claim_count]
  exact end_ge _ _

theorem witness_fits (i : Fin (claimCount steps)) :
    ((layout steps).witness i).Fits (layout steps).witnessVars := by
  refine fits _ _ (dvd_mul_left _ _) (le_trans ?_ (room steps))
  exact (Nat.succ_mul i.val (2^25)).symm.le.trans (Nat.mul_le_mul_right _ i.isLt)

theorem span_le : (layout steps).spanVars ≤ (layout steps).witnessVars := by
  apply Nat.clog_le_of_le_pow
  apply le_trans _ (room steps)
  rw [claim_count]
  exact Nat.mul_le_mul_right _ (Nat.le_add_left _ _)

theorem span_bound (hk : k ≤ 64) : (layout steps).spanVars ≤ 32 := by
  have short : (longRuns (List.ofFn steps)).length ≤ k :=
    (List.length_filter_le _ _).trans List.length_ofFn.le
  apply Nat.clog_le_of_le_pow
  exact (Nat.mul_le_mul_right (2^25) (short.trans hk)).trans (by decide)

theorem running_index {k : ℕ} (steps : Fin k → ℕ) (i : Fin (claimCount steps))
    (hr : (claimAt steps i).2 = true) :
    ∃ h : i.val < (longRuns (List.ofFn steps)).length,
      (longRuns (List.ofFn steps))[i.val]'h = steps (claimAt steps i).1 := by
  let runs := (List.finRange k).filter fun c => 2 ≤ steps c
  have tables : longRuns (List.ofFn steps) = runs.map steps := by
    rw [longRuns, List.ofFn_eq_map, List.filter_map]
    rfl
  let running := runs.map (·, true)
  let fresh := (List.finRange k).map (·, false)
  have bound : i.val < (running ++ fresh).length := i.isLt
  have atIndex : claimAt steps i = (running ++ fresh)[i.val]'bound := rfl
  have before : i.val < running.length := by
    by_contra! after
    rw [atIndex, List.getElem_append_right after, List.getElem_map] at hr
    contradiction
  rw [tables]
  refine ⟨by simpa only [running, List.length_map] using before, ?_⟩
  rw [atIndex, List.getElem_append_left before, List.getElem_map, List.getElem_map]

theorem counts_fit (i : Fin (claimCount steps)) (hr : (claimAt steps i).2 = true) :
    ((layout steps).counts i).Fits (layout steps).witnessVars := by
  obtain ⟨h,eq⟩ := running_index steps i hr
  refine fits _ _ (count_aligned _ _) (le_trans ?_ (covered (List.ofFn steps)))
  have hit := table_at _ (claimCount steps * 2^25) _ h
  rw [eq] at hit
  simp only [dimensions, List.length_ofFn]
  rw [← claim_count]
  exact hit

theorem running_fits (i : Fin (claimCount steps)) (hr : (claimAt steps i).2 = true) :
    ((layout steps).witness i).Fits (layout steps).spanVars := by
  obtain ⟨h,_⟩ := running_index steps i hr
  refine fits _ _ (dvd_mul_left _ _) (le_trans ?_ (Nat.le_pow_clog (by decide : 1 < 2) _))
  exact (Nat.succ_mul i.val (2^25)).symm.le.trans (Nat.mul_le_mul_right _ h)

end ProtogaLattice.Exec.IVC.Lane.RegisteredLayout
