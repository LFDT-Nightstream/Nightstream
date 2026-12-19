import W22CompiledColumns

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Compiled

open Exec Exec.IVC Exec.IVC.Lane.JointHistory
open Exec.IVC.DirectFresh
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

def grouping : RegisteredLanes.Grouping 3 2 where
  n := ![21, 20]
  d _ := 8
  m := ![2, 1]
  run g := Fin.cases (fun j : Fin 2 => j.castSucc)
    (fun i => Fin.cases (fun _ : Fin 1 => (2 : Fin 3)) (fun j => j.elim0) i) g
  group := ![0, 0, 1]
  localIndex c := Fin.cases (0 : Fin 2)
    (fun j => Fin.cases (1 : Fin 2) (fun i => Fin.cases (0 : Fin 1) (fun u => u.elim0) i) j) c
  routes := by intro g; fin_cases g <;> intro j <;> fin_cases j <;> rfl
  covers := by intro c; fin_cases c <;> rfl
  hasLane _ := true

def chunks (n : ℕ) := (n + 32767) / 32768

def offset (width : Fin 3 → ℕ) : Fin 3 → ℕ :=
  ![0, chunks (width 0), chunks (width 0) + chunks (width 1)]

def FitsTable (width : Fin 3 → ℕ) :=
  chunks (width 0) + chunks (width 1) + chunks (width 2) ≤ 128

theorem before (width : Fin 3 → ℕ) (c d : Fin 3) (lt : c < d) :
    offset width c * 2^15 + width c ≤ offset width d * 2^15 := by
  fin_cases c <;> fin_cases d <;> first | exact False.elim (by revert lt; decide) |
    norm_num [offset, chunks]; omega

theorem within (width : Fin 3 → ℕ) (fits : FitsTable width) (c : Fin 3) :
    offset width c * 2^15 + width c ≤ 2^22 := by
  fin_cases c <;> norm_num [offset, FitsTable, chunks] at fits ⊢ <;> omega

theorem fits_iff (width : Fin 3 → ℕ) :
    FitsTable width ↔ ∀ c, offset width c * 2^15 + width c ≤ 2^22 := by
  refine ⟨within width, fun h => ?_⟩
  have last := h 2
  norm_num [FitsTable, offset, chunks] at last ⊢
  omega

theorem disjoint (width : Fin 3 → ℕ) (c d : Fin 3) (i j : ℕ)
    (hi : i < width c) (hj : j < width d)
    (same : offset width c * 2^15 + i = offset width d * 2^15 + j) :
    c = d ∧ i = j := by
  rcases lt_trichotomy c d with lt | rfl | gt
  · have := before width c d lt
    omega
  · exact ⟨rfl, Nat.add_left_cancel same⟩
  · have := before width d c gt
    omega

def witnessLen (width : Fin 3 → ℕ) :=
  (offset width 2 + chunks (width 2)) * 2^15

def selectWitness (width : Fin 3 → ℕ) :=
  [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30].find?
    fun n : ℕ => witnessLen width ≤ 2^n

def chunkVars (width : Fin 3 → ℕ) :=
  let vars := fun c => Nat.clog 2 (max 2 (width c))
  min 15 (min (vars 0) (min (vars 1) (vars 2)))

theorem coverage (width : Fin 3 → ℕ) (c : Fin 3) (i : ℕ) (hi : i < width c) :
    i / 32768 < chunks (width c) ∧
    offset width c * 2^15 + i = (offset width c + i / 32768) * 2^15 + i % 32768 := by
  unfold chunks
  omega

theorem contiguous (width : Fin 3 → ℕ) :
    offset width 0 = 0 ∧
    ∀ i : Fin 2, offset width i.succ = offset width i.castSucc + chunks (width i.castSucc) := by
  exact ⟨rfl, by intro i; fin_cases i <;> simp [offset]⟩

theorem selected (width : Fin 3 → ℕ) (lower : 2^21 < witnessLen width)
    (upper : FitsTable width) : selectWitness width = some 22 := by
  have cap : witnessLen width ≤ 2^22 := by
    change (chunks (width 0) + chunks (width 1) + chunks (width 2)) * 2^15 ≤ 2^22
    unfold FitsTable at upper
    omega
  have skip (n : ℕ) (h : n ≤ 21) : ¬ witnessLen width ≤ 2^n :=
    Nat.not_le_of_lt ((Nat.pow_le_pow_right (by decide) h).trans_lt lower)
  simp only [selectWitness, List.find?_cons, decide_false, decide_true, skip 16 (by decide),
    skip 17 (by decide), skip 18 (by decide), skip 19 (by decide), skip 20 (by decide),
    skip 21 (by decide), cap]

structure Dimensions (width height : Fin 3 → ℕ) : Prop where
  table : FitsTable width
  lower : 2^21 < witnessLen width
  bounded : ∀ c, max (width c) (height c) ≤ 2 ^ grouping.n (grouping.group c)
  minimal : ∀ c, 2 ^ (grouping.n (grouping.group c) - 1) < max (width c) (height c)

variable {e : ℕ} (run : Fin 3 → RunSpec e)

structure Size : Prop extends Dimensions (columns run) (rows run) where
  last : ∀ c, ∃ l cell, cell ∈ (cs run c).mats l ∧ cell.row.val + 1 = rows run c
  live : ∀ c, ∃ i, keep run c i = true

theorem size_of_layout {width height : Fin 3 → ℕ} (cols : columns run = width)
    (rs : rows run = height) (bounds : Dimensions width height)
    (last : ∀ c, ∃ l cell, cell ∈ (cs run c).mats l ∧ cell.row.val + 1 = height c)
    (live : ∀ c, ∃ i, keep run c i = true) : Size run := by
  subst width height
  exact ⟨bounds, last, live⟩

theorem chunk_vars : chunkVars (columns run) = 15 := by
  have bound (c : Fin 3) : 15 ≤ Nat.clog 2 (max 2 (columns run c)) := by
    apply (Nat.lt_clog_iff_pow_lt (by decide : 1 < 2) (y := 14)).mpr
    exact lt_of_lt_of_le (by decide : 2^14 < Circuit.v1LaneFirstColumn)
      ((Nat.le_add_right Circuit.v1LaneFirstColumn (run c).block.k).trans (le_max_right 2 _))
  exact min_eq_left (le_min (bound 0) (le_min (bound 1) (bound 2)))

theorem direct_rounds (size : Size run) (c : Fin 3) :
    max (Nat.clog 2 (max 2 (directCols run c))) (Nat.clog 2 (max 2 (usedRows run c))) =
      grouping.n (grouping.group c) := by
  rw [direct_cols, used_rows run c (size.last c)]
  have upper := size.bounded c
  have lower := size.minimal c
  have two : 2 ≤ 2 ^ grouping.n (grouping.group c) := by fin_cases c <;> decide
  apply le_antisymm
  · rw [max_le_iff, Nat.clog_le_iff_le_pow (by decide : 1 < 2),
      Nat.clog_le_iff_le_pow (by decide : 1 < 2)]
    exact ⟨max_le two ((le_max_left ..).trans upper), max_le two ((le_max_right ..).trans upper)⟩
  · by_contra! small
    have h := Nat.le_sub_one_of_lt small
    rw [max_le_iff, Nat.clog_le_iff_le_pow (by decide : 1 < 2),
      Nat.clog_le_iff_le_pow (by decide : 1 < 2)] at h
    exact (Nat.not_le_of_gt lower) (max_le ((le_max_right ..).trans h.1) ((le_max_right ..).trans h.2))

theorem degree (c : Fin 3) : 1 + max (cs run c).degree 4 = grouping.d (grouping.group c) := rfl

variable (a : Seed)

def profile : DirectProfile (circuits run a).lane where
  direct c := direct_layout run c a
  wVars := 22
  chunkVars := 15
  chunkOffset := offset (columns run)
  directCols := columns run
  isLane := keep run
  boolCovered_sound c z sat one col _ lane off := boolean run c z sat one col lane off

theorem packing (size : Size run) :
    let p := profile run a
    p.directCols = directCols run ∧ p.chunkVars = chunkVars p.directCols ∧
    selectWitness p.directCols = some p.wVars ∧
    ∀ c, p.chunkOffset c = offset (directCols run) c := by
  have same : directCols run = columns run := funext (direct_cols run)
  rw [same]
  exact ⟨rfl, (chunk_vars run).symm, selected _ size.lower size.table, fun _ => rfl⟩

theorem lane_present (size : Size run) (c : Fin 3) :
    grouping.hasLane c = true ↔
      ∃ i, 8 < i ∧ i < (profile run a).directCols c ∧ (profile run a).isLane c i = true := by
  obtain ⟨i, h⟩ := size.live c
  obtain ⟨privateCol, bound⟩ := keep_bounds run c i h
  exact ⟨fun _ => ⟨i, privateCol, bound, h⟩, fun _ => rfl⟩

theorem supports (size : Size run) :
    RegisteredLanes.Supports (circuits run a) (profile run a) grouping := by
  refine ⟨fun c l cell h => (row_bound run c l cell h).trans_le
    ((le_max_right ..).trans (size.bounded c)), ?_, ?_⟩
  · intro c t h
    change t ∈ [(1, [0, 1]), (-1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])] at h
    simp only [List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with rfl | rfl | rfl <;> decide
  · intro c i bound _
    exact ⟨rfl, bound.trans_le ((le_max_left ..).trans (size.bounded c))⟩

end
end ProtogaLattice.Akita.Automatic.Compiled

#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.grouping
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.chunks
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.offset
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.FitsTable
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.before
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.within
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.fits_iff
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.disjoint
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.witnessLen
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.selectWitness
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.chunkVars
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.coverage
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.contiguous
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.selected
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.Dimensions
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.Size
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.size_of_layout
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.chunk_vars
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.direct_rounds
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.degree
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.profile
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.packing
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.lane_present
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.supports
