import ProtogaLattice.Spec.Compression.Run.Statement
import Mathlib.Data.Nat.Log

/-!
# Capacity of the six pinned key30 Akita rows for standard v1 kind-15 proofs

Specializes `compress/layout.rs::place` and `compress/akita.rs::SCHEDULES` to
2^19 blocks of 64 lanes per claim, four lookup columns and at most 64 steps per run.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedSchedule

def rows : List (ℕ × ℕ) := [(26,27),(27,28),(28,29),(29,29),(29,30),(30,30)]

def longRuns (steps : List ℕ) := steps.filter (2 ≤ ·)

def tableWidth (steps : ℕ) := 2 ^ Nat.clog 2 (2 * (128 * (steps-1)) + 1)

def afterTable (cursor width : ℕ) := cursor + (width - cursor % width) % width + width

def tableEnd : ℕ → List ℕ → ℕ
  | cursor, [] => cursor
  | cursor, n::ns => tableEnd (afterTable cursor (tableWidth n)) ns

def dimensions (steps : List ℕ) : ℕ × ℕ :=
  let long := longRuns steps
  (tableEnd ((steps.length + long.length) * 2^25) long, 4 * max 1 (long.length * 2^25))

def pick (steps : List ℕ) : Option (ℕ × ℕ) :=
  if steps.isEmpty || 64 < steps.length then none else
    rows.find? fun row => (dimensions steps).1 ≤ 2^row.1 ∧ (dimensions steps).2 ≤ 2^row.2

theorem aligned_end (cursor width : ℕ) (positive : 0 < width) :
    afterTable cursor width =
      (if cursor % width = 0 then cursor else cursor + (width - cursor % width)) + width := by
  unfold afterTable
  split
  · rename_i eq
    rw [eq,Nat.sub_zero,Nat.mod_self,Nat.add_zero]
  · rename_i diff
    have rem := Nat.mod_lt cursor positive
    rw [Nat.mod_eq_of_lt (show width - cursor % width < width by omega)]

theorem claim_count {k : ℕ} (steps : Fin k → ℕ) :
    claimCount steps = k + (longRuns (List.ofFn steps)).length := by
  simp only [claimCount,claimList,longRuns,List.length_append,List.length_map,List.length_finRange,
    List.ofFn_eq_map,List.filter_map,List.length_map]
  rw [Nat.add_comm]
  rfl

open Circuit

attribute [local instance] fact_nonSquare_v1

theorem running_table {e k : ℕ} (h8 : 4+4 < 2^e) (seed : List UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span) (steps : Fin k → ℕ) (i : Fin k) :
    tableWidth (steps i) = 2 ^ Nat.clog 2 (2 * runBound (v1Runs h8 seed B spans) steps i + 1) := by
  change 2 ^ Nat.clog 2 (2*(128*(steps i-1))+1) = 2 ^ Nat.clog 2 (2*((steps i-1)*128*(2-1))+1)
  simp [Nat.mul_comm]

theorem width_bound (steps : ℕ) (fits : steps ≤ 64) : 0 < tableWidth steps ∧ tableWidth steps ≤ 16384 := by
  have h : 2 * (128 * (steps-1)) + 1 ≤ 2^14 := by omega
  exact ⟨Nat.two_pow_pos _, Nat.pow_le_pow_right (by decide) (Nat.clog_le_of_le_pow h)⟩

theorem end_bound (steps : List ℕ) (cap : ∀ n ∈ steps, n ≤ 64) (cursor : ℕ) :
    cursor + steps.length ≤ tableEnd cursor steps ∧ tableEnd cursor steps ≤ cursor + 32768 * steps.length := by
  induction steps generalizing cursor with
  | nil => simp [tableEnd]
  | cons n ns ih =>
    obtain ⟨pos,hi⟩ := width_bound n (cap n (by simp))
    have pad := Nat.mod_lt (tableWidth n - cursor % tableWidth n) pos
    obtain ⟨lo,up⟩ := ih (fun i h => cap i (List.mem_cons_of_mem _ h)) (afterTable cursor (tableWidth n))
    simp only [tableEnd,List.length_cons]
    unfold afterTable at lo up ⊢
    omega

theorem row_exists (w v : ℕ) : (∃ r ∈ rows, w ≤ 2^r.1 ∧ v ≤ 2^r.2) ↔ w ≤ 2^30 ∧ v ≤ 2^30 := by
  constructor
  · rintro ⟨r,h,hw,hv⟩
    simp only [rows,List.mem_cons,List.not_mem_nil,or_false] at h
    rcases h with h|h|h|h|h|h <;> subst r <;> norm_num at hw hv ⊢ <;> omega
  · exact fun h => ⟨(30,30),by decide,h⟩

/-- With 2^25 witness cells per claim, the first fitting row exists exactly for nonempty
batches of up to 32 one-step runs, or at most 31 claims with at most eight running tables. -/
theorem capacity (steps : List ℕ) (legal : ∀ n ∈ steps, 0<n ∧ n≤64) :
    (pick steps).isSome ↔ 0 < steps.length ∧
      (if (longRuns steps).length=0 then steps.length≤32 else
        steps.length+(longRuns steps).length≤31 ∧ (longRuns steps).length≤8) := by
  let long := longRuns steps
  have bound := end_bound long (fun n hn => (legal n (List.mem_filter.mp hn).1).2) ((steps.length+long.length)*2^25)
  have eq : (pick steps).isSome ↔ 0<steps.length ∧ steps.length≤64 ∧
      (dimensions steps).1 ≤ 2^30 ∧ (dimensions steps).2 ≤ 2^30 := by
    unfold pick
    split
    · rename_i h
      simp only [Bool.or_eq_true,List.isEmpty_iff,decide_eq_true_eq] at h
      rcases h with empty|big
      · subst steps; simp
      · simp [Nat.not_le_of_gt big]
    · rename_i h
      simp only [Bool.or_eq_true,List.isEmpty_iff,decide_eq_true_eq,not_or] at h
      have nonempty := List.length_pos_iff.mpr h.1
      rw [List.find?_isSome]
      simp only [decide_eq_true_eq]
      rw [row_exists]
      simp [nonempty,Nat.le_of_not_gt h.2]
  rw [eq]
  change (0<steps.length ∧ steps.length≤64 ∧ tableEnd ((steps.length+long.length)*2^25) long ≤ 2^30 ∧
    4 * max 1 (long.length * 2^25) ≤ 2^30) ↔ _
  change _ ↔ 0<steps.length ∧ (if long.length=0 then steps.length≤32 else steps.length+long.length≤31 ∧ long.length≤8)
  split
  · rename_i h
    omega
  · rename_i h
    omega

theorem runs_capacity {k : ℕ} (steps : Fin k → ℕ) (legal : ∀ i, 0<steps i ∧ steps i≤64) :
    (pick (List.ofFn steps)).isSome ↔ 0<k ∧
      (if (longRuns (List.ofFn steps)).length=0 then k≤32 else
        claimCount steps≤31 ∧ (longRuns (List.ofFn steps)).length≤8) := by
  rw [capacity _ (by intro n hn; obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hn; exact legal i), claim_count, List.length_ofFn]

end ProtogaLattice.Exec.IVC.Lane.CompressedSchedule
