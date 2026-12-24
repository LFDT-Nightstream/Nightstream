import ProtogaLattice.Proofs.Compression.Argument.ScheduledLayout

/-! # Rank-16 placement and row selection in `compress/layout.rs` -/

namespace ProtogaLattice.Exec.IVC.Lane.Key28Schedule

open Compression.Verifier CompressedSchedule

def registeredRows : List (ℕ × ℕ) := [(26, 27), (27, 28), (28, 28)]

def countVars (bound : ℕ) := Nat.clog 2 (2 * bound + 1)

def nextMultiple (cursor width : ℕ) := cursor + (width - cursor % width) % width

def histogramSlice (cursor steps : ℕ) : Slice :=
  let v := countVars ((steps - 1) * 384)
  ⟨nextMultiple cursor (2 ^ v), v⟩

def place (cursor steps : ℕ) : ℕ :=
  let s := histogramSlice cursor steps
  s.offset + 2 ^ s.vars

def witnessLen (steps : List ℕ) :=
  let long := longRuns steps
  long.foldl place ((steps.length + long.length) * 2^24)

def tableSpan (steps : List ℕ) := Nat.clog 2 ((longRuns steps).length * 2^24)

def pick (steps : List ℕ) : Option (ℕ × ℕ) :=
  if 1 ≤ steps.length ∧ steps.length ≤ 64 ∧ ∀ n ∈ steps, 1 ≤ n ∧ n ≤ 64 then
    registeredRows.find? fun row => Nat.clog 2 (witnessLen steps) ≤ row.1 ∧ tableSpan steps + 2 ≤ row.2
  else none

variable {k : ℕ} (steps : Fin k → ℕ)
local notation "long" => longRuns (List.ofFn steps)

def cursor (i : ℕ) := ((long).take i).foldl place (claimCount steps * 2^24)

def placedLayout (row : ℕ × ℕ) (ns : Fin k → ℕ) : Compress.Layout (claimCount ns) where
  witness i := ⟨i.val * 2^24, 24⟩
  counts i := histogramSlice (cursor ns i) (ns (claimAt ns i).1)
  witnessVars := row.1
  spanVars := tableSpan (List.ofFn ns)
  keyBlockVars := 18

theorem histogram_aligned (x n : ℕ) :
    2 ^ (histogramSlice x n).vars ∣ (histogramSlice x n).offset := by
  let w := 2 ^ countVars ((n - 1) * 384)
  change w ∣ x + (w - x % w) % w
  rw [Nat.dvd_iff_mod_eq_zero, Nat.add_mod_mod, ← Nat.mod_add_mod,
    Nat.add_sub_of_le (Nat.mod_lt x (show 0 < w from Nat.two_pow_pos _)).le, Nat.mod_self]

theorem place_ge (ns : List ℕ) (x : ℕ) : x ≤ ns.foldl place x := by
  induction ns generalizing x with
  | nil => exact le_rfl
  | cons n ns ih => exact (Nat.le_add_right _ _).trans ((Nat.le_add_right _ _).trans (ih (place x n)))

theorem witnessLen_eq :
    witnessLen (List.ofFn steps) = (long).foldl place (claimCount steps * 2^24) := by
  simp only [witnessLen, List.length_ofFn, claim_count]

theorem cursor_le (i : ℕ) : cursor steps i ≤ witnessLen (List.ofFn steps) := by
  rw [witnessLen_eq]
  have le := place_ge ((long).drop i) (cursor steps i)
  unfold cursor at le
  rwa [← List.foldl_append, List.take_append_drop] at le

theorem cursor_next (i : Fin (claimCount steps)) (running : (claimAt steps i).2 = true) :
    place (cursor steps i) (steps (claimAt steps i).1) = cursor steps (i.val + 1) := by
  simp only [cursor, List.take_add_one, running_at steps i running, List.foldl_append]
  rfl

theorem witnessLen_le (legal : ∀ i, steps i ≤ 64) :
    witnessLen (List.ofFn steps) ≤ claimCount steps * 2^24 + (long).length * 2^17 := by
  have bound (ns : List ℕ) (cap : ∀ n ∈ ns, n ≤ 64) (x : ℕ) :
      ns.foldl place x ≤ x + ns.length * 2^17 := by
    induction ns generalizing x with
    | nil => simp
    | cons n ns ih =>
      have limit := cap n List.mem_cons_self
      let w := 2 ^ countVars ((n - 1) * 384)
      have width : w ≤ 2^16 := Nat.pow_le_pow_right (by decide)
        (Nat.clog_le_of_le_pow (by omega))
      have pad := Nat.mod_lt (w - x % w) (show 0 < w from Nat.two_pow_pos _)
      apply (ih (fun i h => cap i (List.mem_cons_of_mem _ h)) (place x n)).trans
      change x + (w - x % w) % w + w + ns.length * 2^17 ≤ x + (ns.length + 1) * 2^17
      omega
  rw [witnessLen_eq]
  apply bound
  intro n hn
  obtain ⟨i,rfl⟩ := List.mem_ofFn.mp (List.mem_filter.mp hn).1
  exact legal i

end ProtogaLattice.Exec.IVC.Lane.Key28Schedule
