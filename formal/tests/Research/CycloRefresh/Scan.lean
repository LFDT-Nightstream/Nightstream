import tests.Research.CycloRefresh.Schedule

/-! # Bounded search for the first accepting replay -/

namespace ProtogaLattice.Research.CycloRefresh.Replay

variable {X : Type}

def scan (test : X → Bool) (stream : ℕ → X) : ℕ → ℕ → Option X × ℕ
  | _, 0 => (none, 0)
  | start, fuel + 1 =>
    let y := stream start
    if test y then (some y, 1) else
      let next := scan test stream (start + 1) fuel
      (next.1, next.2 + 1)

theorem scan_limit (test : X → Bool) (stream : ℕ → X) (start fuel : ℕ) :
    (scan test stream start fuel).2 ≤ fuel := by
  induction fuel generalizing start with
  | zero => exact le_rfl
  | succ fuel ih =>
    rw [scan]
    dsimp only
    split
    · exact Nat.succ_le_succ (Nat.zero_le _)
    · exact Nat.succ_le_succ (ih _)

theorem first_hit (test : X → Bool) (stream : ℕ → X) (start stop fuel : ℕ)
    (beginning : start ≤ stop) (enough : stop < start + fuel)
    (found : test (stream stop) = true)
    (early : ∀ k, start ≤ k → k < stop → test (stream k) = false) :
    scan test stream start fuel = (some (stream stop), stop - start + 1) := by
  induction fuel generalizing start with
  | zero => omega
  | succ fuel ih =>
    by_cases eq : start = stop
    · subst start
      simp [scan, found]
    have miss := early start le_rfl (by omega)
    have next := ih (start + 1) (by omega) (by omega) (fun k h => early k (by omega))
    rw [scan]
    simp only [miss, Bool.false_eq_true, ↓reduceIte, next, Prod.mk.injEq, true_and]
    omega

open Finset Classical
variable {I : Type} [Fintype I] [DecidableEq I] (D : Finset X)
  (accept : (I → X) → Prop)

theorem scan_at {w : Window I X (#D)} (member : w ∈ trials D I)
    (ok : accept w.1) (i : I) (found : ∃ j, hit accept i w.1 (w.2 j))
    (test : X → Bool) (correct : ∀ x, test x = true ↔ hit accept i w.1 x)
    (stream : ℕ → X) (samples : ∀ j : Fin (#D), stream j.val = w.2 j)
    (budget : ℕ) (enough : extra (#D) (active accept) (hit accept) i w ≤ budget) :
    let result := scan test stream 0 budget
    result.1 = some (select D accept w i) ∧
      result.2 ≤ extra (#D) (active accept) (hit accept) i w := by
  obtain ⟨_, diff, accepted, j, eq, early, bound⟩ := selected_at D accept member ok i found
  have found : test (stream j.val) = true := by
    rw [correct, samples, ← eq]
    exact ⟨diff, accepted⟩
  have before (k : ℕ) (_ : 0 ≤ k) (lt : k < j.val) : test (stream k) = false := by
    have inside : k < #D := lt.trans j.isLt
    rw [← Bool.not_eq_true, correct, samples ⟨k, inside⟩]
    exact early _ lt
  dsimp only
  rw [first_hit test stream 0 j.val budget (by omega) (by omega) found before,
    samples j, eq, Nat.sub_zero]
  exact ⟨rfl, bound⟩

theorem scan_selected {w : Window I X (#D)} (member : w ∈ trials D I)
    (ok : accept w.1) (success : ¬failed D accept w)
    (i : I) (test : X → Bool) (correct : ∀ x, test x = true ↔ hit accept i w.1 x)
    (stream : ℕ → X) (samples : ∀ j : Fin (#D), stream j.val = w.2 j)
    (budget : ℕ) (enough : extra (#D) (active accept) (hit accept) i w ≤ budget) :
    let result := scan test stream 0 budget
    result.1 = some (select D accept w i) ∧
      result.2 ≤ extra (#D) (active accept) (hit accept) i w := by
  refine scan_at D accept member ok i ?_ test correct stream samples budget enough
  by_contra! miss
  exact success ⟨i, ok, miss⟩

def table (test : I → X → Bool) (stream : ℕ → X) (fallback : I → X) :
    List I → ℕ → (I → X) × ℕ
  | [], _ => (fallback, 0)
  | i :: rest, fuel =>
    let next := scan (test i) stream 0 fuel
    let tail := table test stream fallback rest (fuel - next.2)
    (Function.update tail.1 i (next.1.getD (fallback i)), next.2 + tail.2)

omit [Fintype I] in
theorem table_limit (test : I → X → Bool) (stream : ℕ → X) (fallback : I → X)
    (sites : List I) (fuel : ℕ) :
    (table test stream fallback sites fuel).2 ≤ fuel := by
  induction sites generalizing fuel with
  | nil => exact Nat.zero_le _
  | cons i rest ih =>
    rw [table]
    dsimp only
    have here := scan_limit (test i) stream 0 fuel
    have remaining := ih (fuel - (scan (test i) stream 0 fuel).2)
    omega

theorem table_selected {w : Window I X (#D)} (member : w ∈ trials D I)
    (ok : accept w.1) (success : ¬failed D accept w)
    (test : I → X → Bool) (correct : ∀ i x, test i x = true ↔ hit accept i w.1 x)
    (stream : ℕ → X) (samples : ∀ j : Fin (#D), stream j.val = w.2 j)
    (sites : List I) (unique : sites.Nodup) (fuel : ℕ)
    (enough : ∑ i ∈ sites.toFinset, extra (#D) (active accept) (hit accept) i w ≤ fuel) :
    let result := table test stream w.1 sites fuel
    (∀ i ∈ sites, result.1 i = select D accept w i) ∧
      result.2 ≤ ∑ i ∈ sites.toFinset, extra (#D) (active accept) (hit accept) i w := by
  induction sites generalizing fuel with
  | nil => exact ⟨by simp, Nat.zero_le _⟩
  | cons i rest ih =>
    obtain ⟨outside, nodup⟩ := List.nodup_cons.mp unique
    have fresh : i ∉ rest.toFinset := by simpa using outside
    rw [List.toFinset_cons, sum_insert fresh] at enough
    have next := scan_selected D accept member ok success i (test i) (correct i) stream samples
      fuel ((Nat.le_add_right _ _).trans enough)
    have remaining := ih nodup (fuel - (scan (test i) stream 0 fuel).2)
      (by have h := next.2; omega)
    dsimp only
    rw [table, List.toFinset_cons, sum_insert fresh]
    dsimp only
    refine ⟨?_, Nat.add_le_add next.2 remaining.2⟩
    intro j hj
    by_cases eq : j = i
    · rw [eq, Function.update_self, next.1]
      rfl
    · rw [Function.update_of_ne eq]
      exact remaining.1 j ((List.mem_cons.mp hj).resolve_left eq)

end ProtogaLattice.Research.CycloRefresh.Replay
