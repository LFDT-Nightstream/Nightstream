import NightstreamFPrime.Spec.Compression.Akita.Replay.RunStop

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita

open NightstreamFPrime.Spec.Compression.Akita.Replay

private def endsFrom (rev : List (Op × ℕ)) : List (Op × ℕ) → Bool
  | [] => true
  | x :: xs => endFits rev.reverse x.1 && endsFrom (x :: rev) xs

private theorem endsFrom_spec (xs : List (Op × ℕ)) (rev : List (Op × ℕ)) :
    endsFrom rev xs = true ↔ ∀ (j : ℕ) (hj : j < xs.length),
      endFits (rev.reverse ++ xs.take j) xs[j].1 = true := by
  induction xs generalizing rev with
  | nil => simp [endsFrom]
  | cons x xs ih =>
    rw [endsFrom, Bool.and_eq_true, ih]
    constructor
    · rintro ⟨first, rest⟩ (_ | j) hj
      · simpa using first
      · simpa [List.append_assoc] using rest j (by simpa using hj)
    · intro all
      constructor
      · have first := all 0 (by simp)
        change endFits (rev.reverse ++ []) x.1 = true at first
        simpa using first
      · intro j hj
        have rest := all (j + 1) (Nat.succ_lt_succ hj)
        change endFits (rev.reverse ++ x :: xs.take j) xs[j].1 = true at rest
        simpa [List.append_assoc] using rest

/-- Checks the end markers specified by `Replay.endsFit` in SuperNeo #296,
`Replay/RunStop.lean` at `68b0b0d` (Apache-2.0). -/
theorem endsFit_of_stream (xs : List (Op × ℕ)) (ok : endsFrom [] xs = true) :
    endsFit xs = true := by
  refine List.all_eq_true.mpr fun j inside => ?_
  have bound := List.mem_range.mp inside
  simpa [List.getElem?_eq_getElem bound] using (endsFrom_spec xs []).mp ok j bound

theorem allRangeHalves (p : ℕ → Bool) (start size : ℕ)
    (lower : (List.range' start (size / 2)).all p = true)
    (upper : (List.range' (start + size / 2) (size - size / 2)).all p = true) :
    (List.range' start size).all p = true := by
  have joined : (List.range' start (size / 2) ++
      List.range' (start + size / 2) (size - size / 2)).all p = true := by
    rw [List.all_append, lower, upper]
    rfl
  rwa [List.range'_append_1, Nat.add_sub_of_le (Nat.div_le_self _ _)] at joined

theorem allRangeFromZero (p : ℕ → Bool) (n : ℕ) (h : (List.range' 0 n).all p = true) :
    (List.range n).all p = true := by rwa [List.range_eq_range']

macro "checkAkitaStageRanges" : tactic => `(tactic| (
  apply allRangeFromZero
  iterate 4 (all_goals apply allRangeHalves)
  all_goals decide +kernel))

end ProtogaLattice.Akita
