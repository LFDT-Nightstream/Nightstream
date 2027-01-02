import ProtogaLattice.Spec.Folding.TwoSlot.Schedule

/-! # Two-slot schedule: depth bounds and the refresh of the refresh slot -/

namespace ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice.Protocols.TwoSlot

/-- From the base state, after any number of folds at any cap, the depth of each slot is at most
the cap. -/
theorem all_depths_bounded (cap n : ℕ) : (afterFolds cap n).within cap :=
  Protocols.TwoSlot.all_depths_bounded cap n

/-- If the refresh slot is selected and its depth equals the cap, the next fold is a refresh that
resets the refresh slot to depth zero, keeps the light slot's depth and selects the refresh slot
again. -/
theorem self_refresh (s : Schedule) (cap : ℕ) (selected : s.previous = .refresh)
    (full : s.depths.refresh = cap) :
    s.advance cap = ⟨.refresh, ⟨s.depths.light, 0⟩⟩ :=
  Schedule.self_refresh s cap selected full

end ProtogaLattice.Claims.TwoAccumulator
