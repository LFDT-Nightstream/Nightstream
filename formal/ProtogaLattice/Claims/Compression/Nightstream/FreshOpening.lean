import K30FreshObserved
import K30FreshProfile

/-! # DR-045. Short openings at a reached recursive fold -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Claims.Nightstream

open Exec Akita.K30 Akita.K30.Fresh Akita.K30.Fresh.Arithmetic
open Akita.K30.Fresh.Arithmetic.Lane
attribute [local instance] Circuit.fact_nonSquare_v1 cubeOrder pointSpace

/-- DR-045. One opening program per lane serves all continuation choices and both
positions. It takes the seed, observed addresses and reached claim. The probability
includes rejections. The experiment has a ticket oracle and a masked polynomial
oracle, and the five report bounds are hypotheses on the selected producer. -/
theorem fresh_opening {Root Proof Link K : Type} {m : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] [Fintype K] {r : Change.Programs}
    (D : Setup Root Proof Link K m) (b : ChangeLane.Model r Root Proof Link (D.acc 0)) :
    ∃ extract : ∀ c, Opener D b c,
      ∀ {Tape : Type} [Fintype Tape] [Nonempty Tape] (c : Fin 4) (k : Fin 2)
        (p : Source D b c Tape) {q : ℕ},
        (∀ s ω, (p s ω).Bounded q) → q + 16 ≤ 2 ^ 40 →
        probability (curveConflict D b c k p) ≤ 1 / 2 ^ 23 →
        probability (agreement D b c k p) ≤ 1 / 2 ^ 23 →
        probability (doubleAnswer D b c k p) ≤ 1 / 2 ^ 23 →
        probability (rebind D b c k p) ≤ 1 / 2 ^ 23 →
        probability (linear D b c k p) ≤ 1 / 2 ^ 23 →
        probability (miss D b c k p (extract c)) ≤ 41 / 2 ^ 26 ∧
        probability (miss D b c k p (extract c)) < 1 / 2 ^ 20 := by
  refine ⟨fun c => Lane.opener D b c, ?_⟩
  intro Tape _ _ c k p q count budget curve challenge point interpolation image
  rw [observed D b c k p]
  exact bound D b c k p count budget curve challenge point interpolation image

end ProtogaLattice.Claims.Nightstream
