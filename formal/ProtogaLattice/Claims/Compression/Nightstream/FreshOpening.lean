import K30FreshRead
import K30FreshProfile

/-! # DR-045. Short openings at a reached recursive fold -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Claims.Nightstream

open Exec Math Akita.K30 Akita.K30.Fresh Akita.K30.Fresh.Arithmetic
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
  refine ⟨Lane.read D b, ?_⟩
  intro Tape _ _ c k p q count budget curve challenge point interpolation image
  have h := Lane.bound D b c k p count budget curve challenge point interpolation image
  have le := Lane.read_le D b c k p
  exact ⟨le.trans h.1, le.trans_lt h.2⟩

/-- DR-045. Even a producer that supplies no terminal proof or predecessor
witness must pass the local receipt check and the final accumulator equality.
The extractor sees the query addresses and the proposed image and receipt. -/
theorem fresh_gate {Root Proof Link K Tape : Type} {m : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] [Fintype K] [Fintype Tape] [Nonempty Tape]
    (D : Setup Root Proof Link K m) (C : Seed → Local.Pcs Root Proof Link)
    (A : Seed → Key) (c : Fin 4) (p : Seed → Tape → Local.Algorithm D)
    {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q) (budget : q + 16 ≤ 2 ^ 40)
    (curve : probability (Local.curveConflict D p) ≤ 1 / 2 ^ 23)
    (challenge : probability (Local.curveAgreement D p) ≤ 1 / 2 ^ 23)
    (point : Local.risk D C A c p (Local.doubleAnswer D) ≤ 1 / 2 ^ 23)
    (interpolation : Local.risk D C A c p (Local.rebind D) ≤ 1 / 2 ^ 23)
    (image : Local.risk D C A c p (Local.linear D) ≤ 1 / 2 ^ 23) :
    probability (Local.fails D C A c p (Local.read D C A c)) ≤ 41 / 2 ^ 26 ∧
    probability (Local.fails D C A c p (Local.read D C A c)) < 1 / 2 ^ 20 := by
  have h := Local.bound D C A c p count budget curve challenge point interpolation image
  have le := Local.read_le D C A c p
  exact ⟨le.trans h.1, le.trans_lt h.2⟩

/-- DR-045. For a fixed short vector, the same reader recovers that exact vector
from an honest local run for every mask and every accepted prior state outside
a set of ticket tables of mass at most 5 / 2²⁸. No report bounds are needed. -/
theorem fresh_honest {Root Proof Link K : Type} {m : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link]
    (D : Setup Root Proof Link K m) (P : Local.Pcs Root Proof Link) (id : Scope)
    (A : Key) (v : Unmix.Vector) (small : m ≤ 3 * 2 ^ 16)
    (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1) :
    chance (fun h => ¬ Local.roundTrip D P id A v h) ≤ 5 / 2 ^ 28 :=
  Local.round_trip D P id A v small short

end ProtogaLattice.Claims.Nightstream
