import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-! The bound of the count at the frequency 0 of the degree 64 from the two exact counts. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.ChargeCap

theorem cap (radial high low : ℕ)
    (budget : 55 * radial + 3 * (128 * low) ≤ 5 * (128 * high))
    (smallHigh : high ≤ 3622323419794202201691218602567944988)
    (largeLow : 1035582852147550908485350857186185612 ≤ low) :
    radial ≤ 34920421335338724731345548663345263951 := by
  apply Nat.le_of_not_gt
  intro larger
  have minRadius : 34920421335338724731345548663345263951 + 1 ≤ radial :=
    Nat.succ_le_of_lt larger
  have lower := Nat.add_le_add (Nat.mul_le_mul_left 55 minRadius)
    (Nat.mul_le_mul_left 3 (Nat.mul_le_mul_left 128 largeLow))
  have upper := Nat.mul_le_mul_left 5 (Nat.mul_le_mul_left 128 smallHigh)
  have gap : 5 * (128 * 3622323419794202201691218602567944988) <
      55 * (34920421335338724731345548663345263951 + 1) +
        3 * (128 * 1035582852147550908485350857186185612) := by
    decide +kernel
  exact (not_le_of_gt gap) (lower.trans (budget.trans upper))

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.ChargeCap
