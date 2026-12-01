import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.OrbitMass
import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.ChargeSum

/-! The charge inequality summed over the family `(31, 11)` of the degree 64. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.OrbitMass

open Histogram OrbitShift OrbitThreshold
open Finset
open scoped Classical

attribute [local irreducible] assignments orbitHits tail spectrum

theorem badRadius_charge :
    55 * ((assignments 64 31 11).filter (fun f => margin < ‖spectrum f‖)).card +
      3 * (128 * (tail s 0).card) ≤ 5 * (128 * (tail t 0).card) :=
  @NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.ChargeSum.sumChargeOfTotals (Fin 64 → Digit) (assignments 64 31 11)
    (fun f => margin < ‖spectrum f‖)
    (fun f => margin.decidableLT ‖spectrum f‖)
    (fun f => (orbitHits s f).card) (fun f => (orbitHits t f).card)
    (128 * (tail s 0).card) (128 * (tail t 0).card)
    (sum_orbitHits s) (sum_orbitHits t) spectrumCharge

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.OrbitMass
