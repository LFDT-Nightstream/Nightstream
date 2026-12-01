import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.ExactCore
import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.Weights

/-! The two exact counts of the degree 64 (Akita Table 12, the family `(31, 11)`): the
assignments with a rounded score of 3940 or more, and those with a rounded score below 1920. The
kernel evaluates the packed histogram of the 64 coefficients. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.ExactCounts

open Histogram ExactCore

/-- The counts of the scores of 3940 or more and of 1920 or more in a packed histogram entry. -/
def tails (packed : ℕ) : ℕ × ℕ :=
  ((packed >>> 516140) % ((1 <<< 131) - 1), (packed >>> 251520) % ((1 <<< 131) - 1))

theorem counts : tails (((pruned 131 31 11 0 weights)[31]!).getD 11 0) =
    (3622323419794202201691218602567944988, 1511594161096133058496066228360431038068) := by
  decide +kernel

def rows : Fin 64 → Weights := coordinates weights weight_count

theorem rows_eq (j : Fin 64) : rows j = weightsAt j := by
  simp [rows, coordinates, weights]
  rfl

attribute [local irreducible] assignments score pruned weights

theorem high :
    ((assignments 64 31 11).filter (fun f => 3940 ≤ score rows f)).card =
      3622323419794202201691218602567944988 :=
  exactTail weights weight_count 3940 _ _ (by decide +kernel) (Prod.mk.inj counts).1

theorem aboveLow :
    ((assignments 64 31 11).filter (fun f => 1920 ≤ score rows f)).card =
      1511594161096133058496066228360431038068 :=
  exactTail weights weight_count 1920 _ _ (by decide +kernel) (Prod.mk.inj counts).2

theorem low :
    ((assignments 64 31 11).filter (fun f => score rows f < 1920)).card =
      1035582852147550908485350857186185612 :=
  complement rows aboveLow

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.ExactCounts
