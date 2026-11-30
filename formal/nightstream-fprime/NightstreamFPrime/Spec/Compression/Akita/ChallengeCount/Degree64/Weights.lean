import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.RoundedWeights
import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Histogram

/-! The weights of the count of the degree 64 (Akita Table 12, the family `(31, 11)`), made from
the cosine table of the code for the degree 320 at the scale `2^48`. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64

open Histogram Projection

/-- The table `TrigTable.code 320 48` with the literal 1 for its error bound. -/
def table : TrigTable := {TrigTable.code 320 48 with error := 1}

/-- The weights of the coefficient `j`: an upper bound of `56·a·cos(πj/64)` plus `56·|a|`
for each nonzero value `a` of a coefficient. -/
def weightsAt (j : ℕ) : Weights where
  posOne := (upperWeight table 56 (5 * j) 1 + 56).toNat
  negOne := (upperWeight table 56 (5 * j) (-1) + 56).toNat
  posTwo := (upperWeight table 56 (5 * j) 2 + 112).toNat
  negTwo := (upperWeight table 56 (5 * j) (-2) + 112).toNat

def weights : List Weights := (List.range 64).map weightsAt

theorem weight_count : weights.length = 64 := by
  rw [weights, List.length_map, List.length_range]

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64
