import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.RoundedWeights
import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Histogram

/-! The weights of the count of the degree 128 (Akita Table 12, the family `(31, 0)`), made from
the cosine table of the code for the degree 640 at the scale `2^48`. The phase `c` is the angle
`c·π/640`. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree128

open Histogram Projection

/-- The table `TrigTable.code 640 48` with the literal 1 for its error bound. -/
def table : TrigTable := {TrigTable.code 640 48 with error := 1}

/-- The table index of the angle `πj/128 − c·π/640`. -/
def phaseIndex (c j : ℕ) : ℕ := ((5 * (j : ℤ) - c) % 1280).toNat

/-- The weights of the coefficient `j` for the phase `c`: an upper bound of
`48·a·cos(πj/128 − c·π/640)` plus `48·|a|` for each nonzero value `a` of a coefficient. -/
def weightsAt (c j : ℕ) : Weights where
  posOne := (upperWeight table 48 (phaseIndex c j) 1 + 48).toNat
  negOne := (upperWeight table 48 (phaseIndex c j) (-1) + 48).toNat
  posTwo := (upperWeight table 48 (phaseIndex c j) 2 + 96).toNat
  negTwo := (upperWeight table 48 (phaseIndex c j) (-2) + 96).toNat

def weights (c : ℕ) : List Weights := ((List.range 128).map (weightsAt c)).reverse

theorem weight_count (c : ℕ) : (weights c).length = 128 := by
  rw [weights, List.length_reverse, List.length_map, List.length_range]

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree128
