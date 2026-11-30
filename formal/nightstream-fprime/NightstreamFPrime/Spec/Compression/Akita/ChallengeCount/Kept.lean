import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.Bridge
import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree128.Count

/-! Akita Table 12 for the two filtered challenge families of the code: `Common.Tail` and
`Common.Kept` with no hypothesis. The count proof of `ChallengeCount/` is from the ProtogaLattice
project. -/

namespace NightstreamFPrime.Spec.Compression.Akita.Common

/-- The counts at the frequency 0 of Akita Theorem H.2 for the families `(31, 11)` of the degree
64 and `(31, 0)` of the degree 128. -/
theorem tail : Tail :=
  tail_iff.mpr ⟨ChallengeCount.Degree64.frequencyZero.trans (by decide),
    ChallengeCount.Degree128.frequencyZero.trans (by decide)⟩

/-- Akita Table 12: `2^128` members or more of each filtered family pass the filter of the code. -/
theorem kept : Kept := kept_of_tail tail

end NightstreamFPrime.Spec.Compression.Akita.Common
