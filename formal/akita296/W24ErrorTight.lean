import W24Error
import W24ErrorRates

namespace ProtogaLattice.Akita.Fresh24.Moments

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec (fieldModulus)

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {decode : Replay.CodeSlot E → Option (Rq 64)}

/-- The six-tier stage loss, including the setup scan, two-group draw and terminal,
under the W24 uniform code-slot law. -/
theorem towerError_le (terminalDecoder : decode = Replay.CodeSlot.kept64) :
    towerError E decode ≤ 1 / 2 ^ 119 :=
  (towerError_of_counts terminalDecoder (by positivity) (by positivity)
    filtered64 filtered128).trans (by norm_num [fieldModulus])

/-- The full checkpoint loss in `CertifiedCreate.extraction` with bounded retries.
Sampling, binding failures and any time limit are charged separately. -/
theorem checkpointError_le {queries budget : ℕ}
    (terminalDecoder : decode = Replay.CodeSlot.kept64)
    (queries_le : queries ≤ 2 ^ 21) (budget_le : 2 ^ 47 ≤ budget) :
    (queries + 1) * (75 * (32 / (Fintype.card E : ℝ)) + towerError E decode) +
      (queries + 1) * 268 / budget ≤ 1 / 2 ^ 17 :=
  (checkpointError_of_tower (towerError_le terminalDecoder) (by positivity)
    queries_le budget_le).trans (by norm_num [fieldModulus])

#audit_axioms ProtogaLattice.Akita.Fresh24.Moments.towerError_le
#audit_axioms ProtogaLattice.Akita.Fresh24.Moments.checkpointError_le

end ProtogaLattice.Akita.Fresh24.Moments
