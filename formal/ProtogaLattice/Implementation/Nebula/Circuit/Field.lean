import Mathlib.Algebra.Field.ZMod
import ProtogaLattice.Implementation.Nebula.Circuit.Basic
import ProtogaLattice.Implementation.Nebula.Circuit.Framing
import ProtogaLattice.Proofs.Nebula.Memory.SetupCheck
import ProtogaLattice.Proofs.Nebula.Fingerprint.Fingerprint

/-!
# The memory fingerprint bound at v1's field

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Adapted from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Spec/Nebula/FieldFingerprint.lean`
(Apache-2.0; see `NOTICE`), at v1's `F = F_q` (`|F| = q`) with three independent copies, the
challenges in `Fin 3 → F`, in place of SuperNeo's one pair over its `K`.

* `fieldIsDomain`: `F` is a domain, since `q` is prime.
* `field_copiesBadChallenges_frequency`: the first part of the bound on `F`, `ε_test ≤ (m / q)^3`.
-/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory
open Fin.CommRing

/-- `F` is a domain, since `q` is prime. -/
instance fieldIsDomain : IsDomain F := inferInstanceAs (IsDomain (ZMod fieldModulus))

theorem field_card : Fintype.card F = fieldModulus := Fintype.card_fin _

/-- The first part of the fingerprint bound at v1 with three copies over `F`. -/
theorem field_copiesBadChallenges_frequency {p : Geometry} (fits : p.FitsWord fieldModulus)
    {A B : Multiset Tuple} {m : ℕ} (different : A ≠ B) (small : ∀ τ ∈ A + B, τ.Small p)
    (sizeA : Multiset.card A ≤ m) (sizeB : Multiset.card B ≤ m) :
    ((BadChallenges (E := Fin 3 → F) p A B).card : ℝ) / Fintype.card (Fin 3 → F) ≤
      ((m : ℝ) / fieldModulus) ^ 3 := by
  have bound := copiesBadChallenges_frequency (K := F) (copies := 3) fits different small sizeA sizeB
  rwa [field_card] at bound

end ProtogaLattice.Exec.Memory
