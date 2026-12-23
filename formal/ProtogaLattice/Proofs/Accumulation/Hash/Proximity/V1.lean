import ProtogaLattice.Proofs.Accumulation.Hash.AgreementInstance
import ProtogaLattice.Proofs.Transcript.Code.Proximity.Instance

/-!
# Mutual correlated agreement of the accumulation relation's code at v1, proved

`Params.v1ReedSolomonAgreement` (`Proofs.Transcript.Code.Proximity.Instance`) proves the
statement `Params.V1ReedSolomonAgreement`. Here it is carried to the code of the two-field
accumulation relation, with no hypothesis left.

* `Params.v1_mutualCorrelatedAgreement_onCube`: for the pair generator, at error `2^ν / |K|`.
* `Params.v1_mutualCorrelatedAgreement_foldGen`: for the accumulation step's fold of `2^λ` words
  (`foldGen`, the generator of `mlFold`), at error `(2^λ − 1) · 2^ν / |K|`.
-/

namespace ProtogaLattice.Params

open ProtogaLattice.RoK.Code

variable (K : Type*) [Field K] [Fintype K] [Algebra (ZMod v1Modulus) K] {ν k e : ℕ}

/-- At v1, within unique decoding, the code of the two-field accumulation relation has mutual
correlated agreement for the pair generator at error `2^ν / |K|`. -/
theorem v1_mutualCorrelatedAgreement_onCube (hν : ν ≤ 25) (hk0 : 0 < k) (hk : k ≤ 2 ^ ν)
    (he : 2 * e < 2 ^ ν - k + 1) :
    MutualCorrelatedAgreement
      (Set.range ((ReedSolomon.code (ReedSolomon.geomPoints (2 : ZMod v1Modulus) (2 ^ ν))
        (v1_geomPoints_injective_of_le (Nat.pow_le_pow_right (by norm_num) hν)) hk).extend
          K).onCube.encode)
      (pairGen (F := K)) e ((2 : ℚ) ^ ν / Fintype.card K) :=
  (v1ReedSolomonAgreement K ν k).onCube hν hk0 hk he

/-- At v1, within unique decoding, the same code has mutual correlated agreement for the
accumulation step's fold of `2^λ` words at error `(2^λ − 1) · 2^ν / |K|`. -/
theorem v1_mutualCorrelatedAgreement_foldGen (hν : ν ≤ 25) (hk0 : 0 < k) (hk : k ≤ 2 ^ ν)
    (he : 2 * e < 2 ^ ν - k + 1) (lam : ℕ) :
    MutualCorrelatedAgreement
      (Set.range ((ReedSolomon.code (ReedSolomon.geomPoints (2 : ZMod v1Modulus) (2 ^ ν))
        (v1_geomPoints_injective_of_le (Nat.pow_le_pow_right (by norm_num) hν)) hk).extend
          K).onCube.encode)
      (foldGen (K := K) (lam := lam)) e ((2 ^ lam - 1) * ((2 : ℚ) ^ ν / Fintype.card K)) :=
  (v1ReedSolomonAgreement K ν k).onCube_foldGen hν hk0 hk he lam

end ProtogaLattice.Params
