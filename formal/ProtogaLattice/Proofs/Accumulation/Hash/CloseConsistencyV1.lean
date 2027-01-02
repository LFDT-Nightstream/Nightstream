import ProtogaLattice.Proofs.Accumulation.Hash.CloseConsistency
import ProtogaLattice.Proofs.Compression.Game.CoordinateClaim
import ProtogaLattice.Proofs.Transcript.Code.ReedSolomon

/-!
# The check on the two tables at v1

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 2.

At v1 the accumulator's field is `K = Fq4 q 2`, the challenges are in `E = Fq2 q 2`, and the code
is the extension to `K` of the Reed-Solomon code over `F_q` on the points `2^i`, of length
`2^ν ≤ 2^25` and dimension `2^κ`.

* `v1Code`: that code on the cube.
* `evaluatesOn_v1`: it evaluates on the points `2^i`.
* `jointAccepts_v1_complete`: a true claim on the two tables is accepted at every challenge.
* `jointAccepting_v1_density_le`: a false claim is accepted on a fraction of at most
  `(κ + t + 1) / q^2` of the challenges `(ρ, γ)` of `E^κ × E`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open ProtogaLattice.Exec ProtogaLattice.Params ProtogaLattice.RoK.Code

local notation "Q" => Params.v1Modulus

attribute [local instance] fact_towerNonSquare_v1

local instance factNonSquareV1 : Fact (NonSquare Q 2) :=
  ⟨nonSquare_v1⟩

variable {κ ν t : ℕ}

/-- The accumulator's code at v1: the extension to `Fq4 q 2` of the Reed-Solomon code over `F_q`
on the points `2^i`. -/
noncomputable def v1Code (hν : ν ≤ 25) (hk : 2 ^ κ ≤ 2 ^ ν) : LinearCode (Fq4 Q 2) (2 ^ κ) ν :=
  ((ReedSolomon.code (ReedSolomon.geomPoints (2 : ZMod Q) (2 ^ ν))
    (v1_geomPoints_injective_of_le (Nat.pow_le_pow_right (by norm_num) hν)) hk).extend
      (Fq4 Q 2)).onCube

theorem evaluatesOn_v1 (hν : ν ≤ 25) (hk : 2 ^ κ ≤ 2 ^ ν) :
    EvaluatesOn (algebraMap (ZMod Q) (Fq4 Q 2) 2) (v1Code hν hk) :=
  evaluatesOn_extend 2 hk _

variable {w c : Fin (2 ^ κ) → Fq4 Q 2} {α : Fin ν → Fq4 Q 2} {μ : Fq4 Q 2}
  {pos : Fin t → Fin ν → Bool} {s : Fin t → Fq4 Q 2}

/-- **Completeness at v1.** -/
theorem jointAccepts_v1_complete (hν : ν ≤ 25) (hk : 2 ^ κ ≤ 2 ^ ν)
    (h : JointClaim (algebraMap (ZMod Q) (Fq4 Q 2) 2) (v1Code hν hk) w c α μ pos s)
    (ρ : Fin κ → Fq2 Q 2) (γ : Fq2 Q 2) :
    jointAccepts (algebraMap (ZMod Q) (Fq4 Q 2) 2) w c α μ pos s ρ γ :=
  jointAccepts_of_claim (evaluatesOn_v1 hν hk) h ρ γ

/-- **Soundness at v1**: a false claim on the two tables is accepted on a fraction of at most
`(κ + t + 1) / q^2` of the challenges. -/
theorem jointAccepting_v1_density_le (hν : ν ≤ 25) (hk : 2 ^ κ ≤ 2 ^ ν)
    (h : ¬ JointClaim (algebraMap (ZMod Q) (Fq4 Q 2) 2) (v1Code hν hk) w c α μ pos s) :
    ((jointAccepting (E := Fq2 Q 2) (algebraMap (ZMod Q) (Fq4 Q 2) 2) w c α μ pos s).card : ℚ) /
        ((Q : ℚ) ^ 2) ^ (κ + 1) ≤ ((κ + t + 1 : ℕ) : ℚ) / (Q : ℚ) ^ 2 := by
  have hd := jointAccepting_density_le (E := Fq2 Q 2) (evaluatesOn_v1 hν hk) h
  rwa [Fq2.card, Nat.cast_pow] at hd

/-- With `κ = 21` and `t = 140` the fraction is below `2^(−120)`. -/
theorem joint_v1_density_lt :
    ((21 + 140 + 1 : ℕ) : ℚ) / (Q : ℚ) ^ 2 < 1 / 2 ^ 120 := by
  have hQ : (Q : ℚ) = 2 ^ 64 - 59 := by
    norm_num [Params.v1Modulus]
  rw [hQ]
  norm_num

end ProtogaLattice.Protocols.HashAccumulation
