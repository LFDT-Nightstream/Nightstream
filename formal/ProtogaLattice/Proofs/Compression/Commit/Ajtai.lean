import ProtogaLattice.Proofs.Security.ModuleSIS.Uniform.Bound
import ProtogaLattice.Proofs.Security.ModuleSIS.Coefficients

/-!
# The commitment of the committed game as a function, and binding with the norm bound

Decision record: `paper/decisions/DR-047-opening-argument-assumption.md`.

The commit map of a `CommitProtocol` at v1 is the Ajtai map of a rank-17 key over the v1 ring
`F_q[X]/(X^64 + 1)`: `Ajtai.commit A v = A v`. An opening is a preimage whose coefficients are
at most a bound in absolute value, and a solution is a nonzero kernel vector within a bound
(`Relations.IsMSISSolution`). A kernel vector with no bound is found by linear algebra and is
no solution of Module-SIS, so the bound is part of the predicate.

* `Ajtai.commit`, `Ajtai.Opens`, `Ajtai.Solves`: the map, an opening within a bound, and a
  solution within a bound.
* `Ajtai.solves_of_two_openings`: **two different openings of one commitment within `B` give
  a solution within `2B`**, at every width.
* `Ajtai.coefficients`, `Ajtai.lift`, `Ajtai.solution_of_solves`,
  `Ajtai.solution_of_two_openings`: **at width `2^19` and `2B ≤ 2^24` the difference is a
  solution of the Module-SIS experiment** `Params.ModuleSISGame.solution` for the key's
  coefficients.
* `Ajtai.solution_of_two_openings_narrow`: the same for a commitment under the first `n`
  columns of a key of width `2^19`.

Where the experiment's shape does not fit. `Params.ModuleSISGame.Input` has rank 17, width
`2^19` and the bound `2^73` on the sum of the squared coefficients. A key wider than `2^19`,
a rank other than 17, a ring other than the v1 ring, or openings with `2B > 2^24` give a
solution in the sense of `Ajtai.Solves` and no solution of that experiment. The matrices
inside the opening argument are such instances, and no theorem here states their hardness.
-/

namespace ProtogaLattice.Compression.Ajtai

open scoped BigOperators
open ProtogaLattice.Math ProtogaLattice.Relations Matrix
open ProtogaLattice.Exec.IVC.UniformKernelBound (Key Vector)
open ProtogaLattice.Exec.IVC.FixedSetupKernel (Q R)
open ProtogaLattice.Exec.IVC.AdaptiveFoldGame

variable {n : ℕ}

/-- **The Ajtai map** of a rank-17 key over the v1 ring. -/
noncomputable def commit (A : Key n) (v : Vector n) : Fin 17 → R :=
  A *ᵥ v

/-- **An opening within `B`**: `v` commits to `c` and every coefficient of `v` is at most `B`
in absolute value. -/
def Opens (B : ℕ) (A : Key n) (c : Fin 17 → R) (v : Vector n) : Prop :=
  commit A v = c ∧ (negaNorm Q 64).vecNorm v ≤ B

/-- **A solution within `β`** for the key: a nonzero kernel vector whose every coefficient is
at most `β` in absolute value. -/
def Solves (β : ℕ) (A : Key n) (v : Vector n) : Prop :=
  IsMSISSolution (negaNorm Q 64) A β v

theorem Solves.mono {β β' : ℕ} {A : Key n} {v : Vector n} (solves : Solves β A v)
    (le : β ≤ β') : Solves β' A v :=
  ⟨solves.1, solves.2.1, solves.2.2.trans le⟩

/-- **Two different openings of one commitment within `B` give a solution within `2B`.** -/
theorem solves_of_two_openings {B : ℕ} {A : Key n} {c : Fin 17 → R} {v w : Vector n}
    (hv : Opens B A c v) (hw : Opens B A c w) (ne : v ≠ w) : Solves (2 * B) A (v - w) :=
  binding_collision hv.1 hw.1 hv.2 hw.2 ne

/-- The key in the coefficient form of the Module-SIS experiment. -/
noncomputable def coefficients (A : Key (2 ^ 19)) : Params.ModuleSISGame.Input :=
  fun i k => Nega.cf (ZMod Q) 64 (A k i)

/-- The centred integer coefficients of a vector. -/
noncomputable def lift (v : Vector (2 ^ 19)) : Params.ModuleSISGame.Witness :=
  fun i j => (Nega.cf (ZMod Q) 64 (v i) j).valMinAbs

theorem polynomial_cf (x : R) :
    Params.ModuleSISGame.polynomial (Nega.cf (ZMod Q) 64 x) = x :=
  ModuleSISCoefficients.reconstruct x

theorem polynomial_lift (v : Vector (2 ^ 19)) (i : Fin (2 ^ 19)) :
    Params.ModuleSISGame.polynomial (fun j => (lift v i j : ZMod Q)) = v i := by
  simp only [lift, ZMod.coe_valMinAbs, polynomial_cf]

theorem sum_sq_lift_le {v : Vector (2 ^ 19)} (short : (negaNorm Q 64).vecNorm v ≤ 2 ^ 24) :
    (∑ i, ∑ j, lift v i j ^ 2 : ℤ) ≤ 2 ^ 73 := by
  have point (i : Fin (2 ^ 19)) (j : Fin 64) : (lift v i j).natAbs ≤ 2 ^ 24 :=
    (cabs_le_negaInfNorm (v i) j).trans ((negaNorm Q 64).vecNorm_le_iff.mp short i)
  have nat : ∑ i, ∑ j, (lift v i j).natAbs ^ 2 ≤ 2 ^ 73 :=
    calc ∑ i, ∑ j, (lift v i j).natAbs ^ 2
        ≤ ∑ _i : Fin (2 ^ 19), ∑ _j : Fin 64, (2 ^ 24) ^ 2 :=
          Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ =>
            Nat.pow_le_pow_left (point i j) 2
      _ = 2 ^ 73 := by simp
  have cast : ((∑ i, ∑ j, (lift v i j).natAbs ^ 2 : ℕ) : ℤ) ≤ 2 ^ 73 := by exact_mod_cast nat
  simpa only [Nat.cast_sum, Nat.cast_pow, Int.natCast_natAbs, sq_abs] using cast

/-- **A solution within `2^24` at width `2^19` is a solution of the Module-SIS experiment**
for the key's coefficients: its centred coefficients are not all zero, are in the kernel, and
have squared sum at most `2^73`. -/
theorem solution_of_solves {A : Key (2 ^ 19)} {v : Vector (2 ^ 19)}
    (solves : Solves (2 ^ 24) A v) :
    Params.ModuleSISGame.solution (coefficients A) (lift v) := by
  obtain ⟨nz, ker, short⟩ := solves
  refine ⟨fun zero => nz (funext fun i => ?_), fun k => ?_, Real.sqrt_le_sqrt ?_⟩
  · rw [← polynomial_lift v i, zero]
    exact map_zero _
  · simp only [polynomial_lift, coefficients, polynomial_cf]
    calc ∑ i, v i * A k i = ∑ i, A k i * v i := Finset.sum_congr rfl fun i _ => mul_comm _ _
      _ = 0 := congrFun ker k
  · exact_mod_cast sum_sq_lift_le short

/-- **Two different openings of one commitment within `B`, at width `2^19` and
`2B ≤ 2^24`, give a solution of the Module-SIS experiment** for the key's coefficients. -/
theorem solution_of_two_openings {B : ℕ} (fits : 2 * B ≤ 2 ^ 24) {A : Key (2 ^ 19)}
    {c : Fin 17 → R} {v w : Vector (2 ^ 19)} (hv : Opens B A c v) (hw : Opens B A c w)
    (ne : v ≠ w) : Params.ModuleSISGame.solution (coefficients A) (lift (v - w)) :=
  solution_of_solves ((solves_of_two_openings hv hw ne).mono fits)

/-- **The same under the first `n` columns of a key of width `2^19`**: the difference of the
two openings, padded with zeros, is a solution of the experiment for the whole key. -/
theorem solution_of_two_openings_narrow {B : ℕ} (fits : 2 * B ≤ 2 ^ 24) (h : n ≤ 2 ^ 19)
    {A : Key (2 ^ 19)} {c : Fin 17 → R} {v w : Vector n}
    (hv : Opens B (A.submatrix id (Fin.castLE h)) c v)
    (hw : Opens B (A.submatrix id (Fin.castLE h)) c w) (ne : v ≠ w) :
    Params.ModuleSISGame.solution (coefficients A) (lift (padZero (v - w))) :=
  solution_of_solves
    (isMSISSolution_padZero _ h ((solves_of_two_openings hv hw ne).mono fits))

/-- The bound of every node of v1's chain of folds is within the experiment's. -/
theorem chainMSIS_le : Params.v1.chainMSIS ≤ 2 ^ 24 := by decide

end ProtogaLattice.Compression.Ajtai
