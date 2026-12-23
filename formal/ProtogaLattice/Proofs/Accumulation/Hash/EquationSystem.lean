import ProtogaLattice.Spec.Accumulation.Hash.EquationSystem

/-!
# Polynomial equation systems: the bundled form

Paper: ePrint 2025/753, Definitions 5.2 and 5.5.

* `rowVal_algebraMap`, `sat_algebraMap_iff`: a public input and witness over `F` satisfy the system
  over the challenge field `K` exactly when they satisfy it over `F`.
* `bundle_cube`, `sat_iff_bundle`: `P̂` at a point of the cube is one equation, so the system holds
  exactly when `P̂(τ, z) = 0` at every `τ`. `bundle_algebraMap_of_sat` is the direction that the
  reduction of Construction 5.10 uses.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open MvPolynomial Finset ProtogaLattice.RoK

namespace EquationSystem

variable {F K : Type*} [Field F] [Field K] [Algebra F K] {m κ k : ℕ}

theorem rowVal_algebraMap (S : EquationSystem F m κ k) (x : Fin κ → F) (w : Fin k → F)
    (i : Fin m → Bool) :
    S.rowVal (fun j => algebraMap F K (x j)) (fun j => algebraMap F K (w j)) i =
      algebraMap F K (S.rowVal x w i) := by
  have h : Sum.elim (fun j => algebraMap F K (x j)) (fun j => algebraMap F K (w j)) =
      fun a => Algebra.ofId F K (Sum.elim x w a) := by
    funext a
    cases a <;> rfl
  rw [rowVal, rowVal, h, ← comp_aeval_apply]
  rfl

/-- A public input and witness over `F` satisfy the system over `K` exactly when they satisfy it
over `F`. -/
theorem sat_algebraMap_iff (S : EquationSystem F m κ k) (x : Fin κ → F) (w : Fin k → F) :
    S.Sat (fun j => algebraMap F K (x j)) (fun j => algebraMap F K (w j)) ↔ S.Sat x w := by
  refine forall_congr' fun i => ?_
  rw [rowVal_algebraMap, map_eq_zero]

/-- `P̂` at a point of the cube is that point's equation. -/
theorem bundle_cube (S : EquationSystem F m κ k) (i : Fin m → Bool) (x : Fin κ → K)
    (w : Fin k → K) : S.bundle (cube i) x w = S.rowVal x w i := by
  simp only [bundle, eqVal_cube_cube, ite_mul, one_mul, zero_mul, sum_ite_eq, mem_univ, ite_true]

/-- The system holds exactly when `P̂(τ, z) = 0` at every `τ`. -/
theorem sat_iff_bundle (S : EquationSystem F m κ k) (x : Fin κ → K) (w : Fin k → K) :
    S.Sat x w ↔ ∀ τ, S.bundle τ x w = 0 := by
  constructor
  · intro h τ
    exact sum_eq_zero fun i _ => by rw [h i, mul_zero]
  · intro h i
    rw [← bundle_cube, h]

/-- A satisfying pair over `F` has `P̂(τ, z) = 0` over `K` at every `τ`. -/
theorem bundle_algebraMap_of_sat (S : EquationSystem F m κ k) {x : Fin κ → F} {w : Fin k → F}
    (h : S.Sat x w) (τ : Fin m → K) :
    S.bundle τ (fun j => algebraMap F K (x j)) (fun j => algebraMap F K (w j)) = 0 :=
  (S.sat_iff_bundle _ _).mp ((S.sat_algebraMap_iff x w).mpr h) τ

end EquationSystem

end ProtogaLattice.Protocols.HashAccumulation
