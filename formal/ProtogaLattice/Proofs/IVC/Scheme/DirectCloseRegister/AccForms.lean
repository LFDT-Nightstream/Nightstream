import ProtogaLattice.Foundations.Field.Fq4.Tower
import ProtogaLattice.Proofs.Compression.Lib.Cube

/-!
# Linear forms over `F_{q^4}` on a packed table of cells of `ℤ_q`

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12. An element
of `K = F_{q^4}` lies in four cells of the packed table, on the basis `1, u, v, u v`. A
`K`-linear form in such elements, taken through an `E`-linear map `ψ : K → E` with
`E = F_{q^2}`, is an `E`-linear form in the cells. The register of a run with a hash accumulator
states the joint claim on the two tables and the end of the bundled sum in such forms.

* `cellK`, `cellK_coords`: the element of `K` in four cells.
* `formWeight`: the weight of each cell in `ψ` of a `K`-linear form.
* `cubeSum_formWeight`: **the table against the weights is `ψ` of the form's value.**
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset ProtogaLattice.Exec ProtogaLattice.Compression.Lib

variable {q r : ℕ} [NeZero q]

/-- **The element of `F_{q^4}` in the four cells `addr`**, on the basis `1, u, v, u v`. -/
noncomputable def cellK (W : ℕ → ZMod q) (addr : Fin 4 → ℕ) : Fq4 q r :=
  ∑ b, W (addr b) • (Fq4.basis b : Fq4 q r)

/-- Four cells that hold the coordinates of `y` hold `y`. -/
theorem cellK_coords (W : ℕ → ZMod q) (addr : Fin 4 → ℕ) (y : Fq4 q r)
    (cells : ∀ b, W (addr b) = toZ (y.coord b)) : cellK W addr = y := by
  unfold cellK
  conv_rhs => rw [← Fq4.basis.sum_repr y]
  exact sum_congr rfl fun b _ => by rw [cells b, Fq4.basis_repr]

variable {J : Type} [Fintype J]

/-- **The weight of the cell `x`** in `ψ` of the form `∑_j cellK (addr j) · coef j`. -/
noncomputable def formWeight (ψ : Fq4 q r →ₗ[Fq2 q r] Fq2 q r) (addr : J → Fin 4 → ℕ)
    (coef : J → Fq4 q r) (x : ℕ) : Fq2 q r :=
  ∑ j, ∑ b, if addr j b = x then ψ ((Fq4.basis b : Fq4 q r) * coef j) else 0

/-- **The table against the weights is `ψ` of the form's value**, for cells inside the table. -/
theorem cubeSum_formWeight (ψ : Fq4 q r →ₗ[Fq2 q r] Fq2 q r) (addr : J → Fin 4 → ℕ)
    (coef : J → Fq4 q r) (w : ℕ) (W : ℕ → ZMod q) (inside : ∀ j b, addr j b < 2 ^ w) :
    cubeSum w (fun x => algebraMap (ZMod q) (Fq2 q r) (W x) * formWeight ψ addr coef x) =
      ψ (∑ j, cellK W (addr j) * coef j) := by
  rw [cubeSum_eq_sum_range]
  unfold formWeight cellK
  simp only [mul_sum, sum_mul, map_sum]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => ?_
  rw [sum_comm]
  refine sum_congr rfl fun b _ => ?_
  rw [sum_eq_single (addr j b) (fun x _ differs => by rw [ite_eq_right (Ne.symm differs), mul_zero])
    (fun outside => absurd (mem_range.mpr (inside j b)) outside), ite_eq_left rfl, smul_mul_assoc,
    ← IsScalarTower.algebraMap_smul (Fq2 q r) (W (addr j b)), map_smul, smul_eq_mul]

end ProtogaLattice.Exec.IVC.DirectFresh
