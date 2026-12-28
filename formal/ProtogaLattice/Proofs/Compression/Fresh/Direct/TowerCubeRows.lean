import ProtogaLattice.Proofs.Compression.Fresh.Direct.CubeRows

/-!
# Cube rows over a quadratic extension, in the coordinates of the base field

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 8. A bundled
sum of a hash accumulator is over `K`, and its rows hold a seventh power of a value `D` of `K`.
With a committed cube `Y = D^3` the rows have degree 3. A batch's columns are in `E`, so the
equation `Y = D^3` of `K = E[g]/(g^2 − ρ)` is two rows in the coordinates
`D = d₀ + d₁ g`, `Y = y₀ + y₁ g`:

`y₀ = d₀^3 + 3 ρ d₀ d₁^2` and `y₁ = 3 d₀^2 d₁ + ρ d₁^3`.

* `towerCubeLo`, `towerCubeHi`: **the two rows**, of degree 3.
* `eval_towerCubeLo`, `eval_towerCubeHi`, `towerCubeLo_degree`, `towerCubeHi_degree`.
* `tower_cube_of_rows`: **soundness**: where both rows vanish, `Y = D^3` in `K`.
* `tower_rows_of_cube`: **completeness**: the coordinates of `D^3` make both rows vanish.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open MvPolynomial

variable {E : Type} [Field E] {σ : Type}

/-- **The row of the first coordinate of a cube**: `y₀ − (d₀^3 + 3 ρ d₀ d₁^2)`. -/
noncomputable def towerCubeLo (ρ : E) (d0 d1 y0 : σ) : MvPolynomial σ E :=
  X y0 - (X d0 ^ 3 + C (3 * ρ) * (X d0 * X d1 ^ 2))

/-- **The row of the second coordinate of a cube**: `y₁ − (3 d₀^2 d₁ + ρ d₁^3)`. -/
noncomputable def towerCubeHi (ρ : E) (d0 d1 y1 : σ) : MvPolynomial σ E :=
  X y1 - (C 3 * (X d0 ^ 2 * X d1) + C ρ * X d1 ^ 3)

theorem eval_towerCubeLo (ρ : E) (d0 d1 y0 : σ) (v : σ → E) :
    eval v (towerCubeLo ρ d0 d1 y0) = v y0 - (v d0 ^ 3 + 3 * ρ * (v d0 * v d1 ^ 2)) := by
  unfold towerCubeLo
  simp only [map_sub, map_add, map_mul, map_pow, eval_X, eval_C]

theorem eval_towerCubeHi (ρ : E) (d0 d1 y1 : σ) (v : σ → E) :
    eval v (towerCubeHi ρ d0 d1 y1) = v y1 - (3 * (v d0 ^ 2 * v d1) + ρ * v d1 ^ 3) := by
  unfold towerCubeHi
  simp only [map_sub, map_add, map_mul, map_pow, eval_X, eval_C]

theorem totalDegree_X_pow_le (x : σ) (n : ℕ) :
    (X x ^ n : MvPolynomial σ E).totalDegree ≤ n := by
  refine (totalDegree_pow _ _).trans ?_
  rw [totalDegree_X, mul_one]

theorem towerCubeLo_degree (ρ : E) (d0 d1 y0 : σ) :
    (towerCubeLo ρ d0 d1 y0).totalDegree ≤ 3 := by
  unfold towerCubeLo
  refine (totalDegree_sub _ _).trans (max_le ?_ ((totalDegree_add _ _).trans (max_le ?_ ?_)))
  · rw [totalDegree_X]
    norm_num
  · exact totalDegree_X_pow_le d0 3
  · refine (totalDegree_mul _ _).trans ?_
    rw [totalDegree_C, zero_add]
    refine (totalDegree_mul _ _).trans ?_
    have square := totalDegree_X_pow_le (E := E) d1 2
    rw [totalDegree_X]
    omega

theorem towerCubeHi_degree (ρ : E) (d0 d1 y1 : σ) :
    (towerCubeHi ρ d0 d1 y1).totalDegree ≤ 3 := by
  unfold towerCubeHi
  refine (totalDegree_sub _ _).trans (max_le ?_ ((totalDegree_add _ _).trans (max_le ?_ ?_)))
  · rw [totalDegree_X]
    norm_num
  · refine (totalDegree_mul _ _).trans ?_
    rw [totalDegree_C, zero_add]
    refine (totalDegree_mul _ _).trans ?_
    have square := totalDegree_X_pow_le (E := E) d0 2
    rw [totalDegree_X]
    omega
  · refine (totalDegree_mul _ _).trans ?_
    rw [totalDegree_C, zero_add]
    exact totalDegree_X_pow_le d1 3

section Tower

variable {K : Type} [Field K] [Algebra E K]

/-- **Soundness of the two rows.** Where both vanish, the value `y₀ + y₁ g` of `K` is the cube
of `d₀ + d₁ g`, for `g^2 = ρ`. -/
theorem tower_cube_of_rows (g : K) (ρ : E) (sq : g * g = algebraMap E K ρ) (d0 d1 y0 y1 : E)
    (lo : y0 - (d0 ^ 3 + 3 * ρ * (d0 * d1 ^ 2)) = 0)
    (hi : y1 - (3 * (d0 ^ 2 * d1) + ρ * d1 ^ 3) = 0) :
    algebraMap E K y0 + algebraMap E K y1 * g =
      (algebraMap E K d0 + algebraMap E K d1 * g) ^ 3 := by
  rw [sub_eq_zero.mp lo, sub_eq_zero.mp hi]
  simp only [map_add, map_mul, map_pow, map_ofNat]
  linear_combination
    (-(3 * algebraMap E K d0 * algebraMap E K d1 ^ 2 + algebraMap E K d1 ^ 3 * g)) * sq

/-- **Completeness of the two rows.** On a basis `1, g` of `K` over `E` with `g^2 = ρ`, the
coordinates of the cube of `d₀ + d₁ g` make both rows vanish. -/
theorem tower_rows_of_cube (b : Module.Basis (Fin 2) E K) (one : b 0 = 1) (ρ : E)
    (sq : b 1 * b 1 = algebraMap E K ρ) (d0 d1 : E) :
    b.repr ((algebraMap E K d0 + algebraMap E K d1 * b 1) ^ 3) 0 -
        (d0 ^ 3 + 3 * ρ * (d0 * d1 ^ 2)) = 0 ∧
      b.repr ((algebraMap E K d0 + algebraMap E K d1 * b 1) ^ 3) 1 -
        (3 * (d0 ^ 2 * d1) + ρ * d1 ^ 3) = 0 := by
  have cube : (algebraMap E K d0 + algebraMap E K d1 * b 1) ^ 3 =
      (d0 ^ 3 + 3 * ρ * (d0 * d1 ^ 2)) • b 0 + (3 * (d0 ^ 2 * d1) + ρ * d1 ^ 3) • b 1 := by
    rw [one, Algebra.smul_def, Algebra.smul_def, mul_one]
    simp only [map_add, map_mul, map_pow, map_ofNat]
    linear_combination
      (3 * algebraMap E K d0 * algebraMap E K d1 ^ 2 + algebraMap E K d1 ^ 3 * b 1) * sq
  rw [cube]
  simp

end Tower

end ProtogaLattice.Exec.IVC.DirectFresh
