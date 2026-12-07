import ProtogaLattice.Foundations.Norms.BasisNorm
import PGLToMathlib.Data.Int.Digits

/-!
# Signed and balanced digits in a ring with a coefficient basis

Decision record: `paper/decisions/DR-004-boot-composition.md`, items 1 and 5. Paper: Section 5.3
(line 607) and Theorem 3 (line 719) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

`Math.Digits` splits an integer into signed or balanced digits. Here every centred coordinate of
`x ∈ R` in a basis `b` over `ℤ_q` is split, and the digits are put back together coordinate by
coordinate (`exists_digits_basis`):

* `exists_signedDigits_basis`: if `‖x‖_∞ ≤ γ` and `γ + 1 ≤ B^k`, then `x = ∑_{j<k} B^j x_j` with
  every `‖x_j‖_∞ ≤ B − 1`, PGL-Boot's decomposition (ERR-PGL-011);
* `exists_balancedDigits_basis`: if `‖x‖_∞ ≤ γ ≤ B_d ∑_{i<s} B_s^i` and `0 < B_s ≤ 2B_d + 1`, then
  `x = ∑_{i<s} B_s^i x_i` with every `‖x_i‖_∞ ≤ B_d`, DR-004's sub-digits;
* the `vec` forms split a witness vector entry by entry, as `Protocols.boot_complete` and DR-004's
  repaired schedule assume.
-/

namespace ProtogaLattice.Math

open Finset

variable {q n : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R]
  {b : Module.Basis (Fin n) (ZMod q) R}

theorem repr_natCast_pow_mul (B j : ℕ) (y : R) (i : Fin n) :
    b.repr ((B : R) ^ j * y) i = (B : ZMod q) ^ j * b.repr y i := by
  rw [show (B : R) ^ j * y = ((B : ZMod q) ^ j) • y by rw [Algebra.smul_def, map_pow, map_natCast],
    map_smul, Finsupp.smul_apply, smul_eq_mul]

variable (b) in
/-- The element with integer coordinates `c` in the basis `b`. -/
noncomputable def ofIntCoords (c : Fin n → ℤ) : R :=
  b.equivFun.symm fun i => (c i : ZMod q)

theorem repr_ofIntCoords (c : Fin n → ℤ) (i : Fin n) :
    b.repr (ofIntCoords b c) i = (c i : ZMod q) := by
  rw [← b.equivFun_apply, ofIntCoords, LinearEquiv.apply_symm_apply]

variable [NeZero q]

theorem basisInfNorm_ofIntCoords_le {c : Fin n → ℤ} {B : ℕ} (h : ∀ i, (c i).natAbs ≤ B) :
    basisInfNorm b (ofIntCoords b c) ≤ B :=
  basisInfNorm_le_iff.mpr fun i => by
    rw [repr_ofIntCoords]
    exact (cabs_intCast_le _).trans (h i)

/-- Digits of every centred coordinate give digits of `x`: if each `x_i` is
`∑_{j<k} B^j d_{ij}` with `|d_{ij}| ≤ D`, then `x = ∑_{j<k} B^j x_j` with every `‖x_j‖_∞ ≤ D`. -/
theorem exists_digits_basis {x : R} {B D k : ℕ}
    (h : ∀ i, ∃ d : Fin k → ℤ, (∀ j, (d j).natAbs ≤ D) ∧
      (b.repr x i).valMinAbs = ∑ j : Fin k, (B : ℤ) ^ (j : ℕ) * d j) :
    ∃ xs : Fin k → R,
      x = ∑ j : Fin k, (B : R) ^ (j : ℕ) * xs j ∧ ∀ j, basisInfNorm b (xs j) ≤ D := by
  choose d hd hsum using h
  refine ⟨fun j => ofIntCoords b fun i => d i j, ?_, fun j =>
    basisInfNorm_ofIntCoords_le fun i => hd i j⟩
  apply b.equivFun.injective
  funext i
  rw [map_sum, Finset.sum_apply]
  simp only [Module.Basis.equivFun_apply, repr_natCast_pow_mul, repr_ofIntCoords]
  rw [← ZMod.coe_valMinAbs (b.repr x i), hsum i]
  push_cast
  rfl

/-- Signed digits: if `‖x‖_∞ ≤ γ` and `B^k ≥ γ + 1`, then `x = ∑_{j<k} B^j x_j` with every
`‖x_j‖_∞ ≤ B − 1`. -/
theorem exists_signedDigits_basis {x : R} {γ B k : ℕ} (hx : basisInfNorm b x ≤ γ)
    (hB : γ + 1 ≤ B ^ k) :
    ∃ xs : Fin k → R,
      x = ∑ j : Fin k, (B : R) ^ (j : ℕ) * xs j ∧ ∀ j, basisInfNorm b (xs j) ≤ B - 1 := by
  refine exists_digits_basis fun i => ?_
  obtain ⟨d, hd, hs⟩ := Int.exists_signedDigits (b := B) (k := k) (w := (b.repr x i).valMinAbs) (by
    have h1 := basisInfNorm_le_iff.mp hx i
    have h2 : ((B ^ k : ℕ) : ℤ) = (B : ℤ) ^ k := by push_cast; rfl
    rw [Int.abs_eq_natAbs, ← h2]
    unfold cabs at h1
    omega)
  refine ⟨d, fun j => ?_, hs⟩
  have h := hd j
  rw [Int.abs_eq_natAbs] at h
  omega

/-- Balanced sub-digits: if `‖x‖_∞ ≤ γ ≤ B_d ∑_{i<s} B_s^i` and `0 < B_s ≤ 2B_d + 1`, then
`x = ∑_{i<s} B_s^i x_i` with every `‖x_i‖_∞ ≤ B_d`. -/
theorem exists_balancedDigits_basis {x : R} {γ Bs Bd s : ℕ} (hBs0 : 0 < Bs)
    (hBs : Bs ≤ 2 * Bd + 1) (hx : basisInfNorm b x ≤ γ) (hγ : γ ≤ Bd * ∑ i ∈ range s, Bs ^ i) :
    ∃ xs : Fin s → R,
      x = ∑ i : Fin s, (Bs : R) ^ (i : ℕ) * xs i ∧ ∀ i, basisInfNorm b (xs i) ≤ Bd := by
  refine exists_digits_basis fun t => ?_
  obtain ⟨d, hd, hs⟩ := Int.exists_balancedDigits hBs0 hBs (s := s) (x := (b.repr x t).valMinAbs) (by
    have h1 := basisInfNorm_le_iff.mp hx t
    have h2 : ((Bd * ∑ i ∈ range s, Bs ^ i : ℕ) : ℤ) = (Bd : ℤ) * ∑ i ∈ range s, (Bs : ℤ) ^ i := by
      push_cast
      rfl
    rw [Int.abs_eq_natAbs, ← h2]
    unfold cabs at h1
    omega)
  refine ⟨d, fun i => ?_, hs⟩
  have h := hd i
  rw [Int.abs_eq_natAbs] at h
  omega

/-- Signed digits of a witness vector, the decomposition `w = ∑_j B^j w_j` with every
`‖w_j‖ ≤ B − 1` that `Protocols.boot_complete` assumes. -/
theorem exists_vec_signedDigits_basis {m γ B k : ℕ} {w : Fin m → R}
    (hw : (basisNorm b).vecNorm w ≤ γ) (hB : γ + 1 ≤ B ^ k) :
    ∃ ws : Fin k → Fin m → R, ∑ j : Fin k, (B : R) ^ (j : ℕ) • ws j = w ∧
      ∀ j, (basisNorm b).vecNorm (ws j) ≤ B - 1 := by
  have h : ∀ c : Fin m, ∃ xs : Fin k → R,
      w c = ∑ j : Fin k, (B : R) ^ (j : ℕ) * xs j ∧ ∀ j, basisInfNorm b (xs j) ≤ B - 1 :=
    fun c => exists_signedDigits_basis (((basisNorm b).norm_le_vecNorm w c).trans hw) hB
  choose xs hxs hnorm using h
  refine ⟨fun j c => xs c j, ?_, fun j => (basisNorm b).vecNorm_le_iff.mpr fun c => hnorm c j⟩
  funext c
  rw [Finset.sum_apply, hxs c]
  rfl

/-- Balanced sub-digits of a witness vector: `w = ∑_{i<s} B_s^i w_i` with every `‖w_i‖ ≤ B_d`,
when `‖w‖ ≤ γ ≤ B_d ∑_{i<s} B_s^i` and `0 < B_s ≤ 2B_d + 1`. -/
theorem exists_vec_balancedDigits_basis {m γ Bs Bd s : ℕ} {w : Fin m → R} (hBs0 : 0 < Bs)
    (hBs : Bs ≤ 2 * Bd + 1) (hw : (basisNorm b).vecNorm w ≤ γ)
    (hγ : γ ≤ Bd * ∑ i ∈ range s, Bs ^ i) :
    ∃ ws : Fin s → Fin m → R, ∑ i : Fin s, (Bs : R) ^ (i : ℕ) • ws i = w ∧
      ∀ i, (basisNorm b).vecNorm (ws i) ≤ Bd := by
  have h : ∀ c : Fin m, ∃ xs : Fin s → R,
      w c = ∑ i : Fin s, (Bs : R) ^ (i : ℕ) * xs i ∧ ∀ i, basisInfNorm b (xs i) ≤ Bd :=
    fun c => exists_balancedDigits_basis hBs0 hBs (((basisNorm b).norm_le_vecNorm w c).trans hw) hγ
  choose xs hxs hnorm using h
  refine ⟨fun i c => xs c i, ?_, fun i => (basisNorm b).vecNorm_le_iff.mpr fun c => hnorm c i⟩
  funext c
  rw [Finset.sum_apply, hxs c]
  rfl

end ProtogaLattice.Math
