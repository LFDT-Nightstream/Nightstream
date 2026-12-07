import ProtogaLattice.Foundations.Ring.Nega.Ring
import ProtogaLattice.Foundations.Norms.BasisNorm

/-!
# The centred norms of `ℤ_q[X]/(X^N + 1)`, and its expansion factor

Decision record: `paper/decisions/DR-022-field-ring.md`. Paper: Sections 2.1 and 2.4 (the norm and
equation (1)), lines 159–200 of `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

`NegaQ q N` is `ℤ_q[X]/(X^N + 1)`, and `negaNorm q N` is the norm model of `Foundations.Norms.BasisNorm` in the
basis `1, θ, …, θ^{N−1}`: `‖x‖_∞` the largest centred coefficient, and `‖c‖_op` the exact ℓ∞
operator norm of `x ↦ c x`.

* `negaCabs_cf_mul_le`: coefficient `k` of `x y` has centred value at most
  `∑_{i, j} |x_i| |y_j| |negaSign N i j k|`.
* `negaOpNorm_le`: `‖c‖_op ≤ ‖c‖_1`, where `‖c‖_1 = ∑_i |c_i|` (`negaOneNorm`). Row `k` of the
  matrix of `x ↦ c x` is `∑_j |∑_i c_i negaSign N i j k|`, and for each `i` exactly one `j` has a
  nonzero sign (`sum_natAbs_negaSign_left`). For a challenge in `[−a, a]^N` this is the paper's
  `T = N a` (Section 6.1).
* `negaOfIntCoeffs c` is the element with integer coefficients `c`, and its norms are at most
  those of `c` (`negaInfNorm_ofIntCoeffs_le`, `negaOneNorm_ofIntCoeffs_le`).
-/

namespace ProtogaLattice.Math

open Finset Nega

/-- `ℤ_q[X]/(X^N + 1)`. -/
abbrev NegaQ (q N : ℕ) := Nega (ZMod q) N

variable {q N : ℕ} [Fact (1 < q)] [NeZero N]

/-- The norm model of `NegaQ q N` in the basis `1, θ, …, θ^{N−1}`. -/
noncomputable def negaNorm (q N : ℕ) [Fact (1 < q)] [NeZero N] : NormModel (NegaQ q N) :=
  basisNorm (Nega.basis (ZMod q) N)

/-- `‖x‖_∞`, the largest centred coefficient. -/
noncomputable def negaInfNorm (x : NegaQ q N) : ℕ := basisInfNorm (Nega.basis (ZMod q) N) x

/-- `‖x‖_1 = ∑_j |x_j|`, with centred coefficients. -/
noncomputable def negaOneNorm (x : NegaQ q N) : ℕ := ∑ j, cabs (cf (ZMod q) N x j)

theorem negaNorm_norm (x : NegaQ q N) : (negaNorm q N).norm x = negaInfNorm x := rfl

theorem negaNorm_opNorm (x : NegaQ q N) :
    (negaNorm q N).opNorm x = basisOpNorm (Nega.basis (ZMod q) N) x := rfl

theorem negaInfNorm_le_iff {x : NegaQ q N} {B : ℕ} :
    negaInfNorm x ≤ B ↔ ∀ j, cabs (cf (ZMod q) N x j) ≤ B := by
  rw [negaInfNorm, basisInfNorm_le_iff]
  simp only [cf_eq_repr]

theorem cabs_le_negaInfNorm (x : NegaQ q N) (j : Fin N) :
    cabs (cf (ZMod q) N x j) ≤ negaInfNorm x :=
  negaInfNorm_le_iff.mp le_rfl j

theorem negaInfNorm_eq_zero {x : NegaQ q N} : negaInfNorm x = 0 ↔ x = 0 :=
  basisInfNorm_eq_zero

theorem negaInfNorm_cf_symm (c : Fin N → ZMod q) :
    negaInfNorm ((cf (ZMod q) N).symm c) = univ.sup fun j => cabs (c j) := by
  rw [negaInfNorm, basisInfNorm]
  simp only [← cf_eq_repr, LinearEquiv.apply_symm_apply]

theorem negaOneNorm_cf_symm (c : Fin N → ZMod q) :
    negaOneNorm ((cf (ZMod q) N).symm c) = ∑ j, cabs (c j) := by
  simp [negaOneNorm]

/-- The convolution bound: coefficient `k` of `x y` has centred value at most
`∑_{i, j} |x_i| |y_j| |negaSign N i j k|`. -/
theorem negaCabs_cf_mul_le (x y : NegaQ q N) (k : Fin N) :
    cabs (cf (ZMod q) N (x * y) k) ≤ ∑ i, ∑ j,
      cabs (cf (ZMod q) N x i) * cabs (cf (ZMod q) N y j) * (negaSign N i j k).natAbs := by
  have hcast : ((∑ i, ∑ j, (cf (ZMod q) N x i).valMinAbs * (cf (ZMod q) N y j).valMinAbs *
      negaSign N i j k : ℤ) : ZMod q) = cf (ZMod q) N (x * y) k := by
    rw [cf_mul_eq_sum_negaSign]
    push_cast
    rfl
  refine (cabs_le_natAbs hcast).trans ?_
  refine (Int.natAbs_sum_le _ _).trans (sum_le_sum fun i _ => ?_)
  refine (Int.natAbs_sum_le _ _).trans (sum_le_sum fun j _ => ?_)
  simp [Int.natAbs_mul, cabs]

/-- `|cf(θ^j)_l| ≤ [j = l]`. -/
theorem negaCabs_cf_θ_pow_le (j l : Fin N) :
    cabs (cf (ZMod q) N (θ (ZMod q) N ^ (j : ℕ)) l) ≤ if j = l then 1 else 0 := by
  rw [cf_θ_pow]
  split_ifs
  · exact cabs_one_le
  · rw [cabs_zero]

/-- Row `k` of the matrix of `x ↦ c x` is at most `∑_i |c_i| ∑_j |negaSign N i j k|`. -/
theorem negaBasisRow_le_sum (c : NegaQ q N) (k : Fin N) :
    basisRow (Nega.basis (ZMod q) N) c k ≤
      ∑ i, cabs (cf (ZMod q) N c i) * ∑ j : Fin N, (negaSign N i j k).natAbs := by
  rw [basisRow]
  calc ∑ j, cabs ((Nega.basis (ZMod q) N).repr (c * Nega.basis (ZMod q) N j) k)
      = ∑ j : Fin N, cabs (cf (ZMod q) N (c * θ (ZMod q) N ^ (j : ℕ)) k) := by
        simp only [cf_eq_repr, basis_apply]
    _ ≤ ∑ j : Fin N, ∑ i : Fin N, ∑ l : Fin N, cabs (cf (ZMod q) N c i) *
          cabs (cf (ZMod q) N (θ (ZMod q) N ^ (j : ℕ)) l) * (negaSign N i l k).natAbs :=
        sum_le_sum fun j _ => negaCabs_cf_mul_le _ _ k
    _ ≤ ∑ j : Fin N, ∑ i : Fin N, ∑ l : Fin N, cabs (cf (ZMod q) N c i) *
          (if j = l then 1 else 0) * (negaSign N i l k).natAbs :=
        sum_le_sum fun j _ => sum_le_sum fun i _ => sum_le_sum fun l _ =>
          Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ (negaCabs_cf_θ_pow_le j l))
    _ = ∑ j : Fin N, ∑ i : Fin N, cabs (cf (ZMod q) N c i) * (negaSign N i j k).natAbs := by
        refine sum_congr rfl fun j _ => sum_congr rfl fun i _ => ?_
        rw [Finset.sum_eq_single j]
        · simp
        · intro l _ hl
          simp [Ne.symm hl]
        · simp
    _ = ∑ i, cabs (cf (ZMod q) N c i) * ∑ j : Fin N, (negaSign N i j k).natAbs := by
        rw [sum_comm]
        exact sum_congr rfl fun i _ => by rw [mul_sum]

/-- The expansion factor: `‖c‖_op ≤ ‖c‖_1`. -/
theorem negaOpNorm_le (c : NegaQ q N) : (negaNorm q N).opNorm c ≤ negaOneNorm c := by
  rw [negaNorm_opNorm, basisOpNorm]
  exact Finset.sup_le fun k _ => (negaBasisRow_le_sum c k).trans (by
    rw [negaOneNorm]
    exact sum_le_sum fun i _ => by rw [sum_natAbs_negaSign_left i k, mul_one])

/-- `‖c x‖_∞ ≤ ‖c‖_1 ‖x‖_∞`. -/
theorem negaInfNorm_mul_le (c x : NegaQ q N) :
    negaInfNorm (c * x) ≤ negaOneNorm c * negaInfNorm x :=
  ((negaNorm q N).norm_mul_le c x).trans (Nat.mul_le_mul_right _ (negaOpNorm_le c))

/-- The element `∑_j c_j θ^j` with integer coefficients `c_j`. -/
noncomputable def negaOfIntCoeffs (c : Fin N → ℤ) : NegaQ q N :=
  (cf (ZMod q) N).symm fun j => (c j : ZMod q)

theorem negaOfIntCoeffs_eq_cf_symm (c : Fin N → ℤ) :
    negaOfIntCoeffs (q := q) c = (cf (ZMod q) N).symm fun j => (c j : ZMod q) := rfl

theorem cf_negaOfIntCoeffs (c : Fin N → ℤ) :
    cf (ZMod q) N (negaOfIntCoeffs (q := q) c) = fun j => (c j : ZMod q) := by
  simp [negaOfIntCoeffs]

theorem negaOfIntCoeffs_sub (c c' : Fin N → ℤ) :
    negaOfIntCoeffs (q := q) c - negaOfIntCoeffs c' = negaOfIntCoeffs (c - c') := by
  apply (cf (ZMod q) N).injective
  rw [map_sub, cf_negaOfIntCoeffs, cf_negaOfIntCoeffs, cf_negaOfIntCoeffs]
  funext j
  simp

theorem negaInfNorm_ofIntCoeffs_le {c : Fin N → ℤ} {B : ℕ} (h : ∀ j, (c j).natAbs ≤ B) :
    negaInfNorm (negaOfIntCoeffs (q := q) c) ≤ B :=
  negaInfNorm_le_iff.mpr fun j => by
    rw [cf_negaOfIntCoeffs]
    exact (cabs_intCast_le _).trans (h j)

theorem negaOneNorm_ofIntCoeffs_le (c : Fin N → ℤ) :
    negaOneNorm (negaOfIntCoeffs (q := q) c) ≤ ∑ j, (c j).natAbs := by
  rw [negaOneNorm, cf_negaOfIntCoeffs]
  exact sum_le_sum fun j _ => cabs_intCast_le _

end ProtogaLattice.Math
