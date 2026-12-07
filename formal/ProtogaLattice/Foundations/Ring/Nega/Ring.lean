import Mathlib.RingTheory.AdjoinRoot

/-!
# The ring `K[X]/(X^N + 1)` in coefficients

Decision record: `paper/decisions/DR-022-field-ring.md`. Paper: Section 2.3 (lines 187–191) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`, the ring
`R_q = ℤ_q[X]/(X^N + 1)` and its coefficient vector `cf`. DR-022 takes `N = 64`.

`Nega K N` is `AdjoinRoot (X^N + 1)` over a commutative ring `K`, and `θ K N` is the class of `X`.
For `N ≠ 0` and `K` nontrivial:

* `1, θ, …, θ^{N−1}` is a basis (`Nega.basis`), and `Nega.cf : Nega K N ≃ₗ[K] (Fin N → K)` is the
  coordinate map in it. `cf x i` is the coefficient of `X^i` in the remainder of a representative
  of `x` modulo `X^N + 1` (`cf_apply`), which has degree below `N`
  (`natDegree_modByMonicHom_lt`), and `cf.symm c = ∑_i c_i θ^i` (`cf_symm_apply`).
* `θ^N = −1` (`θ_pow_self`), so multiplication is negacyclic convolution. `negaSign N i j k ∈
  {−1, 0, 1}` is the coefficient of `θ^k` in `θ^{i+j}` for `i, j, k < N`: `1` if `i + j = k`, `−1`
  if `i + j = k + N` (`cf_θ_pow_add`), and `cf_mul_eq_sum_negaSign` writes a product with it.
* For fixed `i, k < N` exactly one `j < N` has a nonzero sign (`sum_natAbs_negaSign_left`).
  `Foundations.Ring.Nega.Norm` turns this into the expansion factor `‖c x‖_∞ ≤ ‖c‖_1 ‖x‖_∞`, with no factor 2.
-/

namespace ProtogaLattice.Math

open Polynomial Finset

/-- `K[X]/(X^N + 1)`. -/
abbrev Nega (K : Type*) [CommRing K] (N : ℕ) := AdjoinRoot (X ^ N + 1 : K[X])

/-- The coefficient of `θ^k` in `θ^{i+j}` for `i, j, k < N`: `1` if `i + j = k`, `−1` if
`i + j = k + N`, and `0` otherwise. -/
def negaSign (N i j k : ℕ) : ℤ := if i + j = k then 1 else if i + j = k + N then -1 else 0

namespace Nega

variable {K : Type*} [CommRing K] {N : ℕ}

/-- `θ`, the class of `X` in `K[X]/(X^N + 1)`. -/
noncomputable abbrev θ (K : Type*) [CommRing K] (N : ℕ) : Nega K N := AdjoinRoot.root _

theorem monic (K : Type*) [CommRing K] (N : ℕ) [NeZero N] : (X ^ N + 1 : K[X]).Monic := by
  simpa using monic_X_pow_add_C (1 : K) (NeZero.ne N)

theorem natDegree_eq [Nontrivial K] : (X ^ N + 1 : K[X]).natDegree = N := by
  simp

theorem θ_pow_self : θ K N ^ N = -1 := by
  have h : AdjoinRoot.mk (X ^ N + 1 : K[X]) (X ^ N + 1) = 0 := AdjoinRoot.mk_self
  rw [map_add, map_pow, AdjoinRoot.mk_X, map_one] at h
  exact eq_neg_of_add_eq_zero_left h

/-- The power basis `1, θ, …, θ^{N−1}`. -/
noncomputable def basis (K : Type*) [CommRing K] [Nontrivial K] (N : ℕ) [NeZero N] :
    Module.Basis (Fin N) K (Nega K N) :=
  (AdjoinRoot.powerBasis' (monic K N)).basis.reindex (finCongr natDegree_eq)

/-- The coefficient vector `cf` of Section 2.3, the coordinates in `1, θ, …, θ^{N−1}`. -/
noncomputable def cf (K : Type*) [CommRing K] [Nontrivial K] (N : ℕ) [NeZero N] :
    Nega K N ≃ₗ[K] (Fin N → K) :=
  (basis K N).equivFun

variable [Nontrivial K] [NeZero N]

theorem basis_apply (i : Fin N) : basis K N i = θ K N ^ (i : ℕ) := by
  rw [basis, Module.Basis.reindex_apply, PowerBasis.basis_eq_pow, AdjoinRoot.powerBasis'_gen]
  rfl

theorem cf_eq_repr (x : Nega K N) (i : Fin N) : cf K N x i = (basis K N).repr x i := by
  rw [cf, Module.Basis.equivFun_apply]

theorem cf_symm_apply (c : Fin N → K) : (cf K N).symm c = ∑ i, c i • θ K N ^ (i : ℕ) := by
  rw [cf, Module.Basis.equivFun_symm_apply]
  simp only [basis_apply]

/-- `cf x i` is the coefficient of `X^i` in the remainder of a representative modulo `X^N + 1`. -/
theorem cf_apply (x : Nega K N) (i : Fin N) :
    cf K N x i = (AdjoinRoot.modByMonicHom (monic K N) x).coeff i := by
  rw [cf, Module.Basis.equivFun_apply, basis, Module.Basis.repr_reindex,
    Finsupp.equivMapDomain_apply]
  exact AdjoinRoot.powerBasisAux'_repr_apply_to_fun _ _ _

theorem cf_θ_pow (i k : Fin N) : cf K N (θ K N ^ (i : ℕ)) k = if i = k then 1 else 0 := by
  rw [← basis_apply, cf, Module.Basis.equivFun_self]

theorem cf_one : cf K N 1 = fun k : Fin N => if (k : ℕ) = 0 then 1 else 0 := by
  funext k
  have h := cf_θ_pow (K := K) ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩ k
  rw [pow_zero] at h
  rw [h]
  simp only [Fin.ext_iff, eq_comm]

/-- `cf (θ^n) k = [n = k]` for `n < N`. -/
theorem cf_θ_pow_of_lt {n : ℕ} (hn : n < N) (k : Fin N) :
    cf K N (θ K N ^ n) k = if n = k then 1 else 0 := by
  have e := cf_θ_pow (K := K) ⟨n, hn⟩ k
  simp only [Fin.ext_iff] at e
  exact e

theorem cf_θ_pow_add (i j k : Fin N) :
    cf K N (θ K N ^ ((i : ℕ) + j)) k = (negaSign N i j k : K) := by
  have hi := i.isLt
  have hj := j.isLt
  have hk := k.isLt
  unfold negaSign
  rcases lt_or_ge ((i : ℕ) + j) N with h | h
  · rw [cf_θ_pow_of_lt h]
    split_ifs <;> first | omega | simp
  · have hpow : θ K N ^ ((i : ℕ) + j) = -θ K N ^ ((i : ℕ) + j - N) := by
      rw [show (i : ℕ) + j = N + ((i : ℕ) + j - N) by omega, pow_add, θ_pow_self, neg_one_mul,
        Nat.add_sub_cancel_left]
    rw [hpow, map_neg, Pi.neg_apply, cf_θ_pow_of_lt (by omega)]
    split_ifs <;> first | omega | simp

/-- Multiplication in coefficients, with the sign `negaSign N i j k` of `θ^{i+j}` at `θ^k`. -/
theorem cf_mul_eq_sum_negaSign (x y : Nega K N) (k : Fin N) :
    cf K N (x * y) k = ∑ i, ∑ j, cf K N x i * cf K N y j * (negaSign N i j k : K) := by
  have hx := (basis K N).sum_equivFun x
  have hy := (basis K N).sum_equivFun y
  have hxy : x * y = ∑ i, ∑ j, (cf K N x i * cf K N y j) • θ K N ^ ((i : ℕ) + j) := by
    conv_lhs => rw [← hx, ← hy]
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [smul_mul_smul_comm, basis_apply, basis_apply, ← pow_add]
    rfl
  rw [hxy, map_sum]
  simp only [map_sum, map_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, cf_θ_pow_add]

/-- The representative `modByMonicHom y` has degree below `N`. -/
theorem natDegree_modByMonicHom_lt (y : Nega K N) :
    (AdjoinRoot.modByMonicHom (monic K N) y).natDegree < N := by
  induction y using AdjoinRoot.induction_on with
  | ih g =>
    rw [AdjoinRoot.modByMonicHom_mk]
    have hne : (X ^ N + 1 : K[X]) ≠ 1 := fun h => by
      have := congrArg natDegree h
      rw [natDegree_eq, natDegree_one] at this
      exact NeZero.ne N this
    have h := natDegree_modByMonic_lt g (monic K N) hne
    rwa [natDegree_eq] at h

end Nega

/-- For fixed `i, k < N`, exactly one `j < N` gives `θ^{i+j}` a nonzero coefficient at `θ^k`:
`k − i` when `i ≤ k`, and `k + N − i` otherwise. -/
theorem sum_natAbs_negaSign_left {N : ℕ} (i k : Fin N) :
    ∑ j : Fin N, (negaSign N i j k).natAbs = 1 := by
  have hi := i.isLt
  have hk := k.isLt
  let j₀ : Fin N := ⟨if (i : ℕ) ≤ k then k - i else k + N - i, by split_ifs <;> omega⟩
  rw [Finset.sum_eq_single j₀]
  · simp only [j₀, negaSign]
    split_ifs <;> omega
  · intro j _ hj
    have hj' : (j : ℕ) ≠ j₀ := fun h => hj (Fin.ext h)
    have := j.isLt
    simp only [j₀] at hj'
    unfold negaSign
    split_ifs at hj' ⊢ <;> omega
  · simp

end ProtogaLattice.Math
