import ProtogaLattice.Foundations.Ring.Nega.Ring

/-!
# The constant-term identity in `E[X]/(X^N + 1)`

Decision records: `paper/decisions/DR-003-range-proof-embedding.md` and
`paper/decisions/DR-022-field-ring.md`. Source: SuperNeo's Lemmas 5–6 and Theorem 8
(`docs/SuperNeo.pdf.md`, lines 543–600): the matrix `T_{i,j} = ct(X^{i+j})` is invertible, and
`â = Emb(T^{−1} c)` gives `ct(â · Emb(a)) = ⟨c, a⟩`. `Proofs.Folding.Range.Embed` takes such an identity
as data (`CtTwist`); this file proves it for `X^N + 1`.

`negaCt N p` is the constant coefficient of `p mod (X^N + 1)`. Since `X^N = −1`, for `i, j < N`
`ct(X^{i+j}) = [i + j = 0] − [i + j = N]` (`negaSign_zero`). Solving `∑_i t_i ct(X^{i+j}) = c_j`
gives the twist `negaTwist N c = ∑_{i<N} t_i X^i` with

* `t_0 = c_0`,
* `t_i = −c_{N−i}` for `0 < i < N` (`negaTwistCoeff`).

Indeed `j = 0` reads `t_0`, and `0 < j < N` reads `−t_{N−j}` (`sum_negaTwistCoeff_mul_negaSign`).
`ct_negaTwist_mul` is the identity `ct(â · a) = ∑_{t<N} c_t a_t` for every `a` of degree below `N`.

DR-027's stacked step (`paper/decisions/DR-027-stacked-claims.md`, section 3) needs the twist in
the ring itself: `negaTwR c` is the class of `negaTwist N c` for `c ∈ E^N`, and `cf_negaTwR_mul`
is the identity `cf(â · p)_0 = ∑_{t<N} c_t cf(p)_t` for every `p ∈ E[X]/(X^N + 1)`.
`Implementation.Folding.Stack.Nega` takes it as v1's `RingTwist`.
-/

namespace ProtogaLattice.Math

open Polynomial Finset Nega

/-- `ct(X^{i+j})` for `i, j < N`: `[i + j = 0] − [i + j = N]`. -/
theorem negaSign_zero {N i j : ℕ} (hi : i < N) :
    negaSign N i j 0 = (if i + j = 0 then 1 else 0) - (if i + j = N then 1 else 0) := by
  unfold negaSign
  split_ifs <;> omega

/-- The coefficients `t_i` of the twist: `t_0 = c_0`, and `t_i = −c_{N−i}` for `i > 0`. -/
def negaTwistCoeff {E : Type*} [Ring E] (N : ℕ) (c : ℕ → E) (i : ℕ) : E :=
  if i = 0 then c 0 else -c (N - i)

variable {E : Type*} [Field E] {N : ℕ}

/-- `∑_i t_i ct(X^{i+j}) = c_j` for `j < N`: only `i = 0` (at `j = 0`) or `i = N − j` (at
`j > 0`) has a nonzero sign. -/
theorem sum_negaTwistCoeff_mul_negaSign (c : ℕ → E) {j : ℕ} (hj : j < N) :
    ∑ i : Fin N, negaTwistCoeff N c i * (negaSign N i j 0 : E) = c j := by
  let i₀ : Fin N := ⟨if j = 0 then 0 else N - j, by split_ifs <;> omega⟩
  have hi₀ := i₀.isLt
  rw [Finset.sum_eq_single i₀]
  · rw [negaSign_zero hi₀]
    by_cases h0 : j = 0
    · subst h0
      have hN : (0 : ℕ) ≠ N := by omega
      simp [i₀, negaTwistCoeff, hN]
    · have e : (i₀ : ℕ) = N - j := by simp [i₀, h0]
      rw [e]
      simp only [negaTwistCoeff, show N - j ≠ 0 by omega, show N - j + j = N by omega,
        show N ≠ 0 by omega, show N - (N - j) = j by omega, ↓reduceIte]
      push_cast
      ring
  · intro i _ hi
    have hi' : (i : ℕ) ≠ i₀ := fun h => hi (Fin.ext h)
    have := i.isLt
    simp only [i₀] at hi'
    rw [negaSign_zero i.isLt]
    split_ifs at hi' ⊢ <;> first | omega | simp
  · simp

/-- `ct(p)`: the constant coefficient of `p mod (X^N + 1)`. -/
noncomputable def negaCt (N : ℕ) (p : E[X]) : E := (p %ₘ (X ^ N + 1)).coeff 0

/-- The twist `â = ∑_{i<N} t_i X^i`, for which `ct(â · a) = ⟨c, cf(a)⟩`. -/
noncomputable def negaTwist (N : ℕ) (c : ℕ → E) : E[X] :=
  ∑ i ∈ range N, C (negaTwistCoeff N c i) * X ^ i

theorem coeff_negaTwist (c : ℕ → E) (i : ℕ) :
    (negaTwist N c).coeff i = if i < N then negaTwistCoeff N c i else 0 := by
  rw [negaTwist, finsetSum_coeff]
  simp only [coeff_C_mul_X_pow]
  rw [sum_ite_eq]
  simp [mem_range]

theorem natDegree_negaTwist_lt (hN : 0 < N) (c : ℕ → E) : (negaTwist N c).natDegree < N :=
  lt_of_le_of_lt (natDegree_sum_le_of_forall_le _ _ fun i hi =>
    (natDegree_C_mul_X_pow_le _ _).trans (Nat.le_sub_one_of_lt (mem_range.mp hi))) (by omega)

/-- A polynomial of degree below `N` is its own coefficient vector in `Nega E N`. -/
theorem Nega.cf_mk_of_natDegree_lt [NeZero N] {a : E[X]} (ha : a.natDegree < N) (j : Fin N) :
    cf E N (AdjoinRoot.mk _ a) j = a.coeff j := by
  rw [cf_apply, AdjoinRoot.modByMonicHom_mk, (modByMonic_eq_self_iff (Nega.monic E N)).mpr]
  rw [degree_eq_natDegree (Nega.monic E N).ne_zero, Nega.natDegree_eq]
  exact (degree_le_natDegree).trans_lt (by exact_mod_cast ha)

theorem negaCt_eq_cf [NeZero N] (p : E[X]) :
    negaCt N p = cf E N (AdjoinRoot.mk _ p) ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩ := by
  rw [cf_apply, AdjoinRoot.modByMonicHom_mk]
  rfl

/-- The constant-term identity: `ct(â · a) = ∑_{t<N} c_t a_t` for every `a` of degree below `N`. -/
theorem ct_negaTwist_mul [NeZero N] (c : ℕ → E) {a : E[X]} (ha : a.natDegree < N) :
    negaCt N (negaTwist N c * a) = ∑ t ∈ range N, c t * a.coeff t := by
  have hN := Nat.pos_of_ne_zero (NeZero.ne N)
  rw [negaCt_eq_cf, map_mul, cf_mul_eq_sum_negaSign]
  simp only [Nega.cf_mk_of_natDegree_lt (natDegree_negaTwist_lt hN c),
    Nega.cf_mk_of_natDegree_lt ha, coeff_negaTwist, Fin.is_lt, ite_true]
  rw [sum_comm, ← Fin.sum_univ_eq_sum_range (fun t => c t * a.coeff t)]
  refine sum_congr rfl fun j _ => ?_
  rw [← sum_negaTwistCoeff_mul_negaSign c j.isLt, sum_mul]
  refine sum_congr rfl fun i _ => ?_
  ring

/-- The twist as an element of `E[X]/(X^N + 1)`, for `c ∈ E^N`. -/
noncomputable def negaTwR (c : Fin N → E) : Nega E N :=
  AdjoinRoot.mk _ (negaTwist N fun t => if h : t < N then c ⟨t, h⟩ else 0)

/-- The constant-term identity in `E[X]/(X^N + 1)`: `cf(â · p)_0 = ∑_{t<N} c_t cf(p)_t`. -/
theorem cf_negaTwR_mul [NeZero N] (c : Fin N → E) (p : Nega E N) :
    cf E N (negaTwR c * p) 0 = ∑ t, c t * cf E N p t := by
  rw [cf_mul_eq_sum_negaSign, sum_comm]
  refine sum_congr rfl fun j _ => ?_
  have h := sum_negaTwistCoeff_mul_negaSign (fun t => if h : t < N then c ⟨t, h⟩ else 0) j.isLt
  simp only [j.isLt, dite_true, Fin.eta] at h
  simp only [negaTwR, Nega.cf_mk_of_natDegree_lt
    (natDegree_negaTwist_lt (Nat.pos_of_ne_zero (NeZero.ne N)) _), coeff_negaTwist, Fin.is_lt,
    ite_true, Fin.val_zero]
  rw [← h, sum_mul]
  exact sum_congr rfl fun i _ => by ring

end ProtogaLattice.Math
