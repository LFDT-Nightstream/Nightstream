import ProtogaLattice.Implementation.Circuits.Gadgets.Field

/-!
# Products in `R_q = F_q[X]/(X^N + 1)` as a formal circuit

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, Phase 3d, and
`paper/decisions/DR-022-field-ring.md`. The in-circuit verifier multiplies ring elements of v1's
ring (`N = 64`, `X^64 + 1`, `Foundations/Ring/Rq/`) whose coefficients are both columns: the fold's combinations
and the commitments' checks.

* `RLin q N`: a ring element as its `N` coefficients' forms.
* `ringMul x y`: the `2N − 1` coefficients `p_j` of the unreduced product in new columns, and
  `x(t) · y(t) = p(t)` at each point `t = 0, 1, …, 2N − 2`. Each point is one row (`Row.product`,
  DR-032), so the gadget takes `2N − 1` rows and columns. For `N = 64` that is 127. The result is
  the reduction `p_i − p_{N+i}`, which is linear and takes no row, `RqC.mul`'s negacyclic
  `mulCoeff`.
* `ringMul_sound`: over a prime `q > 2N`, the rows give `RqC`'s product of the factors' values.
  `x y − p` has degree at most `2N − 2` and vanishes at `2N − 1` points of the field `ZMod q`, so it
  is zero (`polyOf_mul_eq`), and `θ^N = −1` reduces `p` (`aeval_polyOf_reduce`).
-/

namespace ProtogaLattice.Exec.Circuit

open Fin.CommRing Polynomial Finset ProtogaLattice.Math

variable {q : ℕ}

/-! ## Polynomials from coefficient vectors -/

/-- `Σ_i g_i X^i`. -/
noncomputable def polyOf {R : Type*} [CommRing R] {k : ℕ} (g : Fin k → R) : R[X] :=
  ∑ i, C (g i) * X ^ (i : ℕ)

section PolyOf

variable {R : Type*} [CommRing R] {k : ℕ}

theorem eval_polyOf (g : Fin k → R) (s : R) : (polyOf g).eval s = ∑ i, g i * s ^ (i : ℕ) := by
  simp only [polyOf, eval_finsetSum, eval_mul, eval_C, eval_pow, eval_X]

theorem coeff_polyOf (g : Fin k → R) (j : ℕ) :
    (polyOf g).coeff j = if h : j < k then g ⟨j, h⟩ else 0 := by
  simp only [polyOf, finsetSum_coeff, coeff_C_mul_X_pow]
  by_cases h : j < k
  · rw [dite_eq_left h, Finset.sum_eq_single ⟨j, h⟩ (fun b _ hb => ite_eq_right fun hj =>
      hb (Fin.ext hj.symm)) (fun h' => absurd (Finset.mem_univ _) h'), ite_eq_left rfl]
  · rw [dite_eq_right h]
    exact Finset.sum_eq_zero fun b _ => ite_eq_right fun hj => h (by have := b.isLt; omega)

theorem natDegree_polyOf_le (g : Fin k → R) : (polyOf g).natDegree ≤ k - 1 := by
  rw [natDegree_le_iff_coeff_eq_zero]
  intro N hN
  rw [coeff_polyOf, dite_eq_right (by omega)]

/-- The product's coefficients: the convolution of the factors'. -/
theorem coeff_polyOf_mul (a b : Fin k → R) (j : ℕ) :
    (polyOf a * polyOf b).coeff j =
      ∑ i : Fin k, if h : (i : ℕ) ≤ j ∧ j - i < k then a i * b ⟨j - i, h.2⟩ else 0 := by
  rw [polyOf, polyOf, Finset.sum_mul_sum, finsetSum_coeff]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [finsetSum_coeff]
  simp only [show ∀ i' : Fin k, C (a i) * X ^ (i : ℕ) * (C (b i') * X ^ (i' : ℕ)) =
    C (a i * b i') * X ^ ((i : ℕ) + i') from fun i' => by rw [C_mul, pow_add]; ring,
    coeff_C_mul_X_pow]
  by_cases h : (i : ℕ) ≤ j ∧ j - i < k
  · rw [dite_eq_left h, Finset.sum_eq_single ⟨j - i, h.2⟩ (fun b _ hb => ite_eq_right fun hj =>
      hb (Fin.ext (by simp only; omega))) (fun h' => absurd (Finset.mem_univ _) h'),
      ite_eq_left (by simp only; omega)]
  · rw [dite_eq_right h]
    exact Finset.sum_eq_zero fun b _ => ite_eq_right fun hj => h ⟨by omega, by omega⟩

end PolyOf

/-- Two factors of `N` coefficients whose product agrees with `p` at the `2N − 1` points
`0, 1, …, 2N − 2` of `ZMod q`, `q ≥ 2N − 1` prime, have product `p`. -/
theorem polyOf_mul_eq [Fact q.Prime] {N : ℕ} [NeZero N] (hq : 2 * N - 1 ≤ q)
    (a b : Fin N → ZMod q) (p : Fin (2 * N - 1) → ZMod q)
    (h : ∀ t : Fin (2 * N - 1), (polyOf a).eval ((t : ℕ) : ZMod q) * (polyOf b).eval ((t : ℕ) : ZMod q) =
      (polyOf p).eval ((t : ℕ) : ZMod q)) :
    polyOf a * polyOf b = polyOf p := by
  have hN := Nat.pos_of_ne_zero (NeZero.ne N)
  refine eq_of_natDegree_lt_card_of_eval_eq _ _ (f := fun t : Fin (2 * N - 1) => ((t : ℕ) : ZMod q))
    (fun s t hst => Fin.ext ?_) (fun t => by rw [eval_mul]; exact h t) ?_
  · have := congrArg ZMod.val hst
    simp only [ZMod.val_natCast] at this
    rwa [Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)] at this
  · rw [Fintype.card_fin]
    refine max_lt (natDegree_mul_le.trans_lt ?_) ((natDegree_polyOf_le p).trans_lt (by omega))
    have := natDegree_polyOf_le a
    have := natDegree_polyOf_le b
    omega

/-! ## The reduction in `NegaQ` -/

/-- `p_j` for `j < L`, and `0` beyond. -/
def extendZ {L : ℕ} (p : Fin L → ZMod q) (j : ℕ) : ZMod q :=
  if h : j < L then p ⟨j, h⟩ else 0

section Reduce

variable {N : ℕ} [Fact (1 < q)] [NeZero N]

theorem aeval_polyOf (g : Fin N → ZMod q) :
    aeval (Nega.θ (ZMod q) N) (polyOf g) = (Nega.cf (ZMod q) N).symm g := by
  rw [Nega.cf_symm_apply, polyOf, map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_mul, aeval_C, map_pow, aeval_X, Algebra.smul_def]

/-- An unreduced product of `2N − 1` coefficients, reduced: coefficient `i` is `p_i − p_{N+i}`. -/
theorem aeval_polyOf_reduce (p : Fin (2 * N - 1) → ZMod q) :
    aeval (Nega.θ (ZMod q) N) (polyOf p) = (Nega.cf (ZMod q) N).symm fun i =>
      extendZ p i - extendZ p (N + i) := by
  set θ := Nega.θ (ZMod q) N
  rw [Nega.cf_symm_apply, polyOf, map_sum]
  simp only [map_mul, aeval_C, map_pow, aeval_X, ← Algebra.smul_def]
  have hext : ∀ j : Fin (2 * N - 1), p j = extendZ p j := fun j => by
    rw [extendZ, dite_eq_left j.isLt]
  simp only [hext]
  rw [Fin.sum_univ_eq_sum_range (fun j => extendZ p j • θ ^ j),
    Fin.sum_univ_eq_sum_range (fun i => (extendZ p i - extendZ p (N + i)) • θ ^ i)]
  have hzero : ∀ j, 2 * N - 1 ≤ j → extendZ p j = 0 := fun j hj => by
    rw [extendZ, dite_eq_right (by omega)]
  rw [Finset.sum_subset (Finset.range_subset_range.mpr (show 2 * N - 1 ≤ N + N by omega))
    fun j hj hj' => by rw [hzero j (by simpa using hj'), zero_smul], Finset.sum_range_add]
  have hθ : ∀ j, θ ^ (N + j) = -θ ^ j := fun j => by
    rw [pow_add, Nega.θ_pow_self, neg_one_mul]
  simp only [hθ, smul_neg, Finset.sum_neg_distrib, ← sub_eq_add_neg, ← Finset.sum_sub_distrib,
    ← sub_smul]

end Reduce

/-! ## The circuit -/

variable [NeZero q]

/-- A ring element of `R_q` as its `N` coefficients' forms. -/
abbrev RLin (q N : ℕ) := Fin N → Lin q

/-- Its value at `env`. -/
def RLin.eval {N : ℕ} (x : RLin q N) (env : Env q) : RqC q N :=
  RqC.ofFn fun i => (x i).eval env

/-- `Σ_i f_i` as one form. -/
def linSum : {k : ℕ} → (Fin k → Lin q) → Lin q
  | 0, _ => 0
  | _ + 1, f => f 0 + linSum fun i => f i.succ

theorem toZ_eval_linSum (env : Env q) : ∀ {k : ℕ} (f : Fin k → Lin q),
    toZ ((linSum f).eval env) = ∑ i, toZ ((f i).eval env)
  | 0, _ => by rw [linSum, Lin.eval_zero, toZ_zero, Finset.univ_eq_empty, Finset.sum_empty]
  | _ + 1, _ => by rw [linSum, Lin.eval_add, toZ_add, toZ_eval_linSum env, Fin.sum_univ_succ]

theorem linSum_depends {n : ℕ} : ∀ {k : ℕ} (f : Fin k → Lin q), (∀ i, (f i).DependsBelow n) →
    (linSum f).DependsBelow n
  | 0, _, _ => Lin.dependsBelow_zero n
  | _ + 1, _, h => (h 0).add (linSum_depends _ fun i => h i.succ)

/-- `f(t) = Σ_i t^i f_i`, a form. -/
def powForm {k : ℕ} (t : ℕ) (f : Fin k → Lin q) : Lin q :=
  linSum fun i => Lin.smul (Fin.ofNat q t ^ (i : ℕ)) (f i)

theorem toZ_eval_powForm {k : ℕ} (t : ℕ) (f : Fin k → Lin q) (env : Env q) :
    toZ ((powForm t f).eval env) = (polyOf fun i => toZ ((f i).eval env)).eval (t : ZMod q) := by
  rw [powForm, toZ_eval_linSum, eval_polyOf]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Lin.eval_smul, toZ_mul, toZ_pow, toZ_ofNat, mul_comm]

theorem powForm_depends {k n : ℕ} (t : ℕ) {f : Fin k → Lin q} (h : ∀ i, (f i).DependsBelow n) :
    (powForm t f).DependsBelow n :=
  linSum_depends _ fun i => (h i).smul _

section Mul

variable {N : ℕ} (x y : RLin q N) (n : ℕ)

/-- The unreduced product's coefficient `j`, in column `n + j` for `j < 2N − 1`, and `0` beyond. -/
def prodAt (j : ℕ) : Lin q :=
  if j < 2 * N - 1 then .var (n + j) else 0

/-- The row at the point `t`: `x(t) · y(t) = p(t)`. -/
def ringMulRow (t : ℕ) : Row q :=
  Row.product (powForm t x) (powForm t y) (powForm t fun j : Fin (2 * N - 1) => Lin.var (n + j))

/-- One row at each of the points `0, 1, …, 2N − 2`. -/
def ringMulRows : List (Row q) :=
  (List.range (2 * N - 1)).map (ringMulRow x y n)

theorem length_ringMulRows : (ringMulRows x y n).length = 2 * N - 1 := by
  rw [ringMulRows, List.length_map, List.length_range]

/-- The prover's values: coefficient `j` of the unreduced product, `Σ_{i ≤ j, j − i < N} x_i y_{j−i}`. -/
def ringMulValues (env : Env q) (j : ℕ) : Fin q :=
  sumFin fun i : Fin N =>
    if h : (i : ℕ) ≤ j ∧ j - i < N then (x i).eval env * (y ⟨j - i, h.2⟩).eval env else 0

/-- Coefficient `j` of the unreduced product as an expression. -/
def ringMulExprs (j : ℕ) : Expr q :=
  .sum N fun i =>
    if h : (i : ℕ) ≤ j ∧ j - i < N then .mul (.lin (x i)) (.lin (y ⟨j - i, h.2⟩)) else .const 0

theorem ringMulExprs_eval (env : Env q) (j : ℕ) :
    (ringMulExprs x y j).eval env = ringMulValues x y env j := by
  unfold ringMulExprs ringMulValues sumFin
  simp only [Expr.eval]
  congr
  funext s i
  split <;> rfl

/-- The product in `R_q`: the unreduced product's `2N − 1` coefficients, one row at each point, and
the reduction `p_i + p_{N+i}`. -/
def ringMul : Program q (RLin q N) :=
  Program.batch (fun _ => 2 * N - 1) (.exprs (ringMulExprs x y)) (ringMulRows x y)
    (fun n i => prodAt (N := N) n i - prodAt (N := N) n (N + i))

theorem rows_ringMul : rows ((ringMul x y).ops n) = ringMulRows x y n := rows_batch _ _ _ _ n

theorem width_ringMul : width ((ringMul x y).ops n) = 2 * N - 1 := width_batch _ _ _ _ n

theorem fill_ringMul (env : Env q) (i : ℕ) : fill ((ringMul x y).ops n) env i =
    if n ≤ i ∧ i < n + (2 * N - 1) then (ringMulExprs x y (i - n)).eval env else env i :=
  fill_batch _ _ _ _ n env i

/-- The prover's coefficient columns. -/
theorem fill_ringMul_coeff (env : Env q) (j : Fin (2 * N - 1)) :
    fill ((ringMul x y).ops n) env (n + j) = ringMulValues x y env j := by
  rw [fill_ringMul, ite_eq_left (by omega), Nat.add_sub_cancel_left, ringMulExprs_eval]

theorem toZ_eval_prodAt (env : Env q) (j : ℕ) :
    toZ ((prodAt (N := N) n j).eval env) =
      extendZ (fun j : Fin (2 * N - 1) => toZ (env (n + j))) j := by
  rw [prodAt, extendZ]
  by_cases h : j < 2 * N - 1
  · rw [ite_eq_left h, dite_eq_left h, Lin.eval_var]
  · rw [ite_eq_right h, dite_eq_right h, Lin.eval_zero, toZ_zero]

theorem toRq_eval (z : RLin q N) (env : Env q) [Fact (1 < q)] [NeZero N] :
    RqC.toRq (z.eval env) = aeval (Nega.θ (ZMod q) N) (polyOf fun i => toZ ((z i).eval env)) := by
  rw [aeval_polyOf, RLin.eval, RqC.toRq, RqC.zcoeff_ofFn]

/-- The rows give `RqC`'s product of the factors' values, over a prime `q > 2N`. -/
theorem ringMul_sound [Fact q.Prime] [NeZero N] (hq : 2 * N < q) (env : Env q)
    (h : RowsHold env (ringMulRows x y n)) :
    ((ringMul x y).output n).eval env = x.eval env * y.eval env := by
  have : Fact (1 < q) := ⟨(Fact.out : q.Prime).one_lt⟩
  apply RqC.toRq_injective
  have hpts : ∀ t : Fin (2 * N - 1),
      (polyOf fun i => toZ ((x i).eval env)).eval ((t : ℕ) : ZMod q) *
        (polyOf fun i => toZ ((y i).eval env)).eval ((t : ℕ) : ZMod q) =
      (polyOf fun j : Fin (2 * N - 1) => toZ (env (n + j))).eval ((t : ℕ) : ZMod q) := fun t => by
    have ht := (Row.product_holds _ _ _ env).mp
      (h _ (List.mem_map.mpr ⟨t, List.mem_range.mpr t.isLt, rfl⟩))
    have hz := congrArg toZ ht
    rw [toZ_mul, toZ_eval_powForm, toZ_eval_powForm, toZ_eval_powForm] at hz
    simpa only [Lin.eval_var] using hz
  rw [RqC.toRq_mul, toRq_eval x env, toRq_eval y env, ← map_mul, polyOf_mul_eq (by omega) _ _ _ hpts,
    aeval_polyOf_reduce, toRq_eval, aeval_polyOf]
  congr 1
  funext i
  rw [show (ringMul x y).output n = fun i : Fin N => prodAt (q := q) (N := N) n i -
    prodAt (q := q) (N := N) n (N + i) from rfl]
  simp only [Lin.eval_sub, toZ_sub, toZ_eval_prodAt]

/-- The prover's coefficients are the unreduced product's. -/
theorem polyOf_ringMulValues [NeZero N] (env : Env q) :
    (polyOf fun j : Fin (2 * N - 1) => toZ (ringMulValues x y env j)) =
      (polyOf fun i => toZ ((x i).eval env)) * polyOf fun i => toZ ((y i).eval env) := by
  have hm := Nat.pos_of_ne_zero (NeZero.ne N)
  ext j
  rw [coeff_polyOf, coeff_polyOf_mul]
  by_cases hj : j < 2 * N - 1
  · rw [dite_eq_left hj, ringMulValues, toZ_sumFin]
    refine Finset.sum_congr rfl fun i _ => ?_
    by_cases h : (i : ℕ) ≤ j ∧ j - i < N
    · rw [dite_eq_left h, dite_eq_left h, toZ_mul]
    · rw [dite_eq_right h, dite_eq_right h, toZ_zero]
  · rw [dite_eq_right hj]
    refine (Finset.sum_eq_zero fun i _ => dite_eq_right fun h => ?_).symm
    omega

theorem ringMulRows_depends (hx : ∀ i, (x i).DependsBelow n) (hy : ∀ i, (y i).DependsBelow n) :
    ∀ r ∈ ringMulRows x y n, r.DependsBelow (n + (2 * N - 1)) := by
  intro r hr
  obtain ⟨t, -, rfl⟩ := List.mem_map.mp hr
  exact Row.product_dependsBelow (powForm_depends t fun i => (hx i).mono (Nat.le_add_right _ _))
    (powForm_depends t fun i => (hy i).mono (Nat.le_add_right _ _))
    (powForm_depends t fun j => Lin.dependsBelow_var (by omega))

/-- The prover's assignment makes every row hold. -/
theorem ringMul_complete [NeZero N] (hx : ∀ i, (x i).DependsBelow n)
    (hy : ∀ i, (y i).DependsBelow n) (env : Env q) :
    RowsHold (fill ((ringMul x y).ops n) env) (ringMulRows x y n) := by
  have hag : ∀ i < n, fill ((ringMul x y).ops n) env i = env i := fun i hi => by
    rw [fill_ringMul, ite_eq_right (by omega)]
  have hcol := fill_ringMul_coeff x y n env
  have hxe : (fun i => toZ ((x i).eval (fill ((ringMul x y).ops n) env))) =
      fun i => toZ ((x i).eval env) := funext fun i => by rw [hx i _ _ hag]
  have hye : (fun i => toZ ((y i).eval (fill ((ringMul x y).ops n) env))) =
      fun i => toZ ((y i).eval env) := funext fun i => by rw [hy i _ _ hag]
  intro r hr
  obtain ⟨t, -, rfl⟩ := List.mem_map.mp hr
  rw [ringMulRow, Row.product_holds]
  apply toZ_injective
  rw [toZ_mul, toZ_eval_powForm, toZ_eval_powForm, toZ_eval_powForm, ← eval_mul, hxe, hye]
  simp only [Lin.eval_var, hcol]
  rw [polyOf_ringMulValues]

theorem ringMul_output_depends :
    ∀ i, (((ringMul x y).output n) i).DependsBelow (n + (2 * N - 1)) := fun i => by
  have hp : ∀ j, (prodAt (q := q) (N := N) n j).DependsBelow (n + (2 * N - 1)) := fun j => by
    unfold prodAt
    split
    · exact Lin.dependsBelow_var (by omega)
    · exact Lin.dependsBelow_zero _
  exact (hp i).sub (hp (N + i))

end Mul

/-- The product in `R_q` as a formal circuit, for factors depending only on the columns below its
start, over a prime `q > 2N`. -/
def ringMulCircuit {N : ℕ} [Fact q.Prime] [NeZero N] (hq : 2 * N < q) (x y : RLin q N) :
    FormalCircuit q (RLin q N) where
  main := ringMul x y
  Assumptions n := (∀ i, (x i).DependsBelow n) ∧ ∀ i, (y i).DependsBelow n
  Spec n env := ((ringMul x y).output n).eval env = x.eval env * y.eval env
  next_eq n := next_batch _ _ _ _ n
  sound n env _ h := ringMul_sound x y n hq env (by rwa [rows_ringMul] at h)
  complete n env ha _ := ⟨agreesOutside_batch _ _ _ _ n env, by
    rw [rows_ringMul]; exact ringMul_complete x y n ha.1 ha.2 env⟩
  rows_depend n ha := by
    rw [rows_ringMul, width_ringMul]
    exact ringMulRows_depends x y n ha.1 ha.2

end ProtogaLattice.Exec.Circuit
