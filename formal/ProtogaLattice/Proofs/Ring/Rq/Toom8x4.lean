import ProtogaLattice.Foundations.Ring.Rq.Toom8x4
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Algebra.Polynomial.Degree.Lemmas

/-!
# The Toom-8 × Toom-4 ring dot product is the sum of the ring products

Rust's `Toom8Products::value` (`crates/pgl-arith/src/rq/toom.rs`) interpolates the 15 by 7 summed
lanes of each half of `X^64 + 1`, folds each half back and joins the halves.
`Foundations.Ring.Rq.Toom8x4` models the words and the lanes.

* `projEval d c (u, v)` is the homogeneous evaluation `∑_k c_k u^k v^{d−k}`. It is multiplicative
  on convolutions (`projEval_conv`), and `lagrangeInv pts`, the matrix of `build_inverse`, recovers
  the coefficients from the values at points with nonzero pairwise determinants
  (`projLagrange_recover`).
* `toom8x4Eval` evaluates a half of 32 coefficients as eight blocks of four, the blocks' lanes at
  15 points and the result at 7. `toom8x4Interp` interpolates a 15 by 7 grid back.
  `toom8x4_conv32`: the interpolation of the summed pointwise products is the sum of the
  convolutions of 32 coefficients.
* `toom8Pts` and `toom4Pts` are `POINTS_8` and `POINTS_4`, with nonzero pairwise determinants
  modulo `q` (`toom8Pts_det_ne_zero`, `toom4Pts_det_ne_zero`). `toom8x4_crt_dot_eq_sum_mul`:
  coefficient `k` of `∑_c a_c * b_c` in `RqC` is the join of the halves at `±r`, each the fold back
  of the interpolated grid of summed pointwise products.
* `pairShift0_cast`, `pairShift_cast`, `projEval_rev` and `evalToom4_cast`: the words of
  `pair_shift_0`, `pair_shift<S>`, the reversed blocks and `eval_toom4` are those evaluations
  modulo `q`.
* `Toom8HalfAccum σ a b sched` states that the 105 lanes of the half at `σ` accumulate, in any
  `LazySched` order, products of `u64` words congruent to the operands' evaluations.
  `toom8x4_crt_dot_eq_sum_mul_sched`: for at most `toom8MaxProducts` ring products, the join of
  the halves' interpolated `foldWide` residues is coefficient `k` of `∑_c a_c * b_c`.
-/

namespace ProtogaLattice.Exec.Toom8x4

open Finset Polynomial ProtogaLattice.Params

/-! ## Projective evaluation and Lagrange interpolation (`build_inverse`) -/

section ProjectiveToom

variable {K : Type*} [CommRing K]

/-- Homogeneous evaluation of a degree-`d` polynomial `c : ℕ → K` at projective point `(u, v)`:
`∑_{k=0}^d c_k * u^k * v^(d - k)`. -/
def projEval (d : ℕ) (c : ℕ → K) (pt : K × K) : K :=
  ∑ k ∈ range (d + 1), c k * pt.1 ^ k * pt.2 ^ (d - k)

theorem projEval_add (d : ℕ) (a b : ℕ → K) (pt : K × K) :
    projEval d (fun k => a k + b k) pt = projEval d a pt + projEval d b pt := by
  unfold projEval
  rw [← sum_add_distrib]
  exact sum_congr rfl fun k _ => by ring

theorem projEval_sum {ι : Type*} (s : Finset ι) (d : ℕ) (a : ι → ℕ → K) (pt : K × K) :
    projEval d (fun k => ∑ c ∈ s, a c k) pt = ∑ c ∈ s, projEval d (a c) pt := by
  unfold projEval
  rw [sum_comm]
  refine sum_congr rfl fun k _ => ?_
  rw [sum_mul, sum_mul]

/-- Projective evaluation is multiplicative on linear convolutions:
evaluating `convN (d + 1) a b` as a degree-`2d` polynomial at `(u, v)` equals
`projEval d a (u, v) * projEval d b (u, v)`. -/
theorem projEval_conv (d : ℕ) (a b : ℕ → K) (pt : K × K) :
    projEval (2 * d) (convN (d + 1) a b) pt = projEval d a pt * projEval d b pt := by
  unfold projEval convN
  rw [sum_mul]
  have hrhs : ∑ i ∈ range (d + 1), a i * pt.1 ^ i * pt.2 ^ (d - i) *
      ∑ j ∈ range (d + 1), b j * pt.1 ^ j * pt.2 ^ (d - j) =
      ∑ i ∈ range (d + 1), ∑ j ∈ range (d + 1),
        a i * b j * pt.1 ^ (i + j) * pt.2 ^ (2 * d - (i + j)) := by
    refine sum_congr rfl fun i hi => ?_
    rw [mul_sum]
    refine sum_congr rfl fun j hj => ?_
    have hi' : i ≤ d := Nat.lt_succ_iff.mp (mem_range.mp hi)
    have hj' : j ≤ d := Nat.lt_succ_iff.mp (mem_range.mp hj)
    have hsub : (d - i) + (d - j) = 2 * d - (i + j) := by omega
    rw [pow_add, ← hsub, pow_add]
    ring
  rw [hrhs]
  have hlhs : ∑ k ∈ range (2 * d + 1),
      (∑ i ∈ range (d + 1), ∑ j ∈ range (d + 1), if i + j = k then a i * b j else 0) *
        pt.1 ^ k * pt.2 ^ (2 * d - k) =
      ∑ i ∈ range (d + 1), ∑ j ∈ range (d + 1),
        ∑ k ∈ range (2 * d + 1),
          (if i + j = k then a i * b j * pt.1 ^ k * pt.2 ^ (2 * d - k) else 0) := by
    have h1 : ∀ k ∈ range (2 * d + 1),
        (∑ i ∈ range (d + 1), ∑ j ∈ range (d + 1), if i + j = k then a i * b j else 0) *
          pt.1 ^ k * pt.2 ^ (2 * d - k) =
        ∑ i ∈ range (d + 1), ∑ j ∈ range (d + 1),
          if i + j = k then a i * b j * pt.1 ^ k * pt.2 ^ (2 * d - k) else 0 := by
      intro k _
      rw [sum_mul, sum_mul]
      refine sum_congr rfl fun i _ => ?_
      rw [sum_mul, sum_mul]
      refine sum_congr rfl fun j _ => by split_ifs <;> ring
    rw [sum_congr rfl h1, sum_comm]
    refine sum_congr rfl fun i _ => sum_comm
  rw [hlhs]
  refine sum_congr rfl fun i hi => sum_congr rfl fun j hj => ?_
  have hi' : i ≤ d := Nat.lt_succ_iff.mp (mem_range.mp hi)
  have hj' : j ≤ d := Nat.lt_succ_iff.mp (mem_range.mp hj)
  have hmem : i + j ∈ range (2 * d + 1) := mem_range.mpr (by omega)
  rw [sum_ite_eq (range (2 * d + 1)) (i + j)]
  simp [hmem]

/-- The unnormalized projective Lagrange basis polynomial for subset `S`:
`∏ j ∈ S, (b_j * X - a_j)`, matching the inner loop of `toom.rs`'s `build_inverse`. -/
noncomputable def lagrangeNumPoly {ι : Type*} (S : Finset ι) (pts : ι → K × K) : K[X] :=
  ∏ j ∈ S, (C (pts j).2 * X - C (pts j).1)

theorem lagrangeNumPoly_natDegree_le {ι : Type*} (S : Finset ι) (pts : ι → K × K) :
    (lagrangeNumPoly S pts).natDegree ≤ S.card := by
  classical
  induction S using Finset.induction_on with
  | empty => simp [lagrangeNumPoly]
  | insert a S ha ih =>
      unfold lagrangeNumPoly
      rw [prod_insert ha, card_insert_of_notMem ha]
      have hlin : (C (pts a).2 * X - C (pts a).1).natDegree ≤ 1 := by
        refine (natDegree_sub_le _ _).trans (max_le ?_ (by simp))
        exact (natDegree_mul_le).trans (by simp [natDegree_C, natDegree_X_le])
      exact (natDegree_mul_le).trans (Nat.add_le_add hlin ih |>.trans_eq (Nat.add_comm _ _))

/-- Homogeneous evaluation of `lagrangeNumPoly S pts` at `(u, v)` equals the exact product
`∏ j ∈ S, (b_j * u - a_j * v)`. -/
theorem projEval_lagrangeNumPoly {ι : Type*} (S : Finset ι) (pts : ι → K × K) (pt : K × K) :
    projEval S.card (fun k => (lagrangeNumPoly S pts).coeff k) pt =
      ∏ j ∈ S, ((pts j).2 * pt.1 - (pts j).1 * pt.2) := by
  classical
  induction S using Finset.induction_on with
  | empty => simp [projEval, lagrangeNumPoly]
  | insert a S ha ih =>
      set p := lagrangeNumPoly S pts
      set d := S.card
      have hdeg : p.natDegree ≤ d := lagrangeNumPoly_natDegree_le S pts
      have hp_top : p.coeff (d + 1) = 0 := coeff_eq_zero_of_natDegree_lt (by omega)
      have hprod : lagrangeNumPoly (insert a S) pts = (C (pts a).2 * X - C (pts a).1) * p := by
        unfold lagrangeNumPoly
        rw [prod_insert ha]
        rfl
      rw [card_insert_of_notMem ha, prod_insert ha, ← ih]
      unfold projEval
      have hcoeff : ∀ k : ℕ, ((C (pts a).2 * X - C (pts a).1) * p).coeff k =
          (pts a).2 * (if k = 0 then 0 else p.coeff (k - 1)) - (pts a).1 * p.coeff k := by
        intro k
        rw [sub_mul, coeff_sub, mul_assoc, coeff_C_mul, coeff_X_mul_zero_or_pred, coeff_C_mul]
      rw [hprod]
      have hrew : ∑ k ∈ range (d + 1 + 1),
          ((C (pts a).2 * X - C (pts a).1) * p).coeff k * pt.1 ^ k * pt.2 ^ (d + 1 - k) =
          (∑ k ∈ range (d + 1 + 1),
            (pts a).2 * (if k = 0 then 0 else p.coeff (k - 1)) * pt.1 ^ k * pt.2 ^ (d + 1 - k)) -
          (∑ k ∈ range (d + 1 + 1),
            (pts a).1 * p.coeff k * pt.1 ^ k * pt.2 ^ (d + 1 - k)) := by
        rw [← sum_sub_distrib]
        refine sum_congr rfl fun k _ => ?_
        rw [hcoeff k]; ring
      rw [hrew]
      have hfirst : ∑ k ∈ range (d + 1 + 1),
          (pts a).2 * (if k = 0 then 0 else p.coeff (k - 1)) * pt.1 ^ k * pt.2 ^ (d + 1 - k) =
          (pts a).2 * pt.1 * ∑ k ∈ range (d + 1), p.coeff k * pt.1 ^ k * pt.2 ^ (d - k) := by
        rw [sum_range_succ', mul_sum]
        simp only [ite_true, mul_zero, zero_mul, add_zero, Nat.add_eq_zero_iff, one_ne_zero,
          and_false, ite_false, Nat.add_sub_cancel]
        refine sum_congr rfl fun k _ => ?_
        rw [show d + 1 - (k + 1) = d - k by omega, pow_succ]; ring
      have hsecond : ∑ k ∈ range (d + 1 + 1),
          (pts a).1 * p.coeff k * pt.1 ^ k * pt.2 ^ (d + 1 - k) =
          (pts a).1 * pt.2 * ∑ k ∈ range (d + 1), p.coeff k * pt.1 ^ k * pt.2 ^ (d - k) := by
        rw [sum_range_succ, hp_top, mul_zero, zero_mul, zero_mul, add_zero, mul_sum]
        refine sum_congr rfl fun k hk => ?_
        have hk' : k ≤ d := Nat.lt_succ_iff.mp (mem_range.mp hk)
        have hsub : d + 1 - k = (d - k) + 1 := by omega
        rw [hsub, pow_succ]; ring
      rw [hfirst, hsecond]
      ring
where
  coeff_X_mul_zero_or_pred (q : K[X]) (k : ℕ) :
      (X * q).coeff k = if k = 0 then 0 else q.coeff (k - 1) := by
    cases k with
    | zero => simp
    | succ k => simp

end ProjectiveToom

section FieldLagrange

variable {K : Type*} [Field K]

/-- Projective Vandermonde evaluation matrix `V_{i, k} = u_i^k * v_i^(M - 1 - k)`. -/
def projVandermonde {M : ℕ} (pts : Fin M → K × K) : Matrix (Fin M) (Fin M) K :=
  fun i k => (pts i).1 ^ k.val * (pts i).2 ^ (M - 1 - k.val)

/-- Projective Lagrange denominator `∏_{j ≠ i} (b_j * u_i - a_j * v_i)` (`build_inverse` in `toom.rs`). -/
def lagrangeDenom {M : ℕ} (pts : Fin M → K × K) (i : Fin M) : K :=
  ∏ j ∈ univ.erase i, ((pts j).2 * (pts i).1 - (pts j).1 * (pts i).2)

/-- Projective Lagrange inverse matrix `build_inverse(pts)` (`toom.rs`). -/
noncomputable def lagrangeInv {M : ℕ} (pts : Fin M → K × K) : Matrix (Fin M) (Fin M) K :=
  fun k i => (lagrangeNumPoly (univ.erase i) pts).coeff k.val * (lagrangeDenom pts i)⁻¹

/-- `V * lagrangeInv = 1` whenever all pairwise projective determinants are nonzero. -/
theorem projVandermonde_mul_lagrangeInv {M : ℕ} (hM : 0 < M) (pts : Fin M → K × K)
    (hdet : ∀ i j : Fin M, i ≠ j → (pts j).2 * (pts i).1 - (pts j).1 * (pts i).2 ≠ 0) :
    projVandermonde pts * lagrangeInv pts = 1 := by
  ext m i
  rw [Matrix.mul_apply, Matrix.one_apply]
  have hcard : (univ.erase i : Finset (Fin M)).card = M - 1 := by
    rw [card_erase_of_mem (mem_univ i), card_univ, Fintype.card_fin]
  have hsum : ∑ k : Fin M, projVandermonde pts m k * lagrangeInv pts k i =
      projEval (univ.erase i).card (fun k => (lagrangeNumPoly (univ.erase i) pts).coeff k) (pts m) *
        (lagrangeDenom pts i)⁻¹ := by
    unfold projEval projVandermonde lagrangeInv
    have hM1 : M - 1 + 1 = M := Nat.sub_add_cancel hM
    rw [hcard, hM1, sum_mul, ← Fin.sum_univ_eq_sum_range]
    refine sum_congr rfl fun k _ => by ring
  rw [hsum, projEval_lagrangeNumPoly]
  by_cases hmi : m = i
  · subst hmi
    have hne : lagrangeDenom pts m ≠ 0 := by
      unfold lagrangeDenom
      exact prod_ne_zero_iff.mpr fun j hj => hdet m j (ne_of_mem_erase hj).symm
    change lagrangeDenom pts m * (lagrangeDenom pts m)⁻¹ = if m = m then 1 else 0
    simp [mul_inv_cancel₀ hne]
  · have hmem : m ∈ univ.erase i := mem_erase.mpr ⟨hmi, mem_univ m⟩
    have hzero : ∏ j ∈ univ.erase i, ((pts j).2 * (pts m).1 - (pts j).1 * (pts m).2) = 0 := by
      refine prod_eq_zero hmem ?_
      ring
    simp [hmi, hzero]

/-- `lagrangeInv * V = 1` (by square-matrix commutativity of inverses over a field). -/
theorem lagrangeInv_mul_projVandermonde {M : ℕ} (hM : 0 < M) (pts : Fin M → K × K)
    (hdet : ∀ i j : Fin M, i ≠ j → (pts j).2 * (pts i).1 - (pts j).1 * (pts i).2 ≠ 0) :
    lagrangeInv pts * projVandermonde pts = 1 :=
  mul_eq_one_comm.mp (projVandermonde_mul_lagrangeInv hM pts hdet)

/-- Exact coefficient recovery by `lagrangeInv`: interpolating `projEval (M - 1) c` at `pts`
recovers `c k` for every `k < M`. -/
theorem projLagrange_recover {M : ℕ} (hM : 0 < M) (pts : Fin M → K × K)
    (hdet : ∀ i j : Fin M, i ≠ j → (pts j).2 * (pts i).1 - (pts j).1 * (pts i).2 ≠ 0)
    (c : ℕ → K) (k : Fin M) :
    ∑ i : Fin M, lagrangeInv pts k i * projEval (M - 1) c (pts i) = c k.val := by
  have hmul := lagrangeInv_mul_projVandermonde hM pts hdet
  have hM1 : M - 1 + 1 = M := Nat.sub_add_cancel hM
  have h1 : ∀ i : Fin M, projEval (M - 1) c (pts i) =
      ∑ r : Fin M, c r.val * projVandermonde pts i r := by
    intro i
    unfold projEval projVandermonde
    rw [hM1, ← Fin.sum_univ_eq_sum_range]
    refine sum_congr rfl fun r _ => by ring
  simp_rw [h1, mul_sum]
  rw [sum_comm]
  have h2 : ∀ r : Fin M,
      ∑ i : Fin M, lagrangeInv pts k i * (c r.val * projVandermonde pts i r) =
        c r.val * (lagrangeInv pts * projVandermonde pts) k r := by
    intro r
    rw [Matrix.mul_apply, mul_sum]
    refine sum_congr rfl fun i _ => by ring
  simp_rw [h2, hmul, Matrix.one_apply]
  simp

/-! ## The Toom-8 × Toom-4 convolution of 32 coefficients -/

/-- Generic 2D Toom-8 × Toom-4 evaluation of a 32-coefficient half `h : ℕ → K` at grid point `(i, p)`:
evaluate each of the 4 block lanes of length 8 at `pts8 i`, then evaluate the resulting 4-word
vector at `pts4 p`. Matches `prepare_half` in `toom.rs`. -/
def toom8x4Eval (pts8 : Fin 15 → K × K) (pts4 : Fin 7 → K × K)
    (h : ℕ → K) (i : Fin 15) (p : Fin 7) : K :=
  projEval 3 (fun k => projEval 7 (fun j => h (4 * j + k)) (pts8 i)) (pts4 p)

/-- Generic 2D Toom-8 × Toom-4 interpolation of an accumulated 15×7 product grid `grid : Fin 15 → Fin 7 → K`
into a 63-slot polynomial `ℕ → K`. Matches `Toom8Products::value` (`toom.rs`). -/
noncomputable def toom8x4Interp (pts8 : Fin 15 → K × K) (pts4 : Fin 7 → K × K)
    (grid : Fin 15 → Fin 7 → K) (n : ℕ) : K :=
  let block : Fin 15 → Fin 7 → K := fun i t =>
    ∑ p : Fin 7, lagrangeInv pts4 t p * grid i p
  let coeff : Fin 15 → Fin 7 → K := fun j t =>
    ∑ i : Fin 15, lagrangeInv pts8 j i * block i t
  ∑ t : Fin 7, ∑ j : Fin 15, if 4 * j.val + t.val = n then coeff j t else 0

/-- Exact algebraic correctness of 2D Toom-8 × Toom-4 on a finite sum of 32-coefficient
convolutions over any field `K` where `pts8` and `pts4` have pairwise nonvanishing determinants. -/
theorem toom8x4_conv32 {ι : Type*} (s : Finset ι)
    (pts8 : Fin 15 → K × K) (pts4 : Fin 7 → K × K)
    (hdet8 : ∀ i j : Fin 15, i ≠ j → (pts8 j).2 * (pts8 i).1 - (pts8 j).1 * (pts8 i).2 ≠ 0)
    (hdet4 : ∀ i j : Fin 7, i ≠ j → (pts4 j).2 * (pts4 i).1 - (pts4 j).1 * (pts4 i).2 ≠ 0)
    (a b : ι → ℕ → K) (n : ℕ) :
    toom8x4Interp pts8 pts4
        (fun i p => ∑ c ∈ s, toom8x4Eval pts8 pts4 (a c) i p * toom8x4Eval pts8 pts4 (b c) i p) n =
      ∑ c ∈ s, convN 32 (a c) (b c) n := by
  let blkA (c : ι) (i : Fin 15) (k : ℕ) : K := projEval 7 (fun j => a c (4 * j + k)) (pts8 i)
  let blkB (c : ι) (i : Fin 15) (k : ℕ) : K := projEval 7 (fun j => b c (4 * j + k)) (pts8 i)
  have hgrid : ∀ i : Fin 15, ∀ p : Fin 7,
      (∑ c ∈ s, toom8x4Eval pts8 pts4 (a c) i p * toom8x4Eval pts8 pts4 (b c) i p) =
      projEval 6 (fun t => ∑ c ∈ s, convN 4 (blkA c i) (blkB c i) t) (pts4 p) := by
    intro i p
    rw [projEval_sum]
    refine sum_congr rfl fun c _ => ?_
    exact (projEval_conv 3 (blkA c i) (blkB c i) (pts4 p)).symm
  have hblock : ∀ i : Fin 15, ∀ t : Fin 7,
      (∑ p : Fin 7, lagrangeInv pts4 t p *
        ∑ c ∈ s, toom8x4Eval pts8 pts4 (a c) i p * toom8x4Eval pts8 pts4 (b c) i p) =
      projEval 14 (fun j => ∑ c ∈ s, ∑ k1 ∈ range 4, ∑ k2 ∈ range 4,
        if k1 + k2 = t.val then convN 8 (fun u => a c (4 * u + k1)) (fun v => b c (4 * v + k2)) j
        else 0) (pts8 i) := by
    intro i t
    simp_rw [hgrid i]
    rw [projLagrange_recover (by norm_num) pts4 hdet4 _ t]
    rw [projEval_sum]
    refine sum_congr rfl fun c _ => ?_
    unfold convN
    rw [projEval_sum]
    refine sum_congr rfl fun k1 _ => ?_
    rw [projEval_sum]
    refine sum_congr rfl fun k2 _ => ?_
    by_cases hk : k1 + k2 = t.val
    · simp only [hk, ite_true]
      exact (projEval_conv 7 (fun u => a c (4 * u + k1)) (fun v => b c (4 * v + k2)) (pts8 i)).symm
    · simp only [hk, ite_false]
      unfold projEval
      simp
  have hcoeff : ∀ j : Fin 15, ∀ t : Fin 7,
      (∑ i : Fin 15, lagrangeInv pts8 j i *
        ∑ p : Fin 7, lagrangeInv pts4 t p *
          ∑ c ∈ s, toom8x4Eval pts8 pts4 (a c) i p * toom8x4Eval pts8 pts4 (b c) i p) =
      ∑ c ∈ s, ∑ k1 ∈ range 4, ∑ k2 ∈ range 4,
        if k1 + k2 = t.val then convN 8 (fun u => a c (4 * u + k1)) (fun v => b c (4 * v + k2)) j.val
        else 0 := by
    intro j t
    simp_rw [hblock _ t]
    exact projLagrange_recover (by norm_num) pts8 hdet8 _ j
  unfold toom8x4Interp
  dsimp only
  simp_rw [hcoeff]
  have hswap : ∀ c : ι,
      ∑ t : Fin 7, ∑ j : Fin 15,
        (if 4 * j.val + t.val = n then
          ∑ k1 ∈ range 4, ∑ k2 ∈ range 4,
            if k1 + k2 = t.val then
              convN 8 (fun u => a c (4 * u + k1)) (fun v => b c (4 * v + k2)) j.val
            else 0
        else 0) =
      convN 32 (a c) (b c) n := by
    intro c
    have hsplit32 : ∀ f : ℕ → K, ∑ I ∈ range 32, f I =
        ∑ u ∈ range 8, ∑ k ∈ range 4, f (4 * u + k) := by
      intro f
      have : ∀ m : ℕ, ∑ I ∈ range (4 * m), f I = ∑ u ∈ range m, ∑ k ∈ range 4, f (4 * u + k) := by
        intro m
        induction m with
        | zero => simp
        | succ m ih =>
            rw [show 4 * (m + 1) = 4 * m + 4 by ring, sum_range_add, ih, ← sum_range_succ]
      exact this 8
    have hlhs : ∑ t : Fin 7, ∑ j : Fin 15,
        (if 4 * j.val + t.val = n then
          ∑ k1 ∈ range 4, ∑ k2 ∈ range 4,
            if k1 + k2 = t.val then
              convN 8 (fun u => a c (4 * u + k1)) (fun v => b c (4 * v + k2)) j.val
            else 0
        else 0) =
        ∑ u ∈ range 8, ∑ k1 ∈ range 4, ∑ v ∈ range 8, ∑ k2 ∈ range 4,
          if 4 * u + k1 + (4 * v + k2) = n then a c (4 * u + k1) * b c (4 * v + k2) else 0 := by
      have hpush1 : ∀ t : Fin 7, ∀ j : Fin 15,
          (if 4 * j.val + t.val = n then
            ∑ k1 ∈ range 4, ∑ k2 ∈ range 4,
              if k1 + k2 = t.val then
                convN 8 (fun u => a c (4 * u + k1)) (fun v => b c (4 * v + k2)) j.val
              else 0
          else 0) =
          ∑ k1 ∈ range 4, ∑ k2 ∈ range 4, ∑ u ∈ range 8, ∑ v ∈ range 8,
            if 4 * j.val + t.val = n ∧ k1 + k2 = t.val ∧ u + v = j.val then
              a c (4 * u + k1) * b c (4 * v + k2)
            else 0 := by
        intro t j
        unfold convN
        split_ifs with hn
        · refine sum_congr rfl fun k1 _ => sum_congr rfl fun k2 _ => ?_
          split_ifs with hk
          · refine sum_congr rfl fun u _ => sum_congr rfl fun v _ => ?_
            split_ifs <;> simp_all
          · simp [hk]
        · simp [hn]
      simp_rw [hpush1]
      rw [sum_comm]
      have hcomm2 :
          (∑ j : Fin 15, ∑ t : Fin 7, ∑ k1 ∈ range 4, ∑ k2 ∈ range 4, ∑ u ∈ range 8, ∑ v ∈ range 8,
            if 4 * j.val + t.val = n ∧ k1 + k2 = t.val ∧ u + v = j.val then
              a c (4 * u + k1) * b c (4 * v + k2)
            else 0) =
          ∑ k1 ∈ range 4, ∑ u ∈ range 8, ∑ v ∈ range 8, ∑ k2 ∈ range 4,
            ∑ j : Fin 15, ∑ t : Fin 7,
              if 4 * j.val + t.val = n ∧ k1 + k2 = t.val ∧ u + v = j.val then
                a c (4 * u + k1) * b c (4 * v + k2)
              else 0 := by
        have step1 : ∀ j : Fin 15,
            (∑ t : Fin 7, ∑ k1 ∈ range 4, ∑ k2 ∈ range 4, ∑ u ∈ range 8, ∑ v ∈ range 8,
              if 4 * j.val + t.val = n ∧ k1 + k2 = t.val ∧ u + v = j.val then
                a c (4 * u + k1) * b c (4 * v + k2)
              else 0) =
            ∑ k1 ∈ range 4, ∑ k2 ∈ range 4, ∑ u ∈ range 8, ∑ v ∈ range 8, ∑ t : Fin 7,
              if 4 * j.val + t.val = n ∧ k1 + k2 = t.val ∧ u + v = j.val then
                a c (4 * u + k1) * b c (4 * v + k2)
              else 0 := by
          intro j
          rw [sum_comm]; refine sum_congr rfl fun k1 _ => ?_
          rw [sum_comm]; refine sum_congr rfl fun k2 _ => ?_
          rw [sum_comm]; refine sum_congr rfl fun u _ => sum_comm
        simp_rw [step1]
        rw [sum_comm]; refine sum_congr rfl fun k1 _ => ?_
        rw [sum_comm]
        have step2 : ∀ k2 ∈ range 4,
            (∑ j : Fin 15, ∑ u ∈ range 8, ∑ v ∈ range 8, ∑ t : Fin 7,
              if 4 * j.val + t.val = n ∧ k1 + k2 = t.val ∧ u + v = j.val then
                a c (4 * u + k1) * b c (4 * v + k2)
              else 0) =
            ∑ u ∈ range 8, ∑ v ∈ range 8, ∑ j : Fin 15, ∑ t : Fin 7,
              if 4 * j.val + t.val = n ∧ k1 + k2 = t.val ∧ u + v = j.val then
                a c (4 * u + k1) * b c (4 * v + k2)
              else 0 := by
          intro k2 _
          rw [sum_comm]; refine sum_congr rfl fun u _ => sum_comm
        rw [sum_congr rfl step2, sum_comm]
        refine sum_congr rfl fun u _ => sum_comm
      rw [hcomm2, sum_comm]
      refine sum_congr rfl fun u hu => sum_congr rfl fun k1 hk1 =>
        sum_congr rfl fun v hv => sum_congr rfl fun k2 hk2 => ?_
      have hu' : u < 8 := mem_range.mp hu
      have hv' : v < 8 := mem_range.mp hv
      have hk1' : k1 < 4 := mem_range.mp hk1
      have hk2' : k2 < 4 := mem_range.mp hk2
      let j0 : Fin 15 := ⟨u + v, by omega⟩
      let t0 : Fin 7 := ⟨k1 + k2, by omega⟩
      rw [sum_eq_single j0]
      · rw [sum_eq_single t0]
        · simp only [j0, t0, and_true]
          have heq : (4 * (u + v) + (k1 + k2) = n) ↔ (4 * u + k1 + (4 * v + k2) = n) := by omega
          simp [heq]
        · intro t _ ht
          have hne : k1 + k2 ≠ t.val := fun h => ht (Fin.ext h.symm)
          simp [hne]
        · intro h; exact absurd (mem_univ t0) h
      · intro j _ hj
        refine sum_eq_zero fun t _ => ?_
        have hne : u + v ≠ j.val := fun h => hj (Fin.ext h.symm)
        simp [hne]
      · intro h; exact absurd (mem_univ j0) h
    rw [hlhs]
    unfold convN
    rw [hsplit32]
    refine sum_congr rfl fun u _ => sum_congr rfl fun k1 _ => ?_
    rw [hsplit32]
  have houter :
      (∑ t : Fin 7, ∑ j : Fin 15,
        if 4 * j.val + t.val = n then
          ∑ c ∈ s, ∑ k1 ∈ range 4, ∑ k2 ∈ range 4,
            if k1 + k2 = t.val then
              convN 8 (fun u => a c (4 * u + k1)) (fun v => b c (4 * v + k2)) j.val
            else 0
        else 0) =
      ∑ c ∈ s, ∑ t : Fin 7, ∑ j : Fin 15,
        if 4 * j.val + t.val = n then
          ∑ k1 ∈ range 4, ∑ k2 ∈ range 4,
            if k1 + k2 = t.val then
              convN 8 (fun u => a c (4 * u + k1)) (fun v => b c (4 * v + k2)) j.val
            else 0
        else 0 := by
    have h1 : ∀ t : Fin 7,
        (∑ j : Fin 15, if 4 * j.val + t.val = n then
          ∑ c ∈ s, ∑ k1 ∈ range 4, ∑ k2 ∈ range 4,
            if k1 + k2 = t.val then
              convN 8 (fun u => a c (4 * u + k1)) (fun v => b c (4 * v + k2)) j.val
            else 0
        else 0) =
        ∑ c ∈ s, ∑ j : Fin 15, if 4 * j.val + t.val = n then
          ∑ k1 ∈ range 4, ∑ k2 ∈ range 4,
            if k1 + k2 = t.val then
              convN 8 (fun u => a c (4 * u + k1)) (fun v => b c (4 * v + k2)) j.val
            else 0
        else 0 := by
      intro t
      have hite : ∀ j : Fin 15,
          (if 4 * j.val + t.val = n then
            ∑ c ∈ s, ∑ k1 ∈ range 4, ∑ k2 ∈ range 4,
              if k1 + k2 = t.val then
                convN 8 (fun u => a c (4 * u + k1)) (fun v => b c (4 * v + k2)) j.val
              else 0
          else 0) =
          ∑ c ∈ s, if 4 * j.val + t.val = n then
            ∑ k1 ∈ range 4, ∑ k2 ∈ range 4,
              if k1 + k2 = t.val then
                convN 8 (fun u => a c (4 * u + k1)) (fun v => b c (4 * v + k2)) j.val
              else 0
          else 0 := fun j => by split_ifs <;> simp
      simp_rw [hite]
      exact sum_comm
    simp_rw [h1]
    exact sum_comm
  rw [houter]
  exact sum_congr rfl fun c _ => hswap c

end FieldLagrange

/-! ## v1: `POINTS_8`, `POINTS_4` and the join of the halves -/

/-- `POINTS_8`, the 15 Toom-8 projective evaluation points of `toom.rs`. -/
def toom8Pts : Fin 15 → ZMod v1Modulus × ZMod v1Modulus
  | ⟨0, _⟩  => (0, 1)
  | ⟨1, _⟩  => (1, 0)
  | ⟨2, _⟩  => (1, 1)
  | ⟨3, _⟩  => (-1, 1)
  | ⟨4, _⟩  => (2, 1)
  | ⟨5, _⟩  => (-2, 1)
  | ⟨6, _⟩  => (4, 1)
  | ⟨7, _⟩  => (-4, 1)
  | ⟨8, _⟩  => (8, 1)
  | ⟨9, _⟩  => (-8, 1)
  | ⟨10, _⟩ => (1, 2)
  | ⟨11, _⟩ => (1, -2)
  | ⟨12, _⟩ => (1, 4)
  | ⟨13, _⟩ => (1, -4)
  | ⟨14, _⟩ => (1, 8)

/-- `POINTS_4`, the 7 Toom-4 projective evaluation points of `toom.rs`. -/
def toom4Pts : Fin 7 → ZMod v1Modulus × ZMod v1Modulus
  | ⟨0, _⟩ => (0, 1)
  | ⟨1, _⟩ => (1, 0)
  | ⟨2, _⟩ => (1, 1)
  | ⟨3, _⟩ => (-1, 1)
  | ⟨4, _⟩ => (2, 1)
  | ⟨5, _⟩ => (-2, 1)
  | ⟨6, _⟩ => (1, 2)

/-- All `15 × 14` distinct pairs of `POINTS_8` have nonvanishing projective determinant in `F_q`. -/
theorem toom8Pts_det_ne_zero (i j : Fin 15) (hne : i ≠ j) :
    (toom8Pts j).2 * (toom8Pts i).1 - (toom8Pts j).1 * (toom8Pts i).2 ≠ 0 := by
  fin_cases i <;> fin_cases j <;> simp_all [toom8Pts] <;> decide

/-- All `7 × 6` distinct pairs of `POINTS_4` have nonvanishing projective determinant in `F_q`. -/
theorem toom4Pts_det_ne_zero (i j : Fin 7) (hne : i ≠ j) :
    (toom4Pts j).2 * (toom4Pts i).1 - (toom4Pts j).1 * (toom4Pts i).2 ≠ 0 := by
  fin_cases i <;> fin_cases j <;> simp_all [toom4Pts] <;> decide

/-- End-to-end algebraic correctness of `toom.rs` over `R_q = Z_q[X]/(X^64 + 1)`:
for any finite sum of ring products `∑ c ∈ s, a c * b c`, halving modulo `X^32 ± r`,
evaluating via 2D Toom-8 × Toom-4 at `toom8Pts × toom4Pts`, multiplying pointwise and
accumulating over `s`, interpolating via `lagrangeInv toom4Pts` and `lagrangeInv toom8Pts`,
folding back by `X^32 = ±r`, and CRT-joining via `crtHalf` and `crtHalfOverR` produces the
exact coefficient `(∑ c ∈ s, a c * b c).zcoeff k` for every `k : Fin 64`. -/
theorem toom8x4_crt_dot_eq_sum_mul {ι : Type*} (s : Finset ι)
    (a b : ι → RqC v1Modulus 64) (k : Fin 64) :
    (∑ c ∈ s, a c * b c).zcoeff k =
      crtJoin 32 (toZ crtHalf) (toZ crtHalfOverR)
        (foldBack 32 (toZ crtR) (toom8x4Interp toom8Pts toom4Pts fun i p =>
          ∑ c ∈ s,
            toom8x4Eval toom8Pts toom4Pts (halveN 32 (toZ crtR) (zseq (a c))) i p *
            toom8x4Eval toom8Pts toom4Pts (halveN 32 (toZ crtR) (zseq (b c))) i p))
        (foldBack 32 (-toZ crtR) (toom8x4Interp toom8Pts toom4Pts fun i p =>
          ∑ c ∈ s,
            toom8x4Eval toom8Pts toom4Pts (halveN 32 (-toZ crtR) (zseq (a c))) i p *
            toom8x4Eval toom8Pts toom4Pts (halveN 32 (-toZ crtR) (zseq (b c))) i p)) k := by
  have hhalf : ∀ σ : ZMod v1Modulus, σ * σ = -1 → ∀ m < 32,
      foldBack 32 σ (toom8x4Interp toom8Pts toom4Pts fun i p =>
          ∑ c ∈ s,
            toom8x4Eval toom8Pts toom4Pts (halveN 32 σ (zseq (a c))) i p *
            toom8x4Eval toom8Pts toom4Pts (halveN 32 σ (zseq (b c))) i p) m =
        halveN 32 σ (fun t => ∑ c ∈ s, negaN 64 (zseq (a c)) (zseq (b c)) t) m := by
    intro σ hσ m hm
    have hfun : (toom8x4Interp toom8Pts toom4Pts fun i p =>
          ∑ c ∈ s,
            toom8x4Eval toom8Pts toom4Pts (halveN 32 σ (zseq (a c))) i p *
            toom8x4Eval toom8Pts toom4Pts (halveN 32 σ (zseq (b c))) i p) =
        fun n => ∑ c ∈ s, convN 32 (halveN 32 σ (zseq (a c))) (halveN 32 σ (zseq (b c))) n := by
      funext n
      exact toom8x4_conv32 s toom8Pts toom4Pts toom8Pts_det_ne_zero toom4Pts_det_ne_zero
        (fun c => halveN 32 σ (zseq (a c))) (fun c => halveN 32 σ (zseq (b c))) n
    rw [hfun, foldBack_sum, halveN_sum]
    exact sum_congr rfl fun c _ => (negaN_halve σ hσ (zseq (a c)) (zseq (b c)) hm).symm
  rw [zcoeff_sum, Finset.sum_apply]
  have hz : ∑ c ∈ s, (a c * b c).zcoeff k = ∑ c ∈ s, negaN 64 (zseq (a c)) (zseq (b c)) k.val :=
    sum_congr rfl fun c _ => zcoeff_mul_negaN (a c) (b c) k
  rw [hz]
  exact (crtJoin_halve (toZ crtR) (toZ crtHalf) (toZ crtHalfOverR)
    two_mul_crtHalf two_mul_crtR_mul_crtHalfOverR
    (fun t => ∑ c ∈ s, negaN 64 (zseq (a c)) (zseq (b c)) t) _ _
    (hhalf (toZ crtR) crtR_mul_self)
    (hhalf (-toZ crtR) (by rw [neg_mul_neg]; exact crtR_mul_self))
    (show (k : ℕ) < 2 * 32 by omega)).symm

/-- Modular congruence of `pair_shift_0` (`toom.rs`) with `projEval 7` at
`(1, 1)` and `(-1, 1)`. -/
theorem pairShift0_cast (x : Fin 8 → ℕ) (hx : ∀ i, x i < 2 ^ 64) :
    let even := x 0 + x 2 + (x 4 + x 6)
    let odd := x 1 + x 3 + (x 5 + x 7)
    let f : ℕ → ZMod v1Modulus := fun j => if h : j < 8 then (x ⟨j, h⟩ : ZMod v1Modulus) else 0
    ((residueWord (even + odd) : ℕ) : ZMod v1Modulus) = projEval 7 f (1, 1) ∧
    ((residueWord (even + 5 * v1Modulus - odd) : ℕ) : ZMod v1Modulus) = projEval 7 f (-1, 1) := by
  obtain ⟨hodd, _, hlt1, _, hlt2⟩ := pairShift0_bounds x hx
  dsimp only
  rw [residueWord_cast hlt1, residueWord_cast hlt2]
  have hle : x 1 + x 3 + (x 5 + x 7) ≤ x 0 + x 2 + (x 4 + x 6) + 5 * v1Modulus := by omega
  rw [Nat.cast_sub hle]
  simp only [projEval, Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty]
  simp only [Nat.cast_add, Nat.cast_mul, ZMod.natCast_self, mul_zero, add_zero]
  norm_num
  constructor <;> ring

/-- Modular congruence of `pair_shift<S>` (`toom.rs`) for `S ≤ 3` with
`projEval 7` at `(2^S, 1)` and `(-2^S, 1)` (and on the reversed vector `rev`, at `(1, ±2^S)`). -/
theorem pairShift_cast (S : ℕ) (hS : S ≤ 3) (x : Fin 8 → ℕ) (hx : ∀ i, x i < 2 ^ 64) :
    let even := (x 0 + x 2 * 2 ^ (2 * S)) + (x 4 + x 6 * 2 ^ (2 * S)) * 2 ^ (4 * S)
    let odd := ((x 1 + x 3 * 2 ^ (2 * S)) + (x 5 + x 7 * 2 ^ (2 * S)) * 2 ^ (4 * S)) * 2 ^ S
    let bias := v1Modulus * (pairShiftOddCoeff S + 1)
    let f : ℕ → ZMod v1Modulus := fun j => if h : j < 8 then (x ⟨j, h⟩ : ZMod v1Modulus) else 0
    ((residueWord (even + odd) : ℕ) : ZMod v1Modulus) = projEval 7 f ((2 : ZMod v1Modulus) ^ S, 1) ∧
    ((residueWord (even + bias - odd) : ℕ) : ZMod v1Modulus) = projEval 7 f (-(2 : ZMod v1Modulus) ^ S, 1) := by
  obtain ⟨hodd, _, hlt1, _, hlt2⟩ := pairShift_bounds S hS x hx
  dsimp only
  rw [residueWord_cast hlt1, residueWord_cast hlt2]
  have hle : ((x 1 + x 3 * 2 ^ (2 * S)) + (x 5 + x 7 * 2 ^ (2 * S)) * 2 ^ (4 * S)) * 2 ^ S ≤
      (x 0 + x 2 * 2 ^ (2 * S)) + (x 4 + x 6 * 2 ^ (2 * S)) * 2 ^ (4 * S) +
        v1Modulus * (pairShiftOddCoeff S + 1) := by omega
  rw [Nat.cast_sub hle]
  simp only [projEval, Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty]
  simp only [Nat.cast_add, Nat.cast_mul, Nat.cast_pow, Nat.cast_ofNat, ZMod.natCast_self,
    zero_mul, add_zero]
  norm_num
  constructor <;> ring

/-- Reversing the 8 coefficients swaps the projective coordinates `(u, v) ↔ (v, u)`,
justifying `rev` in `prepare_half` (`toom.rs`) for points `(1, ±2), (1, ±4), (1, 8)`. -/
theorem projEval_rev {K : Type*} [CommRing K] (d : ℕ) (c : ℕ → K) (pt : K × K) :
    projEval d (fun j => c (d - j)) (pt.2, pt.1) = projEval d c pt := by
  unfold projEval
  rw [← Finset.sum_range_reflect]
  refine sum_congr rfl fun k hk => ?_
  have hk' : k ≤ d := Nat.lt_succ_iff.mp (mem_range.mp hk)
  have h1 : d + 1 - 1 - k = d - k := by omega
  have h2 : d - (d - k) = k := by omega
  simp only [h1, h2]
  ring

/-- Modular congruence of all 7 outputs of `eval_toom4` (`toom.rs`) with
`projEval 3` at `toom4Pts 0..6`. -/
theorem evalToom4_cast (c : Fin 4 → ℕ) (hc : ∀ i, c i < 2 ^ 64) :
    let e1 := c 0 + c 2
    let o1 := c 1 + c 3
    let e2 := c 0 + c 2 * 4
    let o2 := (c 1 + c 3 * 4) * 2
    let r2 := (((c 0 * 2 + c 1) * 2 + c 2) * 2) + c 3
    let f : ℕ → ZMod v1Modulus := fun j => if h : j < 4 then (c ⟨j, h⟩ : ZMod v1Modulus) else 0
    (c 0 : ZMod v1Modulus) = projEval 3 f (toom4Pts 0) ∧
    (c 3 : ZMod v1Modulus) = projEval 3 f (toom4Pts 1) ∧
    ((residueWord (e1 + o1) : ℕ) : ZMod v1Modulus) = projEval 3 f (toom4Pts 2) ∧
    ((residueWord (e1 + 3 * v1Modulus - o1) : ℕ) : ZMod v1Modulus) = projEval 3 f (toom4Pts 3) ∧
    ((residueWord (e2 + o2) : ℕ) : ZMod v1Modulus) = projEval 3 f (toom4Pts 4) ∧
    ((residueWord (e2 + 11 * v1Modulus - o2) : ℕ) : ZMod v1Modulus) = projEval 3 f (toom4Pts 5) ∧
    ((residueWord r2 : ℕ) : ZMod v1Modulus) = projEval 3 f (toom4Pts 6) := by
  obtain ⟨ho1, _, he1o1, _, he1sub, ho2, _, he2o2, _, he2sub, _, hr2⟩ := evalToom4_bounds c hc
  dsimp only
  rw [residueWord_cast he1o1, residueWord_cast he1sub, residueWord_cast he2o2,
      residueWord_cast he2sub, residueWord_cast hr2]
  have hle1 : c 1 + c 3 ≤ c 0 + c 2 + 3 * v1Modulus := by omega
  have hle2 : (c 1 + c 3 * 4) * 2 ≤ c 0 + c 2 * 4 + 11 * v1Modulus := by omega
  rw [Nat.cast_sub hle1, Nat.cast_sub hle2]
  simp only [toom4Pts, projEval, Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty]
  simp only [Nat.cast_add, Nat.cast_mul, Nat.cast_ofNat, ZMod.natCast_self, mul_zero, add_zero]
  refine ⟨by norm_num, by norm_num, by norm_num; ring, by norm_num; ring,
          by norm_num; ring, by norm_num; ring, by norm_num; ring⟩

theorem halfWord_cast (a : RqC v1Modulus 64) (h : Fin 2) (i : Fin 32) :
    (halfWord a h i : ZMod v1Modulus) = halveN 32 (halfRoot h) (zseq a) i := by
  have hlo := (a.coeff ⟨i, by omega⟩).isLt
  have hhi := (a.coeff ⟨i.val + 32, by omega⟩).isLt
  simp only [halveN, zseq, dite_eq_left (show i.val < 64 by omega),
    dite_eq_left (show i.val + 32 < 64 by omega)]
  fin_cases h
  · exact prepare_h0_cast hlo hhi
  · exact prepare_h1_cast hlo hhi

def wordSeq {n : ℕ} (x : Fin n → ℕ) (j : ℕ) : ZMod v1Modulus :=
  if h : j < n then (x ⟨j, h⟩ : ZMod v1Modulus) else 0

theorem projEval_wordSeq {d : ℕ} (x : Fin (d + 1) → ℕ) (f : ℕ → ZMod v1Modulus)
    (pt : ZMod v1Modulus × ZMod v1Modulus) (hx : ∀ j, (x j : ZMod v1Modulus) = f j) :
    projEval d (wordSeq x) pt = projEval d f pt := by
  refine sum_congr rfl fun j hj => ?_
  rw [wordSeq, dite_eq_left (mem_range.mp hj), hx]

theorem projEval_rev_words (x : Fin 8 → ℕ) (u : ZMod v1Modulus) :
    projEval 7 (wordSeq fun j : Fin 8 => x j.rev) (u, 1) =
      projEval 7 (wordSeq x) (1, u) := by
  refine Eq.trans (projEval_wordSeq _ _ _ ?_) (projEval_rev 7 (wordSeq x) (1, u))
  intro j
  rw [wordSeq, dite_eq_left (show 7 - j.val < 8 by omega)]
  have hj : j.rev = ⟨7 - j.val, by omega⟩ := by
    apply Fin.ext
    change 8 - (j.val + 1) = 7 - j.val
    omega
  rw [hj]

theorem evalToom8_cast (x : Fin 8 → ℕ) (hx : ∀ j, x j < 2 ^ 64) (i : Fin 15) :
    (evalToom8 x i : ZMod v1Modulus) = projEval 7 (wordSeq x) (toom8Pts i) := by
  have z := pairShift0_cast x hx
  have f := fun S hS => pairShift_cast S hS x hx
  have r := fun S hS => pairShift_cast S hS (fun j => x j.rev) (fun j => hx j.rev)
  fin_cases i
  · change (x 0 : ZMod v1Modulus) = projEval 7 (wordSeq x) (0, 1)
    norm_num [projEval, sum_range_succ, wordSeq]
  · change (x 7 : ZMod v1Modulus) = projEval 7 (wordSeq x) (1, 0)
    norm_num [projEval, sum_range_succ, wordSeq]
  · exact z.1
  · exact z.2
  · exact (f 1 (by decide)).1
  · exact (f 1 (by decide)).2
  · exact (f 2 (by decide)).1
  · exact (f 2 (by decide)).2
  · exact (f 3 (by decide)).1
  · exact (f 3 (by decide)).2
  · exact (r 1 (by decide)).1.trans (projEval_rev_words x _)
  · exact (r 1 (by decide)).2.trans (projEval_rev_words x _)
  · exact (r 2 (by decide)).1.trans (projEval_rev_words x _)
  · exact (r 2 (by decide)).2.trans (projEval_rev_words x _)
  · exact (r 3 (by decide)).1.trans (projEval_rev_words x _)

theorem evalToom4_word_cast (c : Fin 4 → ℕ) (hc : ∀ k, c k < 2 ^ 64) (p : Fin 7) :
    (evalToom4 c p : ZMod v1Modulus) = projEval 3 (wordSeq c) (toom4Pts p) := by
  obtain ⟨h0, h1, h2, h3, h4, h5, h6⟩ := evalToom4_cast c hc
  fin_cases p
  · exact h0
  · exact h1
  · exact h2
  · exact h3
  · exact h4
  · exact h5
  · exact h6

theorem preparePieces_cast (a : RqC v1Modulus 64) (h : Fin 2) (i : Fin 15) (p : Fin 7) :
    (preparePieces a h i p : ZMod v1Modulus) =
      toom8x4Eval toom8Pts toom4Pts (halveN 32 (halfRoot h) (zseq a)) i p := by
  unfold preparePieces prepareHalf toom8x4Eval
  refine (evalToom4_word_cast _ ?_ p).trans (projEval_wordSeq _ _ _ ?_)
  · intro k
    apply evalToom8_lt
    exact fun j => halfWord_lt a h _
  · intro k
    refine (evalToom8_cast _ (fun j => halfWord_lt a h _) i).trans (projEval_wordSeq _ _ _ ?_)
    exact fun j => halfWord_cast a h ⟨4 * j.val + k.val, by omega⟩

/-! ## Any order of accumulation -/

/-- One `Toom8Products` lane under any accumulation order of the word products
`wa c * wb c` in any order: zero `u64` wrap, the lane of the exact sum, and `foldWide`
returns the canonical residue of the dot product. -/
theorem toom8_sched_lane_cast {n : ℕ} (hn : n ≤ toom8MaxProducts) (wa wb : Fin n → ℕ)
    (hwa : ∀ c, wa c < 2 ^ 64) (hwb : ∀ c, wb c < 2 ^ 64) (s : LazySched)
    (hperm : s.products.Perm (List.ofFn fun c => wa c * wb c)) :
    s.U64Safe ∧
    s.run = ((∑ c, wa c * wb c) % 2 ^ 128, (∑ c, wa c * wb c) / 2 ^ 128) ∧
    s.run.2 ≤ foldWideMaxHi ∧
    foldWide s.run.1 s.run.2 < v1Modulus ∧
    ((foldWide s.run.1 s.run.2 : ℕ) : ZMod v1Modulus) =
      ∑ c, (wa c : ZMod v1Modulus) * (wb c : ZMod v1Modulus) := by
  have hlen : s.products.length ≤ toom8MaxProducts := by
    rw [hperm.length_eq, List.length_ofFn]
    exact hn
  have hxs : ∀ x ∈ s.products, x ≤ (2 ^ 64 - 1) * (2 ^ 64 - 1) := fun x hx => by
    obtain ⟨c, rfl⟩ := (List.mem_ofFn).mp (hperm.mem_iff.mp hx)
    exact Nat.mul_le_mul (Nat.le_sub_one_of_lt (hwa c)) (Nat.le_sub_one_of_lt (hwb c))
  have hsum : s.products.sum = ∑ c, wa c * wb c := by
    rw [hperm.sum_eq, List.sum_ofFn]
  obtain ⟨_, _, _, hhi, hq, hcast⟩ := s.capacity_v1 hlen hxs
  refine ⟨s.u64Safe hlen hxs, ?_, hhi, hq, ?_⟩
  · rw [s.run_eq_divMod, hsum]
  · rw [hcast, hsum, Nat.cast_sum]
    exact sum_congr rfl fun c _ => Nat.cast_mul _ _

/-- The 105 lanes `sched i p` of one CRT half `σ` accumulate, in any `LazySched` order and any
product order, `u64` words congruent to the 2D Toom-8 × Toom-4 evaluations of the operands. -/
def Toom8HalfAccum {n : ℕ} (σ : ZMod v1Modulus) (a b : Fin n → RqC v1Modulus 64)
    (sched : Fin 15 → Fin 7 → LazySched) : Prop :=
  ∃ wa wb : Fin n → Fin 15 → Fin 7 → ℕ,
    (∀ c i p, wa c i p < 2 ^ 64) ∧ (∀ c i p, wb c i p < 2 ^ 64) ∧
    (∀ c i p, ((wa c i p : ℕ) : ZMod v1Modulus) =
      toom8x4Eval toom8Pts toom4Pts (halveN 32 σ (zseq (a c))) i p) ∧
    (∀ c i p, ((wb c i p : ℕ) : ZMod v1Modulus) =
      toom8x4Eval toom8Pts toom4Pts (halveN 32 σ (zseq (b c))) i p) ∧
    ∀ i p, (sched i p).products.Perm (List.ofFn fun c => wa c i p * wb c i p)

/-- `Toom8HalfAccum` is satisfiable: the canonical words accumulated as one contiguous block. -/
theorem Toom8HalfAccum.exists_sched {n : ℕ} (σ : ZMod v1Modulus)
    (a b : Fin n → RqC v1Modulus 64) : ∃ sched, Toom8HalfAccum σ a b sched := by
  have hQ : v1Modulus < 2 ^ 64 := by rw [v1Modulus_eq]; norm_num
  refine ⟨fun i p => .addContiguous .zero (List.ofFn fun c =>
      (toom8x4Eval toom8Pts toom4Pts (halveN 32 σ (zseq (a c))) i p).val *
      (toom8x4Eval toom8Pts toom4Pts (halveN 32 σ (zseq (b c))) i p).val),
    fun c i p => (toom8x4Eval toom8Pts toom4Pts (halveN 32 σ (zseq (a c))) i p).val,
    fun c i p => (toom8x4Eval toom8Pts toom4Pts (halveN 32 σ (zseq (b c))) i p).val,
    fun c i p => (ZMod.val_lt _).trans hQ, fun c i p => (ZMod.val_lt _).trans hQ,
    fun c i p => ZMod.natCast_zmod_val _, fun c i p => ZMod.natCast_zmod_val _, fun i p => ?_⟩
  simp only [LazySched.products, List.nil_append]
  exact List.Perm.refl _

/-- A half accumulated in any order has zero `u64` wrap, `hi ≤ foldWideMaxHi`, canonical
`foldWide` outputs, and the product grid of `toom8x4_crt_dot_eq_sum_mul`. -/
theorem Toom8HalfAccum.grid {n : ℕ} (hn : n ≤ toom8MaxProducts) {σ : ZMod v1Modulus}
    {a b : Fin n → RqC v1Modulus 64} {sched : Fin 15 → Fin 7 → LazySched}
    (h : Toom8HalfAccum σ a b sched) (i : Fin 15) (p : Fin 7) :
    (sched i p).U64Safe ∧ (sched i p).run.2 ≤ foldWideMaxHi ∧
    foldWide (sched i p).run.1 (sched i p).run.2 < v1Modulus ∧
    ((foldWide (sched i p).run.1 (sched i p).run.2 : ℕ) : ZMod v1Modulus) =
      ∑ c, toom8x4Eval toom8Pts toom4Pts (halveN 32 σ (zseq (a c))) i p *
        toom8x4Eval toom8Pts toom4Pts (halveN 32 σ (zseq (b c))) i p := by
  obtain ⟨wa, wb, hwa, hwb, hca, hcb, hperm⟩ := h
  obtain ⟨hsafe, _, hhi, hq, hcast⟩ := toom8_sched_lane_cast hn (fun c => wa c i p)
    (fun c => wb c i p) (fun c => hwa c i p) (fun c => hwb c i p) (sched i p) (hperm i p)
  refine ⟨hsafe, hhi, hq, ?_⟩
  rw [hcast]
  exact sum_congr rfl fun c _ => by rw [hca, hcb]

/-- End-to-end correctness of `toom.rs` under grouped and merged accumulation orders: for
`n ≤ toom8MaxProducts` ring products, when every lane of both CRT halves is accumulated by any
nesting of `add`, `add_contiguous`, `add_pair_contiguous`, and `merge` over the word products
in any order, reducing each lane by `foldWide`, interpolating, folding back, and CRT-joining
gives the exact coefficient `(∑ c, a c * b c).zcoeff k`. -/
theorem toom8x4_crt_dot_eq_sum_mul_sched {n : ℕ} (hn : n ≤ toom8MaxProducts)
    (a b : Fin n → RqC v1Modulus 64) (schedP schedN : Fin 15 → Fin 7 → LazySched)
    (hP : Toom8HalfAccum (toZ crtR) a b schedP) (hN : Toom8HalfAccum (-toZ crtR) a b schedN)
    (k : Fin 64) :
    (∑ c, a c * b c).zcoeff k =
      crtJoin 32 (toZ crtHalf) (toZ crtHalfOverR)
        (foldBack 32 (toZ crtR) (toom8x4Interp toom8Pts toom4Pts fun i p =>
          ((foldWide (schedP i p).run.1 (schedP i p).run.2 : ℕ) : ZMod v1Modulus)))
        (foldBack 32 (-toZ crtR) (toom8x4Interp toom8Pts toom4Pts fun i p =>
          ((foldWide (schedN i p).run.1 (schedN i p).run.2 : ℕ) : ZMod v1Modulus))) k := by
  have hgP : (fun i p => ((foldWide (schedP i p).run.1 (schedP i p).run.2 : ℕ) : ZMod v1Modulus)) =
      fun i p => ∑ c, toom8x4Eval toom8Pts toom4Pts (halveN 32 (toZ crtR) (zseq (a c))) i p *
        toom8x4Eval toom8Pts toom4Pts (halveN 32 (toZ crtR) (zseq (b c))) i p :=
    funext fun i => funext fun p => (hP.grid hn i p).2.2.2
  have hgN : (fun i p => ((foldWide (schedN i p).run.1 (schedN i p).run.2 : ℕ) : ZMod v1Modulus)) =
      fun i p => ∑ c, toom8x4Eval toom8Pts toom4Pts (halveN 32 (-toZ crtR) (zseq (a c))) i p *
        toom8x4Eval toom8Pts toom4Pts (halveN 32 (-toZ crtR) (zseq (b c))) i p :=
    funext fun i => funext fun p => (hN.grid hn i p).2.2.2
  rw [hgP, hgN]
  exact toom8x4_crt_dot_eq_sum_mul univ a b k

def PreparedSchedule {n : ℕ} (h : Fin 2) (a b : Fin n → RqC v1Modulus 64)
    (sched : Fin 15 → Fin 7 → LazySched) : Prop :=
  ∀ i p, (sched i p).products.Perm (List.ofFn fun c =>
    preparePieces (a c) h i p * preparePieces (b c) h i p)

theorem preparePieces_halfAccum {n : ℕ} {h : Fin 2} {a b : Fin n → RqC v1Modulus 64}
    {sched : Fin 15 → Fin 7 → LazySched} (hs : PreparedSchedule h a b sched) :
    Toom8HalfAccum (halfRoot h) a b sched :=
  ⟨fun c => preparePieces (a c) h, fun c => preparePieces (b c) h,
    fun c => preparePieces_lt (a c) h, fun c => preparePieces_lt (b c) h,
    fun c => preparePieces_cast (a c) h, fun c => preparePieces_cast (b c) h, hs⟩

/-- Any schedule consuming the concrete products once per lane recovers the ring dot product
when the number of products is within the capacity of `foldWide`. -/
theorem toom8x4_prepare_crt_dot_eq_sum_mul_sched {n : ℕ} (hn : n ≤ toom8MaxProducts)
    (a b : Fin n → RqC v1Modulus 64) (schedP schedN : Fin 15 → Fin 7 → LazySched)
    (hP : PreparedSchedule 0 a b schedP) (hN : PreparedSchedule 1 a b schedN) (k : Fin 64) :
    (∑ c, a c * b c).zcoeff k =
      crtJoin 32 (toZ crtHalf) (toZ crtHalfOverR)
        (foldBack 32 (toZ crtR) (toom8x4Interp toom8Pts toom4Pts fun i p =>
          ((foldWide (schedP i p).run.1 (schedP i p).run.2 : ℕ) : ZMod v1Modulus)))
        (foldBack 32 (-toZ crtR) (toom8x4Interp toom8Pts toom4Pts fun i p =>
          ((foldWide (schedN i p).run.1 (schedN i p).run.2 : ℕ) : ZMod v1Modulus))) k := by
  refine toom8x4_crt_dot_eq_sum_mul_sched hn a b schedP schedN ?_ ?_ k
  · simpa [halfRoot] using preparePieces_halfAccum hP
  · simpa [halfRoot] using preparePieces_halfAccum hN

end ProtogaLattice.Exec.Toom8x4
