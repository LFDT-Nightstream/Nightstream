import Mathlib.LinearAlgebra.Lagrange
import ProtogaLattice.Implementation.CCS.Computation.Prover

/-!
# DR-030: the range term extended, and `F` on the elements with a row

DR-030's unit H6c ("The lane fold's cost", item 4), Rust's `lin::prover::extend` and the rounds
of `lane::tables` and `lin::prover::position_evals`. A round's polynomial has degree `kh`, and
Rust sums it at `kh + 1` points; its range term has degree `2b` in the round's variable, so Rust
sums that term at `2b + 1` points and extends it to the others by Lagrange. `F` it sums on the
elements, or slot pairs, that hold a row of `M_l z` alone.

* `extendAt`: Rust's `extend` at a point `x`, `∑_{j<k} v_j ∏_{m≠j} (x − m) / ∏_{m≠j} (j − m)`.
  `eval_eq_extendAt`: a polynomial of degree below `k`, over a field in which `0, …, k − 1` are
  distinct, is `extendAt k` of its values at them.
* `rangeRoundPoly`: the range term of a round, `∑_y h_y NC(a_y + X d_y) (e_y + X f_y)` with
  `NC(Y) = ∏_{c ∈ (−b, b)} (Y − c)`. `natDegree_rangeRoundPoly`: its degree is at most `2b`.
  `eval_rangeRoundPoly_eq_extendAt`: over `E` with `2b + 1 ≤ q`, its value at every point is
  `extendAt (2b + 1)` of its values at `0, …, 2b`.
* `fAtE`: `F` on the matrices' values, `∑_j c_j ∏_{l ∈ S_j} v_l` (Rust's `f_at`). `fAtE_zero`:
  when every term reads a matrix, `F(0) = 0`. `sum_fAtE_subset`: so a sum of `F` over the
  positions is its sum over those whose rows are not all zero. `mulVecTab_eq_zero`: a row with no
  cell of `M_l` is zero.
-/

namespace ProtogaLattice.Exec

open Finset Polynomial

/-! ## The extension -/

section Extend

variable {F : Type*} [Field F]

/-- Rust's `lin::prover::extend` at the point `x`, from the values `v_j` at `0, …, k − 1`:
`∑_{j<k} v_j · ∏_{m≠j} (x − m) · (∏_{m≠j} (j − m))⁻¹`, each difference an integer cast
(`Fq::from_i64`). -/
def extendAt (k : ℕ) (v : ℕ → F) (x : ℕ) : F :=
  ∑ j ∈ range k, v j * ((∏ m ∈ (range k).erase j, ((((x : ℤ) - m : ℤ)) : F)) *
    (∏ m ∈ (range k).erase j, ((((j : ℤ) - m : ℤ)) : F))⁻¹)

/-- A polynomial of degree below `k` is `extendAt k` of its values at `0, …, k − 1`, at every
point, when those are distinct in `F`. -/
theorem eval_eq_extendAt {k : ℕ} (hk : Set.InjOn (fun n : ℕ => (n : F)) (range k)) (f : F[X])
    (hf : f.degree < k) (x : ℕ) : f.eval (x : F) = extendAt k (fun j => f.eval (j : F)) x := by
  conv_lhs => rw [Lagrange.eq_interpolate (f := f) hk (by rwa [card_range])]
  rw [Lagrange.interpolate_apply, eval_finsetSum]
  unfold extendAt
  refine sum_congr rfl fun j _ => ?_
  rw [eval_mul, eval_C, Lagrange.basis, eval_prod]
  congr 1
  simp only [Lagrange.basisDivisor, eval_mul, eval_C, eval_sub, eval_X]
  rw [prod_mul_distrib, prod_inv_distrib, mul_comm]
  push_cast
  rfl

end Extend

/-! ## The range term's degree -/

section Range

variable {F : Type*} [Field F]

/-- The range term of a round (Rust's `range_front` in the coefficient rounds and the range sum of
`position_evals`): `∑_y h_y · NC(a_y + X d_y) · (e_y + X f_y)`, with `NC(Y) = ∏_{c ∈ (−b, b)} (Y − c)`
Π_NC's range polynomial, `a_y + X d_y` the witness's line and `e_y + X f_y` the eq table's. -/
noncomputable def rangeRoundPoly {ι : Type*} (s : Finset ι) (b : ℕ) (h a d e f : ι → F) : F[X] :=
  ∑ y ∈ s, C (h y) * (∏ c ∈ Ioo (-(b : ℤ)) b, (C (a y) + X * C (d y) - C (c : F))) *
    (C (e y) + X * C (f y))

theorem natDegree_lin_le (a d : F) : (C a + X * C d).natDegree ≤ 1 := by
  rw [show C a + X * C d = C d * X + C a by ring]
  exact natDegree_linear_le

/-- The range term has degree at most `2b`: `NC` has `2b − 1` linear factors, and the eq line one
more. -/
theorem natDegree_rangeRoundPoly {ι : Type*} (s : Finset ι) {b : ℕ} (hb : 1 ≤ b)
    (h a d e f : ι → F) : (rangeRoundPoly s b h a d e f).natDegree ≤ 2 * b := by
  unfold rangeRoundPoly
  refine natDegree_sum_le_of_forall_le _ _ fun y _ => ?_
  have hp : (∏ c ∈ Ioo (-(b : ℤ)) b, (C (a y) + X * C (d y) - C (c : F))).natDegree ≤ 2 * b - 1 := by
    refine (natDegree_prod_le _ _).trans ?_
    have hcard : #(Ioo (-(b : ℤ)) b) = 2 * b - 1 := by
      rw [Int.card_Ioo]
      omega
    refine (sum_le_card_nsmul _ _ 1 fun c _ => ?_).trans (by rw [hcard, smul_eq_mul, mul_one])
    rw [show C (a y) + X * C (d y) - C (c : F) = C (a y - c) + X * C (d y) by rw [C_sub]; ring]
    exact natDegree_lin_le _ _
  calc (C (h y) * (∏ c ∈ Ioo (-(b : ℤ)) b, (C (a y) + X * C (d y) - C (c : F))) *
        (C (e y) + X * C (f y))).natDegree
      ≤ (C (h y) * (∏ c ∈ Ioo (-(b : ℤ)) b, (C (a y) + X * C (d y) - C (c : F)))).natDegree +
        (C (e y) + X * C (f y)).natDegree := natDegree_mul_le
    _ ≤ (2 * b - 1) + 1 := add_le_add ((natDegree_C_mul_le _ _).trans hp) (natDegree_lin_le _ _)
    _ = 2 * b := by omega

end Range

variable {q r : ℕ} [Fact q.Prime]

/-- `0, …, k − 1` are distinct in `E` for `k ≤ q`. -/
theorem natCast_injOn_fq2 {k : ℕ} (hk : k ≤ q) :
    Set.InjOn (fun n : ℕ => (n : Fq2 q r)) (range k) := by
  intro i hi j hj hij
  have hi' : i < q := lt_of_lt_of_le (mem_range.mp hi) hk
  have hj' : j < q := lt_of_lt_of_le (mem_range.mp hj) hk
  have h : (Fin.ofNat q i : Fin q) = Fin.ofNat q j := congrArg Fq2.re hij
  have h' := congrArg Fin.val h
  rwa [Fin.val_ofNat, Fin.val_ofNat, Nat.mod_eq_of_lt hi', Nat.mod_eq_of_lt hj'] at h'

variable [Fact (NonSquare q r)]

/-- Rust's extension of the range term: over `E` with `2b + 1 ≤ q`, the range term's value at
every point is `extendAt (2b + 1)` of its values at `0, …, 2b`, the `2b + 1` points Rust sums. -/
theorem eval_rangeRoundPoly_eq_extendAt {ι : Type*} (s : Finset ι) {b : ℕ} (hb : 1 ≤ b)
    (hq : 2 * b + 1 ≤ q) (h a d e f : ι → Fq2 q r) (x : ℕ) :
    (rangeRoundPoly s b h a d e f).eval (x : Fq2 q r) =
      extendAt (2 * b + 1) (fun j => (rangeRoundPoly s b h a d e f).eval (j : Fq2 q r)) x := by
  refine eval_eq_extendAt (natCast_injOn_fq2 hq) _ ?_ x
  refine (degree_le_natDegree).trans_lt ?_
  exact_mod_cast Nat.lt_succ_of_le (natDegree_rangeRoundPoly s hb h a d e f)

/-! ## `F` on the elements with a row -/

/-- `F` on the matrices' values `v_l`: `∑_j c_j ∏_{l ∈ S_j} v_l` (Rust's `f_at`, which raises each
distinct matrix of a term to its count, `MergedPositionRound`). -/
def fAtE {s : ℕ} (terms : List (Fin q × List (Fin s))) (v : Fin s → Fq2 q r) : Fq2 q r :=
  (terms.map fun T => Fq2.ofBase T.1 * (T.2.map v).prod).sum

/-- When every term reads a matrix (Rust's `CcsError::EmptyTerm`), `F(0) = 0`. -/
theorem fAtE_zero {s : ℕ} (terms : List (Fin q × List (Fin s))) (h : ∀ T ∈ terms, T.2 ≠ []) :
    fAtE terms (0 : Fin s → Fq2 q r) = 0 := by
  unfold fAtE
  refine List.sum_eq_zero fun x hx => ?_
  obtain ⟨T, hT, rfl⟩ := List.mem_map.mp hx
  obtain ⟨l, S, hS⟩ := List.exists_cons_of_ne_nil (h T hT)
  rw [hS, List.map_cons, List.prod_cons, Pi.zero_apply, zero_mul, mul_zero]

/-- A sum of `F` over the positions `S` is its sum over the positions `T ⊆ S` whose rows are not
all zero, when every term reads a matrix: the elements without a row add nothing. -/
theorem sum_fAtE_subset {s : ℕ} {ι : Type*} (terms : List (Fin q × List (Fin s)))
    (h : ∀ T ∈ terms, T.2 ≠ []) {S T : Finset ι} (hTS : T ⊆ S) (v : ι → Fin s → Fq2 q r)
    (g : ι → Fq2 q r) (hv : ∀ p ∈ S, p ∉ T → v p = 0) :
    ∑ p ∈ S, fAtE terms (v p) * g p = ∑ p ∈ T, fAtE terms (v p) * g p := by
  refine (sum_subset hTS fun p hp hpT => ?_).symm
  rw [hv p hp hpT, fAtE_zero terms h, zero_mul]

omit [Fact (NonSquare q r)] in
/-- A row with no cell of `M_l` is zero in `M_l z`. -/
theorem mulVecTab_eq_zero {ℓn ℓz s : ℕ} (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s)
    (z : Fin (2 ^ ℓz) → Fin q) (y : Fin ℓn → Bool)
    (hy : ∀ c ∈ C.mats l, c.row ≠ binEquiv ℓn y) : mulVecTab (r := r) C l z y = 0 := by
  have h : (C.mats l).filter (fun c => c.row = binEquiv ℓn y) = [] :=
    List.filter_eq_nil_iff.mpr fun c hc => by simpa using hy c hc
  simp only [mulVecTab, FqCCS.mulVecC, h, List.foldr_nil]
  rfl

end ProtogaLattice.Exec
