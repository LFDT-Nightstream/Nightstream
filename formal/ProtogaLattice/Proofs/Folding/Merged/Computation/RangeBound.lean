import ProtogaLattice.Implementation.Folding.Merged.Computation.RoundZero

/-!
# DR-015's merged sum-check: the coefficient rounds after round 0, in integers and lazy sums

Decision record: `paper/decisions/DR-029-starstream-prover.md`, "What a fold costs, and why". After
round 0 of the merged sum-check `j ≥ 1` coefficient bits are bound at `ρ`, so slot pair `y` of `w₁`
at a position reads the entries `A_y = ∑_k ℓ_k · c_{2y·2^j + k}` and `B_y`, the same at `2y + 1`,
with `ℓ = eq(ρ, ·)`, and its range term at the point `x` is `NC(A_y + x (B_y − A_y)) · e_y`, with
`e_y` the public line of `eq(·, α_lo)` through the pair. Rust computes the term in four forms, each
equal to the one in `E`, and factors the CCS term out of every coefficient round:

* `coord_entry_int`: coordinate `i` of `∑_k ofBase(c_k) · ℓ_k` is the residue of the integer sum
  `∑_k centre(c_k) · centre(coord_i ℓ_k)`, which `ofInt_split` reduces. On `w₁`'s digits each term
  is one signed product of 64 by 64 bits.
* `nc_square`: `NC(v) = ∏_{a=−b+1}^{b−1} (v − a) = v · ∏_{k=1}^{b−1} (v · v − k²)` for `b ≥ 1`, in any
  commutative ring.
* `coord_sum_mul_words`: the coordinate `re` of `∑_y n_y · e_y` is the residue of the natural sum
  of `n_y.re · e_y.re + n_y.im · (r e_y.im)` on the words, and `im` that of
  `n_y.re · e_y.im + n_y.im · e_y.re`.
* `lazyStep`, `lazyStep_wrap`, `lazy_sum`, `two_pow_128_v1` and `lazy_residue`: Rust sums those
  word products in 128 bits and a count of wraps. A step adds a product below `2^128` to the low
  part and wraps at most once, the low part plus `2^128` times the count is the sum, and modulo
  `q = 2^64 − 59`, where `2^64 ≡ 59` and `2^128 ≡ 59²`, the sum has the residue of
  `(lo mod 2^64) + 59 ⌊lo / 2^64⌋ + 59² · wraps`, which `ofInt_split` then reduces.
* `sum_add_mul_factor`: `∑_p (a_p + f_p · g) · h_p = ∑_p a_p · h_p + g · ∑_p f_p · h_p`. With
  `f_p = F_p`, `h_p = eq(p, α_hi)` and `g = γ · ∑_y e_y`, the sum `∑_p F_p · eq(p, α_hi)` is the
  same in all six coefficient rounds, so Rust sums it once.
-/

namespace ProtogaLattice.Exec

open Finset

/-! ## The entries in integers -/

variable {q r : ℕ} [NeZero q]

/-- A product with `ofBase c` scales each coordinate by `c`. -/
theorem coordEquiv_ofBase_mul (c : Fin q) (x : Fq2 q r) (i : Fin 2) :
    Fq2.coordEquiv (Fq2.ofBase c * x) i = toZ c * Fq2.coordEquiv x i := by
  have h : (Fq2.ofBase c : Fq2 q r) = algebraMap (ZMod q) (Fq2 q r) (toZ c) := by
    rw [Fq2.algebraMap_eq, ofZ_toZ]
  rw [h, ← Algebra.smul_def, map_smul, Pi.smul_apply, smul_eq_mul]

/-- An entry in integers. For residues `c_k` and any `ℓ_k` in `E`, coordinate `i` of
`∑_k ofBase(c_k) · ℓ_k` is the residue of `∑_k centre(c_k) · centre(coord_i ℓ_k)`. -/
theorem coord_entry_int {k : ℕ} (c : Fin k → Fin q) (ℓ : Fin k → Fq2 q r) (i : Fin 2) :
    (∑ t, Fq2.ofBase (c t) * ℓ t).coord i = ofInt (∑ t, centre (c t) * centre ((ℓ t).coord i)) := by
  apply toZ_injective
  rw [toZ_ofInt]
  show Fq2.coordEquiv _ i = _
  simp only [map_sum, Finset.sum_apply, Int.cast_sum, Int.cast_mul]
  refine sum_congr rfl fun t _ => ?_
  rw [coordEquiv_ofBase_mul]
  show toZ (c t) * toZ ((ℓ t).coord i) = _
  rw [← toZ_ofInt (q := q) (centre (c t)), ← toZ_ofInt (q := q) (centre ((ℓ t).coord i)),
    ofInt_centre, ofInt_centre]

/-! ## The range polynomial through a square -/

/-- `NC(v) = ∏_{a=−b+1}^{b−1} (v − a) = v · ∏_{k=1}^{b−1} (v · v − k²)` for `b ≥ 1`. -/
theorem nc_square {R : Type*} [CommRing R] {b : ℕ} (hb : 1 ≤ b) (v : R) :
    ∏ a ∈ Ioo (-(b : ℤ)) b, (v - (a : R)) = v * ∏ k ∈ Ico 1 b, (v * v - (k : R) ^ 2) := by
  induction b, hb using Nat.le_induction with
  | base =>
    have h : Ioo (-((1 : ℕ) : ℤ)) (1 : ℕ) = {0} := by
      ext x
      simp only [mem_Ioo, mem_singleton]
      omega
    rw [h, prod_singleton, Ico_self, prod_empty]
    simp
  | succ b hb ih =>
    have h : Ioo (-((b + 1 : ℕ) : ℤ)) ((b + 1 : ℕ) : ℤ) = insert (-(b : ℤ)) (insert (b : ℤ) (Ioo (-(b : ℤ)) b)) := by
      ext x
      simp only [mem_Ioo, mem_insert]
      omega
    have h1 : -(b : ℤ) ∉ insert (b : ℤ) (Ioo (-(b : ℤ)) b) := by
      simp only [mem_insert, mem_Ioo]
      omega
    have h2 : (b : ℤ) ∉ Ioo (-(b : ℤ)) b := by
      simp only [mem_Ioo]
      omega
    rw [h, prod_insert h1, prod_insert h2, ih, prod_Ico_succ_top hb]
    push_cast
    ring

/-! ## The products with the public line, on words -/

/-- The coordinates of `∑_y n_y · e_y`, `re` and `im`, are the residues of the natural sums of
`n_y.re · e_y.re + n_y.im · (r e_y.im)` and `n_y.re · e_y.im + n_y.im · e_y.re` on the words. -/
theorem coord_sum_mul_words {k : ℕ} (n e : Fin k → Fq2 q r) :
    (∑ y, n y * e y).re =
        Fin.ofNat q (∑ y, ((n y).re.val * (e y).re.val + (n y).im.val * (Fin.ofNat q r * (e y).im).val)) ∧
      (∑ y, n y * e y).im =
        Fin.ofNat q (∑ y, ((n y).re.val * (e y).im.val + (n y).im.val * (e y).re.val)) := by
  have hv : ∀ a : Fin q, ((a.val : ℕ) : ZMod q) = toZ a := fun _ => rfl
  constructor
  · apply toZ_injective
    rw [toZ_ofNat]
    show Fq2.coordEquiv _ 0 = _
    simp only [map_sum, Finset.sum_apply, Nat.cast_sum, Nat.cast_add, Nat.cast_mul]
    refine sum_congr rfl fun y _ => ?_
    show toZ (n y * e y).re = _
    simp only [Fq2.mul_def, toZ_add, toZ_mul, toZ_ofNat, hv]
    ring
  · apply toZ_injective
    rw [toZ_ofNat]
    show Fq2.coordEquiv _ 1 = _
    simp only [map_sum, Finset.sum_apply, Nat.cast_sum, Nat.cast_add, Nat.cast_mul]
    refine sum_congr rfl fun y _ => ?_
    show toZ (n y * e y).im = _
    simp only [Fq2.mul_def, toZ_add, toZ_mul, hv]

/-! ## The lazy sum -/

/-- One step of Rust's lazy sum on (the low 128 bits, the wraps): add `x` and count a wrap. -/
def lazyStep (s : ℕ × ℕ) (x : ℕ) : ℕ × ℕ :=
  ((s.1 + x) % 2 ^ 128, s.2 + (s.1 + x) / 2 ^ 128)

/-- A step on a low part and a summand below `2^128` wraps at most once: the carry of a 128-bit
addition, which Rust counts. -/
theorem lazyStep_wrap {s : ℕ × ℕ} {x : ℕ} (hs : s.1 < 2 ^ 128) (hx : x < 2 ^ 128) :
    (s.1 + x) / 2 ^ 128 ≤ 1 := by
  have h : s.1 + x < 2 ^ 128 * 2 := by omega
  have := Nat.div_lt_of_lt_mul h
  omega

/-- The lazy sum is exact: after the steps of `xs`, the low part plus `2^128` times the wraps is
the sum. -/
theorem lazy_sum (xs : List ℕ) (s : ℕ × ℕ) :
    (xs.foldl lazyStep s).1 + 2 ^ 128 * (xs.foldl lazyStep s).2 = s.1 + 2 ^ 128 * s.2 + xs.sum := by
  induction xs generalizing s with
  | nil => simp
  | cons x xs ih =>
    rw [List.foldl_cons, ih, List.sum_cons, lazyStep]
    have := Nat.mod_add_div (s.1 + x) (2 ^ 128)
    simp only
    linarith

/-- `2^64 ≡ 59` modulo v1's prime `q = 2^64 − 59`. -/
theorem two_pow_64_v1 : (2 : ZMod Params.v1Modulus) ^ 64 = 59 := by
  have h : ((2 ^ 64 : ℕ) : ZMod Params.v1Modulus) = ((Params.v1Modulus + 59 : ℕ) : ZMod _) := by
    norm_num [Params.v1Modulus]
  rw [Nat.cast_add, ZMod.natCast_self, zero_add] at h
  exact_mod_cast h

/-- `2^128 ≡ 59²` modulo `q = 2^64 − 59`. -/
theorem two_pow_128_v1 : (2 : ZMod Params.v1Modulus) ^ 128 = 59 ^ 2 := by
  rw [show 128 = 64 * 2 by rfl, pow_mul, two_pow_64_v1]

/-- Rust's reduction of a lazy sum: modulo `q = 2^64 − 59`, the sum of `xs` has the residue of
`(lo mod 2^64) + 59 ⌊lo / 2^64⌋ + 59² · wraps`, with `(lo, wraps)` the steps of `xs` from `(0, 0)`. -/
theorem lazy_residue (xs : List ℕ) :
    (Fin.ofNat Params.v1Modulus xs.sum) =
      Fin.ofNat _ ((xs.foldl lazyStep (0, 0)).1 % 2 ^ 64 + 59 * ((xs.foldl lazyStep (0, 0)).1 / 2 ^ 64) +
        59 ^ 2 * (xs.foldl lazyStep (0, 0)).2) := by
  apply toZ_injective
  rw [toZ_ofNat, toZ_ofNat]
  have h := lazy_sum xs (0, 0)
  simp only [mul_zero, add_zero, zero_add] at h
  rw [← h]
  conv_lhs => rw [← Nat.mod_add_div (xs.foldl lazyStep (0, 0)).1 (2 ^ 64)]
  simp only [Nat.cast_add, Nat.cast_mul, Nat.cast_pow, Nat.cast_ofNat, two_pow_64_v1, two_pow_128_v1]

/-! ## The CCS term, factored -/

/-- `∑_p (a_p + f_p · g) · h_p = ∑_p a_p · h_p + g · ∑_p f_p · h_p`. -/
theorem sum_add_mul_factor {R ι : Type*} [CommRing R] (s : Finset ι) (a f h : ι → R) (g : R) :
    ∑ p ∈ s, (a p + f p * g) * h p = ∑ p ∈ s, a p * h p + g * ∑ p ∈ s, f p * h p := by
  rw [mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun p _ => by ring

end ProtogaLattice.Exec
