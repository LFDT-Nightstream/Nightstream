import ProtogaLattice.Proofs.Folding.Merged.Computation.RangeBound

/-!
# The ring product through the two factors of `X^64 + 1`, with Karatsuba on each half

Decision records: `paper/decisions/DR-022-field-ring.md` (the ring) and
`paper/decisions/DR-029-starstream-prover.md`, "What a fold costs, and why". `q − 1 = 2^64 − 60`
has 2-adic valuation 2, so `r = 2^((q−1)/4)` is a square root of `−1` and
`X^64 + 1 = (X^32 − r)(X^32 + r)`. Rust (`Rq::pieces`, `Products`) reduces each factor of a product
modulo each factor of `X^64 + 1`, splits each half three times by Karatsuba into 27 pieces of 4 words,
sums each piece product's word products in 128 bits and a count of wraps a slot, reduces each slot
once, joins Karatsuba's parts, folds each half back and joins the halves by the Chinese remainder
theorem. The commitment keeps the slots of each of its sums across a piece of columns and reduces
them once at its end.

Sequences are functions `ℕ → R`, read on a stated range.

* `convN n x y t`: slot `t` of the linear convolution of the first `n` entries, empty from `2n − 1`
  on (`convN_eq_zero`), and `negaN N x y k`: coefficient `k` of the product modulo `X^N + 1`.
* `halveN H s a`: `a mod (X^H − s)`, `a_i + s a_{i+H}`, and `foldBack H s L`: slots folded back by
  `X^H = s`, `L_k + s L_{k+H}`.
* `negaN_halve`: for `s² = −1` and `k < H`, `negaN (2H)` reduced modulo `X^H − s` is the
  convolution of the reduced factors folded back.
* `crtJoin_halve`: with `2 · half = 1` and `2r · halfOverR = 1`, joining the halves at `r` and
  `−r`, `(u_k + v_k) half` below `H` and `(u_{k−H} − v_{k−H}) halfOverR` from `H` on, gives the
  element back.
* `convN_kara`: Karatsuba's split at `m`, `x₀y₀ + X^m ((x₀ + x₁)(y₀ + y₁) − x₀y₀ − x₁y₁) + X^{2m} x₁y₁`
  (`karaPart`, `karaJoin`). `karaLeaf p n x` is the leaf operand at path `p` (`0` the low part, `1`
  the high part, `2` their sum, top level first) and `karaUp L n f` joins leaf products `f` back up
  `L` levels. `karaUp_leaves`: on `n = P · 2^L` entries the join of the leaves' convolutions is the
  convolution, and `karaUp_sum`: the join of summed leaves is the sum of the joins.
* `crt_kara_sum`: so for any columns `c`, the CRT join of the halves' folded Karatsuba joins of the
  summed leaf convolutions is `∑_c negaN (2H) (a_c) (b_c)`.
* v1: `crtR`, `crtHalf` and `crtHalfOverR` are Rust's `R`, `HALF` and `HALF_OVER_R`
  (`crtR_mul_self`, `two_mul_crtHalf`, `two_mul_crtR_mul_crtHalfOverR`). `leafWords` are a leaf
  operand's canonical words, and `convNat` a slot's natural sum of word products. `crt_kara_v1`:
  coefficient `k` of `∑_c a_c * b_c` in `RqC` is the join of the residues of the summed natural
  slots, for Rust's three levels of Karatsuba on pieces of 4, and `crt_kara_top_v1`: slot 63 of a
  half is empty, so Rust keeps 63 slots and folds back 31.
* Rust's slots: each leaf word is below `q` (`leafWords_lt`), so each word product is below
  `2^128`, a slot's 128 bits and count of wraps hold its exact sum (`lazyStep`, `lazyStep_wrap`
  and `lazy_sum`), and `lazy_residue` is its reduction. A slot takes at most 4 products a column
  (`convNat_le`), and over `n ≤ 2^49` columns its count stays below `2^51`
  (`slot_wraps_lt_v1`), within the reduction’s limit.
* Rust's tiles: `Products::add` sums a slot's products of a tile of 4 by 4 words in registers, as a
  lazy sum of their own, and adds it to the slot once, its low part with a carry and its count with
  that carry. `lazy_tile`: the slot then holds what the products added one at a time give, so the
  two theorems above read it unchanged (`lazy_fst_lt`: a lazy sum's low part stays below `2^128`).
-/

namespace ProtogaLattice.Exec

open Finset ProtogaLattice.Math

/-! ## Convolutions and the halves, in any commutative ring -/

section Generic

variable {R : Type*} [CommRing R]

/-- Slot `t` of the linear convolution of the first `n` entries of `x` and `y`. -/
def convN (n : ℕ) (x y : ℕ → R) (t : ℕ) : R :=
  ∑ i ∈ range n, ∑ j ∈ range n, if i + j = t then x i * y j else 0

/-- Coefficient `k` of the product of the first `N` entries modulo `X^N + 1`. -/
def negaN (N : ℕ) (x y : ℕ → R) (k : ℕ) : R :=
  ∑ i ∈ range N, ∑ j ∈ range N, x i * y j * (negaSign N i j k : R)

/-- `a mod (X^H − s)` for `a` of degree below `2H`: coefficient `i` is `a_i + s a_{i+H}`. -/
def halveN (H : ℕ) (s : R) (a : ℕ → R) (i : ℕ) : R :=
  a i + s * a (i + H)

/-- The slots folded back by `X^H = s`: `L_k + s L_{k+H}`. -/
def foldBack (H : ℕ) (s : R) (L : ℕ → R) (k : ℕ) : R :=
  L k + s * L (k + H)

/-- The halves joined: `(u_k + v_k) · half` below `H`, `(u_{k−H} − v_{k−H}) · halfOverR` from `H` on. -/
def crtJoin (H : ℕ) (half halfOverR : R) (u v : ℕ → R) (k : ℕ) : R :=
  if k < H then (u k + v k) * half else (u (k - H) - v (k - H)) * halfOverR

/-- A sum over `2n` indices as the sums over the low and the high `n`. -/
theorem sum_range_two_mul {M : Type*} [AddCommMonoid M] (n : ℕ) (f : ℕ → M) :
    ∑ i ∈ range (2 * n), f i = ∑ i ∈ range n, (f i + f (i + n)) := by
  rw [two_mul, sum_range_add, sum_add_distrib]
  simp only [Nat.add_comm n]

/-- A convolution of `n` entries is empty from slot `2n − 1` on. -/
theorem convN_eq_zero {n t : ℕ} (x y : ℕ → R) (ht : 2 * n - 1 ≤ t) : convN n x y t = 0 :=
  sum_eq_zero fun i hi => sum_eq_zero fun j hj => ite_eq_right (by rw [mem_range] at hi hj; omega)

/-- The signs of `θ^{i+j}` at `θ^k` and `θ^{k+H}` for `i, j, k < H` and each half `i` and `j` sit in. -/
theorem negaSign_halves {H i j k : ℕ} (hi : i < H) (hj : j < H) (hk : k < H) :
    negaSign (2 * H) i j k = (if i + j = k then 1 else 0) ∧
      negaSign (2 * H) i j (k + H) = (if i + j = k + H then 1 else 0) ∧
      negaSign (2 * H) i (j + H) k = -(if i + j = k + H then 1 else 0) ∧
      negaSign (2 * H) i (j + H) (k + H) = (if i + j = k then 1 else 0) ∧
      negaSign (2 * H) (i + H) j k = -(if i + j = k + H then 1 else 0) ∧
      negaSign (2 * H) (i + H) j (k + H) = (if i + j = k then 1 else 0) ∧
      negaSign (2 * H) (i + H) (j + H) k = -(if i + j = k then 1 else 0) ∧
      negaSign (2 * H) (i + H) (j + H) (k + H) = -(if i + j = k + H then 1 else 0) := by
  unfold negaSign
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> split_ifs <;> omega

/-- Halving is multiplicative: for `s² = −1` and `k < H`, the product modulo `X^{2H} + 1` reduced
modulo `X^H − s` is the linear convolution of the reduced factors folded back by `X^H = s`. -/
theorem negaN_halve {H : ℕ} (s : R) (hs : s * s = -1) (x y : ℕ → R) {k : ℕ} (hk : k < H) :
    halveN H s (negaN (2 * H) x y) k = foldBack H s (convN H (halveN H s x) (halveN H s y)) k := by
  have lhs : halveN H s (negaN (2 * H) x y) k = ∑ I ∈ range (2 * H), ∑ J ∈ range (2 * H),
      x I * y J * ((negaSign (2 * H) I J k : R) + s * negaSign (2 * H) I J (k + H)) := by
    simp only [halveN, negaN, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun I _ => sum_congr rfl fun J _ => by ring
  have rhs : foldBack H s (convN H (halveN H s x) (halveN H s y)) k = ∑ i ∈ range H, ∑ j ∈ range H,
      halveN H s x i * halveN H s y j *
        ((if i + j = k then 1 else 0) + s * (if i + j = k + H then 1 else 0)) := by
    simp only [foldBack, convN, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by split_ifs <;> ring
  rw [lhs, rhs, sum_range_two_mul]
  refine sum_congr rfl fun i hi => ?_
  rw [sum_range_two_mul, sum_range_two_mul, ← sum_add_distrib]
  refine sum_congr rfl fun j hj => ?_
  rw [mem_range] at hi hj
  obtain ⟨e1, e2, e3, e4, e5, e6, e7, e8⟩ := negaSign_halves hi hj hk
  rw [e1, e2, e3, e4, e5, e6, e7, e8]
  simp only [halveN]
  push_cast
  set A : R := if i + j = k then 1 else 0
  set B : R := if i + j = k + H then 1 else 0
  linear_combination
    (-(x i * y (j + H) * B + x (i + H) * y j * B + x (i + H) * y (j + H) * (A + s * B))) * hs

/-- The join of the halves at `r` and `−r` gives the element back, below `2H`: it reads `u` and `v`
below `H` only. -/
theorem crtJoin_halve {H : ℕ} (r half halfOverR : R) (h2 : 2 * half = 1) (h2r : 2 * r * halfOverR = 1)
    (z u v : ℕ → R) (hu : ∀ i < H, u i = halveN H r z i) (hv : ∀ i < H, v i = halveN H (-r) z i)
    {k : ℕ} (hk : k < 2 * H) : crtJoin H half halfOverR u v k = z k := by
  unfold crtJoin
  split_ifs with h
  · rw [hu k h, hv k h]
    unfold halveN
    linear_combination (z k) * h2
  · rw [hu (k - H) (by omega), hv (k - H) (by omega)]
    unfold halveN
    rw [show k - H + H = k by omega]
    linear_combination (z k) * h2r

theorem halveN_sum {ι : Type*} (s : Finset ι) (H : ℕ) (r : R) (f : ι → ℕ → R) (i : ℕ) :
    halveN H r (fun t => ∑ c ∈ s, f c t) i = ∑ c ∈ s, halveN H r (f c) i := by
  simp only [halveN, mul_sum, sum_add_distrib]

theorem foldBack_sum {ι : Type*} (s : Finset ι) (H : ℕ) (r : R) (f : ι → ℕ → R) (k : ℕ) :
    foldBack H r (fun t => ∑ c ∈ s, f c t) k = ∑ c ∈ s, foldBack H r (f c) k := by
  simp only [foldBack, mul_sum, sum_add_distrib]

end Generic

/-! ## Karatsuba -/

section Karatsuba

variable {R : Type*} [CommRing R]

/-- `p` shifted up by `m` slots. -/
def shiftUp (m : ℕ) (p : ℕ → R) (t : ℕ) : R :=
  if m ≤ t then p (t - m) else 0

/-- Karatsuba's join at a split `m`: `p₀ + X^m (p_s − p₀ − p₁) + X^{2m} p₁`. -/
def karaJoin (m : ℕ) (p0 p1 ps : ℕ → R) (t : ℕ) : R :=
  p0 t + shiftUp m (fun u => ps u - p0 u - p1 u) t + shiftUp (2 * m) p1 t

/-- A split's part: `0` the low part, `1` the high part `x_{i+m}`, `2` their sum. -/
def karaPart (a : Fin 3) (m : ℕ) (x : ℕ → R) (i : ℕ) : R :=
  match a with
  | 0 => x i
  | 1 => x (i + m)
  | 2 => x i + x (i + m)

/-- Karatsuba's split: the convolution of `2m` entries from those of the parts' `m`. -/
theorem convN_kara (m : ℕ) (x y : ℕ → R) (t : ℕ) :
    convN (2 * m) x y t =
      karaJoin m (convN m (karaPart 0 m x) (karaPart 0 m y)) (convN m (karaPart 1 m x) (karaPart 1 m y))
        (convN m (karaPart 2 m x) (karaPart 2 m y)) t := by
  have lhs : convN (2 * m) x y t = ∑ i ∈ range m, ∑ j ∈ range m,
      ((if i + j = t then x i * y j else 0) + (if i + (j + m) = t then x i * y (j + m) else 0) +
        ((if i + m + j = t then x (i + m) * y j else 0) +
          (if i + m + (j + m) = t then x (i + m) * y (j + m) else 0))) := by
    unfold convN
    rw [sum_range_two_mul]
    refine sum_congr rfl fun i _ => ?_
    rw [sum_range_two_mul, sum_range_two_mul, ← sum_add_distrib]
  rw [lhs]
  unfold karaJoin shiftUp convN karaPart
  by_cases h1 : m ≤ t <;> by_cases h2 : 2 * m ≤ t
  · simp only [h1, h2, ite_true, ← sum_sub_distrib, ← sum_add_distrib]
    refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
    split_ifs <;> first | omega | ring
  · simp only [h1, h2, ite_true, ite_false, add_zero, ← sum_sub_distrib, ← sum_add_distrib]
    refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
    split_ifs <;> first | omega | ring
  · omega
  · simp only [h1, h2, ite_false, add_zero]
    refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
    split_ifs <;> first | omega | ring

/-- The leaf operand at path `p`, top level first, of a split of the first `n` entries. -/
def karaLeaf : List (Fin 3) → ℕ → (ℕ → R) → ℕ → R
  | [], _, x => x
  | a :: p, n, x => karaLeaf p (n / 2) (karaPart a (n / 2) x)

/-- The leaf products `f`, joined back up `L` levels from `n` entries. -/
def karaUp : ℕ → ℕ → (List (Fin 3) → ℕ → R) → ℕ → R
  | 0, _, f => f []
  | L + 1, n, f =>
    karaJoin (n / 2) (karaUp L (n / 2) fun p => f (0 :: p)) (karaUp L (n / 2) fun p => f (1 :: p))
      (karaUp L (n / 2) fun p => f (2 :: p))

/-- On `P · 2^L` entries, the join of the leaves' convolutions of `P` is the convolution. -/
theorem karaUp_leaves (L P : ℕ) (x y : ℕ → R) :
    karaUp L (P * 2 ^ L) (fun p => convN P (karaLeaf p (P * 2 ^ L) x) (karaLeaf p (P * 2 ^ L) y)) =
      convN (P * 2 ^ L) x y := by
  induction L generalizing x y with
  | zero => simp [karaUp, karaLeaf]
  | succ L ih =>
    have hn : P * 2 ^ (L + 1) / 2 = P * 2 ^ L := by
      rw [pow_succ, ← mul_assoc, Nat.mul_div_cancel _ two_pos]
    have hn2 : P * 2 ^ (L + 1) = 2 * (P * 2 ^ L) := by ring
    funext t
    simp only [karaUp, karaLeaf, hn]
    rw [ih, ih, ih, hn2, convN_kara]

/-- The join of summed leaves is the sum of the joins. -/
theorem karaJoin_sum {ι : Type*} (s : Finset ι) (m : ℕ) (a b d : ι → ℕ → R) (t : ℕ) :
    karaJoin m (fun u => ∑ c ∈ s, a c u) (fun u => ∑ c ∈ s, b c u) (fun u => ∑ c ∈ s, d c u) t =
      ∑ c ∈ s, karaJoin m (a c) (b c) (d c) t := by
  unfold karaJoin shiftUp
  split_ifs <;> simp only [sum_add_distrib, sum_sub_distrib, add_zero]

theorem karaUp_sum {ι : Type*} (s : Finset ι) (L n : ℕ) (f : ι → List (Fin 3) → ℕ → R) (t : ℕ) :
    karaUp L n (fun p u => ∑ c ∈ s, f c p u) t = ∑ c ∈ s, karaUp L n (f c) t := by
  induction L generalizing n f t with
  | zero => rfl
  | succ L ih =>
    simp only [karaUp]
    have e : ∀ a : Fin 3, (karaUp L (n / 2) fun p u => ∑ c ∈ s, f c (a :: p) u) =
        fun u => ∑ c ∈ s, karaUp L (n / 2) (fun p => f c (a :: p)) u :=
      fun a => funext fun u => ih (n / 2) (fun c p => f c (a :: p)) u
    rw [e 0, e 1, e 2, karaJoin_sum]

end Karatsuba

/-! ## The product as Rust forms it, in any commutative ring -/

section Product

variable {R : Type*} [CommRing R]

/-- For any columns `c` and `H = P · 2^L`: each pair's halves at `r` and `−r`, split `L` levels,
the leaves' convolutions of `P` entries summed over the columns, joined back up, folded back and
joined by CRT, give `∑_c negaN (2H) (a_c) (b_c)` below `2H`. -/
theorem crt_kara_sum {ι : Type*} (s : Finset ι) (L P H : ℕ) (hH : P * 2 ^ L = H) (r half halfOverR : R)
    (hr : r * r = -1) (h2 : 2 * half = 1) (h2r : 2 * r * halfOverR = 1) (a b : ι → ℕ → R) {k : ℕ}
    (hk : k < 2 * H) :
    crtJoin H half halfOverR
        (foldBack H r (karaUp L H fun p t => ∑ c ∈ s,
          convN P (karaLeaf p H (halveN H r (a c))) (karaLeaf p H (halveN H r (b c))) t))
        (foldBack H (-r) (karaUp L H fun p t => ∑ c ∈ s,
          convN P (karaLeaf p H (halveN H (-r) (a c))) (karaLeaf p H (halveN H (-r) (b c))) t)) k =
      ∑ c ∈ s, negaN (2 * H) (a c) (b c) k := by
  subst hH
  have e : ∀ σ : R, σ * σ = -1 → ∀ i < P * 2 ^ L,
      foldBack (P * 2 ^ L) σ (karaUp L (P * 2 ^ L) fun p t => ∑ c ∈ s,
          convN P (karaLeaf p (P * 2 ^ L) (halveN (P * 2 ^ L) σ (a c)))
            (karaLeaf p (P * 2 ^ L) (halveN (P * 2 ^ L) σ (b c))) t) i =
        halveN (P * 2 ^ L) σ (fun t => ∑ c ∈ s, negaN (2 * (P * 2 ^ L)) (a c) (b c) t) i := by
    intro σ hσ i hi
    have hF : (karaUp L (P * 2 ^ L) fun p t => ∑ c ∈ s,
          convN P (karaLeaf p (P * 2 ^ L) (halveN (P * 2 ^ L) σ (a c)))
            (karaLeaf p (P * 2 ^ L) (halveN (P * 2 ^ L) σ (b c))) t) =
        fun t => ∑ c ∈ s, convN (P * 2 ^ L) (halveN (P * 2 ^ L) σ (a c)) (halveN (P * 2 ^ L) σ (b c)) t := by
      funext t
      rw [karaUp_sum s L (P * 2 ^ L) (fun c p => convN P (karaLeaf p (P * 2 ^ L) (halveN (P * 2 ^ L) σ (a c)))
        (karaLeaf p (P * 2 ^ L) (halveN (P * 2 ^ L) σ (b c)))) t]
      exact sum_congr rfl fun c _ => congrFun (karaUp_leaves L P _ _) t
    rw [hF, foldBack_sum, halveN_sum]
    exact sum_congr rfl fun c _ => (negaN_halve σ hσ (a c) (b c) hi).symm
  exact crtJoin_halve r half halfOverR h2 h2r (fun t => ∑ c ∈ s, negaN (2 * (P * 2 ^ L)) (a c) (b c) t) _ _
    (e r hr) (e (-r) (by rw [neg_mul_neg]; exact hr)) hk

end Product

/-! ## v1: `q = 2^64 − 59`, three levels of Karatsuba on each half -/

section V1

open Params

/-- The coefficients of `a` as a sequence, zero from `N` on. -/
def zseq {q N : ℕ} (a : RqC q N) (i : ℕ) : ZMod q :=
  if h : i < N then a.zcoeff ⟨i, h⟩ else 0

/-- `RqC`'s product in sequences. -/
theorem zcoeff_mul_negaN {q N : ℕ} [NeZero q] (x y : RqC q N) (k : Fin N) :
    (x * y).zcoeff k = negaN N (zseq x) (zseq y) k := by
  rw [RqC.zcoeff_mul, negaN, ← Fin.sum_univ_eq_sum_range]
  refine sum_congr rfl fun i _ => ?_
  rw [← Fin.sum_univ_eq_sum_range]
  refine sum_congr rfl fun j _ => ?_
  simp [zseq]

theorem zcoeff_sum {q N : ℕ} [Fact (1 < q)] [NeZero N] {ι : Type*} (s : Finset ι) (f : ι → RqC q N) :
    (∑ c ∈ s, f c).zcoeff = ∑ c ∈ s, (f c).zcoeff := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [RqC.zcoeff_zero]
  | insert c s hc ih => rw [sum_insert hc, sum_insert hc, RqC.zcoeff_add, ih]

/-- Rust's `R`, `2^((q−1)/4) mod q`. -/
def crtR : Fin v1Modulus :=
  ⟨2296021864060584341, by unfold v1Modulus; decide⟩

/-- Rust's `HALF`, `(q + 1)/2`. -/
def crtHalf : Fin v1Modulus :=
  ⟨9223372036854775779, by unfold v1Modulus; decide⟩

/-- Rust's `HALF_OVER_R`, `−r/2`. -/
def crtHalfOverR : Fin v1Modulus :=
  ⟨8075361104824483608, by unfold v1Modulus; decide⟩

theorem crtR_mul_self : toZ crtR * toZ crtR = -1 := by
  rw [← toZ_mul, ← toZ_one, ← toZ_neg]
  exact congrArg toZ (by decide)

theorem two_mul_crtHalf : 2 * toZ crtHalf = 1 := by
  rw [two_mul, ← toZ_add, ← toZ_one]
  exact congrArg toZ (by decide)

theorem two_mul_crtR_mul_crtHalfOverR : 2 * toZ crtR * toZ crtHalfOverR = 1 := by
  rw [two_mul, ← toZ_add, ← toZ_mul, ← toZ_one]
  exact congrArg toZ (by decide)

/-- A slot's natural sum of word products, `∑_{i + j = t; i, j < P} u_i v_j`: what Rust's slot
holds as its 128 bits and its count of wraps. -/
def convNat (P : ℕ) (u v : ℕ → ℕ) (t : ℕ) : ℕ :=
  ∑ i ∈ range P, ∑ j ∈ range P, if i + j = t then u i * v j else 0

/-- The canonical words of the leaf operand at path `p` of `a`'s half at `s`. -/
def leafWords (s : ZMod v1Modulus) (p : List (Fin 3)) (a : RqC v1Modulus 64) (i : ℕ) : ℕ :=
  (karaLeaf p 32 (halveN 32 s (zseq a)) i).val

/-- A leaf's words are canonical: the sums of Karatsuba's parts are reduced, so no word reaches `q`
and every word product is below `2^128`. -/
theorem leafWords_lt (s : ZMod v1Modulus) (p : List (Fin 3)) (a : RqC v1Modulus 64) (i : ℕ) :
    leafWords s p a i < v1Modulus :=
  ZMod.val_lt _

theorem convNat_cast {q : ℕ} [NeZero q] (P : ℕ) (x y : ℕ → ZMod q) (t : ℕ) :
    ((convNat P (fun i => (x i).val) (fun j => (y j).val) t : ℕ) : ZMod q) = convN P x y t := by
  simp only [convNat, convN, Nat.cast_sum, Nat.cast_ite, Nat.cast_mul, ZMod.natCast_zmod_val, Nat.cast_zero]

/-- The residues of the summed natural slots are the sums of the leaves' convolutions. -/
theorem slots_v1 {ι : Type*} (s : Finset ι) (σ : ZMod v1Modulus) (a b : ι → RqC v1Modulus 64) :
    (fun p t => ((∑ c ∈ s, convNat 4 (leafWords σ p (a c)) (leafWords σ p (b c)) t : ℕ) : ZMod v1Modulus)) =
      fun p t => ∑ c ∈ s, convN 4 (karaLeaf p 32 (halveN 32 σ (zseq (a c))))
        (karaLeaf p 32 (halveN 32 σ (zseq (b c)))) t := by
  funext p t
  push_cast
  exact sum_congr rfl fun c _ => convNat_cast 4 _ _ t

/-- v1's product as Rust computes it. For any columns `c`, coefficient `k` of `∑_c a_c * b_c` is the
CRT join, by `HALF` and `HALF_OVER_R`, of the halves at `r` and `−r`, each the fold back by
`X^32 = ±r` of three levels of Karatsuba's join of the residues of the leaves' natural slot sums,
the leaves being pieces of 4 words. -/
theorem crt_kara_v1 {ι : Type*} (s : Finset ι) (a b : ι → RqC v1Modulus 64) (k : Fin 64) :
    (∑ c ∈ s, a c * b c).zcoeff k =
      crtJoin 32 (toZ crtHalf) (toZ crtHalfOverR)
        (foldBack 32 (toZ crtR) (karaUp 3 32 fun p t =>
          ((∑ c ∈ s, convNat 4 (leafWords (toZ crtR) p (a c)) (leafWords (toZ crtR) p (b c)) t : ℕ) :
            ZMod v1Modulus)))
        (foldBack 32 (-toZ crtR) (karaUp 3 32 fun p t =>
          ((∑ c ∈ s, convNat 4 (leafWords (-toZ crtR) p (a c)) (leafWords (-toZ crtR) p (b c)) t : ℕ) :
            ZMod v1Modulus))) k := by
  rw [slots_v1, slots_v1, crt_kara_sum s 3 4 32 (by norm_num) _ _ _ crtR_mul_self two_mul_crtHalf
    two_mul_crtR_mul_crtHalfOverR _ _ (show (k : ℕ) < 2 * 32 by omega), zcoeff_sum, Finset.sum_apply]
  exact sum_congr rfl fun c _ => zcoeff_mul_negaN (a c) (b c) k

/-- Slot 63 of each half's join is empty, so Rust keeps 63 slots and folds back the first 31. -/
theorem crt_kara_top_v1 {ι : Type*} (s : Finset ι) (σ : ZMod v1Modulus) (a b : ι → RqC v1Modulus 64) :
    karaUp 3 32 (fun p t =>
      ((∑ c ∈ s, convNat 4 (leafWords σ p (a c)) (leafWords σ p (b c)) t : ℕ) : ZMod v1Modulus)) 63 = 0 := by
  rw [slots_v1, karaUp_sum s 3 32 (fun c p => convN 4 (karaLeaf p 32 (halveN 32 σ (zseq (a c))))
    (karaLeaf p 32 (halveN 32 σ (zseq (b c)))))]
  exact sum_eq_zero fun c _ => (congrFun (karaUp_leaves 3 4 _ _) 63).trans (convN_eq_zero _ _ (by norm_num))

/-! ## Rust's slots -/

/-- A slot sums at most `P` products a column: with every word at most `M`, `convNat P u v t ≤ P M²`. -/
theorem convNat_le (P M : ℕ) (u v : ℕ → ℕ) (hu : ∀ i, u i ≤ M) (hv : ∀ j, v j ≤ M) (t : ℕ) :
    convNat P u v t ≤ P * (M * M) := by
  unfold convNat
  calc ∑ i ∈ range P, ∑ j ∈ range P, (if i + j = t then u i * v j else 0)
      ≤ ∑ _i ∈ range P, M * M := sum_le_sum fun i _ => by
        rw [← sum_filter]
        calc ∑ j ∈ (range P).filter (fun j => i + j = t), u i * v j
            ≤ ∑ _j ∈ (range P).filter (fun j => i + j = t), M * M :=
              sum_le_sum fun j _ => Nat.mul_le_mul (hu i) (hv j)
          _ = ((range P).filter (fun j => i + j = t)).card * (M * M) := by rw [sum_const, smul_eq_mul]
          _ ≤ 1 * (M * M) := Nat.mul_le_mul_right _ (card_le_one.mpr fun a ha b hb => by
              simp only [mem_filter] at ha hb
              omega)
          _ = M * M := one_mul _
    _ = P * (M * M) := by rw [sum_const, card_range, smul_eq_mul]

/-- Rust's wrap count of a slot. If the products added to it, `xs`, are those of `n ≤ 2^49` columns
of 4-word leaves of canonical words, the count stays below `2^51`, where `reduce_wide`'s
`59² · count` stays below `q`; and the slot is exact (`lazy_sum`), so `lazy_residue` reduces it. -/
theorem slot_wraps_lt_v1 {ι : Type*} (s : Finset ι) (hs : s.card ≤ 2 ^ 49) (u v : ι → ℕ → ℕ)
    (hu : ∀ c i, u c i < v1Modulus) (hv : ∀ c j, v c j < v1Modulus) (t : ℕ) (xs : List ℕ)
    (hxs : xs.sum = ∑ c ∈ s, convNat 4 (u c) (v c) t) : (xs.foldl lazyStep (0, 0)).2 < 2 ^ 51 := by
  have h := lazy_sum xs (0, 0)
  simp only [mul_zero, add_zero, zero_add] at h
  have hM : (v1Modulus - 1) * (v1Modulus - 1) < 2 ^ 128 := by unfold v1Modulus; norm_num
  have hb : ∑ c ∈ s, convNat 4 (u c) (v c) t ≤ s.card * (4 * ((v1Modulus - 1) * (v1Modulus - 1))) := by
    calc _ ≤ ∑ _c ∈ s, 4 * ((v1Modulus - 1) * (v1Modulus - 1)) := sum_le_sum fun c _ =>
          convNat_le 4 _ _ _ (fun i => Nat.le_sub_one_of_lt (hu c i)) (fun j => Nat.le_sub_one_of_lt (hv c j)) t
      _ = _ := by rw [sum_const, smul_eq_mul]
  have h3 : s.card * (4 * ((v1Modulus - 1) * (v1Modulus - 1))) < 2 ^ 128 * 2 ^ 51 :=
    calc s.card * (4 * ((v1Modulus - 1) * (v1Modulus - 1)))
        ≤ 2 ^ 49 * (4 * ((v1Modulus - 1) * (v1Modulus - 1))) := Nat.mul_le_mul_right _ hs
      _ < 2 ^ 49 * (4 * 2 ^ 128) := by gcongr
      _ = 2 ^ 128 * 2 ^ 51 := by norm_num
  have h4 : 2 ^ 128 * (xs.foldl lazyStep (0, 0)).2 < 2 ^ 128 * 2 ^ 51 := by
    calc 2 ^ 128 * (xs.foldl lazyStep (0, 0)).2 ≤ xs.sum := by rw [← h]; exact Nat.le_add_left _ _
      _ < 2 ^ 128 * 2 ^ 51 := by rw [hxs]; exact lt_of_le_of_lt hb h3
  exact Nat.lt_of_mul_lt_mul_left h4

/-- A lazy sum's low part stays below `2^128` from a start below it. -/
theorem lazy_fst_lt (xs : List ℕ) {s : ℕ × ℕ} (hs : s.1 < 2 ^ 128) : (xs.foldl lazyStep s).1 < 2 ^ 128 := by
  induction xs generalizing s with
  | nil => exact hs
  | cons x xs ih => exact ih (Nat.mod_lt _ (by positivity))

/-- Rust's tile step (`Products::add`). A tile sums a slot's products of the tile as a lazy sum of
its own from `(0, 0)` and adds it to the slot `s` once: the low parts with their carry, and the
counts with that carry. The slot then holds what the products added one at a time give, so
`lazy_residue` and `slot_wraps_lt_v1` read it unchanged. -/
theorem lazy_tile (s : ℕ × ℕ) (hs : s.1 < 2 ^ 128) (xs : List ℕ) :
    ((s.1 + (xs.foldl lazyStep (0, 0)).1) % 2 ^ 128,
      s.2 + (xs.foldl lazyStep (0, 0)).2 + (s.1 + (xs.foldl lazyStep (0, 0)).1) / 2 ^ 128) =
      xs.foldl lazyStep s := by
  have h0 := lazy_sum xs (0, 0)
  have h1 := lazy_sum xs s
  have l1 := lazy_fst_lt xs hs
  have l0 := lazy_fst_lt xs (s := (0, 0)) (by norm_num)
  generalize xs.foldl lazyStep (0, 0) = t at *
  generalize xs.foldl lazyStep s = u at *
  generalize xs.sum = n at *
  obtain ⟨s1, s2⟩ := s
  obtain ⟨t1, t2⟩ := t
  obtain ⟨u1, u2⟩ := u
  simp only [mul_zero, add_zero, zero_add] at h0 h1 l0 l1 hs ⊢
  ext <;> simp only <;> omega

end V1

end ProtogaLattice.Exec
