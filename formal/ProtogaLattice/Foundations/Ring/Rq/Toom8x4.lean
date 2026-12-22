import ProtogaLattice.Foundations.Ring.Rq.Crt
import ProtogaLattice.Spec.Parameters.Modulus

/-!
# Word bounds and lazy accumulation of the Toom-8 × Toom-4 ring dot product

Rust's `Toom8Pieces` and `Toom8Products` (`crates/pgl-arith/src/rq/toom.rs`) compute a dot product
of elements of `R_q = F_q[X]/(X^64 + 1)` at v1's `q = 2^64 − 59`.
`Toom8Pieces::prepare` reduces an operand modulo each factor `X^32 ∓ r` of `X^64 + 1`
(`Foundations.Ring.Rq.Crt`) and evaluates each half at 15 by 7 points with shifts and additions.
`Toom8Products` sums the 105 word products of a half in a lane of 128 bits and a count of wraps,
and `Fq::reduce_wide` (`fold_wide` in `crates/pgl-arith/src/fq.rs`) reduces each lane once.
`Proofs.Ring.Rq.Toom8x4` proves the interpolation and the join of the halves.

All values are natural numbers, so a stated bound is the absence of a wrap in Rust's word.

* `residueWord v` models `residue_word`. For `v < 2^121` its high fold stays below `2^63`, it
  fits a `u64` (`residueWord_lt`) and it is congruent to `v` modulo `q` (`residueWord_cast`).
* `tFold hi` models `t_fold` of `Toom8Pieces::prepare`. For canonical words it stays below `9 q`
  (`tFold_lt_nine_Q`), both half sums stay below `2^121` (`prepare_halves_bounds`), and their
  residue words are `lo ± r · hi` modulo `q` (`prepare_h0_cast`, `prepare_h1_cast`).
* `pairShift0_bounds`, `pairShift_bounds` and `evalToom4_bounds`: on any `u64` inputs, the biases
  of `pair_shift_0`, `pair_shift<S>` for `S ≤ 3` and `eval_toom4` exceed what they are subtracted
  from, and every sum stays below `2^121`.
* `foldWide lo hi` models `fold_wide`. For `lo < 2^128` and `hi ≤ foldWideMaxHi` it is the
  canonical residue of `lo + 2^128 · hi` (`foldWide_exact`). A lane of at most
  `toom8MaxProducts = foldWideMaxHi + 1` products of two `u64` words keeps its count of wraps below
  its number of products (`toom8_acc_wraps_lt`) and reduces to the residue of its exact sum
  (`toom8_acc_capacity_v1`).
* `lazyMerge`, `lazyAddContiguous` and `lazyAddPairContiguous` model one lane of
  `Toom8Products::merge`, `add_contiguous` and `add_pair_contiguous`. `LazySched` is an order of
  accumulation built from them and `add`. Every order computes the lane of the exact sum
  (`LazySched.run_eq_divMod`), so two orders over a permutation of the same products agree
  (`LazySched.run_eq_of_perm`). For at most `toom8MaxProducts` products no `u64` value of an order
  wraps (`LazySched.u64Safe`) and `foldWide` gives the canonical residue (`LazySched.capacity_v1`).
-/

namespace ProtogaLattice.Exec.Toom8x4

open ProtogaLattice.Params

/-! ## `residue_word` and the halves of `Toom8Pieces::prepare` -/

/-- Model of `residue_word(value: u128) -> u64` in `toom.rs`. -/
def residueWord (v : ℕ) : ℕ :=
  let hi := (v / 2 ^ 64) * 59
  let s := v % 2 ^ 64 + hi
  if 2 ^ 64 ≤ s then s - 2 ^ 64 + 59 else s

/-- `two_pow_64_v1` on the natural number `2^64`. -/
theorem two_pow_64_cast_v1 : ((2 ^ 64 : ℕ) : ZMod v1Modulus) = (59 : ZMod v1Modulus) := by
  rw [Nat.cast_pow, Nat.cast_ofNat]
  exact two_pow_64_v1

/-- `residue_word` never overflows `u64` (and its high fold `(v >> 64) * 59` stays below `2^63`)
for every `v < 2^121`. -/
theorem residueWord_lt {v : ℕ} (hv : v < 2 ^ 121) :
    (v / 2 ^ 64) * 59 < 2 ^ 63 ∧ residueWord v < 2 ^ 64 := by
  have hq : v / 2 ^ 64 < 2 ^ 57 := by
    have : 2 ^ 121 = 2 ^ 57 * 2 ^ 64 := by norm_num
    rw [this] at hv
    exact Nat.div_lt_of_lt_mul hv
  have hhi : (v / 2 ^ 64) * 59 < 2 ^ 63 := by omega
  have hrem : v % 2 ^ 64 < 2 ^ 64 := Nat.mod_lt _ (by positivity)
  refine ⟨hhi, ?_⟩
  unfold residueWord
  dsimp only
  split_ifs <;> omega

/-- `residue_word(v)` is congruent to `v` modulo `v1Modulus` for every `v < 2^121`. -/
theorem residueWord_cast {v : ℕ} (hv : v < 2 ^ 121) :
    ((residueWord v : ℕ) : ZMod v1Modulus) = (v : ZMod v1Modulus) := by
  have hsplit : v = 2 ^ 64 * (v / 2 ^ 64) + v % 2 ^ 64 := (Nat.div_add_mod v (2 ^ 64)).symm
  have hhi_lt : (v / 2 ^ 64) * 59 < 2 ^ 63 := (residueWord_lt hv).1
  have hrem_lt : v % 2 ^ 64 < 2 ^ 64 := Nat.mod_lt _ (by positivity)
  have hv_cast : (v : ZMod v1Modulus) = ((v % 2 ^ 64 + (v / 2 ^ 64) * 59 : ℕ) : ZMod v1Modulus) := by
    conv_lhs => rw [hsplit]
    simp only [Nat.cast_add, Nat.cast_mul, two_pow_64_cast_v1]
    norm_num
    ring
  rw [hv_cast]
  unfold residueWord
  dsimp only
  split_ifs with hge
  · set s := v % 2 ^ 64 + (v / 2 ^ 64) * 59
    have hs_eq : s = 2 ^ 64 + (s - 2 ^ 64) := by omega
    conv_rhs => rw [hs_eq]
    rw [Nat.cast_add, Nat.cast_add, two_pow_64_cast_v1]
    have h59 : ((59 : ℕ) : ZMod v1Modulus) = 59 := rfl
    rw [h59]
    ring
  · rfl

/-- Model of `t_fold` in `Toom8Pieces::prepare`: `(p >> 64) * 59 + (p as u64)` for `p = R * hi`. -/
def tFold (hi : ℕ) : ℕ :=
  let p := crtR.val * hi
  (p / 2 ^ 64) * 59 + p % 2 ^ 64

/-- For every canonical word `hi < v1Modulus`, `t_fold < 9 * v1Modulus`, so
`lo + 9 * Q - t_fold` in `Toom8Pieces::prepare` does not underflow. -/
theorem tFold_lt_nine_Q {hi : ℕ} (hhi : hi < v1Modulus) : tFold hi < 9 * v1Modulus := by
  unfold tFold
  dsimp only
  have hR : crtR.val = 2296021864060584341 := rfl
  have hQ : v1Modulus = 18446744073709551557 := rfl
  have hp : crtR.val * hi ≤ crtR.val * (v1Modulus - 1) :=
    Nat.mul_le_mul_left _ (Nat.le_sub_one_of_lt hhi)
  have hdiv : crtR.val * hi / 2 ^ 64 ≤ crtR.val * (v1Modulus - 1) / 2 ^ 64 :=
    Nat.div_le_div_right hp
  have hrem : crtR.val * hi % 2 ^ 64 < 2 ^ 64 := Nat.mod_lt _ (by positivity)
  have hnum : crtR.val * (v1Modulus - 1) / 2 ^ 64 * 59 + 2 ^ 64 ≤ 9 * v1Modulus := by
    rw [hR, hQ]; norm_num
  omega

/-- Both CRT half-preparation sums `lo + t_fold` and `lo + 9*Q - t_fold` stay strictly
below `2^121` (the `residue_word` precondition). -/
theorem prepare_halves_bounds {lo hi : ℕ} (hlo : lo < v1Modulus) (hhi : hi < v1Modulus) :
    lo + tFold hi < 2 ^ 121 ∧ lo + 9 * v1Modulus - tFold hi < 2 ^ 121 := by
  have ht := tFold_lt_nine_Q hhi
  have hQ : v1Modulus = 18446744073709551557 := rfl
  constructor <;> omega

/-- Modular congruence of `tFold`: `(tFold hi : ZMod v1Modulus) = toZ crtR * hi`. -/
theorem tFold_cast (hi : ℕ) :
    ((tFold hi : ℕ) : ZMod v1Modulus) = toZ crtR * (hi : ZMod v1Modulus) := by
  unfold tFold
  dsimp only
  have hsplit : crtR.val * hi = 2 ^ 64 * (crtR.val * hi / 2 ^ 64) + crtR.val * hi % 2 ^ 64 :=
    (Nat.div_add_mod _ _).symm
  have hRcast : ((crtR.val : ℕ) : ZMod v1Modulus) = toZ crtR := rfl
  rw [← hRcast, ← Nat.cast_mul]
  conv_rhs => rw [hsplit]
  simp only [Nat.cast_add, Nat.cast_mul, two_pow_64_cast_v1]
  norm_num
  ring

/-- `h0[i] = residue_word(lo + t_fold)` computes `lo + R * hi (mod q)`. -/
theorem prepare_h0_cast {lo hi : ℕ} (hlo : lo < v1Modulus) (hhi : hi < v1Modulus) :
    ((residueWord (lo + tFold hi) : ℕ) : ZMod v1Modulus) =
      (lo : ZMod v1Modulus) + toZ crtR * (hi : ZMod v1Modulus) := by
  rw [residueWord_cast (prepare_halves_bounds hlo hhi).1, Nat.cast_add, tFold_cast]

/-- `h1[i] = residue_word(lo + 9*Q - t_fold)` computes `lo - R * hi (mod q)`. -/
theorem prepare_h1_cast {lo hi : ℕ} (hlo : lo < v1Modulus) (hhi : hi < v1Modulus) :
    ((residueWord (lo + 9 * v1Modulus - tFold hi) : ℕ) : ZMod v1Modulus) =
      (lo : ZMod v1Modulus) + (-toZ crtR) * (hi : ZMod v1Modulus) := by
  have ht := tFold_lt_nine_Q hhi
  rw [residueWord_cast (prepare_halves_bounds hlo hhi).2]
  have hle : tFold hi ≤ lo + 9 * v1Modulus := by omega
  rw [Nat.cast_sub hle, Nat.cast_add, Nat.cast_mul, ZMod.natCast_self, mul_zero, add_zero, tFold_cast]
  ring

/-! ## The 15 Toom-8 and 7 Toom-4 evaluations on any `u64` inputs -/

/-- Bounds of `pair_shift_0` (`toom.rs`), whose bias `5 q` exceeds the odd sum,
on arbitrary non-canonical `u64` inputs `x i < 2^64`. -/
theorem pairShift0_bounds (x : Fin 8 → ℕ) (hx : ∀ i, x i < 2 ^ 64) :
    let even := x 0 + x 2 + (x 4 + x 6)
    let odd := x 1 + x 3 + (x 5 + x 7)
    odd < 5 * v1Modulus ∧ even + odd < 2 ^ 67 ∧ even + odd < 2 ^ 121 ∧
      even + 5 * v1Modulus - odd < 2 ^ 68 ∧ even + 5 * v1Modulus - odd < 2 ^ 121 := by
  have h0 := hx 0; have h1 := hx 1; have h2 := hx 2; have h3 := hx 3
  have h4 := hx 4; have h5 := hx 5; have h6 := hx 6; have h7 := hx 7
  have hQ : v1Modulus = 18446744073709551557 := rfl
  dsimp only
  refine ⟨by omega, by omega, by omega, by omega, by omega⟩

/-- Odd-index weight sum `2^S + 2^(3S) + 2^(5S) + 2^(7S)` in `pair_shift<S>`. -/
def pairShiftOddCoeff (S : ℕ) : ℕ :=
  2 ^ S + 2 ^ (3 * S) + 2 ^ (5 * S) + 2 ^ (7 * S)

/-- Bounds of `pair_shift<S>` (`toom.rs`), whose bias exceeds the odd sum, for every `S ≤ 3`
on arbitrary non-canonical `u64` inputs `x i < 2^64`. Both sums stay below `2^86 < 2^121`. -/
theorem pairShift_bounds (S : ℕ) (hS : S ≤ 3) (x : Fin 8 → ℕ) (hx : ∀ i, x i < 2 ^ 64) :
    let even := (x 0 + x 2 * 2 ^ (2 * S)) + (x 4 + x 6 * 2 ^ (2 * S)) * 2 ^ (4 * S)
    let odd := ((x 1 + x 3 * 2 ^ (2 * S)) + (x 5 + x 7 * 2 ^ (2 * S)) * 2 ^ (4 * S)) * 2 ^ S
    let bias := v1Modulus * (pairShiftOddCoeff S + 1)
    odd < bias ∧ even + odd < 2 ^ 86 ∧ even + odd < 2 ^ 121 ∧
      even + bias - odd < 2 ^ 86 ∧ even + bias - odd < 2 ^ 121 := by
  have h0 := hx 0; have h1 := hx 1; have h2 := hx 2; have h3 := hx 3
  have h4 := hx 4; have h5 := hx 5; have h6 := hx 6; have h7 := hx 7
  have hQ : v1Modulus = 18446744073709551557 := rfl
  dsimp only [pairShiftOddCoeff]
  interval_cases S <;> norm_num only [hQ] at * <;> refine ⟨by omega, by omega, by omega, by omega, by omega⟩

/-- Bounds of `eval_toom4` (`toom.rs`), whose biases `3 q` and `11 q` exceed the odd sums,
on arbitrary non-canonical `u64` inputs `c i < 2^64`. All intermediate sums stay below `2^68 < 2^121`. -/
theorem evalToom4_bounds (c : Fin 4 → ℕ) (hc : ∀ i, c i < 2 ^ 64) :
    let e1 := c 0 + c 2
    let o1 := c 1 + c 3
    let e2 := c 0 + c 2 * 4
    let o2 := (c 1 + c 3 * 4) * 2
    let r2 := (((c 0 * 2 + c 1) * 2 + c 2) * 2) + c 3
    o1 < 3 * v1Modulus ∧
    e1 + o1 < 2 ^ 66 ∧ e1 + o1 < 2 ^ 121 ∧
    e1 + 3 * v1Modulus - o1 < 2 ^ 67 ∧ e1 + 3 * v1Modulus - o1 < 2 ^ 121 ∧
    o2 < 11 * v1Modulus ∧
    e2 + o2 < 2 ^ 68 ∧ e2 + o2 < 2 ^ 121 ∧
    e2 + 11 * v1Modulus - o2 < 2 ^ 68 ∧ e2 + 11 * v1Modulus - o2 < 2 ^ 121 ∧
    r2 < 2 ^ 68 ∧ r2 < 2 ^ 121 := by
  have h0 := hc 0; have h1 := hc 1; have h2 := hc 2; have h3 := hc 3
  have hQ : v1Modulus = 18446744073709551557 := rfl
  dsimp only
  refine ⟨by omega, by omega, by omega, by omega, by omega, by omega,
          by omega, by omega, by omega, by omega, by omega, by omega⟩

def halfRoot (h : Fin 2) : ZMod v1Modulus :=
  if h = 0 then toZ crtR else -toZ crtR

def halfWord (a : RqC v1Modulus 64) (h : Fin 2) (i : Fin 32) : ℕ :=
  let lo := (a.coeff ⟨i, by omega⟩).val
  let t := tFold (a.coeff ⟨i.val + 32, by omega⟩).val
  residueWord (if h = 0 then lo + t else lo + 9 * v1Modulus - t)

def pairShift0 (x : Fin 8 → ℕ) : ℕ × ℕ :=
  let even := x 0 + x 2 + (x 4 + x 6)
  let odd := x 1 + x 3 + (x 5 + x 7)
  (residueWord (even + odd), residueWord (even + 5 * v1Modulus - odd))

def shiftSums (S : ℕ) (x : Fin 8 → ℕ) : ℕ × ℕ :=
  let even := (x 0 + x 2 * 2 ^ (2 * S)) + (x 4 + x 6 * 2 ^ (2 * S)) * 2 ^ (4 * S)
  let odd := ((x 1 + x 3 * 2 ^ (2 * S)) + (x 5 + x 7 * 2 ^ (2 * S)) * 2 ^ (4 * S)) * 2 ^ S
  (even, odd)

def posShift (S : ℕ) (x : Fin 8 → ℕ) : ℕ :=
  let (even, odd) := shiftSums S x
  residueWord (even + odd)

def pairShift (S : ℕ) (x : Fin 8 → ℕ) : ℕ × ℕ :=
  let (even, odd) := shiftSums S x
  let bias := v1Modulus * (pairShiftOddCoeff S + 1)
  (residueWord (even + odd), residueWord (even + bias - odd))

def evalToom8 (x : Fin 8 → ℕ) (i : Fin 15) : ℕ :=
  let rev := fun j : Fin 8 => x j.rev
  match i with
  | 0 => x 0
  | 1 => x 7
  | 2 => (pairShift0 x).1
  | 3 => (pairShift0 x).2
  | 4 => (pairShift 1 x).1
  | 5 => (pairShift 1 x).2
  | 6 => (pairShift 2 x).1
  | 7 => (pairShift 2 x).2
  | 8 => (pairShift 3 x).1
  | 9 => (pairShift 3 x).2
  | 10 => (pairShift 1 rev).1
  | 11 => (pairShift 1 rev).2
  | 12 => (pairShift 2 rev).1
  | 13 => (pairShift 2 rev).2
  | 14 => posShift 3 rev

def evalToom4 (c : Fin 4 → ℕ) (p : Fin 7) : ℕ :=
  let e1 := c 0 + c 2
  let o1 := c 1 + c 3
  let e2 := c 0 + c 2 * 4
  let o2 := (c 1 + c 3 * 4) * 2
  let r2 := ((c 0 * 2 + c 1) * 2 + c 2) * 2
  match p with
  | 0 => c 0
  | 1 => c 3
  | 2 => residueWord (e1 + o1)
  | 3 => residueWord (e1 + 3 * v1Modulus - o1)
  | 4 => residueWord (e2 + o2)
  | 5 => residueWord (e2 + 11 * v1Modulus - o2)
  | 6 => residueWord (r2 + c 3)

def prepareHalf (half : Fin 32 → ℕ) (i : Fin 15) (p : Fin 7) : ℕ :=
  evalToom4 (fun k => evalToom8 (fun j => half ⟨4 * j.val + k.val, by omega⟩) i) p

/-- Word at offset `105 * h + 7 * i + p` of `Toom8Pieces::prepare` in `rq/toom.rs`. -/
def preparePieces (a : RqC v1Modulus 64) (h : Fin 2) : Fin 15 → Fin 7 → ℕ :=
  prepareHalf (halfWord a h)

theorem halfWord_lt (a : RqC v1Modulus 64) (h : Fin 2) (i : Fin 32) :
    halfWord a h i < 2 ^ 64 := by
  have hb := prepare_halves_bounds (a.coeff ⟨i, by omega⟩).isLt
    (a.coeff ⟨i.val + 32, by omega⟩).isLt
  unfold halfWord
  apply (residueWord_lt _).2
  split
  · exact hb.1
  · exact hb.2

theorem pairShift_lt (S : ℕ) (hS : S ≤ 3) (x : Fin 8 → ℕ) (hx : ∀ j, x j < 2 ^ 64) :
    (pairShift S x).1 < 2 ^ 64 ∧ (pairShift S x).2 < 2 ^ 64 := by
  obtain ⟨_, _, hp, _, hm⟩ := pairShift_bounds S hS x hx
  exact ⟨(residueWord_lt hp).2, (residueWord_lt hm).2⟩

theorem evalToom8_lt (x : Fin 8 → ℕ) (hx : ∀ j, x j < 2 ^ 64) (i : Fin 15) :
    evalToom8 x i < 2 ^ 64 := by
  obtain ⟨_, _, hp, _, hm⟩ := pairShift0_bounds x hx
  have f := fun S hS => pairShift_lt S hS x hx
  have r := fun S hS => pairShift_lt S hS (fun j => x j.rev) (fun j => hx j.rev)
  fin_cases i
  · exact hx 0
  · exact hx 7
  · exact (residueWord_lt hp).2
  · exact (residueWord_lt hm).2
  · exact (f 1 (by decide)).1
  · exact (f 1 (by decide)).2
  · exact (f 2 (by decide)).1
  · exact (f 2 (by decide)).2
  · exact (f 3 (by decide)).1
  · exact (f 3 (by decide)).2
  · exact (r 1 (by decide)).1
  · exact (r 1 (by decide)).2
  · exact (r 2 (by decide)).1
  · exact (r 2 (by decide)).2
  · exact (r 3 (by decide)).1

theorem evalToom4_lt (c : Fin 4 → ℕ) (hc : ∀ k, c k < 2 ^ 64) (p : Fin 7) :
    evalToom4 c p < 2 ^ 64 := by
  obtain ⟨_, _, hp1, _, hm1, _, _, hp2, _, hm2, _, hr⟩ := evalToom4_bounds c hc
  fin_cases p
  · exact hc 0
  · exact hc 3
  · exact (residueWord_lt hp1).2
  · exact (residueWord_lt hm1).2
  · exact (residueWord_lt hp2).2
  · exact (residueWord_lt hm2).2
  · exact (residueWord_lt hr).2

theorem preparePieces_lt (a : RqC v1Modulus 64) (h : Fin 2) (i : Fin 15) (p : Fin 7) :
    preparePieces a h i p < 2 ^ 64 := by
  unfold preparePieces prepareHalf
  apply evalToom4_lt
  intro k
  apply evalToom8_lt
  intro j
  exact halfWord_lt a h _

/-! ## The capacity of a lane and `Fq::reduce_wide` -/

/-- The largest wrap count `hi` that `Fq::reduce_wide` (`fold_wide` in `fq.rs`) takes
without wrapping `hi * 59^2` in `u64`: `⌊(2^64 - 1) / 3481⌋ = 5299265749413832 > 2^52`. -/
def foldWideMaxHi : ℕ := 5299265749413832

/-- The largest number of accumulated ring products per `Toom8Products` lane before `hi`
can exceed `foldWideMaxHi`: `N_max = foldWideMaxHi + 1 = 5299265749413833`. -/
def toom8MaxProducts : ℕ := foldWideMaxHi + 1

/-- Model of `fold_wide(lo: u128, hi: u64) -> u64` in `fq.rs`. -/
def foldWide (lo hi : ℕ) : ℕ :=
  let t := (lo / 2 ^ 64) * 59 + lo % 2 ^ 64 + hi * 3481
  let top := t / 2 ^ 64
  let add := (top + 1) * 59
  let sum := t % 2 ^ 64 + add
  if 2 ^ 64 ≤ sum then sum - 2 ^ 64 else sum - 59

/-- For `lo < 2^128` and `hi ≤ foldWideMaxHi`, `hi * 3481 < 2^64`, so `hi.wrapping_mul(EPS * EPS)`
does not wrap, and `fold_wide(lo, hi)` is the canonical residue (`< v1Modulus`) of
`lo + 2^128 * hi`. -/
theorem foldWide_exact {lo hi : ℕ} (hlo : lo < 2 ^ 128) (hhi : hi ≤ foldWideMaxHi) :
    hi * 3481 < 2 ^ 64 ∧
    foldWide lo hi < v1Modulus ∧
    ((foldWide lo hi : ℕ) : ZMod v1Modulus) = ((lo + 2 ^ 128 * hi : ℕ) : ZMod v1Modulus) := by
  have hhi_mul : hi * 3481 < 2 ^ 64 := by unfold foldWideMaxHi at hhi; omega
  have hlo1 : lo / 2 ^ 64 < 2 ^ 64 := by
    have : 2 ^ 128 = 2 ^ 64 * 2 ^ 64 := by norm_num
    rw [this] at hlo
    exact Nat.div_lt_of_lt_mul hlo
  have hlo0 : lo % 2 ^ 64 < 2 ^ 64 := Nat.mod_lt _ (by positivity)
  set t := (lo / 2 ^ 64) * 59 + lo % 2 ^ 64 + hi * 3481
  have ht_lt : t < 61 * 2 ^ 64 := by omega
  have htop : t / 2 ^ 64 ≤ 60 := by
    have : t < 61 * 2 ^ 64 := ht_lt
    omega
  have hadd : (t / 2 ^ 64 + 1) * 59 ≤ 3599 := by omega
  have htrem : t % 2 ^ 64 < 2 ^ 64 := Nat.mod_lt _ (by positivity)
  have hQ : v1Modulus = 2 ^ 64 - 59 := v1Modulus_eq
  have hltQ : foldWide lo hi < v1Modulus := by
    unfold foldWide
    change (if 2 ^ 64 ≤ t % 2 ^ 64 + (t / 2 ^ 64 + 1) * 59
            then t % 2 ^ 64 + (t / 2 ^ 64 + 1) * 59 - 2 ^ 64
            else t % 2 ^ 64 + (t / 2 ^ 64 + 1) * 59 - 59) < v1Modulus
    split_ifs <;> omega
  refine ⟨hhi_mul, hltQ, ?_⟩
  have h2pow128 : ((2 ^ 128 : ℕ) : ZMod v1Modulus) = (3481 : ZMod v1Modulus) := by
    rw [show (2 ^ 128 : ℕ) = 2 ^ 64 * 2 ^ 64 by norm_num, Nat.cast_mul, two_pow_64_cast_v1]
    norm_num
  have ht_cast : (t : ZMod v1Modulus) = ((lo + 2 ^ 128 * hi : ℕ) : ZMod v1Modulus) := by
    have hsplit : lo = 2 ^ 64 * (lo / 2 ^ 64) + lo % 2 ^ 64 := (Nat.div_add_mod lo (2 ^ 64)).symm
    conv_rhs => rw [hsplit]
    simp only [t, Nat.cast_add, Nat.cast_mul, two_pow_64_cast_v1, h2pow128]
    ring
  rw [← ht_cast]
  have htsplit : t = 2 ^ 64 * (t / 2 ^ 64) + t % 2 ^ 64 := (Nat.div_add_mod t (2 ^ 64)).symm
  have ht_mod : (t : ZMod v1Modulus) = ((t % 2 ^ 64 + (t / 2 ^ 64) * 59 : ℕ) : ZMod v1Modulus) := by
    conv_lhs => rw [htsplit]
    simp only [Nat.cast_add, Nat.cast_mul, two_pow_64_cast_v1]
    norm_num
    ring
  rw [ht_mod]
  unfold foldWide
  change ((if 2 ^ 64 ≤ t % 2 ^ 64 + (t / 2 ^ 64 + 1) * 59
           then t % 2 ^ 64 + (t / 2 ^ 64 + 1) * 59 - 2 ^ 64
           else t % 2 ^ 64 + (t / 2 ^ 64 + 1) * 59 - 59 : ℕ) : ZMod v1Modulus) = _
  split_ifs with hge
  · set s := t % 2 ^ 64 + (t / 2 ^ 64 + 1) * 59
    have hs1 : s - 2 ^ 64 + 2 ^ 64 = s := by omega
    have hs2 : s = (t % 2 ^ 64 + (t / 2 ^ 64) * 59) + 59 := by
      show t % 2 ^ 64 + (t / 2 ^ 64 + 1) * 59 = _; ring
    have hcast : (((s - 2 ^ 64 + 2 ^ 64 : ℕ) : ZMod v1Modulus)) =
        (((t % 2 ^ 64 + (t / 2 ^ 64) * 59 + 59 : ℕ) : ZMod v1Modulus)) := by
      rw [hs1, hs2]
    simp only [Nat.cast_add, two_pow_64_cast_v1] at hcast
    have h59 : ((59 : ℕ) : ZMod v1Modulus) = (59 : ZMod v1Modulus) := rfl
    rw [h59] at hcast
    rw [Nat.cast_add]
    linear_combination hcast
  · have heq : t % 2 ^ 64 + (t / 2 ^ 64 + 1) * 59 - 59 = t % 2 ^ 64 + (t / 2 ^ 64) * 59 := by
      have : (t / 2 ^ 64 + 1) * 59 = (t / 2 ^ 64) * 59 + 59 := by ring
      omega
    rw [heq]

/-- Accumulating `xs` where each element is a product of two `u64` words (`< 2^64`) using
`lazyStep` (`Toom8Products::add`) keeps the low accumulator `< 2^128` and the wrap counter
strictly below `xs.length` (when `xs.length > 0`, and `0` when `xs.length = 0`). -/
theorem toom8_acc_wraps_lt (xs : List ℕ) (hxs : ∀ x ∈ xs, x ≤ (2 ^ 64 - 1) * (2 ^ 64 - 1)) :
    (xs.foldl lazyStep (0, 0)).1 < 2 ^ 128 ∧
    (xs.foldl lazyStep (0, 0)).2 ≤ xs.length ∧
    (0 < xs.length → (xs.foldl lazyStep (0, 0)).2 < xs.length) := by
  have hle : xs.sum ≤ xs.length * ((2 ^ 64 - 1) * (2 ^ 64 - 1)) := by
    induction xs with
    | nil => simp
    | cons a l ih =>
        simp only [List.sum_cons, List.length_cons]
        have ha := hxs a List.mem_cons_self
        have hl := ih fun x hx => hxs x (List.mem_cons_of_mem a hx)
        have hstep : (l.length + 1) * ((2 ^ 64 - 1) * (2 ^ 64 - 1)) =
            (2 ^ 64 - 1) * (2 ^ 64 - 1) + l.length * ((2 ^ 64 - 1) * (2 ^ 64 - 1)) := by ring
        rw [hstep]
        exact Nat.add_le_add ha hl
  have h1 := lazy_fst_lt xs (s := (0, 0)) (by norm_num)
  have hsum := lazy_sum xs (0, 0)
  simp only [mul_zero, add_zero, zero_add] at hsum
  have hprod_lt : (2 ^ 64 - 1) * (2 ^ 64 - 1) < 2 ^ 128 := by norm_num
  have hbound : 2 ^ 128 * (xs.foldl lazyStep (0, 0)).2 ≤ xs.length * ((2 ^ 64 - 1) * (2 ^ 64 - 1)) :=
    (Nat.le_add_left _ _).trans (hsum.trans_le hle)
  refine ⟨h1, ?_, ?_⟩
  · have : 2 ^ 128 * (xs.foldl lazyStep (0, 0)).2 ≤ 2 ^ 128 * xs.length :=
      calc 2 ^ 128 * (xs.foldl lazyStep (0, 0)).2
          ≤ xs.length * ((2 ^ 64 - 1) * (2 ^ 64 - 1)) := hbound
        _ ≤ xs.length * 2 ^ 128 := Nat.mul_le_mul_left _ (le_of_lt hprod_lt)
        _ = 2 ^ 128 * xs.length := mul_comm _ _
    exact Nat.le_of_mul_le_mul_left this (by positivity)
  · intro hpos
    have : 2 ^ 128 * (xs.foldl lazyStep (0, 0)).2 < 2 ^ 128 * xs.length :=
      calc 2 ^ 128 * (xs.foldl lazyStep (0, 0)).2
          ≤ xs.length * ((2 ^ 64 - 1) * (2 ^ 64 - 1)) := hbound
        _ < xs.length * 2 ^ 128 := Nat.mul_lt_mul_of_pos_left hprod_lt hpos
        _ = 2 ^ 128 * xs.length := mul_comm _ _
    exact Nat.lt_of_mul_lt_mul_left this

/-- The capacity of a `Toom8Products` lane: for at most `toom8MaxProducts = 5299265749413833`
accumulated products of two `u64` words, the wrap count is at most `foldWideMaxHi` and `foldWide`
reduces the accumulated `(lo, hi)` lane to the canonical residue of the exact sum. -/
theorem toom8_acc_capacity_v1 (xs : List ℕ)
    (hlen : xs.length ≤ toom8MaxProducts)
    (hxs : ∀ x ∈ xs, x ≤ (2 ^ 64 - 1) * (2 ^ 64 - 1)) :
    let acc := xs.foldl lazyStep (0, 0)
    acc.2 ≤ foldWideMaxHi ∧
    foldWide acc.1 acc.2 < v1Modulus ∧
    ((foldWide acc.1 acc.2 : ℕ) : ZMod v1Modulus) = (xs.sum : ZMod v1Modulus) := by
  obtain ⟨h1, hle, hlt⟩ := toom8_acc_wraps_lt xs hxs
  have hhi : (xs.foldl lazyStep (0, 0)).2 ≤ foldWideMaxHi := by
    by_cases hz : xs.length = 0
    · have : (xs.foldl lazyStep (0, 0)).2 = 0 := by omega
      unfold foldWideMaxHi; omega
    · have := hlt (Nat.pos_of_ne_zero hz)
      unfold toom8MaxProducts at hlen
      omega
  obtain ⟨_, hltQ, hcast⟩ := foldWide_exact h1 hhi
  have hsum := lazy_sum xs (0, 0)
  simp only [mul_zero, add_zero, zero_add] at hsum
  refine ⟨hhi, hltQ, ?_⟩
  rw [hcast, hsum]

/-- `toom8MaxProducts` exceeds Nightstream's `m = 2^19` and `m = 2^20`, the `2^49` products that
`Toom8Products` documents, the `2^52` that `fold_wide` documents, and `2^32 · 2^20`. -/
theorem toom8_nightstream_headroom :
    2 ^ 19 < toom8MaxProducts ∧
    2 ^ 20 < toom8MaxProducts ∧
    2 ^ 49 < toom8MaxProducts ∧
    2 ^ 52 < toom8MaxProducts ∧
    2 ^ 32 * 2 ^ 20 < toom8MaxProducts := by
  unfold toom8MaxProducts foldWideMaxHi
  norm_num

/-! ## Grouped and merged orders of accumulation -/

/-- One lane of `Toom8Products::merge` (`toom.rs`):
`(lo, carry) = self.lo[k].overflowing_add(rhs.lo[k])` and
`self.hi[k] += rhs.hi[k] + u64::from(carry)`, with `hi` modelled in `ℕ`. -/
def lazyMerge (s t : ℕ × ℕ) : ℕ × ℕ :=
  ((s.1 + t.1) % 2 ^ 128, s.2 + (t.2 + (s.1 + t.1) / 2 ^ 128))

/-- One lane of `Toom8Products::add_contiguous` (`toom.rs`):
the block `xs` is summed by `append` from `(0, 0)` and added to the lane once. -/
def lazyAddContiguous (s : ℕ × ℕ) (xs : List ℕ) : ℕ × ℕ :=
  lazyMerge s (xs.foldl lazyStep (0, 0))

/-- One lane pair of `Toom8Products::add_pair_contiguous` (`toom.rs`):
each column `(weight, masked_word, mask_word)` appends `weight * masked_word` to `left` and
`weight * mask_word` to `right`; `left` is then added to `self` and `right` to `mask`. -/
def lazyAddPairContiguous (s m : ℕ × ℕ) (cols : List (ℕ × ℕ × ℕ)) : (ℕ × ℕ) × (ℕ × ℕ) :=
  let lr := cols.foldl (fun (acc : (ℕ × ℕ) × (ℕ × ℕ)) c =>
    (lazyStep acc.1 (c.1 * c.2.1), lazyStep acc.2 (c.1 * c.2.2))) ((0, 0), (0, 0))
  (lazyMerge s lr.1, lazyMerge m lr.2)

/-- The `overflowing_add` carry of `merge` is a single bit. -/
theorem lazyMerge_carry_le_one {s t : ℕ × ℕ} (hs : s.1 < 2 ^ 128) (ht : t.1 < 2 ^ 128) :
    (s.1 + t.1) / 2 ^ 128 ≤ 1 :=
  lazyStep_wrap hs ht

/-- The low part of `merge` is below `2^128`. -/
theorem lazyMerge_fst_lt (s t : ℕ × ℕ) : (lazyMerge s t).1 < 2 ^ 128 :=
  Nat.mod_lt _ (by positivity)

/-- `merge` preserves the exact sum `lo + 2^128 * hi`. -/
theorem lazyMerge_sum (s t : ℕ × ℕ) :
    (lazyMerge s t).1 + 2 ^ 128 * (lazyMerge s t).2 =
      (s.1 + 2 ^ 128 * s.2) + (t.1 + 2 ^ 128 * t.2) := by
  have h := Nat.mod_add_div (s.1 + t.1) (2 ^ 128)
  simp only [lazyMerge]
  linarith

/-- A lane with `lo < 2^128` is determined by its exact sum: `(lo, hi) = (n % 2^128, n / 2^128)`. -/
theorem lazy_eq_divMod {s : ℕ × ℕ} {n : ℕ} (hs : s.1 < 2 ^ 128)
    (h : s.1 + 2 ^ 128 * s.2 = n) : s = (n % 2 ^ 128, n / 2 ^ 128) := by
  obtain ⟨lo, hi⟩ := s
  simp only at hs h
  exact Prod.ext (by simp only; omega) (by simp only; omega)

/-- The flat `add` order yields the quotient and remainder of the exact sum by `2^128`. -/
theorem lazy_foldl_eq_divMod (xs : List ℕ) :
    xs.foldl lazyStep (0, 0) = (xs.sum % 2 ^ 128, xs.sum / 2 ^ 128) :=
  lazy_eq_divMod (lazy_fst_lt xs (by norm_num)) (by simpa using lazy_sum xs (0, 0))

/-- `merge` of two normalized lanes is the normalized lane of the added sums. -/
theorem lazyMerge_divMod (a b : ℕ) :
    lazyMerge (a % 2 ^ 128, a / 2 ^ 128) (b % 2 ^ 128, b / 2 ^ 128) =
      ((a + b) % 2 ^ 128, (a + b) / 2 ^ 128) := by
  refine lazy_eq_divMod (lazyMerge_fst_lt _ _) ?_
  rw [lazyMerge_sum]
  have ha := Nat.mod_add_div a (2 ^ 128)
  have hb := Nat.mod_add_div b (2 ^ 128)
  simp only
  omega

/-- `merge` with a flat-order lane continues the flat order on the left lane. -/
theorem lazyMerge_foldl (s : ℕ × ℕ) (hs : s.1 < 2 ^ 128) (xs : List ℕ) :
    lazyMerge s (xs.foldl lazyStep (0, 0)) = xs.foldl lazyStep s := by
  rw [← lazy_tile s hs xs]
  simp only [lazyMerge, add_assoc]

/-- `add_contiguous` equals `add` on each product of the block in turn. -/
theorem lazyAddContiguous_eq_foldl (s : ℕ × ℕ) (hs : s.1 < 2 ^ 128) (xs : List ℕ) :
    lazyAddContiguous s xs = xs.foldl lazyStep s :=
  lazyMerge_foldl s hs xs

/-- The paired inner loop of `add_pair_contiguous` is two independent `append` folds. -/
theorem lazy_pair_foldl (cols : List (ℕ × ℕ × ℕ)) (l r : ℕ × ℕ) :
    cols.foldl (fun (acc : (ℕ × ℕ) × (ℕ × ℕ)) c =>
      (lazyStep acc.1 (c.1 * c.2.1), lazyStep acc.2 (c.1 * c.2.2))) (l, r) =
    ((cols.map fun c => c.1 * c.2.1).foldl lazyStep l,
     (cols.map fun c => c.1 * c.2.2).foldl lazyStep r) := by
  induction cols generalizing l r with
  | nil => rfl
  | cons c cols ih =>
    simp only [List.foldl_cons, List.map_cons]
    exact ih _ _

/-- `add_pair_contiguous` is `add_contiguous` on the masked lane and on the mask lane. -/
theorem lazyAddPairContiguous_eq (s m : ℕ × ℕ) (cols : List (ℕ × ℕ × ℕ)) :
    lazyAddPairContiguous s m cols =
      (lazyAddContiguous s (cols.map fun c => c.1 * c.2.1),
       lazyAddContiguous m (cols.map fun c => c.1 * c.2.2)) := by
  simp only [lazyAddPairContiguous, lazyAddContiguous, lazy_pair_foldl]

/-- Wrap count of `merge` from the wrap counts alone: `hi1 < n1` and `hi2 < n2` give
`hi1 + hi2 + carry ≤ n1 + n2 - 1`. -/
theorem lazyMerge_wraps_lt_of_lt {s t : ℕ × ℕ} {n1 n2 : ℕ} (hs : s.1 < 2 ^ 128)
    (ht : t.1 < 2 ^ 128) (h1 : s.2 < n1) (h2 : t.2 < n2) :
    (lazyMerge s t).2 ≤ n1 + n2 - 1 ∧ (lazyMerge s t).2 < n1 + n2 := by
  have hc := lazyMerge_carry_le_one hs ht
  simp only [lazyMerge]
  omega

/-- Wrap count of `merge` from the exact sums: lanes that hold `n1` and `n2` products of two
`u64` words merge to a wrap count strictly below `n1 + n2`, including when one lane is empty. -/
theorem lazyMerge_wraps_lt_of_sum {s t : ℕ × ℕ} {n1 n2 : ℕ} (hpos : 0 < n1 + n2)
    (h1 : s.1 + 2 ^ 128 * s.2 ≤ n1 * ((2 ^ 64 - 1) * (2 ^ 64 - 1)))
    (h2 : t.1 + 2 ^ 128 * t.2 ≤ n2 * ((2 ^ 64 - 1) * (2 ^ 64 - 1))) :
    (lazyMerge s t).2 < n1 + n2 := by
  have hsum := lazyMerge_sum s t
  generalize lazyMerge s t = u at hsum ⊢
  omega

/-- An accumulation order of one `Toom8Products` lane: `ZERO`, `add`, `add_contiguous`
(one lane of `add_pair_contiguous` by `lazyAddPairContiguous_eq`), and `merge`, nested freely. -/
inductive LazySched : Type
  | zero : LazySched
  | add (s : LazySched) (x : ℕ) : LazySched
  | addContiguous (s : LazySched) (xs : List ℕ) : LazySched
  | merge (l r : LazySched) : LazySched

/-- The `(lo, hi)` lane that the accumulation order computes. -/
def LazySched.run : LazySched → ℕ × ℕ
  | .zero => (0, 0)
  | .add s x => lazyStep s.run x
  | .addContiguous s xs => lazyAddContiguous s.run xs
  | .merge l r => lazyMerge l.run r.run

/-- The products that the accumulation order consumes, left to right. -/
def LazySched.products : LazySched → List ℕ
  | .zero => []
  | .add s x => s.products ++ [x]
  | .addContiguous s xs => s.products ++ xs
  | .merge l r => l.products ++ r.products

/-- Every `u64` value that the accumulation order computes stays below `2^64`: each `hi` word,
each block-local `hi` word of `add_contiguous`, and each addend `hi + carry`. -/
def LazySched.U64Safe : LazySched → Prop
  | .zero => True
  | .add s x => s.U64Safe ∧ (lazyStep s.run x).2 < 2 ^ 64
  | .addContiguous s xs => s.U64Safe ∧
      (∀ n, ((xs.take n).foldl lazyStep (0, 0)).2 < 2 ^ 64) ∧
      (xs.foldl lazyStep (0, 0)).2 + (s.run.1 + (xs.foldl lazyStep (0, 0)).1) / 2 ^ 128 < 2 ^ 64 ∧
      (lazyAddContiguous s.run xs).2 < 2 ^ 64
  | .merge l r => l.U64Safe ∧ r.U64Safe ∧
      r.run.2 + (l.run.1 + r.run.1) / 2 ^ 128 < 2 ^ 64 ∧ (lazyMerge l.run r.run).2 < 2 ^ 64

/-- Every accumulation order computes the `(lo, hi)` lane of the flat `add` order. -/
theorem LazySched.run_eq_foldl (s : LazySched) : s.run = s.products.foldl lazyStep (0, 0) := by
  induction s with
  | zero => rfl
  | add s x ih =>
    simp only [run, products, List.foldl_append, List.foldl_cons, List.foldl_nil, ih]
  | addContiguous s xs ih =>
    simp only [run, products, List.foldl_append]
    rw [ih]
    exact lazyAddContiguous_eq_foldl _ (lazy_fst_lt _ (by norm_num)) xs
  | merge l r ihl ihr =>
    simp only [run, products, List.foldl_append]
    rw [ihl, ihr]
    exact lazyMerge_foldl _ (lazy_fst_lt _ (by norm_num)) _

/-- Every accumulation order computes the quotient and remainder of the exact sum by `2^128`. -/
theorem LazySched.run_eq_divMod (s : LazySched) :
    s.run = (s.products.sum % 2 ^ 128, s.products.sum / 2 ^ 128) := by
  rw [s.run_eq_foldl, lazy_foldl_eq_divMod]

/-- Accumulation orders over the same products in any order compute the same `(lo, hi)` lane. -/
theorem LazySched.run_eq_of_perm {s t : LazySched} (h : s.products.Perm t.products) :
    s.run = t.run := by
  rw [s.run_eq_divMod, t.run_eq_divMod, h.sum_eq]

/-- Capacity of every accumulation order: for at most `toom8MaxProducts` products of two `u64`
words, the lane is the flat-order lane, `hi ≤ foldWideMaxHi`, the wrap count is strictly below
the product count, and `foldWide` returns the canonical residue of the exact sum. -/
theorem LazySched.capacity_v1 (s : LazySched) (hlen : s.products.length ≤ toom8MaxProducts)
    (hxs : ∀ x ∈ s.products, x ≤ (2 ^ 64 - 1) * (2 ^ 64 - 1)) :
    s.run = s.products.foldl lazyStep (0, 0) ∧
    s.run.1 < 2 ^ 128 ∧
    (0 < s.products.length → s.run.2 < s.products.length) ∧
    s.run.2 ≤ foldWideMaxHi ∧
    foldWide s.run.1 s.run.2 < v1Modulus ∧
    ((foldWide s.run.1 s.run.2 : ℕ) : ZMod v1Modulus) = (s.products.sum : ZMod v1Modulus) := by
  obtain ⟨h1, _, hlt⟩ := toom8_acc_wraps_lt s.products hxs
  obtain ⟨hhi, hq, hcast⟩ := toom8_acc_capacity_v1 s.products hlen hxs
  rw [s.run_eq_foldl]
  exact ⟨rfl, h1, hlt, hhi, hq, hcast⟩

/-- The wrap count of an accumulation order of at most `toom8MaxProducts` products fits a `u64`. -/
theorem LazySched.run_snd_lt (s : LazySched) (hlen : s.products.length ≤ toom8MaxProducts)
    (hxs : ∀ x ∈ s.products, x ≤ (2 ^ 64 - 1) * (2 ^ 64 - 1)) : s.run.2 < 2 ^ 64 := by
  have h := (s.capacity_v1 hlen hxs).2.2.2.1
  unfold foldWideMaxHi at h
  omega

/-- Zero `u64` wrap in every accumulation order of at most `toom8MaxProducts` products. -/
theorem LazySched.u64Safe (s : LazySched) (hlen : s.products.length ≤ toom8MaxProducts)
    (hxs : ∀ x ∈ s.products, x ≤ (2 ^ 64 - 1) * (2 ^ 64 - 1)) : s.U64Safe := by
  induction s with
  | zero => trivial
  | add s x ih =>
    have hlen' : s.products.length ≤ toom8MaxProducts := by
      simp only [products, List.length_append] at hlen
      omega
    exact ⟨ih hlen' fun y hy => hxs y (List.mem_append_left _ hy),
      (s.add x).run_snd_lt hlen hxs⟩
  | addContiguous s xs ih =>
    have hlen2 : s.products.length + xs.length ≤ toom8MaxProducts := by
      simpa only [products, List.length_append] using hlen
    have hfin := (s.addContiguous xs).run_snd_lt hlen hxs
    refine ⟨ih (by omega) fun y hy => hxs y (List.mem_append_left _ hy), fun n => ?_, ?_, hfin⟩
    · have hle := (toom8_acc_wraps_lt (xs.take n) fun y hy =>
        hxs y (List.mem_append_right _ (List.mem_of_mem_take hy))).2.1
      have hn : (xs.take n).length ≤ xs.length := by
        rw [List.length_take]
        exact Nat.min_le_right _ _
      unfold toom8MaxProducts foldWideMaxHi at hlen2
      omega
    · exact lt_of_le_of_lt (Nat.le_add_left _ _) hfin
  | merge l r ihl ihr =>
    have hlen2 : l.products.length + r.products.length ≤ toom8MaxProducts := by
      simpa only [products, List.length_append] using hlen
    have hfin := (l.merge r).run_snd_lt hlen hxs
    exact ⟨ihl (by omega) fun y hy => hxs y (List.mem_append_left _ hy),
      ihr (by omega) fun y hy => hxs y (List.mem_append_right _ hy),
      lt_of_le_of_lt (Nat.le_add_left _ _) hfin, hfin⟩

end ProtogaLattice.Exec.Toom8x4
