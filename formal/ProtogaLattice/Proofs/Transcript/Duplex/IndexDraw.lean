import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.ZMod.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Positions drawn from field elements

WARP (ePrint 2025/753, Construction 10.4) draws the positions of its shift queries from the
Fiat-Shamir transcript and accounts for "translation biases" in one phrase. A transcript over a
field of `q` elements squeezes field elements, and a word has `n` positions with `n` not dividing
`q`, so a position read from one element is not uniform. Chiesa and Orrù (ePrint 2025/536,
Theorem 5.1) charge such a bias as a statistical distance times the number of queries. Here the
bias is charged to the density of the bad set instead, which a public-coin game
(`Spec.Compression.Game.Game`) multiplies by the number of queries once.

* `card_comp_mem_le`: if every fiber of `f` has at most `w` elements, the tuples that `f` maps
  into a set `B` of tuples number at most `#B · w^t`.
* `position val n`: the position `val x mod n` that an element `x` names.
  `card_position_eq_le`: each position is named by at most `⌊(q + n − 1)/n⌋` elements.
* `density_comp_le`, `density_position_le`: a set of `t`-tuples of positions of density `δ` has
  density at most `δ · (1 + n/q)^t` among the `t`-tuples of field elements.
* `one_add_pow_le`: `(1 + x)^t ≤ 1 + 2 t x` when `2 t x ≤ 1`, so the density is at most
  `δ · (1 + 2 t n/q)` when `2 t n ≤ q` (`density_position_le_linear`).
* `density_position_zmod_le`: the same for `ZMod q` and its `val`.

The bounds hold for any map that composes `position` with an injection, such as the bits of a
position when `n` is a power of two (`density_comp_le` with `card_comp_position_eq_le`).
-/

namespace ProtogaLattice.RoK.IndexDraw

open Finset

section Count

variable {X P : Type*} [Fintype X] [DecidableEq P]

/-- If every fiber of `f` has at most `w` elements, at most `#B · w^t` tuples map into `B`. -/
theorem card_comp_mem_le (f : X → P) {w : ℕ} (hfib : ∀ y, #{x : X | f x = y} ≤ w) {t : ℕ}
    (B : Finset (Fin t → P)) :
    #{xs : Fin t → X | (fun i => f (xs i)) ∈ B} ≤ #B * w ^ t := by
  classical
  have hsub : (univ.filter fun xs : Fin t → X => (fun i => f (xs i)) ∈ B) ⊆
      B.biUnion fun b => Fintype.piFinset fun i => univ.filter fun x : X => f x = b i := by
    intro xs hxs
    simp only [mem_filter, mem_univ, true_and] at hxs
    simp only [mem_biUnion, Fintype.mem_piFinset, mem_filter, mem_univ, true_and]
    exact ⟨_, hxs, fun _ => rfl⟩
  calc _ ≤ #(B.biUnion fun b => Fintype.piFinset fun i => univ.filter fun x : X => f x = b i) :=
        card_le_card hsub
    _ ≤ ∑ b ∈ B, #(Fintype.piFinset fun i => univ.filter fun x : X => f x = b i) :=
        card_biUnion_le
    _ ≤ ∑ _b ∈ B, w ^ t := sum_le_sum fun b _ => by
        rw [Fintype.card_piFinset]
        calc ∏ i : Fin t, #{x : X | f x = b i} ≤ w ^ #(univ : Finset (Fin t)) :=
              prod_le_pow_card _ _ _ fun i _ => hfib (b i)
          _ = w ^ t := by rw [card_univ, Fintype.card_fin]
    _ = #B * w ^ t := by rw [sum_const, smul_eq_mul]

end Count

/-- The position among `n` that an element names: its value modulo `n`. -/
def position {X : Type*} (val : X → ℕ) (n : ℕ) [NeZero n] (x : X) : Fin n :=
  ⟨val x % n, Nat.mod_lt _ (NeZero.pos n)⟩

section Fiber

variable {X : Type*} [Fintype X] {val : X → ℕ} {q n : ℕ} [NeZero n]

/-- Each position is named by at most `⌊(q + n − 1)/n⌋` of the elements, whose values are
distinct and below `q`. -/
theorem card_position_eq_le (hval : Function.Injective val) (hlt : ∀ x, val x < q) (j : Fin n) :
    #{x : X | position val n x = j} ≤ (q + n - 1) / n := by
  have hn : 0 < n := NeZero.pos n
  rw [← card_range ((q + n - 1) / n)]
  refine card_le_card_of_injOn (fun x => val x / n) (fun x _ => ?_) (fun x hx y hy hxy => ?_)
  · have hx := hlt x
    have h₁ : val x / n ≤ (q - 1) / n := Nat.div_le_div_right (by omega)
    have h₂ : (q - 1 + n) / n = (q - 1) / n + 1 := Nat.add_div_right _ hn
    rw [mem_coe, mem_range, show q + n - 1 = q - 1 + n by omega, h₂]
    exact Nat.lt_succ_of_le h₁
  · have hx := Fin.ext_iff.mp (mem_filter.mp (mem_coe.mp hx)).2
    have hy := Fin.ext_iff.mp (mem_filter.mp (mem_coe.mp hy)).2
    simp only [position] at hx hy
    refine hval ?_
    rw [← Nat.div_add_mod (val x) n, ← Nat.div_add_mod (val y) n, hx, hy]
    exact congrArg (fun k => n * k + (j : ℕ)) hxy

/-- The same for `position` followed by an injection, such as the bits of a position. -/
theorem card_comp_position_eq_le {P : Type*} [DecidableEq P] (hval : Function.Injective val)
    (hlt : ∀ x, val x < q) {g : Fin n → P} (hg : Function.Injective g) (y : P) :
    #{x : X | g (position val n x) = y} ≤ (q + n - 1) / n := by
  by_cases hy : ∃ j, g j = y
  · obtain ⟨j, rfl⟩ := hy
    refine le_trans (card_le_card fun x hx => ?_) (card_position_eq_le hval hlt j)
    simp only [mem_filter, mem_univ, true_and] at hx ⊢
    exact hg hx
  · have : #{x : X | g (position val n x) = y} = 0 := by
      rw [card_eq_zero, filter_eq_empty_iff]
      exact fun x _ hx => hy ⟨_, hx⟩
    rw [this]
    exact Nat.zero_le _

end Fiber

section Density

variable {X P : Type*} [Fintype X] [DecidableEq P]

/-- **Density transfer.** Let `f` map the `q` elements of `X` onto positions, each named by at
most `w` elements with `w n ≤ q + n`. A set `B` of `t`-tuples of positions has, among the
`t`-tuples of elements, density at most `#B / n^t · (1 + n/q)^t`. -/
theorem density_comp_le (f : X → P) {w n q : ℕ} (hfib : ∀ y, #{x : X | f x = y} ≤ w)
    (hw : w * n ≤ q + n) (hq : Fintype.card X = q) (hqpos : 0 < q) (hn : 0 < n) {t : ℕ}
    (B : Finset (Fin t → P)) :
    (#{xs : Fin t → X | (fun i => f (xs i)) ∈ B} : ℝ) / Fintype.card (Fin t → X) ≤
      (#B : ℝ) / (n : ℝ) ^ t * (1 + (n : ℝ) / q) ^ t := by
  have hq' : (0 : ℝ) < q := by exact_mod_cast hqpos
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hcard : (Fintype.card (Fin t → X) : ℝ) = (q : ℝ) ^ t := by
    rw [Fintype.card_fun, Fintype.card_fin, hq]
    push_cast
    rfl
  have hwr : (w : ℝ) ≤ (q + n) / n := by
    rw [le_div_iff₀ hn']
    exact_mod_cast hw
  have hcount : (#{xs : Fin t → X | (fun i => f (xs i)) ∈ B} : ℝ) ≤ #B * (w : ℝ) ^ t := by
    exact_mod_cast card_comp_mem_le f hfib B
  rw [hcard, div_le_iff₀ (pow_pos hq' t)]
  calc (#{xs : Fin t → X | (fun i => f (xs i)) ∈ B} : ℝ) ≤ #B * (w : ℝ) ^ t := hcount
    _ ≤ #B * (((q : ℝ) + n) / n) ^ t :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (Nat.cast_nonneg _) hwr t)
          (Nat.cast_nonneg _)
    _ = (#B : ℝ) / (n : ℝ) ^ t * (1 + (n : ℝ) / q) ^ t * (q : ℝ) ^ t := by
        rw [mul_assoc, ← mul_pow, div_pow, show (1 + (n : ℝ) / q) * q = q + n by
          field_simp]
        ring

variable {val : X → ℕ} {q n : ℕ} [NeZero n]

/-- **Positions from field elements.** Let the `q` elements of `X` have distinct values below
`q`. A set `B` of `t`-tuples of positions among `n`, of density `#B / n^t`, has density at most
`#B / n^t · (1 + n/q)^t` among the `t`-tuples of elements, each read as `val x mod n`. -/
theorem density_position_le (hval : Function.Injective val) (hlt : ∀ x, val x < q)
    (hq : Fintype.card X = q) (hqpos : 0 < q) {t : ℕ} (B : Finset (Fin t → Fin n)) :
    (#{xs : Fin t → X | (fun i => position val n (xs i)) ∈ B} : ℝ) /
        Fintype.card (Fin t → X) ≤
      (#B : ℝ) / (n : ℝ) ^ t * (1 + (n : ℝ) / q) ^ t :=
  density_comp_le (position val n) (card_position_eq_le hval hlt)
    ((Nat.div_mul_le_self _ _).trans (Nat.sub_le _ _)) hq hqpos (NeZero.pos n) B

end Density

/-- `(1 + x)^t ≤ 1 + 2 t x` for `0 ≤ x` with `2 t x ≤ 1`. -/
theorem one_add_pow_le {x : ℝ} (hx : 0 ≤ x) (t : ℕ) (h : 2 * t * x ≤ 1) :
    (1 + x) ^ t ≤ 1 + 2 * t * x := by
  have key : ∀ s : ℕ, (s : ℝ) * x ≤ 1 → (1 + x) ^ s * (1 - s * x) ≤ 1 := by
    intro s
    induction s with
    | zero => intro _; simp
    | succ s ih =>
      intro hs
      push_cast at hs ⊢
      have hsx : (s : ℝ) * x ≤ 1 := by nlinarith
      have hpow : (0 : ℝ) ≤ (1 + x) ^ s := by positivity
      have hs0 : (0 : ℝ) ≤ s := Nat.cast_nonneg s
      calc (1 + x) ^ (s + 1) * (1 - (s + 1) * x)
          = (1 + x) ^ s * ((1 + x) * (1 - (s + 1) * x)) := by ring
        _ ≤ (1 + x) ^ s * (1 - s * x) := by
            refine mul_le_mul_of_nonneg_left ?_ hpow
            nlinarith [mul_nonneg hs0 (mul_nonneg hx hx), mul_nonneg hx hx]
        _ ≤ 1 := ih hsx
  have ht0 : (0 : ℝ) ≤ t * x := mul_nonneg (Nat.cast_nonneg t) hx
  have htx : (t : ℝ) * x ≤ 1 := by nlinarith
  have hpow : (0 : ℝ) ≤ (1 + x) ^ t := by positivity
  have hk := key t htx
  have hfac : (1 : ℝ) ≤ (1 - t * x) * (1 + 2 * t * x) := by nlinarith
  calc (1 + x) ^ t = (1 + x) ^ t * 1 := (mul_one _).symm
    _ ≤ (1 + x) ^ t * ((1 - t * x) * (1 + 2 * t * x)) := mul_le_mul_of_nonneg_left hfac hpow
    _ = (1 + x) ^ t * (1 - t * x) * (1 + 2 * t * x) := by ring
    _ ≤ 1 * (1 + 2 * t * x) := mul_le_mul_of_nonneg_right hk (by nlinarith)
    _ = 1 + 2 * t * x := one_mul _

section Linear

variable {X : Type*} [Fintype X] {val : X → ℕ} {q n : ℕ} [NeZero n]

/-- **Positions from field elements, to first order.** With `2 t n ≤ q`, a set of `t`-tuples of
positions of density `#B / n^t` has density at most `#B / n^t · (1 + 2 t n/q)` among the
`t`-tuples of elements. -/
theorem density_position_le_linear (hval : Function.Injective val) (hlt : ∀ x, val x < q)
    (hq : Fintype.card X = q) (hqpos : 0 < q) {t : ℕ} (ht : 2 * t * n ≤ q)
    (B : Finset (Fin t → Fin n)) :
    (#{xs : Fin t → X | (fun i => position val n (xs i)) ∈ B} : ℝ) /
        Fintype.card (Fin t → X) ≤
      (#B : ℝ) / (n : ℝ) ^ t * (1 + 2 * t * ((n : ℝ) / q)) := by
  have hq' : (0 : ℝ) < q := by exact_mod_cast hqpos
  have hx : (0 : ℝ) ≤ (n : ℝ) / q := by positivity
  have h2 : 2 * (t : ℝ) * ((n : ℝ) / q) ≤ 1 := by
    rw [← mul_div_assoc, div_le_one hq']
    exact_mod_cast ht
  exact (density_position_le hval hlt hq hqpos B).trans
    (mul_le_mul_of_nonneg_left (one_add_pow_le hx t h2) (by positivity))

end Linear

/-- **Positions from elements of `ZMod q`.** A set of `t`-tuples of positions among `n` of
density `#B / n^t` has density at most `#B / n^t · (1 + n/q)^t` among the `t`-tuples of elements
of `ZMod q`, each read as its value modulo `n`. -/
theorem density_position_zmod_le (q n : ℕ) [NeZero q] [NeZero n] {t : ℕ}
    (B : Finset (Fin t → Fin n)) :
    (#{xs : Fin t → ZMod q | (fun i => position ZMod.val n (xs i)) ∈ B} : ℝ) /
        Fintype.card (Fin t → ZMod q) ≤
      (#B : ℝ) / (n : ℝ) ^ t * (1 + (n : ℝ) / q) ^ t :=
  density_position_le (ZMod.val_injective q) (fun x => ZMod.val_lt x) (ZMod.card q)
    (NeZero.pos q) B

end ProtogaLattice.RoK.IndexDraw
