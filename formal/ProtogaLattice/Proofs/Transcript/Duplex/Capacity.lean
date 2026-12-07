import ProtogaLattice.Proofs.Transcript.Duplex.PermOracle
import Mathlib.Data.Fintype.Prod
import Mathlib.Algebra.BigOperators.Field

/-!
# Capacity collisions of a uniform permutation of sponge states

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1, the permutation
step. A sponge state is a rate segment and a capacity segment, `R × C`. Chiesa and Orrù's analysis
(ePrint 2025/536, Lemma 5.8) rests on one bad event: a fresh answer of the permutation whose
capacity is one already seen. v1's sponges start from fixed capacities, the roots (DR-008's tags:
the transcript, the accumulator digest and the `pp` digest), which count as seen from the start.

* `knownCaps roots h t`: the capacities a fresh answer to `t` must avoid: those of the inputs and
  outputs the pairs `h` record, the capacity `t` names, and the roots. There are at most
  `2 #dom h + 1 + #roots` of them (`card_knownCaps_le`).
* `capEsc roots`: the escape sets, the states with a known capacity, `#knownCaps · |R|` of them.
* `card_capCollision_le`: over a uniform permutation of `R × C`, a computation of at most `Q`
  queries draws a fresh answer with a known capacity on at most a
  `∑_{k<Q} (2k + 1 + #roots) |R| / (|R||C| − k)` share of the permutations.
* `capCollision_le`: with `Q ≤ |R|` and `2 ≤ |C|`, that share is at most
  `(Q² + #roots · Q)/(|C| − 1)`.
-/

namespace ProtogaLattice.RoK

open Finset Equiv PermQuery

variable {R C α : Type*} [Fintype R] [Fintype C] [DecidableEq R] [DecidableEq C]

namespace PermQuery

/-- The capacity a query names: its input's forwards, its output's backwards. -/
def cap : PermQuery (R × C) → C
  | .inl x => x.2
  | .inr y => y.2

end PermQuery

/-- The capacities a fresh answer to `t` must avoid: the known inputs' and outputs', the one `t`
names, and the roots. -/
def knownCaps (roots : Finset C) (h : List ((R × C) × (R × C))) (t : PermQuery (R × C)) :
    Finset C :=
  (dom h).image Prod.snd ∪ ((dom h).image (lookup h)).image Prod.snd ∪ insert t.cap roots

/-- The escape sets of a capacity collision: the states whose capacity is known. -/
def capEsc (roots : Finset C) (h : List ((R × C) × (R × C))) (t : PermQuery (R × C)) :
    Finset (R × C) :=
  univ.filter fun s => s.2 ∈ knownCaps roots h t

omit [Fintype R] [Fintype C] in
theorem card_knownCaps_le (roots : Finset C) (h : List ((R × C) × (R × C)))
    (t : PermQuery (R × C)) : #(knownCaps roots h t) ≤ 2 * #(dom h) + 1 + #roots := by
  unfold knownCaps
  calc _ ≤ #((dom h).image Prod.snd ∪ ((dom h).image (lookup h)).image Prod.snd) +
          #(insert t.cap roots) := card_union_le _ _
    _ ≤ (#((dom h).image Prod.snd) + #(((dom h).image (lookup h)).image Prod.snd)) +
          (#roots + 1) := add_le_add (card_union_le _ _) (card_insert_le _ _)
    _ ≤ (#(dom h) + #(dom h)) + (#roots + 1) := by
        gcongr
        · exact card_image_le
        · exact card_image_le.trans card_image_le
    _ = 2 * #(dom h) + 1 + #roots := by ring

omit [DecidableEq R] in
/-- The states whose capacity lies in `K`: `|R| · #K` of them. -/
theorem card_filter_snd_mem (K : Finset C) :
    #{s : R × C | s.2 ∈ K} = Fintype.card R * #K := by
  rw [show (univ.filter fun s : R × C => s.2 ∈ K) = univ ×ˢ K by ext s; simp, card_product,
    card_univ]

theorem card_capEsc_le (roots : Finset C) (h : List ((R × C) × (R × C)))
    (t : PermQuery (R × C)) :
    #(capEsc roots h t) ≤ (2 * #(dom h) + 1 + #roots) * Fintype.card R := by
  unfold capEsc
  rw [card_filter_snd_mem, mul_comm]
  exact Nat.mul_le_mul_right _ (card_knownCaps_le roots h t)

/-- **Capacity collisions** (Lemma 5.8's analog, with roots and no `h` oracle). Over a uniform
permutation of `R × C`, a computation of at most `Q` queries draws a fresh answer whose capacity
is known on at most a `∑_{k<Q} (2k + 1 + #roots) |R| / (|R||C| − k)` share of the permutations. -/
theorem card_capCollision_le (roots : Finset C) {A : OracleComp (PermQuery (R × C)) (R × C) α}
    {Q : ℕ} (hA : A.QueryBound Q) :
    (#{σ : Perm (R × C) | PermEscapes (capEsc roots) A [] σ} : ℚ) ≤
      permEscapeSum (fun k => (2 * k + 1 + #roots) * Fintype.card R) (Fintype.card (R × C)) 0 Q *
        (Fintype.card (R × C)).factorial :=
  card_permEscapes_le _ _ (fun h t _ => card_capEsc_le roots h t) hA

omit [Fintype R] [Fintype C] [DecidableEq R] [DecidableEq C] in
/-- `∑_{k<Q} (2k + 1 + a) = Q² + a Q`. -/
theorem sum_range_two_mul_add_one_add (a Q : ℕ) :
    ∑ k ∈ range Q, (2 * k + 1 + a) = Q ^ 2 + a * Q := by
  induction Q with
  | zero => simp
  | succ Q ih => rw [sum_range_succ, ih]; ring

/-- Capacity collisions in closed form: with `Q ≤ |R|` and `2 ≤ |C|`, at most a
`(Q² + #roots · Q)/(|C| − 1)` share of the permutations. -/
theorem capCollision_le (roots : Finset C) {A : OracleComp (PermQuery (R × C)) (R × C) α}
    {Q : ℕ} (hA : A.QueryBound Q) (hQ : Q ≤ Fintype.card R) (hC : 2 ≤ Fintype.card C) :
    (#{σ : Perm (R × C) | PermEscapes (capEsc roots) A [] σ} : ℚ) /
        (Fintype.card (R × C)).factorial ≤
      ((Q ^ 2 + #roots * Q : ℕ) : ℚ) / (Fintype.card C - 1 : ℕ) := by
  have hfact : (0 : ℚ) < (Fintype.card (R × C)).factorial := by exact_mod_cast Nat.factorial_pos _
  rw [div_le_iff₀ hfact]
  refine (card_capCollision_le roots hA).trans (mul_le_mul_of_nonneg_right ?_ hfact.le)
  set r := Fintype.card R
  set c := Fintype.card C
  have hc1 : (0 : ℚ) < (c - 1 : ℕ) := by exact_mod_cast (by omega : 0 < c - 1)
  -- Each term: `M − k ≥ r (c − 1)` for `k < Q ≤ r`, so the term is at most `(2k + 1 + a)/(c − 1)`.
  have hterm : ∀ k ∈ range Q,
      (((2 * k + 1 + #roots) * r : ℕ) : ℚ) / (Fintype.card (R × C) - 0 - k : ℕ) ≤
        ((2 * k + 1 + #roots : ℕ) : ℚ) / (c - 1 : ℕ) := by
    intro k hk
    have hk : k < Q := mem_range.mp hk
    rcases Nat.eq_zero_or_pos r with hr | hr
    · rw [hr, mul_zero, Nat.cast_zero, zero_div]
      exact div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)
    have hM : Fintype.card (R × C) = r * c := Fintype.card_prod R C
    have hlow : r * (c - 1) ≤ Fintype.card (R × C) - 0 - k := by
      rw [hM, Nat.sub_zero, Nat.mul_sub_one]; omega
    have hpos : (0 : ℚ) < (r * (c - 1) : ℕ) := by
      exact_mod_cast Nat.mul_pos hr (by omega)
    calc (((2 * k + 1 + #roots) * r : ℕ) : ℚ) / (Fintype.card (R × C) - 0 - k : ℕ)
        ≤ (((2 * k + 1 + #roots) * r : ℕ) : ℚ) / (r * (c - 1) : ℕ) :=
          div_le_div_of_nonneg_left (Nat.cast_nonneg _) hpos (by exact_mod_cast hlow)
      _ = ((2 * k + 1 + #roots : ℕ) : ℚ) / (c - 1 : ℕ) := by
          have hr' : (r : ℚ) ≠ 0 := by exact_mod_cast hr.ne'
          push_cast
          rw [mul_comm (r : ℚ), mul_div_mul_right _ _ hr']
  calc permEscapeSum (fun k => (2 * k + 1 + #roots) * r) (Fintype.card (R × C)) 0 Q
      = ∑ k ∈ range Q,
          (((2 * k + 1 + #roots) * r : ℕ) : ℚ) / (Fintype.card (R × C) - 0 - k : ℕ) := by
        simp only [permEscapeSum, zero_add]
    _ ≤ ∑ k ∈ range Q, ((2 * k + 1 + #roots : ℕ) : ℚ) / (c - 1 : ℕ) := sum_le_sum hterm
    _ = ((Q ^ 2 + #roots * Q : ℕ) : ℚ) / (c - 1 : ℕ) := by
        rw [← Finset.sum_div, ← Nat.cast_sum, sum_range_two_mul_add_one_add]

end ProtogaLattice.RoK
