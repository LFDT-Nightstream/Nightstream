import ProtogaLattice.Proofs.Transcript.Duplex.PermutationWalkCapacity
import ProtogaLattice.Proofs.Transcript.Duplex.PermutationVisits
import Mathlib.Data.Nat.Factorial.Basic
import Mathlib.Data.List.GetD

/-!
# A squeeze of several blocks as one draw

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1, the permutation
step. DR-008's sponge (`Spec.Transcript.Duplex.Model`) squeezes past its rate by calling the
permutation on its state again, so `m` squeezed blocks from the state `x` are the rates of
`σ x, σ (σ x), …`, the walk of `Proofs.Transcript.Duplex.PermutationWalk`. Chiesa and Orrù
(ePrint 2025/536, section 5.3) sample the blocks a lookahead lacks one call at a time. Here the
`m` blocks are counted together, over the permutations that agree with the known pairs.

* `walkRates σ x m`: the rates of the `m` states after `x` on the walk of `σ`.
* `fresh_of_separated`: a walk whose capacities are new and distinct is a sequence of fresh
  queries.
* `card_walk_fresh_le`: among the permutations that agree with `h`, at most
  `#B · |C|^m · (|R||C| − #dom h − m)!` walk freshly from `x` with rates in `B`.
* `card_walkRates_mem_le`: so the rates land in `B` on at most a
  `∑_{j<m} (2 (k + j) + 1) |R| / (|R||C| − k − j) + #B · |C|^m / ((|R||C| − k) ⋯ (|R||C| − k − m + 1))`
  share of them, `k = #dom h`. The first term is the walk's capacity collisions
  (`PermutationWalk.collision_loss`), the second the density `#B / |R|^m` times
  `(|R||C|)^m / ((|R||C| − k) ⋯ (|R||C| − k − m + 1))`.
* `walkRate`, `coefficient_le_walkRate`: that share is at most
  `m (2 (d + m) + 1) |R| / (|R||C| − d − m + 1) + β |C|^m / (|R||C| − d − m + 1)^m` when
  `k ≤ d` and `#B ≤ β`.
* `walkEvent`, `card_walkEvent_le`: an adaptive computation of at most `Q` forward and backward
  queries makes a forward query, which the earlier pairs do not answer, at a state whose next
  `m` rates land in the bad set that the earlier pairs and the state name, on at most a
  `Q · walkRate` share of the permutations. The computation need not make the later calls of the
  walk.
-/

namespace ProtogaLattice.RoK.MultiBlock

open Finset Equiv PermQuery PermutationWalk PermutationCheckpoint

variable {R C : Type*}

/-- The rates of the `m` states after `x` on the walk of `p`. -/
def walkRates (p : R × C → R × C) (x : R × C) (m : ℕ) : Fin m → R :=
  fun i => ((walk p x m).getD i x).1

/-- A walk whose capacities are distinct, not its start's and no known pair's, is a sequence of
fresh queries. -/
theorem fresh_of_separated {h : List ((R × C) × (R × C))} {x : R × C} {ys : List (R × C)}
    (unseen : x ∉ h.map Prod.fst) (sep : Separated h x ys) : Fresh h x ys := by
  obtain ⟨nodup, apart⟩ := sep
  refine fresh_of_distinct h x ys unseen (List.Nodup.of_map _ nodup)
    (fun hx => (apart x hx).1 rfl) fun y hy => ⟨fun hm => ?_, fun hm => ?_⟩
  · obtain ⟨e, he, rfl⟩ := List.mem_map.mp hm
    exact ((apart e.1 hy).2 e he).1 rfl
  · obtain ⟨e, he, rfl⟩ := List.mem_map.mp hm
    exact ((apart e.2 hy).2 e he).2 rfl

variable [Fintype R] [Fintype C] [DecidableEq R] [DecidableEq C]

open Classical in
/-- **Fresh walks with rates in a set.** Among the permutations that agree with `h`, at most
`#B · |C|^m · (|R||C| − #dom h − m)!` walk from `x` through `m` fresh queries with rates in
`B`. -/
theorem card_walk_fresh_le (h : List ((R × C) × (R × C))) (x : R × C) (m : ℕ)
    (B : Finset (Fin m → R)) :
    #{σ : Perm (R × C) | Agrees σ h ∧ Fresh h x (walk σ x m) ∧ walkRates σ x m ∈ B} ≤
      #B * Fintype.card C ^ m * (Fintype.card (R × C) - (#(dom h) + m)).factorial := by
  set G := univ.filter fun σ : Perm (R × C) =>
    Agrees σ h ∧ Fresh h x (walk σ x m) ∧ walkRates σ x m ∈ B with hG
  have himg : #(G.image fun σ : Perm (R × C) => walk σ x m) ≤ #B * Fintype.card C ^ m := by
    have : #(B ×ˢ (univ : Finset (Fin m → C))) = #B * Fintype.card C ^ m := by
      rw [card_product, card_univ, Fintype.card_fun, Fintype.card_fin]
    rw [← this]
    refine card_le_card_of_injOn
      (fun ys : List (R × C) => (fun i : Fin m => (ys.getD i x).1, fun i : Fin m => (ys.getD i x).2))
      (fun ys hys => ?_) (fun ys₁ h₁ ys₂ h₂ heq => ?_)
    · obtain ⟨σ, hσ, rfl⟩ := mem_image.mp (mem_coe.mp hys)
      exact mem_coe.mpr (mem_product.mpr ⟨(mem_filter.mp hσ).2.2.2, mem_univ _⟩)
    · obtain ⟨σ₁, -, rfl⟩ := mem_image.mp (mem_coe.mp h₁)
      obtain ⟨σ₂, -, rfl⟩ := mem_image.mp (mem_coe.mp h₂)
      simp only [Prod.mk.injEq] at heq
      refine List.ext_getElem (by simp [walk_length]) fun i hi₁ hi₂ => ?_
      have hi : i < m := by simpa [walk_length] using hi₁
      have e₁ := congrFun heq.1 ⟨i, hi⟩
      have e₂ := congrFun heq.2 ⟨i, hi⟩
      simp only [List.getD_eq_getElem _ _ hi₁, List.getD_eq_getElem _ _ hi₂] at e₁ e₂
      exact Prod.ext e₁ e₂
  have hfib : ∀ ys ∈ G.image fun σ : Perm (R × C) => walk σ x m,
      #(G.filter fun σ : Perm (R × C) => walk σ x m = ys) ≤ (Fintype.card (R × C) - (#(dom h) + m)).factorial := by
    intro ys hys
    obtain ⟨τ, hτ, rfl⟩ := mem_image.mp hys
    obtain ⟨-, hag, hfresh, -⟩ := mem_filter.mp hτ
    have hcount := history_count τ h hag x (walk τ x m) hfresh
    rw [walk_length, Nat.card_eq_fintype_card, Fintype.card_subtype] at hcount
    rw [← hcount]
    exact card_le_card fun σ hσ =>
      mem_filter.mpr ⟨mem_univ _, (mem_filter.mp (mem_filter.mp hσ).1).2.1, (mem_filter.mp hσ).2⟩
  calc #G = ∑ ys ∈ G.image fun σ : Perm (R × C) => walk σ x m, #(G.filter fun σ : Perm (R × C) => walk σ x m = ys) :=
        card_eq_sum_card_image _ _
    _ ≤ ∑ _ys ∈ G.image fun σ : Perm (R × C) => walk σ x m,
          (Fintype.card (R × C) - (#(dom h) + m)).factorial := sum_le_sum hfib
    _ = #(G.image fun σ : Perm (R × C) => walk σ x m) *
          (Fintype.card (R × C) - (#(dom h) + m)).factorial := by rw [sum_const, smul_eq_mul]
    _ ≤ _ := Nat.mul_le_mul_right _ himg

/-- **Several blocks as one draw.** Let `x` be a state the known pairs `h` do not answer, with
room for `m` more inputs. Among the permutations that agree with `h`, the rates of the `m` states
after `x` land in `B` on at most a
`∑_{j<m} (2 (k + j) + 1) |R| / (|R||C| − k − j) + #B · |C|^m / ((|R||C| − k) ⋯ (|R||C| − k − m + 1))`
share, with `k = #dom h`. -/
theorem card_walkRates_mem_le (h : List ((R × C) × (R × C))) (x : R × C)
    (unseen : x ∉ h.map Prod.fst) (m : ℕ) (hroom : #(dom h) + m ≤ Fintype.card (R × C))
    (B : Finset (Fin m → R)) :
    (#{σ : Perm (R × C) | Agrees σ h ∧ walkRates σ x m ∈ B} : ℚ) ≤
      (permEscapeSum (fun k => (2 * k + 1) * Fintype.card R) (Fintype.card (R × C)) #(dom h) m +
        ((#B * Fintype.card C ^ m : ℕ) : ℚ) /
          ((Fintype.card (R × C) - #(dom h)).descFactorial m : ℕ)) *
        #{σ : Perm (R × C) | Agrees σ h} := by
  classical
  set N := Fintype.card (R × C)
  set k := #(dom h)
  by_cases hex : ∃ τ : Perm (R × C), Agrees τ h
  swap
  · have hzero : #{σ : Perm (R × C) | Agrees σ h ∧ walkRates σ x m ∈ B} = 0 := by
      rw [card_eq_zero, filter_eq_empty_iff]
      exact fun σ _ hσ => hex ⟨σ, hσ.1⟩
    rw [hzero, Nat.cast_zero]
    exact mul_nonneg (add_nonneg (permEscapeSum_nonneg _ _ _ _)
      (div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _))) (Nat.cast_nonneg _)
  obtain ⟨τ, hτ⟩ := hex
  have hloss := collision_loss h x unseen m
  simp only [Nat.card_eq_fintype_card, Fintype.card_subtype] at hloss
  have hfresh := card_walk_fresh_le h x m B
  have hsplit : #{σ : Perm (R × C) | Agrees σ h ∧ walkRates σ x m ∈ B} ≤
      #{σ : Perm (R × C) | Agrees σ h ∧ ¬ Separated h x (walk σ x m)} +
        #{σ : Perm (R × C) | Agrees σ h ∧ Fresh h x (walk σ x m) ∧ walkRates σ x m ∈ B} := by
    refine (card_le_card fun σ hσ => ?_).trans (card_union_le _ _)
    simp only [mem_filter, mem_univ, true_and, mem_union] at hσ ⊢
    by_cases hsep : Separated h x (walk σ x m)
    · exact Or.inr ⟨hσ.1, fresh_of_separated unseen hsep, hσ.2⟩
    · exact Or.inl ⟨hσ.1, hsep⟩
  have hfac : (N - k - m).factorial * (N - k).descFactorial m = (N - k).factorial :=
    Nat.factorial_mul_descFactorial (by omega)
  have hdesc : (0 : ℚ) < ((N - k).descFactorial m : ℕ) := by
    have : (N - k).descFactorial m ≠ 0 := fun h0 => by
      rw [h0, mul_zero] at hfac
      exact (Nat.factorial_pos _).ne hfac
    exact_mod_cast Nat.pos_of_ne_zero this
  have hag : (#{σ : Perm (R × C) | Agrees σ h} : ℚ) =
      ((N - k - m).factorial : ℚ) * ((N - k).descFactorial m : ℕ) := by
    rw [card_agrees hτ, ← hfac]
    push_cast
    rfl
  have hsecond : (#{σ : Perm (R × C) |
      Agrees σ h ∧ Fresh h x (walk σ x m) ∧ walkRates σ x m ∈ B} : ℚ) ≤
      ((#B * Fintype.card C ^ m : ℕ) : ℚ) / ((N - k).descFactorial m : ℕ) *
        #{σ : Perm (R × C) | Agrees σ h} := by
    have hle : (#{σ : Perm (R × C) |
        Agrees σ h ∧ Fresh h x (walk σ x m) ∧ walkRates σ x m ∈ B} : ℚ) ≤
        ((#B * Fintype.card C ^ m : ℕ) : ℚ) * ((N - k - m).factorial : ℚ) := by
      have := hfresh
      rw [← Nat.sub_sub] at this
      exact_mod_cast this
    rw [hag]
    refine hle.trans (le_of_eq ?_)
    rw [div_mul_eq_mul_div, ← mul_assoc, mul_div_assoc, div_self hdesc.ne', mul_one]
  calc (#{σ : Perm (R × C) | Agrees σ h ∧ walkRates σ x m ∈ B} : ℚ)
      ≤ (#{σ : Perm (R × C) | Agrees σ h ∧ ¬ Separated h x (walk σ x m)} : ℚ) +
          #{σ : Perm (R × C) |
            Agrees σ h ∧ Fresh h x (walk σ x m) ∧ walkRates σ x m ∈ B} := by
        exact_mod_cast hsplit
    _ ≤ _ := by
        rw [add_mul]
        exact add_le_add hloss hsecond

/-- A share that bounds `card_walkRates_mem_le`'s for known pairs of at most `d` inputs and a set
of at most `β` rates:
`m (2 (d + m) + 1) |R| / (|R||C| − d − m + 1) + β |C|^m / (|R||C| − d − m + 1)^m`. -/
noncomputable def walkRate (N Rr Cc d m β : ℕ) : ℚ :=
  ((m * ((2 * (d + m) + 1) * Rr) : ℕ) : ℚ) / (N - d - m + 1 : ℕ) +
    ((β * Cc ^ m : ℕ) : ℚ) / ((N - d - m + 1) ^ m : ℕ)

theorem walkRate_nonneg (N Rr Cc d m β : ℕ) : 0 ≤ walkRate N Rr Cc d m β :=
  add_nonneg (div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _))
    (div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _))

theorem coefficient_le_walkRate {N Rr Cc d m β k b : ℕ} (hk : k ≤ d) (hroom : d + m ≤ N)
    (hb : b ≤ β) :
    permEscapeSum (fun k => (2 * k + 1) * Rr) N k m +
        ((b * Cc ^ m : ℕ) : ℚ) / ((N - k).descFactorial m : ℕ) ≤ walkRate N Rr Cc d m β := by
  have hden : (0 : ℚ) < (N - d - m + 1 : ℕ) := by exact_mod_cast Nat.succ_pos _
  refine add_le_add ?_ ?_
  · calc permEscapeSum (fun k => (2 * k + 1) * Rr) N k m
        ≤ ∑ _j ∈ range m, (((2 * (d + m) + 1) * Rr : ℕ) : ℚ) / (N - d - m + 1 : ℕ) := by
          refine sum_le_sum fun j hj => ?_
          have hj : j < m := mem_range.mp hj
          refine div_le_div₀ (Nat.cast_nonneg _) ?_ hden ?_
          · exact_mod_cast Nat.mul_le_mul_right _ (by omega)
          · exact_mod_cast (by omega : N - d - m + 1 ≤ N - k - j)
      _ = _ := by
          rw [sum_const, card_range, nsmul_eq_mul]
          push_cast
          ring
  · have hpow : (N - d - m + 1) ^ m ≤ (N - k).descFactorial m :=
      (Nat.pow_le_pow_left (by omega) m).trans (Nat.pow_sub_le_descFactorial (N - k) m)
    refine div_le_div₀ (Nat.cast_nonneg _) ?_ ?_ ?_
    · exact_mod_cast Nat.mul_le_mul_right _ hb
    · exact_mod_cast pow_pos (Nat.succ_pos (N - d - m)) m
    · exact_mod_cast hpow

variable {α : Type*}

/-- The event of a multi-block draw at a query: a forward query at a state the known pairs do
not answer, whose next `m` rates land in the bad set that the known pairs and the state name. -/
def walkEvent (m : ℕ) (bad : List ((R × C) × (R × C)) → R × C → Finset (Fin m → R)) :
    PermutationVisits.Test (R × C) α Unit :=
  fun t _ h p _ => ∃ x, t = .inl x ∧ x ∉ h.map Prod.fst ∧ walkRates p x m ∈ bad h x

open Classical in
/-- **Several blocks as one draw, for an adaptive computation.** A computation of at most `Q`
forward and backward queries, with `Q + m` at most the number of states, makes a forward query,
which the earlier pairs do not answer, at a state whose next `m` rates land in a bad set of at
most `β` elements, on at most a `Q · walkRate` share of the permutations. -/
theorem card_walkEvent_le (m β : ℕ)
    (bad : List ((R × C) × (R × C)) → R × C → Finset (Fin m → R)) (hβ : ∀ h x, #(bad h x) ≤ β)
    {A : OracleComp (PermQuery (R × C)) (R × C) α} {Q : ℕ} (hA : A.QueryBound Q)
    (hroom : Q + m ≤ Fintype.card (R × C)) :
    (#{σ : Perm (R × C) | PermutationVisits.visits (walkEvent m bad) A [] σ ()} : ℚ) ≤
      Q * walkRate (Fintype.card (R × C)) (Fintype.card R) (Fintype.card C) Q m β *
        (Fintype.card (R × C)).factorial := by
  have atNode : ∀ (t : PermQuery (R × C)) (k : R × C → OracleComp (PermQuery (R × C)) (R × C) α)
      (h : List ((R × C) × (R × C))) (j : ℕ), (OracleComp.query t k).QueryBound (j + 1) →
      #(dom h) ≤ Q →
        PermutationVisits.mass h (walkEvent m bad t k h) ≤
          walkRate (Fintype.card (R × C)) (Fintype.card R) (Fintype.card C) Q m β *
            PermutationVisits.mass h (fun _ (_ : Unit) => True) := by
    intro t k h j _ hdom
    simp only [PermutationVisits.mass, worlds, univ_unique, sum_singleton,
      Nat.card_eq_fintype_card, Fintype.card_subtype, and_true]
    by_cases hx : ∃ x, t = .inl x ∧ x ∉ h.map Prod.fst
    · obtain ⟨x, rfl, unseen⟩ := hx
      have hset : #(univ.filter fun p : Perm (R × C) => Agrees p h ∧ walkEvent (α := α) m bad
          (.inl x) k h p default) ≤
          #(univ.filter fun p : Perm (R × C) => Agrees p h ∧ walkRates p x m ∈ bad h x) := by
        refine card_le_card fun p hp => ?_
        obtain ⟨hag, y, hy, -, hmem⟩ := (mem_filter.mp hp).2
        obtain rfl : x = y := Sum.inl.inj hy
        exact mem_filter.mpr ⟨mem_univ _, hag, hmem⟩
      refine (Nat.cast_le.mpr hset).trans ?_
      refine (card_walkRates_mem_le h x unseen m (by omega) (bad h x)).trans
        (mul_le_mul_of_nonneg_right ?_ (Nat.cast_nonneg _))
      exact coefficient_le_walkRate hdom hroom (hβ h x)
    · have hzero : #(univ.filter fun p : Perm (R × C) => Agrees p h ∧ walkEvent (α := α) m bad
          t k h p default) = 0 := by
        rw [card_eq_zero, filter_eq_empty_iff]
        rintro p - ⟨-, x, hx₁, hx₂, -⟩
        exact hx ⟨x, hx₁, hx₂⟩
      rw [hzero, Nat.cast_zero]
      exact mul_nonneg (walkRate_nonneg _ _ _ _ _ _) (Nat.cast_nonneg _)
  have htotal := PermutationVisits.total (walkEvent m bad) _ (walkRate_nonneg _ _ _ _ _ _) Q
    atNode A [] Q hA (by simp [dom])
  simpa [PermutationVisits.mass, worlds, Agrees, Nat.card_eq_fintype_card, Fintype.card_subtype,
    Fintype.card_perm] using htotal

end ProtogaLattice.RoK.MultiBlock
