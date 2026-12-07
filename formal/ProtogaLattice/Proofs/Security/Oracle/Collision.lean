import ProtogaLattice.Foundations.Sumcheck.Count
import Mathlib.Order.Interval.Finset.Fin

/-!
# ACK21's collision game and a capped search, counted

[ACK21]: T. Attema, R. Cramer, L. Kohl, "A compressed Σ-protocol theory for lattices",
CRYPTO 2021, ePrint 2021/307, version 3 (14 October 2021), Section 3.1. The binding route's
extractor (`Proofs.Folding.Merged.Extractor`) runs ACK21's collision game to find two accepting transcripts
that share everything but `c`, then searches a few random tuples for a binding break. This module
models both stages by their coins, uniform over finite sets, so that probabilities and expected
numbers of queries are counts and sums divided by the number of coins.

The collision game on a binary matrix `H` with rows `T` and columns `C` (`|C| = N`): query a
uniformly random entry `(τ, c₁)`; if it is a `1`, query the other entries of row `τ` without
replacement, in a uniformly random order, until a second `1` is found or the row is exhausted.
Its coins are `(τ, c₁, σ)` with `σ` an order of the columns (`colOrders`, the bijections
`Fin N → C`), and `gameCost` counts the queries.

* `sum_gameCost_le`: ACK21 Lemma 4's bound on the expected number of queries,
  `∑_ω gameCost ω ≤ 2 |coins|`. A first `1` at `c₁` is followed by the columns that come before
  every other `1` of its row, and a column comes first among `u` columns in a fraction `1/u` of
  the orders (`card_mul_card_firstIn`), so the first `1`s of a row add at most `N` queries per
  order.
* `card_gameWins_le`, `card_gameWins_ge`: the second part of Lemma 4. The game wins on at most a
  fraction `ε` of its coins, since it must first hit a `1`, and on at least `ε − 1/N`, since every
  first `1` in a row with two `1`s wins whatever the order.
* `gameSecond_spec`: on a win the game outputs a second column `c₂ ≠ c₁` of `C` with
  `H(τ, c₂)`.

The capped search: `M` uniform samples from a finite set `X`, stopping at the first in a set `B`.

* `card_search_miss`: all `M` samples miss `B` on `|X ∖ B|^M` of the `|X|^M` coins.
* `sum_searchCost_le`, `mul_sum_searchCost_le`: the expected number of samples is at most `M` and
  at most `|X|/|B|`.

The two stages composed (`extractCost`, `ExtractWins`): after a win the extractor checks the
outcome (`Good`) and, if it fails, searches for a tuple in `Bad`. If every failed outcome has at
least `b` bad tuples, the extractor wins on all but `|W|(|X| − b)^M` of its winning coins
(`card_extractWins_ge`), and its expected number of queries is at most the game's plus
`(|W|/|Ω₁|) min(M, |X|/b)` (`sum_extractCost_le`, `mul_sum_extractCost_le`).
-/

namespace ProtogaLattice.RoK

open Finset Fintype

universe u v

/-! ## The collision game -/

section Game

variable {α β : Type*} [DecidableEq β]

/-- The orders of the columns: the injective maps `Fin |C| → C`, bijections onto `C`. -/
def colOrders (C : Finset β) : Finset (Fin #C → β) :=
  {σ ∈ piFinset fun _ : Fin #C => C | Function.Injective σ}

/-- The game's coins: the first entry `(τ, c₁)` and an order `σ` of the columns. -/
def gameCoins (T : Finset α) (C : Finset β) : Finset (α × β × (Fin #C → β)) :=
  T ×ˢ C ×ˢ colOrders C

theorem card_gameCoins (T : Finset α) (C : Finset β) :
    #(gameCoins T C) = #T * #C * #(colOrders C) := by
  rw [gameCoins, card_product, card_product, mul_assoc]

/-- Some order of the columns exists: `Finset.equivFin`. -/
theorem colOrders_nonempty (C : Finset β) : (colOrders C).Nonempty :=
  ⟨fun i => (C.equivFin.symm i).1, mem_filter.mpr ⟨mem_piFinset.mpr fun i => (C.equivFin.symm i).2,
    fun _ _ h => C.equivFin.symm.injective (Subtype.ext h)⟩⟩

/-- An order of the columns reaches every column. -/
theorem exists_eq_of_mem_colOrders {C : Finset β} {σ : Fin #C → β} (hσ : σ ∈ colOrders C)
    {c : β} (hc : c ∈ C) : ∃ j, σ j = c := by
  rw [colOrders, mem_filter, mem_piFinset] at hσ
  have himg : univ.image σ = C := eq_of_subset_of_card_le
    (fun x hx => by
      obtain ⟨j, -, rfl⟩ := mem_image.mp hx
      exact hσ.1 j)
    (by rw [card_image_of_injective _ hσ.2, card_univ, Fintype.card_fin])
  obtain ⟨j, -, hj⟩ := mem_image.mp (himg ▸ hc)
  exact ⟨j, hj⟩

variable (H : α → β → Prop) [DecidableRel H] {C : Finset β}

/-- The game wins: its first entry `(τ, c₁)` is a `1`, and so is another entry of row `τ`. -/
def GameWins (ω : α × β × (Fin #C → β)) : Prop :=
  H ω.1 ω.2.1 ∧ ∃ j, ω.2.2 j ≠ ω.2.1 ∧ H ω.1 (ω.2.2 j)

/-- The number of entries the game queries: the first, and if it is a `1`, the columns of its row
in the order `σ`, skipping `c₁`, up to and including the first `1` (all `N − 1` if none). -/
def gameCost (ω : α × β × (Fin #C → β)) : ℕ :=
  1 + if H ω.1 ω.2.1 then
    #{i : Fin #C | ω.2.2 i ≠ ω.2.1 ∧ ∀ j < i, ω.2.2 j = ω.2.1 ∨ ¬ H ω.1 (ω.2.2 j)} else 0

open Classical in
/-- The game's second column on a win: the first `1` after `c₁` in the order. -/
noncomputable def gameSecond (ω : α × β × (Fin #C → β)) : β :=
  if h : ∃ j, ω.2.2 j ≠ ω.2.1 ∧ H ω.1 (ω.2.2 j) then ω.2.2 (Fin.find _ h) else ω.2.1

/-- On a win the second column lies in `C`, differs from `c₁` and is a `1` of row `τ`. -/
theorem gameSecond_spec {T : Finset α} {ω : α × β × (Fin #C → β)} (hω : ω ∈ gameCoins T C)
    (hw : GameWins H ω) :
    gameSecond H ω ∈ C ∧ gameSecond H ω ≠ ω.2.1 ∧ H ω.1 (gameSecond H ω) := by
  classical
  have hσ : ω.2.2 ∈ colOrders C := (mem_product.mp (mem_product.mp hω).2).2
  rw [colOrders, mem_filter, mem_piFinset] at hσ
  rw [gameSecond, dite_eq_left hw.2]
  exact ⟨hσ.1 _, (Fin.find_spec hw.2).1, (Fin.find_spec hw.2).2⟩

/-- `x` comes first among `U` in the order `σ`: it sits at a position before which no element of
`U` appears. -/
def FirstIn {n : ℕ} (σ : Fin n → β) (x : β) (U : Finset β) : Prop :=
  ∃ i, σ i = x ∧ ∀ j < i, σ j ∉ U

instance {n : ℕ} (σ : Fin n → β) (x : β) (U : Finset β) : Decidable (FirstIn σ x U) :=
  inferInstanceAs (Decidable (∃ i, σ i = x ∧ ∀ j < i, σ j ∉ U))

/-- Every nonempty `U ⊆ C` has exactly one first element in an order of the columns. -/
theorem existsUnique_firstIn {U : Finset β} {σ : Fin #C → β} (hσ : σ ∈ colOrders C)
    (hU : U ⊆ C) (hne : U.Nonempty) : ∃! x, x ∈ U ∧ FirstIn σ x U := by
  classical
  obtain ⟨u, hu⟩ := hne
  obtain ⟨j₀, hj₀⟩ := exists_eq_of_mem_colOrders hσ (hU hu)
  have hP : ({i | σ i ∈ U} : Finset (Fin #C)).Nonempty := ⟨j₀, by simp [hj₀, hu]⟩
  set i := ({i | σ i ∈ U} : Finset (Fin #C)).min' hP
  have hi : σ i ∈ U := by simpa using min'_mem _ hP
  refine ⟨σ i, ⟨hi, i, rfl, fun j hj hjU => ?_⟩, ?_⟩
  · exact absurd (min'_le _ j (by simpa using hjU)) (not_le.mpr hj)
  · rintro y ⟨hy, i', rfl, hpre⟩
    rcases lt_trichotomy i' i with h | h | h
    · exact absurd (min'_le _ i' (by simpa using hy)) (not_le.mpr h)
    · rw [h]
    · exact absurd hi (hpre i h)

/-- Each order of the columns has one first element of `U`, so the counts of the orders in which
each `x ∈ U` comes first add up to the number of orders. -/
theorem sum_card_firstIn {U : Finset β} (hU : U ⊆ C) (hne : U.Nonempty) :
    ∑ x ∈ U, #{σ ∈ colOrders C | FirstIn σ x U} = #(colOrders C) := by
  simp only [card_filter]
  rw [sum_comm]
  calc ∑ σ ∈ colOrders C, ∑ x ∈ U, (if FirstIn σ x U then 1 else 0)
      = ∑ σ ∈ colOrders C, #{x ∈ U | FirstIn σ x U} := by simp only [card_filter]
    _ = ∑ _σ ∈ colOrders C, 1 := sum_congr rfl fun σ hσ => by
        obtain ⟨x, ⟨hx, hfx⟩, huniq⟩ := existsUnique_firstIn hσ hU hne
        rw [card_eq_one]
        exact ⟨x, ext fun y => by
          simp only [mem_filter, mem_singleton]
          exact ⟨fun h => huniq y h, fun h => h ▸ ⟨hx, hfx⟩⟩⟩
    _ = #(colOrders C) := by rw [sum_const, smul_eq_mul, mul_one]

/-- Swapping two elements of `U ⊆ C` maps an order of the columns to another, in which the second
comes first among `U` if the first did. -/
theorem firstIn_swap {U : Finset β} (hU : U ⊆ C) {x y : β} (hx : x ∈ U) (hy : y ∈ U)
    {σ : Fin #C → β} (hσ : σ ∈ colOrders C) (h : FirstIn σ x U) :
    (Equiv.swap x y ∘ σ) ∈ colOrders C ∧ FirstIn (Equiv.swap x y ∘ σ) y U := by
  rw [colOrders, mem_filter, mem_piFinset] at hσ ⊢
  refine ⟨⟨fun i => ?_, (Equiv.injective _).comp hσ.2⟩, ?_⟩
  · simp only [Function.comp_apply, Equiv.swap_apply_def]
    split_ifs
    · exact hU hy
    · exact hU hx
    · exact hσ.1 i
  · obtain ⟨i, hi, hpre⟩ := h
    refine ⟨i, by simp [hi], fun j hj hjU => hpre j hj ?_⟩
    have hne : ∀ z, z ∉ U → Equiv.swap x y z = z := fun z hz =>
      Equiv.swap_apply_of_ne_of_ne (fun h => hz (h ▸ hx)) fun h => hz (h ▸ hy)
    by_contra hσj
    exact hσj (by simpa [hne _ hσj] using hjU)

/-- Each element of `U ⊆ C` comes first among `U` in a fraction `1/|U|` of the orders. -/
theorem card_mul_card_firstIn {U : Finset β} (hU : U ⊆ C) {x : β} (hx : x ∈ U) :
    #U * #{σ ∈ colOrders C | FirstIn σ x U} = #(colOrders C) := by
  have heq : ∀ y ∈ U, #{σ ∈ colOrders C | FirstIn σ y U} = #{σ ∈ colOrders C | FirstIn σ x U} :=
    fun y hy => card_nbij' (Equiv.swap y x ∘ ·) (Equiv.swap x y ∘ ·)
      (fun σ hσ => by
        rw [coe_filter, Set.mem_ofPred_eq] at hσ ⊢
        exact firstIn_swap hU hy hx hσ.1 hσ.2)
      (fun σ hσ => by
        rw [coe_filter, Set.mem_ofPred_eq] at hσ ⊢
        exact firstIn_swap hU hx hy hσ.1 hσ.2)
      (fun σ _ => by funext i; simp [Equiv.swap_comm y x])
      (fun σ _ => by funext i; simp [Equiv.swap_comm y x])
  rw [← sum_card_firstIn hU ⟨x, hx⟩, sum_congr rfl heq, sum_const, smul_eq_mul]

/-- The game's queries in row `τ` after a first `1` at `c₁`, counted by column: the columns
`x ≠ c₁` that come before every other `1` of the row (themselves included). -/
theorem card_gameQueries_eq (p : β → Prop) [DecidablePred p] (c₁ : β) {σ : Fin #C → β}
    (hσ : σ ∈ colOrders C) :
    #{i : Fin #C | σ i ≠ c₁ ∧ ∀ j < i, σ j = c₁ ∨ ¬ p (σ j)} =
      #{x ∈ C.erase c₁ | FirstIn σ x (insert x ({y ∈ C | p y}.erase c₁))} := by
  have hσ' := hσ
  rw [colOrders, mem_filter, mem_piFinset] at hσ'
  refine card_bij (fun i _ => σ i) (fun i hi => ?_) (fun i _ i' _ h => hσ'.2 h) fun x hx => ?_
  · rw [mem_filter] at hi ⊢
    refine ⟨mem_erase.mpr ⟨hi.2.1, hσ'.1 i⟩, i, rfl, fun j hj hjU => ?_⟩
    rcases mem_insert.mp hjU with h | h
    · exact absurd (hσ'.2 h) (ne_of_lt hj)
    · rw [mem_erase, mem_filter] at h
      rcases hi.2.2 j hj with h' | h'
      · exact h.1 h'
      · exact h' h.2.2
  · rw [mem_filter, mem_erase] at hx
    obtain ⟨⟨hxc, -⟩, i, rfl, hpre⟩ := hx
    refine ⟨i, mem_filter.mpr ⟨mem_univ _, hxc, fun j hj => ?_⟩, rfl⟩
    have := hpre j hj
    rw [mem_insert, mem_erase, mem_filter, not_or, not_and_or, not_and_or] at this
    rcases this.2 with h | h | h
    · exact Or.inl (not_not.mp h)
    · exact absurd (hσ'.1 j) h
    · exact Or.inr h

/-- ACK21 Lemma 4's first part ([ACK21] Section 3.1): the collision game makes an expected number
of at most `2` queries. The coins are uniform over `gameCoins T C`, `gameCost` counts the queries,
and the expected number is their sum divided by the number of coins. In a row with `m` ones out
of `N` columns, a first `1` at `c₁` is followed by the columns that come before every other `1`;
a column comes first among a set of `u` columns in a fraction `1/u` of the orders
(`card_mul_card_firstIn`), so the `m` first `1`s add at most `N` queries per order. -/
theorem sum_gameCost_le (T : Finset α) (C : Finset β) :
    ∑ ω ∈ gameCoins T C, gameCost H ω ≤ 2 * #(gameCoins T C) := by
  set O := colOrders C
  -- In one row, the queries after the first are at most `|C|` per order.
  have hrow : ∀ τ, ∑ c₁ ∈ C with H τ c₁, ∑ σ ∈ O,
      #{i : Fin #C | σ i ≠ c₁ ∧ ∀ j < i, σ j = c₁ ∨ ¬ H τ (σ j)} ≤ #C * #O := by
    intro τ
    set ones := {y ∈ C | H τ y}
    have hone : ∀ c₁ ∈ ones, #ones * ∑ σ ∈ O,
        #{i : Fin #C | σ i ≠ c₁ ∧ ∀ j < i, σ j = c₁ ∨ ¬ H τ (σ j)} ≤ #C * #O := by
      intro c₁ hc₁
      have hc₁C : c₁ ∈ C := (mem_filter.mp hc₁).1
      set ones' := ones.erase c₁
      have hcard' : #ones' + 1 = #ones := by
        rw [card_erase_of_mem hc₁]
        have := card_pos.mpr ⟨c₁, hc₁⟩
        omega
      have hsplit : C.erase c₁ = {x ∈ C | ¬ H τ x} ∪ ones' := by
        ext x
        simp only [mem_erase, mem_union, mem_filter, ones', ones]
        constructor
        · rintro ⟨hne, hx⟩
          by_cases h : H τ x
          · exact Or.inr ⟨hne, hx, h⟩
          · exact Or.inl ⟨hx, h⟩
        · rintro (⟨hx, h⟩ | ⟨hne, hx, -⟩)
          · exact ⟨fun h' => h (h' ▸ (mem_filter.mp hc₁).2), hx⟩
          · exact ⟨hne, hx⟩
      have hdisj : Disjoint {x ∈ C | ¬ H τ x} ones' := disjoint_left.mpr fun x hx hx' => by
        rw [mem_filter] at hx
        exact hx.2 (mem_filter.mp (mem_of_mem_erase hx')).2
      have hones'C : ones' ⊆ C := fun x hx => (mem_filter.mp (mem_of_mem_erase hx)).1
      calc #ones * ∑ σ ∈ O, #{i : Fin #C | σ i ≠ c₁ ∧ ∀ j < i, σ j = c₁ ∨ ¬ H τ (σ j)}
          = #ones * ∑ x ∈ C.erase c₁, #{σ ∈ O | FirstIn σ x (insert x ones')} := by
            congr 1
            rw [sum_congr rfl fun σ hσ => card_gameQueries_eq (H τ) c₁ hσ]
            simp only [card_filter]
            exact sum_comm
        _ = ∑ x ∈ {x ∈ C | ¬ H τ x}, #ones * #{σ ∈ O | FirstIn σ x (insert x ones')} +
              #ones * ∑ x ∈ ones', #{σ ∈ O | FirstIn σ x ones'} := by
            rw [hsplit, sum_union hdisj, mul_add, mul_sum]
            congr 2
            exact sum_congr rfl fun x hx => by rw [insert_eq_of_mem hx]
        _ ≤ ∑ _x ∈ {x ∈ C | ¬ H τ x}, #O + #ones * #O := by
            refine Nat.add_le_add (le_of_eq (sum_congr rfl fun x hx => ?_)) ?_
            · rw [mem_filter] at hx
              have hxo : x ∉ ones' := fun h => hx.2 (mem_filter.mp (mem_of_mem_erase h)).2
              have hU : insert x ones' ⊆ C := insert_subset hx.1 hones'C
              rw [← card_mul_card_firstIn hU (mem_insert_self x ones'),
                card_insert_of_notMem hxo, hcard']
            · rcases ones'.eq_empty_or_nonempty with he | hne
              · rw [he, Finset.sum_empty, mul_zero]
                exact Nat.zero_le _
              · rw [sum_card_firstIn hones'C hne]
        _ = (#{x ∈ C | ¬ H τ x} + #ones) * #O := by rw [sum_const, smul_eq_mul, add_mul]
        _ = #C * #O := by
            rw [add_comm, card_filter_add_card_filter_not]
    rcases ones.eq_empty_or_nonempty with he | ⟨c, hc⟩
    · rw [he, Finset.sum_empty]
      exact Nat.zero_le _
    · have hpos : 0 < #ones := card_pos.mpr ⟨c, hc⟩
      refine Nat.le_of_mul_le_mul_left ?_ hpos
      calc #ones * ∑ c₁ ∈ ones, ∑ σ ∈ O,
            #{i : Fin #C | σ i ≠ c₁ ∧ ∀ j < i, σ j = c₁ ∨ ¬ H τ (σ j)}
          = ∑ c₁ ∈ ones, #ones * ∑ σ ∈ O,
              #{i : Fin #C | σ i ≠ c₁ ∧ ∀ j < i, σ j = c₁ ∨ ¬ H τ (σ j)} := mul_sum _ _ _
        _ ≤ ∑ _c₁ ∈ ones, #C * #O := sum_le_sum hone
        _ = #ones * (#C * #O) := by rw [sum_const, smul_eq_mul]
  calc ∑ ω ∈ gameCoins T C, gameCost H ω
      = ∑ τ ∈ T, (#C * #O + ∑ c₁ ∈ C with H τ c₁, ∑ σ ∈ O,
          #{i : Fin #C | σ i ≠ c₁ ∧ ∀ j < i, σ j = c₁ ∨ ¬ H τ (σ j)}) := by
        rw [gameCoins, sum_product]
        refine sum_congr rfl fun τ _ => ?_
        rw [sum_product]
        simp only [gameCost, sum_add_distrib, sum_const, smul_eq_mul, mul_one]
        congr 1
        rw [sum_filter]
        refine sum_congr rfl fun c _ => ?_
        by_cases h : H τ c <;> simp [h, O]
    _ ≤ ∑ _τ ∈ T, 2 * (#C * #O) := sum_le_sum fun τ _ => by
        have := hrow τ
        omega
    _ = 2 * #(gameCoins T C) := by
        rw [sum_const, smul_eq_mul, card_gameCoins]
        ring

/-- The game wins only from a first entry that is a `1`: on at most `#ones · |orders|` coins. -/
theorem card_gameWins_le (T : Finset α) (C : Finset β) [DecidablePred (GameWins H (C := C))] :
    #{ω ∈ gameCoins T C | GameWins H ω} ≤ #{p ∈ T ×ˢ C | H p.1 p.2} * #(colOrders C) := by
  rw [← card_product]
  refine card_le_card_of_injOn (fun ω => ((ω.1, ω.2.1), ω.2.2)) (fun ω hω => ?_) ?_
  · rw [mem_coe, mem_filter] at hω
    obtain ⟨hmem, hw⟩ := hω
    simp only [gameCoins, mem_product] at hmem
    simp only [coe_product, coe_filter, Set.mem_prod, Set.mem_ofPred_eq, mem_product]
    exact ⟨⟨⟨hmem.1, hmem.2.1⟩, hw.1⟩, hmem.2.2⟩
  · intro ω _ ω' _ h
    simp only [Prod.mk.injEq] at h
    exact Prod.ext h.1.1 (Prod.ext h.1.2 h.2)

/-- The second part of ACK21 Lemma 4: the game wins on at least `(#ones − |T|) |orders|` coins, so
with probability at least `ε − 1/N`. A first `1` in a row with another `1` wins for every order. -/
theorem card_gameWins_ge (T : Finset α) (C : Finset β) [DecidablePred (GameWins H (C := C))] :
    #{p ∈ T ×ˢ C | H p.1 p.2} * #(colOrders C) ≤
      #{ω ∈ gameCoins T C | GameWins H ω} + #T * #(colOrders C) := by
  classical
  have hrow : ∀ τ ∈ T, #{c ∈ C | H τ c} * #(colOrders C) ≤
      #{p ∈ C ×ˢ colOrders C | GameWins H (τ, p)} + #(colOrders C) := by
    intro τ _
    by_cases h2 : 2 ≤ #{c ∈ C | H τ c}
    · have hall : ∀ c₁ ∈ C, H τ c₁ → ∀ σ ∈ colOrders C, GameWins H (τ, c₁, σ) := by
        intro c₁ hc₁ hH σ hσ
        obtain ⟨c₂, hc₂, hne⟩ : ∃ c₂ ∈ {c ∈ C | H τ c}, c₂ ≠ c₁ :=
          exists_mem_ne (by omega) c₁
        rw [mem_filter] at hc₂
        obtain ⟨j, hj⟩ := exists_eq_of_mem_colOrders hσ hc₂.1
        refine ⟨hH, j, ?_, ?_⟩
        · show σ j ≠ c₁
          rw [hj]
          exact hne
        · show H τ (σ j)
          rw [hj]
          exact hc₂.2
      refine (Nat.le_of_eq ?_).trans (Nat.le_add_right _ _)
      rw [← card_product]
      congr 1
      ext p
      simp only [mem_product, mem_filter]
      constructor
      · rintro ⟨⟨hc, hH⟩, hσ⟩
        exact ⟨⟨hc, hσ⟩, hall p.1 hc hH p.2 hσ⟩
      · rintro ⟨⟨hc, hσ⟩, hw⟩
        exact ⟨⟨hc, hw.1⟩, hσ⟩
    · calc #{c ∈ C | H τ c} * #(colOrders C) ≤ 1 * #(colOrders C) :=
            Nat.mul_le_mul_right _ (by omega)
        _ ≤ _ := by rw [one_mul]; exact Nat.le_add_left _ _
  calc #{p ∈ T ×ˢ C | H p.1 p.2} * #(colOrders C)
      = ∑ τ ∈ T, #{c ∈ C | H τ c} * #(colOrders C) := by
        rw [card_filter_product T C fun p => H p.1 p.2, sum_mul]
    _ ≤ ∑ τ ∈ T, (#{p ∈ C ×ˢ colOrders C | GameWins H (τ, p)} + #(colOrders C)) :=
        sum_le_sum hrow
    _ = #{ω ∈ gameCoins T C | GameWins H ω} + #T * #(colOrders C) := by
        rw [sum_add_distrib, sum_const, smul_eq_mul, gameCoins, card_filter_product]

end Game

/-! ## The capped search -/

section Search

variable {γ : Type*} (B : γ → Prop) [DecidablePred B]

/-- The number of samples the search queries: up to and including the first in `B`, or all
`M`. -/
def searchCost {M : ℕ} (xs : Fin M → γ) : ℕ :=
  #{i : Fin M | ∀ j < i, ¬ B (xs j)}

/-- The samples before position `i` miss `B` on `|X ∖ B|^i |X|^{M−i}` of the coins. -/
theorem card_miss_before (X : Finset γ) {M : ℕ} (i : Fin M) :
    #{xs ∈ piFinset (fun _ : Fin M => X) | ∀ j < i, ¬ B (xs j)} =
      #{x ∈ X | ¬ B x} ^ (i : ℕ) * #X ^ (M - i) := by
  classical
  have h : {xs ∈ piFinset (fun _ : Fin M => X) | ∀ j < i, ¬ B (xs j)} =
      piFinset fun j : Fin M => if j < i then {x ∈ X | ¬ B x} else X := by
    ext xs
    simp only [mem_filter, mem_piFinset]
    constructor
    · rintro ⟨hX, hB⟩ j
      split_ifs with hj
      · exact mem_filter.mpr ⟨hX j, hB j hj⟩
      · exact hX j
    · intro h
      refine ⟨fun j => ?_, fun j hj => ?_⟩
      · have := h j
        split_ifs at this
        · exact (mem_filter.mp this).1
        · exact this
      · have := h j
        rw [ite_eq_left hj] at this
        exact (mem_filter.mp this).2
  rw [h, card_piFinset]
  simp only [apply_ite card]
  rw [prod_ite, prod_const, prod_const, filter_gt_eq_Iio, Fin.card_Iio]
  congr 2
  have hsplit := card_filter_add_card_filter_not (s := (univ : Finset (Fin M))) (· < i)
  rw [filter_gt_eq_Iio, Fin.card_Iio, card_univ, Fintype.card_fin] at hsplit
  omega

/-- All `M` samples miss `B` on `|X ∖ B|^M` of the `|X|^M` coins. -/
theorem card_search_miss (X : Finset γ) (M : ℕ) :
    #{xs ∈ piFinset (fun _ : Fin M => X) | ∀ i, ¬ B (xs i)} = #{x ∈ X | ¬ B x} ^ M := by
  classical
  have h : {xs ∈ piFinset (fun _ : Fin M => X) | ∀ i, ¬ B (xs i)} =
      piFinset fun _ : Fin M => {x ∈ X | ¬ B x} := by
    ext xs
    simp only [mem_filter, mem_piFinset]
    exact ⟨fun h i => ⟨h.1 i, h.2 i⟩, fun h => ⟨fun i => (h i).1, fun i => (h i).2⟩⟩
  rw [h, card_piFinset, prod_const, card_univ, Fintype.card_fin]

/-- The search queries at most `M` samples. -/
theorem sum_searchCost_le (X : Finset γ) (M : ℕ) :
    ∑ xs ∈ piFinset (fun _ : Fin M => X), searchCost B xs ≤ M * #X ^ M := by
  calc ∑ xs ∈ piFinset (fun _ : Fin M => X), searchCost B xs
      ≤ ∑ _xs ∈ piFinset (fun _ : Fin M => X), M :=
        sum_le_sum fun xs _ => (card_filter_le _ _).trans (by simp)
    _ = M * #X ^ M := by
        rw [sum_const, smul_eq_mul, card_piFinset, prod_const, card_univ, Fintype.card_fin,
          mul_comm]

/-- The telescoping sum behind the geometric bound: with `a + b = s`,
`b ∑_{i<M} a^i s^{M−i} + a^M s = s^{M+1}`. -/
theorem geom_telescope (a b s : ℕ) (h : a + b = s) :
    ∀ M : ℕ, b * ∑ i ∈ range M, a ^ i * s ^ (M - i) + a ^ M * s = s ^ (M + 1)
  | 0 => by simp
  | M + 1 => by
    have ih := geom_telescope a b s h M
    have hsum : ∑ i ∈ range (M + 1), a ^ i * s ^ (M + 1 - i) =
        s * ∑ i ∈ range M, a ^ i * s ^ (M - i) + a ^ M * s := by
      rw [sum_range_succ, mul_sum]
      congr 1
      · refine sum_congr rfl fun i hi => ?_
        rw [mem_range] at hi
        rw [show M + 1 - i = M - i + 1 by omega, pow_succ]
        ring
      · rw [Nat.add_sub_cancel_left, pow_one]
    rw [hsum, pow_succ a M]
    calc b * (s * ∑ i ∈ range M, a ^ i * s ^ (M - i) + a ^ M * s) + a ^ M * a * s
        = s * (b * ∑ i ∈ range M, a ^ i * s ^ (M - i) + a ^ M * s) := by rw [← h]; ring
      _ = s * s ^ (M + 1) := by rw [ih]
      _ = s ^ (M + 1 + 1) := by ring

/-- The search queries an expected number of at most `|X|/|B|` samples:
`|B| ∑_{xs} searchCost(xs) ≤ |X|^{M+1}`. -/
theorem mul_sum_searchCost_le (X : Finset γ) (M : ℕ) :
    #{x ∈ X | B x} * ∑ xs ∈ piFinset (fun _ : Fin M => X), searchCost B xs ≤ #X ^ (M + 1) := by
  classical
  have hcomm : ∑ xs ∈ piFinset (fun _ : Fin M => X), searchCost B xs =
      ∑ i : Fin M, #{xs ∈ piFinset (fun _ : Fin M => X) | ∀ j < i, ¬ B (xs j)} := by
    simp only [searchCost, card_filter]
    exact sum_comm
  have hsum : ∑ xs ∈ piFinset (fun _ : Fin M => X), searchCost B xs =
      ∑ i ∈ range M, #{x ∈ X | ¬ B x} ^ i * #X ^ (M - i) := by
    rw [hcomm, ← Fin.sum_univ_eq_sum_range (fun i => #{x ∈ X | ¬ B x} ^ i * #X ^ (M - i))]
    exact sum_congr rfl fun i _ => card_miss_before B X i
  have hsplit : #{x ∈ X | ¬ B x} + #{x ∈ X | B x} = #X := by
    rw [add_comm]
    exact card_filter_add_card_filter_not _
  have h := geom_telescope _ _ _ hsplit M
  rw [hsum]
  omega

end Search

/-! ## The two stages composed -/

section Compose

variable {κ₁ γ : Type*} (W : κ₁ → Prop) [DecidablePred W] (cost₁ : κ₁ → ℕ)
  (Good : κ₁ → Prop) [DecidablePred Good] (Bad : κ₁ → γ → Prop) [∀ ω, DecidablePred (Bad ω)]

/-- The extractor's queries on the coins `(ω₁, xs)`: the first stage's, then the search's if the
first stage won with a failed outcome. -/
def extractCost {M : ℕ} (ω : κ₁ × (Fin M → γ)) : ℕ :=
  cost₁ ω.1 + if W ω.1 ∧ ¬ Good ω.1 then searchCost (Bad ω.1) ω.2 else 0

/-- The extractor succeeds: the first stage won, and its outcome is good or a sample is bad. -/
def ExtractWins {M : ℕ} (ω : κ₁ × (Fin M → γ)) : Prop :=
  W ω.1 ∧ (Good ω.1 ∨ ∃ i, Bad ω.1 (ω.2 i))

/-- If every winning first-stage outcome that is not good has at least `b` bad tuples in `X`, the
extractor fails on at most `|W| (|X| − b)^M` of its winning coins. -/
theorem card_extractWins_ge (Ω₁ : Finset κ₁) (X : Finset γ) (M b : ℕ)
    [DecidablePred (ExtractWins W Good Bad (M := M))]
    (hb : ∀ ω₁ ∈ Ω₁, W ω₁ → ¬ Good ω₁ → b ≤ #{x ∈ X | Bad ω₁ x}) :
    #{ω₁ ∈ Ω₁ | W ω₁} * #X ^ M ≤
      #{ω ∈ Ω₁ ×ˢ piFinset (fun _ : Fin M => X) | ExtractWins W Good Bad ω} +
        #{ω₁ ∈ Ω₁ | W ω₁} * (#X - b) ^ M := by
  classical
  rw [card_filter_product]
  have hX : #(piFinset fun _ : Fin M => X) = #X ^ M := by
    rw [card_piFinset, prod_const, card_univ, Fintype.card_fin]
  have hω : ∀ ω₁ ∈ Ω₁, W ω₁ → #X ^ M ≤
      #{xs ∈ piFinset (fun _ : Fin M => X) | ExtractWins W Good Bad (ω₁, xs)} + (#X - b) ^ M := by
    intro ω₁ hω₁ hw
    by_cases hg : Good ω₁
    · refine (Nat.le_of_eq ?_).trans (Nat.le_add_right _ _)
      rw [← hX]
      congr 1
      exact (filter_true_of_mem fun xs _ => ⟨hw, Or.inl hg⟩).symm
    · have hmiss := card_search_miss (Bad ω₁) X M
      have hsplit := card_filter_add_card_filter_not (s := piFinset fun _ : Fin M => X)
        fun xs => ∀ i, ¬ Bad ω₁ (xs i)
      have hle : #{xs ∈ piFinset (fun _ : Fin M => X) | ¬ ∀ i, ¬ Bad ω₁ (xs i)} ≤
          #{xs ∈ piFinset (fun _ : Fin M => X) | ExtractWins W Good Bad (ω₁, xs)} :=
        card_le_card fun xs hxs => by
          rw [mem_filter] at hxs ⊢
          refine ⟨hxs.1, hw, Or.inr ?_⟩
          push Not at hxs
          exact hxs.2
      have hbad : #{x ∈ X | ¬ Bad ω₁ x} ≤ #X - b := by
        have h2 : #{x ∈ X | Bad ω₁ x} + #{x ∈ X | ¬ Bad ω₁ x} = #X :=
          card_filter_add_card_filter_not _
        have h3 : b ≤ #{x ∈ X | Bad ω₁ x} := hb ω₁ hω₁ hw hg
        omega
      have hpow := Nat.pow_le_pow_left hbad M
      calc #X ^ M = #(piFinset fun _ : Fin M => X) := hX.symm
        _ = #{xs ∈ piFinset (fun _ : Fin M => X) | ∀ i, ¬ Bad ω₁ (xs i)} +
            #{xs ∈ piFinset (fun _ : Fin M => X) | ¬ ∀ i, ¬ Bad ω₁ (xs i)} := hsplit.symm
        _ = #{x ∈ X | ¬ Bad ω₁ x} ^ M +
            #{xs ∈ piFinset (fun _ : Fin M => X) | ¬ ∀ i, ¬ Bad ω₁ (xs i)} := by rw [hmiss]
        _ ≤ (#X - b) ^ M + #{xs ∈ piFinset (fun _ : Fin M => X) |
            ExtractWins W Good Bad (ω₁, xs)} := Nat.add_le_add hpow hle
        _ = _ := add_comm _ _
  calc #{ω₁ ∈ Ω₁ | W ω₁} * #X ^ M = ∑ ω₁ ∈ Ω₁ with W ω₁, #X ^ M := by
        rw [sum_const, smul_eq_mul]
    _ ≤ ∑ ω₁ ∈ Ω₁ with W ω₁, (#{xs ∈ piFinset (fun _ : Fin M => X) |
          ExtractWins W Good Bad (ω₁, xs)} + (#X - b) ^ M) :=
        sum_le_sum fun ω₁ h => hω ω₁ (mem_filter.mp h).1 (mem_filter.mp h).2
    _ ≤ ∑ ω₁ ∈ Ω₁, #{xs ∈ piFinset (fun _ : Fin M => X) | ExtractWins W Good Bad (ω₁, xs)} +
          #{ω₁ ∈ Ω₁ | W ω₁} * (#X - b) ^ M := by
        rw [sum_add_distrib, sum_const, smul_eq_mul]
        exact Nat.add_le_add_right (sum_le_sum_of_subset (filter_subset _ _)) _

/-- The extractor's queries: the first stage's on every coin, and at most `M` more on its winning
coins. -/
theorem sum_extractCost_le (Ω₁ : Finset κ₁) (X : Finset γ) (M : ℕ) :
    ∑ ω ∈ Ω₁ ×ˢ piFinset (fun _ : Fin M => X), extractCost W cost₁ Good Bad ω ≤
      (∑ ω₁ ∈ Ω₁, cost₁ ω₁) * #X ^ M + #{ω₁ ∈ Ω₁ | W ω₁} * (M * #X ^ M) := by
  classical
  have hX : #(piFinset fun _ : Fin M => X) = #X ^ M := by
    rw [card_piFinset, prod_const, card_univ, Fintype.card_fin]
  have h1 : ∑ ω₁ ∈ Ω₁, ∑ _xs ∈ piFinset (fun _ : Fin M => X), cost₁ ω₁ =
      (∑ ω₁ ∈ Ω₁, cost₁ ω₁) * #X ^ M := by
    rw [sum_mul]
    exact sum_congr rfl fun ω₁ _ => by rw [sum_const, smul_eq_mul, hX, mul_comm]
  rw [sum_product]
  simp only [extractCost, sum_add_distrib]
  rw [h1]
  refine Nat.add_le_add_left ?_ _
  calc ∑ ω₁ ∈ Ω₁, ∑ xs ∈ piFinset (fun _ : Fin M => X),
        (if W ω₁ ∧ ¬ Good ω₁ then searchCost (Bad ω₁) xs else 0)
      ≤ ∑ ω₁ ∈ Ω₁, if W ω₁ then M * #X ^ M else 0 := sum_le_sum fun ω₁ _ => by
        by_cases h : W ω₁ ∧ ¬ Good ω₁
        · simp only [ite_eq_left h, ite_eq_left h.1]
          exact sum_searchCost_le (Bad ω₁) X M
        · simp only [ite_eq_right h, sum_const_zero]
          exact Nat.zero_le _
    _ = #{ω₁ ∈ Ω₁ | W ω₁} * (M * #X ^ M) := by rw [← sum_filter, sum_const, smul_eq_mul]

/-- The extractor's queries, with the search's geometric bound: if every winning outcome that is
not good has at least `b` bad tuples, `b ∑ cost ≤ b (∑ cost₁) |X|^M + |W| |X|^{M+1}`. -/
theorem mul_sum_extractCost_le (Ω₁ : Finset κ₁) (X : Finset γ) (M b : ℕ)
    (hb : ∀ ω₁ ∈ Ω₁, W ω₁ → ¬ Good ω₁ → b ≤ #{x ∈ X | Bad ω₁ x}) :
    b * ∑ ω ∈ Ω₁ ×ˢ piFinset (fun _ : Fin M => X), extractCost W cost₁ Good Bad ω ≤
      b * (∑ ω₁ ∈ Ω₁, cost₁ ω₁) * #X ^ M + #{ω₁ ∈ Ω₁ | W ω₁} * #X ^ (M + 1) := by
  classical
  have hX : #(piFinset fun _ : Fin M => X) = #X ^ M := by
    rw [card_piFinset, prod_const, card_univ, Fintype.card_fin]
  have h1 : ∑ ω₁ ∈ Ω₁, ∑ _xs ∈ piFinset (fun _ : Fin M => X), cost₁ ω₁ =
      (∑ ω₁ ∈ Ω₁, cost₁ ω₁) * #X ^ M := by
    rw [sum_mul]
    exact sum_congr rfl fun ω₁ _ => by rw [sum_const, smul_eq_mul, hX, mul_comm]
  rw [sum_product]
  simp only [extractCost, sum_add_distrib]
  rw [h1, mul_add, ← mul_assoc]
  refine Nat.add_le_add_left ?_ _
  rw [mul_sum]
  calc ∑ ω₁ ∈ Ω₁, b * ∑ xs ∈ piFinset (fun _ : Fin M => X),
        (if W ω₁ ∧ ¬ Good ω₁ then searchCost (Bad ω₁) xs else 0)
      ≤ ∑ ω₁ ∈ Ω₁, if W ω₁ then #X ^ (M + 1) else 0 := sum_le_sum fun ω₁ hω₁ => by
        by_cases h : W ω₁ ∧ ¬ Good ω₁
        · simp only [ite_eq_left h, ite_eq_left h.1]
          exact (Nat.mul_le_mul_right _ (hb ω₁ hω₁ h.1 h.2)).trans
            (mul_sum_searchCost_le (Bad ω₁) X M)
        · simp only [ite_eq_right h, sum_const_zero, mul_zero]
          exact Nat.zero_le _
    _ = #{ω₁ ∈ Ω₁ | W ω₁} * #X ^ (M + 1) := by rw [← sum_filter, sum_const, smul_eq_mul]

end Compose

end ProtogaLattice.RoK
