import ProtogaLattice.Spec.Security.Oracle.Oracle
import PGLToMathlib.Data.Fintype.Perm
import Mathlib.Algebra.BigOperators.Group.Finset.Piecewise
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Data.Rat.Cast.Order

/-!
# A uniform permutation queried both ways, and its escape bound

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1, the permutation
step. Chiesa and Orrù's duplex-sponge analysis (ePrint 2025/536, section 5.6) bounds its bad events
over a uniform permutation `σ` of a finite `S` that the adversary queries forwards and backwards.
A probability is a number of permutations divided by `|S|!`, as `Spec.Security.Oracle.Oracle` counts tables.

* `PermQuery S`: a query forwards at an input (`.inl x`, answered `σ x`) or backwards at an output
  (`.inr y`, answered `σ⁻¹ y`). An adaptive computation is an `OracleComp (PermQuery S) S α`.
* `PermEscapes esc A h σ`: some query of the run that the pairs revealed before it do not answer
  gets an answer in its escape set `esc h t`, which the earlier pairs `h` (newest first) and the
  query `t` choose.
* `card_permEscapes_le`: if a fresh query's escape set has at most `g k` elements when the pairs
  have `k` inputs, a computation of at most `Q` queries escapes on at most a
  `∑_{j<Q} g j / (|S| − j)` share of the permutations, a rational. Each fresh answer is uniform over the
  `|S| − k` values the pairs leave (`Equiv.Perm.card_eqOn_apply_eq`,
  `Equiv.Perm.card_eqOn_symm_apply_eq`), and a query the pairs answer is no fresh chance.
-/

namespace ProtogaLattice.RoK

open Finset Equiv

variable {S α : Type*}

/-- A query to a permutation of `S`: forwards at an input, or backwards at an output. -/
abbrev PermQuery (S : Type*) := S ⊕ S

namespace PermQuery

/-- The permutation's answer: `σ x` forwards, `σ⁻¹ y` backwards. -/
def answer (σ : Perm S) : PermQuery S → S
  | .inl x => σ x
  | .inr y => σ.symm y

/-- The input-output pair that a query and its answer reveal. -/
def reveal : PermQuery S → S → S × S
  | .inl x, y => (x, y)
  | .inr y, x => (x, y)

/-- The pairs `h` answer the query: a known input forwards, or a known output backwards. -/
def Known (h : List (S × S)) : PermQuery S → Prop
  | .inl x => x ∈ h.map Prod.fst
  | .inr y => y ∈ h.map Prod.snd

instance [DecidableEq S] (h : List (S × S)) : (t : PermQuery S) → Decidable (Known h t)
  | .inl x => inferInstanceAs (Decidable (x ∈ h.map Prod.fst))
  | .inr y => inferInstanceAs (Decidable (y ∈ h.map Prod.snd))

end PermQuery

open PermQuery

/-- The permutation agrees with every pair of `h`. -/
def Agrees (σ : Perm S) (h : List (S × S)) : Prop := ∀ p ∈ h, σ p.1 = p.2

instance [DecidableEq S] (σ : Perm S) (h : List (S × S)) : Decidable (Agrees σ h) :=
  inferInstanceAs (Decidable (∀ p ∈ h, σ p.1 = p.2))

/-- Some query of the run on `σ` that the pairs revealed before it (`h`, newest first) do not
answer gets an answer in its escape set `esc h t`. -/
def PermEscapes (esc : List (S × S) → PermQuery S → Finset S) :
    OracleComp (PermQuery S) S α → List (S × S) → Perm S → Prop
  | .pure _, _, _ => False
  | .query t k, h, σ =>
    (¬ Known h t ∧ answer σ t ∈ esc h t) ∨
      PermEscapes esc (k (answer σ t)) (reveal t (answer σ t) :: h) σ

instance decPermEscapes [DecidableEq S] (esc : List (S × S) → PermQuery S → Finset S) :
    (A : OracleComp (PermQuery S) S α) → (h : List (S × S)) → (σ : Perm S) →
      Decidable (PermEscapes esc A h σ)
  | .pure _, _, _ => isFalse id
  | .query t k, h, σ =>
    haveI := decPermEscapes esc (k (answer σ t)) (reveal t (answer σ t) :: h) σ
    inferInstanceAs (Decidable ((¬ Known h t ∧ answer σ t ∈ esc h t) ∨
      PermEscapes esc (k (answer σ t)) (reveal t (answer σ t) :: h) σ))

/-! ## Agreement with the known pairs -/

theorem agrees_cons {σ : Perm S} {p : S × S} {h : List (S × S)} :
    Agrees σ (p :: h) ↔ σ p.1 = p.2 ∧ Agrees σ h := by
  simp [Agrees]

/-- Agreeing with the pair a query reveals is giving that answer. -/
theorem agrees_reveal_cons {σ : Perm S} {t : PermQuery S} {u : S} {h : List (S × S)} :
    Agrees σ (reveal t u :: h) ↔ Agrees σ h ∧ answer σ t = u := by
  rw [agrees_cons, and_comm]
  cases t with
  | inl x => rfl
  | inr y => simp only [reveal, answer]; rw [Equiv.symm_apply_eq, eq_comm]

/-- A query the pairs answer has the same answer under every permutation that agrees with them. -/
theorem answer_eq_of_known {h : List (S × S)} {t : PermQuery S} (ht : Known h t) {σ τ : Perm S}
    (hσ : Agrees σ h) (hτ : Agrees τ h) : answer σ t = answer τ t := by
  cases t with
  | inl x =>
    simp only [Known, List.mem_map] at ht
    obtain ⟨p, hp, rfl⟩ := ht
    simp only [answer, hσ p hp, hτ p hp]
  | inr y =>
    simp only [Known, List.mem_map] at ht
    obtain ⟨p, hp, rfl⟩ := ht
    simp only [answer]
    rw [(Equiv.symm_apply_eq σ).mpr (hσ p hp).symm, (Equiv.symm_apply_eq τ).mpr (hτ p hp).symm]

variable [DecidableEq S]

/-- The inputs of the pairs `h`. -/
def dom (h : List (S × S)) : Finset S := (h.map Prod.fst).toFinset

/-- The output that `h` gives the input `z`, the first match; `z` itself if there is none. -/
def lookup (h : List (S × S)) (z : S) : S := ((h.find? fun p => p.1 = z).map Prod.snd).getD z

/-- On the inputs of `h`, a permutation that agrees with `h` is `lookup h`. -/
theorem agrees_iff_eqOn {τ : Perm S} {h : List (S × S)} (hτ : Agrees τ h) (σ : Perm S) :
    Agrees σ h ↔ ∀ z ∈ dom h, σ z = lookup h z := by
  have key : ∀ z ∈ dom h, ∃ p ∈ h, p.1 = z ∧ lookup h z = p.2 := by
    intro z hz
    simp only [dom, List.mem_toFinset, List.mem_map] at hz
    obtain ⟨p₀, hp₀, rfl⟩ := hz
    obtain ⟨p, hp⟩ : ∃ p, h.find? (fun p => p.1 = p₀.1) = some p :=
      Option.isSome_iff_exists.mp (List.find?_isSome.mpr ⟨p₀, hp₀, by simp⟩)
    refine ⟨p, List.mem_of_find?_eq_some hp, by simpa using List.find?_some hp, ?_⟩
    simp [lookup, hp]
  constructor
  · intro hσ z hz
    obtain ⟨p, hp, rfl, hl⟩ := key z hz
    rw [hl, hσ p hp]
  · intro hσ p hp
    have hz : p.1 ∈ dom h := by
      simp only [dom, List.mem_toFinset, List.mem_map]; exact ⟨p, hp, rfl⟩
    obtain ⟨p', hp', hp'1, hl⟩ := key p.1 hz
    rw [hσ p.1 hz, hl, ← hτ p' hp', hp'1, hτ p hp]

/-- Revealing an answered query's pair adds no input. -/
theorem dom_reveal_of_known {h : List (S × S)} {t : PermQuery S} (ht : Known h t) {τ : Perm S}
    (hτ : Agrees τ h) : dom (reveal t (answer τ t) :: h) = dom h := by
  have hin : (reveal t (answer τ t)).1 ∈ dom h := by
    cases t with
    | inl x =>
      simp only [Known] at ht
      simpa [reveal, dom] using ht
    | inr y =>
      simp only [Known, List.mem_map] at ht
      obtain ⟨p, hp, rfl⟩ := ht
      simp only [reveal, answer, dom, List.mem_toFinset, List.mem_map]
      exact ⟨p, hp, ((Equiv.symm_apply_eq τ).mpr (hτ p hp).symm).symm⟩
  simp only [dom, List.map_cons, List.toFinset_cons]
  exact insert_eq_of_mem hin

/-- Revealing a fresh query's pair, consistently, adds one input. -/
theorem card_dom_reveal_of_fresh {h : List (S × S)} {t : PermQuery S} (ht : ¬ Known h t) {u : S}
    {τ : Perm S} (hτ : Agrees τ (reveal t u :: h)) :
    #(dom (reveal t u :: h)) = #(dom h) + 1 := by
  have hout : (reveal t u).1 ∉ dom h := by
    cases t with
    | inl x =>
      simp only [Known] at ht
      simpa [reveal, dom] using ht
    | inr y =>
      simp only [reveal, dom, List.mem_toFinset, List.mem_map, not_exists, not_and]
      intro p hp hpu
      have h1 := (agrees_cons.mp hτ).1
      have h2 := (agrees_cons.mp hτ).2 p hp
      simp only [reveal] at h1
      exact ht (List.mem_map.mpr ⟨p, hp, by rw [← h2, hpu, h1]⟩)
  simp only [dom, List.map_cons, List.toFinset_cons] at hout ⊢
  exact card_insert_of_notMem hout

variable [Fintype S]

/-- The permutations that agree with consistent pairs `h`: `(|S| − #dom h)!` of them. -/
theorem card_agrees {τ : Perm S} {h : List (S × S)} (hτ : Agrees τ h) :
    #{σ : Perm S | Agrees σ h} = (Fintype.card S - #(dom h)).factorial := by
  have hinj : Set.InjOn (lookup h) (dom h) := by
    intro a ha b hb hab
    rw [← (agrees_iff_eqOn hτ τ).mp hτ a ha, ← (agrees_iff_eqOn hτ τ).mp hτ b hb] at hab
    exact τ.injective hab
  rw [← Equiv.Perm.card_eqOn hinj]
  congr 1
  ext σ
  simp [agrees_iff_eqOn hτ σ]

/-- A fresh query's answer is each value on at most a `1/(|S| − #dom h)` share of the
permutations that agree with `h`. -/
theorem card_agrees_reveal_le {h : List (S × S)} {t : PermQuery S} (ht : ¬ Known h t) (u : S) :
    (#{σ : Perm S | Agrees σ (reveal t u :: h)} : ℚ) * (Fintype.card S - #(dom h) : ℕ) ≤
      #{σ : Perm S | Agrees σ h} := by
  by_cases hc : ∃ τ : Perm S, Agrees τ (reveal t u :: h)
  · obtain ⟨τ, hτ⟩ := hc
    have hlt : #(dom h) + 1 ≤ Fintype.card S := by
      rw [← card_dom_reveal_of_fresh ht hτ]; exact card_le_univ _
    rw [card_agrees hτ, card_agrees (agrees_cons.mp hτ).2, card_dom_reveal_of_fresh ht hτ]
    have hk : Fintype.card S - #(dom h) = (Fintype.card S - (#(dom h) + 1)) + 1 := by omega
    rw [hk, Nat.factorial_succ]
    push_cast
    exact le_of_eq (by ring)
  · simp only [not_exists] at hc
    have : #{σ : Perm S | Agrees σ (reveal t u :: h)} = 0 := by
      rw [card_eq_zero, filter_eq_empty_iff]
      exact fun σ _ => hc σ
    rw [this, Nat.cast_zero, zero_mul]
    exact Nat.cast_nonneg _

/-- Pairs that some permutation agrees with leave an input for a fresh query: they have fewer
than `|S|` inputs. -/
theorem card_dom_lt_of_fresh {h : List (S × S)} {t : PermQuery S} (ht : ¬ Known h t) {τ : Perm S}
    (hτ : Agrees τ h) : #(dom h) < Fintype.card S := by
  cases t with
  | inl x =>
    refine card_lt_univ_of_notMem (x := x) ?_
    simpa [Known, dom] using ht
  | inr y =>
    refine card_lt_univ_of_notMem (x := τ.symm y) ?_
    simp only [dom, List.mem_toFinset, List.mem_map, not_exists, not_and]
    intro p hp hpy
    apply ht
    refine List.mem_map.mpr ⟨p, hp, ?_⟩
    rw [← hτ p hp, hpy, Equiv.apply_symm_apply]

/-! ## The escape bound -/

/-- The escape bound's sum: the `j`-th fresh query, with `k + j` inputs known, escapes on at most a
`g (k + j) / (|S| − k − j)` share. -/
noncomputable def permEscapeSum (g : ℕ → ℕ) (M k Q : ℕ) : ℚ :=
  ∑ j ∈ range Q, (g (k + j) : ℚ) / (M - k - j : ℕ)

omit [DecidableEq S] [Fintype S] in
theorem permEscapeSum_nonneg (g : ℕ → ℕ) (M k Q : ℕ) : 0 ≤ permEscapeSum g M k Q :=
  sum_nonneg fun _ _ => div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)

omit [DecidableEq S] [Fintype S] in
theorem permEscapeSum_succ (g : ℕ → ℕ) (M k Q : ℕ) :
    permEscapeSum g M k (Q + 1) =
      (g k : ℚ) / (M - k : ℕ) + permEscapeSum g M (k + 1) Q := by
  simp only [permEscapeSum]
  rw [sum_range_succ', add_comm]
  congr 1
  refine sum_congr rfl fun j _ => ?_
  rw [show k + (j + 1) = k + 1 + j by omega, show M - k - (j + 1) = M - (k + 1) - j by omega]

omit [DecidableEq S] [Fintype S] in
theorem permEscapeSum_le_succ (g : ℕ → ℕ) (M k Q : ℕ) :
    permEscapeSum g M k Q ≤ permEscapeSum g M k (Q + 1) := by
  simp only [permEscapeSum, sum_range_succ]
  exact le_add_of_nonneg_right (div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _))

/-- The escape bound from known pairs `h`: among the permutations that agree with `h`, a
computation of at most `Q` queries escapes on at most a `permEscapeSum g |S| #(dom h) Q` share. -/
theorem card_permEscapes_le_of_agrees (esc : List (S × S) → PermQuery S → Finset S) (g : ℕ → ℕ)
    (hg : ∀ h t, ¬ Known h t → #(esc h t) ≤ g #(dom h)) {A : OracleComp (PermQuery S) S α}
    {Q : ℕ} (hA : A.QueryBound Q) (h : List (S × S)) :
    (#{σ : Perm S | Agrees σ h ∧ PermEscapes esc A h σ} : ℚ) ≤
      permEscapeSum g (Fintype.card S) #(dom h) Q * #{σ : Perm S | Agrees σ h} := by
  induction hA generalizing h with
  | pure a Q =>
    have : #{σ : Perm S | Agrees σ h ∧ PermEscapes esc (.pure a) h σ} = 0 := by
      simp [PermEscapes]
    rw [this, Nat.cast_zero]
    exact mul_nonneg (permEscapeSum_nonneg _ _ _ _) (Nat.cast_nonneg _)
  | @query t k Q _ ih =>
    by_cases hc : ∃ τ : Perm S, Agrees τ h
    swap
    · simp only [not_exists] at hc
      have : #{σ : Perm S | Agrees σ h ∧ PermEscapes esc (.query t k) h σ} = 0 := by
        rw [card_eq_zero, filter_eq_empty_iff]
        exact fun σ _ hσ => hc σ hσ.1
      rw [this, Nat.cast_zero]
      exact mul_nonneg (permEscapeSum_nonneg _ _ _ _) (Nat.cast_nonneg _)
    obtain ⟨τ, hτ⟩ := hc
    by_cases ht : Known h t
    · -- The pairs answer the query: it is no fresh chance, and it reveals no new input.
      set a := answer τ t
      have hset : univ.filter (fun σ : Perm S => Agrees σ h ∧ PermEscapes esc (.query t k) h σ) =
          univ.filter (fun σ : Perm S =>
            Agrees σ (reveal t a :: h) ∧ PermEscapes esc (k a) (reveal t a :: h) σ) := by
        ext σ
        simp only [mem_filter, mem_univ, true_and]
        simp only [PermEscapes, agrees_reveal_cons]
        constructor
        · rintro ⟨hσ, hesc | hesc⟩
          · exact absurd ht hesc.1
          · have hσa : answer σ t = a := answer_eq_of_known ht hσ hτ
            rw [hσa] at hesc
            exact ⟨⟨hσ, hσa⟩, hesc⟩
        · rintro ⟨⟨hσ, hσa⟩, hesc⟩
          exact ⟨hσ, Or.inr (by rw [hσa]; exact hesc)⟩
      have hagree : univ.filter (fun σ : Perm S => Agrees σ (reveal t a :: h)) =
          univ.filter (fun σ : Perm S => Agrees σ h) := by
        ext σ
        simp only [mem_filter, mem_univ, true_and, agrees_reveal_cons]
        exact ⟨fun hσ => hσ.1, fun hσ => ⟨hσ, answer_eq_of_known ht hσ hτ⟩⟩
      rw [hset]
      calc _ ≤ permEscapeSum g (Fintype.card S) #(dom (reveal t a :: h)) Q *
              #{σ : Perm S | Agrees σ (reveal t a :: h)} := ih a _
        _ = permEscapeSum g (Fintype.card S) #(dom h) Q * #{σ : Perm S | Agrees σ h} := by
          rw [dom_reveal_of_known ht hτ, hagree]
        _ ≤ _ := mul_le_mul_of_nonneg_right (permEscapeSum_le_succ _ _ _ _) (Nat.cast_nonneg _)
    · -- A fresh query: split the permutations by its answer.
      set M := Fintype.card S
      set k₀ := #(dom h)
      have hpos : 0 < M - k₀ := Nat.sub_pos_of_lt (card_dom_lt_of_fresh ht hτ)
      have hsplit : (#{σ : Perm S | Agrees σ h ∧ PermEscapes esc (.query t k) h σ} : ℚ) =
          ∑ u, (#{σ : Perm S | Agrees σ (reveal t u :: h) ∧
            (u ∈ esc h t ∨ PermEscapes esc (k u) (reveal t u :: h) σ)} : ℚ) := by
        rw [card_eq_sum_card_fiberwise (f := fun σ : Perm S => answer σ t) (t := univ)
          (fun _ _ => mem_coe.mpr (mem_univ _))]
        push_cast
        refine sum_congr rfl fun u _ => congrArg (fun s : Finset (Perm S) => (#s : ℚ)) ?_
        ext σ
        simp only [mem_filter, mem_univ, true_and]
        simp only [PermEscapes, agrees_reveal_cons]
        constructor
        · rintro ⟨⟨hσ, hesc⟩, rfl⟩
          exact ⟨⟨hσ, rfl⟩, hesc.imp (fun h => h.2) id⟩
        · rintro ⟨⟨hσ, rfl⟩, hesc⟩
          exact ⟨⟨hσ, hesc.imp (fun h => ⟨ht, h⟩) id⟩, rfl⟩
      have hsum : ∑ u, (#{σ : Perm S | Agrees σ (reveal t u :: h)} : ℚ) =
          #{σ : Perm S | Agrees σ h} := by
        rw [card_eq_sum_card_fiberwise (s := univ.filter fun σ : Perm S => Agrees σ h)
          (f := fun σ : Perm S => answer σ t) (t := univ)
          (fun _ _ => mem_coe.mpr (mem_univ _))]
        push_cast
        refine sum_congr rfl fun u _ => congrArg (fun s : Finset (Perm S) => (#s : ℚ)) ?_
        ext σ
        simp [agrees_reveal_cons]
      -- Each consistent answer's continuation escapes on at most the share the induction gives.
      have hcont : ∀ u, (#{σ : Perm S | Agrees σ (reveal t u :: h) ∧
          PermEscapes esc (k u) (reveal t u :: h) σ} : ℚ) ≤
            permEscapeSum g M (k₀ + 1) Q * #{σ : Perm S | Agrees σ (reveal t u :: h)} := by
        intro u
        by_cases hc : ∃ τ' : Perm S, Agrees τ' (reveal t u :: h)
        · obtain ⟨τ', hτ'⟩ := hc
          have := ih u (reveal t u :: h)
          rwa [card_dom_reveal_of_fresh ht hτ'] at this
        · simp only [not_exists] at hc
          have : #{σ : Perm S | Agrees σ (reveal t u :: h) ∧
              PermEscapes esc (k u) (reveal t u :: h) σ} = 0 := by
            rw [card_eq_zero, filter_eq_empty_iff]
            exact fun σ _ hσ => hc σ hσ.1
          rw [this, Nat.cast_zero]
          exact mul_nonneg (permEscapeSum_nonneg _ _ _ _) (Nat.cast_nonneg _)
      have hone : ∀ u, (#{σ : Perm S | Agrees σ (reveal t u :: h)} : ℚ) ≤
          #{σ : Perm S | Agrees σ h} / (M - k₀ : ℕ) := by
        intro u
        rw [le_div_iff₀ (by exact_mod_cast hpos)]
        exact card_agrees_reveal_le ht u
      have hle : ∀ u, #{σ : Perm S | Agrees σ (reveal t u :: h) ∧
          (u ∈ esc h t ∨ PermEscapes esc (k u) (reveal t u :: h) σ)} ≤
            (if u ∈ esc h t then #{σ : Perm S | Agrees σ (reveal t u :: h)} else 0) +
              #{σ : Perm S | Agrees σ (reveal t u :: h) ∧
                PermEscapes esc (k u) (reveal t u :: h) σ} := by
        intro u
        by_cases hu : u ∈ esc h t
        · simp only [hu, true_or, and_true, ↓reduceIte]
          exact Nat.le_add_right _ _
        · simp [hu]
      rw [hsplit, permEscapeSum_succ, add_mul]
      calc _ ≤ ∑ u, ((if u ∈ esc h t then
                (#{σ : Perm S | Agrees σ (reveal t u :: h)} : ℚ) else 0) +
              #{σ : Perm S | Agrees σ (reveal t u :: h) ∧
                PermEscapes esc (k u) (reveal t u :: h) σ}) := by
            refine sum_le_sum fun u _ => ?_
            have := hle u
            split_ifs at this ⊢ <;> exact_mod_cast this
        _ ≤ ∑ u ∈ esc h t, (#{σ : Perm S | Agrees σ h} : ℚ) / (M - k₀ : ℕ) +
              ∑ u, permEscapeSum g M (k₀ + 1) Q *
                (#{σ : Perm S | Agrees σ (reveal t u :: h)} : ℚ) := by
            rw [sum_add_distrib, sum_ite_mem, univ_inter]
            exact add_le_add (sum_le_sum fun u _ => hone u) (sum_le_sum fun u _ => hcont u)
        _ = #(esc h t) * ((#{σ : Perm S | Agrees σ h} : ℚ) / (M - k₀ : ℕ)) +
              permEscapeSum g M (k₀ + 1) Q * #{σ : Perm S | Agrees σ h} := by
            rw [sum_const, nsmul_eq_mul, ← mul_sum, hsum]
        _ ≤ _ := by
            refine add_le_add ?_ le_rfl
            calc (#(esc h t) : ℚ) * ((#{σ : Perm S | Agrees σ h} : ℚ) / (M - k₀ : ℕ))
                ≤ (g k₀ : ℚ) * ((#{σ : Perm S | Agrees σ h} : ℚ) / (M - k₀ : ℕ)) :=
                  mul_le_mul_of_nonneg_right (by exact_mod_cast hg h t ht)
                    (div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _))
              _ = _ := by ring

/-- **The escape bound for a uniform permutation.** If a fresh query's escape set has at most
`g k` elements when the pairs have `k` inputs, a computation of at most `Q` queries escapes on at
most a `∑_{j<Q} g j / (|S| − j)` share of the `|S|!` permutations. -/
theorem card_permEscapes_le (esc : List (S × S) → PermQuery S → Finset S) (g : ℕ → ℕ)
    (hg : ∀ h t, ¬ Known h t → #(esc h t) ≤ g #(dom h)) {A : OracleComp (PermQuery S) S α}
    {Q : ℕ} (hA : A.QueryBound Q) :
    (#{σ : Perm S | PermEscapes esc A [] σ} : ℚ) ≤
      permEscapeSum g (Fintype.card S) 0 Q * (Fintype.card S).factorial := by
  have := card_permEscapes_le_of_agrees esc g hg hA []
  simpa [Agrees, dom, Fintype.card_perm] using this

end ProtogaLattice.RoK
