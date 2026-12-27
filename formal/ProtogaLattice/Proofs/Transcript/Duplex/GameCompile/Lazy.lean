import ProtogaLattice.Proofs.Security.Oracle.Trace
import Mathlib.Algebra.Order.BigOperators.Expect
import Mathlib.Analysis.Normed.Field.Basic

/-!
# A uniform permutation against independent uniform answers

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

Chiesa and Orrù (ePrint 2025/536, Section 5.4, Lemma 5.1) replace the permutation by a lazily
sampled one. Here a potential takes the place of the lazy experiment: a real `Φ n x` of the
queries left and a simulator's state, which is at least one where the computation wins, and
whose average over a fresh uniform answer is at most its value before the query. Every
transcript of fresh answers is `1/∏ (|S| − k)` of the permutations, and `1/|S|` per answer among
independent uniform answers, so the share of the permutations on which the computation wins
without an escape is at most `slackFrom` times the potential at the start.

* `slackFrom M k n`: the product of `M/(M − k − j)` over `j < n`.
* `card_win_le_potential`: the bound, among the permutations that agree with known pairs.
-/

namespace ProtogaLattice.RoK

open Finset Equiv PermQuery
open scoped BigOperators

/-- The cost of answering `n` fresh queries of a permutation of `M` states, `k` of them known, with
independent uniform states. -/
noncomputable def slackFrom (M k n : ℕ) : ℝ :=
  ∏ j ∈ range n, (M : ℝ) / ((M - k - j : ℕ) : ℝ)

theorem slackFrom_nonneg (M k n : ℕ) : 0 ≤ slackFrom M k n :=
  prod_nonneg fun _ _ => div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)

theorem slackFrom_succ (M k n : ℕ) :
    slackFrom M k (n + 1) = (M : ℝ) / ((M - k : ℕ) : ℝ) * slackFrom M (k + 1) n := by
  simp only [slackFrom]
  rw [prod_range_succ', mul_comm, Nat.sub_zero]
  refine congrArg _ (prod_congr rfl fun j _ => ?_)
  rw [show M - k - (j + 1) = M - (k + 1) - j by omega]

theorem one_le_slackFrom : ∀ (n k M : ℕ), k + n ≤ M → 1 ≤ slackFrom M k n
  | 0, _, _, _ => by simp [slackFrom]
  | n + 1, k, M, room => by
    rw [slackFrom_succ]
    have pos : (0 : ℝ) < ((M - k : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < M - k)
    have first : (1 : ℝ) ≤ (M : ℝ) / ((M - k : ℕ) : ℝ) := by
      rw [one_le_div pos]
      exact_mod_cast Nat.sub_le M k
    exact one_le_mul_of_one_le_of_one_le first (one_le_slackFrom n (k + 1) M (by omega))

theorem slackFrom_le_succ (M k n : ℕ) (room : k + n + 1 ≤ M) :
    slackFrom M k n ≤ slackFrom M k (n + 1) := by
  simp only [slackFrom]
  rw [prod_range_succ]
  refine le_mul_of_one_le_right (slackFrom_nonneg M k n) ?_
  have pos : (0 : ℝ) < ((M - k - n : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < M - k - n)
  rw [one_le_div pos]
  exact_mod_cast (by omega : M - k - n ≤ M)

variable {S β X : Type*} [Fintype S] [DecidableEq S]

open Classical in
/-- **A potential bounds the winning share.** Let `Φ n x` be nonnegative and nondecreasing in `n`,
let `Inv` relate the known pairs to the state `x`, kept when a known pair is revealed again, and
let every fresh query have a new state for each answer outside its escape set that keeps `Inv`
and whose potential, averaged over a uniform answer, is at most the potential before. If the
potential is at least one wherever the computation wins, then among the permutations that agree
with the pairs `h`, a computation of at most `n` queries wins without an escape on at most a
`slackFrom |S| #(dom h) n · Φ n x` share. -/
theorem card_win_le_potential (esc : List (S × S) → PermQuery S → Finset S)
    (Inv : List (S × S) → X → Prop) (Φ : ℕ → X → ℝ)
    (win : β → List (S × S) → Perm S → Prop)
    (nonneg : ∀ n x, 0 ≤ Φ n x) (mono : ∀ n x, Φ n x ≤ Φ (n + 1) x)
    (again : ∀ h x p, Inv h x → p ∈ h → Inv (p :: h) x)
    (fresh : ∀ h x t n, Inv h x → ¬ Known h t → (∃ σ : Perm S, Agrees σ h) →
      ∃ upd : S → X,
        (∀ u, u ∉ esc h t → (∃ σ : Perm S, Agrees σ (reveal t u :: h)) →
          Inv (reveal t u :: h) (upd u)) ∧
        𝔼 u, (if u ∈ esc h t then 0 else Φ n (upd u)) ≤ Φ (n + 1) x)
    (leaf : ∀ h x n b σ, Inv h x → Agrees σ h → win b h σ → 1 ≤ Φ n x)
    {B : OracleComp (PermQuery S) S β} {n : ℕ} (hB : B.QueryBound n) (h : List (S × S)) (x : X)
    (inv : Inv h x) (room : #(dom h) + n ≤ Fintype.card S) :
    (#{σ : Perm S | Agrees σ h ∧ ¬ PermEscapes esc B h σ ∧
        win (B.run (answer σ)) (known h (B.trace (answer σ))) σ} : ℝ) ≤
      slackFrom (Fintype.card S) #(dom h) n * Φ n x * #{σ : Perm S | Agrees σ h} := by
  induction hB generalizing h x with
  | pure a n =>
    by_cases hw : ∃ σ : Perm S, Agrees σ h ∧ win a h σ
    · obtain ⟨σ, hσ, hwin⟩ := hw
      have one := leaf h x n a σ inv hσ hwin
      have slack := one_le_slackFrom n #(dom h) (Fintype.card S) room
      have sub : #{σ : Perm S | Agrees σ h ∧ ¬ PermEscapes esc (.pure a) h σ ∧
          win ((OracleComp.pure a : OracleComp (PermQuery S) S β).run (answer σ))
            (known h ((OracleComp.pure a : OracleComp (PermQuery S) S β).trace (answer σ))) σ} ≤
          #{σ : Perm S | Agrees σ h} :=
        card_le_card fun σ hσ => by
          simp only [mem_filter, mem_univ, true_and] at hσ ⊢
          exact hσ.1
      calc _ ≤ ((#{σ : Perm S | Agrees σ h} : ℕ) : ℝ) := by exact_mod_cast sub
        _ = 1 * 1 * #{σ : Perm S | Agrees σ h} := by ring
        _ ≤ _ := by gcongr
    · have empty : #{σ : Perm S | Agrees σ h ∧ ¬ PermEscapes esc (.pure a) h σ ∧
          win ((OracleComp.pure a : OracleComp (PermQuery S) S β).run (answer σ))
            (known h ((OracleComp.pure a : OracleComp (PermQuery S) S β).trace (answer σ))) σ} =
          0 := by
        rw [card_eq_zero, filter_eq_empty_iff]
        exact fun σ _ hσ => hw ⟨σ, hσ.1, hσ.2.2⟩
      rw [empty, Nat.cast_zero]
      exact mul_nonneg (mul_nonneg (slackFrom_nonneg _ _ _) (nonneg _ _)) (Nat.cast_nonneg _)
  | @query t k n _ ih =>
    by_cases hc : ∃ τ : Perm S, Agrees τ h
    swap
    · have empty : #{σ : Perm S | Agrees σ h ∧ ¬ PermEscapes esc (.query t k) h σ ∧
          win ((OracleComp.query t k).run (answer σ))
            (known h ((OracleComp.query t k).trace (answer σ))) σ} = 0 := by
        rw [card_eq_zero, filter_eq_empty_iff]
        exact fun σ _ hσ => hc ⟨σ, hσ.1⟩
      rw [empty, Nat.cast_zero]
      exact mul_nonneg (mul_nonneg (slackFrom_nonneg _ _ _) (nonneg _ _)) (Nat.cast_nonneg _)
    obtain ⟨τ, hτ⟩ := hc
    by_cases ht : Known h t
    · set a := answer τ t
      have hset : (univ.filter fun σ : Perm S => Agrees σ h ∧
          ¬ PermEscapes esc (.query t k) h σ ∧ win ((OracleComp.query t k).run (answer σ))
            (known h ((OracleComp.query t k).trace (answer σ))) σ) =
          univ.filter fun σ : Perm S => Agrees σ (reveal t a :: h) ∧
            ¬ PermEscapes esc (k a) (reveal t a :: h) σ ∧
            win ((k a).run (answer σ)) (known (reveal t a :: h) ((k a).trace (answer σ))) σ := by
        ext σ
        simp only [mem_filter, mem_univ, true_and, PermEscapes, agrees_reveal_cons,
          OracleComp.run, OracleComp.trace, known, List.foldl_cons, not_or]
        constructor
        · rintro ⟨hσ, ⟨-, hesc⟩, hwin⟩
          have hσa : answer σ t = a := answer_eq_of_known ht hσ hτ
          rw [hσa] at hesc hwin
          exact ⟨⟨hσ, hσa⟩, hesc, hwin⟩
        · rintro ⟨⟨hσ, hσa⟩, hesc, hwin⟩
          rw [← hσa] at hesc hwin
          exact ⟨hσ, ⟨fun hfresh => absurd ht hfresh.1, hesc⟩, hwin⟩
      have hagree : (univ.filter fun σ : Perm S => Agrees σ (reveal t a :: h)) =
          univ.filter fun σ : Perm S => Agrees σ h := by
        ext σ
        simp only [mem_filter, mem_univ, true_and, agrees_reveal_cons]
        exact ⟨fun hσ => hσ.1, fun hσ => ⟨hσ, answer_eq_of_known ht hσ hτ⟩⟩
      have step := ih a (reveal t a :: h) x (again h x _ inv (reveal_mem_of_known hτ ht))
        (by rw [dom_reveal_of_known ht hτ]; omega)
      rw [dom_reveal_of_known ht hτ, hagree] at step
      rw [hset]
      refine step.trans ?_
      have count : (0 : ℝ) ≤ #{σ : Perm S | Agrees σ h} := Nat.cast_nonneg _
      have s₁ := slackFrom_le_succ (Fintype.card S) #(dom h) n (by omega)
      have s₂ := mono n x
      have s₃ := slackFrom_nonneg (Fintype.card S) #(dom h) n
      have s₄ := nonneg n x
      have s₅ := slackFrom_nonneg (Fintype.card S) #(dom h) (n + 1)
      gcongr
    · set M := Fintype.card S
      set k₀ := #(dom h)
      have hlt : k₀ < M := card_dom_lt_of_fresh ht hτ
      have hpos : (0 : ℝ) < ((M - k₀ : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < M - k₀)
      obtain ⟨upd, keeps, average⟩ := fresh h x t n inv ht ⟨τ, hτ⟩
      have hsplit : (#{σ : Perm S | Agrees σ h ∧ ¬ PermEscapes esc (.query t k) h σ ∧
          win ((OracleComp.query t k).run (answer σ))
            (known h ((OracleComp.query t k).trace (answer σ))) σ} : ℝ) =
          ∑ u, (#{σ : Perm S | Agrees σ (reveal t u :: h) ∧ u ∉ esc h t ∧
            ¬ PermEscapes esc (k u) (reveal t u :: h) σ ∧
            win ((k u).run (answer σ)) (known (reveal t u :: h) ((k u).trace (answer σ))) σ} :
              ℝ) := by
        rw [card_eq_sum_card_fiberwise (f := fun σ : Perm S => answer σ t) (t := univ)
          (fun _ _ => mem_coe.mpr (mem_univ _))]
        push_cast
        refine sum_congr rfl fun u _ => congrArg (fun s : Finset (Perm S) => (#s : ℝ)) ?_
        ext σ
        simp only [mem_filter, mem_univ, true_and, PermEscapes, agrees_reveal_cons,
          OracleComp.run, OracleComp.trace, known, List.foldl_cons, not_or, not_and]
        constructor
        · rintro ⟨⟨hσ, ⟨hesc, hrest⟩, hwin⟩, rfl⟩
          exact ⟨⟨hσ, rfl⟩, hesc ht, hrest, hwin⟩
        · rintro ⟨⟨hσ, rfl⟩, hesc, hrest, hwin⟩
          exact ⟨⟨hσ, ⟨fun _ => hesc, hrest⟩, hwin⟩, rfl⟩
      have hone : ∀ u, (#{σ : Perm S | Agrees σ (reveal t u :: h)} : ℝ) ≤
          #{σ : Perm S | Agrees σ h} / ((M - k₀ : ℕ) : ℝ) := by
        intro u
        rw [le_div_iff₀ hpos]
        exact_mod_cast card_agrees_reveal_le ht u
      have hterm : ∀ u, (#{σ : Perm S | Agrees σ (reveal t u :: h) ∧ u ∉ esc h t ∧
          ¬ PermEscapes esc (k u) (reveal t u :: h) σ ∧
          win ((k u).run (answer σ)) (known (reveal t u :: h) ((k u).trace (answer σ))) σ} :
            ℝ) ≤
          slackFrom M (k₀ + 1) n * (if u ∈ esc h t then 0 else Φ n (upd u)) *
            (#{σ : Perm S | Agrees σ h} / ((M - k₀ : ℕ) : ℝ)) := by
        intro u
        by_cases hu : u ∈ esc h t
        · have empty : #{σ : Perm S | Agrees σ (reveal t u :: h) ∧ u ∉ esc h t ∧
              ¬ PermEscapes esc (k u) (reveal t u :: h) σ ∧
              win ((k u).run (answer σ)) (known (reveal t u :: h) ((k u).trace (answer σ)))
                σ} = 0 := by
            rw [card_eq_zero, filter_eq_empty_iff]
            exact fun σ _ hσ => hσ.2.1 hu
          rw [empty, ite_eq_left hu]
          simp
        · rw [ite_eq_right hu]
          by_cases hc : ∃ τ' : Perm S, Agrees τ' (reveal t u :: h)
          · obtain ⟨τ', hτ'⟩ := hc
            have step := ih u (reveal t u :: h) (upd u) (keeps u hu ⟨τ', hτ'⟩)
              (by rw [card_dom_reveal_of_fresh ht hτ']; omega)
            rw [card_dom_reveal_of_fresh ht hτ'] at step
            have sub : #{σ : Perm S | Agrees σ (reveal t u :: h) ∧ u ∉ esc h t ∧
                ¬ PermEscapes esc (k u) (reveal t u :: h) σ ∧
                win ((k u).run (answer σ)) (known (reveal t u :: h) ((k u).trace (answer σ)))
                  σ} ≤
                #{σ : Perm S | Agrees σ (reveal t u :: h) ∧
                  ¬ PermEscapes esc (k u) (reveal t u :: h) σ ∧
                  win ((k u).run (answer σ))
                    (known (reveal t u :: h) ((k u).trace (answer σ))) σ} :=
              card_le_card fun σ hσ => by
                simp only [mem_filter, mem_univ, true_and] at hσ ⊢
                exact ⟨hσ.1, hσ.2.2⟩
            refine (Nat.cast_le.mpr sub).trans (step.trans ?_)
            exact mul_le_mul_of_nonneg_left (hone u)
              (mul_nonneg (slackFrom_nonneg _ _ _) (nonneg _ _))
          · have empty : #{σ : Perm S | Agrees σ (reveal t u :: h) ∧ u ∉ esc h t ∧
                ¬ PermEscapes esc (k u) (reveal t u :: h) σ ∧
                win ((k u).run (answer σ)) (known (reveal t u :: h) ((k u).trace (answer σ)))
                  σ} = 0 := by
              rw [card_eq_zero, filter_eq_empty_iff]
              exact fun σ _ hσ => hc ⟨σ, hσ.1⟩
            rw [empty, Nat.cast_zero]
            exact mul_nonneg (mul_nonneg (slackFrom_nonneg _ _ _) (nonneg _ _))
              (div_nonneg (Nat.cast_nonneg _) hpos.le)
      have hM : (0 : ℝ) < (M : ℝ) := by exact_mod_cast (by omega : 0 < M)
      have hexp : ∑ u, (if u ∈ esc h t then 0 else Φ n (upd u)) =
          (M : ℝ) * 𝔼 u, (if u ∈ esc h t then 0 else Φ n (upd u)) := by
        rw [Finset.expect_eq_sum_div_card, card_univ, show ((Fintype.card S : ℕ) : ℝ) = (M : ℝ) from rfl]
        field_simp
      rw [hsplit, slackFrom_succ]
      calc _ ≤ ∑ u, slackFrom M (k₀ + 1) n * (if u ∈ esc h t then 0 else Φ n (upd u)) *
              (#{σ : Perm S | Agrees σ h} / ((M - k₀ : ℕ) : ℝ)) := sum_le_sum fun u _ => hterm u
        _ = (M : ℝ) / ((M - k₀ : ℕ) : ℝ) * slackFrom M (k₀ + 1) n *
              (𝔼 u, (if u ∈ esc h t then 0 else Φ n (upd u))) * #{σ : Perm S | Agrees σ h} := by
            rw [← sum_mul, ← mul_sum, hexp]
            field_simp
        _ ≤ _ := by
            have s₁ : (0 : ℝ) ≤ (M : ℝ) / ((M - k₀ : ℕ) : ℝ) * slackFrom M (k₀ + 1) n :=
              mul_nonneg (div_nonneg hM.le hpos.le) (slackFrom_nonneg _ _ _)
            have count : (0 : ℝ) ≤ #{σ : Perm S | Agrees σ h} := Nat.cast_nonneg _
            gcongr

end ProtogaLattice.RoK
