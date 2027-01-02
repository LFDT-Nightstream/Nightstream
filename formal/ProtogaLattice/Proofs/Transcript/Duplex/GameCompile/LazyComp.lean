import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Lazy

/-!
# A potential that reads the rest of the computation

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`card_win_le_potential` (`Proofs.Transcript.Duplex.GameCompile.Lazy`) takes a potential of the
queries left and a state. A supremum over provers is such a potential. The value of one prover
that is built from the computation is not: it depends on what the computation does next. Here
the potential reads the computation that is left.

* `card_win_le_compPotential`: the bound of `card_win_le_potential` for a potential `Φ B x` of
  the computation left and a state. At a known query the state may change. At a fresh query the
  average counts nothing at an answer in the escape set or at an answer that no permutation
  with the pairs gives.
-/

namespace ProtogaLattice.RoK

open Finset Equiv PermQuery
open scoped BigOperators

variable {S β : Type} {X : Type*} [Fintype S] [DecidableEq S]

open Classical in
/-- **A potential of the computation left bounds the winning share.** Let `Φ B x` be
nonnegative, let `Inv` relate the known pairs to the state, let a known query have a state that
keeps `Inv` and does not raise the potential of the computation after its answer, and let every
fresh query have a new state for each answer that keeps `Inv` outside the escape set, with the
potential after the answer, averaged over a uniform answer and counted as zero at an answer in
the escape set or at one that no permutation with the pairs gives, at most the potential before.
If the potential is at least one wherever the computation wins, then among the permutations that
agree with the pairs `h`, a computation of at most `n` queries wins without an escape on at most
a `slackFrom |S| #(dom h) n · Φ B x` share. -/
theorem card_win_le_compPotential (esc : List (S × S) → PermQuery S → Finset S)
    (Inv : List (S × S) → X → Prop) (Φ : OracleComp (PermQuery S) S β → X → ℝ)
    (win : β → List (S × S) → Perm S → Prop)
    (nonneg : ∀ B x, 0 ≤ Φ B x)
    (again : ∀ h x t (k : S → OracleComp (PermQuery S) S β) (σ : Perm S), Inv h x → Known h t →
      Agrees σ h → ∃ x', Inv (reveal t (answer σ t) :: h) x' ∧
        Φ (k (answer σ t)) x' ≤ Φ (.query t k) x)
    (fresh : ∀ h x t (k : S → OracleComp (PermQuery S) S β), Inv h x → ¬ Known h t →
      (∃ σ : Perm S, Agrees σ h) →
      ∃ upd : S → X,
        (∀ u, u ∉ esc h t → (∃ σ : Perm S, Agrees σ (reveal t u :: h)) →
          Inv (reveal t u :: h) (upd u)) ∧
        𝔼 u, (if u ∈ esc h t ∨ ¬ ∃ σ : Perm S, Agrees σ (reveal t u :: h) then 0
          else Φ (k u) (upd u)) ≤ Φ (.query t k) x)
    (leaf : ∀ h x b σ, Inv h x → Agrees σ h → win b h σ → 1 ≤ Φ (.pure b) x)
    {B : OracleComp (PermQuery S) S β} {n : ℕ} (hB : B.QueryBound n) (h : List (S × S)) (x : X)
    (inv : Inv h x) (room : #(dom h) + n ≤ Fintype.card S) :
    (#{σ : Perm S | Agrees σ h ∧ ¬ PermEscapes esc B h σ ∧
        win (B.run (answer σ)) (known h (B.trace (answer σ))) σ} : ℝ) ≤
      slackFrom (Fintype.card S) #(dom h) n * Φ B x * #{σ : Perm S | Agrees σ h} := by
  induction hB generalizing h x with
  | pure a n =>
    by_cases hw : ∃ σ : Perm S, Agrees σ h ∧ win a h σ
    · obtain ⟨σ, hσ, hwin⟩ := hw
      have one := leaf h x a σ inv hσ hwin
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
    · obtain ⟨x', inv', le⟩ := again h x t k τ inv ht hτ
      set a := answer τ t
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
      have step := ih a (reveal t a :: h) x' inv'
        (by rw [dom_reveal_of_known ht hτ]; omega)
      rw [dom_reveal_of_known ht hτ, hagree] at step
      rw [hset]
      refine step.trans ?_
      have count : (0 : ℝ) ≤ #{σ : Perm S | Agrees σ h} := Nat.cast_nonneg _
      have s₁ := slackFrom_le_succ (Fintype.card S) #(dom h) n (by omega)
      have s₃ := slackFrom_nonneg (Fintype.card S) #(dom h) n
      have s₄ := nonneg (k a) x'
      have s₅ := slackFrom_nonneg (Fintype.card S) #(dom h) (n + 1)
      gcongr
    · set M := Fintype.card S
      set k₀ := #(dom h)
      have hlt : k₀ < M := card_dom_lt_of_fresh ht hτ
      have hpos : (0 : ℝ) < ((M - k₀ : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < M - k₀)
      obtain ⟨upd, keeps, average⟩ := fresh h x t k inv ht ⟨τ, hτ⟩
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
          slackFrom M (k₀ + 1) n *
            (if u ∈ esc h t ∨ ¬ ∃ σ : Perm S, Agrees σ (reveal t u :: h) then 0
              else Φ (k u) (upd u)) *
            (#{σ : Perm S | Agrees σ h} / ((M - k₀ : ℕ) : ℝ)) := by
        intro u
        by_cases bad : u ∈ esc h t ∨ ¬ ∃ σ : Perm S, Agrees σ (reveal t u :: h)
        · have empty : #{σ : Perm S | Agrees σ (reveal t u :: h) ∧ u ∉ esc h t ∧
              ¬ PermEscapes esc (k u) (reveal t u :: h) σ ∧
              win ((k u).run (answer σ)) (known (reveal t u :: h) ((k u).trace (answer σ)))
                σ} = 0 := by
            rw [card_eq_zero, filter_eq_empty_iff]
            intro σ _ hσ
            rcases bad with hu | hc
            · exact hσ.2.1 hu
            · exact hc ⟨σ, hσ.1⟩
          rw [empty, ite_eq_left bad]
          simp
        · rw [ite_eq_right bad]
          obtain ⟨hu, hc⟩ := not_or.mp bad
          obtain ⟨τ', hτ'⟩ := not_not.mp hc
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
      have hM : (0 : ℝ) < (M : ℝ) := by exact_mod_cast (by omega : 0 < M)
      have hexp : ∑ u, (if u ∈ esc h t ∨ ¬ ∃ σ : Perm S, Agrees σ (reveal t u :: h) then 0
            else Φ (k u) (upd u)) =
          (M : ℝ) * 𝔼 u, (if u ∈ esc h t ∨ ¬ ∃ σ : Perm S, Agrees σ (reveal t u :: h) then 0
            else Φ (k u) (upd u)) := by
        rw [Finset.expect_eq_sum_div_card, card_univ,
          show ((Fintype.card S : ℕ) : ℝ) = (M : ℝ) from rfl]
        field_simp
      rw [hsplit, slackFrom_succ]
      calc _ ≤ ∑ u, slackFrom M (k₀ + 1) n *
              (if u ∈ esc h t ∨ ¬ ∃ σ : Perm S, Agrees σ (reveal t u :: h) then 0
                else Φ (k u) (upd u)) *
              (#{σ : Perm S | Agrees σ h} / ((M - k₀ : ℕ) : ℝ)) := sum_le_sum fun u _ => hterm u
        _ = (M : ℝ) / ((M - k₀ : ℕ) : ℝ) * slackFrom M (k₀ + 1) n *
              (𝔼 u, (if u ∈ esc h t ∨ ¬ ∃ σ : Perm S, Agrees σ (reveal t u :: h) then 0
                else Φ (k u) (upd u))) * #{σ : Perm S | Agrees σ h} := by
            rw [← sum_mul, ← mul_sum, hexp]
            field_simp
        _ ≤ _ := by
            have s₁ : (0 : ℝ) ≤ (M : ℝ) / ((M - k₀ : ℕ) : ℝ) * slackFrom M (k₀ + 1) n :=
              mul_nonneg (div_nonneg hM.le hpos.le) (slackFrom_nonneg _ _ _)
            have count : (0 : ℝ) ≤ #{σ : Perm S | Agrees σ h} := Nat.cast_nonneg _
            gcongr

end ProtogaLattice.RoK
