import ProtogaLattice.Proofs.Compression.Game.Completeness

/-!
# Completeness of a public-coin game with an error

`CanEnsure` (`Proofs.Compression.Game.Completeness`) is perfect completeness: the prover has a
message at each of its moves that reaches the event at every challenge. Here some challenges
may fail the honest prover. `EnsuresOff g P ε` names, at each draw, a set of failing challenges
and a budget for the rest of the path, and asks for the event on every other path. The
densities of the failing sets on a path sum to at most `ε`.

A `Strategy` reads the rest of the game and not the path to it, so the strategies of two
branches are joined by taking, at each move, the one that does better from that move on.

* `prob_nonneg`: a probability is not negative.
* `improve`, `improve_ge`, `improve_root`: a strategy changed at one move to a named message,
  when that message does better. It does at least as well in every game, and at that move at
  least as well as the old strategy after the named message.
* `best`, `best_ge`: one strategy that does at least as well as each of finitely many in every
  game.
* `EnsuresOff`, `EnsuresOff.nonneg`, `EnsuresOff.mono`, `EnsuresOff.weaken`,
  `CanEnsure.ensuresOff`, `EnsuresOff.bind`: the certificate and its first facts.
* `EnsuresOff.exists_strategy`: **completeness with an error.** A certificate with budget `ε`
  gives a strategy with which the game reaches the event with probability at least `1 − ε`.
-/

namespace ProtogaLattice.Compression.Game

open scoped BigOperators

variable {α β : Type}

theorem prob_nonneg (s : Strategy α) (g : Game α) (E : α → Prop) : 0 ≤ prob s g E := by
  induction g with
  | pure a => simp only [prob]; split <;> norm_num
  | draw C bad next ih => exact Finset.expect_nonneg fun c _ => ih c
  | recv M next ih => exact ih _

open Classical in
/-- The strategy `st` changed at the move `(M₀, next₀)`: it sends `m₀` there when `m₀` does
strictly better under `st` than the message of `st`. -/
noncomputable def improve (st : Strategy α) (P : α → Prop) (M₀ : Type) (next₀ : M₀ → Game α)
    (m₀ : M₀) : Strategy α := fun M _ next =>
  if h : ∃ e : M = M₀, (∀ m, next m = next₀ (cast e m)) ∧
      prob st (next (st M next)) P < prob st (next₀ m₀) P
  then cast h.choose.symm m₀ else st M next

/-- The changed strategy does at least as well in every game. -/
theorem improve_ge (st : Strategy α) (P : α → Prop) (M₀ : Type) (next₀ : M₀ → Game α) (m₀ : M₀)
    (g : Game α) : prob st g P ≤ prob (improve st P M₀ next₀ m₀) g P := by
  classical
  induction g with
  | pure a => exact le_refl _
  | draw C bad next ih => exact Finset.expect_le_expect fun c _ => ih c
  | recv M next ih =>
      change prob st (next (st M next)) P ≤
        prob (improve st P M₀ next₀ m₀) (next (improve st P M₀ next₀ m₀ M next)) P
      by_cases h : ∃ e : M = M₀, (∀ m, next m = next₀ (cast e m)) ∧
          prob st (next (st M next)) P < prob st (next₀ m₀) P
      · have sent : improve st P M₀ next₀ m₀ M next = cast h.choose.symm m₀ := dite_eq_left h
        obtain ⟨e, same, better⟩ := h
        subst e
        rw [sent]
        refine le_trans (le_of_lt ?_) (ih m₀)
        rw [same m₀]
        exact better
      · have sent : improve st P M₀ next₀ m₀ M next = st M next := dite_eq_right h
        rw [sent]
        exact ih _

/-- At the changed move the new strategy does at least as well as the old one after `m₀`. -/
theorem improve_root (st : Strategy α) (P : α → Prop) (M₀ : Type) [Nonempty M₀]
    (next₀ : M₀ → Game α) (m₀ : M₀) :
    prob st (next₀ m₀) P ≤ prob (improve st P M₀ next₀ m₀) (.recv M₀ next₀) P := by
  classical
  change _ ≤ prob (improve st P M₀ next₀ m₀) (next₀ (improve st P M₀ next₀ m₀ M₀ next₀)) P
  by_cases h : ∃ e : M₀ = M₀, (∀ m, next₀ m = next₀ (cast e m)) ∧
      prob st (next₀ (st M₀ next₀)) P < prob st (next₀ m₀) P
  · have sent : improve st P M₀ next₀ m₀ M₀ next₀ = cast h.choose.symm m₀ := dite_eq_left h
    rw [sent]
    exact improve_ge st P M₀ next₀ m₀ _
  · have sent : improve st P M₀ next₀ m₀ M₀ next₀ = st M₀ next₀ := dite_eq_right h
    rw [sent]
    refine le_trans (not_lt.mp fun better => h ⟨rfl, fun _ => rfl, better⟩) ?_
    exact improve_ge st P M₀ next₀ m₀ _

open Classical in
/-- One strategy for finitely many: at each move it sends the message of the strategy that does
best from that move on. -/
noncomputable def best {C : Type} [Finite C] [Nonempty C] (sts : C → Strategy α)
    (P : α → Prop) : Strategy α := fun M _ next =>
  sts (Finite.exists_max fun c => prob (sts c) (next (sts c M next)) P).choose M next

/-- It does at least as well as each of them in every game. -/
theorem best_ge {C : Type} [Finite C] [Nonempty C] (sts : C → Strategy α) (P : α → Prop)
    (g : Game α) (c : C) : prob (sts c) g P ≤ prob (best sts P) g P := by
  induction g generalizing c with
  | pure a => exact le_refl _
  | draw D bad next ih => exact Finset.expect_le_expect fun d _ => ih d c
  | recv M next ih =>
      have top := (Finite.exists_max fun c => prob (sts c) (next (sts c M next)) P).choose_spec
      change prob (sts c) (next (sts c M next)) P ≤
        prob (best sts P) (next (best sts P M next)) P
      exact (top c).trans (ih _ _)

/-- **A certificate of completeness with error `ε`.** At an end the event holds. At a draw a
set `fail` of challenges is given up and the rest of the path has the budget `rest`, with the
density of `fail` and `rest` together at most `ε`. At a move of the prover some message keeps
the certificate. -/
def EnsuresOff : Game α → (α → Prop) → ℝ → Prop
  | pure a, P, ε => P a ∧ 0 ≤ ε
  | draw C _ next, P, ε => ∃ (fail : Finset C) (rest : ℝ), 0 ≤ rest ∧
      (fail.card : ℝ) / Fintype.card C + rest ≤ ε ∧ ∀ c, c ∉ fail → EnsuresOff (next c) P rest
  | recv M next, P, ε => ∃ m : M, EnsuresOff (next m) P ε

theorem EnsuresOff.nonneg {g : Game α} {P : α → Prop} {ε : ℝ} (h : g.EnsuresOff P ε) :
    0 ≤ ε := by
  induction g generalizing ε with
  | pure a => exact h.2
  | draw C bad next ih =>
      obtain ⟨fail, rest, restNonneg, bound, -⟩ := h
      have density : 0 ≤ (fail.card : ℝ) / Fintype.card C := by positivity
      linarith
  | recv M next ih =>
      obtain ⟨m, hm⟩ := h
      exact ih m hm

theorem EnsuresOff.mono {g : Game α} {P : α → Prop} {ε δ : ℝ} (h : g.EnsuresOff P ε)
    (le : ε ≤ δ) : g.EnsuresOff P δ := by
  induction g generalizing ε δ with
  | pure a => exact ⟨h.1, h.2.trans le⟩
  | draw C bad next ih =>
      obtain ⟨fail, rest, restNonneg, bound, nexts⟩ := h
      exact ⟨fail, rest, restNonneg, bound.trans le, nexts⟩
  | recv M next ih =>
      obtain ⟨m, hm⟩ := h
      exact ⟨m, ih m hm le⟩

theorem EnsuresOff.weaken {g : Game α} {P Q : α → Prop} {ε : ℝ} (h : g.EnsuresOff P ε)
    (included : ∀ a, P a → Q a) : g.EnsuresOff Q ε := by
  induction g generalizing ε with
  | pure a => exact ⟨included a h.1, h.2⟩
  | draw C bad next ih =>
      obtain ⟨fail, rest, restNonneg, bound, nexts⟩ := h
      exact ⟨fail, rest, restNonneg, bound, fun c out => ih c (nexts c out)⟩
  | recv M next ih =>
      obtain ⟨m, hm⟩ := h
      exact ⟨m, ih m hm⟩

/-- Perfect completeness is a certificate with no failing challenge. -/
theorem CanEnsure.ensuresOff {g : Game α} {P : α → Prop} (h : CanEnsure g P) :
    g.EnsuresOff P 0 := by
  induction g with
  | pure a => exact ⟨h, le_refl _⟩
  | draw C bad next ih =>
      exact ⟨∅, 0, le_refl _, by simp, fun c _ => ih c (h c)⟩
  | recv M next ih =>
      obtain ⟨m, hm⟩ := h
      exact ⟨m, ih m hm⟩

/-- A certificate for a game and one for each continuation from its event give a certificate
for the two in sequence, with the budgets added. -/
theorem EnsuresOff.bind {g : Game α} {f : α → Game β} {Q : α → Prop} {P : β → Prop} {ε δ : ℝ}
    (h : g.EnsuresOff Q ε) (nonneg : 0 ≤ δ) (next : ∀ a, Q a → (f a).EnsuresOff P δ) :
    (g.bind f).EnsuresOff P (ε + δ) := by
  induction g generalizing ε with
  | pure a => exact (next a h.1).mono (by linarith [h.2])
  | draw C bad more ih =>
      obtain ⟨fail, rest, restNonneg, bound, nexts⟩ := h
      exact ⟨fail, rest + δ, by linarith, by linarith, fun c out => ih c (nexts c out)⟩
  | recv M more ih =>
      obtain ⟨m, hm⟩ := h
      exact ⟨m, ih m hm⟩

/-- **Completeness with an error.** A certificate with budget `ε` gives a strategy with which
the game reaches the event with probability at least `1 − ε`. -/
theorem EnsuresOff.exists_strategy {g : Game α} {P : α → Prop} {ε : ℝ}
    (h : g.EnsuresOff P ε) : ∃ st : Strategy α, 1 - ε ≤ prob st g P := by
  classical
  induction g generalizing ε with
  | pure a =>
      refine ⟨fun M inst _ => Classical.choice inst, ?_⟩
      simp only [prob, ite_eq_left h.1]
      linarith [h.2]
  | draw C bad next ih =>
      obtain ⟨fail, rest, restNonneg, bound, nexts⟩ := h
      let sts : C → Strategy α := fun c =>
        if out : c ∉ fail then (ih c (nexts c out)).choose
        else fun M inst _ => Classical.choice inst
      refine ⟨best sts P, ?_⟩
      have each (c : C) : 1 - rest - (if c ∈ fail then (1 : ℝ) else 0) ≤
          prob (best sts P) (next c) P := by
        by_cases inside : c ∈ fail
        · rw [ite_eq_left inside]
          linarith [prob_nonneg (best sts P) (next c) P]
        · rw [ite_eq_right inside, sub_zero]
          refine le_trans ?_ (best_ge sts P (next c) c)
          have chosen : sts c = (ih c (nexts c inside)).choose := dite_eq_left inside
          rw [chosen]
          exact (ih c (nexts c inside)).choose_spec
      calc 1 - ε ≤ 1 - rest - (fail.card : ℝ) / Fintype.card C := by linarith
        _ = 𝔼 c, (1 - rest - (if c ∈ fail then (1 : ℝ) else 0)) := by
            rw [Finset.expect_sub_distrib, expect_mem,
              Finset.expect_const Finset.univ_nonempty]
        _ ≤ 𝔼 c, prob (best sts P) (next c) P := Finset.expect_le_expect fun c _ => each c
  | recv M next ih =>
      obtain ⟨m, hm⟩ := h
      obtain ⟨st, good⟩ := ih m hm
      exact ⟨improve st P M next m, good.trans (improve_root st P M next m)⟩

end ProtogaLattice.Compression.Game
