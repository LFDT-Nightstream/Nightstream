import ProtogaLattice.Spec.Compression.Game.Restoration
import ProtogaLattice.Proofs.Security.Oracle.Trace
import Mathlib.Data.Fintype.Lattice

/-!
# A prover with an oracle against a public-coin game, over the oracle and the coins

`Game.prob` is over the verifier's coins for one `Strategy`. A strategy reads the rest of the
game, which may depend on an oracle at every point, and it counts no query. The bounds for an
oracle (`OracleComp`, `QueryBound`, `trace`) are shares of the oracles for a computation that
flips no coin. Neither experiment contains the other.

An `Interaction` is the joint experiment: a tree of coins and oracle queries with a result at
each end. It is a prover and a verifier together, with the prover's messages resolved: the
tree does not depend on the oracle, so everything in it depends on the oracle through its
queries alone. `Plays` says that on one oracle the tree is a run of a game: its draws are the
game's draws, and at each move of the game's prover some message continues the run.

The probability is over the oracle and the coins as a share, as the library states shares:
`∑ ω, prob (ans ω) I (E ω)` is the number of oracles weighted by the coins' probability, and
`share` divides it by the number of oracles.

* `Interaction`, `Interaction.QueryBound`, `Interaction.prob`, `Interaction.share`: the
  experiment, its query bound, the probability of an event of the trace and the result on one
  oracle, and over the oracles.
* `Interaction.prob_nonneg`, `prob_le_one`, `prob_mono`, `prob_or_le`, `prob_eq_zero`: the
  first facts.
* `Interaction.exists_computation`: **the coins can be fixed.** Some computation that flips no
  coin and asks no more queries wins on at least as many oracles as the experiment wins
  on, counted with the coins' probability.
* `Interaction.Plays`, `Plays.prob_not_le`: a run of a game, and the game's bound for it: an
  end outside `Q` has probability at most the game's cost.
* `Interaction.composed`, `composed_restore`, `share_composed_restore`: **the composed
  bound**: the game's cost plus the share that every computation of the same query bound has
  for the event inside `Q`.
* `OracleOpeningKnowledge`, `OracleOpeningKnowledge.transfer`: the same under opening
  knowledge for the joint experiment.
* `Interaction.PlaysCoins`, `Plays.playsCoins`, `PlaysCoins.prob_not_le`: a run by an
  experiment that flips coins of its own, which are no draws of the game, and the game's bound
  for it.
* `Interaction.Restores`: **a run of the state-restoration experiment indexed by the queries
  asked so far.** `Plays` forgets when a position was named. `Restores` keeps the queries
  asked before each named position and asks that the position is `Legal` at them, so a
  position may carry a value that the oracle's query table fixes (the committed oracle read
  from the query table, ePrint 2016/116). The experiment may flip coins of its own
  (`Restores.coin`), as the simulator of a compiled verifier does when it completes a drawn
  challenge to a permutation answer (ePrint 2025/536, Section 5.5).
* `Restores.plays`, `Restores.prob_unkept`, `Restores.prob_not_le`, `Restores.prob_le_add`:
  such a run is a run of `restore` with the experiment's coins; a property that legality gives
  every counted path holds of the result with probability one; the game's bound with that property; and the
  composition on one oracle.
* `Interaction.share_le_add`, `share_le_of_computation`: the same over the oracles, and a
  share that bounds every computation bounds the experiment.
* `RestoreKnowledge`, `OracleRestoreKnowledge` and their `transfer`: opening knowledge for
  runs with legal positions, on one oracle and over the oracles.
-/

namespace ProtogaLattice.Compression.Game

open scoped BigOperators
open Finset ProtogaLattice.RoK

/-- **A prover with an oracle against a public-coin verifier, with the messages resolved.** A
result, a uniform draw, or a query to the oracle whose answer the rest reads. -/
inductive Interaction (T F α : Type) : Type 1 where
  | done : α → Interaction T F α
  | draw (C : Type) [Fintype C] [Nonempty C] (next : C → Interaction T F α) : Interaction T F α
  | query (t : T) (k : F → Interaction T F α) : Interaction T F α

namespace Interaction

variable {T F α β : Type}

/-- Every path asks at most `n` queries. -/
inductive QueryBound : Interaction T F α → ℕ → Prop
  | done (a : α) (n : ℕ) : QueryBound (.done a) n
  | draw {C : Type} [Fintype C] [Nonempty C] {next : C → Interaction T F α} {n : ℕ}
      (h : ∀ c, QueryBound (next c) n) : QueryBound (.draw C next) n
  | query {t : T} {k : F → Interaction T F α} {n : ℕ} (h : ∀ u, QueryBound (k u) n) :
      QueryBound (.query t k) (n + 1)

/-- The probability over the coins, on the oracle `O`, of an event of the queries with their
answers, oldest first, and the result. -/
noncomputable def prob (O : T → F) : Interaction T F α → (List (T × F) → α → Prop) → ℝ
  | done a, E => by classical exact if E [] a then 1 else 0
  | draw C next, E => 𝔼 c : C, prob O (next c) E
  | query t k, E => prob O (k (O t)) fun tr a => E ((t, O t) :: tr) a

theorem prob_nonneg (O : T → F) (I : Interaction T F α) (E : List (T × F) → α → Prop) :
    0 ≤ prob O I E := by
  induction I generalizing E with
  | done a => simp only [prob]; split <;> norm_num
  | draw C next ih => exact Finset.expect_nonneg fun c _ => ih c E
  | query t k ih => exact ih _ _

theorem prob_le_one (O : T → F) (I : Interaction T F α) (E : List (T × F) → α → Prop) :
    prob O I E ≤ 1 := by
  induction I generalizing E with
  | done a => simp only [prob]; split <;> norm_num
  | draw C next ih => exact Finset.expect_le Finset.univ_nonempty fun c _ => ih c E
  | query t k ih => exact ih _ _

theorem prob_mono (O : T → F) (I : Interaction T F α) {E E' : List (T × F) → α → Prop}
    (imp : ∀ tr a, E tr a → E' tr a) : prob O I E ≤ prob O I E' := by
  classical
  induction I generalizing E E' with
  | done a =>
      simp only [prob]
      by_cases h : E [] a
      · rw [ite_eq_left h, ite_eq_left (imp _ _ h)]
      · rw [ite_eq_right h]
        split_ifs <;> norm_num
  | draw C next ih => exact Finset.expect_le_expect fun c _ => ih c imp
  | query t k ih => exact ih _ fun tr a => imp _ a

theorem prob_or_le (O : T → F) (I : Interaction T F α) (E E' : List (T × F) → α → Prop) :
    prob O I (fun tr a => E tr a ∨ E' tr a) ≤ prob O I E + prob O I E' := by
  classical
  induction I generalizing E E' with
  | done a =>
      simp only [prob]
      by_cases h : E [] a <;> by_cases h' : E' [] a <;> simp [h, h']
  | draw C next ih =>
      simp only [prob]
      rw [← Finset.expect_add_distrib]
      exact Finset.expect_le_expect fun c _ => ih c E E'
  | query t k ih => exact ih _ _ _

theorem prob_eq_zero (O : T → F) (I : Interaction T F α) {E : List (T × F) → α → Prop}
    (never : ∀ tr a, ¬ E tr a) : prob O I E = 0 := by
  classical
  induction I generalizing E with
  | done a => simp only [prob, ite_eq_right (never [] a)]
  | draw C next ih =>
      simp only [prob, fun c => ih c never]
      exact Finset.expect_const Finset.univ_nonempty (0 : ℝ)
  | query t k ih => exact ih _ fun tr a => never _ a

open Classical in
/-- **The coins can be fixed.** For oracles `ans ω` and an event `Wins ω` of the trace and the
result, an experiment of at most `n` queries wins, counted over the oracles with the coins'
probability, on at most as many oracles as some computation that flips no coin and asks at
most `n` queries. So a share that bounds every such computation bounds the experiment. -/
theorem exists_computation [Fintype F] {Ω : Type} [Fintype Ω] (ans : Ω → T → F)
    (I : Interaction T F α) {n : ℕ} (hI : I.QueryBound n)
    (Wins : Ω → List (T × F) → α → Prop) :
    ∃ A : OracleComp T F α, A.QueryBound n ∧
      ∑ ω, prob (ans ω) I (Wins ω) ≤
        ((univ.filter fun ω => Wins ω (A.trace (ans ω)) (A.run (ans ω))).card : ℝ) := by
  classical
  induction I generalizing n Wins with
  | done a =>
      refine ⟨.pure a, .pure a n, le_of_eq ?_⟩
      simp only [prob, OracleComp.trace, OracleComp.run]
      exact Finset.sum_boole _ _
  | draw C next ih =>
      cases hI with
      | draw h =>
        choose A bound wins using fun c => ih c (h c) Wins
        obtain ⟨most, best⟩ := Finite.exists_max fun c =>
          ((univ.filter fun ω => Wins ω ((A c).trace (ans ω)) ((A c).run (ans ω))).card : ℝ)
        refine ⟨A most, bound most, ?_⟩
        simp only [prob]
        rw [← Finset.expect_sum_comm]
        exact Finset.expect_le Finset.univ_nonempty fun c _ => (wins c).trans (best c)
  | query t k ih =>
      cases hI with
      | query h =>
        choose A bound wins using fun u => ih u (h u)
          (fun ω tr a => ans ω t = u ∧ Wins ω ((t, u) :: tr) a)
        refine ⟨.query t A, .query bound, ?_⟩
        have split (ω : Ω) : prob (ans ω) (.query t k) (Wins ω) =
            ∑ u, prob (ans ω) (k u) fun tr a => ans ω t = u ∧ Wins ω ((t, u) :: tr) a := by
          rw [Finset.sum_eq_single (ans ω t)
            (fun u _ other => prob_eq_zero _ _ fun tr a both => other both.1.symm)
            (fun absent => absurd (mem_univ _) absent)]
          exact le_antisymm (prob_mono _ _ fun tr a win => ⟨rfl, win⟩)
            (prob_mono _ _ fun tr a both => both.2)
        have count : ((univ.filter fun ω => Wins ω ((OracleComp.query t A).trace (ans ω))
            ((OracleComp.query t A).run (ans ω))).card : ℝ) =
            ∑ u, ((univ.filter fun ω => ans ω t = u ∧
              Wins ω ((t, u) :: (A u).trace (ans ω)) ((A u).run (ans ω))).card : ℝ) := by
          simp only [← Finset.sum_boole]
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun ω _ => ?_
          rw [Finset.sum_eq_single (ans ω t)
            (fun u _ other => ite_eq_right fun both => other both.1.symm)
            (fun absent => absurd (mem_univ _) absent)]
          simp only [OracleComp.trace, OracleComp.run, true_and]
          congr
        rw [count, Finset.sum_congr rfl fun ω _ => split ω, Finset.sum_comm]
        exact Finset.sum_le_sum fun u _ => by convert wins u

/-- **A run of a game on the oracle `O`.** The experiment's results are the game's through
`res`. Its draws are the game's draws. Its queries are not moves of the game. At a move of the
game's prover some message continues the run. -/
inductive Plays (O : T → F) (res : α → β) : Interaction T F α → Game β → Prop
  | done (a : α) : Plays O res (.done a) (.pure (res a))
  | draw {C : Type} [Fintype C] [Nonempty C] {bad : Finset C} {next : C → Interaction T F α}
      {after : C → Game β} (h : ∀ c, Plays O res (next c) (after c)) :
      Plays O res (.draw C next) (.draw C bad after)
  | query {t : T} {k : F → Interaction T F α} {g : Game β} (h : Plays O res (k (O t)) g) :
      Plays O res (.query t k) g
  | send {M : Type} [Nonempty M] {I : Interaction T F α} {after : M → Game β} (m : M)
      (h : Plays O res I (after m)) : Plays O res I (.recv M after)

/-- **The game's bound for a run.** If each path of the game that avoids the bad sets ends in
`Q`, a run of it ends outside `Q` with probability at most the game's cost, whatever the
experiment asks the oracle. -/
theorem Plays.prob_not_le {O : T → F} {res : α → β} {I : Interaction T F α} {g : Game β}
    (plays : Plays O res I g) (Q : β → Prop) (ε : ℝ) (avoids : g.Avoids Q)
    (cost : g.CostLe ε) : prob O I (fun _ a => ¬ Q (res a)) ≤ ε := by
  classical
  induction plays generalizing ε with
  | done a =>
      have holds : Q (res a) := avoids
      simp only [prob]
      rw [ite_eq_right (not_not.mpr holds)]
      exact cost
  | @draw C _ _ bad next after h ih =>
      obtain ⟨rest, bound, nexts⟩ := cost
      have restNonneg : 0 ≤ rest := (nexts (Classical.arbitrary C)).nonneg
      have each (c : C) : prob O (next c) (fun _ a => ¬ Q (res a)) ≤
          (if c ∈ bad then (1 : ℝ) else 0) + rest := by
        by_cases inside : c ∈ bad
        · rw [ite_eq_left inside]
          linarith [prob_le_one O (next c) fun _ a => ¬ Q (res a)]
        · rw [ite_eq_right inside, zero_add]
          exact ih c rest (avoids c inside) (nexts c)
      calc prob O (.draw C next) (fun _ a => ¬ Q (res a))
          = 𝔼 c, prob O (next c) (fun _ a => ¬ Q (res a)) := rfl
        _ ≤ 𝔼 c, ((if c ∈ bad then (1 : ℝ) else 0) + rest) :=
            Finset.expect_le_expect fun c _ => each c
        _ = (bad.card : ℝ) / Fintype.card C + rest := by
            rw [Finset.expect_add_distrib, expect_mem, Finset.expect_const Finset.univ_nonempty]
        _ ≤ ε := bound
  | query h ih => exact ih ε avoids cost
  | send m h ih => exact ih ε (avoids m) (cost m)

/-- **A run of a game by an experiment that flips coins of its own.** `Plays`, and a draw of the
experiment that is no draw of the game (`coin`): every outcome continues the run of the same
game. A run with such a coin is the experiment of no prover without coins
(`tests/Compression/PrivateCoin.lean`), so `Plays` does not have the constructor. -/
inductive PlaysCoins (O : T → F) (res : α → β) : Interaction T F α → Game β → Prop
  | done (a : α) : PlaysCoins O res (.done a) (.pure (res a))
  | draw {C : Type} [Fintype C] [Nonempty C] {bad : Finset C} {next : C → Interaction T F α}
      {after : C → Game β} (h : ∀ c, PlaysCoins O res (next c) (after c)) :
      PlaysCoins O res (.draw C next) (.draw C bad after)
  | query {t : T} {k : F → Interaction T F α} {g : Game β} (h : PlaysCoins O res (k (O t)) g) :
      PlaysCoins O res (.query t k) g
  | send {M : Type} [Nonempty M] {I : Interaction T F α} {after : M → Game β} (m : M)
      (h : PlaysCoins O res I (after m)) : PlaysCoins O res I (.recv M after)
  | coin {C : Type} [Fintype C] [Nonempty C] {next : C → Interaction T F α} {g : Game β}
      (h : ∀ c, PlaysCoins O res (next c) g) : PlaysCoins O res (.draw C next) g

/-- A run without coins of the experiment's own is a run with them. -/
theorem Plays.playsCoins {O : T → F} {res : α → β} {I : Interaction T F α} {g : Game β}
    (plays : Plays O res I g) : PlaysCoins O res I g := by
  induction plays with
  | done a => exact .done a
  | draw h ih => exact .draw ih
  | query h ih => exact .query ih
  | send m h ih => exact .send m ih

/-- **The game's bound for a run with the experiment's own coins**: `Plays.prob_not_le`, where
a coin of the experiment averages runs of the same game. -/
theorem PlaysCoins.prob_not_le {O : T → F} {res : α → β} {I : Interaction T F α} {g : Game β}
    (plays : PlaysCoins O res I g) (Q : β → Prop) (ε : ℝ) (avoids : g.Avoids Q)
    (cost : g.CostLe ε) : prob O I (fun _ a => ¬ Q (res a)) ≤ ε := by
  classical
  induction plays generalizing ε with
  | done a =>
      have holds : Q (res a) := avoids
      simp only [prob]
      rw [ite_eq_right (not_not.mpr holds)]
      exact cost
  | @draw C _ _ bad next after h ih =>
      obtain ⟨rest, bound, nexts⟩ := cost
      have restNonneg : 0 ≤ rest := (nexts (Classical.arbitrary C)).nonneg
      have each (c : C) : prob O (next c) (fun _ a => ¬ Q (res a)) ≤
          (if c ∈ bad then (1 : ℝ) else 0) + rest := by
        by_cases inside : c ∈ bad
        · rw [ite_eq_left inside]
          linarith [prob_le_one O (next c) fun _ a => ¬ Q (res a)]
        · rw [ite_eq_right inside, zero_add]
          exact ih c rest (avoids c inside) (nexts c)
      calc prob O (.draw C next) (fun _ a => ¬ Q (res a))
          = 𝔼 c, prob O (next c) (fun _ a => ¬ Q (res a)) := rfl
        _ ≤ 𝔼 c, ((if c ∈ bad then (1 : ℝ) else 0) + rest) :=
            Finset.expect_le_expect fun c _ => each c
        _ = (bad.card : ℝ) / Fintype.card C + rest := by
            rw [Finset.expect_add_distrib, expect_mem, Finset.expect_const Finset.univ_nonempty]
        _ ≤ ε := bound
  | query h ih => exact ih ε avoids cost
  | send m h ih => exact ih ε (avoids m) (cost m)
  | coin h ih => exact Finset.expect_le Finset.univ_nonempty fun c _ => ih c ε avoids cost

open Classical in
/-- **The composed bound, over the oracle and the coins.** Let the experiment `I` ask at most
`n` queries and be a run of the game `g ω` on each oracle `ans ω`, where each path of `g ω`
that avoids the bad sets ends in `Q ω` and the game costs at most `ε`. Let `δ` bound, for
every computation that flips no coin and asks at most `n` queries, the share of the oracles on
which its result is in `Q ω` and has the property `Fails ω`. Then the experiment's result has
`Fails`, counted over the oracles with the coins' probability, on at most an `ε + δ` share. -/
theorem composed [Fintype F] {Ω : Type} [Fintype Ω] (ans : Ω → T → F) (res : α → β)
    (I : Interaction T F α) {n : ℕ} (hI : I.QueryBound n) (g : Ω → Game β)
    (Q : Ω → β → Prop) {ε δ : ℝ} (plays : ∀ ω, Plays (ans ω) res I (g ω))
    (avoids : ∀ ω, (g ω).Avoids (Q ω)) (cost : ∀ ω, (g ω).CostLe ε)
    (Fails : Ω → List (T × F) → α → Prop)
    (clear : ∀ A : OracleComp T F α, A.QueryBound n →
      ((univ.filter fun ω => Q ω (res (A.run (ans ω))) ∧
        Fails ω (A.trace (ans ω)) (A.run (ans ω))).card : ℝ) ≤ δ * Fintype.card Ω) :
    ∑ ω, prob (ans ω) I (Fails ω) ≤ (ε + δ) * Fintype.card Ω := by
  obtain ⟨A, bound, wins⟩ := exists_computation ans I hI
    fun ω tr a => Q ω (res a) ∧ Fails ω tr a
  have each (ω : Ω) : prob (ans ω) I (Fails ω) ≤
      ε + prob (ans ω) I fun tr a => Q ω (res a) ∧ Fails ω tr a := by
    classical
    refine (prob_mono (ans ω) I (E' := fun tr a => ¬ Q ω (res a) ∨ (Q ω (res a) ∧ Fails ω tr a))
      fun tr a fails => ?_).trans ((prob_or_le _ _ _ _).trans
        (add_le_add_left ((plays ω).prob_not_le (Q ω) ε (avoids ω) (cost ω)) _))
    by_cases inside : Q ω (res a)
    · exact Or.inr ⟨inside, fails⟩
    · exact Or.inl inside
  calc ∑ ω, prob (ans ω) I (Fails ω)
      ≤ ∑ ω, (ε + prob (ans ω) I fun tr a => Q ω (res a) ∧ Fails ω tr a) :=
        Finset.sum_le_sum fun ω _ => each ω
    _ = ε * Fintype.card Ω + ∑ ω, prob (ans ω) I fun tr a => Q ω (res a) ∧ Fails ω tr a := by
        rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_comm]
    _ ≤ ε * Fintype.card Ω + δ * Fintype.card Ω :=
        add_le_add_right (wins.trans (by convert clear A bound)) _
    _ = (ε + δ) * Fintype.card Ω := by ring

open Classical in
/-- **The composed bound for the state-restoration experiment of a game.** As `composed`, for
a run of `restore (G ω) queries []` on each oracle: if each path of `G ω` that avoids the bad
sets ends in `Q ω` and each draw of `G ω` has density at most `ε`, the experiment's result has
`Fails` on at most a `queries · ε + δ` share. -/
theorem composed_restore [Fintype F] {Ω : Type} [Fintype Ω] (ans : Ω → T → F)
    (res : α → Option β) (I : Interaction T F α) {n : ℕ} (hI : I.QueryBound n)
    (G : Ω → Game β) (Q : Ω → β → Prop) {ε δ : ℝ} (queries : ℕ)
    (plays : ∀ ω, Plays (ans ω) res I (restore (G ω) queries []))
    (avoids : ∀ ω, (G ω).Avoids (Q ω)) (density : ∀ ω, (G ω).DensityLe ε) (nonneg : 0 ≤ ε)
    (Fails : Ω → List (T × F) → α → Prop)
    (clear : ∀ A : OracleComp T F α, A.QueryBound n →
      ((univ.filter fun ω => (∀ b, res (A.run (ans ω)) = some b → Q ω b) ∧
        Fails ω (A.trace (ans ω)) (A.run (ans ω))).card : ℝ) ≤ δ * Fintype.card Ω) :
    ∑ ω, prob (ans ω) I (Fails ω) ≤ (queries * ε + δ) * Fintype.card Ω :=
  composed ans res I hI (fun ω => restore (G ω) queries [])
    (fun ω r => ∀ b, r = some b → Q ω b) plays
    (fun ω => restore_avoids (G ω) (Q ω) (avoids ω) queries [] (by simp [Keeps]))
    (fun ω => restore_cost (G ω) ε (density ω) nonneg queries []) Fails
    fun A bound => by convert clear A bound

/-- **The probability of an event over the oracle and the coins**: the oracle is uniform over
`Ω` and the coins are the experiment's. -/
noncomputable def share {Ω : Type} [Fintype Ω] (ans : Ω → T → F) (I : Interaction T F α)
    (E : Ω → List (T × F) → α → Prop) : ℝ :=
  (∑ ω, prob (ans ω) I (E ω)) / Fintype.card Ω

open Classical in
/-- `composed_restore` as a probability over the oracle and the coins. -/
theorem share_composed_restore [Fintype F] {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (ans : Ω → T → F) (res : α → Option β) (I : Interaction T F α) {n : ℕ}
    (hI : I.QueryBound n) (G : Ω → Game β) (Q : Ω → β → Prop) {ε δ : ℝ} (queries : ℕ)
    (plays : ∀ ω, Plays (ans ω) res I (restore (G ω) queries []))
    (avoids : ∀ ω, (G ω).Avoids (Q ω)) (density : ∀ ω, (G ω).DensityLe ε) (nonneg : 0 ≤ ε)
    (Fails : Ω → List (T × F) → α → Prop)
    (clear : ∀ A : OracleComp T F α, A.QueryBound n →
      ((univ.filter fun ω => (∀ b, res (A.run (ans ω)) = some b → Q ω b) ∧
        Fails ω (A.trace (ans ω)) (A.run (ans ω))).card : ℝ) ≤ δ * Fintype.card Ω) :
    share ans I Fails ≤ queries * ε + δ := by
  have card : (0 : ℝ) < Fintype.card Ω := by exact_mod_cast Fintype.card_pos
  rw [share, div_le_iff₀ card]
  exact composed_restore ans res I hI G Q queries plays avoids density nonneg Fails clear

/-- **A run of the state-restoration experiment of `g` on the oracle `O`, indexed by the
queries asked so far.** `Restores O res g Legal pre n log I`: after the queries `pre`, with
`n` restorations left and the draws `log` answered, the experiment `I` continues the run. A
query extends `pre`. Each position that the experiment names, for a draw, for a restoration
that draws nothing, or for the final path, is `Legal` at the queries asked before it. A coin
of the experiment's own (`coin`) is no draw of the game: it names no position and uses no
restoration. The result is the game's result on the final path, through `res`.

Legality at the queries asked so far is what `Plays` cannot say: it lets a position carry a
value read from the oracle's query table (ePrint 2016/116). -/
inductive Restores (O : T → F) (res : α → Option β) (g : Game β)
    (Legal : List (T × F) → Pos g → Prop) :
    List (T × F) → ℕ → Log β → Interaction T F α → Prop
  | query {pre : List (T × F)} {n : ℕ} {log : Log β} {t : T} {k : F → Interaction T F α}
      (h : Restores O res g Legal (pre ++ [(t, O t)]) n log (k (O t))) :
      Restores O res g Legal pre n log (.query t k)
  | name {pre : List (T × F)} {log : Log β} {a : α} (p : Pos g) (legal : Legal pre p)
      (result : res a = walk log g p) : Restores O res g Legal pre 0 log (.done a)
  | draw {pre : List (T × F)} {n : ℕ} {log : Log β} {C : Type} [Fintype C] [Nonempty C]
      {bad : Finset C} {after : C → Game β} {next : C → Interaction T F α} (p : Pos g)
      (legal : Legal pre p) (node : Pos.node g p = .draw C bad after)
      (h : ∀ c, Restores O res g Legal pre n ((Game.draw C bad after, after c) :: log) (next c)) :
      Restores O res g Legal pre (n + 1) log (.draw C next)
  | idle {pre : List (T × F)} {n : ℕ} {log : Log β} {I : Interaction T F α} (p : Pos g)
      (legal : Legal pre p)
      (still : ∀ k : Log β → Game (Option β), answer k log (Pos.node g p) = k log)
      (h : Restores O res g Legal pre n log I) : Restores O res g Legal pre (n + 1) log I
  | coin {pre : List (T × F)} {n : ℕ} {log : Log β} {C : Type} [Fintype C] [Nonempty C]
      {next : C → Interaction T F α} (h : ∀ c, Restores O res g Legal pre n log (next c)) :
      Restores O res g Legal pre n log (.draw C next)

/-- A run with legal positions is a run of the state-restoration experiment, with the
experiment's own coins. -/
theorem Restores.plays {O : T → F} {res : α → Option β} {g : Game β}
    {Legal : List (T × F) → Pos g → Prop} {pre : List (T × F)} {n : ℕ} {log : Log β}
    {I : Interaction T F α} (run : Restores O res g Legal pre n log I) :
    PlaysCoins O res I (restore g n log) := by
  induction run with
  | query h ih => exact .query ih
  | @name pre log a p legal result =>
      refine PlaysCoins.send (after := fun p => Game.pure (walk log g p)) p ?_
      rw [← result]
      exact .done a
  | @draw pre n log C _ _ bad after next p legal node h ih =>
      refine PlaysCoins.send
        (after := fun p => answer (fun log' => restore g n log') log (Pos.node g p)) p ?_
      show PlaysCoins O res _ (answer (fun log' => restore g n log') log (Pos.node g p))
      rw [node]
      exact .draw ih
  | @idle pre n log I p legal still h ih =>
      refine PlaysCoins.send
        (after := fun p => answer (fun log' => restore g n log') log (Pos.node g p)) p ?_
      show PlaysCoins O res _ (answer (fun log' => restore g n log') log (Pos.node g p))
      rw [still]
      exact ih
  | coin h ih => exact .coin ih

/-- **What legality gives every counted path holds of the result, surely.** If a legal
position's counted path always ends in a result with `Kept` at the queries asked before it,
and `Kept` at the final queries is what the event reads, then the result of a run lacks `Kept`
with probability zero. `Kept` is read at `pre ++ tr`, the queries of the whole run: `kept`
gives it at the queries before the final path, which is the whole run's, since a result ends
the experiment. -/
theorem Restores.prob_unkept {O : T → F} {res : α → Option β} {g : Game β}
    {Legal : List (T × F) → Pos g → Prop} {pre : List (T × F)} {n : ℕ} {log : Log β}
    {I : Interaction T F α} (run : Restores O res g Legal pre n log I)
    (Kept : List (T × F) → β → Prop)
    (kept : ∀ pre log p b, Legal pre p → walk log g p = some b → Kept pre b) :
    prob O I (fun tr a => ∃ b, res a = some b ∧ ¬ Kept (pre ++ tr) b) = 0 := by
  classical
  induction run with
  | @query pre n log t k h ih =>
      simp only [prob]
      simpa [List.append_assoc] using ih
  | @name pre log a p legal result =>
      simp only [prob, List.append_nil]
      refine ite_eq_right ?_
      rintro ⟨b, hb, bad⟩
      exact bad (kept pre log p b legal (result ▸ hb))
  | @draw pre n log C _ _ bad after next p legal node h ih =>
      simp only [prob, ih]
      exact Finset.expect_const Finset.univ_nonempty (0 : ℝ)
  | idle p legal still h ih => exact ih
  | coin h ih =>
      simp only [prob, ih]
      exact Finset.expect_const Finset.univ_nonempty (0 : ℝ)

/-- **The game's bound for a run with legal positions.** If each path of `g` that avoids the
bad sets ends in `Q`, each draw of `g` has density at most `ε`, and legality gives every
counted path `Kept` at the queries asked, then the result of a run with `n` restorations is
outside `Q`, or lacks `Kept` at the run's queries, with probability at most `n · ε`, on any
oracle. -/
theorem Restores.prob_not_le {O : T → F} {res : α → Option β} {g : Game β}
    {Legal : List (T × F) → Pos g → Prop} {n : ℕ} {I : Interaction T F α}
    (run : Restores O res g Legal [] n [] I) (Q : β → Prop) (Kept : List (T × F) → β → Prop)
    {ε : ℝ} (avoids : g.Avoids Q) (density : g.DensityLe ε) (nonneg : 0 ≤ ε)
    (kept : ∀ pre log p b, Legal pre p → walk log g p = some b → Kept pre b) :
    prob O I (fun tr a => ¬ ∀ b, res a = some b → Q b ∧ Kept tr b) ≤ n * ε := by
  classical
  have game := run.plays.prob_not_le (fun r => ∀ b, r = some b → Q b) (n * ε)
    (restore_avoids g Q avoids n [] (by simp [Keeps])) (restore_cost g ε density nonneg n [])
  have sure := run.prob_unkept Kept kept
  simp only [List.nil_append] at sure
  refine (prob_mono O I (E' := fun tr a => (¬ ∀ b, res a = some b → Q b) ∨
    ∃ b, res a = some b ∧ ¬ Kept tr b) fun tr a fails => ?_).trans
      ((prob_or_le O I _ _).trans (by rw [sure, add_zero]; exact game))
  by_contra none
  rw [not_or] at none
  exact fails fun b hb => ⟨not_not.mp none.1 b hb, not_not.mp fun bad => none.2 ⟨b, hb, bad⟩⟩

/-- **The composition on one oracle.** Under the hypotheses of `Restores.prob_not_le`, any
event `Fails` of a run has probability at most `n · ε` plus the probability of `Fails` together
with a result in `Q` that has `Kept` at the run's queries. No oracle is sampled. -/
theorem Restores.prob_le_add {O : T → F} {res : α → Option β} {g : Game β}
    {Legal : List (T × F) → Pos g → Prop} {n : ℕ} {I : Interaction T F α}
    (run : Restores O res g Legal [] n [] I) (Q : β → Prop) (Kept : List (T × F) → β → Prop)
    {ε : ℝ} (avoids : g.Avoids Q) (density : g.DensityLe ε) (nonneg : 0 ≤ ε)
    (kept : ∀ pre log p b, Legal pre p → walk log g p = some b → Kept pre b)
    (Fails : List (T × F) → α → Prop) :
    prob O I Fails ≤ n * ε +
      prob O I fun tr a => (∀ b, res a = some b → Q b ∧ Kept tr b) ∧ Fails tr a := by
  classical
  refine (prob_mono O I (E' := fun tr a => (¬ ∀ b, res a = some b → Q b ∧ Kept tr b) ∨
    ((∀ b, res a = some b → Q b ∧ Kept tr b) ∧ Fails tr a)) fun tr a fails => ?_).trans
      ((prob_or_le O I _ _).trans
        (add_le_add_left (run.prob_not_le Q Kept avoids density nonneg kept) _))
  by_cases shown : ∀ b, res a = some b → Q b ∧ Kept tr b
  · exact Or.inr ⟨shown, fails⟩
  · exact Or.inl shown

/-- A bound that holds on each oracle with the same constant holds over the oracles. -/
theorem share_le_add {Ω : Type} [Fintype Ω] [Nonempty Ω] (ans : Ω → T → F)
    (I : Interaction T F α) (E E' : Ω → List (T × F) → α → Prop) {cost : ℝ}
    (each : ∀ ω, prob (ans ω) I (E ω) ≤ cost + prob (ans ω) I (E' ω)) :
    share ans I E ≤ cost + share ans I E' := by
  have card : (0 : ℝ) < Fintype.card Ω := by exact_mod_cast Fintype.card_pos
  rw [share, share, div_le_iff₀ card, add_mul, div_mul_cancel₀ _ card.ne']
  calc ∑ ω, prob (ans ω) I (E ω) ≤ ∑ ω, (cost + prob (ans ω) I (E' ω)) :=
        Finset.sum_le_sum fun ω _ => each ω
    _ = cost * Fintype.card Ω + ∑ ω, prob (ans ω) I (E' ω) := by
        rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_comm]

open Classical in
/-- **A share that bounds every computation bounds the experiment.** If every computation that
flips no coin and asks at most `n` queries wins on at most a `δ` share of the oracles, an
experiment of at most `n` queries wins, over the oracle and the coins, with probability at
most `δ`. It asks nothing of the experiment but its query bound. -/
theorem share_le_of_computation [Fintype F] {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (ans : Ω → T → F) (I : Interaction T F α) {n : ℕ} (hI : I.QueryBound n)
    (Wins : Ω → List (T × F) → α → Prop) {δ : ℝ}
    (clear : ∀ A : OracleComp T F α, A.QueryBound n →
      ((univ.filter fun ω => Wins ω (A.trace (ans ω)) (A.run (ans ω))).card : ℝ) ≤
        δ * Fintype.card Ω) :
    share ans I Wins ≤ δ := by
  obtain ⟨A, bound, wins⟩ := exists_computation ans I hI Wins
  have card : (0 : ℝ) < Fintype.card Ω := by exact_mod_cast Fintype.card_pos
  rw [share, div_le_iff₀ card]
  exact wins.trans (by convert clear A bound)

end Interaction

open Interaction in
/-- **Opening knowledge for the joint experiment.** For each real prover there is an experiment
with ideal openings, of at most `n` queries, that is a run of the state-restoration experiment
of `G ω` on each oracle and has the event `Fails` with at least the real prover's probability
less `εOpening`. It is `OpeningKnowledge` with the oracle sampled and the queries counted. -/
def OracleOpeningKnowledge {T F α β : Type} {Ω : Type} [Fintype Ω] {Real : Type*}
    (ans : Ω → T → F) (res : α → Option β) (G : Ω → Game β) (winsOf : Real → ℝ)
    (Fails : Ω → List (T × F) → α → Prop) (n queries : ℕ) (εOpening : ℝ) : Prop :=
  ∀ real, ∃ I : Interaction T F α, I.QueryBound n ∧
    (∀ ω, Plays (ans ω) res I (restore (G ω) queries [])) ∧
    winsOf real ≤ share ans I Fails + εOpening

open Interaction Classical in
/-- Under opening knowledge for the joint experiment, each real prover has the event with
probability at most `queries · ε + δ + εOpening`. The three terms stay apart. -/
theorem OracleOpeningKnowledge.transfer {T F α β : Type} [Fintype F] {Ω : Type} [Fintype Ω]
    [Nonempty Ω] {Real : Type*} {ans : Ω → T → F} {res : α → Option β} {G : Ω → Game β}
    {winsOf : Real → ℝ} {Fails : Ω → List (T × F) → α → Prop} {n queries : ℕ}
    {εOpening ε δ : ℝ}
    (knowledge : OracleOpeningKnowledge ans res G winsOf Fails n queries εOpening)
    (Q : Ω → β → Prop) (avoids : ∀ ω, (G ω).Avoids (Q ω))
    (density : ∀ ω, (G ω).DensityLe ε) (nonneg : 0 ≤ ε)
    (clear : ∀ A : OracleComp T F α, A.QueryBound n →
      ((univ.filter fun ω => (∀ b, res (A.run (ans ω)) = some b → Q ω b) ∧
        Fails ω (A.trace (ans ω)) (A.run (ans ω))).card : ℝ) ≤ δ * Fintype.card Ω)
    (real : Real) : winsOf real ≤ queries * ε + δ + εOpening := by
  obtain ⟨I, bound, plays, simulated⟩ := knowledge real
  exact simulated.trans (add_le_add_left
    (share_composed_restore ans res I bound G Q queries plays avoids density nonneg Fails clear) _)

open Interaction in
/-- **Opening knowledge on one oracle, for runs with legal positions.** For each real prover
there is an experiment with ideal openings, of at most `n` queries, that on the oracle `O` is
a run of the state-restoration experiment of `g` whose named positions are `Legal` at the
queries asked before them (`Interaction.Restores`), and that has the event `Fails` with at
least the real prover's probability less `εOpening`. The oracle is fixed and not sampled. -/
def RestoreKnowledge {T F α β : Type} {Real : Type*} (O : T → F) (res : α → Option β)
    (g : Game β) (Legal : List (T × F) → Pos g → Prop) (winsOf : Real → ℝ)
    (Fails : List (T × F) → α → Prop) (n queries : ℕ) (εOpening : ℝ) : Prop :=
  ∀ real, ∃ I : Interaction T F α, I.QueryBound n ∧
    Restores O res g Legal [] queries [] I ∧
      winsOf real ≤ Interaction.prob O I Fails + εOpening

open Interaction in
/-- Under opening knowledge on one oracle, each real prover has the event with probability at
most `queries · ε`, plus the probability that some experiment of at most `n` queries has the
event with a result in `Q` that has `Kept` at its queries, plus `εOpening`. The middle term is
left as a probability on the fixed oracle: no theorem here bounds it for a fixed oracle. -/
theorem RestoreKnowledge.transfer {T F α β : Type} {Real : Type*} {O : T → F}
    {res : α → Option β} {g : Game β} {Legal : List (T × F) → Pos g → Prop}
    {winsOf : Real → ℝ} {Fails : List (T × F) → α → Prop} {n queries : ℕ} {εOpening ε : ℝ}
    (knowledge : RestoreKnowledge O res g Legal winsOf Fails n queries εOpening)
    (Q : β → Prop) (Kept : List (T × F) → β → Prop) (avoids : g.Avoids Q)
    (density : g.DensityLe ε) (nonneg : 0 ≤ ε)
    (kept : ∀ pre log p b, Legal pre p → walk log g p = some b → Kept pre b) (real : Real) :
    ∃ I : Interaction T F α, I.QueryBound n ∧
      winsOf real ≤ queries * ε +
        Interaction.prob O I
          (fun tr a => (∀ b, res a = some b → Q b ∧ Kept tr b) ∧ Fails tr a) + εOpening := by
  obtain ⟨I, bound, run, simulated⟩ := knowledge real
  exact ⟨I, bound, simulated.trans
    (add_le_add_left (run.prob_le_add Q Kept avoids density nonneg kept Fails) _)⟩

open Interaction in
/-- **Opening knowledge for the joint experiment, for runs with legal positions.** As
`OracleOpeningKnowledge`, with the run on each oracle `ans ω` a run whose named positions are
`Legal ω` at the queries asked before them (`Interaction.Restores`). -/
def OracleRestoreKnowledge {T F α β : Type} {Ω : Type} [Fintype Ω] {Real : Type*}
    (ans : Ω → T → F) (res : α → Option β) (G : Ω → Game β)
    (Legal : ∀ ω, List (T × F) → Pos (G ω) → Prop) (winsOf : Real → ℝ)
    (Fails : Ω → List (T × F) → α → Prop) (n queries : ℕ) (εOpening : ℝ) : Prop :=
  ∀ real, ∃ I : Interaction T F α, I.QueryBound n ∧
    (∀ ω, Restores (ans ω) res (G ω) (Legal ω) [] queries [] I) ∧
    winsOf real ≤ share ans I Fails + εOpening

open Interaction Classical in
/-- Under opening knowledge for runs with legal positions, each real prover has the event with
probability at most `queries · ε + δ + εOpening`, where `δ` bounds, for every computation of
at most `n` queries, the share of the oracles on which its result is in `Q ω`, has `Kept ω` at
its queries, and has `Fails ω`. The three terms stay apart. -/
theorem OracleRestoreKnowledge.transfer {T F α β : Type} [Fintype F] {Ω : Type} [Fintype Ω]
    [Nonempty Ω] {Real : Type*} {ans : Ω → T → F} {res : α → Option β} {G : Ω → Game β}
    {Legal : ∀ ω, List (T × F) → Pos (G ω) → Prop} {winsOf : Real → ℝ}
    {Fails : Ω → List (T × F) → α → Prop} {n queries : ℕ} {εOpening ε δ : ℝ}
    (knowledge : OracleRestoreKnowledge ans res G Legal winsOf Fails n queries εOpening)
    (Q : Ω → β → Prop) (Kept : Ω → List (T × F) → β → Prop)
    (avoids : ∀ ω, (G ω).Avoids (Q ω)) (density : ∀ ω, (G ω).DensityLe ε) (nonneg : 0 ≤ ε)
    (kept : ∀ ω pre log p b, Legal ω pre p → walk log (G ω) p = some b → Kept ω pre b)
    (clear : ∀ A : OracleComp T F α, A.QueryBound n →
      ((univ.filter fun ω => (∀ b, res (A.run (ans ω)) = some b →
          Q ω b ∧ Kept ω (A.trace (ans ω)) b) ∧
        Fails ω (A.trace (ans ω)) (A.run (ans ω))).card : ℝ) ≤ δ * Fintype.card Ω)
    (real : Real) : winsOf real ≤ queries * ε + δ + εOpening := by
  obtain ⟨I, bound, runs, simulated⟩ := knowledge real
  refine simulated.trans (add_le_add_left ((share_le_add ans I Fails
    (fun ω tr a => (∀ b, res a = some b → Q ω b ∧ Kept ω tr b) ∧ Fails ω tr a)
    fun ω => (runs ω).prob_le_add (Q ω) (Kept ω) (avoids ω) (density ω) nonneg (kept ω)
      (Fails ω)).trans (add_le_add_right
        (share_le_of_computation ans I bound _ fun A hA => by convert clear A hA) _)) _)

end ProtogaLattice.Compression.Game
