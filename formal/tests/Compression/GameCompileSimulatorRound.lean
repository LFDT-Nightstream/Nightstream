import tests.Compression.GameCompileSimulator

/-!
# The simulator's bound at a game with a message, against an adversary that queries

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.
`Game.compiled_le_sim` (`Proofs.Transcript.Duplex.GameCompile.SimSound`) at the game `oneRound`
over `ZMod 7`: the prover sends an element, the verifier draws one, and the bad set is `{0}`.
The draw reads three elements at rate 2, so the verifier squeezes it over two permutation
answers. The capacity is 3. The adversary asks one inverse query and sends the message `1`, so
the count is `N = 1 + 2 = 3`. The event is that the verifier accepts with the bad challenge.

What is proved without `compiled_le_sim` or `simulatorBound`:

* `calls_round`, `verdict_round`, `share_zeroDrawn`: the verifier calls twice, its result is the
  first element of the permutation's answer at the block `site`, and the event has a `1/7` share
  of the permutations.
* `sim_counts`: the simulator asks at most 3 queries and restores at most 3 times.
* `simScore_le`: the simulator has `Simulated` with probability at most `3/7`: each of its
  tapes gives a prover of at most 3 restorations of a game whose bad set has density `1/7`.
* `round_direct`: with these numbers the inequality of `compiled_le_sim` reads
  `1/7 ≤ permSlack · s + 2/57`, where `s ≤ 3/7` is the simulator's probability; its right side is
  below `1/2`, and at `s = 3/7` it is at least `1/7`.

What uses the theorem:

* `round_sim`: `compiled_le_sim` at this instance, whose hypotheses all hold, and so the
  simulator's probability is at least `1/10`.

Not proved. The simulator's probability itself is not computed from its definition: the upper
bound is the game's, and the lower bound is the theorem's. A direct lower bound needs the site
that the definition chooses at each query and the chains of the pairs it claims.
-/

namespace ProtogaLattice.Tests.GameCompileSimulatorRound

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.Compression ProtogaLattice.Compression.Game
open ProtogaLattice.Tests.GameCompile ProtogaLattice.Tests.GameCompileSimulator

/-- The challenge is the first of three squeezed elements, one more than the rate. -/
abbrev roundCodec : Codec F oneRound := oneRoundCodec 3 (by decide)

theorem calls_round : calls oneRound roundCodec 2 = 2 := by
  simp [calls, Codec.callsFrom, oneRound, oneRoundCodec, ciSup_const, Duplex.absorbCalls,
    Duplex.squeezeCalls, Duplex.succPos]

/-- The adversary asks the inverse of the permutation at `z` and sends the message `1`. -/
abbrev adversary (z : Block F 2 3) :
    OracleComp (PermQuery (Block F 2 3)) (Block F 2 3) (List F) :=
  .query (.inr z) fun _ => .pure [1]

theorem adversary_queryBound (z : Block F 2 3) : (adversary z).QueryBound 1 :=
  .query fun _ => .pure [1] 0

/-- The adversary, and the verifier. -/
noncomputable abbrev experiment (tag : Fin 3 → F) (z : Block F 2 3) :
    OracleComp (PermQuery (Block F 2 3)) (Block F 2 3) ((List F × Option (F × F)) × Unit) :=
  compiledThen oneRound tag roundCodec (adversary z) fun _ => OracleComp.pure ()

theorem experiment_queryBound (tag : Fin 3 → F) (z : Block F 2 3) :
    (experiment tag z).QueryBound 3 := by
  have bound := compiledThen_queryBound (r := 2) oneRound tag roundCodec
    (adversary_queryBound z) (post := fun _ => OracleComp.pure ()) (P := 0) fun _ => .pure () 0
  rwa [calls_round] at bound

/-- The block of the verifier's first call: the tag's state after the message is absorbed. -/
def site (tag : Fin 3 → F) : Block F 2 3 :=
  (Duplex.addAt (⟨(0, tag), 0, Fin.last 2⟩ : DState F 2 3) 1).block

/-- The verifier's result is the message and the first element of the answer at `site`. -/
theorem verdict_round (tag : Fin 3 → F) (z : Block F 2 3) (σ : Perm (Block F 2 3)) :
    ((experiment tag z).run (PermQuery.answer σ)).1.2 = some (1, (σ (site tag)).1 0) := by
  have sent : (adversary z).run (PermQuery.answer σ) = [1] := rfl
  rw [experiment, run_compiledThen, run_compiledExperiment, sent]
  simp [compiledVerify, oneRound, oneRoundCodec, compiledRun, OracleComp.run_mapQuery,
    Duplex.squeeze, Duplex.squeezeOne, Duplex.init, Duplex.readAt, vecOf, OracleComp.ask,
    Duplex.absorb, Duplex.absorbOne]
  rfl

/-- The verifier accepts with the bad challenge. -/
def ZeroDrawn (b : (List F × Option (F × F)) × Unit) (_ : List (Block F 2 3 × Block F 2 3)) :
    Prop :=
  ∃ m, b.1.2 = some (m, 0)

theorem card_block : Fintype.card (Block F 2 3) = 16807 := by
  simp [Fintype.card_prod, ZMod.card]

theorem regular_first : Regular fun u : Block F 2 3 => u.1 0 := by
  intro a b
  refine Nat.card_congr ⟨fun w => ⟨(Function.update w.1.1 0 b, w.1.2), by simp⟩,
    fun w => ⟨(Function.update w.1.1 0 a, w.1.2), by simp⟩, fun w => ?_, fun w => ?_⟩
  · obtain ⟨w, rfl⟩ := w
    simp
  · obtain ⟨w, rfl⟩ := w
    simp

theorem card_zero_first : #{u : Block F 2 3 | u.1 0 = 0} = 2401 := by
  have mean := expect_comp_of_regular regular_first fun c : F => if c = 0 then (1 : ℝ) else 0
  rw [Fintype.expect_eq_sum_div_card, Fintype.expect_eq_sum_div_card, sum_boole, card_block,
    sum_ite_eq' univ (0 : F), ZMod.card] at mean
  have count : (#{u : Block F 2 3 | u.1 0 = 0} : ℝ) = 2401 := by
    simp only [mem_univ, ↓reduceIte] at mean
    linarith [(div_eq_div_iff (by norm_num) (by norm_num)).mp mean]
  exact_mod_cast count

open Classical in
/-- **The event has a `1/7` share**: the verifier accepts with the bad challenge on the
permutations whose answer at `site` starts with zero. -/
theorem share_zeroDrawn (tag : Fin 3 → F) (z : Block F 2 3) :
    (#{σ : Perm (Block F 2 3) | ((experiment tag z).run (PermQuery.answer σ)).1.2.isSome ∧
        ZeroDrawn ((experiment tag z).run (PermQuery.answer σ))
          (known [] ((experiment tag z).trace (PermQuery.answer σ)))} : ℝ) /
      (Fintype.card (Block F 2 3)).factorial = 1 / 7 := by
  have same : #{σ : Perm (Block F 2 3) |
        ((experiment tag z).run (PermQuery.answer σ)).1.2.isSome ∧
        ZeroDrawn ((experiment tag z).run (PermQuery.answer σ))
          (known [] ((experiment tag z).trace (PermQuery.answer σ)))} =
      #{σ : Perm (Block F 2 3) | σ (site tag) ∈ ({u : Block F 2 3 | u.1 0 = 0} : Finset _)} := by
    refine congrArg Finset.card (Finset.ext fun σ => ?_)
    simp only [mem_filter, mem_univ, true_and, ZeroDrawn, verdict_round, Option.isSome_some,
      Option.some.injEq, Prod.mk.injEq, exists_eq_left']
  have nonzero : Fintype.card (Block F 2 3) ≠ 0 := Fintype.card_ne_zero
  rw [same, card_perm_apply_mem, card_zero_first, ← Nat.mul_factorial_pred nonzero]
  have pos : 0 < (Fintype.card (Block F 2 3) - 1).factorial := Nat.factorial_pos _
  generalize (Fintype.card (Block F 2 3) - 1).factorial = m at pos
  have : (0 : ℝ) < m := by exact_mod_cast pos
  rw [card_block]
  push_cast
  field_simp
  norm_num

/-- The simulator of the adversary and the verifier, with one restoration a query. -/
noncomputable abbrev simulator (tag : Fin 3 → F) (z : Block F 2 3) :
    CoinRestorer (PermQuery (Block F 2 3)) (Block F 2 3) oneRound
      (((List F × Option (F × F)) × Unit) × List (Block F 2 3 × Block F 2 3)) :=
  sim oneRound roundCodec tag 1 (fun b : (List F × Option (F × F)) × Unit => b.1.2)
    (experiment tag z)

/-- The simulator's probability of `Simulated`, over a uniform permutation and its coins. -/
noncomputable def simScore (tag : Fin 3 → F) (z : Block F 2 3) : ℝ :=
  Interaction.share (fun σ : Perm (Block F 2 3) => PermQuery.answer σ)
    ((simulator tag z).erase [])
    fun _ tr y => Simulated {tag} tag (fun b : (List F × Option (F × F)) × Unit => b.1.2)
      ZeroDrawn (known [] tr) y.1 y.2

/-- **The simulator's counts, from its definition**: at most 3 queries and 3 restorations. -/
theorem sim_counts (tag : Fin 3 → F) (z : Block F 2 3) :
    (simulator tag z).Asks 3 ∧ (simulator tag z).AtMost 3 :=
  ⟨sim_asks oneRound roundCodec tag 1 _ (experiment_queryBound tag z),
    sim_atMost oneRound roundCodec tag 1 _ (experiment_queryBound tag z)⟩

/-- **The simulator has the event with probability at most `3/7`**: each of its tapes gives a
prover of at most three restorations, and the game's bad set has density `1/7`. -/
theorem simScore_le (tag : Fin 3 → F) (z : Block F 2 3) : simScore tag z ≤ 3 / 7 := by
  rw [simScore, ← coinScore_nil_eq_share]
  refine sim_score_le_of_restorers oneRound roundCodec tag {tag} 1 _ ZeroDrawn
    (experiment_queryBound tag z) fun X atMost _ => ?_
  have all : agreeing ([] : List (Block F 2 3 × Block F 2 3)) = univ :=
    filter_true_of_mem fun σ _ => by simp [Agrees]
  have split := Restorer.share_le_add (fun σ : Perm (Block F 2 3) => PermQuery.answer σ) atMost
    (fun a => a.2 ≠ 0) oneRound_avoids oneRound_density (by norm_num)
    (fun _ tr y => Simulated {tag} tag (fun b : (List F × Option (F × F)) × Unit => b.1.2)
      ZeroDrawn (known [] tr) y.1 y.2)
  have never : ∀ σ : Perm (Block F 2 3),
      Interaction.prob (PermQuery.answer σ) (X.erase [])
        (fun tr y => (∀ a, y.2 = some a → a.2 ≠ 0) ∧
          Simulated {tag} tag (fun b : (List F × Option (F × F)) × Unit => b.1.2) ZeroDrawn
            (known [] tr) y.1 y.2) = 0 := fun σ =>
    Interaction.prob_eq_zero _ _ fun tr y both => by
      obtain ⟨inside, ⟨a, result, verdict⟩, ⟨m, zero⟩, -⟩ := both
      obtain rfl : a = (m, 0) := Option.some.inj (verdict.symm.trans zero)
      exact inside (m, 0) result rfl
  refine le_trans (le_of_eq ?_) (split.trans ?_)
  · rw [restorerScore, all, Interaction.share, Fintype.expect_eq_sum_div_card]
  · rw [Interaction.share, Finset.sum_congr rfl fun σ _ => never σ, Finset.sum_const_zero,
      zero_div]
    norm_num

theorem slack_round : 1 ≤ permSlack (Fintype.card (Block F 2 3)) 3 ∧
    permSlack (Fintype.card (Block F 2 3)) 3 ≤ 1001 / 1000 := by
  rw [card_block]
  simp [permSlack, prod_range_succ]
  norm_num

theorem simScore_nonneg (tag : Fin 3 → F) (z : Block F 2 3) : 0 ≤ simScore tag z :=
  by
  rw [simScore, ← coinScore_nil_eq_share]
  exact coinScore_nonneg _ _ _ _

theorem collisions_round :
    ((Duplex.spongeError 1 0 (Fintype.card F ^ 2) (Fintype.card F ^ 3) 3 : ℚ) : ℝ) = 2 / 57 := by
  simp [Duplex.spongeError, ZMod.card]
  norm_num

/-- **The inequality of `compiled_le_sim` at this instance, from the numbers proved without
it.** The event's share is `1/7`. The right side, `permSlack` times the simulator's probability
plus the capacity collisions, is below `1/2`; and with the upper bound `3/7` in place of the
simulator's probability it is at least the share. -/
theorem round_direct (tag : Fin 3 → F) (z : Block F 2 3) :
    permSlack (Fintype.card (Block F 2 3)) 3 * simScore tag z +
          ((Duplex.spongeError 1 0 (Fintype.card F ^ 2) (Fintype.card F ^ 3) 3 : ℚ) : ℝ) <
        1 / 2 ∧
      (1 : ℝ) / 7 ≤ permSlack (Fintype.card (Block F 2 3)) 3 * (3 / 7) +
          ((Duplex.spongeError 1 0 (Fintype.card F ^ 2) (Fintype.card F ^ 3) 3 : ℚ) : ℝ) := by
  have upper := simScore_le tag z
  obtain ⟨least, most⟩ := slack_round
  rw [collisions_round]
  generalize permSlack (Fintype.card (Block F 2 3)) 3 = slack at least most ⊢
  have scaled : slack * simScore tag z ≤ 1001 / 1000 * (3 / 7) :=
    mul_le_mul most upper (simScore_nonneg tag z) (by norm_num)
  constructor
  · calc slack * simScore tag z + 2 / 57 ≤ 1001 / 1000 * (3 / 7) + 2 / 57 := by gcongr
      _ < 1 / 2 := by norm_num
  · calc (1 : ℝ) / 7 ≤ 1 * (3 / 7) + 2 / 57 := by norm_num
      _ ≤ slack * (3 / 7) + 2 / 57 := by gcongr

open Classical in
/-- **`compiled_le_sim` at this instance.** Its hypotheses hold, so the share `1/7` of the event
is at most `permSlack` times the simulator's probability plus the capacity collisions, and the
simulator's probability is at least `1/10`. The lower bound is the theorem's and is not proved
from the simulator's definition. -/
theorem round_sim (tag : Fin 3 → F) (z : Block F 2 3) :
    (1 : ℝ) / 7 ≤ permSlack (Fintype.card (Block F 2 3)) 3 * simScore tag z +
          ((Duplex.spongeError 1 0 (Fintype.card F ^ 2) (Fintype.card F ^ 3) 3 : ℚ) : ℝ) ∧
      1 / 10 ≤ simScore tag z := by
  obtain ⟨-, -, bound⟩ := compiled_le_sim (r := 2) (roots := {tag}) oneRound roundCodec (D := 1)
    (oneRoundCodec_positive 3 (by decide)) oneRound_runs (by decide) (mem_singleton_self tag)
    (adversary_queryBound z) (post := fun _ => OracleComp.pure ()) (P := 0)
    (fun _ => .pure () 0) (by rw [calls_round, ZMod.card]; norm_num)
    (by rw [ZMod.card]; norm_num) ZeroDrawn
  rw [calls_round] at bound
  simp only [Nat.add_zero, card_singleton] at bound
  rw [share_zeroDrawn tag z] at bound
  change 1 / 7 ≤ permSlack (Fintype.card (Block F 2 3)) 3 * simScore tag z + _ at bound
  refine ⟨bound, ?_⟩
  obtain ⟨-, most⟩ := slack_round
  rw [collisions_round] at bound
  generalize permSlack (Fintype.card (Block F 2 3)) 3 = slack at bound most
  have scaled : slack * simScore tag z ≤ 1001 / 1000 * simScore tag z :=
    mul_le_mul_of_nonneg_right most (simScore_nonneg tag z)
  linarith

end ProtogaLattice.Tests.GameCompileSimulatorRound
