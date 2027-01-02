import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.SimSound
import tests.Compression.GameCompile

/-!
# The simulator's bound at a game of one challenge

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.
`Game.compiled_le_sim` (`Proofs.Transcript.Duplex.GameCompile.SimSound`) at a game over `ZMod 7`
whose verifier draws one element, with the bad set `{0}`, compiled over a sponge of rate 2 and
capacity 2, against the adversary that makes no query and sends the empty proof. The event is
that the verifier accepts with the bad challenge.

* `oneDraw`, `oneDrawCodec`, `calls_oneDraw`, `verdict_oneDraw`: the game, its codec, the
  verifier's one call, and its result: the first element of the permutation's answer at the
  first state.
* `card_perm_apply_mem`, `share_zeroDrawn`: the event has a `1/7` share of the permutations.
* `simScore_le`: the simulator has `Simulated` with probability at most `1/7`.
* `oneDraw_sim`: **the bound is not vacuous.** The simulator asks at most one query and
  restores at most once, its probability is at least `17/168`, and the bound that
  `compiled_le_sim` gives is at most `31/168`.
  The lower bound is the theorem's and is not proved from the simulator's definition;
  `tests/Compression/GameCompileSimulatorRound.lean` separates what is proved without the
  theorem, at a game with a message and an adversary that queries.
* `not_simulatorBound_pure`: **`SimulatorBound` fails without the hypothesis on the verdict**, at
  the computation of no query that claims a verdict.
-/

namespace ProtogaLattice.Tests.GameCompileSimulator

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.Compression ProtogaLattice.Compression.Game
open ProtogaLattice.Tests.GameCompile

/-- The verifier draws one element, and zero is the bad challenge. -/
def oneDraw : Game F := .draw F {0} fun c => .pure c

/-- The challenge is the one element squeezed. -/
def oneDrawCodec : Codec F oneDraw :=
  show (l : ℕ) × {dec : (Fin l → F) → F // Regular dec} × (∀ c : F, Codec F (Game.pure c)) from
    ⟨1, ⟨fun w => w 0, regular_eval 0⟩, fun _ => ()⟩

theorem oneDrawCodec_positive : Codec.Positive oneDraw oneDrawCodec :=
  ⟨Nat.one_pos, fun _ => trivial⟩

theorem oneDraw_runs : RunsLe 1 oneDraw 0 :=
  ⟨Nat.one_pos, fun _ => trivial⟩

theorem oneDraw_avoids : oneDraw.Avoids fun a => a ≠ 0 :=
  fun c notBad => show c ≠ 0 by simpa using notBad

theorem oneDraw_density : oneDraw.DensityLe (1 / 7) :=
  ⟨by simp [ZMod.card], fun _ => trivial⟩

theorem calls_oneDraw : calls oneDraw oneDrawCodec 2 = 1 := by
  simp [calls, Codec.callsFrom, oneDraw, oneDrawCodec, ciSup_const, Duplex.squeezeCalls,
    Duplex.succPos]

/-- The adversary that sends the empty proof, and the verifier. -/
noncomputable abbrev experiment (tag : Fin 2 → F) :
    OracleComp (PermQuery (Block F 2 2)) (Block F 2 2) ((List F × Option F) × Unit) :=
  compiledThen oneDraw tag oneDrawCodec (.pure []) fun _ => OracleComp.pure ()

/-- The verifier's result is the first element of the answer at the first state. -/
theorem verdict_oneDraw (tag : Fin 2 → F) (σ : Perm (Block F 2 2)) :
    ((experiment tag).run (PermQuery.answer σ)).1.2 = some ((σ (0, tag)).1 0) := by
  rw [experiment, run_compiledThen, run_compiledExperiment]
  simp [compiledVerify, oneDraw, oneDrawCodec, compiledRun, OracleComp.run_mapQuery,
    OracleComp.run_bind, Duplex.squeeze, Duplex.squeezeOne, Duplex.init, Duplex.readAt, vecOf,
    OracleComp.ask]
  rfl

/-- The verifier accepts with the bad challenge. -/
def ZeroDrawn (b : (List F × Option F) × Unit) (_ : List (Block F 2 2 × Block F 2 2)) : Prop :=
  b.1.2 = some 0

/-- The permutations that send a state into a set are that set's share of them. -/
theorem card_perm_apply_mem {S : Type} [Fintype S] [DecidableEq S] (x : S) (T : Finset S) :
    #{σ : Perm S | σ x ∈ T} = #T * (Fintype.card S - 1).factorial := by
  have split := card_eq_sum_card_fiberwise (s := ({σ : Perm S | σ x ∈ T} : Finset (Perm S)))
    (t := T) (f := fun σ : Perm S => σ x) fun σ hσ => by simpa using hσ
  rw [split]
  have each : ∀ u ∈ T, #{σ ∈ ({σ : Perm S | σ x ∈ T} : Finset (Perm S)) | σ x = u} =
      (Fintype.card S - 1).factorial := by
    intro u hu
    have agrees : Agrees (Equiv.swap x u) [(x, u)] := by simp [Agrees]
    have count := card_agrees agrees
    simp only [dom, List.map_cons, List.map_nil, List.toFinset_cons, List.toFinset_nil,
      insert_empty_eq, card_singleton] at count
    rw [← count]
    congr 1
    ext σ
    simp only [mem_filter, mem_univ, true_and, Agrees, List.mem_singleton, forall_eq]
    exact ⟨fun both => both.2, fun same => ⟨same ▸ hu, same⟩⟩
  rw [sum_congr rfl each, sum_const, smul_eq_mul]

theorem regular_first : Regular fun u : Block F 2 2 => u.1 0 := by
  intro a b
  refine Nat.card_congr ⟨fun w => ⟨(Function.update w.1.1 0 b, w.1.2), by simp⟩,
    fun w => ⟨(Function.update w.1.1 0 a, w.1.2), by simp⟩, fun w => ?_, fun w => ?_⟩
  · obtain ⟨w, rfl⟩ := w
    simp
  · obtain ⟨w, rfl⟩ := w
    simp

theorem card_zero_first : #{u : Block F 2 2 | u.1 0 = 0} = 343 := by
  have mean := expect_comp_of_regular regular_first fun c : F => if c = 0 then (1 : ℝ) else 0
  rw [Fintype.expect_eq_sum_div_card, Fintype.expect_eq_sum_div_card, sum_boole, card_block,
    sum_ite_eq' univ (0 : F), ZMod.card] at mean
  have count : (#{u : Block F 2 2 | u.1 0 = 0} : ℝ) = 343 := by
    simp only [mem_univ, ↓reduceIte] at mean
    linarith [(div_eq_div_iff (by norm_num) (by norm_num)).mp mean]
  exact_mod_cast count

open Classical in
/-- **The event has a `1/7` share**: the verifier accepts with the bad challenge on the
permutations whose answer at the first state starts with zero. -/
theorem share_zeroDrawn (tag : Fin 2 → F) :
    (#{σ : Perm (Block F 2 2) | ((experiment tag).run (PermQuery.answer σ)).1.2.isSome ∧
        ZeroDrawn ((experiment tag).run (PermQuery.answer σ))
          (known [] ((experiment tag).trace (PermQuery.answer σ)))} : ℝ) /
      (Fintype.card (Block F 2 2)).factorial = 1 / 7 := by
  have same : #{σ : Perm (Block F 2 2) | ((experiment tag).run (PermQuery.answer σ)).1.2.isSome ∧
        ZeroDrawn ((experiment tag).run (PermQuery.answer σ))
          (known [] ((experiment tag).trace (PermQuery.answer σ)))} =
      #{σ : Perm (Block F 2 2) | σ (0, tag) ∈ ({u : Block F 2 2 | u.1 0 = 0} : Finset _)} := by
    refine congrArg Finset.card (Finset.ext fun σ => ?_)
    simp only [mem_filter, mem_univ, true_and, ZeroDrawn, verdict_oneDraw, Option.isSome_some,
      Option.some.injEq]
  have nonzero : Fintype.card (Block F 2 2) ≠ 0 := Fintype.card_ne_zero
  rw [same, card_perm_apply_mem, card_zero_first, ← Nat.mul_factorial_pred nonzero]
  have pos : 0 < (Fintype.card (Block F 2 2) - 1).factorial := Nat.factorial_pos _
  generalize (Fintype.card (Block F 2 2) - 1).factorial = m at pos
  have : (0 : ℝ) < m := by exact_mod_cast pos
  rw [card_block]
  push_cast
  field_simp
  norm_num

/-- The simulator's probability of `Simulated`, over a uniform permutation and its coins. -/
noncomputable def simScore (tag : Fin 2 → F) : ℝ :=
  Interaction.share (fun σ : Perm (Block F 2 2) => PermQuery.answer σ)
    ((sim oneDraw oneDrawCodec tag 1 (fun b : (List F × Option F) × Unit => b.1.2)
      (experiment tag)).erase [])
    fun _ tr y => Simulated {tag} tag (fun b : (List F × Option F) × Unit => b.1.2) ZeroDrawn
      (known [] tr) y.1 y.2

/-- **The simulator has the event with probability at most `1/7`**: each of its tapes gives a
prover of one restoration, and the game's bad set has density `1/7`. -/
theorem simScore_le (tag : Fin 2 → F) : simScore tag ≤ 1 / 7 := by
  have queries : (experiment tag).QueryBound 1 := by
    have bound := compiledThen_queryBound (r := 2) oneDraw tag oneDrawCodec
      (A := .pure []) (.pure [] 0) (post := fun _ => OracleComp.pure ()) (P := 0)
      fun _ => .pure () 0
    rwa [calls_oneDraw] at bound
  rw [simScore, ← coinScore_nil_eq_share]
  refine sim_score_le_of_restorers oneDraw oneDrawCodec tag {tag} 1 _ ZeroDrawn queries
    fun X atMost _ => ?_
  have all : agreeing ([] : List (Block F 2 2 × Block F 2 2)) = univ :=
    filter_true_of_mem fun σ _ => by simp [Agrees]
  have split := Restorer.share_le_add (fun σ : Perm (Block F 2 2) => PermQuery.answer σ) atMost
    (fun a => a ≠ 0) oneDraw_avoids oneDraw_density (by norm_num)
    (fun _ tr y => Simulated {tag} tag (fun b : (List F × Option F) × Unit => b.1.2) ZeroDrawn
      (known [] tr) y.1 y.2)
  have never : ∀ σ : Perm (Block F 2 2),
      Interaction.prob (PermQuery.answer σ) (X.erase [])
        (fun tr y => (∀ a, y.2 = some a → a ≠ 0) ∧
          Simulated {tag} tag (fun b : (List F × Option F) × Unit => b.1.2) ZeroDrawn
            (known [] tr) y.1 y.2) = 0 := fun σ =>
    Interaction.prob_eq_zero _ _ fun tr y both => by
      obtain ⟨inside, ⟨a, result, verdict⟩, zero, -⟩ := both
      obtain rfl : a = 0 := Option.some.inj (verdict.symm.trans zero)
      exact inside 0 result rfl
  refine le_trans (le_of_eq ?_) (split.trans ?_)
  · rw [restorerScore, all, Interaction.share, Fintype.expect_eq_sum_div_card]
  · rw [Interaction.share, Finset.sum_congr rfl fun σ _ => never σ, Finset.sum_const_zero,
      zero_div]
    norm_num

open Classical in
/-- **The bound is not vacuous.** At this game the simulator of the adversary that sends the
empty proof asks at most one query and restores at most once; its probability of `Simulated` is
at least `17/168`; and the bound of `compiled_le_sim`, `permSlack` times that probability plus
the capacity collisions, is at most `31/168`. -/
theorem oneDraw_sim (tag : Fin 2 → F) :
    (sim oneDraw oneDrawCodec tag 1 (fun b : (List F × Option F) × Unit => b.1.2)
        (experiment tag)).Asks 1 ∧
      (sim oneDraw oneDrawCodec tag 1 (fun b : (List F × Option F) × Unit => b.1.2)
        (experiment tag)).AtMost 1 ∧
      17 / 168 ≤ simScore tag ∧
      permSlack (Fintype.card (Block F 2 2)) 1 * simScore tag +
          ((Duplex.spongeError 1 0 (Fintype.card F ^ 2) (Fintype.card F ^ 2) 1 : ℚ) : ℝ) ≤
        31 / 168 := by
  obtain ⟨asks, atMost, bound⟩ := compiled_le_sim (r := 2) (roots := {tag}) oneDraw oneDrawCodec
    (D := 1) oneDrawCodec_positive oneDraw_runs (by decide) (mem_singleton_self tag)
    (A := .pure []) (.pure [] 0) (post := fun _ => OracleComp.pure ()) (P := 0)
    (fun _ => .pure () 0) (by rw [calls_oneDraw, ZMod.card]; decide) (by rw [ZMod.card]; decide)
    ZeroDrawn
  rw [calls_oneDraw] at asks atMost bound
  have share := share_zeroDrawn tag
  have upper := simScore_le tag
  have slack : permSlack (Fintype.card (Block F 2 2)) 1 = 1 := by
    simp [permSlack]
  have collisions : ((Duplex.spongeError 1 0 (Fintype.card F ^ 2) (Fintype.card F ^ 2) 1 : ℚ) :
      ℝ) = 1 / 24 := by
    simp [Duplex.spongeError, ZMod.card]
    norm_num
  simp only [Nat.zero_add, Nat.add_zero, card_singleton, Nat.mul_one] at asks atMost bound
  rw [slack, collisions, one_mul] at bound ⊢
  rw [experiment] at share
  rw [share] at bound
  change 1 / 7 ≤ simScore tag + 1 / 24 at bound
  exact ⟨asks, atMost, by linarith, by linarith⟩

/-- With no draw answered, no path of the game has a result. -/
theorem walk_nil_oneDraw (p : Pos oneDraw) : walk [] oneDraw p = none := by
  rcases p with _ | ⟨c, p⟩ <;> simp [oneDraw, walk]

theorem card_filter_all {S : Type} [Fintype S] (p : S → Prop) (dec : DecidablePred p)
    (all : ∀ x, p x) : #(@Finset.filter S p dec univ) = Fintype.card S := by
  rw [filter_true_of_mem fun x _ => all x, card_univ]

/-- **`SimulatorBound` needs the verdict to be the compiled verifier's.** The computation that
asks nothing and claims the verdict `1` has a verdict on every permutation, and its simulator
restores nowhere, so its path has no result and its probability of `Simulated` is zero. -/
theorem not_simulatorBound_pure (tag : Fin 2 → F) :
    ¬ SimulatorBound (r := 2) oneDraw oneDrawCodec tag {tag} 1 (fun _ : Unit => some (1 : F))
      (fun _ _ => True) (.pure ()) 0 := by
  intro bound
  have zero : coinScore (Simulated ({tag} : Finset (Fin 2 → F)) tag (fun _ : Unit => some (1 : F))
      fun _ _ => True) [] []
      (sim (r := 2) oneDraw oneDrawCodec tag 1 (fun _ : Unit => some (1 : F)) (.pure ())) = 0 := by
    rw [coinScore]
    refine Finset.expect_eq_zero fun σ _ => ?_
    simp only [sim, simFrom, CoinRestorer.erase, Interaction.prob]
    refine ite_eq_right fun holds => ?_
    obtain ⟨⟨a, result, -⟩, -⟩ := holds
    rw [walk_nil_oneDraw] at result
    exact Option.some_ne_none a result.symm
  have none : ((Duplex.spongeError (#({tag} : Finset (Fin 2 → F))) 0 (Fintype.card F ^ 2)
      (Fintype.card F ^ 2) 0 : ℚ) : ℝ) = 0 := by
    simp [Duplex.spongeError]
  unfold SimulatorBound at bound
  rw [zero, none, mul_zero, add_zero] at bound
  rw [card_filter_all _ _ fun σ => ⟨rfl, trivial⟩, Fintype.card_perm,
    div_self (Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero _))] at bound
  exact absurd bound (by norm_num)

end ProtogaLattice.Tests.GameCompileSimulator

#audit_axioms ProtogaLattice.Tests.GameCompileSimulator.oneDrawCodec_positive
#audit_axioms ProtogaLattice.Tests.GameCompileSimulator.oneDraw_runs
#audit_axioms ProtogaLattice.Tests.GameCompileSimulator.oneDraw_avoids
#audit_axioms ProtogaLattice.Tests.GameCompileSimulator.oneDraw_density
#audit_axioms ProtogaLattice.Tests.GameCompileSimulator.calls_oneDraw
#audit_axioms ProtogaLattice.Tests.GameCompileSimulator.verdict_oneDraw
#audit_axioms ProtogaLattice.Tests.GameCompileSimulator.card_perm_apply_mem
#audit_axioms ProtogaLattice.Tests.GameCompileSimulator.regular_first
#audit_axioms ProtogaLattice.Tests.GameCompileSimulator.card_zero_first
#audit_axioms ProtogaLattice.Tests.GameCompileSimulator.share_zeroDrawn
#audit_axioms ProtogaLattice.Tests.GameCompileSimulator.simScore_le
#audit_axioms ProtogaLattice.Tests.GameCompileSimulator.oneDraw_sim
#audit_axioms ProtogaLattice.Tests.GameCompileSimulator.walk_nil_oneDraw
#audit_axioms ProtogaLattice.Tests.GameCompileSimulator.card_filter_all
#audit_axioms ProtogaLattice.Tests.GameCompileSimulator.not_simulatorBound_pure
