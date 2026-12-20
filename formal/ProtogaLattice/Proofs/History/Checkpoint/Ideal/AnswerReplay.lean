import ProtogaLattice.Proofs.History.Checkpoint.Ideal.AnswerCursor
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PrefixReduction

/-! # Replay of the seeded confirmation plan from the observed answer stream -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open SeededRecursiveUpdate (Seed)
open Rows.Sampler (randomWidth confirmedRun confirmedLimit confirmPlan forwardLimit confirmedRate)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable {b : ℕ} (F : Family b) (slack m n N d L B s h ticks : ℕ)
local notation "width" => randomWidth B s h
local notation "observer" => watchConfirmed F slack m n N d L B s h
local notation "entries" => outcome F slack m n N d L B s h ticks
local notation "selector" => takeReport slack m n N d L B s h ticks
local notation "reports" => entriesOf F selector
open PhysicalBitProgram FoldProjectionMachine
open Rows.Sampler (refillWord plan_prefix plan_value)
open CheckpointFullOutput (blockCodec)
open RoK (OracleComp)
local notation "used" => reads F slack m n N d L B s h

noncomputable def answerFrame (x : Trial b width) (payload : List Bool) :=
  frame (used x).1 (frame (used x).2 (seedBits (List.ofFn x.1) ++ List.ofFn x.2.1 ++ payload))

noncomputable def forwardLog (x : Trial b width) :=
  (observer x.1 x.2.1 x.2.2.2).val.trace x.2.2.1

local notation "wrap" => answerFrame F slack m n N d L B s h
local notation "logOf" => forwardLog F slack m n N d L B s h

noncomputable def answerInput (x : Trial b width) :=
  wrap x (Answers.bits blockCodec block_fits (logOf x))

noncomputable def replayPlan (z : Seed) (t : Word b) (g r : List Bool) :=
  let A := F z t
  (fun pair => (⟨A.1,List.ofFn z,pair⟩ : Outcome)) <$>
    confirmPlan A.1 (List.ofFn z) A.2 slack m n N d L B s h (refillWord B s h g r)

local notation "plan" => replayPlan F slack m n N d L B s h

noncomputable def replayAnswers (fuel : ℕ) (xs : List Bool) : Option Outcome := do
  let rest := Split.snd xs
  let ys := Split.snd rest
  let z ← takeSeed ys
  let (t,bs) ← takeWord b (ys.drop 256)
  Answers.play 1024 blockCodec fuel (plan z t (Split.fst xs) (Split.fst rest)) bs

local notation "replay" => replayAnswers F slack m n N d L B s h
local notation "input" => answerInput F slack m n N d L B s h

theorem replay_frame (x : Trial b width) (fuel : ℕ) (ys : List Bool) :
    replay fuel (wrap x ys) = Answers.play 1024 blockCodec fuel (plan x.1 x.2.1 (used x).1 (used x).2) ys := by
  simp only [replayAnswers,answerFrame,List.append_assoc,(seed_prefix x.1 _).1,(seed_prefix x.1 _).2,
    word_prefix,Split.fst_frame,Split.snd_frame,Option.bind_eq_bind,Option.bind_some]

attribute [local irreducible] confirmPlan confirmedRun result refillWord
variable (budget : Guarded F N)
include budget

theorem replay_trace (x : Trial b width) :
    (plan x.1 x.2.1 (used x).1 (used x).2).trace x.2.2.1 = logOf x := by
  obtain ⟨z,t,p,w⟩ := x
  simp only [replayPlan,OracleComp.trace_map,forwardLog,watch_trace F slack m n N d L B s h budget]
  exact (plan_prefix _ _ _ slack m n N d L B s h p w).2

theorem replay_truncated (x : Trial b width) (fuel j : ℕ) (short : j < 1024 * (logOf x).length) :
    replay fuel (wrap x ((Answers.bits blockCodec block_fits (logOf x)).take j)) = none := by
  rw [replay_frame,← replay_trace F slack m n N d L B s h budget x]
  rw [← replay_trace F slack m n N d L B s h budget x] at short
  exact Answers.play_short blockCodec block_fits _ _ _ _ short

variable (enough : confirmedLimit N n L B s h ≤ ticks)
include enough

theorem replay_run (x : Trial b width) : (plan x.1 x.2.1 (used x).1 (used x).2).run x.2.2.1 = entries x := by
  obtain ⟨z,t,p,w⟩ := x
  simp only [replayPlan,OracleComp.run_map,reads,outcome,
    (plan_prefix (F z t).1 (List.ofFn z) (F z t).2 slack m n N d L B s h p w).1,
    plan_value _ _ _ slack m n N d L B s h w p (budget z t) ticks enough]

theorem replay_exact (x : Trial b width) (fuel : ℕ) :
    replay fuel (input x) = if (logOf x).length ≤ fuel then some (entries x) else none := by
  rw [answerInput,replay_frame,← replay_trace F slack m n N d L B s h budget x]
  simpa only [List.append_nil,and_true,replay_run F slack m n N d L B s h ticks budget enough] using
    Answers.play_log blockCodec block_fits (plan x.1 x.2.1 (used x).1 (used x).2) x.2.2.1 fuel []

theorem replay_complete (x : Trial b width) :
    replay (forwardLimit N L s h) (input x) = some (entries x) := by
  rw [replay_exact F slack m n N d L B s h ticks budget enough]
  exact ite_eq_left (CheckpointPermutation.trace_bound _ (observer x.1 x.2.1 x.2.2.2).property)

theorem replay_report :
    packed ∘ reports = (fun xs => ((replay (forwardLimit N L s h) xs).map
      (packed ∘ asEntry)).getD []) ∘ input := by
  funext x
  rw [Function.comp_apply,Function.comp_apply,replay_complete F slack m n N d L B s h ticks budget enough]
  rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
