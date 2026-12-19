import ProtogaLattice.Proofs.History.Checkpoint.Ideal.AnswerMachine
import ProtogaLattice.Proofs.History.Checkpoint.Honest.ConfirmFamily

/-! # Opening rates of ordered replay and reductions with the charged input conversion -/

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

open PhysicalBitProgram PhysicalRecursiveStage AdaptiveChildStage
variable {b : ℕ} (F : Family b) (slack m n N d L B s h ticks : ℕ)
local notation "input" => answerInput F slack m n N d L B s h
local notation "replay" => replayAnswers F slack m n N d L B s h (forwardLimit N L s h)

def returnsPair : Option Outcome → Prop
  | none => False
  | some r => Opens r.2.2.1 (witnesses (r.2.2.2.map Prod.snd))

noncomputable def answerOpenings :=
  𝔼 z, 𝔼 t, 𝔼 p : World, 𝔼 w, indicator (returnsPair (replay (input (z,t,p,w))))

noncomputable def answerReport (xs : List Bool) :=
  ((replay xs).map (packed ∘ asEntry)).getD []

attribute [local irreducible] result confirmedRun Finset.expect

theorem answer_rate (budget : Guarded F N) (enough : confirmedLimit N n L B s h ≤ ticks) :
    answerOpenings F slack m n N d L B s h = openings F slack m n N d L B s h ticks := by
  simp only [answerOpenings,replay_complete F slack m n N d L B s h ticks budget enough]
  rfl

theorem answer_report (budget : Guarded F N) (enough : confirmedLimit N n L B s h ≤ ticks) :
    answerReport F slack m n N d L B s h ∘ input =
      packed ∘ entriesOf F (takeReport slack m n N d L B s h ticks) :=
  (replay_report F slack m n N d L B s h ticks budget enough).symm

attribute [local irreducible] readerProfile scoreBits prefixInput answerInput answerReport answerOpenings
  openings acceptedMass average PrefixBound randomWidth forwardLimit confirmedLimit
set_option maxRecDepth 8192

section
variable (budget : ProducerBound F 978961)
include budget

theorem short_answer_mean :
    answerMean F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) < b + (2:ℝ)^54 := by
  exact (answer_mean F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
    (guarded F budget) (by decide +kernel) (by decide +kernel)).trans_lt
    (add_lt_add_right answer_costs.1 _)

theorem short_answer_reduction {p : Charge} {ε δ : ℝ}
    (run : ObservedMachine p (answerInput F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32))
      (answerReport F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) ∘
        answerInput F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)))
    (sis : PrefixBound F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
      (readerProfile (withAnswers b (b+2^55) (b+2^54) p) kernelReader) VectorWin ε)
    (hash : PrefixBound F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
      (readerProfile (withAnswers b (b+2^55) (b+2^54) p) digestReader) DigestWin δ) :
    average F acceptedMass - 3/2000 - ε - δ ≤
      answerOpenings F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) := by
  rw [answer_rate F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^68)
    (guarded F budget) Rows.Sampler.observed_limits.2.1.le]
  rw [answer_report F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^68)
    (guarded F budget) Rows.Sampler.observed_limits.2.1.le] at run
  obtain ⟨full⟩ := from_answers F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
    (U := b+2^55) (V := b+2^54) (by simpa only [Nat.cast_add,Nat.cast_pow,Nat.cast_ofNat] using (short_prefix_mean F budget).le)
    (by simpa only [Nat.cast_add,Nat.cast_pow,Nat.cast_ofNat] using (short_answer_mean F budget).le) run
  exact short_prefix_reduction F budget full sis hash

theorem long_answer_mean :
    answerMean F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) < b + (2:ℝ)^55 := by
  exact (answer_mean F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
    (guarded F budget) (by decide +kernel) (by decide +kernel)).trans_lt
    (add_lt_add_right answer_costs.2 _)

theorem long_answer_reduction {p : Charge} {ε δ : ℝ}
    (run : ObservedMachine p (answerInput F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136))
      (answerReport F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) ∘
        answerInput F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)))
    (sis : PrefixBound F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
      (readerProfile (withAnswers b (b+2^55) (b+2^55) p) kernelReader) VectorWin ε)
    (hash : PrefixBound F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
      (readerProfile (withAnswers b (b+2^55) (b+2^55) p) digestReader) DigestWin δ) :
    average F acceptedMass - 1/2^100 - ε - δ ≤
      answerOpenings F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) := by
  rw [answer_rate F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^161)
    (guarded F budget) HistoryHonest.confirmed_limits.1.le]
  rw [answer_report F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^161)
    (guarded F budget) HistoryHonest.confirmed_limits.1.le] at run
  obtain ⟨full⟩ := from_answers F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
    (U := b+2^55) (V := b+2^55) (by simpa only [Nat.cast_add,Nat.cast_pow,Nat.cast_ofNat] using (long_prefix_mean F budget).le)
    (by simpa only [Nat.cast_add,Nat.cast_pow,Nat.cast_ofNat] using (long_answer_mean F budget).le) run
  exact long_prefix_reduction F budget full sis hash

end

theorem answer_reference (choice : Seed → Word b → Fin 4 → Fin Params.v1Modulus)
    (i : ℕ) (hi : i < 64) :
    let A := HistoryHonest.afterSetup choice i
    ProducerBound A 978961 ∧ average A acceptedMass = 1 ∧
      1 - 3/2000 < answerOpenings A 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) ∧
      1 - 1/2^100 < answerOpenings A 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) := by
  obtain ⟨g,a,r,t⟩ := HistoryHonest.setup_reference choice i hi
  exact ⟨g,a,r.trans_eq (answer_rate _ _ _ _ _ _ _ _ _ _ _ (guarded _ g) Rows.Sampler.observed_limits.2.1.le).symm,
    t.trans_eq (answer_rate _ _ _ _ _ _ _ _ _ _ _ (guarded _ g) HistoryHonest.confirmed_limits.1.le).symm⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
