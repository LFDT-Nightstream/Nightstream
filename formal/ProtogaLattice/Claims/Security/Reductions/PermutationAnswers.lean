import ProtogaLattice.Proofs.History.Checkpoint.Ideal.AnswerReduction

/-! # Replay of generated observations with one answer per forward call -/

namespace ProtogaLattice.Claims.Security
open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Lazy Lazy.Delivery
open Lazy.Delivery.Confirmed (prefixInput outcome openings prefixMean PrefixBound
  answerInput answerFrame answerMean forwardLog replayAnswers answerReport answerOpenings withAnswers)
open Rows.Sampler (randomWidth confirmedLimit forwardLimit)
open SeededRecursiveUpdate (Seed)
open CheckpointFullOutput (blockCodec)
open PhysicalBitProgram PhysicalRecursiveStage AdaptiveChildStage
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] readerProfile scoreBits prefixInput answerInput answerReport answerOpenings
  acceptedMass openings average prefixMean answerMean randomWidth forwardLimit confirmedLimit
set_option maxRecDepth 8192

section
variable {b : ℕ} (F : Family b) (slack m n N d L B s h ticks : ℕ)

theorem permutation_answers_saved (x : Trial b (randomWidth B s h)) :
    (answerInput F slack m n N d L B s h x).length +
      1024 * (forwardLog F slack m n N d L B s h x).length =
      (prefixInput F slack m n N d L B s h x).length :=
  Confirmed.answer_size F slack m n N d L B s h x

theorem permutation_answers_machine {U V : ℕ} (source : prefixMean F slack m n N d L B s h ≤ U)
    (target : answerMean F slack m n N d L B s h ≤ V) :
    Nonempty (ObservedMachine ⟨3*b+6950,U+V+2⟩
      (prefixInput F slack m n N d L B s h) (answerInput F slack m n N d L B s h)) :=
  Confirmed.answer_machine F slack m n N d L B s h source target

theorem permutation_answers_exact (budget : Guarded F N) (enough : confirmedLimit N n L B s h ≤ ticks)
    (x : Trial b (randomWidth B s h)) (fuel : ℕ) :
    replayAnswers F slack m n N d L B s h fuel (answerInput F slack m n N d L B s h x) =
      if (forwardLog F slack m n N d L B s h x).length ≤ fuel then
        some (outcome F slack m n N d L B s h ticks x) else none :=
  Confirmed.replay_exact F slack m n N d L B s h ticks budget enough x fuel

theorem permutation_answers_truncated (budget : Guarded F N)
    (x : Trial b (randomWidth B s h)) (fuel j : ℕ)
    (short : j < 1024 * (forwardLog F slack m n N d L B s h x).length) :
    replayAnswers F slack m n N d L B s h fuel (answerFrame F slack m n N d L B s h x
      ((Answers.bits blockCodec block_fits (forwardLog F slack m n N d L B s h x)).take j)) = none :=
  Confirmed.replay_truncated F slack m n N d L B s h budget x fuel j short

theorem permutation_answers_complete (budget : Guarded F N) (enough : confirmedLimit N n L B s h ≤ ticks)
    (x : Trial b (randomWidth B s h)) :
    replayAnswers F slack m n N d L B s h (forwardLimit N L s h) (answerInput F slack m n N d L B s h x) =
      some (outcome F slack m n N d L B s h ticks x) :=
  Confirmed.replay_complete F slack m n N d L B s h ticks budget enough x

theorem permutation_answers_rate (budget : Guarded F N) (enough : confirmedLimit N n L B s h ≤ ticks) :
    answerOpenings F slack m n N d L B s h = openings F slack m n N d L B s h ticks :=
  Confirmed.answer_rate F slack m n N d L B s h ticks budget enough

end

section
variable {b : ℕ} (F : Family b) (budget : ProducerBound F 978961)
include budget

theorem permutation_answers_short_mean :
    answerMean F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) < b + (2:ℝ)^54 :=
  Confirmed.short_answer_mean F budget

theorem permutation_answers_short_reduction {p : Charge} {ε δ : ℝ}
    (run : ObservedMachine p (answerInput F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32))
      (answerReport F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) ∘
        answerInput F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)))
    (sis : PrefixBound F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
      (readerProfile (withAnswers b (b+2^55) (b+2^54) p) kernelReader) VectorWin ε)
    (hash : PrefixBound F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
      (readerProfile (withAnswers b (b+2^55) (b+2^54) p) digestReader) DigestWin δ) :
    average F acceptedMass - 3/2000 - ε - δ ≤
      answerOpenings F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) :=
  Confirmed.short_answer_reduction F budget run sis hash

theorem permutation_answers_long_mean :
    answerMean F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) < b + (2:ℝ)^55 :=
  Confirmed.long_answer_mean F budget

theorem permutation_answers_long_reduction {p : Charge} {ε δ : ℝ}
    (run : ObservedMachine p (answerInput F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136))
      (answerReport F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) ∘
        answerInput F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)))
    (sis : PrefixBound F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
      (readerProfile (withAnswers b (b+2^55) (b+2^55) p) kernelReader) VectorWin ε)
    (hash : PrefixBound F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
      (readerProfile (withAnswers b (b+2^55) (b+2^55) p) digestReader) DigestWin δ) :
    average F acceptedMass - 1/2^100 - ε - δ ≤
      answerOpenings F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) :=
  Confirmed.long_answer_reduction F budget run sis hash

end

theorem permutation_answers_reference {b : ℕ} (choice : Seed → Word b → Fin 4 → Fin Params.v1Modulus)
    (i : ℕ) (hi : i < 64) :
    let A := HistoryHonest.afterSetup choice i
    ProducerBound A 978961 ∧ average A acceptedMass = 1 ∧
      1 - 3/2000 < answerOpenings A 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) ∧
      1 - 1/2^100 < answerOpenings A 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) :=
  Confirmed.answer_reference choice i hi

end ProtogaLattice.Claims.Security
