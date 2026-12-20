import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReportExamples

/-! # Report production, retained control and conditional opening rates -/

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

open Confirmed
attribute [local irreducible] reporterCharge PrefixBound indexedOpenings

section
variable {τ : Type} [Fintype τ] (input : τ → List Bool) (out : List Bool → List Bool)

theorem permutation_reporter_control :
    Residual.control input out ≤ 15 + 5 * (∑ xs ∈ Residual.support input out, (xs.length+1)) +
      ∑ xs ∈ Residual.support input out, (out xs).length :=
  Residual.control_bound input out

theorem permutation_reporter_payload :
    ∑ ys ∈ Finset.univ.image (out ∘ input), ys.length ≤ Residual.control input out :=
  Residual.payload_floor input out

theorem permutation_reporter_copy (k : ℕ) :
    2^k * k ≤ Residual.control (List.ofFn : Word k → List Bool) id :=
  Confirmed.copy_floor k

end

section
variable {b : ℕ} (F : Family b) (slack m n N d L B s h : ℕ)

theorem permutation_reporter_packed {V : ℕ} (target : answerMean F slack m n N d L B s h ≤ V) :
    Nonempty (ObservedMachine ⟨Residual.control (answerInput F slack m n N d L B s h)
      (answerReport F slack m n N d L B s h),V+1⟩ (answerInput F slack m n N d L B s h)
      (answerReport F slack m n N d L B s h ∘ answerInput F slack m n N d L B s h)) :=
  Confirmed.packed_machine F slack m n N d L B s h target

theorem permutation_reporter_price (U V : ℕ) :
    reporterCharge F slack m n N d L B s h U V =
      ⟨3*b+6993+Residual.control (answerInput F slack m n N d L B s h)
        (gameAnswer F slack m n N d L B s h),U+4*V+7⟩ :=
  Confirmed.reporter_price F slack m n N d L B s h U V

theorem permutation_reporter_machine {U V : ℕ} (source : prefixMean F slack m n N d L B s h ≤ U)
    (target : answerMean F slack m n N d L B s h ≤ V) (budget : Guarded F N) :
    Nonempty (ObservedMachine (reporterCharge F slack m n N d L B s h U V)
      (prefixInput F slack m n N d L B s h)
      (gameBits ∘ entriesOf F (takeReport slack m n N d L B s h (confirmedLimit N n L B s h)))) :=
  Confirmed.game_produced F slack m n N d L B s h source target budget

theorem permutation_reporter_reference (choice : Seed → Word b → Fin 4 → Fin Params.v1Modulus)
    (i m n d L B h U V : ℕ) :
    reporterCharge (HistoryHonest.afterSetup choice i) 16 m n (2^20) d L B 16 h U V =
      ⟨3*b+7008,U+4*V+7⟩ :=
  Confirmed.reference_price choice i m n d L B h U V

end

section
variable {b : ℕ} (F : Family b) (budget : ProducerBound F 978961)
include budget

theorem permutation_reporter_short {ε δ : ℝ}
    (sis : PrefixBound F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
      (reporterCharge F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (b+2^55) (b+2^54)) VectorWin ε)
    (hash : PrefixBound F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
      (reporterCharge F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (b+2^55) (b+2^54)) DigestWin δ) :
    average F acceptedMass - 3/2000 - ε - δ ≤
      indexedOpenings F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^69) :=
  Confirmed.short_reporter F budget sis hash

theorem permutation_reporter_long {ε δ : ℝ}
    (sis : PrefixBound F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
      (reporterCharge F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (b+2^55) (b+2^55)) VectorWin ε)
    (hash : PrefixBound F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
      (reporterCharge F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (b+2^55) (b+2^55)) DigestWin δ) :
    average F acceptedMass - 1/2^100 - ε - δ ≤
      indexedOpenings F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^165) :=
  Confirmed.long_reporter F budget sis hash

end
end ProtogaLattice.Claims.Security
