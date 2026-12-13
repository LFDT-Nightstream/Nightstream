import ProtogaLattice.Proofs.History.Checkpoint.Ideal.DepthControl

/-! # Prediction of the full seeded answer replay includes the accepted row -/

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

namespace Depth
open CheckpointPermutation

def projection (r : Option Outcome) : Option ℕ :=
  r.bind fun e => e.2.2.1.map fun u => u.1.folds

attribute [local irreducible] result confirmedRun answerInput replayAnswers randomWidth
  forwardLimit confirmedLimit Finset.expect family acceptedMass average

variable {b : ℕ} (F : Family b) (slack m n N d L B s h : ℕ)
local notation "width" => randomWidth B s h
local notation "answer" => answerInput F slack m n N d L B s h
local notation "replay" => replayAnswers F slack m n N d L B s h (forwardLimit N L s h)

theorem replay_depth (guard : Guarded F N) (x : Trial b width) :
    projection (replay (answer x)) = depth F x.1 x.2.1 x.2.2.1 := by
  rw [replay_complete F slack m n N d L B s h (confirmedLimit N n L B s h) guard le_rfl]
  rfl

noncomputable def replayAgreement (read : Trial b width → List Bool → Option Outcome)
    (out : Trial b width → List Bool) : ℝ :=
  𝔼 x, indicator (replay (answer x) = read x (out x))

theorem projected (guard : Guarded F N) (read : Trial b width → List Bool → Option Outcome)
    (out : Trial b width → List Bool) :
    replayAgreement F slack m n N d L B s h read out ≤
      agreement F (predictionOf (fun x ys => projection (read x ys)) out) := by
  unfold replayAgreement agreement Trial
  rw [← univ_product_univ,expect_product]
  refine expect_le_expect fun z _ => ?_
  rw [← univ_product_univ,expect_product]
  refine expect_le_expect fun t _ => ?_
  rw [← univ_product_univ,expect_product,expect_comm]
  refine expect_le_expect fun r _ => expect_le_expect fun p _ => win_mono ?_
  intro eq
  exact (replay_depth F slack m n N d L B s h guard (z,t,p,r)).symm.trans (congrArg projection eq)

theorem replay_limit (addr : Block) (input : Seed → Word b → Fin 4 → Fin Params.v1Modulus)
    (wire : Trial b width → List Bool) (read : Trial b width → List Bool → Option Outcome) :
    ∃ table : Block → Fin 64,
      let A := family addr table input
      ProducerBound A 65638 ∧ average A acceptedMass = 1 ∧
        ∀ (price : Charge) (out : Trial b width → List Bool),
          price.control < 2^250 → Nonempty (ObservedMachine price wire out) →
          replayAgreement A slack m n (2^20) d L B s h read out < 1/40 := by
  obtain ⟨table,budget,accept,hard⟩ := control_limit addr input wire (fun x ys => projection (read x ys))
  refine ⟨table,budget,accept,fun price out small run => ?_⟩
  exact (projected _ slack m n (2^20) d L B s h (family_guard addr table input) read out).trans_lt
    (hard price out small run)

end Depth
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
