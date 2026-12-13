import ProtogaLattice.Proofs.History.Checkpoint.Ideal.DepthSimulation

/-! # A query bound permits accepted producers beyond bounded physical control -/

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
open StageCoinClosureLimit.Code CheckpointPermutation

theorem description_margin :
    440 * (descriptionBits 250 + 2) < Fintype.card Block := by
  rw [CheckpointLambdaUniform.block_card,Params.v1Modulus_eq]
  decide +kernel

variable {b cap : ℕ} (addr : Block) (input : Seed → Word b → Fin 4 → Fin Params.v1Modulus)
  (wire : Trial b cap → List Bool) (read : Trial b cap → List Bool → Option ℕ)

def predictionOf (out : Trial b cap → List Bool) (z : Seed) (t : Word b)
    (r : Word cap) (p : World) :=
  read (z,t,p,r) (out (z,t,p,r))

attribute [local irreducible] agreement family acceptedMass average ProducerBound runCode

theorem control_limit :
    ∃ table : Block → Fin 64,
      let F := family addr table input
      ProducerBound F 65638 ∧ average F acceptedMass = 1 ∧
        ∀ (price : Charge) (out : Trial b cap → List Bool),
          price.control < 2^250 → Nonempty (ObservedMachine price wire out) →
          agreement F (predictionOf read out) < 1/40 := by
  let C := 2^250 - 1
  have fits : C+1 ≤ 2^250 := by unfold C; decide +kernel
  obtain ⟨table,hard⟩ := advice_limit addr input
    (fun code : Program C => predictionOf read (runCode code ∘ wire)) (descriptionBits 250)
    (program_bound C 250 fits (by decide)) description_margin
  refine ⟨table,family_budget addr table input,family_accept addr table input,?_⟩
  rintro price out small ⟨run⟩
  obtain ⟨code,eq⟩ := description run (C := C) (by unfold C; omega)
  have same : runCode code ∘ wire = out := funext eq
  simpa only [same] using hard code

theorem informed (table : Block → Fin 64) :
    agreement (family addr table input)
      (fun _ _ (_ : Unit) p => some (table (p addr)).val) = 1 := by
  unfold agreement
  simp only [family_depth,indicator,ite_true,Fintype.expect_const]

end Depth
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
