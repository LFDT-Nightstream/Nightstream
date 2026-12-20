import ProtogaLattice.Proofs.History.Checkpoint.Honest.Accepted
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.FirstFile

/-! # First honest state of the v1 reference chain under its actual guarded budget -/

namespace ProtogaLattice.Exec.IVC.HistoryHonest
open Circuit AdaptiveFoldGame Kind14Verifier CheckpointBlockWork CheckpointBlockExposure
  CheckpointVerifierBudget InteractiveGame.Checkpoint.Ideal.Byte
open CheckpointBlockChosen (World)
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (ps : (a.lane seed).ProverState)

theorem calls :
    MixedBound (CheckpointPermutation.guard a seed (verified a seed (producer a seed ps))) 135252 := by
  have w : (a.lane seed).dk.cs.w = 4 := rfl
  have bound := guarded a seed ps
  simp only [rowCost,w] at bound
  exact bound

theorem profile_budget :
    MixedBound (CheckpointPermutation.guard a seed (verified a seed (producer a seed ps))) (2^20) :=
  monoBudget _ (calls a seed ps) (by decide)

variable (salt : Fin 32 → UInt8) (x : Fin 4 → Fin Params.v1Modulus)
local notation "s" => List.ofFn salt
local notation "K" => Application.lane reference s

def initialState : (K).ProverState :=
  (K).proveStep (v1LaneLayout reference.room s reference.block reference.spans)
    x 0 ((K).startState x) (chainApp.witness x)

theorem initial_honest :
    LaneIVC.Honest Params.nega64ChallengeSet x 1 (initialState salt x) := by
  have enc := (laneFprime_v1_encodes reference.room s reference.block reference.spans
    reference.fits chainApp.block.fitsSpans_fields).2.2
  exact LaneIVC.proveStep_zero_honest (X := K) (le_refl 2) Params.nega64ChallengeSet
    (v1LaneLayout reference.room s reference.block reference.spans) enc x
    (chainApp.witness x) (chainApp.block_complete x).1

noncomputable def referenceProducer := producer reference s (initialState salt x)

theorem first_accept (p : World) :
    (result (referenceProducer salt x) (environment reference s p)).isSome = true := by
  unfold referenceProducer
  rw [result_eq reference s _ x 1 (initial_honest salt x) le_rfl (by decide)]
  rfl

end ProtogaLattice.Exec.IVC.HistoryHonest
