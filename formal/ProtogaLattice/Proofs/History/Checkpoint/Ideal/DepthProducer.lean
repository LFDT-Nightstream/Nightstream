import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReportExamples

/-! # Choosing an accepted reference depth with one additional block call -/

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
open HistoryHonest CheckpointPermutation CheckpointVerifierBudget
open _root_.OracleComp _root_.OracleSpec
variable (addr : Block) (select : Block → Fin 64)
variable (z : Seed) (x : Fin 4 → Fin Params.v1Modulus)
local notation "a" => Kind14Verifier.reference
local notation "s" => List.ofFn z
attribute [local irreducible] result stateAfter producer response

noncomputable def branch : Producer a s :=
  liftM (Mixed.query (.inr addr)) >>= fun y => producer a s (stateAfter z x (select y).val)

theorem budget : MixedBound (branch addr select z x) 65638 := by
  apply (isQueryBound_query_bind_iff ..).mpr
  refine ⟨show 1 ≤ 65638 by decide,fun y => ?_⟩
  exact producer_bound a s (stateAfter z x (select y).val)

variable (p : World)

theorem observed :
    result (branch addr select z x) (environment a s p) =
      result (producer a s (stateAfter z x (select (p addr)).val)) (environment a s p) := by
  rw [original_result,original_result,(mixed _ _ _ _).1,(mixed _ _ _ _).1]
  unfold CheckpointBlockExposure.verified
  simp only [evalWithAnswerFn_bind,branch,evalWithAnswerFn_liftM_query]
  rfl

theorem returned :
    ∃ r, result (branch addr select z x) (environment a s p) = some r ∧
      r.1.folds = (select (p addr)).val := by
  let i := select (p addr)
  have h := after_honest z x i.val i.isLt
  rw [observed,result_eq a s _ x (i.val+1) h (by omega) i.isLt]
  refine ⟨_,rfl,?_⟩
  change (stateAfter z x i.val).run.index = i.val
  exact h.index

end Depth
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
