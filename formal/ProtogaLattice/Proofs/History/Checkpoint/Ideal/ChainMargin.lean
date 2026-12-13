import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ChainAccount

/-! # Numerical bounds for the adaptive miss event and the available new queries -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointReachedPair CheckpointVerifierBudget AdaptiveChildStage LaneCost

def shortLimits (L : ℕ) : Limits := ⟨16,2^32,2^32,978961,4,2^83,L⟩
def longLimits (L : ℕ) : Limits := ⟨16,2^142,2^142,978961,4,2^184,L⟩

variable (key : KeyInput) (B : Submit) (S L : ℕ) (bound : MixedBound B S) (fits : S + 63*L ≤ 978961)
local notation "first" => root key B
attribute [local irreducible] idealRate pinnedRate sharedLoss batchCeiling
set_option maxRecDepth 4096

include fits in
theorem extra_limit :
    L ≤ 15539 ∧ L < CheckpointPairFuel.limit (2^20) (2^32) ∧
      L < CheckpointPairFuel.limit (2^20) (2^142) := by
  unfold CheckpointPairFuel.limit
  omega

theorem priced (c : Limits) (budget : MixedBound B S) (admitted : S + 63*c.queries ≤ c.allowance)
    (room : c.guarded < Q^5) {loss : ℝ}
    (small : sharedLoss c.slack c.inner c.outer c.guarded c.draws c.cap < loss) :
    idealRate (Lost key c (first)) < loss :=
  (loss_bound key c B S budget admitted room).trans_lt small

include bound fits

theorem short_loss : idealRate (Lost key (shortLimits L) (first)) < 47/500 := by
  apply priced key B S (shortLimits L) bound fits
  · simp only [shortLimits,Limits.guarded]
    decide +kernel
  simp only [shortLimits,Limits.guarded]
  rw [show (978961:ℕ) + 69615 = 2^20 by decide +kernel]
  exact
    ((shared_ceiling (2^32) (2^83) (by decide +kernel)).trans_lt batch_margins.1)

theorem long_loss : idealRate (Lost key (longLimits L) (first)) < 1/2^100 := by
  apply priced key B S (longLimits L) bound fits
  · simp only [longLimits,Limits.guarded]
    decide +kernel
  simp only [longLimits,Limits.guarded]
  rw [show (978961:ℕ) + 69615 = 2^20 by decide +kernel]
  exact
    ((shared_ceiling (2^142) (2^184) le_rfl).trans_lt batch_margins.2)

local notation "profile" => longLimits L

theorem long_ideal :
    idealRate (Failed key (profile) B) < idealRate (Disagree key (profile) (first)) +
      idealRate (Timeout key (profile) (first)) + idealRate (Reports key (profile) B) + 1/2^100 :=
  ideal_recovery key (profile) B (long_loss key B S L bound fits)

theorem long_pinned (δ : ℝ)
    (transfer : pinnedRate (Lost key (profile) (first)) ≤ idealRate (Lost key (profile) (first)) + δ) :
    pinnedRate (Failed key (profile) B) < pinnedRate (Timeout key (profile) (first)) +
      pinnedRate (Reports key (profile) B) + (1/2^100 + δ) :=
  pinned_recovery key (profile) B (long_loss key B S L bound fits) transfer

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
