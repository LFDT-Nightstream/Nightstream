import ProtogaLattice.Proofs.History.Checkpoint.Ideal.StageCount

/-! # One read allowance for the sum over 64 separately predicted predecessor rows -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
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
variable (a : Application) (seed : List UInt8) (A : Fin 64 → Producer a seed)
  (indexed : IndexedRows a seed A) (N : ℕ)
  (budget : ∀ i, MixedBound (CheckpointPermutation.guard a seed (verified a seed (A i))) N)
  (room : N < Q^5) (cover : StageBudget a seed A N)
include indexed budget room cover
variable (g : Fin 64 → Predictor seed)
local notation "price" => fun i event => 𝔼 p, indicator (¬escape a seed (A i) p ∧ Marked a seed (A i) (g i) event p)

theorem shared_front :
    (∑ i, (price) i (FrontHit a seed (A i))) ≤ N * frontFee N :=
  shared_stage a seed A _ indexed (.inl rfl) cover
    (by unfold frontFee CheckpointInitialAverage.capLoss; positivity) _
    (fun i => front_stage a seed (A i) (g i) N (budget i) room)

theorem shared_round (j : Fin 25) :
    (∑ i, 𝔼 p, indicator (¬escape a seed (A i) p ∧ markedRound a seed (A i) (g i) j p)) ≤
      N * blockFee N (8/(Q:ℝ)^2) :=
  shared_stage a seed A _ indexed (.inr ⟨_,roundSite a seed j⟩) cover
    (by unfold blockFee; positivity) _ (fun i => round_stage a seed (A i) (g i) N (budget i) room j)

theorem shared_mix :
    (∑ i, (price) i (MixHit a seed (A i))) ≤ N * blockFee N (3/(Q:ℝ)^2) :=
  shared_stage a seed A _ indexed (.inr ⟨_,mixSite a seed⟩) cover
    (by unfold blockFee; positivity) _ (fun i => mix_stage a seed (A i) (g i) N (budget i) room)

theorem shared_sigma :
    (∑ i, (price) i (SigmaHit a seed (A i))) ≤ N * blockFee N ringFee :=
  shared_stage a seed A _ indexed (.inr ⟨_,sigmaSite a seed⟩) cover
    (by unfold blockFee ringFee; positivity) _ (fun i =>
    marked_stage a seed (A i) (g i) (sigmaSite a seed) (sigmaTest a seed)
      (sigma_frozen a seed (A i)) ringFee (by unfold ringFee; positivity) (sigma_rare a seed)
      N (budget i) room)

theorem shared_alpha :
    (∑ i, (price) i (AlphaHit a seed (A i))) ≤ N * blockFee N ringFee :=
  shared_stage a seed A _ indexed (.inr ⟨_,alphaSite a seed⟩) cover
    (by unfold blockFee ringFee; positivity) _ (fun i =>
    marked_stage a seed (A i) (g i) (alphaSite a seed) (alphaTest a seed)
      (alpha_frozen a seed (A i)) ringFee (by unfold ringFee; positivity) (alpha_rare a seed)
      N (budget i) room)

theorem shared_later :
    (∑ i, (price) i (LaterHit a seed (A i))) ≤ remainingFee N := by
  refine (sum_le_sum (s := univ) fun i _ => expect_le_expect (s := univ) fun p _ =>
    marked_split a seed (A i) (g i) p).trans ?_
  simp only [expect_add_distrib,expect_sum_comm,sum_add_distrib]
  rw [sum_comm (t := (univ : Finset (Fin 25)))]
  have rounds := sum_le_sum (s := univ) fun j _ => shared_round a seed A indexed N budget room cover g j
  refine (add_le_add (add_le_add (add_le_add rounds (shared_mix a seed A indexed N budget room cover g))
    (shared_sigma a seed A indexed N budget room cover g))
    (shared_alpha a seed A indexed N budget room cover g)).trans_eq ?_
  rw [sum_const,nsmul_eq_mul,card_univ,Fintype.card_fin]
  unfold remainingFee blockFee
  push_cast
  ring

theorem shared_reads :
    (∑ i, predictedRate a seed (A i) (g i)) ≤ predictionFee N := by
  refine (sum_le_sum (s := univ) fun i _ => prediction_stages a seed (A i) (g i)).trans ?_
  rw [sum_add_distrib]
  exact add_le_add (shared_front a seed A indexed N budget room cover g)
    (shared_later a seed A indexed N budget room cover g)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
