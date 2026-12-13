import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PredictedTest

/-! # Later challenge errors for a predictor attached to the initial visit -/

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
open CheckpointInitialBlock (rawInput)
open CheckpointNestedBlock (win)
open CheckpointRootedChild (base atInput)
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (g : Predictor seed)

def markedRound (j : Fin 25) := Marked a seed A g (fun s w => RoundHit a seed A s w j)

theorem marked_split (p : World) :
    indicator (¬escape a seed A p ∧ Marked a seed A g (LaterHit a seed A) p) ≤
      (∑ j, indicator (¬escape a seed A p ∧ markedRound a seed A g j p)) +
      indicator (¬escape a seed A p ∧ Marked a seed A g (MixHit a seed A) p) +
      indicator (¬escape a seed A p ∧ Marked a seed A g (SigmaHit a seed A) p) +
      indicator (¬escape a seed A p ∧ Marked a seed A g (AlphaHit a seed A) p) := by
  apply union_stages _ _ (fun j => markedRound a seed A g j p)
  rintro ⟨r,s,w,ok,st,key,bad⟩
  rcases later_split a seed A s w p bad with ⟨j,hit⟩|hit|hit|hit
  · exact .inl ⟨j,r,s,w,ok,st,key,hit⟩
  · exact .inr (.inl ⟨r,s,w,ok,st,key,hit⟩)
  · exact .inr (.inr (.inl ⟨r,s,w,ok,st,key,hit⟩))
  · exact .inr (.inr (.inr ⟨r,s,w,ok,st,key,hit⟩))

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5)
include budget room

theorem round_stage (j : Fin 25) :
    (𝔼 p, indicator (¬ escape a seed A p ∧ markedRound a seed A g j p)) ≤
      stageMean a seed A (CheckpointRoundBlock.absorbedOps a seed j) * blockFee N (8/(Q:ℝ)^2) := by
  refine marked_stage a seed A g (roundSite a seed j) (fun s w => roundTest a seed s w j)
    ?_ _ (by positivity) (fun s w => round_rare a seed s w j) N budget room
  intro s w x site p r q t u v agree b
  unfold roundTest
  rw [round_prefix a seed A s j x site p r q t u v agree]

theorem marked_round (j : Fin 25) :
    (𝔼 p, indicator (¬ escape a seed A p ∧ markedRound a seed A g j p)) ≤
      N * blockFee N (8/(Q:ℝ)^2) :=
  (round_stage a seed A g N budget room j).trans
    (mul_le_mul_of_nonneg_right (stage_limit a seed A _ N budget) (by unfold blockFee; positivity))

theorem mix_stage :
    (𝔼 p, indicator (¬ escape a seed A p ∧ Marked a seed A g (MixHit a seed A) p)) ≤
      stageMean a seed A (CheckpointLambdaBlock.absorbedOps a seed) * blockFee N (3/(Q:ℝ)^2) := by
  refine marked_stage a seed A g (mixSite a seed) (mixTest a seed)
    ?_ _ (by positivity) (mix_rare a seed) N budget room
  intro s w x site p r q t u v agree b
  have here := u.first
  rw [← u.input] at here
  obtain ⟨_,one,zero,β,ρ,_⟩ := CheckpointLambdaBlock.matching a seed A p q r t site
    ((original_result a seed A p).symm.trans u.original)
    ((original_result a seed A q).symm.trans v.original)
    u.clean v.clean here agree (u.input.trans v.input.symm)
  simp only [mixTest,mixSet,one,zero,β,ρ]

theorem marked_mix :
    (𝔼 p, indicator (¬ escape a seed A p ∧ Marked a seed A g (MixHit a seed A) p)) ≤
      N * blockFee N (3/(Q:ℝ)^2) :=
  (mix_stage a seed A g N budget room).trans
    (mul_le_mul_of_nonneg_right (stage_limit a seed A _ N budget) (by unfold blockFee; positivity))

theorem marked_later :
    (𝔼 p, indicator (¬escape a seed A p ∧ Marked a seed A g (LaterHit a seed A) p)) ≤ remainingFee N := by
  refine (expect_le_expect (s := univ) fun p _ => marked_split a seed A g p).trans ?_
  simp only [expect_add_distrib,expect_sum_comm]
  have rounds := sum_le_sum (s := univ) (fun j _ => marked_round a seed A g N budget room j)
  have sigma := marked_rate a seed A g (sigmaSite a seed) (sigmaTest a seed)
    (sigma_frozen a seed A) ringFee (by unfold ringFee; positivity) (sigma_rare a seed) N budget room
  have alpha := marked_rate a seed A g (alphaSite a seed) (alphaTest a seed)
    (alpha_frozen a seed A) ringFee (by unfold ringFee; positivity) (alpha_rare a seed) N budget room
  refine (add_le_add (add_le_add (add_le_add rounds (marked_mix a seed A g N budget room)) sigma) alpha).trans_eq ?_
  rw [sum_const,nsmul_eq_mul,card_univ,Fintype.card_fin]
  unfold remainingFee blockFee
  push_cast
  ring

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
