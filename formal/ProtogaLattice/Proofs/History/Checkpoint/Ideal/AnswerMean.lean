import ProtogaLattice.Proofs.History.Checkpoint.Ideal.AnswerFilter

/-! # Mean input length after dropping each forward query rank -/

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

variable {b : ℕ} (F : Family b) (slack m n N d L B s h ticks : ℕ)
local notation "width" => randomWidth B s h
local notation "observer" => watchConfirmed F slack m n N d L B s h
open CheckpointFullOutput (blockCodec)
open Rows.Sampler (bitMean widthMean pricedMean)
open Restoration (gammaMean)
local notation "input" => prefixInput F slack m n N d L B s h
local notation "output" => answerInput F slack m n N d L B s h
local notation "logOf" => forwardLog F slack m n N d L B s h
attribute [local irreducible] Finset.expect watchConfirmed

theorem project_answers : Answers.project b ∘ input = output := by
  funext x
  exact Answers.project_log b _ _ (seedBits (List.ofFn x.1) ++ List.ofFn x.2.1)
    (by rw [List.length_append,seedBits_length,List.length_ofFn,List.length_ofFn]) (logOf x)

theorem answer_size (x : Trial b width) :
    (output x).length + 1024 * (logOf x).length = (input x).length := by
  simp only [answerInput,answerFrame,prefix_size,FramedMSIS.frame_length,List.length_append,
    seedBits_length,List.length_ofFn,Answers.bits_size,log_size,forwardLog]
  omega

noncomputable def answerMean := 𝔼 x, ((output x).length:ℝ)

theorem prefix_average : (𝔼 x, ((input x).length:ℝ)) = prefixMean F slack m n N d L B s h := by
  unfold Trial
  simp only [← univ_product_univ,expect_product]
  rfl

theorem saved_mean :
    answerMean F slack m n N d L B s h + 1024 * calls F slack m n N d L B s h =
      prefixMean F slack m n N d L B s h := by
  have price (x : Trial b width) : ((output x).length:ℝ) + 1024 * (logOf x).length =
      (input x).length := by exact_mod_cast answer_size F slack m n N d L B s h x
  have same := expect_congr (s := Finset.univ) rfl (fun x _ => price x)
  simp only [expect_add_distrib,← Finset.mul_expect,prefix_average] at same
  unfold answerMean
  unfold Trial at *
  simp only [← univ_product_univ,expect_product] at same ⊢
  exact same

noncomputable def answerExtra (N m slack d s : ℕ) :=
  258 + 2 * (((128+s:ℕ):ℝ) * (inflation s * N) + bitMean N m slack d) +
    1024 * expectedCalls N m slack s

theorem answer_mean (budget : Guarded F N) (room : N < Params.v1Modulus^5) (fits : (320+slack)*m ≤ B) :
    answerMean F slack m n N d L B s h ≤ b + answerExtra N m slack d s := by
  have queries := calls_bound F slack m n N d L B s h budget room fits
  have bits := reads_mean F slack m n N d L B s h budget room
  have eq := saved_mean F slack m n N d L B s h
  have size := log_length F slack m n N d L B s h
  unfold prefixMean at eq
  unfold logLength at size
  unfold answerExtra
  simp only [prefix_size,Nat.cast_add,Nat.cast_one,Nat.cast_mul,Nat.cast_ofNat,
    expect_add_distrib,Fintype.expect_const,← Finset.mul_expect] at bits eq ⊢
  linarith only [eq,size,bits,queries]

set_option exponentiation.threshold 1024 in
theorem answer_costs :
    answerExtra (2^20) (2^32) 16 2 16 < 2^54 ∧
    answerExtra (2^20) (2^142) 16 3 16 < 2^55 := by
  norm_num [answerExtra,expectedCalls,gammaMean,bitMean,widthMean,pricedMean,replayCalls,
    replayDraws,inflation,CheckpointBlockChosen.capacityLoss,Params.v1Modulus_eq]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
