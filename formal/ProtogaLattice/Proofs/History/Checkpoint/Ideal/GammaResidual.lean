import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaReport

/-! # Isolating equal invalid openings that a prediction at the original visit misses -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointGamma (E)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] retained result certificate candidate joinForks
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (slack m n : ℕ)

open CheckpointInitialBlock (rawInput)
open HistoryFoldCollision
attribute [local irreducible] BadRead paired report
local notation "keep" => retained a seed A slack m
local notation "pairs" => paired a seed A slack m n
local notation "driver" => report a seed A slack m n
variable (g : Predictor seed)

def Unpredicted (p : World) (t : Retry.Tape E n) (b : Bits slack m) : Prop :=
  ∃ u v, pairs p t b = some (u,v) ∧ (invalidLabel u).isSome ∧ invalidLabel v = invalidLabel u ∧
    g (visitKey a seed A p (rawInput a seed u.val.first.1 p)) ≠ invalidLabel u

noncomputable def residualMass :=
  𝔼 p, 𝔼 t, 𝔼 b, indicator (Unpredicted a seed A slack m n g p t b)

theorem label_read (p : World) (b : Bits slack m) (u : Fork a seed A)
    (one : keep (p,b) = some u) (bad : (invalidLabel u).isSome)
    (same : g (visitKey a seed A p (rawInput a seed u.val.first.1 p)) = invalidLabel u) :
    ¬escape a seed A p ∧ PredictedRead a seed A g p := by
  obtain ⟨clean,hit,orig,_⟩ := retained_origin a seed A slack m (p,b) u one
  unfold invalidLabel at same bad
  split at same
  next c =>
    dsimp only at same
    split at same
    next good => simp [dite_eq_left c,good] at bad
    next invalid =>
      have read := invalid_read a seed A u c invalid
      rw [orig] at read
      exact ⟨clean,u.val.first,_,hit,same,read⟩
  next no => simp [dite_eq_right no] at bad

theorem residual_case (p : World) (t : Retry.Tape E n) (b : Bits slack m)
    (failed : ((driver) t b).run p = none) :
    pairs p t b = none ∨ (¬escape a seed A p ∧ PredictedRead a seed A g p) ∨
      Unpredicted a seed A slack m n g p t b := by
  rw [report_run] at failed
  cases hit : pairs p t b with
  | none => exact .inl rfl
  | some z =>
    obtain ⟨u,v⟩ := z
    rw [hit,Option.bind_some] at failed
    obtain ⟨bad,equal⟩ := join_miss u v failed
    obtain ⟨_,_,one,_⟩ := paired_rows a seed A slack m n p t b u v hit
    by_cases same : g (visitKey a seed A p (rawInput a seed u.val.first.1 p)) = invalidLabel u
    · exact .inr (.inl (label_read a seed A slack m g p b u one bad same))
    · exact .inr (.inr ⟨u,v,hit,bad,equal,same⟩)

private theorem event_bound (acc noPair failed predicted residual : Prop)
    (one : failed → noPair ∨ predicted ∨ residual) :
    indicator (acc ∧ failed) ≤ indicator (acc ∧ noPair) + indicator predicted + indicator residual := by
  unfold indicator
  split_ifs <;> norm_num
  tauto

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)

include budget room in
theorem report_loss :
    (𝔼 p : World, 𝔼 t, 𝔼 b, indicator ((result A (environment a seed p)).isSome ∧
      ((driver) t b).run p = none)) ≤ pairLoss N m n slack + predictionFee N + residualMass a seed A slack m n g := by
  refine le_trans ?_ (add_le_add (add_le_add (pair_loss a seed A slack m n N budget room)
    (predicted_read a seed A g N budget room)) le_rfl)
  unfold predictedRate residualMass
  rw [← expect_add_distrib,← expect_add_distrib]
  refine expect_le_expect fun p _ => ?_
  let charge := ¬escape a seed A p ∧ PredictedRead a seed A g p
  rw [← Fintype.expect_const (ι := Retry.Tape E n) (indicator charge),← expect_add_distrib,← expect_add_distrib]
  refine expect_le_expect fun t _ => ?_
  rw [← Fintype.expect_const (ι := Bits slack m) (indicator charge),← expect_add_distrib,← expect_add_distrib]
  exact expect_le_expect fun b _ => event_bound _ _ _ _ _ (residual_case a seed A slack m n g p t b)

theorem report_margin :
    pairLoss (2^20) (2^142) (2^142) 16 + predictionFee (2^20) + 1/(2:ℝ)^104 < 1/2^100 := by
  norm_num [pairLoss,gammaLoss,replayLoss,siteFee,inflation,replayAtom,predictionFee,frontFee,remainingFee,
    blockFee,ringFee,CheckpointBlockChosen.capacityLoss,CheckpointInitialAverage.capLoss,Params.v1Modulus_eq]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
