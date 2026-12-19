import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaTimeout
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConstantFork

/-! # A fixed submitted row predicts its invalid opening and prevents a report -/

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

open Lazy.Recursive.Private (fixed_fork fixed_join repeated_candidate repeated_invalid flat)
open CheckpointBlockChosen (Row)
open HistoryFoldCollision Math
open CheckpointInitialBlock (rawInput)
local notation "keep" => retained a seed A slack m
variable (r : Row a seed) (fixed : CheckpointFixedRow.Returns a seed A r)

noncomputable def flatGuess : Predictor seed :=
  fun _ => some (statement a seed r.1,flat (fun j => RqC.toRq (r.2 j)))

include fixed in
theorem fixed_prediction (p : World) (b : Bits slack m) (u : Fork a seed A)
    (hit : keep (p,b) = some u) :
    ¬escape a seed A p ∧ PredictedRead a seed A (flatGuess a seed r) p := by
  obtain ⟨one,two⟩ := fixed_fork u r fixed slack m (p,b) hit
  have same := two.trans one.symm
  have clean : ¬DigestCollision u := fun h => h.1 (by rw [same])
  have bad := repeated_invalid u same clean
  have eq : invalidLabel u = flatGuess a seed r (visitKey a seed A p (rawInput a seed u.val.first.1 p)) := by
    simp only [invalidLabel,dite_eq_left clean,ite_eq_right bad]
    rw [repeated_candidate u same clean]
    simp only [flatGuess,input,one]
  refine label_read a seed A slack m (flatGuess a seed r) p b u hit ?_ eq.symm
  rw [eq]
  rfl

include fixed in
theorem fixed_empty (L : ℕ) (t : Retry.Tape E n) (b : Bits slack m) (p : World) :
    (capped a seed A slack m n L t b).run p = none := by
  unfold capped
  by_cases fits : ((report a seed A slack m n t b).trace p).length ≤ L
  · rw [CheckpointPairFuel.cutoff_value p L _ fits,report_run]
    cases h : paired a seed A slack m n p t b with
    | none => rfl
    | some pair =>
      obtain ⟨u,v⟩ := pair
      obtain ⟨q,_,left,right,_⟩ := paired_rows a seed A slack m n p t b u v h
      exact fixed_join r fixed slack m (p,b) (q,b) u v left right
  · exact CheckpointCappedStage.exhausted p L _ (Nat.lt_of_not_ge fits)

include fixed in
theorem fixed_mass (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) ≤
      replayLoss N m slack + predictionFee N := by
  have drop := drop_bound a seed A slack m N budget room
  rw [← univ_product_univ,expect_product] at drop
  refine le_trans ?_ (add_le_add drop (predicted_read a seed A (flatGuess a seed r) N budget room))
  unfold predictedRate
  rw [← expect_add_distrib]
  refine expect_le_expect fun p _ => ?_
  let event := ¬escape a seed A p ∧ PredictedRead a seed A (flatGuess a seed r) p
  rw [← Fintype.expect_const (ι := Bits slack m) (indicator event),← expect_add_distrib]
  refine le_expect univ_nonempty fun b _ => ?_
  unfold dropped initial
  cases h : keep (p,b) with
  | none =>
    simp only [and_true]
    exact le_add_of_nonneg_right (by unfold indicator; split <;> norm_num)
  | some u =>
    have yes := fixed_prediction a seed A slack m r fixed p b u h
    have ok := (retained_origin a seed A slack m (p,b) u h).2.1
    simp only at ok
    have live : event := yes
    simp [indicator,ok,live]

theorem fixed_margin : replayLoss (2^20) (2^142) 16 + predictionFee (2^20) < 1/2^100 := by
  norm_num [replayLoss,siteFee,inflation,replayAtom,predictionFee,frontFee,remainingFee,
    blockFee,ringFee,CheckpointBlockChosen.capacityLoss,CheckpointInitialAverage.capLoss,Params.v1Modulus_eq]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
