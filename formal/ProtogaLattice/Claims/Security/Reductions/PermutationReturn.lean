import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReturnBudget

/-! # Returning to the original initial visit under a uniform forward permutation -/

namespace ProtogaLattice.Claims.Security

open Exec Exec.IVC AdaptiveFoldGame Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint
  Protocols.IVC RoK ChallengeWords HistoryAdaptiveFork.ChosenFile
open scoped BigOperators Classical
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet

open Exec.IVC.InteractiveGame.Checkpoint.Ideal

open Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte HistoryFoldCollision
  _root_.OracleComp _root_.OracleSpec

open CheckpointPermutation CheckpointBlockWork
open CheckpointBlockChosen (World Producer escape)

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n : ℕ)

theorem permutation_return_pool (i : Sample slack m) (k : VisitKey)
    (hit : Ideal.Byte.route a seed A slack m i = some k) (j : Sample slack m) :
    j ∈ pool (visited a seed A slack m) k ↔ RoK.Agrees j.1 k.2 :=
  Ideal.Byte.route_pool a seed A slack m i k hit j

theorem permutation_return_original (k : VisitKey) (i : Sample slack m)
    (hit : Ideal.Byte.route a seed A slack m i = some k)
    (t : ReturnTape a seed A slack m n k) (e : ReturnProof a seed)
    (out : (resumePair a seed A slack m n k i t).1 = some e) :
    ∃ r, Ideal.Byte.result A (Ideal.Byte.initial a seed slack m i) = some r ∧
      Proves (Ideal.Byte.statement a seed r.1) e :=
  Ideal.Byte.return_sound a seed A slack m n k i hit t e out

attribute [local irreducible] jointMiss jointCalls in
theorem permutation_return_example
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) (2^20)) :
    jointMiss a seed A 16 (2^142) (2^142) + 1/(2:ℝ)^104 < 1/(2:ℝ)^100 ∧
    jointCalls a seed A 16 (2^142) (2^142) < (2:ℝ)^62 :=
  Ideal.Byte.example_bound a seed A budget

variable (N : ℕ)
  (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)
  (room : N < Params.v1Modulus^5)
include budget

theorem permutation_return_work (price : Sample slack m → ℕ) :
    jointPrice a seed A slack m n price ≤ ((N:ℝ)+1) * 𝔼 i, (price i:ℝ) :=
  Ideal.Byte.joint_price a seed A slack m n N budget price

theorem permutation_return_programs :
    jointPrice a seed A slack m n (fun _ => 1) ≤ (N:ℝ)+1 :=
  Ideal.Byte.reached_programs a seed A slack m n N budget

include room

theorem permutation_return_calls :
    jointPrice a seed A slack m n (pairCalls a seed A slack m) ≤
      ((N:ℝ)+1) * replayCalls N m slack :=
  Ideal.Byte.reached_calls a seed A slack m n N budget room

theorem permutation_return_prediction (g : Predictor seed) :
    predictedRate a seed A g ≤ predictionFee N :=
  Ideal.Byte.predicted_read a seed A g N budget room

theorem permutation_return_loss :
    (𝔼 i, returnFailure a seed A slack m n i) ≤ returnBound N m n slack :=
  Ideal.Byte.joint_failure a seed A slack m n N budget room

end ProtogaLattice.Claims.Security
