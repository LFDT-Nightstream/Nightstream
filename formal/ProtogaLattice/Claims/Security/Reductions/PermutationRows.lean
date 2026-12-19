import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowWitness
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowProfile

/-! # Complete the first visit, select a clean row, then replay the final challenge twice -/

namespace ProtogaLattice.Claims.Security

open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointBlockChosen (World Producer Row)
open CheckpointPairFuel (limit)
open Lazy.Delivery (Opens Solved Collides witnesses reportBytes)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Finset.expect
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (slack m n : ℕ) (k : VisitKey) (i : Sample slack m) (L : ℕ)

theorem permutation_rows_draws (hit : Rows.pick a seed A slack m i = some k) (j : Sample slack m) :
    j ∈ pool (visited a seed A slack m) k ↔ RoK.Agrees j.1 k.2 :=
  Rows.draws a seed A slack m k i hit j

theorem permutation_rows_delivered (t : ReturnTape a seed A slack m n k)
    (hit : Rows.pick a seed A slack m i = some k) (e : ReturnProof a seed)
    (out : Rows.within a seed A slack m n k i L t = some e) :
    Rows.calls a seed A slack m n k i t ≤ L ∧
      ∃ r, result A (environment a seed i.1) = some r ∧ Proves (statement a seed r.1) e :=
  Rows.delivered a seed A slack m n k i L t hit e out

theorem permutation_rows_fixed (r : Row a seed) (fixed : CheckpointFixedRow.Returns a seed A r)
    (hit : Rows.pick a seed A slack m i = some k) (t : ReturnTape a seed A slack m n k) :
    Rows.run a seed A slack m n k i t = none :=
  Rows.fixed_empty a seed A slack m n k i r fixed hit t

theorem permutation_rows_floor (cap : L ≤ 2^146) :
    (1:ℝ)/2^100 < Rows.charge (2^20) slack m n L :=
  Rows.charge_floor slack m n L cap

theorem permutation_rows_profile :
    Rows.cost (2^20) 16 < 2^43 ∧
    2^18 * Rows.cost (2^20) 16 < ((2:ℝ)^20+1) * replayCalls (2^20) (2^142) 16 ∧
    Rows.charge (2^20) 16 (2^142) (2^142) (2^147) < 1/2^100 ∧
    (1:ℝ)/2^58 < Rows.cost (2^20) 16 / (2^100+1) :=
  Rows.profile

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)

include budget in
theorem permutation_rows_worst (t : ReturnTape a seed A slack m n k) :
    Rows.calls a seed A slack m n k i t ≤ (n+1)*N + 2 * limit N m :=
  Rows.worst a seed A slack m n k i N budget t

include budget room

theorem permutation_rows_expected :
    (𝔼 j, Rows.meanCalls a seed A slack m n j) ≤ Rows.cost N slack :=
  Rows.expected a seed A slack m n N budget room

theorem permutation_rows_miss :
    (𝔼 j, Rows.failure a seed A slack m n j) ≤
      2 * replayLoss N m slack + (N * (1/((n:ℝ)+1)) + predictionFee N) :=
  Rows.failure_bound a seed A slack m n N budget room

theorem permutation_rows_success :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) -
      Rows.charge N slack m n L ≤ 𝔼 j, Rows.success a seed A slack m n j L :=
  Rows.success_bound a seed A slack m n L N budget room

theorem permutation_rows_witnesses :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) -
      Rows.charge N slack m n L -
      Rows.chance a seed A slack m n L (fun _ e => Solved seed (reportBytes e)) -
      Rows.chance a seed A slack m n L (fun row e => Collides row (reportBytes e)) ≤
      Rows.chance a seed A slack m n L (fun row e => Opens row (witnesses e)) :=
  Rows.witness_bound a seed A slack m n L N budget room

end ProtogaLattice.Claims.Security
