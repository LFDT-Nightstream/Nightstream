import ProtogaLattice.Proofs.History.Checkpoint.Ideal.MeterExample

/-! # Expected queries and bit charges for interrupted private replay -/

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
open Ideal.Byte.Lazy
open CheckpointFullOutput

theorem permutation_work_plan {S α : Type} [DecidableEq S] [Fintype S] {M w : ℕ}
    (codec : Fin M ≃ S) (fit : M ≤ 2^w) (k : ℕ) (r : Prices) (P : Lazy.Plan S α)
    {h : Hist S} (base : Completion h) (fuel : ℕ) :
    (𝔼 t : Lazy.Tape w k fuel, ((P.execute codec k r h fuel t).2:ℝ)) ≤
      𝔼 p : Completion h, (P.ideal r p.val:ℝ) :=
  Ideal.Byte.Lazy.Plan.spent_mean codec fit k r P base fuel

theorem permutation_work_prefix (N k : ℕ) (i : Sample slack m) (key : VisitKey)
    (hit : Ideal.Byte.route a seed A slack m i = some key) (c : Lazy.Coins slack m N k)
    (v : Lazy.View a seed slack m) (got : Lazy.draw a seed A slack m N k key c = some v)
    (fill : Bits slack m) :
    let u := refill v fill (measuredDraw a seed A slack m N k probePrice key c).2
    Lazy.select a seed A slack m key i u = Lazy.select a seed A slack m key i v ∧
      joinLog a seed A slack m i u = joinLog a seed A slack m i v :=
  Ideal.Byte.Lazy.replay_prefix a seed A slack m N k i key hit c v got fill

theorem permutation_work_original (N k : ℕ) (r : Prices) (i : Sample slack m)
    (t : Retry.Tape (Lazy.Coins slack m N k) n) (e : ReturnProof a seed)
    (out : (Lazy.recover a seed A slack m n N k r i t).1 = some e) :
    ∃ row, Ideal.Byte.result A (Ideal.Byte.initial a seed slack m i) = some row ∧
      Proves (Ideal.Byte.statement a seed row.1) e :=
  Ideal.Byte.Lazy.recover_sound a seed A slack m n N k r i t e out

theorem permutation_work_loss (N k : ℕ) (r : Prices) :
    recoverMiss a seed A slack m n N k r = Lazy.failure a seed A slack m n N k :=
  Ideal.Byte.Lazy.recover_miss a seed A slack m n N k r

variable (N k : ℕ) (r : Prices)
  (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)

include budget in
theorem permutation_work_stopped :
    Lazy.spent a seed A slack m n N k r ≤ ((N:ℝ)+1) * 𝔼 i, (allowance a seed A slack m r i:ℝ) :=
  Ideal.Byte.Lazy.spent_le a seed A slack m n N k r budget

include budget in
theorem permutation_work_mean (room : N < Params.v1Modulus^5) :
    Lazy.spent a seed A slack m n N k r ≤ workBound N m slack r :=
  Ideal.Byte.Lazy.spent_bound a seed A slack m n N k r budget room

include budget in
theorem permutation_work_tail (room : N < Params.v1Modulus^5) (cap : ℕ) :
    overBudget a seed A slack m n N k r cap ≤ returnBound N m n slack + samplingFee N m k slack +
      workBound N m slack r / ((cap:ℝ)+1) :=
  Ideal.Byte.Lazy.over_bound a seed A slack m n N k r budget room cap

set_option maxRecDepth 4096
attribute [local irreducible] Lazy.spent overBudget

theorem permutation_work_example
    (bounded : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) (2^20)) :
    Lazy.spent a seed A 16 (2^142) (2^142) (2^20) 4 startPrice ≤ (2:ℝ)^20+1 ∧
    Lazy.spent a seed A 16 (2^142) (2^142) (2^20) 4 queryPrice < (2:ℝ)^62 ∧
    Lazy.spent a seed A 16 (2^142) (2^142) (2^20) 4 probePrice < (2:ℝ)^41 ∧
    Lazy.spent a seed A 16 (2^142) (2^142) (2^20) 4 (bitPrice 16 4) < (2:ℝ)^74 :=
  Ideal.Byte.Lazy.example_spent a seed A bounded

theorem permutation_work_example_tail
    (bounded : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) (2^20)) :
    overBudget a seed A 16 (2^142) (2^142) (2^20) 4 (bitPrice 16 4) (2^178) < 1/(2:ℝ)^100 :=
  Ideal.Byte.Lazy.example_over a seed A bounded

end ProtogaLattice.Claims.Security
