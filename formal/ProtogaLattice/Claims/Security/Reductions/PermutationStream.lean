import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BitRecovery

/-! # Forward evidence recovery using a single bounded random bit tape -/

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

theorem permutation_stream_pair (t : Bits slack m) :
    (Lazy.Demand.pair a seed A slack m).supply t = Lazy.Plan.pair a seed A slack m t :=
  Ideal.Byte.Lazy.Demand.supply_pair a seed A slack m t

variable (N k : ℕ)

theorem permutation_stream_limit (p : World) (cap : ℕ) :
    (Lazy.limited a seed A slack m n N k p cap).Fits (320+slack) (1024*k) cap :=
  Ideal.Byte.Lazy.limited_fits a seed A slack m n N k p cap

theorem permutation_stream_law (p : World) (cap : ℕ) (g : Option (Option (ReturnProof a seed)) → ℝ) :
    (𝔼 t, g (singleTape a seed A slack m n N k p cap t)) =
      𝔼 r, 𝔼 t : Retry.Tape (Lazy.Coins slack m N k) n,
        g (if (Lazy.recover a seed A slack m n N k (bitPrice slack k) (p,r) t).2 ≤ cap
           then some (Lazy.recover a seed A slack m n N k (bitPrice slack k) (p,r) t).1 else none) :=
  Ideal.Byte.Lazy.single_law a seed A slack m n N k p cap g

theorem permutation_stream_original (p : World) (cap : ℕ) (t : Lazy.Word cap) (e : ReturnProof a seed)
    (got : singleTape a seed A slack m n N k p cap t = some (some e)) :
    ∃ row, Ideal.Byte.result A (Ideal.Byte.environment a seed p) = some row ∧
      Proves (Ideal.Byte.statement a seed row.1) e :=
  Ideal.Byte.Lazy.single_sound a seed A slack m n N k p cap t e got

theorem permutation_stream_bound
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)
    (room : N < Params.v1Modulus^5) (cap : ℕ) :
    tapeMiss a seed A slack m n N k cap ≤ returnBound N m n slack + samplingFee N m k slack +
      workBound N m slack (bitPrice slack k) / ((cap:ℝ)+1) :=
  Ideal.Byte.Lazy.tape_bound a seed A slack m n N k budget room cap

set_option maxRecDepth 4096
attribute [local irreducible] tapeMiss in
theorem permutation_stream_example
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) (2^20)) :
    tapeMiss a seed A 16 (2^142) (2^142) (2^20) 4 (2^178) < 1/(2:ℝ)^100 :=
  Ideal.Byte.Lazy.tape_example a seed A budget

theorem permutation_stream_small_cap :
    1/(2:ℝ)^28 < workBound (2^20) (2^142) 16 (bitPrice 16 4) / ((↑(2^100:ℕ):ℝ)+1) :=
  Ideal.Byte.Lazy.small_cap_fee

end ProtogaLattice.Claims.Security
