import ProtogaLattice.Proofs.History.Checkpoint.Ideal.CacheExample

/-! # Visited paths and allocated nodes for private permutation replay -/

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

theorem permutation_cache_plan {S α : Type} [DecidableEq S] {M w : ℕ}
    (codec : Fin M ≃ S) (fit : M ≤ 2^w) (k : ℕ) (P : Lazy.Plan S α) (h : Hist S)
    (fuel : ℕ) (t : Lazy.Tape w k fuel) :
    (Lazy.Cache.load codec fit h).2 = h.length * (4*(w+1)) ∧
    Within (Lazy.Cache.execute codec fit k P (Lazy.Cache.load codec fit h).1 fuel t)
      (P.execute codec k (treePrice w k) h fuel t) :=
  Ideal.Byte.Lazy.Cache.loaded_plan codec fit k P h fuel t

variable (N k : ℕ)
  (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)

include budget in
theorem permutation_cache_recovery (i : Sample slack m) (t : Retry.Tape (Lazy.Coins slack m N k) n) :
    let ref := Lazy.recover a seed A slack m n N k (treePrice 1024 k) i t
    Within (cachedRecover a seed A slack m n N k i t) (ref.1,loadBound N + ref.2) :=
  Ideal.Byte.Lazy.cache_recovery a seed A slack m n N k budget i t

include budget in
theorem permutation_cache_original (i : Sample slack m) (t : Retry.Tape (Lazy.Coins slack m N k) n)
    (e : ReturnProof a seed) (out : (cachedRecover a seed A slack m n N k i t).1 = some e) :
    ∃ row, Ideal.Byte.result A (Ideal.Byte.initial a seed slack m i) = some row ∧
      Proves (Ideal.Byte.statement a seed row.1) e :=
  Ideal.Byte.Lazy.cache_sound a seed A slack m n N k budget i t e out

include budget in
theorem permutation_cache_mean (room : N < Params.v1Modulus^5) :
    nodeMean a seed A slack m n N k ≤ nodeBound N m k slack :=
  Ideal.Byte.Lazy.node_mean a seed A slack m n N k budget room

include budget in
theorem permutation_cache_tail (room : N < Params.v1Modulus^5) (nodes coins : ℕ) :
    jointOver a seed A slack m n N k nodes coins ≤ returnBound N m n slack + samplingFee N m k slack +
      nodeBound N m k slack / ((nodes:ℝ)+1) + workBound N m slack (bitPrice slack k) / ((coins:ℝ)+1) :=
  Ideal.Byte.Lazy.joint_over a seed A slack m n N k budget room nodes coins

set_option maxRecDepth 4096
attribute [local irreducible] nodeMean jointOver in
theorem permutation_cache_example
    (bounded : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) (2^20)) :
    nodeMean a seed A 16 (2^142) (2^142) (2^20) 4 < (2:ℝ)^75 ∧
    jointOver a seed A 16 (2^142) (2^142) (2^20) 4 (2^180) (2^179) < 1/(2:ℝ)^100 :=
  Ideal.Byte.Lazy.example_cache a seed A bounded

end ProtogaLattice.Claims.Security
