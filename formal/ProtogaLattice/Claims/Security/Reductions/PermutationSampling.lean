import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PrivateExample

/-! # Evidence from finite private replay under a uniform forward permutation -/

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

theorem permutation_sampling_trace {S α : Type} [DecidableEq S] [Fintype S] {M w : ℕ}
    (codec : Fin M ≃ S) (fit : M ≤ 2^w) (k : ℕ) (P : RoK.OracleComp S S α)
    {h : Hist S} (base : Completion h) (fuel : ℕ) (pay : α × Hist S → ℝ) :
    (𝔼 t : Lazy.Tape w k fuel, score pay (Lazy.run codec k P h fuel t)) =
    𝔼 p : Completion h, (survival w k fuel h (P.trace p.val) * pay (Lazy.record P p.val)) :=
  Ideal.Byte.Lazy.trace_law codec fit k P base fuel pay

theorem permutation_sampling_route :
    Recognizes a seed A slack m (Lazy.select a seed A slack m) :=
  Ideal.Byte.Lazy.recognizes a seed A slack m

theorem permutation_sampling_label (i j : Sample slack m)
    (same : observe a seed A slack m i = observe a seed A slack m j) :
    labels a seed A slack m i = labels a seed A slack m j :=
  Ideal.Byte.Lazy.label_preserved a seed A slack m i j same

theorem permutation_sampling_original (N k : ℕ) (key : VisitKey) (i : Sample slack m)
    (hit : Ideal.Byte.route a seed A slack m i = some key)
    (t : Retry.Tape (Lazy.Coins slack m N k) n) (e : ReturnProof a seed)
    (out : Lazy.resume a seed A slack m n N k key i t = some e) :
    ∃ r, Ideal.Byte.result A (Ideal.Byte.initial a seed slack m i) = some r ∧
      Proves (Ideal.Byte.statement a seed r.1) e :=
  Ideal.Byte.Lazy.resume_sound a seed A slack m n N k key i hit t e out

theorem permutation_sampling_loss (N k : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    Lazy.failure a seed A slack m n N k ≤ returnBound N m n slack + samplingFee N m k slack :=
  Ideal.Byte.Lazy.private_failure a seed A slack m n N k budget room

set_option maxRecDepth 4096
attribute [local irreducible] samplingFee in
theorem permutation_sampling_fee : samplingFee (2^20) (2^142) 4 16 < 1/(2:ℝ)^154 :=
  Ideal.Byte.Lazy.sampling_margin

attribute [local irreducible] Lazy.failure in
theorem permutation_sampling_example
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) (2^20)) :
    Lazy.failure a seed A 16 (2^142) (2^142) (2^20) 4 + 1/(2:ℝ)^104 < 1/(2:ℝ)^100 :=
  Ideal.Byte.Lazy.example_loss a seed A budget

end ProtogaLattice.Claims.Security
