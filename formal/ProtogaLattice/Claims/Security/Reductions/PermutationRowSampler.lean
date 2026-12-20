import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowWord
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowLimit
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowPackets

/-! # Finite private replay under a shared public and simulated query allowance -/

namespace ProtogaLattice.Claims.Security

open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointBlockChosen (World Producer Row)
open Lazy.Delivery (Opens Solved Collides witnesses reportBytes)
open Rows.Sampler (Coins program measured fixedTape width rate fee)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Finset.expect
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (slack m n N d : ℕ)

theorem permutation_sampler_meter (L : ℕ) (b : Bits slack m)
    (u : Retry.Tape (Coins slack m N d) n) (p : World) :
    ((measured a seed A slack m n N d L b u).run p).1 =
      (program a seed A slack m n N d L b u).run p ∧
    (measured a seed A slack m n N d L b u).trace p =
      (program a seed A slack m n N d L b u).trace p :=
  Rows.Sampler.measured_eq a seed A slack m n N d L b u p

theorem permutation_sampler_limit (L : ℕ) (b : Bits slack m)
    (u : Retry.Tape (Coins slack m N d) n) (p : World) :
    ((measured a seed A slack m n N d L b u).trace p).length +
      ((measured a seed A slack m n N d L b u).run p).2 ≤ L :=
  Rows.Sampler.measured_bound a seed A slack m n N d L b u p

theorem permutation_sampler_completion (i : Sample slack m) (L : ℕ)
    (u : Retry.Tape (Coins slack m N d) n) (e : ReturnProof a seed)
    (out : (program a seed A slack m n N d L i.2 u).run i.1 = some e) :
    ∃ h, Rows.pick a seed A slack m i = some h ∧
      ∃ t : ReturnTape a seed A slack m n h, Rows.within a seed A slack m n h i L t = some e :=
  Rows.Sampler.lift_report a seed A slack m n N d i L u e out

theorem permutation_sampler_original (i : Sample slack m) (L : ℕ)
    (u : Retry.Tape (Coins slack m N d) n) (e : ReturnProof a seed)
    (out : (program a seed A slack m n N d L i.2 u).run i.1 = some e) :
    ∃ r, result A (environment a seed i.1) = some r ∧ Proves (statement a seed r.1) e :=
  Rows.Sampler.original a seed A slack m n N d i L u e out

theorem permutation_sampler_frozen (i : Sample slack m) (r : Row a seed) (fixed : CheckpointFixedRow.Returns a seed A r)
    (L : ℕ) (u : Retry.Tape (Coins slack m N d) n) :
    (program a seed A slack m n N d L i.2 u).run i.1 = none :=
  Rows.Sampler.frozen a seed A slack m n N d i r fixed L u

variable (L : ℕ)

theorem permutation_sampler_word (score : World → Option (ReturnProof a seed) → ℝ) :
    (𝔼 p : World, 𝔼 t, score p ((fixedTape a seed A slack m n N d L t).run p)) =
      𝔼 j : Sample slack m, 𝔼 t, score j.1 ((program a seed A slack m n N d L j.2 t).run j.1) :=
  Rows.Sampler.same_law a seed A slack m n N d L score

theorem permutation_sampler_width :
    2^316 < width 16 (2^142) (2^142) (2^20) 3 ∧ width 16 (2^142) (2^142) (2^20) 3 < 2^317 :=
  Rows.Sampler.width_profile

theorem permutation_sampler_profile :
    fee (2^20) (2^142) 3 * Rows.cost (2^20) 16 < 1/2^120 ∧
    Rows.Sampler.total (2^20) 16 (2^142) (2^142) 3 (2^147) < 1/2^100 ∧
    (1:ℝ)/2^66 < fee (2^20) (2^142) 2 * Rows.cost (2^20) 16 ∧
    fee (2^20) (2^142) 4 * Rows.cost (2^20) 16 < 1/2^174 :=
  Rows.Sampler.profile

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)
include budget room

theorem permutation_sampler_success :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - Rows.Sampler.total N slack m n d L ≤
      𝔼 p : World, 𝔼 t, indicator ((fixedTape a seed A slack m n N d L t).run p).isSome :=
  Rows.Sampler.fixed_success a seed A slack m n N d L budget room

theorem permutation_sampler_witnesses :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) -
      Rows.Sampler.total N slack m n d L -
      rate a seed A slack m n N d L (fun _ e => Solved seed (reportBytes e)) -
      rate a seed A slack m n N d L (fun r e => Collides r (reportBytes e)) ≤
      rate a seed A slack m n N d L (fun r e => Opens r (witnesses e)) :=
  Rows.Sampler.witnesses_bound a seed A slack m n N d L budget room

end ProtogaLattice.Claims.Security
