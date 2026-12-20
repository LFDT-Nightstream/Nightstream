import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowBitOutput

/-! # On-demand replay with one bit budget independent of the number of row attempts -/

namespace ProtogaLattice.Claims.Security

open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointBlockChosen (World Producer)
open Lazy.Delivery (Opens Solved Collides witnesses reportBytes)
open Rows.Sampler (compact compactRate reserve width requests program Coins)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Finset.expect
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (slack m n N d L : ℕ)

theorem permutation_bits_fit (p : World) :
    Lazy.Source.Fits (320+slack) (1024*d) (requests a seed A slack m n N d L p) (reserve slack m d L) :=
  Rows.Sampler.requests_fit a seed A slack m n N d L p

theorem permutation_bits_enough (p : World) (t : Lazy.Word (reserve slack m d L)) :
    ∃ x, compact a seed A slack m n N d L p (reserve slack m d L) t = some x :=
  Rows.Sampler.enough a seed A slack m n N d L p t

theorem permutation_bits_cutoff (p : World) (B : ℕ) (g : Option (Option (ReturnProof a seed)) → ℝ) :
    (𝔼 t, g (compact a seed A slack m n N d L p B t)) =
      (requests a seed A slack m n N d L p).law (320+slack) (1024*d)
        (fun x i => if i ≤ B then g (some x) else g none) :=
  Rows.Sampler.short_law a seed A slack m n N d L p B g

theorem permutation_bits_law (p : World) (g : Option (ReturnProof a seed) → ℝ) :
    (𝔼 t, g (compact a seed A slack m n N d L p (reserve slack m d L) t).join) =
      𝔼 b : Bits slack m, 𝔼 t : Retry.Tape (Coins slack m N d) n,
        g ((program a seed A slack m n N d L b t).run p) :=
  Rows.Sampler.compact_law a seed A slack m n N d L p g

theorem permutation_bits_original (p : World) (B : ℕ) (t : Lazy.Word B) (e : ReturnProof a seed)
    (out : compact a seed A slack m n N d L p B t = some (some e)) :
    ∃ r, result A (environment a seed p) = some r ∧ Proves (statement a seed r.1) e :=
  Rows.Sampler.compact_original a seed A slack m n N d L p B t e out

theorem permutation_bits_width :
    2^158 < reserve 16 (2^142) 3 (2^147) ∧ reserve 16 (2^142) 3 (2^147) < 2^159 ∧
    2^157 * reserve 16 (2^142) 3 (2^147) < width 16 (2^142) (2^142) (2^20) 3 :=
  Rows.Sampler.compact_profile

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)
include budget room

theorem permutation_bits_success :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - Rows.Sampler.total N slack m n d L ≤
      𝔼 p : World, 𝔼 t, indicator (compact a seed A slack m n N d L p (reserve slack m d L) t).join.isSome :=
  Rows.Sampler.compact_success a seed A slack m n N d L budget room

theorem permutation_bits_witnesses :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - Rows.Sampler.total N slack m n d L -
      compactRate a seed A slack m n N d L (fun _ e => Solved seed (reportBytes e)) -
      compactRate a seed A slack m n N d L (fun r e => Collides r (reportBytes e)) ≤
        compactRate a seed A slack m n N d L (fun r e => Opens r (witnesses e)) :=
  Rows.Sampler.compact_witnesses a seed A slack m n N d L budget room

end ProtogaLattice.Claims.Security
