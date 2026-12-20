import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ClockCache
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowRequests

/-! # Retry from one immutable prefix while carrying the remaining bits and ticks -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointFullOutput (blockCodec)
open CheckpointNestedBlock (Coin)
open CheckpointPermutation (Block)
open Lazy
open Lazy.Clock (Reader Agrees debit bitReserve)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d : ℕ)
local notation "cc" => Equiv.refl (Coin slack)
local notation "pc" => Lazy.Source.packetBits 1024 d
local notation "report" => Option (ReturnProof a seed)
variable (k : VisitKey) (r : Reply a seed) (base : Cache Block)

noncomputable def timedAttempts : ℕ → ℕ → Reader (Option (ReturnProof a seed))
  | 0,_ => Clock.stop none
  | n+1,L => debit 1 fun _ =>
    Clock.serve cc blockCodec block_fits d (fun
      | none => Clock.stop none
      | some (none,left) => timedAttempts n left
      | some (some y,_) => Clock.stop (finish r (some y)))
      (trialPlan a seed A slack m k) base (fuel N m) L

attribute [local irreducible] trialPlan finish

theorem timed_attempts (matchesKey : Cache.Matches blockCodec block_fits base k.2)
    (L i : ℕ) (room : n + 1025 * L ≤ i) :
    Agrees cc pc (timedAttempts a seed A slack m N d k r base n L)
      (attempts a seed A slack m N d k r n L) i := by
  induction n generalizing L i with
  | zero => exact Clock.stop_agrees _ _ _ _
  | succ n ih =>
    rw [timedAttempts,attempts]
    refine Clock.debit_agrees _ _ (by omega) ?_
    refine Clock.serve_agrees cc blockCodec block_fits d rfl _ _ n ?_ ?_
      (trialPlan a seed A slack m k) k.2 base matchesKey (fuel N m) L (i-1) (by omega)
    intro x left j hj
    cases x with
    | none => exact ih left j hj
    | some => exact Clock.stop_agrees _ _ _ _
    exact fun _ => Clock.stop_agrees _ _ _ _

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
