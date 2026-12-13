import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SelectionPrivate

/-! # Share the same residual request count across indexed private attempts -/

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

noncomputable def trialAfter (key : Option VisitKey) : Demand (Coin slack) Block (Option (Reply a seed)) m :=
  if key = some k then (readingPlan a seed A slack m).map some else .pure none

noncomputable def indexedAttempts : ℕ → ℕ → Reader (Option (ReturnProof a seed))
  | 0,_ => Clock.stop none
  | n+1,L => debit 1 fun _ =>
    privateSelection cc blockCodec block_fits d (fun
      | none => Clock.stop none
      | some (none,left) => indexedAttempts n left
      | some (some y,_) => Clock.stop (finish r (some y)))
      (trialAfter a seed A slack m k) (pricedSelection a seed A) base (fuel N m) L

attribute [local irreducible] finish pricedSelection

theorem indexed_attempts (matchesKey : Cache.Matches blockCodec block_fits base k.2)
    (L i : ℕ) (room : n + 6413 * L ≤ i) :
    Agrees cc pc (indexedAttempts a seed A slack m N d k r base n L)
      (attempts a seed A slack m N d k r n L) i := by
  induction n generalizing L i with
  | zero => exact Clock.stop_agrees _ _ _ _
  | succ n ih =>
    have replace : trialPlan a seed A slack m k =
        Demand.thenDo (Prod.fst <$> pricedSelection a seed A) (trialAfter a seed A slack m k) := by
      rw [selection_projection,trialPlan]
      rfl
    rw [indexedAttempts,attempts,replace]
    refine Clock.debit_agrees _ _ (by omega) ?_
    refine private_selection cc blockCodec block_fits d _ _ _ n ?_ ?_
      _ k.2 base matchesKey (fuel N m) L (i-1) 0 (selection_funded a seed A) (by omega)
    intro key history cache ok f left j hj
    refine Clock.serve_at_rate cc blockCodec block_fits d rfl 6413 (by decide) _ _ n ?_
      ?_ _ history cache ok f left j hj
    intro x rest t ht
    cases x with
    | none => exact ih rest t ht
    | some => exact Clock.stop_agrees _ _ _ _
    exact fun _ => Clock.stop_agrees _ _ _ _
    exact fun _ => Clock.stop_agrees _ _ _ _

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
