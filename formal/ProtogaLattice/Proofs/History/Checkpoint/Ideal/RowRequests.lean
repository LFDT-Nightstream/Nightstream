import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowPlans

/-! # Private row attempts with one shared ring allowance -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (Producer)
open CheckpointFullOutput (blockCodec)
open Lazy (Demand Source BitSource)
open Lazy.Source (stream)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d : ℕ)
local notation "u" => 320+slack
local notation "v" => 1024*d
local notation "coins" => Coins slack m N d
local notation "report" => Option (ReturnProof a seed)
variable (k : VisitKey) (r : Reply a seed)

noncomputable def attempts : ℕ → ℕ → BitSource slack d report
  | 0,_ => .finish none
  | n+1,L =>
    (stream (Demand.privateRows blockCodec d (trialPlan a seed A slack m k) k.2 (fuel N m) L)).bind fun
      | none => .finish none
      | some (none,left) => attempts n left
      | some (some y,_) => .finish (finish r (some y))

local notation "loop" => attempts a seed A slack m N d k r

theorem attempts_fit (L b : ℕ) (room : u*m + v*L ≤ b) :
    Source.Fits u v (loop n L) b := by
  induction n generalizing b L with
  | zero => trivial
  | succ n ih =>
    rw [attempts]
    refine Demand.private_fits _ _ _ _ _ _ _ _ _ _ _ (miss_keeps_coins a seed A slack m k)
      ?_ (fun _ => trivial) room
    intro x j left i keep avail
    cases x with
    | none =>
      rw [keep rfl] at avail
      exact ih left i avail
    | some => trivial

attribute [local irreducible] Finset.expect trialPlan probe finish

theorem attempts_law (L : ℕ) (g : report → ℝ) :
    (loop n L).law u v (fun e _ => g e) =
      𝔼 t : Retry.Tape coins n, g (finish r (retry a seed A slack m N d k n t L)) := by
  induction n generalizing L with
  | zero => simp [attempts,Source.law,retry,finish]
  | succ n ih =>
    rw [attempts,Source.law_bind,Source.stream_law,Retry.mean_step]
    rw [← expect_product',univ_product_univ]
    refine expect_congr rfl fun c _ => ?_
    simp only [Demand.private_value,trial_plan,retry]
    cases Lazy.runRows blockCodec d (probe a seed A slack m k c.1) k.2 (fuel N m) c.2 L with
    | none => simp [Source.law,finish]
    | some z =>
      obtain ⟨x,cost⟩ := z
      cases x with
      | none => exact ih (L-cost)
      | some => simp [Source.law]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
