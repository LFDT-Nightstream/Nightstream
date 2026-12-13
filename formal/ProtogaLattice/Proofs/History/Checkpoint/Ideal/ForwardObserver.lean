import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LoggedTape

/-! # A bounded public program for the same seeded submission and private tape -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointPermutation (Block)
open CheckpointPairFuel (cutoff cutoff_bound limit)
open SeededRecursiveUpdate (Seed)

private theorem cutoff_trace {X Y Z : Type} (P : RoK.OracleComp X Y (Option Z)) (p : X → Y)
    (h : ℕ) (fits : (P.trace p).length ≤ h) : (cutoff h P).trace p = P.trace p := by
  induction h generalizing P with
  | zero =>
    cases P with
    | pure => rfl
    | query => simp [RoK.OracleComp.trace] at fits
  | succ h ih =>
    cases P with
    | pure => rfl
    | query x f => exact congrArg ((x,p x) :: ·) (ih (f (p x)) (Nat.le_of_succ_le_succ fits))

variable {b : ℕ} (F : Family b) (slack m n N k cap : ℕ)

noncomputable def watch : Observer b cap (limit N m) := fun z t u =>
  let P := publicPlan (F z t).1 (List.ofFn z) (F z t).2 slack m u
  ⟨(fun _ => ()) <$> cutoff (limit N m) P, (cutoff_bound ..).map⟩

variable (z : Seed) (t : Word b) (u : Word cap) (p : World)
local notation "obs" => watch F slack m N cap

theorem watch_trace (budget : Guarded F N) :
    ((obs z t u).val.trace p) = (publicPlan (F z t).1 (List.ofFn z) (F z t).2 slack m u).trace p := by
  simp only [watch,RoK.OracleComp.trace_map]
  exact cutoff_trace _ _ _ (plan_size _ _ _ slack m N u p (budget z t))

theorem watch_width (x : Trial b cap) :
    (observed obs x).length ≤ 256 + b + cap + 2048*(3*N + 1 + m*(2*N)) :=
  observed_size obs x

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
