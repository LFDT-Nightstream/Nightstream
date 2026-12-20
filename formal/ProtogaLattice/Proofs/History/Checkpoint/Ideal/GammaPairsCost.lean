import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaPairsProgram

/-! # Query caps and expected forward calls for the two recorded forks -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointGamma (E)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] retained result certificate candidate joinForks
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (slack m n : ℕ)

local notation "driver" => forkProgram a seed A slack m n
local notation "charge" => readCost a seed A slack m
local notation "dest" => landing a seed A n
open CheckpointPairFuel (limit)
variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)

include budget in
theorem fork_worst (t : Retry.Tape E n) (b : Bits slack m) (p : World) :
    (((driver) t b).trace p).length ≤ N + 6 + n * N + 2 * limit N m := by
  rw [fork_trace]
  refine Nat.add_le_add (worst_queries a seed A n N budget p t) ?_
  have each (w : World) : charge b w ≤ limit N m := by
    unfold readCost
    split
    · exact Nat.zero_le _
    · exact reading_bound a seed A slack m b w N budget
  cases dest p t with
  | none => exact Nat.zero_le _
  | some q =>
    rw [two_mul]
    exact Nat.add_le_add (each p) (each q)

noncomputable def forkCost (N slack : ℕ) : ℝ := (N:ℝ) + 6 + N*N + 2 * replayCalls N 0 slack

noncomputable def avgRead (p : World) : ℝ := 𝔼 b, (charge b p:ℝ)

theorem read_nonneg (p : World) : 0 ≤ avgRead a seed A slack m p :=
  expect_nonneg fun _ _ => Nat.cast_nonneg _

include budget room in
theorem fork_expected :
    (𝔼 p : World, 𝔼 t, 𝔼 b, ((((driver) t b).trace p).length:ℝ)) ≤ forkCost N slack := by
  refine two_charges a seed A n N budget room _
    (fun p t => (((program a seed A n t).trace p).length:ℝ)) (avgRead a seed A slack m)
    (read_nonneg a seed A slack m) _ _ (expected_queries a seed A n N budget room) ?_ ?_
  · refine le_trans (le_of_eq ?_) (reading_mean a seed A slack m N budget room)
    refine expect_congr rfl fun p _ => ?_
    by_cases bad : escape a seed A p <;> simp [avgRead,readCost,bad]
  · intro p t
    simp only [fork_trace,Nat.cast_add,expect_add_distrib,Fintype.expect_const]
    cases dest p t with
    | none =>
      simp only [Option.map_none,Option.getD_none,Nat.cast_zero,Fintype.expect_const,add_zero]
      exact le_add_of_nonneg_right (read_nonneg ..)
    | some q =>
      simp only [Option.map_some,Option.getD_some,Nat.cast_add,expect_add_distrib,avgRead,add_assoc,le_refl]

theorem cost_margin : forkCost (2^20) 16 < 2^43 := by
  norm_num [forkCost,replayCalls,replayDraws,inflation]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
