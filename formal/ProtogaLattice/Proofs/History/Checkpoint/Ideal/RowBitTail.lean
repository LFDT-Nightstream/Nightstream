import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowBitMean
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.StreamTail

/-! # Exhaustion probability and change of any report event at a bit limit -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open Lazy (Source Word)
open HistoryFoldCollision
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d L B : ℕ)
local notation "u" => 320+slack
local notation "v" => 1024*d
local notation "tree" => requests a seed A slack m n N d L
local notation "runBits" => compact a seed A slack m n N d L
local notation "size" => reserve slack m d L
attribute [local irreducible] result Finset.expect requests compact program reserve

theorem exhaustion (p : World) :
    (𝔼 t, indicator (runBits p B t = none)) = (tree p).law u v (fun _ i => indicator (B < i)) := by
  rw [short_law a seed A slack m n N d L p B (fun z => indicator (z = none))]
  have eq (x : Option (ReturnProof a seed)) (i : ℕ) :
      (if i ≤ B then indicator (some x = none) else indicator (none = (none : Option (Option (ReturnProof a seed))))) =
        indicator (B < i) := by
    by_cases h : i ≤ B <;> simp [indicator,h,← not_le]
  exact congrArg (fun f => (tree p).law u v f) (funext fun x => funext (eq x))

theorem report_change (p : World) (event : Option (ReturnProof a seed) → Prop) (miss : ¬event none) :
    (𝔼 t, indicator (event (runBits p size t).join)) ≤
      (𝔼 t, indicator (event (runBits p B t).join)) + 𝔼 t, indicator (runBits p B t = none) := by
  rw [compact_law a seed A slack m n N d L p (fun z => indicator (event z)),
    ← requests_law a seed A slack m n N d L p (fun z => indicator (event z)),
    short_law a seed A slack m n N d L p B (fun z => indicator (event z.join)),exhaustion]
  have empty : indicator (event none) = 0 := by simp [indicator,miss]
  simp only [Option.join_some,Option.join_none,empty]
  exact Source.event_loss u v (tree p) B event

noncomputable def bitLoss (N m slack d B : ℕ) := bitMean N m slack d / ((B:ℝ)+1)

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5)
include budget room

theorem exhaustion_bound :
    (𝔼 p : World, 𝔼 t, indicator (runBits p B t = none)) ≤ bitLoss N m slack d B := by
  simp_rw [exhaustion]
  refine le_trans (expect_le_expect fun p _ => Source.tail u v (tree p) B) ?_
  rw [bitLoss,div_eq_mul_inv]
  simp only [div_eq_mul_inv,← Finset.expect_mul]
  exact mul_le_mul_of_nonneg_right (requests_mean a seed A slack m n N d budget room L) (by positivity)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
