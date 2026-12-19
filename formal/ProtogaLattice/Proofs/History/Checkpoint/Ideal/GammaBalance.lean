import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaTransport
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaMean

/-! # The returned permutation contributes at most its original mass at each selected visit -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointGamma (E)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound mixed_bound)
open CheckpointInitialWalk (FreshProfile profile)
open CheckpointInitialAverage (capLoss restrict_mean)
open RoK.SelectedCheckpoint (inspect)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

open CheckpointRestoredInitial (splitCompletion withGamma)
variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (n : ℕ) (cost : World → ℝ) (pos : ∀ p, 0 ≤ cost p)
local notation "pick" => selected a seed A

noncomputable def arrivalAt (k : VisitKey) (p : World) : ℝ :=
  𝔼 t, (((retryAt a seed A n p t k).1.map (fun g => cost (edit k.1 p g))).getD 0)

variable (k : VisitKey)
local notation "paid" => arrivalAt a seed A n cost k

include pos in
theorem slice_transport {cs} (good : FreshProfile k.2 k.1 cs) :
    (𝔼 p : CheckpointInitialResample.Completion k.2 k.1 cs,
      if reached pick p.val k then paid p.val else 0) ≤
    𝔼 p : CheckpointInitialResample.Completion k.2 k.1 cs,
      if reached pick p.val k then cost p.val else 0 := by
  rw [CheckpointRestoredInitial.mean good, CheckpointRestoredInitial.mean good]
  refine expect_le_expect fun ref _ => expect_le_expect fun α _ =>
    expect_le_expect fun β _ => ?_
  conv_lhs => rw [Finset.expect_comm]
  conv_rhs => rw [Finset.expect_comm]
  refine expect_le_expect fun junk _ => ?_
  let world := fun g => CheckpointRestoredInitial.restore good ref (α,β,g,junk)
  let test := fun g => reached pick (world g).val k
  refine le_trans (le_of_eq ?_) (transport test n (fun g => cost (world g).val) (fun g => pos _))
  refine expect_congr rfl fun g _ => ?_
  have same (y : E) : edit k.1 (world g).val y = (world y).val := by
    rw [edit_eq good]
    simp only [world,withGamma,CheckpointRestoredInitial.restore,Equiv.apply_symm_apply]
  have read : gammaAt k.1 (world g).val = g := by
    change (splitCompletion good (world g)).2.2.2.1 = g
    simp only [world,CheckpointRestoredInitial.restore,Equiv.apply_symm_apply]
  have ok : FreshProfile k.2 k.1 (profile (world g).val k.1) := (world g).property.2.symm ▸ good
  change (if test g then paid (world g).val else 0) = _
  have eq : trial (fun p => reached pick p k) k.1 (world g).val = test := by
    funext y
    rw [trial,same]
  simp only [arrivalAt,retryAt,ite_eq_left ok,read,eq,same]

include pos in
theorem key_transport (w : World) (ag : RoK.Agrees w k.2)
    (fresh : k.1 ∉ k.2.map Prod.fst) (room : k.2.length+6 ≤ Params.v1Modulus^12) :
    (𝔼 p : CheckpointInitialAverage.Worlds k.2, if reached pick p.val k then paid p.val else 0) ≤
    𝔼 p : CheckpointInitialAverage.Worlds k.2, if reached pick p.val k then cost p.val else 0 := by
  rw [← sub_nonpos,← expect_sub_distrib]
  refine le_trans (restrict_mean ⟨w,ag⟩ fresh _ 0 le_rfl 0 le_rfl k.2.length le_rfl room ?_ ?_)
    (by rw [zero_mul,add_zero])
  · intro cs good _
    rw [expect_sub_distrib,sub_nonpos]
    exact slice_transport a seed A n cost pos k good
  · intro p dirty
    simp only [arrivalAt,retryAt,ite_eq_right dirty,Option.map_none,Option.getD_none,Fintype.expect_const,
      ite_self,sub_nonpos]
    split <;> first | exact pos _ | exact le_rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
