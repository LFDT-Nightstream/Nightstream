import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BlockDraw

/-! # Conditional distribution after revealing a fresh permutation input -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset Fintype
open scoped BigOperators

variable {S α : Type} [DecidableEq S] {M w : ℕ}
variable {x : S} {h : Hist S} (fresh : x ∉ h.map Prod.fst)

def rebase (b y : Unused h) : Reference x b.val h ≃ Reference x y.val h where
  toFun p := ((CheckpointFullOutput.split fresh y)
    ⟨p.val,(RoK.agrees_cons.mp p.property).2⟩).1
  invFun p := ((CheckpointFullOutput.split fresh b)
    ⟨p.val,(RoK.agrees_cons.mp p.property).2⟩).1
  left_inv p := by
    apply Subtype.ext
    change replace (replace p.val x y.val) x b.val = p.val
    exact (congrArg (replace (replace p.val x y.val) x) (show p.val x = b.val from
      (RoK.agrees_cons.mp p.property).1).symm).trans (replace_back ..)
  right_inv p := by
    apply Subtype.ext
    change replace (replace p.val x b.val) x y.val = p.val
    exact (congrArg (replace (replace p.val x b.val) x) (show p.val x = y.val from
      (RoK.agrees_cons.mp p.property).1).symm).trans (replace_back ..)

variable [Fintype S]
include fresh

theorem deferred (base : Completion h) (pay : S → Equiv.Perm S → ℝ) :
    (𝔼 p : Completion h, pay (p.val x) p.val) =
      𝔼 y : Unused h, 𝔼 q : Reference x y.val h, pay y.val q.val := by
  let b : Unused h := ⟨base.val x,current_unused fresh base⟩
  rw [independent fresh b,expect_comm]
  apply expect_congr rfl
  intro y _
  refine Fintype.expect_equiv (rebase fresh b y) _ _ fun p => ?_
  change pay (replace p.val x y.val x) (replace p.val x y.val) =
    pay y.val (replace p.val x y.val)
  rw [replace_at]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
