import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConsumedWord

/-! # Preserving ordered public calls under padding after the last sampler request -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Demand
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile
open RoK (OracleComp)
open Source (stream)

variable {C S α D β : Type} {m u v : ℕ} (cc : Word u ≃ C) (pc : Word v ≃ D)
  (k : Option (α × ℕ) → Source C D β)

variable (p : S → S) (plan : Demand C S α m) (L b : ℕ) (t : Word b)

theorem forward_prefix :
    let xs := ((stream (publicRows p plan L)).bind k).consumed cc pc b t
    (forwardBits cc pc k plan L b (Source.pad b xs)).trace p =
      (forwardBits cc pc k plan L b t).trace p := by
  induction plan generalizing L b with
  | pure => rfl
  | read next ih =>
    simp only [publicRows,stream,Source.bind,Source.consumed,forwardBits]
    split
    · rw [Source.pull_pad]
      exact ih _ _ _ _
    · rfl
  | ask x next ih =>
    cases L with
    | zero => rfl
    | succ L => exact congrArg ((x,p x) :: ·) (ih (p x) L b t)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Demand
