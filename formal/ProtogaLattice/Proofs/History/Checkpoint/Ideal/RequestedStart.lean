import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RequestedLog

/-! # Original forward calls use the public permutation and request only retry coins -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Demand
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile
open Finset Fintype
open scoped BigOperators

variable {C D S α : Type} {m : ℕ} (p : Equiv.Perm S)

def original : {i : ℕ} → Demand C S α i → Supply C D Unit i 0
  | _,.pure _ => .done ()
  | _,.ask x next => original (next (p x))
  | _,.read next => .coin fun c => original (next c)

theorem original_cost (u v : ℕ) (plan : Demand C S α m) (t : Retry.Tape C m) :
    ((plan.original (D := D) p).run u v t ()).2 = u * (plan.supply t).retries p := by
  induction plan with
  | pure => simp [original,supply,Plan.retries,Supply.run]
  | ask x next ih => exact ih (p x) t
  | read next ih =>
    obtain ⟨x,t⟩ := t
    simp only [original,supply,Supply.run,Plan.retries,ih,Nat.mul_succ]
    exact Nat.add_comm _ _

theorem original_law [Fintype C] [Nonempty C] [Fintype D] [Nonempty D] (u v : ℕ)
    (plan : Demand C S α m) (fill : Retry.Tape C m) (g : Retry.Tape C m → ℕ → ℝ) :
    (Source.stream (((plan.original (D := D) p).record fill).map Prod.fst)).law u v g =
      𝔼 t, g (splice m t fill ((plan.supply t).retries p)) (u * (plan.supply t).retries p) := by
  rw [Source.stream_law]
  apply expect_congr rfl
  intro t _
  have unit (f : Retry.Tape D 0 → ℝ) : (𝔼 s, f s) = f () := by
    have h (s : Retry.Tape D 0) : f s = f () := by cases s; rfl
    simp only [h,Fintype.expect_const]
  erw [unit,Supply.run_map,Supply.run_record]
  dsimp only
  erw [original_cost,original_cost,one_mul]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Demand
