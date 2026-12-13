import ProtogaLattice.Proofs.History.Checkpoint.Ideal.StoppedDraw
import ProtogaLattice.Proofs.History.Extraction.Stages.Coverage

/-! # Running each reached private trial once and carrying its cost on abort -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset Fintype
open scoped BigOperators
open FinalResponse
variable {X Y R : Type} (trial : X → Option R × ℕ) (test : R → Bool)

def untilMatch : (n : ℕ) → Retry.Tape X n → Option R × ℕ
  | 0,_ => (none,0)
  | n+1,(x,t) =>
    let step := trial x
    if done test step.1 then step else
      let tail := untilMatch n t
      (tail.1,step.2 + tail.2)

theorem until_eq (d : X → Option R) (same : ∀ x, (trial x).1 = d x) (n : ℕ) (t : Retry.Tape X n) :
    untilMatch trial test n t =
      let stoppedAt := Retry.search (done test ∘ d) n t
      (stoppedAt.1.bind d,prefixCost (fun x => (trial x).2) n t stoppedAt.2) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨x,t⟩ := t
    simp only [untilMatch,Retry.search,Function.comp_apply,same]
    cases hit : done test (d x) with
    | true => simp [prefixCost,prefix_zero,Prod.ext_iff,same]
    | false => simp [ih,prefixCost]

variable [Fintype X] [Nonempty X] [Fintype Y] [Nonempty Y]

theorem until_spent (d : X → Option R) (same : ∀ x, (trial x).1 = d x)
    (accept : Y → Bool) (price : Y → ℕ) (n : ℕ)
    (work : (𝔼 x, ((trial x).2:ℝ)) ≤ 𝔼 y, (price y:ℝ))
    (cont : Retry.rejects (done test ∘ d) ≤ Retry.rejects accept) :
    (𝔼 t, ((untilMatch trial test n t).2:ℝ)) ≤
      𝔼 t, (prefixCost price n t (Retry.search accept n t).2:ℝ) := by
  have lo : 0 ≤ Retry.rejects (done test ∘ d) := expect_nonneg fun _ _ => by split <;> norm_num
  simp only [until_eq trial test d same,search_cost]
  exact mul_le_mul work (calls_mono lo cont n) (Retry.calls_nonneg lo n)
    (expect_nonneg fun _ _ => by positivity)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
