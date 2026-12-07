import ProtogaLattice.Proofs.History.Checkpoint.Sampling.UnusedSampler

/-! # Finite bit tapes for repeated final-block proposals -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockSampling
open AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile Finset Fintype
open scoped BigOperators

def mapTape {R S : Type} (draw : R → S) : (n : ℕ) → Retry.Tape R n → Retry.Tape S n
  | 0,_ => ()
  | n+1,(r,rs) => (draw r,mapTape draw n rs)

theorem sample_retries {R S : Type} [Fintype R] [Fintype S] [Nonempty R] [Nonempty S]
    (draw : R → S) (δ : ℝ)
    (one : ∀ f : S → ℝ, (∀ y, 0 ≤ f y) → (∀ y, f y ≤ 1) → |(𝔼 r, f (draw r)) - (𝔼 y, f y)| ≤ δ)
    (n : ℕ) (stat : Retry.Tape S n → ℝ) (lo : ∀ ys, 0 ≤ stat ys) (hi : ∀ ys, stat ys ≤ 1) :
    |(𝔼 rs : Retry.Tape R n, stat (mapTape draw n rs)) - (𝔼 ys, stat ys)| ≤ n * δ := by
  induction n with
  | zero =>
    have eq : (fun rs : Retry.Tape R 0 => stat (mapTape draw 0 rs)) = (fun _ => stat ()) := rfl
    rw [eq,Fintype.expect_const]
    have same : stat = fun _ => stat () := funext fun ys => by cases ys; rfl
    conv_lhs => rhs; rw [same,Fintype.expect_const]
    simp
  | succ n ih =>
    rw [Retry.mean_step,Retry.mean_step stat]
    let tail := fun y => 𝔼 ys : Retry.Tape S n, stat (y,ys)
    have changeTail := InteractiveGame.mean_bias
      (fun r : R => 𝔼 rs : Retry.Tape R n, stat (draw r,mapTape draw n rs)) (fun r => tail (draw r))
      (n*δ) (fun r => ih (fun ys => stat (draw r,ys)) (fun ys => lo _) (fun ys => hi _))
    have changeHead := one tail (fun y => expect_nonneg fun ys _ => lo _) (fun y => expect_le univ_nonempty fun ys _ => hi _)
    calc
      _ ≤ |(𝔼 r : R, 𝔼 rs : Retry.Tape R n, stat (draw r,mapTape draw n rs)) - (𝔼 r, tail (draw r))| +
          |(𝔼 r, tail (draw r)) - (𝔼 y, tail y)| := abs_sub_le ..
      _ ≤ _ := (add_le_add changeTail changeHead).trans_eq (by push_cast; ring)
end ProtogaLattice.Exec.IVC.CheckpointBlockSampling
