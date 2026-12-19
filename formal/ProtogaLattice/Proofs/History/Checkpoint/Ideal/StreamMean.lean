import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowDemand
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.MeterMean

/-! # Expected length of a stream including its continuation -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Source
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset Fintype
open scoped BigOperators

variable {C D α : Type} [Fintype C] [Nonempty C] [Fintype D] [Nonempty D] (u v : ℕ)

noncomputable def mean (p : Source C D α) : ℝ := p.law u v fun _ i => i

theorem shift (p : Source C D α) (b : ℕ) :
    p.law u v (fun _ i => ((b+i:ℕ):ℝ)) = b + p.mean u v := by
  induction p generalizing b with
  | finish => simp [law,mean]
  | coin next ih | packet next ih =>
    rw [law,mean,law]
    simp only [← Nat.add_assoc,ih]
    simp only [Nat.cast_add,expect_add_distrib,Fintype.expect_const,add_assoc]

theorem mean_coin (next : C → Source C D α) :
    (coin next).mean u v = u + 𝔼 c, (next c).mean u v := by
  rw [mean,law]
  simp only [shift,expect_add_distrib,Fintype.expect_const]

theorem mean_packet (next : D → Source C D α) :
    (packet next).mean u v = v + 𝔼 c, (next c).mean u v := by
  rw [mean,law]
  simp only [shift,expect_add_distrib,Fintype.expect_const]

theorem mean_nonneg (p : Source C D α) : 0 ≤ p.mean u v := by
  induction p with
  | finish => simp [mean,law]
  | coin next ih => rw [mean_coin]; exact add_nonneg (Nat.cast_nonneg _) (expect_nonneg fun c _ => ih c)
  | packet next ih => rw [mean_packet]; exact add_nonneg (Nat.cast_nonneg _) (expect_nonneg fun c _ => ih c)

omit [Nonempty C] [Nonempty D] in
theorem mean_finish (a : α) : (finish a : Source C D α).mean u v = 0 := by simp [mean,law]

variable {S β : Type} {m : ℕ}

theorem public_mean (p : Equiv.Perm S) (a : Demand C S α m) (L : ℕ)
    (k : Option (α × ℕ) → Source C D β) (pay : α → ℝ) (pos : ∀ x, 0 ≤ pay x)
    (stop : (k none).mean u v = 0) (done : ∀ t r, let x := (a.supply t).erase.run p
      (k (some (x,r))).mean u v ≤ pay x) :
    ((stream (Demand.publicRows p a L)).bind k).mean u v ≤
      𝔼 t, ((u:ℝ) * (a.supply t).retries p + pay ((a.supply t).erase.run p)) := by
  induction a generalizing L with
  | pure x =>
    simp only [Demand.publicRows,stream,bind,Demand.supply,Plan.retries,Plan.erase,RoK.OracleComp.run,
      Nat.cast_zero,mul_zero,zero_add,Fintype.expect_const]
    exact done (Classical.arbitrary _) L
  | read next ih =>
    rw [Demand.publicRows,stream,bind,mean_coin,Retry.mean_step]
    conv_lhs => rw [← Fintype.expect_const (ι := C) (u:ℝ),← expect_add_distrib]
    refine expect_le_expect fun c _ => ?_
    refine (add_le_add (le_refl (u:ℝ)) (ih c L (fun t => done (c,t)))).trans_eq ?_
    simp only [Demand.supply,Plan.retries,Plan.erase,Nat.cast_add,Nat.cast_one,mul_add,mul_one,
      expect_add_distrib,Fintype.expect_const]
    ring
  | ask x next ih =>
    cases L with
    | zero =>
      rw [Demand.publicRows,stream,bind,stop]
      exact expect_nonneg fun _ _ => add_nonneg (mul_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)) (pos _)
    | succ L => exact ih (p x) L done

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Source
