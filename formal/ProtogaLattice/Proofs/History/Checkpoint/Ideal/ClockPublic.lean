import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ClockReader

/-! # Original permutation calls share the clock with the selected replay -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Clock
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput
open Source (stream)

variable {C S α β D : Type} {m u v : ℕ} (cc : Word u ≃ C) (pc : Word v ≃ D) (p : S → S)

def original (k : Option (α × ℕ) → Reader β) : {m : ℕ} → Demand C S α m → ℕ → Reader β
  | _,.pure x,L => k (some (x,L))
  | _,.read next,L => draw cc fun x => original k (next x) L
  | _,.ask _ _,0 => k none
  | _,.ask x next,L+1 => debit 1 fun _ => original k (next (p x)) L

theorem original_agrees (k : Option (α × ℕ) → Reader β)
    (s : Option (α × ℕ) → Source C D β) (base rate : ℕ) (pos : 0 < rate)
    (R : α → Prop)
    (done : ∀ x r i, R x → base + rate*r ≤ i → Agrees cc pc (k (some (x,r))) (s (some (x,r))) i)
    (fail : ∀ i, Agrees cc pc (k none) (s none) i)
    (a : Demand C S α m) (L i : ℕ) (room : base + rate*L ≤ i)
    (valid : ∀ (b : Retry.Tape C m) x r,
      ((Demand.publicRows (D := D) p a L).run u v b ()).1 = some (x,r) → R x) :
    Agrees cc pc (original cc p k a L) ((stream (Demand.publicRows p a L)).bind s) i := by
  induction a generalizing L i with
  | pure x =>
    have fill (j : ℕ) : Nonempty (Retry.Tape C j) := by
      induction j with
      | zero => exact ⟨()⟩
      | succ j ih => exact ⟨(cc (fun _ => false),Classical.choice ih)⟩
    exact done x L i (valid (Classical.choice (fill _)) x L rfl) room
  | read next ih =>
    simp only [original,Demand.publicRows,stream,Source.bind]
    exact coin_agrees _ _ fun x => ih x L i room fun b => valid (x,b)
  | ask x next ih =>
    cases L with
    | zero => exact fail i
    | succ L =>
      rw [Nat.mul_succ] at room
      rw [original]
      exact debit_agrees _ _ (by omega) (ih (p x) L _ (by omega) valid)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Clock
