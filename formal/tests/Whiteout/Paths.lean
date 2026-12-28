import ProtogaLattice.Proofs.Compression.Fresh.Direct.Joint

/-! # Reaching and clearing the joint application checks -/

namespace Whiteout

open ProtogaLattice.Compression ProtogaLattice.Compression.Game
open ProtogaLattice.Exec.IVC.HeterogeneousFresh ProtogaLattice.Exec.IVC.DirectFresh

def Reach {α : Type} (g : Game α) (x : α) : Prop :=
  ∀ P, g.Avoids P → P x

theorem reach_collect (k : ℕ) {α : Fin k → Type} (g : ∀ c, Game (Option (α c)))
    (o : ∀ c, α c) (each : ∀ c, Reach (g c) (some (o c))) :
    Reach (collect k g) (some o) := by
  induction k with
  | zero =>
    intro P h
    rw [show o = fun c => c.elim0 from funext fun c => c.elim0]
    exact h
  | succ k ih =>
    intro P h
    rw [collect, avoids_bind] at h
    have first := each 0 _ h
    dsimp only at first
    rw [avoids_bind] at first
    have rest := ih (fun c => g c.succ) (Fin.tail o) (fun c => each c.succ) _ first
    change P (some (Fin.cons (o 0) (Fin.tail o))) at rest
    rwa [Fin.cons_self_tail] at rest

theorem joint_clear {K : Type} [Field K] [Fintype K] [DecidableEq K] {groups k eqs w : ℕ}
    (B : Fin groups → DirectBatch K k eqs) (owner : Fin k → Fin groups)
    (A : Fin k → Fin eqs → ℕ → ℕ → K) (W : ℕ → K)
    (degrees : ∀ g, (B g).Degree) (routing : ∀ g j, owner ((B g).run j) = g)
    (o : BatchResults B) (v : Fin k → Fin eqs → K)
    (reached : ∀ g, Reach (freshPart B A W w g) (some (o g)))
    (checked : ∀ g, (o g).2.2.2.2 = terminal (B g) (o g) v)
    (mainReached : ∃ z, Reach (scalarMainGame w k eqs W (scalarWeights B owner A o) v) (some z)) :
    Cleared B A W w := by
  have sound := jointGame_avoids (w := w) B owner A W degrees routing
  rw [jointGame, avoids_bind] at sound
  have fresh := reach_collect groups _ o reached _ sound
  have next := fresh v
  dsimp only at next
  rw [ite_eq_left checked, avoids_bind] at next
  obtain ⟨z, main⟩ := mainReached
  exact main _ next rfl

end Whiteout
