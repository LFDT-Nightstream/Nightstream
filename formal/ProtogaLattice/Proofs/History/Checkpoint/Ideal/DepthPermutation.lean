import ProtogaLattice.Proofs.History.Checkpoint.Ideal.DepthPrediction

/-! # Prediction with the full sampled permutation available to the decoder -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open SeededRecursiveUpdate (Seed)
open Rows.Sampler (randomWidth confirmedRun confirmedLimit confirmPlan forwardLimit confirmedRate)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

namespace Depth
variable {X : Type} [DecidableEq X] (addr : X)

def force (p : Equiv.Perm X) (y : X) := p.trans (Equiv.swap (p addr) y)

theorem force_at (p : Equiv.Perm X) (y : X) : force addr p y addr = y := by
  simp [force]

theorem force_twice (p : Equiv.Perm X) (y : X) :
    force addr (force addr p y) (p addr) = p := by
  ext x
  rw [force,force_at,Equiv.swap_comm]
  simp [force]

def exchange : Equiv.Perm (Equiv.Perm X × X) :=
  Function.Involutive.toPerm (fun z => (force addr z.1 z.2,z.1 addr)) (by
    rintro ⟨p,y⟩
    exact Prod.ext (force_twice addr p y) (force_at addr p y))

variable [Fintype X] [Nonempty X]

theorem force_law (g : Equiv.Perm X → X → ℝ) :
    (𝔼 p, 𝔼 y, g (force addr p y) y) = 𝔼 p : Equiv.Perm X, g p (p addr) := by
  have eq := Fintype.expect_equiv (exchange addr)
    (fun z => g (force addr z.1 z.2) z.2) (fun z => g z.1 (z.1 addr)) (by
      rintro ⟨p,y⟩
      change g (force addr p y) y = g (force addr p y) (force addr p y addr)
      rw [force_at])
  rw [← univ_product_univ,expect_product,expect_product] at eq
  simpa only [Fintype.expect_const] using eq

theorem full_prediction {C R : Type} [Fintype C] [Fintype R] [Nonempty R]
    (guess : C → R → Equiv.Perm X → Fin 64) (k : ℕ) (size : Fintype.card C ≤ 2^k) :
    ∃ f : X → Fin 64, ∀ c, (𝔼 r, 𝔼 p : Equiv.Perm X,
      indicator (f (p addr) = guess c r p)) ≤
      ((k+Fintype.card X/44+2:ℕ) : ℝ) / Fintype.card X := by
  obtain ⟨f,small⟩ := prediction
    (fun c (z : R × Equiv.Perm X) y => guess c z.1 (force addr z.2 y)) k size
  refine ⟨f,fun c => ?_⟩
  have h := small c
  rw [← univ_product_univ,expect_product] at h
  refine le_trans (le_of_eq (expect_congr rfl fun r _ => ?_)) h
  exact (force_law addr (fun p y => indicator (f y = guess c r p))).symm

end Depth
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
