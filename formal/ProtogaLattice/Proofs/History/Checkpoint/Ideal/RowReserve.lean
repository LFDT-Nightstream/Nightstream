import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowDemand

/-! # Bit reserves for continuations after a partial replay -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Demand
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput
open Source (stream)

variable {C S α β D : Type} {m M w : ℕ} (u v : ℕ)

theorem public_fits (p : S → S) (a : Demand C S α m) (L reserve b : ℕ)
    (k : Option (α × ℕ) → Source C D β)
    (done : ∀ x r i, reserve + v*r ≤ i → Source.Fits u v (k (some (x,r))) i)
    (fail : ∀ i, Source.Fits u v (k none) i) (room : reserve + v*L + u*m ≤ b) :
    Source.Fits u v ((stream (publicRows p a L)).bind k) b := by
  induction a generalizing L b with
  | pure x => exact done x L b (by omega)
  | read next ih =>
    rw [Nat.mul_succ] at room
    exact ⟨by omega,fun c => ih c L _ (by omega)⟩
  | ask x next ih =>
    cases L with
    | zero => exact fail b
    | succ L =>
      rw [Nat.mul_succ] at room
      exact ih (p x) L b (by omega)

def Leaves (R : α → ℕ → Prop) : {m : ℕ} → Demand C S α m → Prop
  | m,.pure x => R x m
  | _,.ask _ next => ∀ y, Leaves R (next y)
  | _,.read next => ∀ c, Leaves R (next c)

theorem leaves_map {γ : Type} (R : α → ℕ → Prop) (f : γ → α) (a : Demand C S γ m)
    (ok : ∀ x r, R (f x) r) : Leaves R (a.map f) := by
  induction a with
  | pure x => exact ok x _
  | ask _ _ ih | read _ ih => exact ih

theorem leaves_then {γ : Type} (R : α → ℕ → Prop) (P : RoK.OracleComp S S γ)
    (f : γ → Demand C S α m) (ok : ∀ x, Leaves R (f x)) : Leaves R (thenDo P f) := by
  induction P with
  | pure x => exact ok x
  | query _ _ ih => exact ih

variable [DecidableEq S] (codec : Fin M ≃ S) (d : ℕ)

theorem private_fits (a : Demand C S α m) (h : Hist S) (f L b : ℕ)
    (k : Option (α × ℕ) → Source C (Packet w d) β) (R : α → ℕ → Prop)
    (keep : Leaves R a)
    (done : ∀ x j r i, R x j → u*j + v*r ≤ i → Source.Fits u v (k (some (x,r))) i)
    (fail : ∀ i, Source.Fits u v (k none) i) (room : u*m + v*L ≤ b) :
    Source.Fits u v ((stream (privateRows codec d a h f L)).bind k) b := by
  induction a generalizing h f L b with
  | pure x => exact done x _ L b keep room
  | read next ih =>
    rw [Nat.mul_succ] at room
    rw [Leaves] at keep
    exact ⟨by omega,fun c => ih c h f L _ (keep c) (by omega)⟩
  | ask x next ih =>
    rw [Leaves] at keep
    cases L with
    | zero => exact fail b
    | succ L =>
      rw [Nat.mul_succ] at room
      rw [privateRows.eq_def]
      dsimp only
      cases lookup x h with
      | some y => exact ih y h f L b (keep y) (by omega)
      | none =>
        cases f with
        | zero => exact fail b
        | succ f =>
          refine ⟨by omega,fun bits => ?_⟩
          dsimp only
          cases sample codec h d bits with
          | none => exact fail _
          | some y => exact ih y.val ((x,y.val)::h) f L (b-v) (keep y.val) (by omega)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Demand
