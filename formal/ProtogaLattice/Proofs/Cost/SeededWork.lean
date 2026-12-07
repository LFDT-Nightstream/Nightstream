import ProtogaLattice.Proofs.Security.Evidence.Lane
import Mathlib.Data.ENat.Lattice

/-! # Least work at a requested success probability over a 32-byte setup seed -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeededWork
open Protocols.IVC

noncomputable def minimum (wins : List UInt8 → List Bool → Prop) (fits : ℕ → MachineProfile → Prop) (target : ℚ) : ℕ∞ :=
  ⨅ w : {w : ℕ // ∃ (p : MachineProfile) (a : ℕ → ℕ) (A : Run a), fits w p ∧ p.Admits a A ∧
    target ≤ evidenceChance 32 A wins}, (w.val : ℕ∞)

theorem transfer {src dst : List UInt8 → List Bool → Prop} (price : MachineProfile → MachineProfile)
    (reduce : ∀ (p : MachineProfile) (a : ℕ → ℕ) (A : Run a), p.Admits a A →
      ∃ B : Run a, (price p).Admits a B ∧ evidenceChance 32 A src ≤ evidenceChance 32 B dst)
    (fits : ℕ → MachineProfile → Prop) (target : ℚ) :
    minimum dst fits target ≤ minimum src (fun w p => fits w (price p)) target := by
  apply le_iInf
  rintro ⟨w,p,a,A,allowed,adm,hit⟩
  obtain ⟨B,cost,chance⟩ := reduce p a A adm
  unfold minimum
  apply iInf_le_of_le ⟨w,price p,a,B,allowed,cost,hit.trans chance⟩
  exact le_rfl

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeededWork
