import ProtogaLattice.Proofs.History.Recovery.OutputBudget
import ProtogaLattice.Implementation.Machines.Bytecode.TabulatedControl
import Mathlib.Tactic.Linarith

/-! # Clear-file work under structural and table-aware control costs -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work

open Protocols.IVC

/-- One unit per finite-control unit, random tape bit and expected transition on a 256-bit
seed. Any advice retained from preprocessing must reside in the machine's finite control. -/
def price (p : MachineProfile) : ℕ :=
  p.control + p.tape.eval 256 + p.time.eval 256

def fitsPrice (w : ℕ) (p : MachineProfile) : Prop := price p ≤ w

theorem output_cost {w : ℕ} {p : MachineProfile} {a : ℕ → ℕ} {A : Run a} {target : ℚ}
    (fits : fitsPrice w p) (admitted : p.Admits a A)
    (success : target ≤ evidenceChance 32 A falseFile) :
    4 * 8205980991 * target ≤ (w : ℚ)^2 := by
  have bound := evidence_of_output_length falseFile 8205980991 (by decide)
    Kind14OutputBudget.false_file_length p a A admitted
  have capacity := (le_div_iff₀ (by positivity)).mp (success.trans bound)
  unfold meanOutputBudget at capacity
  push_cast at capacity
  have budget : p.control + p.time.eval 256 ≤ w := by
    unfold fitsPrice price at fits
    omega
  have square := Nat.pow_le_pow_left budget 2
  have limit : ((p.control : ℚ) + p.time.eval 256)^2 ≤ (w : ℚ)^2 := by exact_mod_cast square
  linarith only [capacity, limit, sq_nonneg ((p.control : ℚ) - p.time.eval 256)]

theorem half_success_floor : (128110 : ℕ∞) ≤ workFactor fitsPrice (1/2) := by
  apply le_iInf
  rintro ⟨w,p,a,A,fits,admitted,success⟩
  have cost := output_cost fits admitted success
  have lower : 128110 ≤ w := by
    by_contra! h
    have small : (w : ℚ)^2 ≤ 128109^2 := by
      exact_mod_cast Nat.pow_le_pow_left (show w ≤ 128109 by omega) 2
    linarith only [cost, small]
  exact_mod_cast lower

/-- Least price when finite control also charges for instruction tables and alphabet maps. -/
noncomputable def tableWorkFactor (target : ℚ) : ℕ∞ :=
  ⨅ w : {w : ℕ // ∃ (p : MachineProfile) (a : ℕ → ℕ) (A : Run a),
    fitsPrice w p ∧ TabulatedControl.Admits p a A ∧ target ≤ evidenceChance 32 A falseFile},
    (w.val : ℕ∞)

theorem workFactor_le_tableWorkFactor (target : ℚ) :
    workFactor fitsPrice target ≤ tableWorkFactor target := by
  apply le_iInf
  rintro ⟨w,p,a,A,fits,admitted,success⟩
  unfold workFactor SeededWork.minimum
  apply iInf_le_of_le ⟨w,p,a,A,fits,TabulatedControl.structural_of_admits admitted,success⟩
  exact le_rfl

theorem table_half_success_floor : (128110 : ℕ∞) ≤ tableWorkFactor (1/2) :=
  half_success_floor.trans (workFactor_le_tableWorkFactor _)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work
