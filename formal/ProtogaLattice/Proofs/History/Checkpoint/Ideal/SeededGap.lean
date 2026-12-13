import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SeededSubmission

/-! # Comparing work factors for false acceptance and the increase in replay loss -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private.Seeded
open Protocols.IVC AdaptiveFoldGame LaneCost CheckpointBlockWork CheckpointVerifierBudget
  Finset Fintype
open CheckpointBlockChosen (World)
open Kind14History (Seed)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] drive Lost Reports Failed
set_option maxRecDepth 4096
open Kind14Work (fitsPrice tableWorkFactor falseFile)

noncomputable def gapWork (target : ℝ) : ℕ∞ :=
  ⨅ w : {w : ℕ // ∃ (p : MachineProfile) (bits : ℕ → ℕ) (A : Run bits),
    fitsPrice w p ∧ TabulatedControl.Admits p bits A ∧ target ≤ gap A},
    (w.val : ℕ∞)

attribute [local irreducible] gap evidenceChance pinned ideal

theorem work_le_gap (target : ℚ) : tableWorkFactor target ≤ gapWork target := by
  apply le_iInf
  rintro ⟨w,p,b,A,fit,adm,large⟩
  have success : target ≤ evidenceChance 32 A falseFile := by
    exact_mod_cast large.trans (comparison A).2
  unfold tableWorkFactor
  exact iInf_le_of_le ⟨w,p,b,A,fit,adm,success⟩ le_rfl

theorem gap_le_work (target : ℚ) :
    gapWork ((1 - 1/2^100) * target) ≤ tableWorkFactor target := by
  apply le_iInf
  rintro ⟨w,p,b,A,fit,adm,success⟩
  have hit : (target : ℝ) ≤ evidenceChance 32 A falseFile := by exact_mod_cast success
  have large := (mul_le_mul_of_nonneg_left hit (by norm_num : (0 : ℝ) ≤ 1 - 1/2^100)).trans
    (comparison A).1
  unfold gapWork
  exact iInf_le_of_le ⟨w,p,b,A,fit,adm,large⟩ le_rfl

theorem transfer_cost (target : ℚ) (W : ℕ)
    (transfer : ∀ w < W, ∀ (p : MachineProfile) (bits : ℕ → ℕ) (A : Run bits),
      fitsPrice w p → TabulatedControl.Admits p bits A →
      pinned A long < ideal A + (1 - 1/2^100) * target) :
    (W : ℕ∞) ≤ tableWorkFactor target := by
  apply le_trans _ (gap_le_work target)
  apply le_iInf
  rintro ⟨w,p,b,A,fit,adm,large⟩
  unfold gap at large
  have enough : W ≤ w := by
    by_contra! lt
    have h := transfer w lt p b A fit adm
    rw [le_sub_iff_add_le, add_comm] at large
    exact h.not_ge large
  exact_mod_cast enough

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private.Seeded
