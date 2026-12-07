import ProtogaLattice.Proofs.History.Checkpoint.Selection.OutputMass

/-! # False acceptance on a fresh seed for files with accepting reference seeds -/

namespace ProtogaLattice.Exec.IVC.CheckpointReferenceFiles
open AdaptiveFoldGame Kind14History Finset Fintype
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
variable (A : Seed → List Bool) (files : Finset (List Bool)) (reference : List Bool → Seed)

def accepted (s : Submission) (z : Seed) :=
  Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ()

def success (z : Seed) :=
  ∃ s, Kind14Arguments.decode (A z) = some s ∧ CheckpointSeedBinding.reported s (reference (A z)) z

def covered (z : Seed) :=
  Kind14Work.falseFile (List.ofFn z) (A z) ∧ A z ∈ files ∧
    ∃ s, Kind14Arguments.decode (A z) = some s ∧ accepted s (reference (A z))

theorem files_present (z : Seed) (s : Submission) (h : CheckpointChosenOutputMass.bad A z)
    (read : Kind14Arguments.decode (A z) = some s) : s.file.isSome := by
  obtain ⟨t,dec,ok,absent⟩ := CheckpointChosenOutputMass.decoded A z h
  cases Option.some.inj (dec.symm.trans read)
  exact Kind14Work.file_present s z ok absent

attribute [local irreducible] covered success accepted
set_option maxRecDepth 4096 in
theorem rate :
    (𝔼 z : Seed, if covered A files reference z then (1:ℝ) else 0) ≤
      ((files.image reference).card : ℝ) * (1 / 2^256) +
        𝔼 z : Seed, if success A reference z then (1:ℝ) else 0 := by
  let refs := files.image reference
  have point (z : Seed) : (if covered A files reference z then (1:ℝ) else 0) ≤
      (∑ w ∈ refs, if w = z then (1:ℝ) else 0) + if success A reference z then (1:ℝ) else 0 := by
    by_cases h : covered A files reference z
    · rw [ite_eq_left h]
      unfold covered at h
      obtain ⟨bad,mem,s,read,first⟩ := h
      unfold accepted at first
      obtain ⟨t,dec,ok,_⟩ := CheckpointChosenOutputMass.decoded A z bad
      cases Option.some.inj (dec.symm.trans read)
      by_cases eqn : reference (A z) = z
      · have member : z ∈ refs := eqn ▸ mem_image_of_mem reference mem
        simp only [Finset.sum_ite_eq',member,ite_true]; split <;> norm_num
      · have win : success A reference z := by
          unfold success
          exact ⟨s,read,CheckpointSeedBinding.reports s _ _ eqn (files_present A z s bad read) first ok⟩
        rw [ite_eq_left win]
        exact le_add_of_nonneg_left (sum_nonneg fun _ _ => by split <;> norm_num)
    · rw [ite_eq_right h]
      exact add_nonneg (sum_nonneg fun _ _ => by split <;> norm_num) (by split <;> norm_num)
  apply (expect_le_expect (s := univ) fun z _ => point z).trans
  rw [expect_add_distrib,expect_sum_comm]
  apply add_le_add_left
  simp only [CheckpointSeedBinding.seed_atom,sum_const,nsmul_eq_mul]
  exact le_rfl

end ProtogaLattice.Exec.IVC.CheckpointReferenceFiles
