import ProtogaLattice.Proofs.History.Checkpoint.Selection.OutputMass

/-! # Bounding distinct output labels by a catalogue of encoded files -/

namespace ProtogaLattice.Exec.IVC.CheckpointOutputCatalogue
open AdaptiveFoldGame Kind14History CheckpointCrossApplication CheckpointChosenOutputMass Finset Fintype
open scoped BigOperators Classical

def fileLabel (bytes : List Bool) : Option Label :=
  (Kind14Arguments.decode bytes).bind (fun s => label s (fun _ => 0))

theorem fixed_label (s : Submission) (z : Seed) : label s z = label s (fun _ => 0) := rfl

variable (A : Seed → List Bool)
theorem output_label (z : Seed) (d : Label) (hit : output A z = some d) : fileLabel (A z) = some d := by
  unfold output at hit
  split at hit
  · exact hit
  · cases hit

noncomputable def labels (files : Finset (List Bool)) := files.biUnion (fun f => (fileLabel f).toFinset)

attribute [local irreducible] output bad fileLabel
set_option maxRecDepth 4096 in
theorem count (files : Finset (List Bool)) (covers : ∀ z, bad A z → A z ∈ files) :
    (targets A).card ≤ files.card := by
  have small : targets A ⊆ labels files := by
    intro d member
    obtain ⟨z,_,hd⟩ := mem_biUnion.mp member
    have hit := Option.mem_toFinset.mp hd
    have h : bad A z := by
      by_contra no
      rw [output,ite_eq_right no] at hit
      cases hit
    exact mem_biUnion.mpr ⟨_,covers z h,Option.mem_toFinset.mpr (output_label A z d hit)⟩
  apply (card_le_card small).trans
  have one (f : List Bool) : (fileLabel f).toFinset.card ≤ 1 := by
    cases fileLabel f <;> simp
  calc
    _ ≤ ∑ f ∈ files, (fileLabel f).toFinset.card := card_biUnion_le
    _ ≤ ∑ _f ∈ files, 1 := sum_le_sum fun f _ => one f
    _ = _ := by simp

end ProtogaLattice.Exec.IVC.CheckpointOutputCatalogue
