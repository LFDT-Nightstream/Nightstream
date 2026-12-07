import ProtogaLattice.Proofs.Compression.Akita.Openings.FilteredEnergy
import ProtogaLattice.Proofs.Compression.Akita.Frequency.Certificate

/-!
# Comparison under the registered Akita terminal collision radius
The six key30 `.aks` rows select the L2 route for the same terminal matrix.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRegisteredRadius

open AkitaTerminalCheck AkitaTerminalComparison AkitaTerminalEnergy

abbrev collisionLimit : Nat := 70368744177664

theorem checked_energy (f g : Siblings) (budget : Nat) (k : Fin 5)
    (first : f.Checked budget k) (second : g.Checked budget k) :
    vectorEnergy (f.cleared g k) ≤ 61877599001600 :=
  AkitaFilteredEnergy.selected_energy AkitaFrequencyCertificate.gram_cert AkitaFrequencyCertificate.residual_cert
    f g budget k first second

theorem verified (f g : Siblings) (budget : Nat) (k : Fin 5)
    (first : f.Checked budget k) (second : g.Checked budget k)
    (sameT : f.left.pre.tPrefix = g.left.pre.tPrefix) (tagT : f.left.pre.tDigest = g.left.pre.tDigest) :
    ∃ A, loadMatrix budget = some A ∧
      (f.digestCollision A ∨ g.digestCollision A ∨ AkitaTerminalFork.collision (f.left.t A) (g.left.t A) ∨
        f.block k = g.block k ∨
        f.cleared g k ≠ 0 ∧ (∀ i, matVec A (f.cleared g k) i = 0) ∧
          vectorEnergy (f.cleared g k) ≤ 61877599001600 ∧ 61877599001600 ≤ collisionLimit) := by
  obtain ⟨A,key,h⟩ := verified_comparison f g budget k first second sameT tagT
  refine ⟨A,key,?_⟩
  rcases h with h | h | h | h | ⟨nz,rows,_⟩
  · exact Or.inl h
  · exact Or.inr (Or.inl h)
  · exact Or.inr (Or.inr (Or.inl h))
  · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
  · exact Or.inr (Or.inr (Or.inr (Or.inr ⟨nz,rows,checked_energy f g budget k first second,by decide⟩)))

end ProtogaLattice.Exec.IVC.Lane.AkitaRegisteredRadius
