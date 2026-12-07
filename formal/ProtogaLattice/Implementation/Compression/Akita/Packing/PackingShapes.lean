import ProtogaLattice.Implementation.Compression.Akita.Packing.CoefficientPacking
import ProtogaLattice.Spec.Compression.Akita.Openings.OpeningStatement

/-!
# Coefficient-packing axes on the six standard key30 rows

Akita d50f700's `PreparedSubringCoefficientPackingPoint::new` splits each registered
point at the embedding stride, challenge subring, position and block dimensions. All six
`key30_v*.aks` rows use challenge subring dimension 128 for the three root groups.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaPackingShapes

open AkitaCoefficientPacking CompressedProfile AkitaOpeningStatement

def shape (p : Profile) : Shape :=
  ⟨(p.inner.dimension / 128).log2, 7, p.geometry.positions.log2, p.geometry.blocks.log2⟩

def shapes (w v : Profile) : Fin 3 → Shape := ![shape key30,shape w,shape v]

/-- Each live ring position and each coefficient has a source address. The four exact
power-of-two axes occupy the full source domain. -/
def FullDomain (p : Profile) : Prop :=
  (shape p).bits = p.numVars ∧
  2 ^ (shape p).packBits * 2 ^ (shape p).tailBits = p.inner.dimension ∧
  2 ^ (shape p).positionBits = p.geometry.positions ∧
  2 ^ (shape p).blockBits = p.geometry.blocks ∧
  p.geometry.positions * p.geometry.blocks = p.geometry.ringElements

instance (p : Profile) : Decidable (FullDomain p) := by unfold FullDomain; infer_instance

theorem full_domains (row : ℕ × ℕ) (w v : Profile) (selected : catalog.lookup row = some (w,v)) :
    FullDomain key30 ∧ FullDomain w ∧ FullDomain v := by
  obtain ⟨pre,post,h,_⟩ := List.lookup_eq_some_iff.mp selected
  have member : (row,(w,v)) ∈ catalog := by
    rw [h]
    exact List.mem_append_right _ (List.mem_cons_self ..)
  have checked : catalog.all (fun entry => decide (FullDomain entry.2.1 ∧ FullDomain entry.2.2)) = true := by decide
  have ok := (List.all_eq_true.mp checked) (row,w,v) member
  exact ⟨by decide, of_decide_eq_true ok⟩

theorem point_length (row : ℕ × ℕ) (w v : Profile) (selected : catalog.lookup row = some (w,v))
    (s : Statement w v) (i : Fin 3) :
    (s.requests i).point.length = (shapes w v i).bits := by
  obtain ⟨key,witness,inverse⟩ := full_domains row w v selected
  fin_cases i
  · exact s.key.point.property.trans key.1.symm
  · exact s.witness.point.property.trans witness.1.symm
  · exact s.inverse.point.property.trans inverse.1.symm

end ProtogaLattice.Exec.IVC.Lane.AkitaPackingShapes
