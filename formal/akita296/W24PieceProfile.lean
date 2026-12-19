import W24PieceProfileSize
import W24PieceEvidence

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium
open ProtogaLattice.Exec
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate (linked512 Supports)
open ProtogaLattice.Exec.IVC.HeterogeneousCreate
open ProtogaLattice.Exec.Memory
attribute [local instance] Circuit.fact_nonSquare_v1
open Fin.CommRing

variable (C : Create)

noncomputable section

theorem supported (s : Size C) : Supports (rows C) (direct C) linked512 := by
  refine ⟨fun c l cell h => (compact_rows C c l cell h).trans_le (s.rowBound c),
    fun c t h => (compact_terms C c t h).1, ?_⟩
  classical
  intro c i hi
  change keep C c i = true at hi
  unfold keep at hi
  obtain ⟨col, rfl, lane, _⟩ := of_decide_eq_true hi
  exact ⟨rfl, (live_column C c col lane).trans_le (columnBound C c)⟩

abbrev Input := (c : Fin 5) → Fin (lanes C c).dk.cs.w → Fin fieldModulus

def register (m : C.Checked) (s : Size C) (input : Input C) : Registered where
  C := C
  m := m
  fits := compact_fits C
  profile := direct C
  width := rfl
  packed := packed C s
  support := supported C s
  hasUncovered := hasUncovered C s
  arity := fun c t h => (compact_terms C c t h).2
  input := input

theorem dimensions (m : C.Checked) (s : Size C) (input : Input C) :
    let r := register C m s input
    ((r.batches 0).members, (r.batches 0).n, (r.batches 0).d) = (4, 23, 8) ∧
    ((r.batches 1).members, (r.batches 1).n, (r.batches 1).d) = (1, 21, 8) ∧
    r.profile.wVars = 24 ∧ r.profile.chunkVars = 15 ∧
    r.profile.chunkOffset = ![0, 113, 226, 339, 452] :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.supported
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.register
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.dimensions

end
end ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium
