import ProtogaLattice.Proofs.Compression.Batch.Check
import ProtogaLattice.Proofs.Compression.Batch.WordCost

/-! # Canonical bit responses and the cost of reading a full replay -/

namespace ProtogaLattice.RoK.Batch

open Gates

abbrev Responses (J : Type) := Answer J Ring64 9 (2^19)
abbrev ResponseBits (J : Type) := Fin 9 → J → Fin (2^19) → RingBits

variable {J : Type}

noncomputable def writeResponses (y : Responses J) : ResponseBits J :=
  fun i j k => writeRing (y i j k)

noncomputable def readResponses (v : ResponseBits J) : Responses J :=
  fun i j k => readRing (v i j k)

theorem read_write_responses (y : Responses J) : readResponses (writeResponses y) = y := by
  funext i j k
  exact read_write_ring _

variable {K : Type} {Γ : Wires K} [Fintype J]

theorem Gates.Build.read_responses (small : Fintype.card J ≤ 2048) {v : World K → ResponseBits J}
    (h : Build id Γ v 0) :
    Build id Γ (fun ω => readResponses (v ω)) (2^53) := by
  refine Build.pad (a := Fintype.card (Fin 9)*(Fintype.card J*(Fintype.card (Fin (2^19))*2^19))) ?_ ?_
  · exact Build.tab fun i => Build.tab fun j =>
      Build.tab fun k => (((h.get i).get j).get k).read_ring
  · rw [Fintype.card_fin,Fintype.card_fin]
    omega

theorem Gates.Build.write_responses (small : Fintype.card J ≤ 2048) {v : World K → Responses J}
    (h : Build id Γ v 0) :
    Build id Γ (fun ω => writeResponses (v ω)) (2^46) := by
  refine Build.pad (a := Fintype.card (Fin 9)*(Fintype.card J*(Fintype.card (Fin (2^19))*2^12))) ?_ ?_
  · exact Build.tab fun i => Build.tab fun j =>
      Build.tab fun k => (((h.get i).get j).get k).write_ring
  · rw [Fintype.card_fin,Fintype.card_fin]
    omega

end ProtogaLattice.RoK.Batch
