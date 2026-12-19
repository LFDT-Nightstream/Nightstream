import ProtogaLattice.Proofs.Compression.Batch.WireWords

/-! # Circuits for every outer coefficient using field and bit operations -/

namespace ProtogaLattice.RoK.Batch.Gates.Build

open Finset
open scoped BigOperators Classical

variable {K : Type} {Γ : Wires K}

theorem read_word {w : World K → WordBits} (h : Build id Γ w 0) :
    Build id Γ (fun ω => readWord (w ω)) (2^13) := by
  refine Build.pad (a := (univ : Finset (Fin 64)).card*(65+1)) ?_
    (by rw [card_univ,Fintype.card_fin]; decide)
  refine sum_cost univ (fun ω i => if w ω i then (2 : Base)^i.val else 0) ?_
  intro i
  convert (Build.apply .flag (h.get i)).branch (.fixed (2^i.val)) (.fixed 0) .scalar using 1
  funext ω
  split_ifs <;> rfl

theorem read_ring {w : World K → RingBits} (h : Build id Γ w 0) :
    Build id Γ (fun ω => readRing (w ω)) (2^19) := by
  refine Build.pad (a := Fintype.card (Fin 64)*2^13 + 0) ?_
    (by rw [Fintype.card_fin]; decide)
  exact Build.apply (f := fun ω i => readWord (w ω i)) .pack (Build.tab fun i => (h.get i).read_word)

theorem read_tag {w : World K → TagBits} (h : Build id Γ w 0) :
    Build id Γ (fun ω => readTag (w ω)) (2^24) := by
  refine Build.pad (a := Fintype.card (Fin 17)*2^19) ?_
    (by rw [Fintype.card_fin]; decide)
  exact Build.tab fun i => (h.get i).read_ring

theorem write_ring {r : World K → Ring64} (h : Build id Γ r 0) :
    Build id Γ (fun ω => writeRing (r ω)) (2^12) := by
  refine Build.pad (a := Fintype.card (Fin 64)*(Fintype.card (Fin 64)*1)) ?_
    (by rw [Fintype.card_fin]; decide)
  exact Build.tab fun i => Build.tab fun j =>
    Build.apply (.bitAt j) ((Build.apply .unpack h).get i)

theorem write_tag {r : World K → Image17} (h : Build id Γ r 0) :
    Build id Γ (fun ω => writeTag (r ω)) (2^17) := by
  refine Build.pad (a := Fintype.card (Fin 17)*2^12) ?_
    (by rw [Fintype.card_fin]; decide)
  exact Build.tab fun i => (h.get i).write_ring

end ProtogaLattice.RoK.Batch.Gates.Build
