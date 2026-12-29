import Fresh24
import ProtogaLattice.Compression.Akita.Replay.ScheduleChecks
import ProtogaLattice.Compression.Akita.Replay.ShapeErase
import ProtogaLattice.Compression.Akita.Replay.Schedules

/-! The six-fold W24 byte replay for Akita `d50f700`. Adapted from the script and
terminal-link proofs in SuperNeo #296, `ShapeLayout30.lean` and `LinkTerminal.lean`
at `68b0b0d` (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 3000000
namespace ProtogaLattice.Akita.Fresh24

open ProtogaLattice.Compression.Akita
open ProtogaLattice.Compression.Akita.Replay

def layout24 (zMax rice : ℕ) : Layout :=
  let R := rowLevel schedule
  assemble [ofBatch (groupOrder 1) root (R 0) (fun _ => (31, 0)) 24 4
        (root.shape 0).openingBase true 22,
      ofBatch (groupOrder 2) offload (R 1) (fun _ => (31, 0)) 22 5
        (offload.shape 0).openingBase false 16,
      ofLevel packing (R 2) (31, 10) (digits := 16),
      ofLevel trace₃ (R 3) (31, 0) norm₃, ofLevel trace₄ (R 4) (31, 0),
      ofLevel trace₅ (R 5) (31, 11) norm₅]
    20 terminal (31, 11) normTerminal.limit zMax rice

def fold24 (level : Fin 6) : Fold := (layout24 0 0).folds[level.val]'level.isLt

private theorem layout24_fold (zMax rice : ℕ) (level : Fin 6) :
    (layout24 zMax rice).folds[level.val]? = some (fold24 level) := List.getElem?_eq_getElem _

private theorem shaped_0 : levelShaped (layout24 0 0) 0 = true := by decide +kernel

private theorem shaped_1 : levelShaped (layout24 0 0) 1 = true := by decide +kernel

private theorem shaped_2 : levelShaped (layout24 0 0) 2 = true := by decide +kernel

private theorem shaped_3 : levelShaped (layout24 0 0) 3 = true := by decide +kernel

private theorem shaped_4 : levelShaped (layout24 0 0) 4 = true := by decide +kernel

private theorem shaped_5 : levelShaped (layout24 0 0) 5 = true := by decide +kernel

private theorem shaped24 (level : Fin 6) : levelShaped (layout24 0 0) level = true := by
  match level with
  | 0 => exact shaped_0
  | 1 => exact shaped_1
  | 2 => exact shaped_2
  | 3 => exact shaped_3
  | 4 => exact shaped_4
  | 5 => exact shaped_5

private theorem ends24 : endsFit (skeleton (layout24 0 0)).zipIdx = true :=
  endsFit_of_stream _ (by decide +kernel)

private theorem tensor24 : tensorShapeAt (skeleton (layout24 0 0)).zipIdx 6
    (layout24 0 0).terminal.rounds = true := by decide +kernel

abbrev rootPlan := SetupPlan.ofBatch root (groupOrder 1) (fold24 0).low 3

theorem script24 {zMax rice : ℕ} {plan : Array Run} {ops : Array Op}
    (scripted : script (layout24 zMax rice) plan = .ok ops) :
    endsFit ops.zipIdx.toList = true ∧ ops[ops.size - 1]? = some (.terminal 6) ∧
      (∃ c, TensorAt ops 6 (layout24 zMax rice).terminal.rounds c) ∧
      OffloadAt ops 0 (fold24 0) rootPlan 20 (fusedIndex (layout24 zMax rice) 0) ∧
      ∀ level : Fin 6, FusedAt ops level (fold24 level) (fusedIndex (layout24 zMax rice) level) ∧
        (∃ c, RangeAt ops level (fold24 level) c) ∧
        ∀ n d, (fold24 level).trace = some (n, d) → ∃ c, TensorAt ops level n c := by
  have erased : ops.toList.map Op.erase = skeleton (layout24 0 0) := by rw [script_erase scripted]; rfl
  refine ⟨erased_ends erased ends24, erased_last erased, erased_tensor erased tensor24, ?_, ?_⟩
  · exact (erased_level erased (layout24_fold 0 0 0) (shaped24 0)).2.2.2 _ _ rfl (by decide)
  · intro level
    have h := erased_level erased (layout24_fold 0 0 level) (shaped24 level)
    exact ⟨h.1, h.2.1, h.2.2.1⟩

#audit_axioms ProtogaLattice.Akita.allRangeHalves
#audit_axioms ProtogaLattice.Akita.allRangeFromZero
#audit_axioms ProtogaLattice.Akita.endsFit_of_stream
#audit_axioms ProtogaLattice.Akita.Fresh24.script24

end ProtogaLattice.Akita.Fresh24
