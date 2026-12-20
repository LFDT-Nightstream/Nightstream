import W22Shapes
import PglScheduleChecks
import NightstreamFPrime.Spec.Compression.Akita.Replay.ShapeErase
import NightstreamFPrime.Spec.Compression.Akita.Replay.Schedules

/-! The six-fold W22 byte replay for Akita `d50f700`. Adapted from the script and
terminal-link proofs in SuperNeo #296, `ShapeLayout30.lean` and `LinkTerminal.lean`
at `68b0b0d` (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 3000000
namespace ProtogaLattice.Akita.W22

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay

def layout22 (zMax rice : ℕ) : Layout :=
  let R := rowLevel schedule
  assemble [ofBatch (groupOrder 1) root (R 0) (fun _ => (31, 10)) 23 4
        (root.shape 0).openingBase true 22,
      ofLevel level₁ (R 1) (31, 0) (digits := 22),
      ofLevel level₂ (R 2) (31, 10) (digits := 22),
      ofLevel trace₃ (R 3) (31, 11) norm₃, ofLevel trace₄ (R 4) (31, 11) norm₄,
      ofLevel trace₅ (R 5) (31, 11) norm₅]
    24 terminal (31, 11) normTerminal.limit zMax rice

def fold22 (level : Fin 6) : Fold := (layout22 0 0).folds[level.val]'level.isLt

private theorem layout22_fold (zMax rice : ℕ) (level : Fin 6) :
    (layout22 zMax rice).folds[level.val]? = some (fold22 level) := List.getElem?_eq_getElem _

private theorem shaped_0 : levelShaped (layout22 0 0) 0 = true := by decide +kernel

private theorem shaped_1 : levelShaped (layout22 0 0) 1 = true := by decide +kernel

private theorem shaped_2 : levelShaped (layout22 0 0) 2 = true := by decide +kernel

private theorem shaped_3 : levelShaped (layout22 0 0) 3 = true := by decide +kernel

private theorem shaped_4 : levelShaped (layout22 0 0) 4 = true := by decide +kernel

private theorem shaped_5 : levelShaped (layout22 0 0) 5 = true := by decide +kernel

private theorem shaped22 (level : Fin 6) : levelShaped (layout22 0 0) level = true := by
  match level with
  | 0 => exact shaped_0
  | 1 => exact shaped_1
  | 2 => exact shaped_2
  | 3 => exact shaped_3
  | 4 => exact shaped_4
  | 5 => exact shaped_5

private theorem ends22 : endsFit (skeleton (layout22 0 0)).zipIdx = true :=
  endsFit_of_stream _ (by decide +kernel)

private theorem tensor22 : tensorShapeAt (skeleton (layout22 0 0)).zipIdx 6
    (layout22 0 0).terminal.rounds = true := by decide +kernel

theorem script22 {zMax rice : ℕ} {plan : Array Run} {ops : Array Op}
    (scripted : script (layout22 zMax rice) plan = .ok ops) :
    endsFit ops.zipIdx.toList = true ∧ ops[ops.size - 1]? = some (.terminal 6) ∧
      (∃ c, TensorAt ops 6 (layout22 zMax rice).terminal.rounds c) ∧
      ∀ level : Fin 6, FusedAt ops level (fold22 level) (fusedIndex (layout22 zMax rice) level) ∧
        (∃ c, RangeAt ops level (fold22 level) c) ∧
        ∀ n d, (fold22 level).trace = some (n, d) → ∃ c, TensorAt ops level n c := by
  have erased : ops.toList.map Op.erase = skeleton (layout22 0 0) := by rw [script_erase scripted]; rfl
  refine ⟨erased_ends erased ends22, erased_last erased, erased_tensor erased tensor22, ?_⟩
  · intro level
    have h := erased_level erased (layout22_fold 0 0 level) (shaped22 level)
    exact ⟨h.1, h.2.1, h.2.2.1⟩

#audit_axioms ProtogaLattice.Akita.W22.script22

end ProtogaLattice.Akita.W22
