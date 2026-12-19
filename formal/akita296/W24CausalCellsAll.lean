import W24CausalCellsRoot
import W24CausalCellsChecks

/-! Adapted from SuperNeo #296, 68b0b0d, Replay/CausalCells.lean and
Replay/CausalSegments.lean (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 3000000

namespace ProtogaLattice.Akita.Fresh24.W24Link.Canonical

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Compression.Akita.Extract (Same)
open Replayer
open Work (index state)

noncomputable section

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
variable (early : List Move)
variable {pub : Public} {proof : ByteArray} {messages : Array Message} {zMax rice : ℕ}
  (layout : pub.layout = layout24 zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  (replayed : (replay pub pub.ops proof messages).1 = none)

local notation "atOp" => state pub proof messages
local notation "atFold" => foldState pub proof messages

include layout scripted replayed

theorem localPath_stage (l : Fin 6) {k : ℕ} (lo : first l ≤ k) (hi : k ≤ bound l) :
    Same (k - first l) (localPath E pub (atOp (index k)) l)
      (localPath E pub (atOp (last l)) l) := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout24 0 0) := by
    rw [script_erase (layout ▸ scripted)]; rfl
  obtain ⟨start, finish, le⟩ := lastBound l
  have final := (indexMono (start.trans lo) hi finish).trans le
  apply localPath_same
  intro x member
  have same : first l + (k - first l) = k := Nat.add_sub_of_le lo
  have hp := needHolds (j := k - first l) erased (before_of_replay pub proof messages replayed _)
    (List.all_eq_true.mp (checkedNeeds l) x member) start (by omega) (by rw [same]; exact final)
  rw [same] at hp
  exact hp

private theorem localSegment (l : Fin 6) {k : ℕ} (lo : first l ≤ k) (hi : k ≤ bound l)
    {path : List Move} (eq : localPath E pub (atOp (last l)) l = path) :
    (Extract.cellsOf (localPath E pub (atOp (index k)) l) (k - first l) : Cells E) =
      Extract.cellsOf path (k - first l) := by
  unfold Extract.cellsOf
  rw [(localPath_stage E layout scripted replayed l lo hi).segments (Nat.le_refl _), eq]

/-- On the W24 suffix, cells before work k require only the current replay core
and the public groups and setup rows, as witnessed by `localCells_core`. -/
theorem localCells_eq {k : ℕ} (lo : 76 ≤ k) (hi : k ≤ 567) :
    localCells E pub (atOp (index k)) k = cells E early pub proof messages k := by
  unfold localCells cells blocks
  split_ifs
  · omega
  · exact localSegment E layout scripted replayed 0 lo (by assumption)
      (localPath_root E layout scripted replayed)
  · rfl
  · exact localSegment E layout scripted replayed 1 (show 151 ≤ k by omega) (by assumption)
      (localPath_first E layout scripted replayed)
  · exact localSegment E layout scripted replayed 2 (show 224 ≤ k by omega) (by assumption)
      (localPath_joined E layout scripted replayed (some .third))
  · exact localSegment E layout scripted replayed 3 (show 311 ≤ k by omega) (by assumption)
      (localPath_joined E layout scripted replayed (some .fourth))
  · exact localSegment E layout scripted replayed 4 (show 396 ≤ k by omega) (by assumption)
      (localPath_joined E layout scripted replayed (some .fifth))
  · exact localSegment E layout scripted replayed 5 (show 474 ≤ k by omega) hi
      (localPath_joined E layout scripted replayed none)

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Canonical.localPath_stage
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Canonical.localCells_eq

end
end ProtogaLattice.Akita.Fresh24.W24Link.Canonical
