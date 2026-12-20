import W22CausalCellsFold
import W22CausalCellsChecks

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.W22.Native.CausalCells

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Fresh24.W24Link.Work (state)

noncomputable section

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (early : List Move)
    {pub : Public} {proof : ByteArray} {messages : Array Message} {k : ℕ}

section Accepted

variable (layout : pub.layout = Registered.layout)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (replayed : (replay pub pub.ops proof messages).1 = none)

include layout scripted replayed

theorem localPath_stage (l : Fin 6) {j : ℕ} (slot : slotAt k = some (l, j)) :
    Extract.Same j (localPath E pub (state pub proof messages (index k)) l)
      (stageMoves pub proof messages E l) := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout22 0 0) := by
    rw [script_erase (layout ▸ scripted)]; rfl
  obtain ⟨_, finish, le⟩ := lastBound l
  obtain ⟨eq, limit⟩ := slotAt_bounds slot
  have strict := (startBounds l).2.1
  have inside : k ≤ bound l := by unfold bound; omega
  have final := (Stage.index_mono inside finish).trans le
  rw [← localPath_final E layout scripted replayed l]
  apply localPath_same
  intro x member
  have same : first l + j = k := eq.symm
  have hp := needHolds (j := j) erased (before_of_replay pub proof messages replayed _)
    (List.all_eq_true.mp (checkedNeeds l) x member) (by omega) (by rw [same]; exact final)
  rw [same] at hp
  exact hp

theorem localCells_eq (lo : 72 ≤ k) (hi : k ≤ 506) :
    localCells E pub (state pub proof messages (index k)) k = globalCells E early pub proof messages k := by
  rw [localCells, globalCells, ite_eq_right (by omega)]
  cases slot : slotAt k with
  | none => exact False.elim (by have := (slotAt_none k).mp slot; omega)
  | some pair =>
    obtain ⟨l, j⟩ := pair
    exact Extract.cellsOf_congr ((localPath_stage E layout scripted replayed l slot).segments le_rfl)

end Accepted

theorem localCells_of_checkpoints [Fintype E] [DecidableEq E] {full : Array Fq} {z : Array ℤ}
    (cp : Checkpoints E pub proof messages full z) (lo : 72 ≤ k) (hi : k ≤ 506)
    (sponge : Duplex)
    (same : ∀ off ≤ index k, state {pub with sponge} proof messages off =
      reideal (state pub proof messages off) sponge.ideal) :
    prefixCells E {pub with sponge} proof messages k = globalCells E early pub proof messages k :=
  (localCells_reideal E pub proof messages sponge k same).trans
    (localCells_eq E early cp.layout cp.scripted cp.replayed lo hi)

#audit_axioms ProtogaLattice.Akita.W22.Native.CausalCells.localPath_stage
#audit_axioms ProtogaLattice.Akita.W22.Native.CausalCells.localCells_eq
#audit_axioms ProtogaLattice.Akita.W22.Native.CausalCells.localCells_of_checkpoints

end
end ProtogaLattice.Akita.W22.Native.CausalCells
