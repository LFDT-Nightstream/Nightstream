import ProtogaLattice.Proofs.Compression.Fresh.Direct.Assignment
import ProtogaLattice.Proofs.Compression.Fresh.Direct.CompactLane

/-!
# Direct one-step witnesses bound to the compact public state
-/

namespace ProtogaLattice.Exec.IVC.CompactLane

open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.HeterogeneousFresh
  ProtogaLattice.Exec.Compress.Lane ProtogaLattice.Exec.Memory ProtogaLattice.Math
  ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.Circuit
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

local notation "Q" => fieldModulus

variable {k s : ℕ} {blockVars columnVars stackVars repeats : Fin k → ℕ}
  {L : ∀ c, LaneIVC Q 2 64 64 17 6 (blockVars c) (columnVars c) s (stackVars c) (repeats c)}

def directPublicState (c : Fin k) (input : Fin (L c).dk.cs.w → Fin Q)
    (z0 zn : (compactTypes (L c)).State) : Fin ((L c).dk.cs.w + (L c).dk.cs.w) → Fin Q :=
  Fin.addCases input (compactStateHash (L c) ⟨(L c).ppElems, 1, z0, zn,
    Exec.CompactLane.project laneInitAcc⟩)

theorem directFresh_valid (P : DirectProfile L) (c : Fin k)
    (read : Layout (L c)) (circuit : FPrimeSound (L c) read)
    (W : ℕ → ZMod Q) (input : Fin (L c).dk.cs.w → Fin Q)
    (z0 zn : (compactTypes (L c)).State) :
    let state := directPublicState (L := L) c input z0 zn
    let z := P.directZ W c state
    (L c).dk.cs.satC z = true →
    (∀ col : Fin (columnVars c) → Bool, col ∉ (L c).dk.cs.pubSet →
      (L c).lay.span.width col = 1 → P.isLane c (binEquiv (columnVars c) col).val = true →
      let v := toZ (z (binEquiv (columnVars c) col))
      v * (v ^ 2 - 1) = 0) →
    evidenceValid (compactScheme (L c)) z0 zn
      (oneStepEvidence (compactScheme (L c)) (relations (L c) read (fun _ => 0) ((L c).b - 1) 0)
        z0 zn (compactScheme (L c)).default (P.directW W c state)) := by
  intro state z hSat hLane
  have binds : (fun j : Fin (L c).dk.cs.w => state (Fin.natAdd (L c).dk.cs.w j)) =
      compactStateHash (L c) ⟨(L c).ppElems, 1, z0, zn, (compactScheme (L c)).default⟩ :=
    funext fun j => Fin.addCases_right j
  exact oneStepEvidence_valid _ _ (circuitSound (L c) read _ _ _ circuit)
    (u := ((L c).key *ᵥ P.directW W c state, state)) (P.freshOfAssignment W c state hSat hLane) binds

end ProtogaLattice.Exec.IVC.CompactLane
