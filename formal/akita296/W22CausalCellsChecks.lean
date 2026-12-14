import W22CausalCells

/-! Adapted from SuperNeo #296, 68b0b0d, Replay/CausalCells.lean and
Replay/CausalSegments.lean (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 3000000

namespace ProtogaLattice.Akita.W22.Native.CausalCells

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Compression.Akita.Extract (Same)
open Replayer
open Fresh24.W24Link.Work (state)

noncomputable section

private theorem needs0 : (needs 0).all (checkNeed (first 0) (last 0)) = true :=
  by decide +kernel

private theorem needs1 : (needs 1).all (checkNeed (first 1) (last 1)) = true :=
  by decide +kernel

private theorem needs2 : (needs 2).all (checkNeed (first 2) (last 2)) = true :=
  by decide +kernel

private theorem needs3 : (needs 3).all (checkNeed (first 3) (last 3)) = true :=
  by decide +kernel

private theorem needs4 : (needs 4).all (checkNeed (first 4) (last 4)) = true :=
  by decide +kernel

private theorem needs5 : (needs 5).all (checkNeed (first 5) (last 5)) = true :=
  by decide +kernel

theorem checkedNeeds (l : Fin 6) : (needs l).all (checkNeed (first l) (last l)) = true := by
  match l with
  | 0 => exact needs0
  | 1 => exact needs1
  | 2 => exact needs2
  | 3 => exact needs3
  | 4 => exact needs4
  | 5 => exact needs5

#audit_axioms ProtogaLattice.Akita.W22.Native.CausalCells.checkedNeeds

end
end ProtogaLattice.Akita.W22.Native.CausalCells
