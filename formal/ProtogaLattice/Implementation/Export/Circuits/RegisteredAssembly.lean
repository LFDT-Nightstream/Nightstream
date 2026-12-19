import ProtogaLattice.Implementation.Export.Circuits.RegisteredLane
import ProtogaLattice.Proofs.Compression.Akita.Registered.Named

/-! # The exported lane and the verifier inputs for the same assembled circuit -/

namespace ProtogaLattice.Export.LanePackage

open Exec Exec.IVC Exec.IVC.Lane Exec.Circuit
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] LaneIVC.pp Duplex.hash ScheduledFile.pinnedSeed
set_option maxRecDepth 4096

private theorem data_eq {e : ℕ} {x y : RegisteredReplay.LaneData e}
    (cs : x.cs = y.cs) (spans : x.spans = y.spans) (pp : x.pp = y.pp) : x = y := by
  cases x
  cases y
  congr

theorem registered_inputs {e k : ℕ} (h8 : 4+4 < 2^e)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span) :
    (fun c => registeredLane h8 (B c) (spans c)) = RegisteredLayout.inputs h8 B spans := by
  funext c
  let X := xc h8 (B c) (spans c) ScheduledFile.pinnedSeed
    (assemble (rows (lfOps h8 (B c) (spans c))) (laneZiColumn (laneShape h8 (B c) (spans c)))
      (lfEnd h8 (B c) (spans c)) (B c))
  have eq : X = v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c) := xc_eq _ _ _ _
  refine data_eq ?_ rfl ?_
  · exact congrArg (fun a => a.dk.cs) eq
  · funext j
    change (Duplex.elemsOfBytes (q := Params.v1Modulus)
      (Package.ppDigestS X.sponge X.params X.dk.seed 17 (2^19) X.dk.cs X.layWords)).getD j.val 0 = _
    rw [ppDigestS_pp, eq]
    rfl

end ProtogaLattice.Export.LanePackage
