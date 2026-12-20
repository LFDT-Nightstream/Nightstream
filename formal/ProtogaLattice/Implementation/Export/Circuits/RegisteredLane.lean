import ProtogaLattice.Implementation.Export.Circuits.LanePackageVectors
import ProtogaLattice.Implementation.Compression.Akita.Registered.Named

/-! # Registered kind-15 verifier inputs from the noncompact v1 lane assembly -/

namespace ProtogaLattice.Export.LanePackage

open Exec Exec.IVC Exec.IVC.Lane Exec.Circuit
attribute [local instance] fact_nonSquare_v1
set_option compiler.extract_closed false

def registeredLane {e : ℕ} (h8 : 4 + 4 < 2^e) (B : Block Params.v1Modulus 4)
    (spans : List Span) : RegisteredReplay.LaneData e :=
  let X := xc h8 B spans ScheduledFile.pinnedSeed
    (assemble (rows (lfOps h8 B spans)) (laneZiColumn (laneShape h8 B spans)) (lfEnd h8 B spans) B)
  withTab X.dk.cs.mats fun mats =>
  let cs := { X.dk.cs with mats := mats }
  let digest := Package.ppDigestS X.sponge X.params X.dk.seed 17 (2^19) cs X.layWords
  let words := Duplex.elemsOfBytes (q:=Params.v1Modulus) digest
  ⟨cs, rfl, spans, fun j => words.getD j.val 0⟩

end ProtogaLattice.Export.LanePackage
