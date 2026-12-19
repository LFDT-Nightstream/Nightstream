import K30ChangeNativeCertificate
import W22AuthorizedParams

/-! # DR-039. Setup digest and bytes for a checked native history application -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option compiler.extract_closed false

namespace ProtogaLattice.Akita.K30.Change.Native

open Exec Circuit IVC Memory.Joint Export.LanePackage Export.Package
open Automatic.Authorized (room)
attribute [local instance] fact_nonSquare_v1

variable (i : Fin 4) (native : NativeRows.Block) (seed : Fin 32 → UInt8)

def parameterLane := (shape i).parameterLane native seed
def parameterBytes := (shape i).parameterBytes native seed
def parameterDigest := (shape i).parameterDigest native seed
def parameterWords := (shape i).parameterWords native seed

variable {i} {g : Lane.Change.Layout} (d : Certificate i g)

theorem Certificate.parameter_lane :
    parameterLane i d.native seed = d.app.lane (List.ofFn seed) :=
  xc_eq room d.native (shape i).spans (List.ofFn seed)

theorem Certificate.parameter_digest :
    (d.app.lane (List.ofFn seed)).pp = parameterDigest i d.native seed := by
  rw [← d.parameter_lane seed]
  exact (ppDigestS_pp (parameterLane i d.native seed)).symm

theorem Certificate.parameter_key :
    (d.app.lane (List.ofFn seed)).scheme.key = parameterWords i d.native seed := by
  exact congrArg (fun bytes => fun j : Fin 4 =>
    (Duplex.elemsOfBytes (q := Params.v1Modulus) bytes).getD j.val 0) (d.parameter_digest seed)

theorem Certificate.parameter_bytes :
    parameterBytes i d.native seed =
      (wordBytes (ccsWords (d.app.lane (List.ofFn seed)).dk.cs),
        wordBytes (d.app.lane (List.ofFn seed)).layWords) := by
  rw [← d.parameter_lane seed]
  exact congrArg (fun b => (b, wordBytes (parameterLane i d.native seed).layWords))
    (ccsBytes_eq (parameterLane i d.native seed).dk.cs)

end ProtogaLattice.Akita.K30.Change.Native

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Shape.parameterLane
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.parameterLane
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.Certificate.parameter_lane

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Shape.parameterBytes
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.parameterBytes
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.Certificate.parameter_bytes

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Shape.parameterDigest
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.parameterDigest
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.Certificate.parameter_digest

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Shape.parameterWords
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.parameterWords
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.Certificate.parameter_key
