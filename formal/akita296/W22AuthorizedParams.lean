import W22AuthorizedOutput
import W22CompiledRegistry
import ProtogaLattice.Implementation.Export.Circuits.LanePackageVectors

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option compiler.extract_closed false

namespace ProtogaLattice.Akita.Automatic.Authorized

open Exec Circuit IVC Memory.Joint Export.LanePackage Export.Package
attribute [local instance] fact_nonSquare_v1

variable (c : Fin 3) (native : NativeRows.Block) (seed : Seed)

section
variable (s : Shape)

/-- The service supplies the trusted native block and setup seed. No proof field selects either. -/
def Shape.parameterLane :=
  let spans := s.spans
  let ops := lfOps room native spans
  let base := laneShape room native spans
  xc room native spans (List.ofFn seed)
    (assemble (Circuit.rows ops) (laneZiColumn base) ((laneInSlot base).width + Circuit.width ops) native)

def Shape.parameterBytes : ByteArray × ByteArray :=
  let X := s.parameterLane native seed
  withTab X.dk.cs.mats fun mats =>
    (ccsBytes { X.dk.cs with mats := mats }, wordBytes X.layWords)

def Shape.parameterDigest : List UInt8 :=
  let X := s.parameterLane native seed
  withTab X.dk.cs.mats fun mats =>
    ppDigestS Duplex.v1 Params.v1.words (List.ofFn seed) 17 (2^19)
      { X.dk.cs with mats := mats } X.layWords

def Shape.parameterWords : Fin 4 → Fin Params.v1Modulus :=
  fun j => (Duplex.elemsOfBytes (q := Params.v1Modulus) (s.parameterDigest native seed)).getD j.val 0

end

def parameterLane := (shape c).parameterLane native seed
def parameterBytes := (shape c).parameterBytes native seed
def parameterDigest := (shape c).parameterDigest native seed
def parameterWords := (shape c).parameterWords native seed

variable {c} (d : Certificate c)

theorem Certificate.parameter_lane :
    parameterLane c d.native seed = d.run.app.lane (List.ofFn seed) :=
  xc_eq room d.native (shape c).spans (List.ofFn seed)

theorem Certificate.parameter_digest :
    (d.run.app.lane (List.ofFn seed)).pp = parameterDigest c d.native seed := by
  rw [← d.parameter_lane seed]
  exact (ppDigestS_pp (parameterLane c d.native seed)).symm

theorem Certificate.parameter_key :
    (d.run.app.lane (List.ofFn seed)).scheme.key = parameterWords c d.native seed := by
  exact congrArg (fun bytes => fun j : Fin 4 =>
    (Duplex.elemsOfBytes (q := Params.v1Modulus) bytes).getD j.val 0) (d.parameter_digest seed)

theorem Certificate.parameter_bytes :
    parameterBytes c d.native seed =
      (wordBytes (ccsWords (d.run.app.lane (List.ofFn seed)).dk.cs),
        wordBytes (d.run.app.lane (List.ofFn seed)).layWords) := by
  rw [← d.parameter_lane seed]
  exact congrArg (fun b => (b, wordBytes (parameterLane c d.native seed).layWords))
    (ccsBytes_eq (parameterLane c d.native seed).dk.cs)

variable (cert : ∀ i, Certificate i) (size : Compiled.Size fun i => (cert i).run)

local notation "D" => Compiled.direct (fun i => Certificate.run (cert i)) seed size

theorem direct_key (i : Fin 3) :
    ((D).circuits.lane i).scheme.key = parameterWords i (cert i).native seed :=
  (cert i).parameter_key seed

theorem registry_key (i : Fin 3) :
    let R := Compiled.registry (fun j => (cert j).run) size tx
    ((R.direct seed).circuits.lane (W22.Public.lane _ (R.shape seed) i)).scheme.key =
      parameterWords i (cert i).native seed :=
  direct_key seed cert size i

theorem registered_signal (o : Outputs) (u : W22.Public.Input D) (i : Fin 3) :
    let output : W22.Public.Output D := fun j => asRun j (cert j) (o j)
    let X := (D).circuits.lane i
    (fun j : Fin 4 => W22.Early.signals (W22.Public.register D output u) i (Fin.natAdd 4 j)) =
      X.scheme.hash ⟨parameterWords i (cert i).native seed, 1, startRoot i, finishRoot i (o i),
        X.scheme.default⟩ := by
  intro output X
  refine (W22.Public.state_link D output u i).trans ?_
  have st := W22.Public.statement D output u i
  change X.scheme.hash ⟨X.scheme.key, 1, ((W22.Public.register D output u).batch.jobs i).statement.start,
    ((W22.Public.register D output u).batch.jobs i).statement.finish, X.scheme.default⟩ = _
  rw [st]
  let statement := (cert i).run.statement 1 (asRun i (cert i) (o i))
  let link := fun (key z0 zn : Fin 4 → Fin Params.v1Modulus) =>
    X.scheme.hash ⟨key, 1, z0, zn, X.scheme.default⟩
  change link X.scheme.key statement.start statement.finish = _
  have h := boundaries i (cert i) (o i)
  exact (congrArg (fun k => link k statement.start statement.finish)
    (direct_key seed cert size i)).trans
    (congrArg₂ (link (parameterWords i (cert i).native seed)) h.1 h.2)

end ProtogaLattice.Akita.Automatic.Authorized

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.parameterLane
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.parameterBytes
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.parameterDigest
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.parameterWords
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Certificate.parameter_lane
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Certificate.parameter_digest
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Certificate.parameter_key
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Certificate.parameter_bytes
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.direct_key
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.registry_key
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.registered_signal
