import W24DeployedStart
import W24CreateTargets
import W24MediumTargets
import W24CreateSession
import W24MediumSession
import W24RegisteredSchedule

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 480000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed

open Exec.IVC
open Exec.IVC.HeterogeneousCreate (Run)
open Exec.Circuit.CompactLane (assembled base)
open Pieces.V2.Medium.Fixture (RunMatches)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local irreducible] Exec.Circuit.CompactLane.rowsOf Exec.Circuit.CompactLane.slotOn
attribute [local irreducible] Exec.Circuit.CompactLane.slotFC

noncomputable section

/-- The caller authenticates the compiled run and its matrices against the deployed program. -/
structure RunEvidence (l : Ledger) (i : Fin 3) (g : Protocols.Memory.Geometry)
    (seed : List UInt8) {cols : ℕ} (r : Run cols) (x : Profile.Fixture.Entry) : Prop where
  geometry : r.plan.toGeometry = g
  width : r.app.width = (l.start i).width
  root : (Exec.Memory.context r.plan).initRoot = pinnedRoot l i
  shape : RunMatches r seed x
  key : (l.start i).key = (assembled (base r.colFits seed r.block r.spans) r.colFits).ppElems

theorem RunEvidence.start {l : Ledger} {i : Fin 3} {g : Protocols.Memory.Geometry}
    {seed : List UInt8} {cols : ℕ} {r : Run cols} {x : Profile.Fixture.Entry}
    (h : RunEvidence l i g seed r x) (layout : CarryLayout l)
    (steps : x.steps = (l.start i).blockSteps) (segment : g.n = (l.start i).segmentSteps)
    (maximum : g.sMax = (l.start i).maxSegments) : Medium.Matches l seed i r :=
  start_matches seed layout h.width (h.shape.steps.trans steps)
    ((congrArg _ h.geometry).trans segment) ((congrArg _ h.geometry).trans maximum) h.root

structure SmallCircuits where
  C : HeterogeneousCreate.Create
  coord : RunEvidence small 0 (measuredGeometry 0) C.seed C.coord Profile.Fixture.wasm
  utxo : RunEvidence small 1 (measuredGeometry 1) C.seed C.utxo Profile.Fixture.wasm
  interleaving : RunEvidence small 2 (measuredGeometry 2) C.seed C.interleaving
    Profile.Fixture.interleaving

structure MediumCircuits where
  C : HeterogeneousCreate.Create
  coord : RunEvidence medium 0 (Medium.measuredGeometry 0) C.seed C.coord Pieces.V2.Medium.Fixture.wasm
  utxo : RunEvidence medium 1 (Medium.measuredGeometry 1) C.seed C.utxo Pieces.V2.Medium.Fixture.wasm
  interleaving : RunEvidence medium 2 (Medium.measuredGeometry 2) C.seed C.interleaving
    Profile.Fixture.interleaving

namespace SmallCircuits

variable (p : SmallCircuits)

def programs : Programs small where
  ready := small_ready
  seed := p.C.seed
  cols := ![22, 22, 21]
  run := Fin.cases p.C.coord (fun j => Fin.cases p.C.utxo (fun k =>
    Fin.cases p.C.interleaving (fun i => i.elim0) k) j)
  starts := by
    intro i
    fin_cases i
    · exact p.coord.start small_carry rfl rfl rfl
    · exact p.utxo.start small_carry rfl rfl rfl
    · exact p.interleaving.start small_carry rfl rfl rfl

private theorem layout {c : DirectFresh.ThreeRunCreate.WholeRunClaims} {i : Fin 3}
    {x : Profile.Fixture.Entry} (h : RunMatches (c.run i) c.seed x) :
    Profile.Fixture.Matches c i x :=
  ⟨h.steps, h.memoryColumns, h.memoryRows, h.appColumns, h.appRows, h.firstLane, h.unmasked⟩

def registration : Registration small where
  toPrograms := p.programs
  shape := by
    intro i
    apply layout
    fin_cases i
    · exact p.coord.shape
    · exact p.utxo.shape
    · exact p.interleaving.shape
  key := by
    intro i
    fin_cases i
    · exact p.coord.key
    · exact p.utxo.key
    · exact p.interleaving.key
  schedule := registeredSchedule
  session := Native.session

theorem measured : p.registration.toPrograms.Measured := by
  intro i
  fin_cases i
  · exact p.coord.geometry
  · exact p.utxo.geometry
  · exact p.interleaving.geometry

end SmallCircuits

namespace MediumCircuits

variable (p : MediumCircuits)

def registration : Medium.Registration medium where
  ready := medium_ready
  C := p.C
  shape := ⟨p.coord.shape, p.utxo.shape, p.interleaving.shape⟩
  coord := p.coord.start medium_carry rfl rfl rfl
  utxo := p.utxo.start medium_carry rfl rfl rfl
  interleaving := p.interleaving.start medium_carry rfl rfl rfl
  key := by
    intro i
    fin_cases i
    · exact p.coord.key
    · exact p.coord.key
    · exact p.utxo.key
    · exact p.utxo.key
    · exact p.interleaving.key
  schedule := registeredSchedule
  session := Medium.Native.session

theorem measured : p.registration.Measured := by
  intro i
  fin_cases i
  · exact p.coord.geometry
  · exact p.utxo.geometry
  · exact p.interleaving.geometry

end MediumCircuits
end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.RunEvidence.start
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.SmallCircuits.registration
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.SmallCircuits.measured
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.MediumCircuits.registration
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.MediumCircuits.measured
