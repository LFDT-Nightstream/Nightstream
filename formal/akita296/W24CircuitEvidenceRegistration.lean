import W24CircuitEvidenceSizing
import W24DeployedPrograms

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed

open Exec Exec.Memory Exec.IVC.HeterogeneousCreate
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn Circuit.CompactLane.slotFC

def smallOfTemplates {seed : List UInt8} {w : Run 22} {i : Run 21}
    (hw : RunEvidence small 0 (measuredGeometry 0) seed w Profile.Fixture.wasm)
    (hi : RunEvidence small 2 (measuredGeometry 2) seed i Profile.Fixture.interleaving) :
    SmallCircuits :=
  ⟨⟨seed, w, w, i⟩, hw, ⟨hw.geometry, hw.width, hw.root, hw.shape, hw.key⟩, hi⟩

def mediumOfTemplates {seed : List UInt8} {w : Run 22} {i : Run 21}
    (hw : RunEvidence medium 0 (Medium.measuredGeometry 0) seed w Pieces.V2.Medium.Fixture.wasm)
    (hi : RunEvidence medium 2 (Medium.measuredGeometry 2) seed i Profile.Fixture.interleaving) :
    MediumCircuits :=
  ⟨⟨seed, w, w, i⟩, hw, ⟨hw.geometry, hw.width, hw.root, hw.shape, hw.key⟩, hi⟩

theorem small_templates :
    Nonempty SmallCircuits ↔ ∃ (seed : List UInt8) (w : Run 22) (i : Run 21),
      RunEvidence small 0 (measuredGeometry 0) seed w Profile.Fixture.wasm ∧
      RunEvidence small 2 (measuredGeometry 2) seed i Profile.Fixture.interleaving := by
  constructor
  · rintro ⟨p⟩
    exact ⟨p.C.seed, p.C.coord, p.C.interleaving, p.coord, p.interleaving⟩
  · rintro ⟨seed, w, i, hw, hi⟩
    exact ⟨smallOfTemplates hw hi⟩

theorem medium_templates :
    Nonempty MediumCircuits ↔ ∃ (seed : List UInt8) (w : Run 22) (i : Run 21),
      RunEvidence medium 0 (Medium.measuredGeometry 0) seed w Pieces.V2.Medium.Fixture.wasm ∧
      RunEvidence medium 2 (Medium.measuredGeometry 2) seed i Profile.Fixture.interleaving := by
  constructor
  · rintro ⟨p⟩
    exact ⟨p.C.seed, p.C.coord, p.C.interleaving, p.coord, p.interleaving⟩
  · rintro ⟨seed, w, i, hw, hi⟩
    exact ⟨mediumOfTemplates hw hi⟩

namespace Template

def ledger : Template → Ledger
  | .mediumWasm => medium
  | _ => small

def index : Template → Fin 3
  | .interleaving => 2
  | _ => 0

namespace Package

variable {t : Template} (p : Package t) (seed : List UInt8)

/-- The application matrices and initial images must come from the authenticated
compiler output for the ledger. The two digests are checked on these inputs. -/
structure Checked : Prop where
  reads : p.cells.ReadsView t.geometry t.ports
  unmasked : p.Unmasked seed
  root : (context p.plan).initRoot = pinnedRoot t.ledger t.index
  key : (t.ledger.start t.index).key = (p.circuit seed).ppElems

variable {p seed}

theorem evidence (h : p.Checked seed) :
    RunEvidence t.ledger t.index t.geometry seed (p.run t.sizing h.reads) t.entry :=
  ⟨rfl, by change t.width = _; cases t <;> rfl,
    h.root, p.shape seed t.sizing h.reads h.unmasked, h.key⟩

attribute [local irreducible] run

def smallCircuits {w : Package .smallWasm} {i : Package .interleaving}
    (hw : w.Checked seed) (hi : i.Checked seed) : SmallCircuits :=
  @smallOfTemplates seed (w.run (sizing _) hw.reads) (i.run (sizing _) hi.reads)
    (@evidence .smallWasm w seed hw) (@evidence .interleaving i seed hi)

private theorem interleaving_medium {i : Run 21}
    (h : RunEvidence small 2 (measuredGeometry 2) seed i Profile.Fixture.interleaving) :
    RunEvidence medium 2 (Medium.measuredGeometry 2) seed i Profile.Fixture.interleaving :=
  let same : small.start 2 = medium.start 2 := rfl
  ⟨h.geometry, h.width.trans (congrArg (·.width) same),
    h.root.trans (congrArg (fun x : IVC.PieceWire.Start Root fieldModulus =>
      readDigest x.initialCarry 38 (by decide)) same),
    h.shape, (congrArg (·.key) same.symm).trans h.key⟩

def mediumCircuits {w : Package .mediumWasm} {i : Package .interleaving}
    (hw : w.Checked seed) (hi : i.Checked seed) : MediumCircuits :=
  @mediumOfTemplates seed (w.run (sizing _) hw.reads) (i.run (sizing _) hi.reads)
    (@evidence .mediumWasm w seed hw) (@interleaving_medium seed (i.run (sizing _) hi.reads)
      (@evidence .interleaving i seed hi))

end Package
end Template

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.small_templates
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.medium_templates
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.Package.evidence
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.Package.smallCircuits
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.Package.mediumCircuits
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.smallOfTemplates
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.mediumOfTemplates
