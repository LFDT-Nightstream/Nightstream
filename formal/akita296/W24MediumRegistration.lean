import W24MediumEntry
import W24MediumInputs
import W24CreateEndpoints
import W24PieceProfileFixture

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 480000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

open NightstreamFPrime.Spec.Compression.Akita (Zq)
open Exec.IVC
open Exec.IVC.HeterogeneousCreate (Run)
open Exec.IVC.DirectFresh.ThreeRunCreate (lanes)
open Pieces.V2
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local irreducible] Exec.Circuit.CompactLane.rowsOf Exec.Circuit.CompactLane.slotOn
attribute [local irreducible] Exec.Circuit.CompactLane.slotFC

noncomputable section

def laneRun : Fin 5 → Fin 3 := ![0, 0, 1, 1, 2]

def Matches (l : Ledger) (seed : List UInt8) (i : Fin 3) {cols : ℕ} (x : Run cols) : Prop :=
  l.start i = { x.wireStart seed (l.start i).initial with key := (l.start i).key }

structure Registration (l : Ledger) where
  ready : Ready l
  C : HeterogeneousCreate.Create
  shape : Pieces.V2.Medium.Fixture.RegisteredShape C
  coord : Matches l C.seed 0 C.coord
  utxo : Matches l C.seed 1 C.utxo
  interleaving : Matches l C.seed 2 C.interleaving
  key : ∀ j, (l.start (laneRun j)).key = (lanes (rows C) j).ppElems
  schedule : Factored.Small.Ideal.Schedule
  session : Entry l → List UInt8 → Pieces.V2.Linked.Draws → Fin 4 → Zq

variable {l : Ledger} {seed : List UInt8} {i : Fin 3} {cols : ℕ} {x : Run cols}

private theorem wireChecks (h : Matches l seed i x) (e : Entry l) :
    PieceWire.ClaimChecks Run.wireDigest (x.wireStart seed (l.start i).initial) (e.claims i) := by
  have ok := (e.valid i).2
  unfold Matches at h
  rw [h] at ok
  exact ok

def Matches.read (h : Matches l seed i x) (e : Entry l) : x.Checked (steps i) :=
  x.ofWire seed (l.start i).initial (e.claims i) (wireChecks h e) (e.valid i).1

theorem Matches.words (h : Matches l seed i x) (e : Entry l) :
    List.ofFn (h.read e).claim.initial = (l.start i).initial ∧
    List.ofFn (h.read e).claim.final = (e.claims i).finalState := by
  have ok := wireChecks h e
  exact ⟨Run.readState ok.1, Run.readState ok.2.1⟩

namespace Registration

variable (r : Registration l) (e : Entry l)

def assemble : r.C.Checked :=
  ⟨r.coord.read e, r.utxo.read e, r.interleaving.read e, e.midpoints 0, e.midpoints 1⟩

def statement : Registered :=
  Pieces.V2.Medium.register r.C (r.assemble e) (Pieces.V2.Medium.Fixture.size r.shape) e.inputs

def protocol : Pieces.V2.Linked.Verifier.Protocol (Entry l) where
  registry := r.statement
  schedule := fun _ => r.schedule
  session := r.session

theorem endpoints_eq (raw : ByteArray) :
    endpoints l ⟨e.claims, raw⟩ = linkedEndpoints (r.protocol.registry e) := by
  have hc := (r.coord.words e)
  have hu := (r.utxo.words e)
  have hi := (r.interleaving.words e)
  unfold endpoints linkedEndpoints
  congr 1
  · funext j
    fin_cases j
    · exact hc.1.symm
    · exact hu.1.symm
    · exact hi.1.symm
  · funext j
    fin_cases j
    · exact hc.2.symm
    · exact hu.2.symm
    · exact hi.2.symm

end Registration
end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Matches.words
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Registration.endpoints_eq
