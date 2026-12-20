import W24CreateEntry
import W24ProfileFixture

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 360000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire

open NightstreamFPrime.Spec.Compression.Akita (Zq)
open Exec.IVC
open Exec.IVC.DirectFresh.ThreeRunCreate (WholeRunClaims lanes)
open Exec.IVC.HeterogeneousCreate (Run)
open Factored.Small.Ideal (Schedule Protocol)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local irreducible] Exec.Circuit.CompactLane.rowsOf Exec.Circuit.CompactLane.slotOn
attribute [local irreducible] Exec.Circuit.CompactLane.slotFC

noncomputable section

/-- The ledger supplies initial states. Each program determines the memory carry
and geometry. Registration checks the CompactV2 key used for the public state. -/
structure Programs (l : Ledger) where
  ready : Ready l
  seed : List UInt8
  cols : Fin 3 → ℕ
  run : ∀ i, Run (cols i)
  starts : ∀ i, l.start i =
    { (run i).wireStart seed (l.start i).initial with key := (l.start i).key }

variable {l : Ledger}

def Programs.whole (p : Programs l) (e : Entry l) : WholeRunClaims where
  seed := p.seed
  cols := p.cols
  run := p.run
  initial i := (l.start i).initial
  claim := e.claims
  oneStep i := (e.valid i).1
  checked i := by
    have ok := (e.valid i).2
    rw [p.starts i] at ok
    exact ok

structure Registration (l : Ledger) extends Programs l where
  shape : Profile.Fixture.RegisteredShape (toPrograms.whole ready.fallback)
  key : ∀ i, (l.start i).key =
    (lanes (CompactLane.Direct.ThreeRun.rows (toPrograms.whole ready.fallback)) i).ppElems
  schedule : Schedule
  session : Entry l → List UInt8 → DirectBytes.Draws → Fin 4 → Zq

namespace Registration

variable (r : Registration l) (e : Entry l)

theorem layout : Profile.Fixture.RegisteredShape (r.whole e) := by
  intro i
  have m := r.shape i
  exact ⟨m.steps, m.memoryColumns, m.memoryRows, m.appColumns, m.appRows, m.firstLane, m.unmasked⟩

def statement : Compact.Statement :=
  ⟨⟨r.whole e, Profile.Fixture.size (r.layout e)⟩, e.inputs⟩

def protocol : Protocol (Entry l) where
  registry := r.statement
  schedule := fun _ => r.schedule
  session := r.session

theorem original :
    (r.protocol.registry e).claims.claim = e.claims ∧
    (r.protocol.registry e).input = e.inputs ∧
    (r.protocol.registry e).claims.run = r.run := ⟨rfl, rfl, rfl⟩

theorem header (i : Fin 3) :
    let st := r.protocol.registry e
    let h := st.rows.header i
    (∀ j : Fin 4, h.state (Fin.castAdd 4 j) = e.inputs i j) ∧
      (l.start i).key = (lanes (CompactLane.Direct.ThreeRun.rows st.claims) i).ppElems ∧
      (fun j : Fin 4 => h.state (Fin.natAdd 4 j)) =
        st.rows.link i (e.claims i).z0 (e.claims i).zn :=
  ⟨((r.statement e).header i).2.2, r.key i, ((r.statement e).rows.header i).binds⟩

theorem endpoints_eq (raw : ByteArray) :
    endpoints l ⟨e.claims, raw⟩ = smallEndpoints (r.protocol.registry e).registered :=
  Wire.endpoints_eq l _ _ r.starts rfl

end Registration
end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration.layout
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration.original
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration.header
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration.endpoints_eq
