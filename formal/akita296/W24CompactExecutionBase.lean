import W24Memory
import NightstreamFPrime.Spec.Compression.Akita.Commitment
import ProtogaLattice.Proofs.Compression.Fresh.Direct.CompactThreeRun

set_option autoImplicit false
set_option maxRecDepth 16000
set_option maxHeartbeats 450000

namespace ProtogaLattice.Akita.Fresh24.Compact

open NightstreamFPrime.Spec.Compression.Akita (Table)
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate (weights small512 rowBinding packed_of_bounds)
open ProtogaLattice.Exec.IVC.CompactLane
open ProtogaLattice.Exec.IVC.CompactLane.Direct.ThreeRun (Registered)
open ProtogaLattice.Exec.IVC.HeterogeneousFresh
open ProtogaLattice.Protocols.Memory (PieceMemoryData Attests runOf)
open ProtogaLattice.Exec.Memory
open Fin.CommRing
open scoped Matrix

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC
local notation "Q" => Memory.fieldModulus
local notation "E" => Fq2 Q 2

noncomputable section

variable (r : Registered) (w : Table) (c : Fin 3)

def ClearedRows : Prop :=
  Cleared r.batches (weights r.geom r.profile small512)
    (fun i => algebraMap (ZMod Q) E (w i)) r.profile.wVars

def memory :
    PieceMemoryData (Fin 3 → Memory.F) Memory.Digest
      (Fin (r.claims.run c).app.width → Memory.F) (Fin 42 → Memory.F) (compactTypes (r.lane c)) :=
  let x := r.claims.run c
  let m := r.claims.frame.checked c
  ⟨compactScheme (r.lane c), Memory.context x.plan, x.model, x.binding, x.n, x.read,
    Memory.Reach x.plan.toGeometry, x.startWords, m.start, m.final, m.claim, x.planValid,
    MemoryApp.joinCells_refines x.n x.plan x.app x.cells x.fieldValid x.reads x.slot,
    MemoryApp.start_decode x.plan x.app x.fieldValid⟩

abbrev LaneReport := Application.Report (compactTypes (r.lane c)) Memory.Digest
  (Fin (r.claims.run c).app.width → Memory.F) (Fin 42 → Memory.F)

abbrev Reports := (i : Fin 3) → LaneReport r i

def reports : Reports r := fun i => Application.report (memory r i) (r.evidence w i)

def Executes : Prop := ∀ i, Application.Executes (memory r i) (r.evidence w i)

def TrueStatement : Prop := ∃ t : Table, ClearedRows r t ∧ Executes r t

def witness := r.profile.directW w c (r.hdr c).state

theorem originalHeader :
    (r.hdr c).z0 = (r.claims.claim c).z0 ∧ (r.hdr c).zn = (r.claims.claim c).zn ∧
    (memory r c).initial = (r.claims.claim c).z0 ∧ (memory r c).final = (r.claims.claim c).zn ∧
    ∀ j, (r.hdr c).state (Fin.castAdd _ j) = r.input c j :=
  ⟨rfl, rfl, rfl, rfl, fun j => by
    dsimp only [IVC.CompactLane.Direct.ThreeRun.Registered.hdr, IVC.CompactLane.Direct.ThreeRun.header, directPublicState]
    rw [Fin.addCases_left]⟩

theorem fresh (cleared : ClearedRows r w) :
    IVC.Lane.FreshOK (ℓ₀ := 6) (r.lane c)
      ((r.lane c).key *ᵥ witness r w c, (r.hdr c).state) (witness r w c) := by
  have hr := rowBinding r.geom r.profile r.hdr small512
    (packed_of_bounds _ _ r.geometry.packed) r.geometry.support
  obtain ⟨cs, ternary⟩ := hr.assignment _ _ _ _ _ _ w cleared c
  exact r.profile.freshOfAssignment w c _ cs ternary

theorem sound : FPrimeSound (r.lane c) (r.read c) :=
  Circuit.CompactLane.sound _ _ _ _ (r.1.property c)

theorem valid (cleared : ClearedRows r w) :
    evidenceValid (memory r c).scheme (memory r c).initial (memory r c).final (r.evidence w c) := by
  have hr := rowBinding r.geom r.profile r.hdr small512
    (packed_of_bounds _ _ r.geometry.packed) r.geometry.support
  obtain ⟨cs, ternary⟩ := hr.assignment _ _ _ _ _ _ w cleared c
  exact directFresh_valid r.profile c (r.read c) (sound r c) w (r.input c) _ _ cs ternary

theorem lane_or_hit (cleared : ClearedRows r w) :
    Application.Executes (memory r c) (r.evidence w c) ∨
      Application.Hit (memory r c) (reports r w c) :=
  Application.executes_or_hit (memory r c) (r.claims.frame.checked c).checks
    (r.evidence w c) (valid r w c cleared)

theorem executions (runs : Executes r w) :
    ∃ ws : (i : Fin 3) → (compactTypes (r.lane i)).Witness, ∀ i,
      r.evidence w i = .inl (ws i) ∧
      (compactScheme (r.lane i)).valid (r.claims.claim i).z0 (ws i) ∧
      (compactScheme (r.lane i)).step (r.claims.claim i).z0 (ws i) = (r.claims.claim i).zn ∧
      Attests (memory r i).ctx (memory r i).app ((memory r i).claim.statement (memory r i).n)
        (runOf (memory r i).read [ws i]) :=
  ⟨fun i => (runs i).choose, fun i => (runs i).choose_spec⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.fresh
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.originalHeader
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.valid
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.lane_or_hit
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.executions
end
end ProtogaLattice.Akita.Fresh24.Compact
