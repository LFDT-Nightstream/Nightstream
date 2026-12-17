import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# DR-037's whole-run create: its frame of any number of runs and the axiom audit of its theorems

DR-037 (`paper/decisions/DR-037-whole-run-memory.md`, plan item 2, unit R2): the whole-run create
compresses a step run and a close run for each of the create's three memory runs, six runs in one
frame. The frame holds any number of v1 lane circuits on one key seed, and the direct assignment
of PR 90 binds any number of registered lanes' rows. Each target states theorems of the library as
they are.

* `WholeRunCreateRealSound`: under Akita's opening knowledge, an accepted create of three checked
  whole-run claims fails to give each run's `RunOutcome` with probability at most
  `queries · ε + ε_Akita`. A run's outcome is an execution that attests its memory claim, or a run
  collision, a bad challenge, a link collision or a close collision.
* `LinkedRunCreateRealSound`: the same bound for the linked create's eight statements, whose
  coordinator and UTXO step runs each split into two pieces at a midpoint.
* `LinkedRunCreateWireSound`: the same bound for the linked create on bytes: a frame is bytes that
  decode to a version 2 envelope, pass the verifier's checks and verify at their eight statements
  (`RunWire.VerifiedBytes`), with the create's trusted inputs registered.
-/

namespace ProtogaLattice.Tests.ExecRunCreate

open ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.HeterogeneousFresh

attribute [local instance] ProtogaLattice.Exec.Circuit.fact_nonSquare_v1

/-- Under Akita opening knowledge, the probability of failing to recover every run's outcome from an
accepted create of three checked whole-run claims on six lanes is bounded by the query budget times
the per-query error plus the opening knowledge error. -/
def WholeRunCreateRealSound : Prop :=
  ∀ (C : WholeRunCreate.Create) (profile : Profile (ℓ₀ := 6) C.frame.lane) (ε εAkita : ℝ)
    (real : Game (Option (C.Checked × Option (Profile.Outcome (ℓ₀ := 6) C.frame.lane))))
    (queries : ℕ),
    0 ≤ ε → profile.Fits ε →
    OpeningKnowledge (C.frame.openingGame profile C.statements)
      (fun st => prob st (restore real queries [])
        (C.frame.OpeningFailed profile C.statements C.Good))
      (C.frame.OpeningFailed profile C.statements C.Good) queries εAkita →
    ∀ st, prob st (restore real queries []) (C.frame.OpeningFailed profile C.statements C.Good) ≤
      queries * ε + εAkita

theorem wholeRunCreateRealSound : WholeRunCreateRealSound := by
  intro C profile _ _ real queries nonneg fits akita st
  exact LaneFrame.opening_real_sound nonneg fits C.pieces real queries akita st

/-- Under Akita opening knowledge, the probability of failing to recover every run's outcome from an
accepted linked create of three checked whole-run claims and two midpoints on eight lanes is
bounded by the query budget times the per-query error plus the opening knowledge error. -/
def LinkedRunCreateRealSound : Prop :=
  ∀ (C : WholeRunCreate.Create) (profile : Profile (ℓ₀ := 6) C.linkedFrame.lane) (ε εAkita : ℝ)
    (real : Game (Option (C.LinkedChecked × Option (Profile.Outcome (ℓ₀ := 6) C.linkedFrame.lane))))
    (queries : ℕ),
    0 ≤ ε → profile.Fits ε →
    OpeningKnowledge (C.linkedFrame.openingGame profile C.linkedStatements)
      (fun st => prob st (restore real queries [])
        (C.linkedFrame.OpeningFailed profile C.linkedStatements C.LinkedGood))
      (C.linkedFrame.OpeningFailed profile C.linkedStatements C.LinkedGood) queries εAkita →
    ∀ st, prob st (restore real queries [])
      (C.linkedFrame.OpeningFailed profile C.linkedStatements C.LinkedGood) ≤ queries * ε + εAkita

theorem linkedRunCreateRealSound : LinkedRunCreateRealSound := by
  intro C profile _ _ real queries nonneg fits akita st
  exact LaneFrame.opening_real_sound nonneg fits C.linkedPieces real queries akita st

/-- Under Akita opening knowledge, the probability of failing to recover every run's outcome from
accepted bytes of the linked create, whose verifier inputs are the create's, on eight lanes is
bounded by the query budget times the per-query error plus the opening knowledge error. -/
def LinkedRunCreateWireSound : Prop :=
  ∀ (Meta : Type) (C : WholeRunCreate.Create)
    (codec : PieceWire.Interfaces Meta (RunWire.InnerProof Exec.Memory.fieldModulus))
    (ctx : RunWire.Context Meta Exec.Memory.Digest Exec.Memory.fieldModulus)
    (profile : Profile (ℓ₀ := 6) C.linkedFrame.lane) (ε εAkita : ℝ)
    (real : Game (Option (C.WireFrame codec ctx ×
      Option (Profile.Outcome (ℓ₀ := 6) C.linkedFrame.lane)))) (queries : ℕ),
    0 ≤ ε → profile.Fits ε →
    OpeningKnowledge (C.linkedFrame.openingGame profile (C.wireStatements codec ctx))
      (fun st => prob st (restore real queries [])
        (C.linkedFrame.OpeningFailed profile (C.wireStatements codec ctx) (C.wireGood codec ctx)))
      (C.linkedFrame.OpeningFailed profile (C.wireStatements codec ctx) (C.wireGood codec ctx))
      queries εAkita →
    ∀ st, prob st (restore real queries [])
      (C.linkedFrame.OpeningFailed profile (C.wireStatements codec ctx) (C.wireGood codec ctx)) ≤
      queries * ε + εAkita

theorem linkedRunCreateWireSound : LinkedRunCreateWireSound := by
  intro _ C codec ctx profile _ _ real queries nonneg fits akita st
  exact LaneFrame.opening_real_sound nonneg fits (C.wirePieces codec ctx) real queries akita st

end ProtogaLattice.Tests.ExecRunCreate

#audit_axioms ProtogaLattice.Tests.ExecRunCreate.wholeRunCreateRealSound
#audit_axioms ProtogaLattice.Tests.ExecRunCreate.linkedRunCreateRealSound
#audit_axioms ProtogaLattice.Tests.ExecRunCreate.linkedRunCreateWireSound
#audit_axioms ProtogaLattice.Exec.IVC.WholeRunCreate.Create.linkedOfWire_statements
#audit_axioms ProtogaLattice.Exec.IVC.WholeRunCreate.Create.wirePieces

#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.LaneFrame.openingGame_avoids
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.LaneFrame.openingGame_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.LaneFrame.opening_ideal_sound
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.LaneFrame.opening_real_sound
#audit_axioms ProtogaLattice.Compression.Game.OpeningKnowledge.transfer
#audit_axioms ProtogaLattice.Exec.IVC.WholeRunCreate.MemoryRun.readState
#audit_axioms ProtogaLattice.Exec.IVC.WholeRunCreate.MemoryRun.runChecks
#audit_axioms ProtogaLattice.Exec.IVC.WholeRunCreate.MemoryRun.outcome
#audit_axioms ProtogaLattice.Exec.IVC.WholeRunCreate.MemoryRun.twoPieces
#audit_axioms ProtogaLattice.Exec.IVC.WholeRunCreate.Create.statementPieces
#audit_axioms ProtogaLattice.Exec.IVC.WholeRunCreate.Create.pieces
#audit_axioms ProtogaLattice.Exec.IVC.WholeRunCreate.Create.linkedStatementPieces
#audit_axioms ProtogaLattice.Exec.IVC.WholeRunCreate.Create.linkedPieces

#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.LaneFrame.circuitSound
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.join

#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.padded_zero
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.RowBinding.assignment
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.evidence_of_cleared
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.joined_of_cleared
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.opening_avoids
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.opening_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.ideal_sound
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.real_sound
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.checkpoint_sound

#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.packed_of_bounds
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.evalCell
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.evalForm
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.evalMatrix
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.slots_mat
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.namedMatrix
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.realRow
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.namedLane
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.realLane
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.rowPastEnd
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.rowBinding
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.list_degree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.prod_vars_degree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.ccs_degree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.lane_degree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.degree
