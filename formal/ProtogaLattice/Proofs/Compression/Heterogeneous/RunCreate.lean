import ProtogaLattice.Proofs.Compression.Heterogeneous.FrameCreate
import ProtogaLattice.Implementation.Compression.Piecewise.RunWire
import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Claim

/-!
# DR-037's whole-run create: three memory runs on six lanes

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 2, unit R2. The create's
coordinator, UTXO and interleaving runs are each a step run on the whole-run block of `n` steps
joined to the run's application cells, and a close run on the close block. The six lanes share one
seed and one compressed proof (`LaneFrame.openingGame`). The heterogeneous profile proves one IVC
step a lane, so each step run is one IVC step (`K = 1`). Each run's wire claim
(`RunWire.Claim`) passes the claim check against the run's trusted start, and its two statements
are the step run's and the close's. The linked create splits the coordinator's and the UTXO's step
runs into two one-step pieces at a midpoint (`K = 2`), eight statements on eight lanes.

* `MemoryRun`, `MemoryRun.stepSpec`, `MemoryRun.closeSpec`: a memory run's plan, application, cells,
  `n` and the two lanes' columns and spans, where the joined block and the close block fit.
* `MemoryRun.wireStart`, `MemoryRun.Checked`, `MemoryRun.memoryClaim`, `MemoryRun.statements`: the
  run's trusted start, a wire claim of `K` IVC steps that passes the claim check from it, the
  memory claim it names and its two statements.
* `MemoryRun.runChecks`, `MemoryRun.outcome`, `MemoryRun.twoPieces`: statements at the claim's
  endpoints pass `RunChecks`, so a step witness, or two step pieces linked at a midpoint, and a
  close witness valid there give `RunOutcome`.
* `Create`, `Create.frame`, `Create.Checked`, `Create.statements`, `Create.Good`,
  `Create.statementPieces`, `Create.pieces`: the create's six lanes, its three checked claims and
  six statements, and the three runs' outcomes, which valid witnesses at the statements give, and
  so at a recovered outcome whose statements match.
* `Create.linkedFrame`, `Create.LinkedChecked`, `Create.linkedStatements`, `Create.LinkedGood`,
  `Create.linkedStatementPieces`, `Create.linkedPieces`: the same for the linked create's eight lanes, two checked claims of two
  steps and their midpoints, and one of one step.
* `Create.WireRegistration`, `Create.linkedOfWire`, `Create.linkedOfWire_statements`: a checked
  envelope whose trusted inputs are the create's is a linked check with the envelope's statements.
* `Create.WireFrame`, `Create.wireStatements`, `Create.wireGood`, `Create.wirePieces`: accepted bytes
  and their registration as the linked create's frame, whose statements are the bytes' and whose
  witnesses at a matching outcome give every run's outcome.
-/

namespace ProtogaLattice.Exec.IVC.WholeRunCreate

open ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.Memory ProtogaLattice.Exec.Memory
  ProtogaLattice.Exec.Memory.WholeRun HeterogeneousFresh
open Fin.CommRing Circuit

attribute [local instance] Circuit.fact_nonSquare_v1

local notation "Q" => fieldModulus

/-- One memory run of the create: its plan, application and cells, `n` Nebula steps an IVC step,
and the step lane's and the close lane's columns and spans, on which the joined block and the close
block fit. -/
structure MemoryRun where
  plan : Plan
  app : PortApp plan.toGeometry
  cells : CellBlock Q
  n : ℕ
  cols : ℕ
  closeCols : ℕ
  spans : List Span
  closeSpans : List Span
  colFits : 4 + 4 < 2 ^ cols
  closeColFits : 4 + 4 < 2 ^ closeCols
  slot : 0 < n
  fieldValid : plan.toGeometry.FieldValid
  planValid : plan.Valid
  reads : cells.ReadsView plan.toGeometry app
  laneFits : V1LaneFits colFits (Block.ofCells (RunBlock.joinCells plan.toGeometry app n cells)) spans
  closeFits : V1LaneFits closeColFits
    (Block.ofCells (MemoryApp.blockCells (CloseBlock.block plan.toGeometry app))) closeSpans

namespace MemoryRun

variable (R : MemoryRun)

/-- The step lane: the whole-run block of `n` steps joined to the cells. -/
def stepSpec : LaneSpec :=
  ⟨R.cols, R.colFits, Block.ofCells (RunBlock.joinCells R.plan.toGeometry R.app R.n R.cells),
    R.spans, R.laneFits⟩

/-- The close lane: the close block's cells. -/
def closeSpec : LaneSpec :=
  ⟨R.closeCols, R.closeColFits,
    Block.ofCells (MemoryApp.blockCells (CloseBlock.block R.plan.toGeometry R.app)), R.closeSpans,
    R.closeFits⟩

/-- The joined application. -/
abbrev model := MemoryApp.joinedModel R.plan.toGeometry R.app R.cells

/-- What a joined witness reads as. -/
abbrev read := RunBlock.joinedRead R.plan.toGeometry R.app R.n R.cells

/-- The run state digest of state and carry words, as the wire's start check takes it. -/
def wireDigest (state : List F) (words : Fin 28 → F) : Digest :=
  fun i => (runStateWords state (List.ofFn words)).getD i 0

/-- The claim digest, as the close statement's output. -/
def wireClaimDigest (state : List F) (ts : F) (root init : Digest) : Digest :=
  fun i => (claimWords state ts root init).getD i 0

/-- The run's trusted start from the initial state words. -/
noncomputable def wireStart (seed : List UInt8) (initial : List F) : RunWire.Start Digest Q :=
  ⟨(Exec.IVC.v1LaneIVC R.colFits seed R.stepSpec.block R.spans).scheme.key,
    (closeLane R.plan R.app R.closeColFits seed R.closeSpans).scheme.key, initial,
    runVector (Protocols.Memory.WholeRun.startCarry (context R.plan)), R.app.width, R.n, R.plan.n,
    R.plan.sMax, (context R.plan).initRoot⟩

/-- A wire claim of `steps` IVC steps that passes the claim check from the run's start. -/
structure Checked (seed : List UInt8) (steps : ℕ) where
  initial : List F
  claim : RunWire.Claim Q
  stepCount : claim.steps.toNat = steps
  checks : RunWire.ClaimChecks wireDigest (R.wireStart seed initial) claim

variable {R} {seed : List UInt8} {steps : ℕ}

/-- The memory claim a checked wire claim names. -/
def memoryClaim (m : R.Checked seed steps) : RunClaim R.app.width :=
  ⟨fun j => m.initial.getD j.val 0, fun j => m.claim.finalState.getD j.val 0, m.claim.finalTs,
    m.claim.finalRoot⟩

variable (R) in
/-- The step run's statement and the close's. -/
noncomputable def statements (m : R.Checked seed steps) : Fin 2 → PieceWire.Statement Digest Q :=
  RunWire.statements wireClaimDigest (R.wireStart seed m.initial) m.claim

/-- A list of `w` words read back word by word is the list. -/
theorem readState {xs : List F} {w : ℕ} (size : xs.length = w) :
    List.ofFn (fun i : Fin w => xs.getD i.val 0) = xs := by
  apply List.ext_getElem
  · simp [size]
  · intro i _ hi
    simp only [List.getElem_ofFn]
    rw [List.getD_eq_getElem _ _ hi]

/-- A step statement of the checked claim's steps from its start and a close statement of one step
from its end to the claim digest pass `RunChecks`. -/
theorem runChecks (m : R.Checked seed steps) {z0 zn zc : Fin 4 → F} (hz0 : z0 = m.claim.z0)
    (hzc : zc = wireClaimDigest m.claim.finalState m.claim.finalTs
      m.claim.finalRoot (context R.plan).initRoot) :
    RunChecks R.plan R.n ⟨steps, z0, zn⟩ ⟨1, zn, zc⟩ (memoryClaim m) := by
  obtain ⟨initialWidth, finalWidth, least, within, start⟩ := m.checks
  change m.initial.length = R.app.width at initialWidth
  change m.claim.finalState.length = R.app.width at finalWidth
  change 1 ≤ m.claim.steps.toNat at least
  change m.claim.steps.toNat * R.n ≤ R.plan.sMax * R.plan.n at within
  rw [m.stepCount] at least within
  refine ⟨⟨least, within⟩, ?_, rfl, rfl, ?_⟩
  · change List.ofFn z0 = runStateWords (List.ofFn fun j : Fin R.app.width => m.initial.getD j.val 0)
      (List.ofFn (runVector (Protocols.Memory.WholeRun.startCarry (context R.plan))))
    rw [readState initialWidth, hz0, start]
    exact CloseBlock.ofFn_getD (runStateWords_length _ _)
  · change List.ofFn zc = claimWords
      (List.ofFn fun j : Fin R.app.width => m.claim.finalState.getD j.val 0) m.claim.finalTs
      m.claim.finalRoot (context R.plan).initRoot
    rw [readState finalWidth, hzc]
    exact CloseBlock.ofFn_getD (claimWords_length _ _ _ _)

/-- A step witness valid from the checked claim's start to its end and a close witness valid from
its end to the claim digest give the run's outcome. -/
theorem outcome (m : R.Checked seed 1) {z0 zn zn' zc : Fin 4 → F} (hz0 : z0 = m.claim.z0)
    (hzn : zn = m.claim.zn) (hzn' : zn' = m.claim.zn)
    (hzc : zc = wireClaimDigest m.claim.finalState m.claim.finalTs m.claim.finalRoot
      (context R.plan).initRoot)
    {w : (Exec.IVC.v1LaneIVC R.colFits seed R.stepSpec.block R.spans).types.Witness}
    {w' : (closeLane R.plan R.app R.closeColFits seed R.closeSpans).types.Witness}
    (step : evidenceValid (Exec.IVC.v1LaneIVC R.colFits seed R.stepSpec.block R.spans).scheme z0 zn
      (.inl w))
    (close : evidenceValid (closeLane R.plan R.app R.closeColFits seed R.closeSpans).scheme zn' zc
      (.inl w')) :
    RunOutcome R.model R.n R.read (memoryClaim m) [w] w' := by
  subst hzn hzn'
  obtain ⟨ω, same, good⟩ := RunChecks.sound (R := Exec.IVC.v1LaneRelations R.colFits seed
      R.stepSpec.block R.spans)
    (R' := closeRelations R.plan R.app R.closeColFits seed R.closeSpans)
    (c := (⟨1, z0, m.claim.zn, none⟩ : Claim (Exec.IVC.v1LaneIVC R.colFits seed R.stepSpec.block
      R.spans).types Unit))
    (c' := (⟨1, m.claim.zn, zc, none⟩ : Claim (closeLane R.plan R.app R.closeColFits seed
      R.closeSpans).types Unit))
    R.planValid R.fieldValid
    (RunBlock.joinCells_refines R.n R.plan R.app R.cells R.fieldValid R.reads R.slot) R.slot
    (Nat.le_sub_one_of_lt (runIndices_lt R.fieldValid.toValid)) R.closeColFits seed R.closeSpans
    (runChecks m hz0 hzc) (ws := [w]) (ws' := [w']) ⟨rfl, ⟨step.1, trivial⟩, step.2⟩
    ⟨rfl, ⟨close.1, trivial⟩, close.2⟩
  cases same
  exact good

/-- Step witnesses valid from the checked claim's start to a midpoint and from that midpoint to its
end, and a close witness valid from its end to the claim digest, give the run's outcome. -/
theorem twoPieces (m : R.Checked seed 2) {z0 mid mid' zn zn' zc : Fin 4 → F}
    (hz0 : z0 = m.claim.z0) (link : mid = mid') (hzn : zn = m.claim.zn) (hzn' : zn' = m.claim.zn)
    (hzc : zc = wireClaimDigest m.claim.finalState m.claim.finalTs m.claim.finalRoot
      (context R.plan).initRoot)
    {a b : (Exec.IVC.v1LaneIVC R.colFits seed R.stepSpec.block R.spans).types.Witness}
    {w' : (closeLane R.plan R.app R.closeColFits seed R.closeSpans).types.Witness}
    (first : evidenceValid (Exec.IVC.v1LaneIVC R.colFits seed R.stepSpec.block R.spans).scheme z0
      mid (.inl a))
    (second : evidenceValid (Exec.IVC.v1LaneIVC R.colFits seed R.stepSpec.block R.spans).scheme
      mid' zn (.inl b))
    (close : evidenceValid (closeLane R.plan R.app R.closeColFits seed R.closeSpans).scheme zn' zc
      (.inl w')) :
    RunOutcome R.model R.n R.read (memoryClaim m) [a, b] w' := by
  subst link hzn hzn'
  obtain ⟨ω, same, good⟩ := RunChecks.sound (R := Exec.IVC.v1LaneRelations R.colFits seed
      R.stepSpec.block R.spans)
    (R' := closeRelations R.plan R.app R.closeColFits seed R.closeSpans)
    (c := (⟨2, z0, m.claim.zn, none⟩ : Claim (Exec.IVC.v1LaneIVC R.colFits seed R.stepSpec.block
      R.spans).types Unit))
    (c' := (⟨1, m.claim.zn, zc, none⟩ : Claim (closeLane R.plan R.app R.closeColFits seed
      R.closeSpans).types Unit))
    R.planValid R.fieldValid
    (RunBlock.joinCells_refines R.n R.plan R.app R.cells R.fieldValid R.reads R.slot) R.slot
    (Nat.le_sub_one_of_lt (runIndices_lt R.fieldValid.toValid)) R.closeColFits seed R.closeSpans
    (runChecks m hz0 hzc) (ws := [a, b]) (ws' := [w'])
    ⟨rfl, ⟨first.1, first.2 ▸ second.1, trivial⟩, by
      have last := second.2
      rw [← first.2] at last
      exact last⟩
    ⟨rfl, ⟨close.1, trivial⟩, close.2⟩
  cases same
  exact good

end MemoryRun

/-- DR-037's whole-run create: the coordinator, UTXO and interleaving runs on one seed. -/
structure Create where
  seed : List UInt8
  coord : MemoryRun
  utxo : MemoryRun
  interleaving : MemoryRun

namespace Create

variable (C : Create)

/-- The six lanes: each run's step lane, then its close lane. -/
def specs : Fin 6 → LaneSpec :=
  ![C.coord.stepSpec, C.coord.closeSpec, C.utxo.stepSpec, C.utxo.closeSpec,
    C.interleaving.stepSpec, C.interleaving.closeSpec]

/-- The six lanes on the create's seed. -/
def frame : LaneFrame 6 := LaneFrame.ofSpecs C.seed C.specs

/-- The three runs' checked wire claims. -/
structure Checked where
  coord : C.coord.Checked C.seed 1
  utxo : C.utxo.Checked C.seed 1
  interleaving : C.interleaving.Checked C.seed 1

/-- The six statements, each run's step statement and then its close statement. -/
noncomputable def statements (m : C.Checked) : Fin 6 → PieceWire.Statement Digest Q :=
  ![C.coord.statements m.coord 0, C.coord.statements m.coord 1,
    C.utxo.statements m.utxo 0, C.utxo.statements m.utxo 1,
    C.interleaving.statements m.interleaving 0, C.interleaving.statements m.interleaving 1]

/-- Each run's outcome for its checked claim, from its step witness and its close witness. -/
def Good (m : C.Checked) (ws : (c : Fin 6) → (C.frame.lane c).types.Witness) : Prop :=
  RunOutcome C.coord.model C.coord.n C.coord.read (MemoryRun.memoryClaim m.coord) [ws 0] (ws 1) ∧
    RunOutcome C.utxo.model C.utxo.n C.utxo.read (MemoryRun.memoryClaim m.utxo) [ws 2] (ws 3) ∧
    RunOutcome C.interleaving.model C.interleaving.n C.interleaving.read
      (MemoryRun.memoryClaim m.interleaving) [ws 4] (ws 5)

/-- Witnesses valid at the checked claims' six statements give every run's outcome, the `pieces`
premise of `DirectFresh.RegisteredLanes.real_sound` at those endpoints. -/
theorem statementPieces (m : C.Checked) (ws : (c : Fin 6) → (C.frame.lane c).types.Witness)
    (valid : ∀ c, evidenceValid (C.frame.lane c).scheme (C.statements m c).z0
      (C.statements m c).zn (.inl (ws c))) :
    C.Good m ws :=
  ⟨MemoryRun.outcome m.coord rfl rfl rfl rfl (valid 0) (valid 1),
    MemoryRun.outcome m.utxo rfl rfl rfl rfl (valid 2) (valid 3),
    MemoryRun.outcome m.interleaving rfl rfl rfl rfl (valid 4) (valid 5)⟩

/-- Witnesses valid at statements that match the checked claims give every run's outcome. -/
theorem pieces (m : C.Checked) (out : Profile.Outcome (ℓ₀ := 6) C.frame.lane)
    (same : C.frame.publicStatements out = C.statements m)
    (ws : (c : Fin 6) → (C.frame.lane c).types.Witness)
    (valid : ∀ c, evidenceValid (C.frame.lane c).scheme (out.1 c).z0 (out.1 c).zn (.inl (ws c))) :
    C.Good m ws := by
  refine C.statementPieces m ws fun c => ?_
  have z0 := congrArg PieceWire.Statement.z0 (congrFun same c)
  have zn := congrArg PieceWire.Statement.zn (congrFun same c)
  exact z0 ▸ zn ▸ valid c

/-- The linked create's eight lanes: the coordinator's step lane twice and its close lane, the
UTXO's step lane twice and its close lane, then the interleaving's step and close lanes. -/
def linkedSpecs : Fin 8 → LaneSpec :=
  ![C.coord.stepSpec, C.coord.stepSpec, C.coord.closeSpec, C.utxo.stepSpec, C.utxo.stepSpec,
    C.utxo.closeSpec, C.interleaving.stepSpec, C.interleaving.closeSpec]

/-- The eight lanes on the create's seed. -/
def linkedFrame : LaneFrame 8 := LaneFrame.ofSpecs C.seed C.linkedSpecs

/-- The linked create's checked claims: the coordinator's and the UTXO's step runs of two IVC
steps, the interleaving's of one, and the two midpoints. -/
structure LinkedChecked where
  coord : C.coord.Checked C.seed 2
  utxo : C.utxo.Checked C.seed 2
  interleaving : C.interleaving.Checked C.seed 1
  midpoint0 : Digest
  midpoint1 : Digest

/-- The eight statements, in `RunWire.linkedStatements` order. -/
noncomputable def linkedStatements (m : C.LinkedChecked) : Fin 8 → PieceWire.Statement Digest Q :=
  RunWire.linkedStatements MemoryRun.wireClaimDigest (C.coord.wireStart C.seed m.coord.initial)
    (C.utxo.wireStart C.seed m.utxo.initial)
    (C.interleaving.wireStart C.seed m.interleaving.initial) m.coord.claim m.utxo.claim
    m.interleaving.claim m.midpoint0 m.midpoint1

/-- Each run's outcome for its checked claim, from its step pieces and its close witness. -/
def LinkedGood (m : C.LinkedChecked) (ws : (c : Fin 8) → (C.linkedFrame.lane c).types.Witness) : Prop :=
  RunOutcome C.coord.model C.coord.n C.coord.read (MemoryRun.memoryClaim m.coord) [ws 0, ws 1]
      (ws 2) ∧
    RunOutcome C.utxo.model C.utxo.n C.utxo.read (MemoryRun.memoryClaim m.utxo) [ws 3, ws 4]
      (ws 5) ∧
    RunOutcome C.interleaving.model C.interleaving.n C.interleaving.read
      (MemoryRun.memoryClaim m.interleaving) [ws 6] (ws 7)

/-- Witnesses valid at the linked claims' eight statements give every run's outcome. -/
theorem linkedStatementPieces (m : C.LinkedChecked)
    (ws : (c : Fin 8) → (C.linkedFrame.lane c).types.Witness)
    (valid : ∀ c, evidenceValid (C.linkedFrame.lane c).scheme (C.linkedStatements m c).z0
      (C.linkedStatements m c).zn (.inl (ws c))) :
    C.LinkedGood m ws :=
  ⟨MemoryRun.twoPieces m.coord rfl rfl rfl rfl rfl (valid 0) (valid 1) (valid 2),
    MemoryRun.twoPieces m.utxo rfl rfl rfl rfl rfl (valid 3) (valid 4) (valid 5),
    MemoryRun.outcome m.interleaving rfl rfl rfl rfl (valid 6) (valid 7)⟩

/-- Witnesses valid at statements that match the linked claims give every run's outcome. -/
theorem linkedPieces (m : C.LinkedChecked) (out : Profile.Outcome (ℓ₀ := 6) C.linkedFrame.lane)
    (same : C.linkedFrame.publicStatements out = C.linkedStatements m)
    (ws : (c : Fin 8) → (C.linkedFrame.lane c).types.Witness)
    (valid : ∀ c, evidenceValid (C.linkedFrame.lane c).scheme (out.1 c).z0 (out.1 c).zn
      (.inl (ws c))) :
    C.LinkedGood m ws := by
  refine C.linkedStatementPieces m ws fun c => ?_
  have z0 := congrArg PieceWire.Statement.z0 (congrFun same c)
  have zn := congrArg PieceWire.Statement.zn (congrFun same c)
  exact z0 ▸ zn ▸ valid c

section Wire

variable {Meta : Type} {codec : PieceWire.Interfaces Meta (RunWire.InnerProof Q)}
  {ctx : RunWire.Context Meta Digest Q} {env : PieceWire.Envelope Meta (RunWire.InnerProof Q) codec Q}

/-- The verifier's trusted inputs are the create's: its run state digest and claim digest, and each
run's start from the run's keys and the start's initial state. -/
structure WireRegistration (wire : RunWire.Checked codec ctx env) : Prop where
  digest : ctx.digest = MemoryRun.wireDigest
  claimDigest : ctx.claimDigest = MemoryRun.wireClaimDigest
  coord : wire.a = C.coord.wireStart C.seed wire.a.initial
  utxo : wire.b = C.utxo.wireStart C.seed wire.b.initial
  interleaving : ctx.interleaving = C.interleaving.wireStart C.seed ctx.interleaving.initial

/-- A registered checked envelope's claims and midpoints as the linked create's checked claims. -/
noncomputable def linkedOfWire (wire : RunWire.Checked codec ctx env)
    (registered : C.WireRegistration wire) : C.LinkedChecked := by
  have checks : RunWire.ClaimChecks MemoryRun.wireDigest (C.coord.wireStart C.seed wire.a.initial)
        wire.x ∧
      RunWire.ClaimChecks MemoryRun.wireDigest (C.utxo.wireStart C.seed wire.b.initial) wire.y ∧
      RunWire.ClaimChecks MemoryRun.wireDigest
        (C.interleaving.wireStart C.seed ctx.interleaving.initial) wire.z := by
    obtain ⟨_, _, _, _, _, _, _, _, hx, hy, hz, _⟩ := wire.valid
    rw [registered.digest, registered.coord] at hx
    rw [registered.digest, registered.utxo] at hy
    rw [registered.digest, registered.interleaving] at hz
    exact ⟨hx, hy, hz⟩
  have steps : wire.x.steps.toNat = 2 ∧ wire.y.steps.toNat = 2 ∧ wire.z.steps.toNat = 1 := by
    obtain ⟨_, _, _, _, _, hx, hy, hz, _⟩ := wire.valid
    exact ⟨hx, hy, hz⟩
  exact ⟨⟨wire.a.initial, wire.x, steps.1, checks.1⟩, ⟨wire.b.initial, wire.y, steps.2.1, checks.2.1⟩,
    ⟨ctx.interleaving.initial, wire.z, steps.2.2, checks.2.2⟩, env.midpoint0, env.midpoint1⟩

/-- The linked check of a registered envelope has the envelope's eight statements. -/
theorem linkedOfWire_statements (wire : RunWire.Checked codec ctx env)
    (registered : C.WireRegistration wire) :
    C.linkedStatements (C.linkedOfWire wire registered) = wire.statements := by
  show RunWire.linkedStatements MemoryRun.wireClaimDigest (C.coord.wireStart C.seed wire.a.initial)
      (C.utxo.wireStart C.seed wire.b.initial)
      (C.interleaving.wireStart C.seed ctx.interleaving.initial) wire.x wire.y wire.z
      env.midpoint0 env.midpoint1 =
    RunWire.linkedStatements ctx.claimDigest wire.a wire.b ctx.interleaving wire.x wire.y wire.z
      env.midpoint0 env.midpoint1
  rw [← registered.coord, ← registered.utxo, ← registered.interleaving, registered.claimDigest]

variable (codec ctx)

/-- Accepted bytes of the linked create and the registration of their trusted inputs. -/
structure WireFrame where
  bytes : PieceWire.Bytes
  verified : RunWire.VerifiedBytes codec ctx bytes
  registration : C.WireRegistration verified.checked

/-- The statements the bytes' joint argument verifies at. -/
def wireStatements (frame : C.WireFrame codec ctx) : Fin 8 → PieceWire.Statement Digest Q :=
  frame.verified.checked.statements

/-- Every run's outcome for the bytes' registered claims. -/
def wireGood (frame : C.WireFrame codec ctx)
    (ws : (c : Fin 8) → (C.linkedFrame.lane c).types.Witness) : Prop :=
  C.LinkedGood (C.linkedOfWire frame.verified.checked frame.registration) ws

/-- Witnesses valid at an outcome whose statements are the bytes' give every run's outcome. -/
theorem wirePieces (frame : C.WireFrame codec ctx)
    (out : Profile.Outcome (ℓ₀ := 6) C.linkedFrame.lane)
    (same : C.linkedFrame.publicStatements out = C.wireStatements codec ctx frame)
    (ws : (c : Fin 8) → (C.linkedFrame.lane c).types.Witness)
    (valid : ∀ c, evidenceValid (C.linkedFrame.lane c).scheme (out.1 c).z0 (out.1 c).zn
      (.inl (ws c))) :
    C.wireGood codec ctx frame ws :=
  C.linkedPieces _ out
    (same.trans (C.linkedOfWire_statements frame.verified.checked frame.registration).symm) ws valid

end Wire

end Create

end ProtogaLattice.Exec.IVC.WholeRunCreate
