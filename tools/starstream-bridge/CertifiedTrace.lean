import Bridge
import Boundaries
import RegisteredBinding

open ProtogaLattice.Exec ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.MemoryTrace StarstreamCircuit TraceRefinement IoRows
open CreateHistory.JointCircuit CreateHistory.JointCircuit.Lowering

namespace JointBridge

open private Batch Batch.rows Batch.z Batch.first Batch.last from Batch
open private createStatement createRoots createOutput createMethods createDigest from Fixture
open private createPlan createIO from Preload
open private validateTemplate checkedPrefix bound_of_satisfaction from RegisteredBinding
open private physicalView startsAt registeredStep from Registered
open private eventCompress from EventCompression
open private createTraceAccepted from Bridge
open CreateHistory.JointCircuit.Lowering.Starstream
open private Plan fragment portsOf satisfyingView from scripts.Create.Starstream
open private batchOfView from Mapped
open private geometry_bounds from scripts.Create.JointRefinement
open private ordered_extract ordered_bridge from scripts.Create.JointOrderedBridge
open private Terminal Terminal.ram checkBoundary BoundaryBreak authenticatedBoundaries terminalMatches from Boundaries
open ProtogaLattice.Exec.Memory.Joint.Endpoints

variable {l : Layout} {n : Nat} (p : Plan l n)
  {data : Vector Nat l.rom} {r : Registration} {ρ : Nat → Nat} {indices : Array Nat}
  {slots : List (List Nat)} {rom : Memory.Joint.Rom l.geometry} {t : Terminal l}

private def CreateTrace (z : Memory.Env) (ρ : Nat → Nat) : Prop :=
  ∃ b : Batch, Batch.z b = (physicalView p z).env ∘ ρ ∧
    (Batch.rows b).head?.map circuit.stateIn = some (initialCarried createMethods.length) ∧
    (Batch.rows b).getLast?.map circuit.stateOut = some (List.ofFn (physicalView p z).appOut) ∧
    (IoHashBreak eventCompress (Batch.rows b) createStatement createRoots ∨
      RootsMatch eventCompress (Batch.rows b) createRoots ∧
      ∃ events, List.Forall₂ MatchesEvent (eventRows (Batch.rows b)) events ∧
        _root_.Starstream.verify_trace (toSpecStatement createStatement) events = true ∧
        ∀ c, _root_.Starstream.owned_events (initialTransaction [] []) events c =
          some ((coroutineEvents (Batch.rows b) c).map (·.toEvent)))

private theorem traceOfExecution
    (reg : registerOrdered l (fragment p) data = .ok r) (routing : Native.checkRouting l = true)
    (z : Memory.Env) (one : z 0 = 1) (sat : Satisfies z r)
    (check : validateTemplate p ρ slots indices = true)
    {final : Machine}
    (exec : accessAll createPlan.toGeometry (initialMachine createPlan)
      ((portsOf l z).filterMap id) = some final)
    (input : List.ofFn (physicalView p z).appIn = initialCarried createMethods.length)
    (output : ioDigest (List.ofFn (physicalView p z).appOut) = createDigest) :
    CreateTrace p z ρ := by
  have fits := (ordered_extract reg).2.2.1
  have relation := (ordered_bridge reg routing one).1 sat
  have logical := satisfyingView p (geometry_bounds l fits) relation.2.2.1 relation.1
  obtain ⟨b, first, last, projected⟩ :=
    batchOfView (physicalView p z) (checkedPrefix p ρ slots indices check) logical
  have bound := bound_of_satisfaction p ρ slots indices check reg routing z one sat
  rw [← projected] at bound
  obtain ⟨⟨_, order, _⟩, range, linked⟩ := bound
  have entry := first.trans input
  exact ⟨b, projected, (Batch.first b).trans (congrArg some entry),
    (Batch.last b).trans (congrArg some last), createTraceAccepted b slots _ final entry
      ((congrArg ioDigest last).trans output) order range linked exec⟩

private theorem traceOfSatisfyingAssignment
    (reg : registerOrdered l (fragment p) data = .ok r) (routing : Native.checkRouting l = true)
    (z : Memory.Env) (one : z 0 = 1) (sat : Satisfies z r)
    (check : validateTemplate p ρ slots indices = true)
    (start : startsAt l data z createPlan)
    (input : List.ofFn (physicalView p z).appIn = initialCarried createMethods.length)
    (output : ioDigest (List.ofFn (physicalView p z).appOut) = createDigest) :
    CreateTrace p z ρ := by
  obtain ⟨_, _, _, ⟨_, loaded⟩, _⟩ := ordered_extract reg
  obtain ⟨_, exec, _⟩ := (registeredStep p loaded reg routing one sat).2 createPlan start
  exact traceOfExecution p reg routing z one sat check exec input output

private def ExecutedRam (l : Layout) (z : Memory.Env) (t : Terminal l) : Prop :=
  ∃ final, accessAll createPlan.toGeometry (initialMachine createPlan)
    ((portsOf l z).filterMap id) = some final ∧
    Memory.Joint.Committed.commitment l.geometry (Unified.image l.geometry final) = Terminal.ram t

private theorem traceOfAuthenticatedAssignment
    (reg : registerOrdered l (fragment p) data = .ok r) (routing : Native.checkRouting l = true)
    (z : Memory.Env) (one : z 0 = 1) (sat : Satisfies z r)
    (check : validateTemplate p ρ slots indices = true)
    (boundary : checkBoundary p rom data t (segment 4 1 z) (segment 4 5 z) = true) :
    BoundaryBreak p rom z t ∨
      terminalMatches p rom z t ∧ ExecutedRam l z t ∧ CreateTrace p z ρ := by
  obtain ⟨_, _, _, loaded, _⟩ := of_decide_eq_true boundary
  obtain ⟨ends, run⟩ := registeredStep p loaded reg routing one sat
  rcases authenticatedBoundaries p rom ends boundary with brk | ⟨start, input, terminal⟩
  · exact .inl brk
  obtain ⟨final, exec, after⟩ := run createPlan start
  have ram := (congrArg (Memory.Joint.Committed.commitment l.geometry) after).trans terminal.1
  exact .inr ⟨terminal, ⟨final, exec, ram⟩,
    traceOfExecution p reg routing z one sat check exec input terminal.2.2.2⟩

variable {prior inputs assignment : Array Nat} {registration trace : ByteArray}

private theorem certifiedCreateTrace
    (ok : Native.certify l (fragment p) data prior inputs registration trace = some (r, assignment))
    (check : validateTemplate p ρ slots indices = true)
    (boundary : let z := Native.environment assignment
      checkBoundary p rom data t (segment 4 1 z) (segment 4 5 z) = true) :
    let z := Native.environment assignment
    BoundaryBreak p rom z t ∨
      terminalMatches p rom z t ∧ ExecutedRam l z t ∧ CreateTrace p z ρ := by
  obtain ⟨⟨routing, _, reg, _⟩, one, sat⟩ := (Native.certify_iff ..).mp ok
  exact traceOfAuthenticatedAssignment p reg routing _ one sat check boundary

private theorem certifiedTraceFromImages
    (ok : Native.certify l (fragment p) data prior inputs registration trace = some (r, assignment))
    (check : validateTemplate p ρ slots indices = true)
    (start : startsAt l data (Native.environment assignment) createPlan)
    (input : List.ofFn (physicalView p (Native.environment assignment)).appIn =
      initialCarried createMethods.length)
    (output : List.ofFn (physicalView p (Native.environment assignment)).appOut = createOutput) :
    ∃ b : Batch, Batch.z b = (physicalView p (Native.environment assignment)).env ∘ ρ ∧
      (IoHashBreak eventCompress (Batch.rows b) createStatement createRoots ∨
        ∃ events, List.Forall₂ MatchesEvent (eventRows (Batch.rows b)) events ∧
          _root_.Starstream.verify_trace (toSpecStatement createStatement) events = true ∧
          ∀ c, _root_.Starstream.owned_events (initialTransaction [] []) events c =
            some ((coroutineEvents (Batch.rows b) c).map (·.toEvent))) := by
  obtain ⟨⟨routing, _, reg, _⟩, one, sat⟩ := (Native.certify_iff ..).mp ok
  obtain ⟨b, projected, _, _, result⟩ := traceOfSatisfyingAssignment p reg routing _ one sat
    check start input ((congrArg ioDigest output).trans createIO)
  exact ⟨b, projected, result.imp_right And.right⟩

#print axioms traceOfExecution
#print axioms traceOfSatisfyingAssignment
#print axioms traceOfAuthenticatedAssignment
#print axioms certifiedCreateTrace
#print axioms certifiedTraceFromImages

end JointBridge
