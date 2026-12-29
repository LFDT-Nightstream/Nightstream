import WasmExecution
import WasmEvents
import CertifiedTrace

open ProtogaLattice.Exec StarstreamCircuit TraceRefinement IoRows
open CreateHistory.JointCircuit Lowering Lowering.Starstream
open ProtogaLattice.Exec.Memory.Joint.Endpoints

namespace JointBridge.Wasm

open private Lane Lane.layout Lane.plan Lane.rom Lane.capture Lane.z project checkSource checkBoot
  Projection Projection.link Projection.terminal Projection.steps from WasmProjection
open private Valid Executed execution certifiedLane from WasmExecution
open private events blocks checkEvents guestFold terminal carried Cursor.chain from WasmEvents
open private createStatement createRoots createMethods coordinatorLink utxoLink from Fixture
open private eventCompress from EventCompression
open private Batch Batch.z Batch.rows from Batch
open private Plan fragment from scripts.Create.Starstream
open private physicalView from Registered
open private validateTemplate from RegisteredBinding
open private Terminal checkBoundary BoundaryBreak terminalMatches from Boundaries
open private traceOfAuthenticatedAssignment ExecutedRam from CertifiedTrace

private inductive Role where
  | coordinator
  | utxo

private def owner : Role → _root_.Starstream.CoroutineId
  | .coordinator => .Coord 1
  | .utxo => .Utxo 0

private def name : Role → String
  | .coordinator => "Coord(1)"
  | .utxo => "Utxo(0)"

private def root : Role → Digest
  | .coordinator => createRoots.coordinators[0]'(by decide)
  | .utxo => createRoots.utxos[0]'(by decide)

private def expectedLink : Role → Digest
  | .coordinator => coordinatorLink
  | .utxo => utxoLink

private def checkGuest (role : Role) (v : Projection) : Bool :=
  decide (Projection.link v = (List.ofFn (expectedLink role)).map Fin.val) && checkEvents v (root role)

private def Checked (role : Role) (g : Lane) : Prop :=
  (Lane.capture g).name = name role ∧ Valid g ∧ checkGuest role (project g) = true

private def guest (g : Lane) := events (project g)

private def Verified (role : Role) (g : Lane) : Prop :=
  let output := Projection.terminal (project g)
  (Lane.capture g).name = name role ∧ Executed g ∧
    segment 4 5 (Lane.z g) = expectedLink role ∧ terminal output = true ∧
    Cursor.chain (carried output) = root role ∧
    guestEventBlocks (guest g) = (Projection.steps (project g)).flatMap blocks ∧
    root role = guestCommitment eventCompress (guest g)

private theorem verifiedGuest {role : Role} {g : Lane} (check : Checked role g) :
    Verified role g := by
  obtain ⟨id, valid, ok⟩ := check
  obtain ⟨link, rows⟩ := Bool.and_eq_true_iff.mp ok
  have same := List.map_injective_iff.mpr Fin.val_injective (of_decide_eq_true link)
  exact ⟨id, execution valid, List.ofFn_injective same, guestFold _ _ rows⟩

private def GuestBreak (b : Batch) (role : Role) (g : Lane) : Prop :=
  FoldBreak eventCompress (coroutineBlocks (Batch.rows b) (owner role)) (guestEventBlocks (guest g))

private theorem agreement {b : Batch} {role : Role} {g : Lane}
    (roots : RootsMatch eventCompress (Batch.rows b) createRoots) (verified : Verified role g) :
    GuestBreak b role g ∨ coroutineEvents (Batch.rows b) (owner role) = guest g := by
  have same : root role = coroutineCommitment eventCompress (Batch.rows b) (owner role) := by
    cases role with
    | coordinator => exact roots.coordinators 0 (by decide)
    | utxo => exact roots.utxos 0 (by decide)
  obtain ⟨_, _, _, _, _, _, commitment⟩ := verified
  exact coroutineTraceAgreement (same.symm.trans commitment)

private def Agrees (b : Batch) (trace : List _root_.Starstream.Event) (role : Role) (g : Lane) :=
  coroutineEvents (Batch.rows b) (owner role) = guest g ∧
    _root_.Starstream.owned_events (initialTransaction [] []) trace (owner role) =
      some ((guest g).map (·.toEvent))

private def JointTrace {l : Layout} {n : Nat} (p : Plan l n) (z : Memory.Env) (ρ : Nat → Nat)
    (coord utxo : Lane) : Prop :=
  ∃ b : Batch, Batch.z b = (physicalView p z).env ∘ ρ ∧
    (Batch.rows b).head?.map circuit.stateIn = some (initialCarried createMethods.length) ∧
    (Batch.rows b).getLast?.map circuit.stateOut = some (List.ofFn (physicalView p z).appOut) ∧
    (IoHashBreak eventCompress (Batch.rows b) createStatement createRoots ∨
      RootsMatch eventCompress (Batch.rows b) createRoots ∧
      ∃ trace, List.Forall₂ MatchesEvent (eventRows (Batch.rows b)) trace ∧
        _root_.Starstream.verify_trace (toSpecStatement createStatement) trace = true ∧
        (∀ c, _root_.Starstream.owned_events (initialTransaction [] []) trace c =
          some ((coroutineEvents (Batch.rows b) c).map (·.toEvent))) ∧
        (GuestBreak b .coordinator coord ∨ GuestBreak b .utxo utxo ∨
          Agrees b trace .coordinator coord ∧ Agrees b trace .utxo utxo))

private def Result {l : Layout} {n : Nat} (p : Plan l n) (z : Memory.Env)
    (ρ : Nat → Nat) (rom : Memory.Joint.Rom l.geometry) (t : Terminal l) (coord utxo : Lane) :=
  Verified .coordinator coord ∧ Verified .utxo utxo ∧
    (BoundaryBreak p rom z t ∨ terminalMatches p rom z t ∧ ExecutedRam l z t ∧
      JointTrace p z ρ coord utxo)

variable {l : Layout} {n : Nat} (p : Plan l n)
    {data : Vector Nat l.rom} {r : Registration} {ρ : Nat → Nat} {indices : Array Nat}
    {slots : List (List Nat)} {rom : Memory.Joint.Rom l.geometry} {t : Terminal l}
    {coord utxo : Lane}

private theorem createWithWasm
    (reg : registerOrdered l (fragment p) data = .ok r) (routing : Native.checkRouting l = true)
    (z : Memory.Env) (one : z 0 = 1) (sat : Satisfies z r)
    (check : validateTemplate p ρ slots indices = true)
    (boundary : checkBoundary p rom data t (segment 4 1 z) (segment 4 5 z) = true)
    (coordinator : Checked .coordinator coord) (resource : Checked .utxo utxo) :
    Result p z ρ rom t coord utxo := by
  have c := verifiedGuest coordinator
  have u := verifiedGuest resource
  refine ⟨c, u, ?_⟩
  rcases traceOfAuthenticatedAssignment p reg routing z one sat check boundary with
    brk | ⟨ends, ram, b, mapped, first, last, result⟩
  · exact .inl brk
  refine .inr ⟨ends, ram, b, mapped, first, last, ?_⟩
  rcases result with brk | ⟨roots, trace, matched, accepted, owned⟩
  · exact .inl brk
  refine .inr ⟨roots, trace, matched, accepted, owned, ?_⟩
  rcases agreement roots c with brk | ec
  · exact .inl brk
  rcases agreement roots u with brk | eu
  · exact .inr (.inl brk)
  exact .inr (.inr ⟨⟨ec, by rw [owned, ec]⟩, ⟨eu, by rw [owned, eu]⟩⟩)

private def Certified (role : Role) (g : Lane) : Prop :=
  (Lane.capture g).name = name role ∧ checkSource g = true ∧ checkBoot g = true ∧
    checkGuest role (project g) = true ∧
    ∃ prior inputs data trace r assignment,
      Native.certify (Lane.layout g) (fragment (Lane.plan g)) (Lane.rom g)
        prior inputs data trace = some (r, assignment) ∧ Lane.z g = Native.environment assignment

private theorem checkedOfCertificate {role : Role} {g : Lane} (cert : Certified role g) :
    Checked role g := by
  obtain ⟨id, source, start, guest, _, _, _, _, _, _, ok, same⟩ := cert
  exact ⟨id, certifiedLane ok same source start, guest⟩

private theorem certifiedCreateWithWasm {prior inputs assignment : Array Nat}
    {registration trace : ByteArray}
    (ok : Native.certify l (fragment p) data prior inputs registration trace = some (r, assignment))
    (check : validateTemplate p ρ slots indices = true)
    (boundary : let z := Native.environment assignment
      checkBoundary p rom data t (segment 4 1 z) (segment 4 5 z) = true)
    (coordinator : Certified .coordinator coord) (resource : Certified .utxo utxo) :
    Result p (Native.environment assignment) ρ rom t coord utxo := by
  obtain ⟨⟨routing, _, reg, _⟩, one, sat⟩ := (Native.certify_iff ..).mp ok
  exact createWithWasm p reg routing _ one sat check boundary (checkedOfCertificate coordinator)
    (checkedOfCertificate resource)

#print axioms checkedOfCertificate
#print axioms certifiedCreateWithWasm
#print axioms verifiedGuest
#print axioms agreement
#print axioms createWithWasm

end JointBridge.Wasm
