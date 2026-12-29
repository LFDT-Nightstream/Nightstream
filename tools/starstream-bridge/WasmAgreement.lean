import WasmEndpoints
import CertifiedTrace

open ProtogaLattice.Exec StarstreamCircuit TraceRefinement IoRows
open CreateHistory.JointCircuit Lowering Lowering.Starstream
open ProtogaLattice.Exec.Memory.Joint.Endpoints

namespace JointBridge.Wasm

open private Lane Lane.layout Lane.plan Lane.rom Lane.capture Lane.z project checkSource checkBoot
  Projection Projection.link Projection.terminal from WasmProjection
open private Valid Executed execution certifiedLane from WasmExecution
open private events stream canonicalFrame checkEnds checkChain checkEvents rawFold guestFold terminal carried
  Cursor.chain from WasmEvents
open private Template Public OpeningBreak derivedChain from WasmEndpoints
open private createStatement createRoots createMethods coordinatorLink utxoLink
  coordinatorEnds utxoEnds from Fixture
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

private def endpoints : Role → List Nat × List Nat
  | .coordinator => coordinatorEnds
  | .utxo => utxoEnds

private theorem fixedEnds (role : Role) :
    checkEnds (endpoints role).1 (endpoints role).2 (root role) = true := by
  cases role <;> decide +kernel

private def checkGuest (role : Role) (v : Projection) : Bool :=
  decide (Projection.link v = (List.ofFn (expectedLink role)).map Fin.val) && checkEvents v (root role)

private def Checked (role : Role) (g : Lane) : Prop :=
  (Lane.capture g).name = name role ∧ Valid g ∧ Template g ∧
    Public g (endpoints role) (expectedLink role)

private def guest (g : Lane) := events (project g)

private def Replayed (role : Role) (g : Lane) : Prop :=
  let output := Projection.terminal (project g)
  (Lane.capture g).name = name role ∧ Executed g ∧
    segment 4 5 (Lane.z g) = expectedLink role ∧ checkChain (project g) (root role) = true ∧
    terminal output = true ∧ Cursor.chain (carried output) = root role ∧
    root role = foldBlocks eventCompress zeroDigest (stream (project g))

private theorem verifiedGuest {role : Role} {g : Lane} (check : Checked role g) :
    OpeningBreak g (endpoints role) (expectedLink role) ∨ Replayed role g := by
  obtain ⟨id, valid, static, approval⟩ := check
  rcases derivedChain valid static approval (fixedEnds role) with brk | rows
  · exact .inl brk
  exact .inr ⟨id, execution valid, approval.1, rows, rawFold _ _ rows⟩

private def GuestBreak (b : Batch) (role : Role) (g : Lane) : Prop :=
  FoldBreak eventCompress (coroutineBlocks (Batch.rows b) (owner role)) (stream (project g))

private def Verified (role : Role) (g : Lane) :=
  checkGuest role (project g) = true ∧ guestEventBlocks (guest g) = stream (project g) ∧
    root role = guestCommitment eventCompress (guest g)

private theorem agreement {b : Batch} {role : Role} {g : Lane}
    (roots : RootsMatch eventCompress (Batch.rows b) createRoots) (run : Replayed role g) :
    GuestBreak b role g ∨
      Verified role g ∧ coroutineEvents (Batch.rows b) (owner role) = guest g := by
  have same : root role = coroutineCommitment eventCompress (Batch.rows b) (owner role) := by
    cases role with
    | coordinator => exact roots.coordinators 0 (by decide)
    | utxo => exact roots.utxos 0 (by decide)
  obtain ⟨_, _, link, checked, _, _, fold⟩ := run
  rcases foldBlocks_eq_or_break (compress := eventCompress)
      (xs := coroutineBlocks (Batch.rows b) (owner role)) (ys := stream (project g))
      (same.symm.trans fold) with equal | brk
  case inr => exact .inl brk
  have decoded : guest g = coroutineEvents (Batch.rows b) (owner role) := by
    change decodeGuestEvents (stream (project g)) = _
    rw [← equal]
    exact decodeGuestEvents_flatMap _
  have full : guestEventBlocks (guest g) = stream (project g) := by rw [decoded]; exact equal
  have canonical : canonicalFrame (stream (project g)) = true := by
    apply decide_eq_true
    exact congrArg (List.map List.ofFn) full
  have replay : checkEvents (project g) (root role) = true :=
    Bool.and_eq_true_iff.mpr ⟨checked, canonical⟩
  have publicLink : Projection.link (project g) = (List.ofFn (expectedLink role)).map Fin.val :=
    congrArg (fun r => (List.ofFn r).map Fin.val) link
  exact .inr ⟨⟨Bool.and_eq_true_iff.mpr ⟨decide_eq_true publicLink, replay⟩,
    (guestFold _ _ replay).2.2⟩, decoded.symm⟩

private def Agrees (b : Batch) (trace : List _root_.Starstream.Event) (role : Role) (g : Lane) :=
  Verified role g ∧ coroutineEvents (Batch.rows b) (owner role) = guest g ∧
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
  OpeningBreak coord coordinatorEnds coordinatorLink ∨ OpeningBreak utxo utxoEnds utxoLink ∨
    Replayed .coordinator coord ∧ Replayed .utxo utxo ∧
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
  rcases verifiedGuest coordinator with fail | c
  · exact .inl fail
  rcases verifiedGuest resource with fail | u
  · exact .inr (.inl fail)
  refine .inr (.inr ⟨c, u, ?_⟩)
  rcases traceOfAuthenticatedAssignment p reg routing z one sat check boundary with
    brk | ⟨ends, ram, b, mapped, first, last, result⟩
  · exact .inl brk
  refine .inr ⟨ends, ram, b, mapped, first, last, ?_⟩
  rcases result with brk | ⟨roots, trace, matched, accepted, owned⟩
  · exact .inl brk
  refine .inr ⟨roots, trace, matched, accepted, owned, ?_⟩
  rcases agreement roots c with brk | ⟨vc, ec⟩
  · exact .inl brk
  rcases agreement roots u with brk | ⟨vu, eu⟩
  · exact .inr (.inl brk)
  exact .inr (.inr ⟨⟨vc, ec, by rw [owned, ec]⟩, ⟨vu, eu, by rw [owned, eu]⟩⟩)

private def Certified (role : Role) (g : Lane) : Prop :=
  (Lane.capture g).name = name role ∧ checkSource g = true ∧ checkBoot g = true ∧
    Template g ∧ Public g (endpoints role) (expectedLink role) ∧
    ∃ prior inputs data trace r assignment,
      Native.certify (Lane.layout g) (fragment (Lane.plan g)) (Lane.rom g)
        prior inputs data trace = some (r, assignment) ∧ Lane.z g = Native.environment assignment

private theorem checkedOfCertificate {role : Role} {g : Lane} (cert : Certified role g) :
    Checked role g := by
  obtain ⟨id, source, start, static, approval, _, _, _, _, _, _, ok, same⟩ := cert
  exact ⟨id, certifiedLane ok same source start, static, approval⟩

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

#print axioms fixedEnds
#print axioms checkedOfCertificate
#print axioms certifiedCreateWithWasm
#print axioms verifiedGuest
#print axioms agreement
#print axioms createWithWasm

end JointBridge.Wasm
