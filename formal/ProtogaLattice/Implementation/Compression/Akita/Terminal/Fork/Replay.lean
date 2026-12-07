import ProtogaLattice.Implementation.Compression.Akita.Terminal.Openings.Check

/-! # Akita level-seven EOR replay and registered grinding suffix

Akita d50f700, `fold/terminal.rs`, `stages/opening_claims/extension_claim.rs`,
`transcript_grinding/plan.rs::append_terminal`, and `replay.rs::finish`.
This starts at a caller-supplied predecessor cursor and unused native grinding runs.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalReplay

open CompressedArgument CompressedPrefix AkitaTerminalCheck
attribute [local instance] Circuit.fact_nonSquare_v1

structure Entrance where
  predecessor : Predecessor
  opening : E
  cursor : AkitaOrdinaryChild.Cursor
  remaining : Bytes
  invalid : Bool

structure Extension where
  rho : List E
  recv : AkitaOrdinaryChild.Cursor
  scale : E
  out : E
  suffix : Bytes

def readExtension (entry : Entrance) : Option Extension := do
  let x :: tail := entry.predecessor.openingPoint | none
  guard (entry.cursor.state.size = 25 ∧ entry.cursor.lane ≤ 17 ∧
    tail.length = openingArity-1)
  let (partials,raw) ← readFixed (element.vector 2) entry.remaining
  let a := partials 0
  let b := partials 1
  guard (AkitaRecursiveExtension.interp x a b = entry.opening)
  let (nonce,rest) ← AkitaFoldResponseNonce.read 256 raw
  let absorbed := (((entry.cursor.element entry.opening).element a).element b).word nonce.val.toUInt64
  let work := Keccak.keccakF absorbed.state
  guard (AkitaRingSwitch.workPasses 1 work)
  let eta ← AkitaSuccessor.alphaAt work
  let input := AkitaRecursiveExtension.mixed eta a b
  let trace ← AkitaSumcheckWire.readRounds AkitaStageThree.wire tail.length true
    (AkitaSumcheckWire.absorbElement work 0 input) rest
  let (out,suffix) ← readFixed element trace.remaining
  guard (out = AkitaStageThree.finish (trace.rounds.map fun r => (r.body,r.challenge)) input)
  let rho := trace.rounds.map (·.challenge)
  let recv : AkitaOrdinaryChild.Cursor := ⟨AkitaSumcheckWire.absorbElement trace.state 0 out,2⟩
  return ⟨rho,recv,AkitaRecursiveExtension.factor tail eta rho,out,suffix⟩

def Extension.prepared (ext : Extension) : Option Prepared :=
  let protocol := ext.rho.take 5 ++ [0] ++ ext.rho.drop 5
  prepare ext.rho ext.scale ext.out (protocol.foldl AkitaOrdinaryChild.Cursor.element ext.recv) ext.suffix

def eor (entry : Entrance) : Option Prepared := (readExtension entry).bind Extension.prepared

inductive Run where
  | extensionPoint (level bits nonceBits : Nat)
  | sumcheck (level stage round degree bits nonceBits : Nat)
  | foldResponse (level nonceBits : Nat)
  | foldWork (level bits nonceBits : Nat)
  | foldGroup (level group multiplicity : Nat)
  deriving DecidableEq

def terminalPlan (rounds : Nat) : List Run :=
  .extensionPoint 7 1 8 ::
    ((List.range rounds).map fun j => .sumcheck 7 0 j 2 2 9) ++
      [.foldResponse 7 12, .foldWork 7 3 10, .foldGroup 7 0 6]

/-- The native plan's final boundary, excluding whether the predecessor actually reached it. -/
def finish (entry : Entrance) (runs : List Run) (runOffset : Nat) : Bool :=
  !entry.invalid && runOffset == 0 &&
    runs == terminalPlan (openingArity-1)

/-- Check the Akita proof suffix at the level-seven boundary. The earlier stages must
supply the authenticated predecessor and cursor, the remaining grinding runs, and their offset. -/
def verify (entry : Entrance) (runs : List Run) (runOffset budget : Nat) :
    Option Response := do
  guard (finish entry runs runOffset)
  let pre := entry.predecessor
  guard (registered pre.row ∧ pre.witnessLength = witnessLength ∧
    pre.setupPrefixPresent = false ∧ pre.openingPoint.length = openingArity)
  let p ← eor entry
  let r ← readResponse pre.row p
  guard (r.remaining = [])
  let A ← loadMatrix budget
  let zs ← payload r.zPayload
  guard (equations pre p A r zs)
  return r

theorem verify_iff (entry : Entrance) (runs : List Run) (runOffset budget : Nat)
    (r : Response) : verify entry runs runOffset budget = some r ↔
    finish entry runs runOffset = true ∧
      ∃ p, eor entry = some p ∧ readResponse entry.predecessor.row p = some r ∧
        acceptsFrom entry.predecessor p budget r := by
  simp [verify, acceptsFrom, Option.bind_eq_some_iff, guard, and_assoc, and_left_comm]
  intro _ _ _ _
  constructor
  · rintro ⟨row,plan,p,eorReplay,A,zs,direct,read,matrix,decoded⟩
    exact ⟨plan,p,read,row,eorReplay,A,zs,decoded,matrix,direct⟩
  · rintro ⟨plan,p,read,row,eorReplay,A,zs,decoded,matrix,direct⟩
    exact ⟨row,plan,p,eorReplay,A,zs,direct,read,matrix,decoded⟩

theorem verified_terminal (entry : Entrance) (runs : List Run) (runOffset budget : Nat)
    (r : Response) (ok : verify entry runs runOffset budget = some r) :
    finish entry runs runOffset = true ∧ r.remaining = [] ∧
      ∃ p A zs, eor entry = some p ∧ readResponse entry.predecessor.row p = some r ∧
        loadMatrix budget = some A ∧ payload r.zPayload = some zs ∧
        normSq zs ≤ normLimit ∧
        digest (bytes (eLast p r (ringZ zs))) = r.eDigest ∧
        digest ((List.ofFn (tLast entry.predecessor A r (ringZ zs))).flatMap bytes) =
          entry.predecessor.tDigest ∧
        traceEval p r (ringZ zs) = p.target := by
  obtain ⟨plan,p,reduce,read,_,_,_,_,eof,A,zs,matrix,decoded,checks⟩ := (verify_iff ..).mp ok
  obtain ⟨_,_,_,ed,td,source⟩ := checks
  exact ⟨plan,eof,p,A,zs,reduce,read,matrix,decoded,(payload_iff ..).mp decoded |>.2.choose_spec.2.2.2,
    ed,td,source⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalReplay
