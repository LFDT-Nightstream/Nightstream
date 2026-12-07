import ProtogaLattice.Implementation.Compression.Akita.Recursive.Switch
import ProtogaLattice.Spec.Compression.Akita.StageOne.Protocol

/-! # Level-one digit-range replay at the six key30 registrations

Akita d50f700 `stages/stage1.rs::{verify_product_prefix,verify}` and
`akita-params/src/layout/digit_range.rs`. All first children use the infinity-norm
route. Basis 16 checks the product of two child claims before drawing their batching
challenge. Basis 8 has a single range leaf. Both paths end after the range image.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveStageOne

open CompressedArgument CompressedPrefix
attribute [local instance] Circuit.fact_nonSquare_v1

inductive Route where
  | basis8 | basis16
  deriving BEq, DecidableEq, Repr

def route : Nat × Nat → Option Route
  | (28,29) | (29,29) => some .basis8
  | (26,27) | (27,28) | (29,30) | (30,30) => some .basis16
  | _ => none

def Route.variables : Route → Nat
  | .basis8 => 25
  | .basis16 => 24

def Route.low : Route → Nat
  | .basis8 => 8
  | .basis16 => 7

def Route.equality (r : Route) (tau : List E) := tau.drop (tau.length-r.low) ++ tau.take (tau.length-r.low)

theorem Route.equality_length (r : Route) (tau : List E) : (r.equality tau).length = tau.length := by
  simp [Route.equality]

abbrev productFormat : AkitaSumcheckWire.Format := ⟨2,512,2,true,by decide,by decide⟩
abbrev leafFormat : AkitaSumcheckWire.Format := ⟨4,1024,3,false,by decide,by decide⟩

def steps {f : AkitaSumcheckWire.Format} (eq : List E) (t : AkitaSumcheckWire.Trace f) :
    List (AkitaFactored.Step E f.width) :=
  eq.zipWith (fun tau r => (tau,r.body,r.challenge)) t.rounds

structure Product where
  trace : AkitaSumcheckWire.Trace productFormat
  children : Fin 2 → E
  nonce : Fin 256
  gamma : E
  state : Array UInt64
  remaining : Bytes

def gammaState (state : Array UInt64) (children : Fin 2 → E) (n : Fin 256) :=
  let pair := AkitaSumcheckWire.absorbElement (AkitaSumcheckWire.absorbElement state 0 (children 0)) 2 (children 1)
  Keccak.keccakF (pair.set! 4 n.val.toUInt64)

def readProduct (eq : List E) (s : Array UInt64) (raw : Bytes) : Option Product := do
  let t ← AkitaSumcheckWire.readRounds productFormat eq.length true s raw
  let (v,rest) ← readFixed (element.vector 2) t.remaining
  guard (AkitaFactored.finish (steps eq t) 0 = v 0 * v 1)
  let (n,tail) ← AkitaFoldResponseNonce.read 256 rest
  let g := gammaState t.state v n
  guard (AkitaRingSwitch.workPasses 1 g)
  let gamma ← AkitaSuccessor.alphaAt g
  return ⟨t,v,n,gamma,g,tail⟩

attribute [local irreducible] AkitaSumcheckWire.readRounds readFixed AkitaFoldResponseNonce.read
  AkitaRingSwitch.workPasses AkitaSuccessor.alphaAt gammaState AkitaFactored.finish

theorem readProduct_iff (eq : List E) (s : Array UInt64) (raw : Bytes) (p : Product) :
    readProduct eq s raw = some p ↔
      AkitaSumcheckWire.readRounds productFormat eq.length true s raw = some p.trace ∧
      p.trace.remaining = (element.vector 2).encode p.children ++ (AkitaFoldResponseNonce.leb 3 p.nonce.val ++ p.remaining) ∧
      AkitaFactored.finish (steps eq p.trace) 0 = p.children 0 * p.children 1 ∧
      gammaState p.trace.state p.children p.nonce = p.state ∧ AkitaRingSwitch.workPasses 1 p.state = true ∧
      AkitaSuccessor.alphaAt p.state = some p.gamma := by
  rcases p with ⟨t,v,n,gamma,state,tail⟩
  dsimp only
  constructor
  · intro ok
    obtain ⟨_,rounds,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨_,_⟩,children,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,product,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨_,_⟩,nonce,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,work,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,draw,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases ok
    refine ⟨rounds,((readFixed_iff ..).mp children).trans (congrArg (_ ++ ·)
      ((AkitaFoldResponseNonce.read_iff 256 (by decide) ..).mp nonce)),?_,rfl,?_,draw⟩
    · by_contra bad; simp [guard,bad] at product
    · by_contra bad; simp [guard,bad] at work
  · rintro ⟨rounds,bytes,product,rfl,work,draw⟩
    have children := (readFixed_iff (element.vector 2) t.remaining _ v).mpr bytes
    have nonce := (AkitaFoldResponseNonce.read_iff 256 (by decide) (AkitaFoldResponseNonce.leb 3 n.val ++ tail) tail n).mpr rfl
    simp only [readProduct,rounds,children,nonce,guard,ite_eq_left product,work,ite_true,
      pure,Option.bind_eq_bind,Option.bind_some,draw]

inductive LeafStart where
  | direct (equality : List E) (state : Array UInt64) (remaining : Bytes)
  | batched (product : Product)

def LeafStart.equality : LeafStart → List E
  | .direct e _ _ => e
  | .batched p => p.trace.rounds.map (·.challenge)

def LeafStart.claim : LeafStart → E
  | .direct .. => 0
  | .batched p => p.children 0 + p.gamma * p.children 1

def LeafStart.state : LeafStart → Array UInt64
  | .direct _ s _ => s
  | .batched p => p.state

def LeafStart.remaining : LeafStart → Bytes
  | .direct _ _ raw => raw
  | .batched p => p.remaining

def upperLeaf (y : E) : E := (y-20)*(y-30)*(y-42)*(y-56)

def LeafStart.terminal (start : LeafStart) (y : E) : E :=
  match start with
  | .direct .. => AkitaDigitRange.leaf y
  | .batched p => AkitaDigitRange.leaf y + p.gamma * upperLeaf y

def prepare (r : Route) (tau : List E) (state : Array UInt64) (raw : Bytes) : Option LeafStart := do
  guard (tau.length = r.variables)
  let e := r.equality tau
  match r with
  | .basis8 => return .direct e state raw
  | .basis16 => return .batched (← readProduct e state raw)

structure Checkpoint where
  start : LeafStart
  trace : AkitaSumcheckWire.Trace leafFormat
  rangeImage : E
  state : Array UInt64
  remaining : Bytes

def Checkpoint.point (c : Checkpoint) := c.trace.rounds.map (·.challenge)

def readLeaf (v : LeafStart) : Option Checkpoint := do
  let state := AkitaSumcheckWire.absorbElement v.state 0 v.claim
  let trace ← AkitaSumcheckWire.readRounds leafFormat v.equality.length true state v.remaining
  let (image,tail) ← readFixed element trace.remaining
  guard (AkitaFactored.finish (steps v.equality trace) v.claim = v.terminal image)
  return ⟨v,trace,image,AkitaSumcheckWire.absorbElement trace.state 0 image,tail⟩

theorem readLeaf_iff (v : LeafStart) (c : Checkpoint) : readLeaf v = some c ↔
    v = c.start ∧ AkitaSumcheckWire.readRounds leafFormat v.equality.length true
      (AkitaSumcheckWire.absorbElement v.state 0 v.claim) v.remaining = some c.trace ∧
    c.trace.remaining = element.encode c.rangeImage ++ c.remaining ∧
    AkitaFactored.finish (steps v.equality c.trace) v.claim = v.terminal c.rangeImage ∧
    AkitaSumcheckWire.absorbElement c.trace.state 0 c.rangeImage = c.state := by
  rcases c with ⟨start,t,image,state,tail⟩
  dsimp only
  constructor
  · intro ok
    obtain ⟨_,rounds,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨_,_⟩,received,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,passed,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases ok
    refine ⟨rfl,rounds,(readFixed_iff ..).mp received,?_,rfl⟩
    by_contra bad; simp [guard,bad] at passed
  · rintro ⟨rfl,rounds,bytes,passed,rfl⟩
    have received := (readFixed_iff element t.remaining tail image).mpr bytes
    simp [readLeaf,rounds,received,passed]

def read (row : Nat × Nat) (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) :
    Option Checkpoint := do
  let r ← route row
  let v ← prepare r sw.2.tau0.point sw.2.tau1.continuation.state sw.2.tau1.remaining
  readLeaf v

theorem verified (row : Nat × Nat) (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g)
    (c : Checkpoint) (ok : read row sw = some c) :
    ∃ r, route row = some r ∧ prepare r sw.2.tau0.point sw.2.tau1.continuation.state sw.2.tau1.remaining = some c.start ∧
      c.trace.rounds.length = c.start.equality.length ∧
      AkitaSumcheckWire.Replayed leafFormat true (AkitaSumcheckWire.absorbElement c.start.state 0 c.start.claim)
        c.start.remaining c.trace.rounds c.trace.state c.trace.remaining ∧
      c.trace.remaining = element.encode c.rangeImage ++ c.remaining ∧
      AkitaFactored.finish (steps c.start.equality c.trace) c.start.claim = c.start.terminal c.rangeImage ∧
      AkitaSumcheckWire.absorbElement c.trace.state 0 c.rangeImage = c.state := by
  obtain ⟨r,reg,h⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨v,hv,last⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨rfl,rounds,tail,check,state⟩ := (readLeaf_iff ..).mp last
  obtain ⟨len,chain⟩ := (AkitaSumcheckWire.readRounds_iff ..).mp rounds
  exact ⟨r,reg,hv,len,chain,tail,check,state⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveStageOne
