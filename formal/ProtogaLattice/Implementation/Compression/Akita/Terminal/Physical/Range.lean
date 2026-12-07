import ProtogaLattice.Implementation.Compression.Akita.Terminal.Handoff.Predecessor
import ProtogaLattice.Implementation.Compression.Akita.Recursive.Stages.StageOne

/-! # Direct physical-L2 range check at the last recursive fold

Akita d50f700, `stages/{physical_l2_norm,stage1}.rs` and `layout/digit_range.rs`.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPhysicalRange

open CompressedArgument CompressedPrefix AkitaRecursiveStageOne AkitaOrdinaryChild
attribute [local instance] Circuit.fact_nonSquare_v1

structure Draw where
  challenge : E
  state : Array UInt64
  remaining : Bytes

def draw (bits : ℕ) (cursor : Cursor) (raw : Bytes) : Option Draw := do
  let (n,tail) ← AkitaFoldResponseNonce.read (2^(bits+7)) raw
  let s := Keccak.keccakF (cursor.word n.val.toUInt64).state
  guard (AkitaRingSwitch.workPasses bits s)
  return ⟨← AkitaSuccessor.alphaAt s,s,tail⟩

abbrev quartic : AkitaSumcheckWire.Format := ⟨4,1024,3,false,by decide,by decide⟩
abbrev fused : AkitaSumcheckWire.Format := ⟨5,1024,3,false,by decide,by decide⟩

structure Leaf where
  point : List E
  input : E
  gamma : E
  state : Array UInt64
  remaining : Bytes

def readQuartic (p : Product) : Option Leaf := do
  let eq := p.trace.rounds.map (·.challenge)
  let claim := (LeafStart.batched p).claim
  let s := AkitaSumcheckWire.absorbElement p.state 0 claim
  let t ← AkitaSumcheckWire.readRounds quartic eq.length true s p.remaining
  let (children,raw) ← readFixed (element.vector 8) t.remaining
  let lo := children 0 * children 1 * children 2 * children 3
  let hi := children 4 * children 5 * children 6 * children 7
  guard (AkitaFactored.finish (steps eq t) claim = lo + p.gamma * hi)
  let batch ← draw 3 ((List.ofFn children).foldl Cursor.element ⟨t.state,0⟩) raw
  return ⟨t.rounds.map (·.challenge),AkitaFactored.horner (List.ofFn children) batch.challenge,
    batch.challenge,batch.state,batch.remaining⟩

def leafValueAt (quartets : Nat) (gamma image : E) : E :=
  AkitaFactored.horner ((List.range quartets).map fun j =>
    ((List.range 4).map fun k => image - ((4*j+k)*(4*j+k+1) : ℕ)).prod) gamma

abbrev leafValue := leafValueAt 8

def advance (claim : E) (r : AkitaSumcheckWire.Round fused) : E :=
  let b := r.body
  let linear := claim - b 0 - b 0 - b 1 - b 2 - b 3 - b 4
  AkitaFactored.horner [b 0,linear,b 1,b 2,b 3,b 4] r.challenge

structure RangeOutput where
  point : List E
  image : E
  physical : E
  virtualChallenge : E
  batch : AkitaStageTwoInput.WorkDraw

structure DirectRange where
  point : List E
  image : E
  virtual : E
  eta : Draw

def readDirectRange (quartets : Nat) (leaf : Leaf) (cap : ℕ) : Option DirectRange := do
  let (bytes,raw) ← readFixed (byteVector 16) leaf.remaining
  let norm := wordValue bytes.val
  guard (norm ≤ cap ∧ norm < Params.v1Modulus)
  let cursor : Cursor := ⟨leaf.state,0⟩
  let start := (cursor.word norm.toUInt64).word 0
  let merge ← draw 1 start raw
  let claim := leaf.input + merge.challenge * (norm : E)
  let t ← AkitaSumcheckWire.readRounds fused leaf.point.length true
    (AkitaSumcheckWire.absorbElement merge.state 0 claim) merge.remaining
  let (virtual,raw) ← readFixed element t.remaining
  let (image,raw) ← readFixed element raw
  let point := t.rounds.map (·.challenge)
  let output := t.rounds.foldl advance claim
  guard (output = Compression.Lib.eqEval leaf.point point * leafValueAt quartets leaf.gamma image +
    merge.challenge * (virtual*virtual))
  let finish : Cursor := ⟨t.state,0⟩
  let eta ← draw 1 ((finish.element virtual).element image) raw
  return ⟨point,image,virtual,eta⟩

def readDirect (leaf : Leaf) (cap : ℕ) : Option RangeOutput := do
  let r ← readDirectRange 8 leaf cap
  let batch ← AkitaStageTwoInput.draw .stageTwoBatch r.eta.state r.eta.remaining
  return ⟨r.point,r.image,r.virtual*r.eta.challenge,r.eta.challenge,batch⟩

theorem direct_range_checked (quartets : Nat) (leaf : Leaf) (cap : ℕ) (out : DirectRange)
    (accepted : readDirectRange quartets leaf cap = some out) :
    ∃ (bytes : List.Vector UInt8 16) (raw : Bytes) (merge eta : Draw)
      (t : AkitaSumcheckWire.Trace fused) (virtual : E) (tail : Bytes),
      let n := wordValue bytes.val
      leaf.remaining = bytes.val ++ raw ∧ n ≤ cap ∧ n < Params.v1Modulus ∧
      draw 1 (((Cursor.mk leaf.state 0).word n.toUInt64).word 0) raw = some merge ∧
      AkitaSumcheckWire.readRounds fused leaf.point.length true (AkitaSumcheckWire.absorbElement
        merge.state 0 (leaf.input + merge.challenge * (n : E))) merge.remaining = some t ∧
      out.point = t.rounds.map (·.challenge) ∧
      t.rounds.foldl advance (leaf.input + merge.challenge * (n : E)) =
        Compression.Lib.eqEval leaf.point out.point * leafValueAt quartets leaf.gamma out.image +
          merge.challenge * (virtual*virtual) ∧
      t.remaining = element.encode virtual ++ (element.encode out.image ++ tail) ∧
      draw 1 (((Cursor.mk t.state 0).element virtual).element out.image) tail = some eta ∧
      out.virtual = virtual ∧ out.eta = eta := by
  obtain ⟨⟨bytes,raw⟩,parsed,next⟩ := Option.bind_eq_some_iff.mp accepted
  obtain ⟨_,passed,next⟩ := Option.bind_eq_some_iff.mp next
  obtain ⟨merge,merged,next⟩ := Option.bind_eq_some_iff.mp next
  obtain ⟨t,rounds,next⟩ := Option.bind_eq_some_iff.mp next
  obtain ⟨⟨v,raw'⟩,hv,next⟩ := Option.bind_eq_some_iff.mp next
  obtain ⟨⟨image,tail⟩,hi,next⟩ := Option.bind_eq_some_iff.mp next
  obtain ⟨_,checked,next⟩ := Option.bind_eq_some_iff.mp next
  obtain ⟨eta,batched,done⟩ := Option.bind_eq_some_iff.mp next
  cases done
  have bounds : wordValue bytes.val ≤ cap ∧ wordValue bytes.val < Params.v1Modulus := by
    by_contra bad
    simp [guard,bad] at passed
  refine ⟨bytes,raw,merge,eta,t,v,tail,(readFixed_iff ..).mp parsed,bounds.1,bounds.2,merged,rounds,rfl,?_,?_,batched,rfl,rfl⟩
  · by_contra bad
    simp [guard,bad] at checked
  · exact ((readFixed_iff ..).mp hv).trans (by rw [(readFixed_iff ..).mp hi])

theorem checked_output (leaf : Leaf) (cap : ℕ) (out : RangeOutput)
    (accepted : readDirect leaf cap = some out) :
    ∃ (bytes : List.Vector UInt8 16) (raw : Bytes) (merge eta : Draw)
      (t : AkitaSumcheckWire.Trace fused) (virtual : E) (tail : Bytes),
      let n := wordValue bytes.val
      leaf.remaining = bytes.val ++ raw ∧ n ≤ cap ∧ n < Params.v1Modulus ∧
      draw 1 (((Cursor.mk leaf.state 0).word n.toUInt64).word 0) raw = some merge ∧
      AkitaSumcheckWire.readRounds fused leaf.point.length true (AkitaSumcheckWire.absorbElement
        merge.state 0 (leaf.input + merge.challenge * (n : E))) merge.remaining = some t ∧
      out.point = t.rounds.map (·.challenge) ∧
      t.rounds.foldl advance (leaf.input + merge.challenge * (n : E)) =
        Compression.Lib.eqEval leaf.point out.point * leafValue leaf.gamma out.image +
          merge.challenge * (virtual*virtual) ∧
      t.remaining = element.encode virtual ++ (element.encode out.image ++ tail) ∧
      draw 1 (((Cursor.mk t.state 0).element virtual).element out.image) tail = some eta ∧
      out.physical = virtual * eta.challenge ∧ out.virtualChallenge = eta.challenge ∧
      AkitaStageTwoInput.draw .stageTwoBatch eta.state eta.remaining = some out.batch := by
  obtain ⟨r,ranged,h⟩ := Option.bind_eq_some_iff.mp accepted
  obtain ⟨batch,drawn,h⟩ := Option.bind_eq_some_iff.mp h
  cases h
  obtain ⟨bs,raw,merge,eta,t,v,tail,hbs,hcap,hq,hm,ht,hp,ho,hi,he,hv,hη⟩ :=
    direct_range_checked 8 leaf cap r ranged
  exact ⟨bs,raw,merge,eta,t,v,tail,hbs,hcap,hq,hm,ht,hp,ho,hi,he,by rw [← hv,← hη],by rw [← hη],hη ▸ drawn⟩

def normCap : ℕ × ℕ → Option ℕ
  | (26,27) | (27,28) | (30,30) => some 3029804899
  | (28,29) | (29,29) | (29,30) => some 3050574770
  | _ => none

def equality (tau : List E) := tau.drop (tau.length-6) ++ tau.take (tau.length-6)

def read (row : ℕ × ℕ) (sw : AkitaTerminalWitness.Checkpoint) : Option RangeOutput := do
  let cap ← normCap row
  guard (sw.tau0.point.length = 17)
  let p ← readProduct (equality sw.tau0.point) sw.tau1.continuation.state sw.tau1.remaining
  let leaf ← readQuartic p
  readDirect leaf cap

theorem read_iff (row : ℕ × ℕ) (sw : AkitaTerminalWitness.Checkpoint) (out : RangeOutput) :
    read row sw = some out ↔ ∃ cap p leaf, normCap row = some cap ∧ sw.tau0.point.length = 17 ∧
      readProduct (equality sw.tau0.point) sw.tau1.continuation.state sw.tau1.remaining = some p ∧
      readQuartic p = some leaf ∧ readDirect leaf cap = some out := by
  constructor
  · intro h
    obtain ⟨cap,chosen,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_,width,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨p,product,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨leaf,quartic,done⟩ := Option.bind_eq_some_iff.mp h
    exact ⟨cap,p,leaf,chosen,by by_contra no; simp [guard,no] at width,product,quartic,done⟩
  · rintro ⟨cap,p,leaf,chosen,width,product,quartic,done⟩
    simp [read,chosen,width,product,quartic,done]

def RangeOutput.claim (out : RangeOutput) (relation opening : E) :=
  AkitaStageTwoRelation.input out.batch.challenge out.image relation opening + out.physical

/-- Check the raw direct-L2 path from the last ring switch. The caller supplies
the authenticated relation and opening claims, the cubic expected-output evaluator
and the grinding context for the terminal path without an inherited setup draw. -/
def verify (row : ℕ × ℕ) (sw : AkitaTerminalWitness.Checkpoint) (relation opening : E)
    (expected : RangeOutput → List E → E → Option E) (invalid : Bool)
    (plan : List AkitaTerminalReplay.Run) (offset budget : ℕ) := do
  let out ← read row sw
  AkitaTerminalHandoff.verifyFrom row sw out.batch.state out.batch.remaining (out.claim relation opening)
    (expected out) invalid plan offset budget

theorem verify_iff (row : ℕ × ℕ) (sw : AkitaTerminalWitness.Checkpoint) (relation opening : E)
    (expected : RangeOutput → List E → E → Option E) (invalid : Bool)
    (plan : List AkitaTerminalReplay.Run) (offset budget : ℕ) (r : AkitaTerminalCheck.Response) :
    verify row sw relation opening expected invalid plan offset budget = some r ↔
      ∃ out c, read row sw = some out ∧
        AkitaTerminalHandoff.read out.batch.state out.batch.remaining (out.claim relation opening) = some c ∧
        expected out c.point c.witness = some c.outputClaim ∧
        AkitaTerminalReplay.verify (AkitaTerminalHandoff.entry row sw c invalid) plan offset budget = some r := by
  constructor
  · intro h
    obtain ⟨out,range,next⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨c,cubic,validation,terminal⟩ := (AkitaTerminalHandoff.verifyFrom_iff ..).mp next
    exact ⟨out,c,range,cubic,validation,terminal⟩
  · rintro ⟨out,c,range,cubic,validation,terminal⟩
    exact Option.bind_eq_some_iff.mpr ⟨out,range,(AkitaTerminalHandoff.verifyFrom_iff ..).mpr
      ⟨c,cubic,validation,terminal⟩⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPhysicalRange
