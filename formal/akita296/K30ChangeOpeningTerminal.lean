import K30ChangeOpeningDecode

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1


open CompressedPrefix (readFixed)
open AkitaTerminalCheck AkitaTerminalReplay
def lastFold (p : Prepared) : Option AkitaRecursiveFold.Checkpoint := do
  let codec := (ClearProofCodec.coefficient (q := Params.v1Modulus) (by decide)).vector eFieldElems
  let (e,raw) ← readFixed ⟨codec.width, codec.encode, codec.decode, codec.size, codec.canonical⟩ p.remaining
  let tag := raw.take 32
  let cursor := (List.ofFn e).foldl (fun s v => s.word v.val.toUInt64) p.state
  let cursor := (List.range 4).foldl (fun s j =>
    s.word (wordValue ((tag.drop (8*j)).take 8)).toUInt64) cursor
  AkitaRecursiveFold.readAt row 7 cursor (raw.drop 32)

theorem lastFold_of_response {p : Prepared} {r : Response} (ok : readResponse row p = some r) :
    ∃ s, lastFold p = some s := by
  unfold readResponse at ok
  obtain ⟨⟨e,raw⟩,fields,next⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,_,folded⟩ := Option.bind_eq_some_iff.mp next
  obtain ⟨s,drawn,_⟩ := Option.bind_eq_some_iff.mp folded
  refine ⟨s,?_⟩
  unfold lastFold
  exact bind_some_result fields drawn

structure TensorInput where
  left : E
  right : E
  claim : E
  trace : AkitaSumcheckWire.Trace AkitaStageThree.wire

def lastTensor (entry : Entrance) : Option TensorInput := do
  let (parts,raw) ← readFixed (element.vector 2) entry.remaining
  let (nonce,rest) ← AkitaFoldResponseNonce.read 256 raw
  let absorbed := (((entry.cursor.element entry.opening).element (parts 0)).element (parts 1)).word nonce.val.toUInt64
  let work := Keccak.keccakF absorbed.state
  let eta ← AkitaSuccessor.alphaAt work
  let input := AkitaRecursiveExtension.mixed eta (parts 0) (parts 1)
  let trace ← AkitaSumcheckWire.readRounds AkitaStageThree.wire (entry.predecessor.openingPoint.tail.length)
    true (AkitaSumcheckWire.absorbElement work 0 input) rest
  return ⟨parts 0,parts 1,input,trace⟩

theorem lastTensor_of_extension {entry : Entrance} {ext : Extension}
    (ok : readExtension entry = some ext) :
    ∃ t, lastTensor entry = some t ∧ t.trace.rounds.map (·.challenge) = ext.rho ∧
      ext.out = AkitaStageThree.finish (t.trace.rounds.map fun r => (r.body,r.challenge)) t.claim := by
  cases point : entry.predecessor.openingPoint with
  | nil => simp [readExtension,point] at ok
  | cons x xs =>
    simp only [readExtension,point] at ok
    obtain ⟨_,_,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨parts,raw⟩,hp,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,_,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨n,rest⟩,hn,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,_,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨eta,he,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨tr,ht,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨out,suffix⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,finish,done⟩ := Option.bind_eq_some_iff.mp ok
    cases Option.some.inj done
    refine ⟨⟨parts 0,parts 1,AkitaRecursiveExtension.mixed eta (parts 0) (parts 1),tr⟩,?_,rfl,?_⟩
    · unfold lastTensor
      rw [point]
      refine bind_some_result hp ?_
      refine bind_some_result hn ?_
      refine bind_some_result he ?_
      refine bind_some_result ht ?_
      rfl
    · simpa [guard] using finish

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.lastFold
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.lastFold_of_response
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.TensorInput
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.lastTensor
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.lastTensor_of_extension
