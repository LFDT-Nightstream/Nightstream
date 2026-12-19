import K30ChangeOpeningTerminal

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1


open CompressedPrefix (readFixed)
open AkitaTerminalPhysicalRange
open AkitaRecursiveStageOne (Product LeafStart readProduct)
open AkitaOrdinaryChild (Cursor)

structure NormInput where
  energy : Fin (3050574770 + 1)
  claim : E
  trace : AkitaSumcheckWire.Trace fused
  virtual : E
  image : E

def normInput (leaf : Leaf) : Option NormInput := do
  let (bytes,raw) ← readFixed (byteVector 16) leaf.remaining
  let n := wordValue bytes.val
  let cursor : Cursor := ⟨leaf.state,0⟩
  let merge ← draw 1 ((cursor.word n.toUInt64).word 0) raw
  let claim := leaf.input + merge.challenge * (n : E)
  let t ← AkitaSumcheckWire.readRounds fused leaf.point.length true
    (AkitaSumcheckWire.absorbElement merge.state 0 claim) merge.remaining
  let (virtual,raw) ← readFixed element t.remaining
  let (image,_) ← readFixed element raw
  return ⟨⟨min n 3050574770, Nat.lt_succ_of_le (min_le_right _ _)⟩,claim,t,virtual,image⟩

theorem normInput_of_direct {leaf : Leaf} {count cap : ℕ} {r : DirectRange}
    (bound : cap ≤ 3050574770) (ok : readDirectRange count leaf cap = some r) :
    ∃ x, normInput leaf = some x ∧ x.energy.val ≤ cap ∧
      x.image = r.image ∧ x.virtual = r.virtual ∧ x.trace.rounds.map (·.challenge) = r.point := by
  unfold readDirectRange at ok
  obtain ⟨⟨bytes,raw⟩,hb,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,hcap,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨merge,hm,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨t,ht,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨virtual,rest⟩,hv,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨image,tail⟩,hi,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,_,done⟩ := Option.bind_eq_some_iff.mp ok
  cases Option.some.inj done
  have le : wordValue bytes.val ≤ cap := by
    simp only [guard] at hcap
    split at hcap
    · exact ‹_ ∧ _›.1
    · contradiction
  refine ⟨⟨⟨wordValue bytes.val,Nat.lt_succ_of_le (le.trans bound)⟩,
    leaf.input + merge.challenge * (wordValue bytes.val : E),t,virtual,image⟩,?_,le,rfl,rfl,rfl⟩
  unfold normInput
  refine bind_some_result hb ?_
  refine bind_some_result hm ?_
  refine bind_some_result ht ?_
  refine bind_some_result hv ?_
  refine bind_some_result hi ?_
  simp only [min_eq_left (le.trans bound)]
  rfl

structure Quartet (n : ℕ) where
  trace : AkitaSumcheckWire.Trace quartic
  children : Fin n → E

def quartet (n rounds : ℕ) (s : Array UInt64) (raw : Bytes) : Option (Quartet n) := do
  let t ← AkitaSumcheckWire.readRounds quartic rounds true s raw
  let (children,_) ← readFixed (element.vector n) t.remaining
  return ⟨t,children⟩

def middleQuartet (bits : ℕ) {g : AkitaRecursiveSwitch.Shape} (sw : AkitaRecursiveSwitch.Checkpoint g) :=
  let tau := sw.tau0.point
  quartet 4 (tau.drop (tau.length-bits) ++ tau.take (tau.length-bits)).length
    (AkitaSumcheckWire.absorbElement sw.tau1.continuation.state 0 0) sw.tau1.remaining

def lastQuartet (p : Product) :=
  quartet 8 (p.trace.rounds.map (·.challenge)).length
    (AkitaSumcheckWire.absorbElement p.state 0 (LeafStart.batched p).claim) p.remaining

theorem middleQuartet_of_leaf {bits : ℕ} {g : AkitaRecursiveSwitch.Shape}
    {sw : AkitaRecursiveSwitch.Checkpoint g} {leaf : Leaf}
    (ok : AkitaMiddlePhysicalRange.quarticLeaf bits sw = some leaf) :
    ∃ q, middleQuartet bits sw = some q ∧ q.trace.rounds.map (·.challenge) = leaf.point := by
  unfold AkitaMiddlePhysicalRange.quarticLeaf at ok
  obtain ⟨t,ht,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨v,raw⟩,hv,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,_,done⟩ := Option.bind_eq_some_iff.mp ok
  cases Option.some.inj done
  exact ⟨⟨t,v⟩,bind_some_result ht (bind_some_result hv rfl),rfl⟩

theorem lastQuartet_of_leaf {p : Product} {leaf : Leaf} (ok : readQuartic p = some leaf) :
    ∃ q, lastQuartet p = some q ∧ q.trace.rounds.map (·.challenge) = leaf.point := by
  unfold readQuartic at ok
  obtain ⟨t,ht,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨v,raw⟩,hv,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,_,done⟩ := Option.bind_eq_some_iff.mp ok
  cases Option.some.inj done
  exact ⟨⟨t,v⟩,bind_some_result ht (bind_some_result hv rfl),rfl⟩

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.NormInput
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.normInput
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.normInput_of_direct
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.Quartet
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.quartet
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.middleQuartet
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.lastQuartet
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.middleQuartet_of_leaf
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.lastQuartet_of_leaf
