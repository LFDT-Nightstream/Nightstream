import ProtogaLattice.Implementation.Compression.Akita.Terminal.Physical.Range

/-! # Physical response checks in the middle folds of key30 v29

Akita d50f700, `stages/{stage1,physical_l2_norm}.rs`, and the third and fourth
recursive profiles in `crates/protogalattice/artifacts/key30_v29.aks`. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaMiddlePhysicalRange

open CompressedArgument CompressedPrefix AkitaTerminalPhysicalRange AkitaRecursiveStageOne AkitaOrdinaryChild
attribute [local instance] Circuit.fact_nonSquare_v1

def quarticLeaf (ringBits : Nat) {g : AkitaRecursiveSwitch.Shape} (sw : AkitaRecursiveSwitch.Checkpoint g) : Option AkitaTerminalPhysicalRange.Leaf := do
  let tau := sw.tau0.point
  let eq := tau.drop (tau.length-ringBits) ++ tau.take (tau.length-ringBits)
  let zero := AkitaSumcheckWire.absorbElement sw.tau1.continuation.state 0 0
  let t ← AkitaSumcheckWire.readRounds quartic eq.length true zero sw.tau1.remaining
  let (v,raw) ← readFixed (element.vector 4) t.remaining
  guard (AkitaFactored.finish (steps eq t) 0 = (List.ofFn v).prod)
  let batch ← draw 2 ((List.ofFn v).foldl Cursor.element ⟨t.state,0⟩) raw
  let claim := AkitaFactored.horner (List.ofFn v) batch.challenge
  return ⟨t.rounds.map (·.challenge),claim,batch.challenge,batch.state,batch.remaining⟩

theorem quartic_leaf_checked {g : AkitaRecursiveSwitch.Shape} (bits : Nat) (sw : AkitaRecursiveSwitch.Checkpoint g) (leaf : Leaf)
    (accepted : quarticLeaf bits sw = some leaf) :
    ∃ t v raw batch,
      let tau := sw.tau0.point
      let point := tau.drop (tau.length-bits) ++ tau.take (tau.length-bits)
      AkitaSumcheckWire.readRounds quartic point.length true (AkitaSumcheckWire.absorbElement sw.tau1.continuation.state 0 0)
        sw.tau1.remaining = some t ∧
      t.remaining = (element.vector 4).encode v ++ raw ∧
      AkitaFactored.finish (steps point t) 0 = (List.ofFn v).prod ∧
      draw 2 ((List.ofFn v).foldl Cursor.element ⟨t.state,0⟩) raw = some batch ∧
      leaf = ⟨t.rounds.map (·.challenge),AkitaFactored.horner (List.ofFn v) batch.challenge,batch.challenge,batch.state,batch.remaining⟩ := by
  obtain ⟨t,rounds,h⟩ := Option.bind_eq_some_iff.mp accepted
  obtain ⟨⟨v,raw⟩,parsed,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_,checked,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨batch,drawn,h⟩ := Option.bind_eq_some_iff.mp h
  cases h
  refine ⟨t,v,raw,batch,rounds,(readFixed_iff ..).mp parsed,?_,drawn,rfl⟩
  simpa [guard] using checked

structure Output extends RangeOutput where
  binary : Draw

def finishPhysical (quartets cap : Nat) (leaf : Leaf) : Option Output := do
  let r ← readDirectRange quartets leaf cap
  let binary ← draw 1 ⟨r.eta.state,0⟩ r.eta.remaining
  let batch ← AkitaStageTwoInput.draw .stageTwoBatch binary.state binary.remaining
  return ⟨⟨r.point,r.image,r.virtual*r.eta.challenge,r.eta.challenge,batch⟩,binary⟩

def read (bits cap : Nat) {g : AkitaRecursiveSwitch.Shape} (sw : AkitaRecursiveSwitch.Checkpoint g) :
    Option Output := do
  let leaf ← quarticLeaf bits sw
  finishPhysical 4 cap leaf

theorem read_iff (bits cap : Nat) {g : AkitaRecursiveSwitch.Shape} (sw : AkitaRecursiveSwitch.Checkpoint g)
    (out : Output) : read bits cap sw = some out ↔ ∃ leaf r,
      quarticLeaf bits sw = some leaf ∧ readDirectRange 4 leaf cap = some r ∧
      draw 1 ⟨r.eta.state,0⟩ r.eta.remaining = some out.binary ∧
      AkitaStageTwoInput.draw .stageTwoBatch out.binary.state out.binary.remaining = some out.batch ∧
      out.point = r.point ∧ out.image = r.image ∧ out.physical = r.virtual*r.eta.challenge ∧
      out.virtualChallenge = r.eta.challenge := by
  constructor
  · intro h
    obtain ⟨leaf,hl,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨r,hr,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨binary,hb,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨batch,hs,h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    exact ⟨leaf,r,hl,hr,hb,hs,rfl,rfl,rfl,rfl⟩
  · rcases out with ⟨⟨_,_,_,_,_⟩,_⟩
    rintro ⟨leaf,r,hl,hr,hb,hs,rfl,rfl,rfl,rfl⟩
    simp [read,finishPhysical,hl,hr,hb,hs]

end ProtogaLattice.Exec.IVC.Lane.AkitaMiddlePhysicalRange
