import ProtogaLattice.Implementation.Compression.Akita.Terminal.Relation.Matrix

/-! # Linking the fifth raw fold to the terminal cubic
Akita d50f700, `fold/suffix.rs`, `stages/stage2.rs::validate_stage2_replay`
and the six registered key30 schedules. The caller supplies the fourth signed
checkpoint and fourth cubic result on the route without inherited setup draws. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaFifthCubic
open CompressedArgument AkitaTerminalRawRelation
attribute [local instance] Circuit.fact_nonSquare_v1

def commitment (row : Nat × Nat) (signed : AkitaRecursiveFold.Checkpoint) : Option (Fin 192 → CompressedPrefix.Field) := do
  let ⟨⟨.outer192,_,_,_⟩,prior⟩ ← AkitaRecursiveSwitch.readAt row 4 signed | none
  return prior.payload.1

def normCap : Nat × Nat → Option Nat
  | (26,27) | (27,28) => some 1370973736
  | (28,29) | (29,29) => some 1598144197
  | (29,30) => some 1592951730
  | (30,30) => some 1360588800
  | _ => none

def rangeAt (row : Nat × Nat) (sw : AkitaRecursiveSwitch.Checkpoint priorShape) := do
  let cap ← normCap row
  guard (sw.tau0.point.length = 17)
  let p ← AkitaRecursiveStageOne.readProduct (AkitaTerminalPhysicalRange.equality sw.tau0.point)
    sw.tau1.continuation.state sw.tau1.remaining
  let leaf ← AkitaTerminalPhysicalRange.readQuartic p
  AkitaTerminalPhysicalRange.readDirect leaf cap

abbrev Matrix := Fin 8 → Fin 512 → AkitaTerminalCheck.Ring

def validate (A : Matrix) (p : Prepared) (s : AkitaRecursiveFold.Checkpoint)
    (sw : AkitaRecursiveSwitch.Checkpoint priorShape) (range : AkitaTerminalPhysicalRange.RangeOutput)
    (c : AkitaStageTwoReplay.Checkpoint) : Bool := Id.run do
  let [g] := s.draws | return false
  let rho := p.reduction.point
  unless g.group.count = 7 ∧ c.point.length = 17 ∧ rho.length = 18 ∧ sw.tau1.point.length = 4 do return false
  let weights := AkitaTerminalRawMatrix.weightsAt 512 sw.alpha sw.tau1.point c.point
  let m := weights.structuredAt 9 rho g.supports.toList + weights.setupAt A
  let t := AkitaTerminalCubicOutput.traceWeightAt 9 p sw.tau1.point c.point
  let v := AkitaTerminalCubicOutput.physicalWeightAt 9 range c.point
  return c.outputClaim == range.batch.challenge * Compression.Lib.eqEval range.point c.point *
    AkitaDigitRange.image c.witness + c.witness * (m+t+v)

def switched (row : Nat × Nat) (s : AkitaRecursiveFold.Checkpoint) := do
  guard (AkitaRecursiveSwitch.Shape.forLevel row 5 = some priorShape)
  AkitaRecursiveSwitch.read priorShape s

def read (row : Nat × Nat) (signed : AkitaRecursiveFold.Checkpoint) (previous : AkitaStageTwoReplay.Checkpoint)
    (budget : Nat) := do
  let cm ← commitment row signed
  let p ← prepareAt 17 cm previous.point previous.witness previous.state previous.remaining
  let s ← AkitaRecursiveFold.readAt row 5 p.cursor p.remaining
  let sw ← switched row s
  let range ← rangeAt row sw
  let c ← AkitaTerminalHandoff.read range.batch.state range.batch.remaining
    (range.claim (p.fields.relation sw.alpha sw.tau1.point) (p.fields.openingClaim sw.tau1.point))
  let A ← AkitaTerminalCheck.loadMatrixPages 8 budget
  guard (validate A p s sw range c)
  return (s,c)

def verify (row : Nat × Nat) (signed : AkitaRecursiveFold.Checkpoint) (previous : AkitaStageTwoReplay.Checkpoint)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) := do
  let (s,c) ← read row signed previous budget
  AkitaTerminalCubicOutput.verify row s c (AkitaTerminalRawMatrix.fixed budget) invalid plan offset budget

theorem checked (row : Nat × Nat) (signed : AkitaRecursiveFold.Checkpoint) (previous : AkitaStageTwoReplay.Checkpoint)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) (result : AkitaTerminalCheck.Response)
    (accepted : verify row signed previous invalid plan offset budget = some result) :
    ∃ cm p s sw range c A, commitment row signed = some cm ∧
      prepareAt 17 cm previous.point previous.witness previous.state previous.remaining = some p ∧
      AkitaRecursiveFold.readAt row 5 p.cursor p.remaining = some s ∧ switched row s = some sw ∧
      rangeAt row sw = some range ∧ AkitaTerminalHandoff.read range.batch.state range.batch.remaining
        (range.claim (p.fields.relation sw.alpha sw.tau1.point) (p.fields.openingClaim sw.tau1.point)) = some c ∧
      AkitaTerminalCheck.loadMatrixPages 8 budget = some A ∧ validate A p s sw range c = true ∧
      AkitaTerminalCubicOutput.verify row s c (AkitaTerminalRawMatrix.fixed budget) invalid plan offset budget = some result := by
  obtain ⟨pair,replayed,terminal⟩ := Option.bind_eq_some_iff.mp accepted
  obtain ⟨cm,hcm,h⟩ := Option.bind_eq_some_iff.mp replayed
  obtain ⟨p,hp,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨s,hs,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨sw,hw,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨range,hr,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨c,hc,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨A,ha,h⟩ := Option.bind_eq_some_iff.mp h
  by_cases ok : validate A p s sw range c = true
  · have eq : (s,c) = pair := by simpa [ok] using h
    subst pair
    exact ⟨cm,p,s,sw,range,c,A,hcm,hp,hs,hw,hr,hc,ha,ok,terminal⟩
  · simp [ok] at h

end ProtogaLattice.Exec.IVC.Lane.AkitaFifthCubic
