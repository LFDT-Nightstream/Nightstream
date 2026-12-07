import ProtogaLattice.Proofs.Compression.Akita.Terminal.Physical.Weight

/-! # Raw level-six Stage 2 output check

Akita d50f700, `relation/evaluation_trace.rs::evaluate_at_point` and
`stages/stage2.rs::expected_output_claim`. The registered raw row has one Lagrange
trace group with seven blocks, eleven base-64 opening digits and no compression or
coefficient-packing term. The reduced matrix weight includes its setup contribution.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalCubicOutput

open CompressedArgument Compression.Lib AkitaTerminalRawRelation
open AkitaTerminalCheck (Ring innerEval packPsi)
attribute [local instance] Circuit.fact_nonSquare_v1

def innerCoefficient (packed : Ring) (i : Fin 64) : E :=
  innerEval (RqC.ofFn fun k => if i=k then 1 else 0) packed

def traceWeightAt (bits : Nat) (p : Prepared) (tau : List E) (point : List E) : E :=
  let rho := p.reduction.point
  let packed := packPsi fun i => eqAt (rho.take 5) i.val
  let inner := ∑ i : Fin 64, eqAt (point.take 6) i.val * innerCoefficient packed i
  let positions := ((List.range 7).map fun b =>
    eqAt (rho.drop (6+bits)) b * ((List.range 11).map fun d =>
      (64:E)^d * eqAt (point.drop 6) (2*2^bits+11*b+d)).sum).sum
  eqAt tau 14 * p.reduction.weight * inner * positions

def traceWeight (p : Prepared) (sw : AkitaTerminalWitness.Checkpoint) := traceWeightAt 8 p sw.tau1.point

def physicalWeightAt (bits : Nat) (range : AkitaTerminalPhysicalRange.RangeOutput) (point : List E) : E :=
  let x := range.point
  AkitaTerminalPhysicalWeight.weight range.virtualChallenge (x.take 6) ((x.drop 6).take bits) (x.drop (6+bits))
    (point.take 6) ((point.drop 7).take bits) (point.drop (7+bits)) (point.getD 6 0)

abbrev physicalWeight := physicalWeightAt 8

structure MatrixContext where
  openingPoint : List E
  draws : List AkitaRecursiveFold.Drawn
  alpha : E
  tau0 : List E
  tau1 : List E

def matrixContext (p : Prepared) (s : AkitaRecursiveFold.Checkpoint) (sw : AkitaTerminalWitness.Checkpoint) :
    MatrixContext := ⟨p.reduction.point,s.draws,sw.alpha,sw.tau0.point,sw.tau1.point⟩

abbrev MatrixWeight := MatrixContext → List E → Option E

def output (p : Prepared) (sw : AkitaTerminalWitness.Checkpoint)
    (range : AkitaTerminalPhysicalRange.RangeOutput) (point : List E) (w matrix : E) : E :=
  range.batch.challenge * eqEval range.point point * AkitaDigitRange.image w +
    w * (matrix + traceWeight p sw point + physicalWeight range point)

theorem output_eq_iff (p : Prepared) (sw : AkitaTerminalWitness.Checkpoint)
    (range : AkitaTerminalPhysicalRange.RangeOutput) (point : List E) (w a b : E) :
    output p sw range point w a = output p sw range point w b ↔ w = 0 ∨ a = b := by
  simp [output, mul_eq_mul_left_iff, or_comm]

def expected (matrix : MatrixWeight) (p : Prepared) (signed : AkitaRecursiveFold.Checkpoint)
    (sw : AkitaTerminalWitness.Checkpoint) (range : AkitaTerminalPhysicalRange.RangeOutput)
    (point : List E) (w : E) : Option E :=
  (matrix (matrixContext p signed sw) point).map (output p sw range point w)

def verify (row : ℕ × ℕ) (signed : AkitaRecursiveFold.Checkpoint) (previous : AkitaStageTwoReplay.Checkpoint)
    (matrix : MatrixWeight) (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : ℕ) :=
  verifyUsing row signed previous (expected matrix) invalid plan offset budget

theorem checked (row : ℕ × ℕ) (signed : AkitaRecursiveFold.Checkpoint) (previous : AkitaStageTwoReplay.Checkpoint)
    (matrix : MatrixWeight) (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : ℕ)
    (r : AkitaTerminalCheck.Response) (accepted : verify row signed previous matrix invalid plan offset budget = some r) :
    ∃ prior p s sw range c weight,
      AkitaRecursiveSwitch.readAt row 5 signed = some ⟨priorShape,prior⟩ ∧
      AkitaTerminalRawRelation.prepare prior.payload.1 previous.point previous.witness previous.state previous.remaining = some p ∧
      AkitaRecursiveFold.readAt row 6 p.cursor p.remaining = some s ∧
      AkitaRecursiveSwitch.readAt row 6 s = some ⟨AkitaTerminalWitness.lastSwitch,sw⟩ ∧
      AkitaTerminalPhysicalRange.read row sw = some range ∧
      AkitaTerminalHandoff.read range.batch.state range.batch.remaining
        (range.claim (p.fields.relation sw.alpha sw.tau1.point) (p.fields.openingClaim sw.tau1.point)) = some c ∧
      matrix (matrixContext p s sw) c.point = some weight ∧ c.outputClaim = output p sw range c.point c.witness weight ∧
      AkitaTerminalReplay.verify (AkitaTerminalHandoff.entry row sw c invalid) plan offset budget = some r := by
  obtain ⟨prior,p,s,sw,readPrior,prepared,folded,switched,h⟩ := verifiedUsing row signed previous (expected matrix) invalid plan offset budget r accepted
  obtain ⟨range,c,ranged,cubic,evaluated,terminal⟩ := (AkitaTerminalPhysicalRange.verify_iff ..).mp h
  obtain ⟨weight,entry,eq⟩ := Option.map_eq_some_iff.mp evaluated
  exact ⟨prior,p,s,sw,range,c,weight,readPrior,prepared,folded,switched,ranged,cubic,entry,eq.symm,terminal⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalCubicOutput
