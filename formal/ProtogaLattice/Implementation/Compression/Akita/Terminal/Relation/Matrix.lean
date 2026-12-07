import ProtogaLattice.Implementation.Compression.Akita.Terminal.Handoff.CubicOutput

/-! # Reduced relation-matrix evaluation of the raw terminal cubic

Akita d50f700, `setup_contribution/structured_reduced.rs::evaluate_reduced_structured_group`,
`setup_contribution/scan/reduced.rs::evaluate_groups_reduced` and
`akita-algebra/src/ring/residue.rs::terminal_residue_kernel`.
The A, B and D row families share the prefix of the fixed setup, with respective
widths 256, 616 and 77. The A projection carries the negative fold gadget.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalRawMatrix

open CompressedArgument Compression.Lib AkitaTerminalCubicOutput
attribute [local instance] Circuit.fact_nonSquare_v1

structure Weights where
  residue : Fin 64 → E
  rows : Fin 16 → E
  lanes : Nat → E

def weightsAt (positions : Nat) (alpha : E) (tau point : List E) : Weights :=
  let low := Vector.ofFn fun i : Fin 64 => eqAt (point.take 6) i.val
  let powers := Vector.ofFn fun i : Fin 64 => alpha^i.val
  let residue := Vector.ofFn fun shift : Fin 64 => ∑ k : Fin 64,
    let exponent := k.val+shift.val
    let v := low[k.val] * powers[exponent%64]
    if exponent < 64 then v else -v
  let rows := Vector.ofFn fun i : Fin 16 => eqAt tau i.val
  let lanes := Array.ofFn fun i : Fin (2*positions+77+616) => eqAt (point.drop 6) i.val
  ⟨fun i => residue[i.val], fun i => rows[i.val], fun i => lanes[i]?.getD 0⟩

abbrev weights := weightsAt 256

theorem residue_contraction (alpha : E) (tau point : List E) (c : Fin 64 → E) :
    ∑ i : Fin 64, c i * (weights alpha tau point).residue i =
      ∑ k : Fin 64, eqAt (point.take 6) k.val * ∑ i : Fin 64, c i *
        (if k.val+i.val < 64 then alpha^((k.val+i.val)%64) else -(alpha^((k.val+i.val)%64))) := by
  simp only [weights,weightsAt,Vector.getElem_ofFn,Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro k _
  apply Finset.sum_congr rfl
  intro i _
  split <;> ring

def Weights.folded (w : Weights) (position : Nat) : E :=
  -(w.lanes (2*position) + 64*w.lanes (2*position+1))

def Weights.rowScalar (w : Weights) {n : Nat} (r : Fin 8) (col : Fin n) : E :=
  let i := n*r.val+col.val
  let a := w.rows ⟨1+r.val, by omega⟩ * w.folded col.val
  let b := if h : i < 1848 then w.rows ⟨9+i/616,by omega⟩ * w.lanes (2*n+77+i%616) else 0
  let d := if h : i < 154 then w.rows ⟨12+i/77,by omega⟩ * w.lanes (2*n+i%77) else 0
  a + b + d

def Weights.setupScalar (w : Weights) (i : Fin 2048) : E :=
  w.rowScalar ⟨i.val/256,by omega⟩ (⟨i.val%256,Nat.mod_lt _ (by decide)⟩ : Fin 256)

def Weights.setupAt (w : Weights) {n : Nat} (A : Fin 8 → Fin n → AkitaTerminalCheck.Ring) : E :=
  ∑ r : Fin 8, ∑ col : Fin n,
    let ring := A r col
    w.rowScalar r col * (∑ j : Fin 64, AkitaTerminalRawRelation.base (ring.coeff j) * w.residue j)

def Weights.setup (w : Weights) (A : AkitaTerminalCheck.Matrix) : E := w.setupAt A

def Weights.digits (w : Weights) (start : Nat) : E :=
  ∑ d : Fin 11, (64:E)^d.val * w.lanes (start+d.val)

def Weights.structuredAt (w : Weights) (positionBits : Nat) (rho : List E) (supports : List AkitaRecursiveGroups.Support) : E :=
  let et := (supports.zipIdx.map fun (c,b) =>
    let challenge := AkitaTerminalCheck.denseChallenge c
    let multiplier := ∑ k : Fin 64, AkitaTerminalRawRelation.base (challenge.coeff k) * w.residue k
    multiplier * (w.rows 0 * w.digits (2*2^positionBits+11*b) +
      ∑ i : Fin 8, w.rows ⟨1+i.val,by omega⟩ * w.digits (2*2^positionBits+77+11*(8*b+i.val)))).sum
  let positions := (rho.drop 6).take positionBits
  let z := ∑ i : Fin (2^positionBits),
    let v := eqAt positions i.val
    (w.residue 0 * AkitaTerminalRawRelation.base v.re +
      (w.residue 16-w.residue 48)*AkitaTerminalRawRelation.base v.im) * w.folded i.val
  et + w.rows 0 * z

def Weights.structured (w : Weights) := w.structuredAt 8

def evaluate (A : AkitaTerminalCheck.Matrix) (ctx : MatrixContext) (point : List E) : Option E := do
  let [g] := ctx.draws | none
  guard (g.group.count = 7 ∧ ctx.openingPoint.length = 17 ∧ ctx.tau1.length = 4 ∧ point.length = 17)
  let w := weights ctx.alpha ctx.tau1 point
  return w.structured ctx.openingPoint g.supports.toList + w.setup A

def fixed (budget : Nat) : MatrixWeight := fun ctx point =>
  (AkitaTerminalCheck.loadMatrix budget).bind fun A => evaluate A ctx point

theorem fixed_iff (budget : Nat) (ctx : MatrixContext) (point : List E) (v : E) :
    fixed budget ctx point = some v ↔ ∃ A, AkitaTerminalCheck.loadMatrix budget = some A ∧
      evaluate A ctx point = some v := by
  exact Option.bind_eq_some_iff (x := AkitaTerminalCheck.loadMatrix budget) (f := fun A => evaluate A ctx point)

theorem checked (row : ℕ × ℕ) (signed : AkitaRecursiveFold.Checkpoint) (previous : AkitaStageTwoReplay.Checkpoint)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : ℕ)
    (r : AkitaTerminalCheck.Response) (accepted : AkitaTerminalCubicOutput.verify row signed previous (AkitaTerminalRawMatrix.fixed budget) invalid plan offset budget = some r) :
    ∃ prior p s sw range c weight A,
      AkitaRecursiveSwitch.readAt row 5 signed = some ⟨AkitaTerminalRawRelation.priorShape,prior⟩ ∧
      AkitaTerminalRawRelation.prepare prior.payload.1 previous.point previous.witness previous.state previous.remaining = some p ∧
      AkitaRecursiveFold.readAt row 6 p.cursor p.remaining = some s ∧
      AkitaRecursiveSwitch.readAt row 6 s = some ⟨AkitaTerminalWitness.lastSwitch,sw⟩ ∧
      AkitaTerminalPhysicalRange.read row sw = some range ∧
      AkitaTerminalHandoff.read range.batch.state range.batch.remaining
        (range.claim (p.fields.relation sw.alpha sw.tau1.point) (p.fields.openingClaim sw.tau1.point)) = some c ∧
      AkitaTerminalCheck.loadMatrix budget = some A ∧
      AkitaTerminalRawMatrix.evaluate A (AkitaTerminalCubicOutput.matrixContext p s sw) c.point = some weight ∧ c.outputClaim = AkitaTerminalCubicOutput.output p sw range c.point c.witness weight ∧
      AkitaTerminalReplay.verify (AkitaTerminalHandoff.entry row sw c invalid) plan offset budget = some r := by
  obtain ⟨prior,p,s,sw,range,c,weight,hp,prep,folded,switched,ranged,cubic,matrix,output,terminal⟩ :=
    AkitaTerminalCubicOutput.checked row signed previous (AkitaTerminalRawMatrix.fixed budget) invalid plan offset budget r accepted
  obtain ⟨A,pages,evaluated⟩ := (AkitaTerminalRawMatrix.fixed_iff ..).mp matrix
  exact ⟨prior,p,s,sw,range,c,weight,A,hp,prep,folded,switched,ranged,cubic,pages,evaluated,output,terminal⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalRawMatrix
