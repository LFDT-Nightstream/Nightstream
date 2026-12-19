import K30ChangeNative
import W22AuthorizedBlock

/-! # DR-039. Column and row assignments for the native history transition -/

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30.Change.Native

open Exec Memory Memory.Joint NativeRows Automatic.Authorized

private def boxes (words : ℕ) : ℕ :=
  let params := Poseidon2.v1
  let rate := Memory.Poseidon2.rate
  ((words + rate - 1) / rate) * (params.fullRounds * params.width + params.partialRounds)

private def digestPlan (row column count : ℕ) (output : Bool) : HashPlan :=
  let scratch := (Array.range count).map fun i => Expr.var (column + i)
  let gates := (Array.range count).map fun i => [(row + i, (1 : Expr))]
  let checks := (Array.range 4).map fun i => if output then [(row + count + i, (1 : Expr))] else []
  ⟨scratch, gates ++ checks⟩

private def rootColumns (endColumn : ℕ) : Array Expr :=
  let width := Poseidon2.v1.width
  let final := (List.range width).map fun i => Expr.var (endColumn - width + i)
  ((Poseidon2.externalG (fun (a : F) v => Expr.const a * v) final).take 4).toArray

/-- The eight transaction words follow the switches. The two boundary hashes have
no public output rows in JointMemoryShape::circuit_with_transition(History). -/
def plan (s : Shape) (cursor : Phases) : NativeRows.Plan :=
  let localRows := s.localEquations cursor
  let (routes, gates) := routing s (s.sourceRow cursor)
  let boundary := boxes (9 + s.geometry.ramSize + s.width)
  let history := boxes 20
  let tx := cursor.firstPrivateEnd
  let terminal := 9 + s.own - history
  let hashes := #[digestPlan s.wordBits (tx + 8) boundary false,
    digestPlan (cursor.firstAppRow + cursor.appRows) (terminal - boundary) boundary false,
    digestPlan (s.rows - history - 4) terminal history true]
  let columns := s.columns cursor ++ ((Array.range 8).map fun i => Expr.var (tx + i)) ++
    ((Array.range 4).map fun i => Expr.var (1 + i)) ++ rootColumns cursor.firstPrior ++
    rootColumns terminal
  ⟨columns, localRows ++ routes, hashes, Array.replicate localRows.size none ++ gates⟩

end ProtogaLattice.Akita.K30.Change.Native

#audit_axioms ProtogaLattice.Akita.K30.Change.Native.plan
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.decodeAppRows
