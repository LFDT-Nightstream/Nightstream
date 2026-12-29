import BindingModel
import scripts.Create.StarstreamSource

open ProtogaLattice ProtogaLattice.Exec Circuit

namespace JointBridge.Ports

open private Line Equation Values from BindingModel
open private checkEquations covers equations_iff filter_sum from scripts.Create.SourceEquations

private def collectTerm (t : Nat × Memory.F) (f : Line) : Line :=
  if t.1 = 100426 then ⟨f.const + t.2, f.terms⟩ else ⟨f.const, Lin.insertTerm t f.terms⟩

private def normalizeLine (l : Line) : Line :=
  let f := l.terms.foldr collectTerm ⟨l.const, []⟩
  ⟨f.const, (f.terms.mergeSort (fun x y => x.1 ≤ y.1)).filter fun t => t.2 != 0⟩

private def normalize (r : Equation) : Equation :=
  ⟨normalizeLine r.a, normalizeLine r.b, normalizeLine r.c, normalizeLine r.s⟩

private theorem normalizeLine_eval {z : Values} (one : z 100426 = 1) (l : Line) :
    (normalizeLine l).eval z = l.eval z := by
  let f := l.terms.foldr collectTerm ⟨l.const, []⟩
  have sorted := (List.mergeSort_perm f.terms (fun x y => x.1 ≤ y.1)).map
    (fun t => t.2 * z t.1)
  simp only [normalizeLine, Lin.eval, filter_sum]
  rw [sorted.sum_eq]
  change f.eval z = _
  unfold f
  induction l.terms with
  | nil => rfl
  | cons t ts ih =>
    rw [List.foldr_cons, List.map_cons, List.sum_cons, add_left_comm l.const, ← ih, collectTerm]
    split_ifs with h
    · simp only [Lin.eval, h, one, mul_one, add_assoc, add_left_comm]
    · simp only [Lin.eval, Lin.sum_insertTerm, add_left_comm]

private theorem normalize_iff {z : Values} (one : z 100426 = 1) (r : Equation) :
    (normalize r).Holds z ↔ r.Holds z :=
  Row.holds_congr (normalizeLine_eval one _) (normalizeLine_eval one _)
    (normalizeLine_eval one _) (normalizeLine_eval one _)

private def verifyEquations (pre binding : List Equation) (es : List Memory.Expr)
    (ρ : Nat → Nat) (cert : Array Nat) : Bool :=
  let rows := pre ++ binding.map normalize
  cert.size == rows.length && cert.size == es.length &&
    checkEquations rows es ρ cert && covers cert rows.length es.length

private theorem verifyEquations_iff {pre binding : List Equation} {es : List Memory.Expr}
    {ρ : Nat → Nat} {cert : Array Nat} {v : Values}
    (checked : verifyEquations pre binding es ρ cert = true) (one : (v ∘ ρ) 100426 = 1) :
    Memory.ConstraintsHold v es ↔ RowsHold (v ∘ ρ) pre ∧ RowsHold (v ∘ ρ) binding := by
  simp only [verifyEquations, Bool.and_eq_true] at checked
  rw [equations_iff checked.1.2 checked.2, rowsHold_append]
  simp only [RowsHold, List.forall_mem_map, normalize_iff one]

#print axioms verifyEquations_iff

private def productKey (a b c : CreateHistory.Form) : List CreateHistory.Form :=
  if a.1 < b.1 || (a.1 == b.1 && a.2.lex b.2 (fun x y => decide (Prod.lexLt x y))) then
    [a, b, c]
  else [b, a, c]

private def form (l : Line) : CreateHistory.Form :=
  (l.const.val, l.terms.map fun t => (t.1, t.2.val))

private def locate (prefixLen : Nat) (expected : List Equation) (originalRows : CreateHistory.Rows)
    (order : Array Nat) : Array Nat := Id.run do
  unless prefixLen + expected.length == originalRows.size && order.size == originalRows.size &&
      covers order originalRows.size originalRows.size do return #[]
  let mut buckets : Std.HashMap (List CreateHistory.Form) (List Nat) := {}
  for i in [prefixLen:originalRows.size] do
    let [a, b, c] := originalRows[i]! | return #[]
    let key := productKey a b c
    buckets := buckets.insert key (order[i]! :: buckets.getD key [])
  let mut cert := order.extract 0 prefixLen
  for r in expected do
    let row := normalize r
    unless row.s.const == 0 && row.s.terms.isEmpty do return #[]
    let key := productKey (form row.a) (form row.b) (form row.c)
    let j :: rest := buckets.getD key [] | return #[]
    cert := cert.push j
    buckets := buckets.insert key rest
  return cert

end JointBridge.Ports
