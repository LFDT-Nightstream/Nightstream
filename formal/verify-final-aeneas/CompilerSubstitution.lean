import CompilerRingForms
import CompilerRow

open compiler_delivery
open Aeneas Aeneas.Std Result CompressionTrace nightstream_fprime bounded_depth bounded_depth.expand
open NightstreamFPrime.Spec
open scoped NightstreamFPrime.Spec.Compression.Production

namespace Nightstream.CompilerSubstitution
open CompilerPush

private def address (n : Nat) : Usize := ⟨BitVec.ofNat _ n⟩

noncomputable def columnValue (b : Builder) (w : Nat → F) (column : Nat) : F :=
  open Classical in
  if read : ∃ entries, lookup b (address column) = .ok (some entries) then PortRows.input w read.choose.val
  else w column

private theorem valueAt {b : Builder} {col : Usize} {entries : Option (alloc.vec.Vec Entry)}
    (w : Nat → F) (h : lookup b col = .ok entries) :
    columnValue b w col.val = match entries with
      | none => w col.val
      | some xs => PortRows.input w xs.val := by
  have eq : address col.val = col := by cases col; simp [address, UScalar.val]
  have actual := (congrArg (lookup b) eq).trans h
  cases entries with
  | none =>
    unfold columnValue
    split
    next yes =>
      obtain ⟨xs,read⟩ := yes
      rw [eq, h] at read
      cases Result.ok.injEq.mp read
    next => rfl
  | some entries =>
    unfold columnValue
    split
    next yes =>
      exact congrArg (fun xs : alloc.vec.Vec Entry => PortRows.input w xs.val)
        (Option.some.inj (Result.ok.injEq.mp (yes.choose_spec.symm.trans actual)))
    next no => exact False.elim (no ⟨entries, actual⟩)

private theorem substitution {b : Builder} (w : Nat → F) (terms : List Entry) {xs : List Entry}
    (run : substitute (lookup b) terms = .ok xs) :
    PortRows.input w xs = PortRows.input (columnValue b w) terms := by
  induction terms generalizing xs with
  | nil => cases Result.ok.injEq.mp run; rfl
  | cons entry terms ih =>
    obtain ⟨col,c⟩ := entry
    unfold substitute at run
    obtain ⟨form, found, run⟩ := returned run
    obtain ⟨tail, rest, run⟩ := returned run
    cases Result.ok.injEq.mp run
    have tailEq := ih rest
    have head := valueAt w found
    have append (left right : List Entry) :
        PortRows.input w (left ++ right) = PortRows.input w left + PortRows.input w right := by simp [PortRows.input]
    rw [append, tailEq]
    change _ = columnValue b w col.val * CompilerRingWeights.word c + PortRows.input (columnValue b w) terms
    congr 1
    cases form with
    | none => simp [expansion, PortRows.input, head, CompilerRingWeights.word]
    | some form =>
      rw [expansion, CompilerRingForms.scaledSum, head, mul_comm (CompilerRingWeights.word c)]

theorem port {b out : Builder} {r : Linear} (run : CompilerRow.LinearPort b r out)
    (bounds : CompilerRow.InputBounds b) (size : b.rows.columns.val.length = b.rows.coefficients.val.length)
    (canonical : ∀ e ∈ (0#usize, r.constant) :: r.terms.val, e.2.val < fieldModulus) :
    ∀ w, PortRows.suffix w (out.rows.columns.val.drop b.rows.columns.val.length)
        (out.rows.coefficients.val.drop b.rows.coefficients.val.length) =
      PortRows.input w b.port.val + CompilerRingForms.value (columnValue b w) r := by
  obtain ⟨xs, cs, vs, read, cols, coeffs, _, equal⟩ := CompilerRow.portStorage run bounds size canonical
  intro w
  rw [cols, coeffs, List.drop_left, List.drop_left, equal]
  have join : PortRows.input w (b.port.val ++ xs) = PortRows.input w b.port.val + PortRows.input w xs := by
    simp [PortRows.input]
  rw [join, substitution w _ read]
  rfl

end Nightstream.CompilerSubstitution
